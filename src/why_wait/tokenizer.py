"""Self-implemented byte-level BPE tokenizer (Track B2 / CS336 compliant)."""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# Lightweight GPT-2-style pre-tokenization pattern (stdlib `re` compatible)
PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _merge_pair(ids: Tuple[int, ...], pair: Tuple[int, int], new_id: int) -> Tuple[int, ...]:
    out: List[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """Byte-level BPE tokenizer with special token support and JSON serialization."""

    def __init__(
        self,
        merges: Optional[List[Tuple[int, int]]] = None,
        special_tokens: Optional[Sequence[str]] = None,
    ) -> None:
        self.merges: List[Tuple[int, int]] = list(merges or [])
        self.merge_ranks: Dict[Tuple[int, int], int] = {
            pair: idx for idx, pair in enumerate(self.merges)
        }
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for idx, (a, b) in enumerate(self.merges):
            self.vocab[256 + idx] = self.vocab[a] + self.vocab[b]

        self.special_tokens: Dict[str, int] = {}
        self.id_to_special: Dict[int, str] = {}
        self._special_re: Optional[re.Pattern[str]] = None
        self._chunk_cache: Dict[bytes, Tuple[int, ...]] = {}
        for tok in special_tokens or []:
            self.add_special_token(tok)

    def add_special_token(self, token: str) -> int:
        if token in self.special_tokens:
            return self.special_tokens[token]
        new_id = len(self.vocab) + len(self.special_tokens)
        self.special_tokens[token] = new_id
        self.id_to_special[new_id] = token
        # Match longer special tokens first when they share a prefix.
        ordered_tokens = sorted(self.special_tokens, key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(map(re.escape, ordered_tokens)) + ")")
        return new_id

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = ("<|endoftext|>",),
    ) -> "ByteBPETokenizer":
        min_vocab = 256 + len(special_tokens)
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be >= {min_vocab}, got {vocab_size}")

        num_merges = vocab_size - min_vocab
        special_re = (
            re.compile("(" + "|".join(re.escape(t) for t in special_tokens) + ")")
            if special_tokens
            else None
        )

        # Count pre-tokenized byte sequences to avoid rescanning raw corpus
        word_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            parts = special_re.split(text) if special_re else [text]
            for part in parts:
                if not part or part in special_tokens:
                    continue
                for chunk in PRETOKEN_PATTERN.findall(part):
                    word_counts[tuple(chunk.encode("utf-8"))] += 1

        if not num_merges:
            return cls(special_tokens=special_tokens)

        # CS336 Assignment 1 optimization: index each pair by the distinct
        # pre-tokens that contain it. A merge can only change those words.
        words = list(word_counts.items())
        del word_counts
        pair_words: Dict[Tuple[int, int], set[int]] = defaultdict(set)
        pair_counts: Counter[Tuple[int, int]] = Counter()
        for word_idx, (word, freq) in enumerate(words):
            for pair in zip(word, word[1:]):
                pair_words[pair].add(word_idx)
                pair_counts[pair] += freq

        # heapq orders (-count, pair) by highest count, then by the
        # lexicographically smallest pair. Leave old counts in the heap and
        # discard them on pop if they no longer match the live counts.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        merges: List[Tuple[int, int]] = []
        for i in range(num_merges):
            while heap:
                neg_count, best_pair = heapq.heappop(heap)
                if pair_counts[best_pair] == -neg_count:
                    break
            else:
                break

            new_id = 256 + i
            merges.append(best_pair)

            count_deltas: Counter[Tuple[int, int]] = Counter()
            for word_idx in tuple(pair_words[best_pair]):
                word, freq = words[word_idx]
                new_word = _merge_pair(word, best_pair, new_id)
                words[word_idx] = (new_word, freq)

                # Count all adjacent occurrences before and after the merge.
                # In (a, a, a), (a, a) counts twice but merges only once.
                old_pairs = Counter(zip(word, word[1:]))
                new_pairs = Counter(zip(new_word, new_word[1:]))
                for pair in old_pairs.keys() - new_pairs.keys():
                    pair_words[pair].remove(word_idx)
                for pair in new_pairs.keys() - old_pairs.keys():
                    pair_words[pair].add(word_idx)
                new_pairs.subtract(old_pairs)
                for pair, delta in new_pairs.items():
                    count_deltas[pair] += delta * freq

            for pair, delta in count_deltas.items():
                if not delta:
                    continue
                count = pair_counts[pair] + delta
                if count:
                    pair_counts[pair] = count
                    heapq.heappush(heap, (-count, pair))
                else:
                    del pair_counts[pair]
                    del pair_words[pair]

        return cls(merges=merges, special_tokens=special_tokens)

    def _encode_chunk(self, chunk_bytes: bytes) -> Tuple[int, ...]:
        cached = self._chunk_cache.get(chunk_bytes)
        if cached is not None:
            return cached
        ids: Tuple[int, ...] = tuple(chunk_bytes)
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_pair(ids, best_pair, 256 + best_rank)
        self._chunk_cache[chunk_bytes] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        if not text:
            return []
        if allow_special and self._special_re:
            parts = self._special_re.split(text)
        else:
            parts = [text]

        out: List[int] = []
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_tokens:
                out.append(self.special_tokens[part])
                continue
            for chunk in PRETOKEN_PATTERN.findall(part):
                out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        pieces: List[str] = []
        buf = bytearray()
        for idx in ids:
            if idx in self.id_to_special:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                pieces.append(self.id_to_special[idx])
            elif idx in self.vocab:
                buf.extend(self.vocab[idx])
            else:
                raise KeyError(f"Unknown token ID: {idx}")
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "merges": [list(p) for p in self.merges],
            "special_tokens": [
                tok for tok, _ in sorted(self.special_tokens.items(), key=lambda kv: kv[1])
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(p) for p in payload["merges"]]
        return cls(merges=merges, special_tokens=payload.get("special_tokens", []))
