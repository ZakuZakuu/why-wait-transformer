"""Self-implemented byte-level BPE tokenizer (Track B2 / CS336 compliant)."""

from __future__ import annotations

import json
import re
from collections import Counter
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
        for tok in special_tokens or []:
            self.add_special_token(tok)

    def add_special_token(self, token: str) -> int:
        if token in self.special_tokens:
            return self.special_tokens[token]
        new_id = len(self.vocab) + len(self.special_tokens)
        self.special_tokens[token] = new_id
        self.id_to_special[new_id] = token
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

        merges: List[Tuple[int, int]] = []
        for i in range(num_merges):
            pair_counts: Counter[Tuple[int, int]] = Counter()
            for word, freq in word_counts.items():
                if len(word) < 2:
                    continue
                for j in range(len(word) - 1):
                    pair_counts[(word[j], word[j + 1])] += freq

            if not pair_counts:
                break

            # Deterministic tie-break: highest count, then lexicographically smallest pair
            best_pair = min(pair_counts.keys(), key=lambda p: (-pair_counts[p], p))
            new_id = 256 + i
            merges.append(best_pair)

            new_word_counts: Counter[Tuple[int, ...]] = Counter()
            for word, freq in word_counts.items():
                if len(word) >= 2:
                    new_word = _merge_pair(word, best_pair, new_id)
                else:
                    new_word = word
                new_word_counts[new_word] += freq
            word_counts = new_word_counts

        return cls(merges=merges, special_tokens=special_tokens)

    def _encode_chunk(self, chunk_bytes: bytes) -> List[int]:
        if not chunk_bytes:
            return []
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
        return list(ids)

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        if not text:
            return []
        if allow_special and self.special_tokens:
            special_re = re.compile(
                "(" + "|".join(re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)) + ")"
            )
            parts = special_re.split(text)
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
