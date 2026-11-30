from collections import Counter
from pathlib import Path

from why_wait.tokenizer import PRETOKEN_PATTERN, ByteBPETokenizer


def test_bpe_roundtrip_and_special_tokens(tmp_path: Path):
    corpus = [
        "Why wait? Attention and MLP in a Transformer block.<|endoftext|>",
        "Serial vs Parallel Transformer blocks under matched token budgets.",
        "你好，世界！Byte-level BPE handles UTF-8 and emoji 🚀 cleanly.",
    ] * 5
    tok = ByteBPETokenizer.train(corpus, vocab_size=300, special_tokens=("<|endoftext|>",))
    assert tok.vocab_size <= 300

    for text in corpus[:3]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text

    # Empty string boundary
    assert tok.encode("") == []
    assert tok.decode([]) == ""

    # Persistence round-trip
    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)
    sample = "Why wait?<|endoftext|>你好🚀"
    assert loaded.encode(sample) == tok.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_bpe_matches_naive_training():
    corpus = ["aaaaa bbbbb! café🙂", "aa?", "bb?", "aaaaa bbbbb!"]
    vocab_size = 320

    def chunks(text):
        return [tuple(chunk.encode("utf-8")) for chunk in PRETOKEN_PATTERN.findall(text)]

    def merge(word, pair, new_id):
        result = []
        i = 0
        while i < len(word):
            if word[i:i + 2] == pair:
                result.append(new_id)
                i += 2
            else:
                result.append(word[i])
                i += 1
        return tuple(result)

    # Reference implementation keeps every occurrence and recounts all pairs.
    words = [word for text in corpus for word in chunks(text)]
    merges = []
    for new_id in range(256, vocab_size):
        counts = Counter(pair for word in words for pair in zip(word, word[1:]))
        if not counts:
            break
        best_pair = min(counts, key=lambda pair: (-counts[pair], pair))
        merges.append(best_pair)
        words = [merge(word, best_pair, new_id) for word in words]

    tok = ByteBPETokenizer.train(corpus, vocab_size=vocab_size, special_tokens=())
    # Both (a, a) and (b, b) start with nine occurrences.
    assert merges[0] == (ord("a"), ord("a"))
    assert tok.merges == merges

    for text in [*corpus, "aaaaaa! bbbbb? café🙂 café🙂"]:
        expected = []
        for word in chunks(text):
            for new_id, pair in enumerate(merges, start=256):
                word = merge(word, pair, new_id)
            expected.extend(word)
        assert tok.encode(text) == expected


def test_add_special_token_refreshes_cached_regex():
    tok = ByteBPETokenizer(special_tokens=("<x>",))
    text = "<x>!hello<x>"
    short_id = tok.special_tokens["<x>"]
    assert tok.encode(text) == [short_id, *b"!hello", short_id]

    long_id = tok.add_special_token("<x>!")
    assert tok.encode(text) == [long_id, *b"hello", short_id]
    assert tok.encode(text, allow_special=False) == list(text.encode("utf-8"))
