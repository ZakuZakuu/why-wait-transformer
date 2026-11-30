from pathlib import Path
from why_wait.tokenizer import ByteBPETokenizer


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
