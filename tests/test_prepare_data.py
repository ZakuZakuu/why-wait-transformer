import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from why_wait.data import array_sha256, load_token_bin, split_documents
from why_wait.tokenizer import ByteBPETokenizer


END_OF_TEXT = "<|endoftext|>"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"


@pytest.fixture(scope="module")
def prepare_main():
    return runpy.run_path(str(SCRIPT))["main"]


@pytest.mark.parametrize(
    ("text", "docs", "txt_format"),
    [
        ("\nalpha alpha\nbeta beta\n你好 🚀\n", ["alpha alpha", "beta beta", "你好 🚀"], "lines"),
        (
            "alpha\nalpha alpha\n\nbeta beta\n\n你好 🚀\n",
            ["alpha\nalpha alpha", "beta beta", "你好 🚀"],
            "paragraphs",
        ),
    ],
)
def test_prepare_local_txt(prepare_main, tmp_path, text, docs, txt_format):
    source = tmp_path / "corpus.txt"
    source.write_text(text, encoding="utf-8")
    out_dir = tmp_path / "prepared"
    prepare_main([
        "--input-txt", str(source), "--out-dir", str(out_dir),
        "--vocab-size", "270", "--bpe-max-chars", "0",
    ])

    manifest_path = out_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source"] == {"type": "txt", "path": str(source), "format": txt_format}
    assert manifest["seed"] == 42
    assert manifest["total_docs"] == len(docs)
    paths = {name: Path(path) for name, path in manifest["output_paths"].items()}
    assert paths == {
        "tokenizer": out_dir / "bpe.json",
        "train_bin": out_dir / "train.bin",
        "val_bin": out_dir / "val.bin",
        "manifest": manifest_path,
    }

    train_docs, val_docs = split_documents(docs, val_ratio=0.02, seed=42)
    assert manifest["bpe_train_chars"] == sum(map(len, train_docs))
    tokenizer = ByteBPETokenizer.load(paths["tokenizer"])
    expected = ByteBPETokenizer.train(train_docs, vocab_size=270)
    assert tokenizer.merges == expected.merges
    assert manifest["vocab_size"] == tokenizer.vocab_size <= 270

    for split, split_docs in (("train", train_docs), ("val", val_docs)):
        path = paths[f"{split}_bin"]
        tokens = load_token_bin(path)
        assert manifest[f"{split}_docs"] == len(split_docs)
        assert manifest[f"{split}_tokens"] == len(tokens)
        assert path.stat().st_size == 2 * len(tokens)
        assert manifest[f"{split}_sha256"] == array_sha256(tokens.astype(np.uint16))
        assert tokenizer.decode(tokens) == "".join(doc + END_OF_TEXT for doc in split_docs)
        assert list(tokens).count(tokenizer.special_tokens[END_OF_TEXT]) == len(split_docs)


def test_prepare_jsonl_reproduces_hashes_with_caps(prepare_main, tmp_path):
    source = tmp_path / "corpus.jsonl"
    rows = ["aaaa", "bbbb", "cccccc"]
    source.write_text(
        "\n".join(json.dumps({"body": text}) for text in rows) + "\ninvalid trailing JSON",
        encoding="utf-8",
    )
    manifests = []
    for name in ("first", "second"):
        out_dir = tmp_path / name
        prepare_main([
            "--input-jsonl", str(source), "--text-field", "body", "--out-dir", str(out_dir),
            "--max-chars", "11", "--bpe-max-chars", "5",
            "--vocab-size", "265", "--val-ratio", "0.3", "--seed", "7",
        ])
        manifests.append(json.loads((out_dir / "data_manifest.json").read_text(encoding="utf-8")))

    first, second = manifests
    assert first["source"] == {"type": "jsonl", "path": str(source), "text_field": "body"}
    assert first["seed"] == 7
    assert first["total_docs"] == 3
    assert first["bpe_train_chars"] == 5
    train_docs, val_docs = split_documents(["aaaa", "bbbb", "ccc"], val_ratio=0.3, seed=7)
    tokenizer = ByteBPETokenizer.load(first["output_paths"]["tokenizer"])
    bpe_docs = [train_docs[0], train_docs[1][:5 - len(train_docs[0])]]
    assert tokenizer.merges == ByteBPETokenizer.train(bpe_docs, vocab_size=265).merges
    for split, docs in (("train", train_docs), ("val", val_docs)):
        assert first[f"{split}_sha256"] == second[f"{split}_sha256"]
        tokens = load_token_bin(first["output_paths"][f"{split}_bin"])
        assert tokenizer.decode(tokens) == "".join(doc + END_OF_TEXT for doc in docs)


def test_prepare_reuses_tokenizer(prepare_main, tmp_path, monkeypatch):
    input_tokenizer_path = tmp_path / "existing.json"
    tokenizer = ByteBPETokenizer.train(["xyxyxy xyxyxy"], vocab_size=265)
    tokenizer.save(input_tokenizer_path)

    def forbid_training(*args, **kwargs):
        pytest.fail("Reusing a tokenizer should skip BPE training")

    monkeypatch.setattr(ByteBPETokenizer, "train", forbid_training)
    source = tmp_path / "corpus.txt"
    docs = ["alpha alpha", "xyxyxy", "beta beta"]
    source.write_text("\n".join(docs), encoding="utf-8")
    out_dir = tmp_path / "reuse"
    prepare_main([
        "--input-txt", str(source), "--out-dir", str(out_dir),
        "--tokenizer-path", str(input_tokenizer_path), "--vocab-size", "257",
    ])

    assert (out_dir / "bpe.json").read_bytes() == input_tokenizer_path.read_bytes()
    manifest = json.loads((out_dir / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["vocab_size"] == tokenizer.vocab_size > 257
    assert manifest["reused_tokenizer_path"] == str(input_tokenizer_path)
    assert manifest["bpe_train_chars"] == 0
    train_docs, val_docs = split_documents(docs, val_ratio=0.02, seed=42)
    for split, split_docs in (("train", train_docs), ("val", val_docs)):
        tokens = load_token_bin(out_dir / f"{split}.bin")
        assert tokens.tolist() == tokenizer.encode("".join(doc + END_OF_TEXT for doc in split_docs))


def test_prepare_streams_default_dataset_up_to_doc_cap(prepare_main, tmp_path, monkeypatch):
    datasets = ModuleType("datasets")

    def load_dataset(dataset, *, name, split, streaming):
        assert dataset == "HuggingFaceFW/fineweb-edu"
        assert name == "sample-10BT"
        assert split == "train"
        assert streaming is True
        yield {"text": "alpha"}
        yield {"text": " "}
        yield {"text": "beta"}
        pytest.fail("The document cap should stop consumption of the stream")

    datasets.load_dataset = load_dataset
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    prepare_main(["--max-docs", "2", "--vocab-size", "257", "--out-dir", str(tmp_path)])

    manifest = json.loads((tmp_path / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == {
        "type": "huggingface", "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT", "split": "train", "text_field": "text",
    }
    assert manifest["train_docs"] == manifest["val_docs"] == 1
