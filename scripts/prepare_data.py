"""Prepare document-level train and validation token streams for E1."""

from __future__ import annotations

import argparse
import json
from array import array
from itertools import groupby
from pathlib import Path
from typing import Iterable, Iterator, TextIO

from why_wait.data import save_token_bin, split_documents
from why_wait.tokenizer import ByteBPETokenizer


END_OF_TEXT = "<|endoftext|>"
MAX_VOCAB_SIZE = 65535


def detect_txt_format(file: TextIO) -> str:
    """Look for an internal blank line, then rewind to read the documents."""
    seen_text = False
    seen_separator = False
    for line in file:
        if line.strip():
            if seen_separator:
                file.seek(0)
                return "paragraphs"
            seen_text = True
        elif seen_text:
            seen_separator = True
    file.seek(0)
    return "lines"


def read_txt(file: TextIO, txt_format: str) -> Iterator[str]:
    if txt_format == "lines":
        yield from (line.rstrip("\n") for line in file if line.strip())
    else:
        for has_text, lines in groupby(file, key=lambda line: bool(line.strip())):
            if has_text:
                yield "".join(lines).rstrip("\n")


def read_jsonl(path: Path, text_field: str) -> Iterator[str]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
                    raise ValueError(f"expected a string in field {text_field!r}")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield row[text_field]


def stream_dataset(dataset: str, subset: str, split: str, text_field: str) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        if exc.name != "datasets":
            raise
        raise ValueError("Install why-wait[data] to stream a Hugging Face dataset.") from exc

    for row in load_dataset(dataset, name=subset, split=split, streaming=True):
        text = row.get(text_field)
        if not isinstance(text, str):
            raise ValueError(f"Dataset rows must have a string in field {text_field!r}")
        yield text


def take_documents(
    documents: Iterable[str], max_docs: int | None, max_chars: int | None
) -> Iterator[str]:
    """Take a prefix in source order, trimming the last document if needed."""
    doc_count = 0
    char_count = 0
    for document in documents:
        if not document.strip():
            continue
        if max_chars is not None:
            document = document[: max_chars - char_count]
        if document.strip():
            yield document
            doc_count += 1
        char_count += len(document)
        if doc_count == max_docs or char_count == max_chars:
            break


def encode_and_save(
    documents: Iterable[str], tokenizer: ByteBPETokenizer, path: Path
) -> tuple[int, str]:
    # A packed buffer keeps two bytes per token in memory, just like the .bin
    # file. The save helper hashes those bytes so paired runs can check that
    # their token streams contain exactly the same IDs in the same order.
    tokens = array("H")
    end_of_text_id = tokenizer.special_tokens[END_OF_TEXT]
    for document in documents:
        tokens.extend(tokenizer.encode(document))
        tokens.append(end_of_text_id)
    return len(tokens), save_token_bin(tokens, path)


def prepare_data(args: argparse.Namespace) -> dict:
    if args.input_txt is not None:
        with args.input_txt.open(encoding="utf-8") as file:
            txt_format = args.txt_format
            if txt_format == "auto":
                txt_format = detect_txt_format(file)
            rows = read_txt(file, txt_format)
            documents = list(take_documents(rows, args.max_docs, args.max_chars))
        source = {"type": "txt", "path": str(args.input_txt), "format": txt_format}
    else:
        if args.input_jsonl is not None:
            rows = read_jsonl(args.input_jsonl, args.text_field)
            source = {"type": "jsonl", "path": str(args.input_jsonl), "text_field": args.text_field}
        else:
            rows = stream_dataset(args.dataset, args.subset, args.split, args.text_field)
            source = {
                "type": "huggingface",
                "dataset": args.dataset,
                "subset": args.subset,
                "split": args.split,
                "text_field": args.text_field,
            }
        documents = list(take_documents(rows, args.max_docs, args.max_chars))

    if len(documents) < 2:
        raise ValueError("At least two non-empty documents are required for a train/val split.")

    # Split whole documents before fitting BPE so held-out text contributes
    # neither to the learned merges nor to the language model's training stream.
    train_docs, val_docs = split_documents(documents, val_ratio=args.val_ratio, seed=args.seed)
    bpe_train_chars = 0
    if args.tokenizer_path is None:
        # Counting pairs repeatedly is CPU-intensive. A fixed training prefix
        # bounds that cost at the expense of observing fewer rare byte pairs.
        # The cap applies only to fitting BPE. Encoding still uses every document.
        bpe_docs = list(take_documents(train_docs, None, args.bpe_max_chars or None))
        bpe_train_chars = sum(map(len, bpe_docs))
        tokenizer = ByteBPETokenizer.train(
            bpe_docs, vocab_size=args.vocab_size, special_tokens=(END_OF_TEXT,)
        )
    else:
        tokenizer = ByteBPETokenizer.load(args.tokenizer_path)
        tokenizer.add_special_token(END_OF_TEXT)
    assert tokenizer.vocab_size <= MAX_VOCAB_SIZE, "Tokenizer vocabulary exceeds 65535 entries"

    tokenizer_path = args.out_dir / "bpe.json"
    train_path = args.out_dir / "train.bin"
    val_path = args.out_dir / "val.bin"
    manifest_path = args.out_dir / "data_manifest.json"

    tokenizer.save(tokenizer_path)
    train_tokens, train_sha256 = encode_and_save(train_docs, tokenizer, train_path)
    val_tokens, val_sha256 = encode_and_save(val_docs, tokenizer, val_path)
    manifest = {
        "source": source,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "max_docs": args.max_docs,
        "max_chars": args.max_chars,
        "total_docs": len(documents),
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "vocab_size": tokenizer.vocab_size,
        "bpe_train_chars": bpe_train_chars,
        "reused_tokenizer_path": str(args.tokenizer_path) if args.tokenizer_path else None,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_sha256": train_sha256,
        "val_sha256": val_sha256,
        "output_paths": {
            "tokenizer": str(tokenizer_path),
            "train_bin": str(train_path),
            "val_bin": str(val_path),
            "manifest": str(manifest_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    local_source = parser.add_mutually_exclusive_group()
    local_source.add_argument("--input-txt", type=Path, help="Read documents from a UTF-8 text file")
    local_source.add_argument("--input-jsonl", type=Path, help="Read documents from a UTF-8 JSONL file")
    parser.add_argument(
        "--txt-format", choices=("auto", "lines", "paragraphs"), default="auto",
        help="Auto uses paragraphs when it finds an internal blank line (default: auto)",
    )
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--subset", default="sample-10BT")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-field", default="text", help="Text field for JSONL or dataset rows")
    parser.add_argument("--max-docs", type=int, help="Keep at most this many non-empty documents")
    parser.add_argument("--max-chars", type=int, help="Cap corpus characters, trimming the last document")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument(
        "--bpe-max-chars", type=int, default=2_000_000,
        help="Cap characters used to fit BPE (default: 2000000, 0 uses all training text)",
    )
    parser.add_argument("--tokenizer-path", type=Path, help="Reuse merges from an existing BPE JSON file")
    parser.add_argument("--out-dir", type=Path, default=Path("data/prepared"))
    args = parser.parse_args(argv)

    if args.max_docs is not None and args.max_docs < 1:
        parser.error("--max-docs must be positive")
    if args.max_chars is not None and args.max_chars < 1:
        parser.error("--max-chars must be positive")
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    if args.seed < 0 or args.bpe_max_chars < 0:
        parser.error("--seed and --bpe-max-chars must be non-negative")
    if args.tokenizer_path is None and not 257 <= args.vocab_size <= MAX_VOCAB_SIZE:
        parser.error(f"--vocab-size must be between 257 and {MAX_VOCAB_SIZE}")

    try:
        manifest = prepare_data(args)
    except (OSError, ValueError, AssertionError) as exc:
        parser.error(str(exc))
    print(f"Prepared {manifest['train_tokens']} train and {manifest['val_tokens']} validation tokens.")
    print(f"Manifest written to {manifest['output_paths']['manifest']}")


if __name__ == "__main__":
    main()
