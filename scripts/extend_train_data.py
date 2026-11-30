"""Extend prepared training tokens using the same ordered document source."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from array import array
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_data import END_OF_TEXT, detect_txt_format, read_jsonl, read_txt, stream_dataset
from why_wait.data import split_documents
from why_wait.tokenizer import ByteBPETokenizer


def document_source(
    args: argparse.Namespace, base_source: dict, stack: ExitStack,
) -> tuple[Iterator[str], dict]:
    input_txt = args.input_txt
    input_jsonl = args.input_jsonl
    if input_txt is None and input_jsonl is None and args.dataset is None:
        if base_source.get("type") == "txt":
            input_txt = Path(base_source["path"])
        elif base_source.get("type") == "jsonl":
            input_jsonl = Path(base_source["path"])

    if input_txt is not None:
        file = stack.enter_context(input_txt.open(encoding="utf-8"))
        txt_format = base_source.get("format") or detect_txt_format(file)
        return read_txt(file, txt_format), {"type": "txt", "path": str(input_txt), "format": txt_format}

    text_field = args.text_field or base_source.get("text_field", "text")
    if input_jsonl is not None:
        return read_jsonl(input_jsonl, text_field), {
            "type": "jsonl", "path": str(input_jsonl), "text_field": text_field,
        }

    dataset = args.dataset or base_source.get("dataset", "HuggingFaceFW/fineweb-edu")
    subset = args.subset or base_source.get("subset", "sample-10BT")
    split = args.split or base_source.get("split", "train")
    return stream_dataset(dataset, subset, split, text_field), {
        "type": "huggingface", "dataset": dataset, "subset": subset, "split": split, "text_field": text_field,
    }


def copy_verified_tokens(source: Path, destination: Path, expected_hash: str):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as src, destination.open("wb") as dst:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            dst.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"{source} does not match {source.stem}_sha256 in the base data manifest.")
    if not size or size % 2:
        raise ValueError(f"{source} must contain nonempty, whole uint16 token IDs.")
    return size // 2, digest


def encode_document(document: str, tokenizer: ByteBPETokenizer) -> bytes:
    packed = array("H", tokenizer.encode(document))
    packed.append(tokenizer.special_tokens[END_OF_TEXT])
    return packed.tobytes()


def skip_base_documents(documents: Iterator[str], base: dict, tokenizer: ByteBPETokenizer) -> set[bytes]:
    # Preparation split a prefix of non-empty source rows into train and val.
    # Skip the entire prefix, including held-out rows and any trimmed last row.
    total_docs = base["total_docs"]
    _, val_indices = split_documents(range(total_docs), val_ratio=base["val_ratio"], seed=base["seed"])
    held_out = set(val_indices)
    duplicates = set()
    digest = hashlib.sha256()
    remaining_chars = base.get("max_chars")
    skipped = 0
    for idx, document in enumerate(islice(documents, total_docs)):
        prepared_doc = document if remaining_chars is None else document[:remaining_chars]
        if not prepared_doc.strip():
            raise ValueError("Source prefix does not match the base preparation character cap.")
        if remaining_chars is not None:
            remaining_chars -= len(prepared_doc)
        if idx in held_out:
            # Replay just the held-out rows to check the supplied source order,
            # then remember their content in case they recur later in the stream.
            digest.update(encode_document(prepared_doc, tokenizer))
            duplicates.add(hashlib.sha256(prepared_doc.encode("utf-8")).digest())
            if prepared_doc != document:
                duplicates.add(hashlib.sha256(document.encode("utf-8")).digest())
        skipped += 1
    if skipped != total_docs:
        raise ValueError(f"Source ended before all {total_docs} base documents could be skipped.")
    if digest.hexdigest() != base["val_sha256"]:
        raise ValueError("Held-out documents in the source prefix do not reproduce the base val_sha256.")
    return duplicates


def extend_train_data(args: argparse.Namespace) -> dict:
    base_dir, out_dir = args.base_dir.resolve(), args.out_dir.resolve()
    if base_dir == out_dir or (out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise ValueError("--out-dir must be a new or empty directory distinct from --base-dir.")
    base = json.loads((base_dir / "data_manifest.json").read_text(encoding="utf-8"))
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    # Publish only after all input checks pass and the requested budget is met.
    with TemporaryDirectory(dir=out_dir.parent) as tmp, ExitStack() as stack:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        train_tokens, train_digest = copy_verified_tokens(
            base_dir / "train.bin", staged / "train.bin", base["train_sha256"],
        )
        val_tokens, _ = copy_verified_tokens(base_dir / "val.bin", staged / "val.bin", base["val_sha256"])
        shutil.copyfile(base_dir / "bpe.json", staged / "bpe.json")
        tokenizer = ByteBPETokenizer.load(staged / "bpe.json")

        added_docs = skipped_duplicates = 0
        source = base["source"]
        if train_tokens < args.target_train_tokens:
            rows, source = document_source(args, source, stack)
            documents = (document for document in rows if document.strip())
            held_out = skip_base_documents(documents, base, tokenizer)
            with (staged / "train.bin").open("ab") as file:
                for document in documents:
                    if hashlib.sha256(document.encode("utf-8")).digest() in held_out:
                        skipped_duplicates += 1
                        continue
                    chunk = encode_document(document, tokenizer)
                    file.write(chunk)
                    train_digest.update(chunk)
                    train_tokens += len(chunk) // 2
                    added_docs += 1
                    if train_tokens >= args.target_train_tokens:
                        break
        if train_tokens < args.target_train_tokens:
            raise ValueError(f"Source ended at {train_tokens} train tokens, below {args.target_train_tokens}.")

        manifest = {
            **base,
            "source": source,
            "total_docs": base["total_docs"] + added_docs,
            "train_docs": base["train_docs"] + added_docs,
            "train_tokens": train_tokens,
            "val_tokens": val_tokens,
            "train_sha256": train_digest.hexdigest(),
            "extension": {
                "base_dir": str(base_dir),
                "base_total_docs": base["total_docs"],
                "base_train_sha256": base["train_sha256"],
                "target_train_tokens": args.target_train_tokens,
                "added_docs": added_docs,
                "skipped_val_duplicates": skipped_duplicates,
            },
            "output_paths": {
                "tokenizer": str(out_dir / "bpe.json"),
                "train_bin": str(out_dir / "train.bin"),
                "val_bin": str(out_dir / "val.bin"),
                "manifest": str(out_dir / "data_manifest.json"),
            },
        }
        (staged / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(out_dir)
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--target-train-tokens", type=int, default=520_000_000)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input-txt", type=Path)
    source.add_argument("--input-jsonl", type=Path)
    source.add_argument("--dataset")
    parser.add_argument("--text-field")
    parser.add_argument("--subset")
    parser.add_argument("--split")
    args = parser.parse_args(argv)

    if args.target_train_tokens < 1:
        parser.error("--target-train-tokens must be positive")
    try:
        manifest = extend_train_data(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Prepared {manifest['train_tokens']} train and {manifest['val_tokens']} validation tokens.")
    print(f"Manifest written to {manifest['output_paths']['manifest']}")


if __name__ == "__main__":
    main()
