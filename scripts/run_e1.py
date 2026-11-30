"""Run matched-budget Serial and Parallel pretraining on prepared tokens."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from why_wait.data import load_token_bin
from why_wait.model import GPTModel, ModelConfig
from why_wait.train import set_seed, train_run


def training_controls(config: dict) -> dict:
    train = config["train"]
    micro_batch_size = int(train["micro_batch_size"])
    grad_accum_steps = int(train["grad_accum_steps"])
    if min(micro_batch_size, grad_accum_steps) < 1:
        raise ValueError("E1 micro_batch_size and grad_accum_steps must be positive.")
    if not any(name in train for name in ("target_tokens", "max_steps")):
        raise ValueError("Each E1 config must specify target_tokens or max_steps.")
    for name in ("target_tokens", "max_steps"):
        if name in train and int(train[name]) < 1:
            raise ValueError(f"E1 {name} must be positive.")

    lr = float(train["lr"])
    return {
        "seed": int(config.get("seed", 42)),
        "effective_batch_size": micro_batch_size * grad_accum_steps,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "target_tokens": train.get("target_tokens"),
        "max_steps": train.get("max_steps"),
        "precision": train.get("precision", "bf16"),
        "lr": lr,
        "min_lr": float(train.get("min_lr", lr * 0.1)),
        "warmup_steps": int(train.get("warmup_steps", 0)),
        "weight_decay": float(train.get("weight_decay", 0.01)),
        "grad_clip": float(train.get("grad_clip", 1.0)),
    }


def validate_parity(serial: dict, parallel: dict) -> ModelConfig:
    serial_model = ModelConfig(**serial["model"])
    parallel_model = ModelConfig(**parallel["model"])
    if serial_model.parallel is not False or parallel_model.parallel is not True:
        raise ValueError("E1 requires serial.parallel=false and parallel.parallel=true.")
    if serial_model.serial_layers is not None or parallel_model.serial_layers is not None:
        raise ValueError("Paired E1 requires uniform block routing. Use run_single.py for serial_layers.")

    # Compare resolved defaults as well as explicit settings so the block
    # wiring is the only model change. Match micro-batches too: TokenStream
    # wraps at micro-batch boundaries, and E1 evaluation uses that same size.
    serial_controls = {**asdict(serial_model), **training_controls(serial)}
    parallel_controls = {**asdict(parallel_model), **training_controls(parallel)}
    mismatches = [
        f"{name} (serial={value!r}, parallel={parallel_controls[name]!r})"
        for name, value in serial_controls.items()
        if name != "parallel" and value != parallel_controls[name]
    ]
    if mismatches:
        raise ValueError("E1 config parity mismatch: " + ", ".join(mismatches))
    return serial_model


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def override_max_steps(config: dict, max_steps: int) -> None:
    train = config["train"]
    train["max_steps"] = max_steps
    checkpoints = train.get("checkpoint_steps", [0])
    train["checkpoint_steps"] = sorted({step for step in checkpoints if step <= max_steps} | {max_steps})


def load_prepared_tokens(data_dir: Path, vocab_size: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    manifest_path = data_dir / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    tokens = {}
    hashes = {}
    for split in ("train", "val"):
        path = data_dir / f"{split}.bin"
        if path.stat().st_size % 2:
            raise ValueError(f"{path} must contain whole uint16 token IDs.")
        token_ids = load_token_bin(path)
        if not token_ids.size or token_ids.max() >= vocab_size:
            raise ValueError(f"{path} must be nonempty with token IDs below vocab_size={vocab_size}.")
        key = f"{split}_sha256"
        hashes[key] = file_sha256(path)
        if key in manifest and hashes[key] != manifest[key]:
            raise ValueError(f"{path} does not match {key} in {manifest_path}.")
        tokens[split] = token_ids
    return tokens, hashes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--serial-cfg", type=Path, default=Path("configs/e1_serial_a100.json"))
    parser.add_argument("--parallel-cfg", type=Path, default=Path("configs/e1_parallel_a100.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/e1_run"))
    parser.add_argument("--mode", choices=("both", "serial", "parallel"), default="both")
    parser.add_argument(
        "--init-weights", type=Path, nargs="?",
        help="Use this state dict. With no path, create or reuse OUT_DIR/shared_init.pt (the default).",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume-serial", type=Path)
    parser.add_argument("--resume-parallel", type=Path)
    parser.add_argument("--device", type=torch.device)
    args = parser.parse_args(argv)

    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if (args.mode == "parallel" and args.resume_serial) or (args.mode == "serial" and args.resume_parallel):
        parser.error("Resume flags must refer to a run selected by --mode.")

    out_dir = args.out_dir.resolve()
    init_path = args.init_weights.resolve() if args.init_weights else out_dir / "shared_init.pt"
    data_manifest_path = args.data_dir / "data_manifest.json"
    try:
        configs = {
            "serial": json.loads(args.serial_cfg.read_text(encoding="utf-8")),
            "parallel": json.loads(args.parallel_cfg.read_text(encoding="utf-8")),
        }
        model_cfg = validate_parity(configs["serial"], configs["parallel"])
        if args.max_steps is not None:
            for config in configs.values():
                override_max_steps(config, args.max_steps)

        tokens, hashes = load_prepared_tokens(args.data_dir, model_cfg.vocab_size)

        # Persist a single seeded CPU state dict so both variants load exactly
        # the same tensors, including when launched separately.
        if args.init_weights is None and not init_path.exists():
            out_dir.mkdir(parents=True, exist_ok=True)
            set_seed(int(configs["serial"].get("seed", 42)))
            torch.save(GPTModel(model_cfg).state_dict(), init_path)
        if not init_path.is_file():
            raise ValueError(f"Initial weights file does not exist: {init_path}")

        resume_paths = {"serial": args.resume_serial, "parallel": args.resume_parallel}
        manifests = {}
        for mode, config in configs.items():
            if args.mode in ("both", mode):
                manifests[mode] = train_run(
                    config, tokens["train"], tokens["val"], out_dir / mode,
                    init_weights_path=init_path, resume_from=resume_paths[mode], device=args.device,
                )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    summary = {
        "data_manifest_path": str(data_manifest_path.resolve()) if data_manifest_path.exists() else None,
        "data_hashes": hashes,
        "shared_init_path": str(init_path),
        "runs": manifests,
    }
    summary_path = out_dir / "e1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"E1 summary written to {summary_path}")


if __name__ == "__main__":
    main()
