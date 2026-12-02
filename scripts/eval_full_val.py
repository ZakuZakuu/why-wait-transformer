"""Audit checkpoint NLL on the validation prefix, disjoint tail, and full stream."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from why_wait.data import load_token_bin
from why_wait.model import GPTModel, ModelConfig
from why_wait.train import evaluate_nll


def checkpoint_arg(value: str) -> tuple[str, Path]:
    label, sep, path = value.partition("=")
    if not (label and sep and path):
        raise argparse.ArgumentTypeError("expected label=path/to/ckpt.pt")
    return label, Path(path)


def load_model(path: Path, device: torch.device) -> GPTModel:
    # Deserialize the training payload on CPU so optimizer state stays off the GPU.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = GPTModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device)


def evaluate_slices(
    model: GPTModel,
    slices: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
    precision: str,
) -> dict[str, dict[str, int | float]]:
    stride = batch_size * model.cfg.context_length
    metrics = {}
    for name, tokens in slices.items():
        tokens_evaluated = ((len(tokens) - 1) // stride) * stride
        if tokens_evaluated < stride:
            raise ValueError(f"{name} needs at least {stride} target tokens for one batch")
        nll = evaluate_nll(model, tokens, batch_size, device, precision=precision, max_batches=None)
        metrics[name] = {
            "tokens_evaluated": tokens_evaluated,
            "nll": nll,
            "ppl": math.exp(min(nll, 20.0)),
        }
    return metrics


def evaluate_alpha_check(
    path: Path,
    slices: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
    precision: str,
) -> dict:
    model = load_model(path, device)
    if not model.blocks or any(block.parallel for block in model.blocks):
        raise ValueError(f"--alpha-check-ckpt requires a Serial checkpoint with Block 0: {path}")

    baselines = evaluate_slices(model, slices, batch_size, device, precision)
    sweep = {}
    for name, tokens in slices.items():
        baseline = baselines[name]
        baseline_nll = baseline["nll"]
        rows = []
        # At alpha=0, Block 0's MLP loses the attention input. Alpha=1
        # restores the ordinary Serial input and gives a no-op comparison.
        for alpha in (0.0, 0.1, 0.5, 1.0):
            intervened_nll = evaluate_nll(
                model, tokens, batch_size, device, precision=precision,
                max_batches=None, layer_alphas={0: alpha},
            )
            rows.append({
                "alpha": alpha,
                "baseline_nll": baseline_nll,
                "intervened_nll": intervened_nll,
                "delta_nll": intervened_nll - baseline_nll,
            })
        sweep[name] = {"tokens_evaluated": baseline["tokens_evaluated"], "alphas": rows}
    return {"path": str(path), "layer": 0, "slices": sweep}


def print_summary(checkpoints: list[dict], alpha_check: dict | None) -> None:
    width = max(len("Checkpoint"), *(len(ckpt["label"]) for ckpt in checkpoints))
    print(f"{'Checkpoint':<{width}}  {'Slice':<13}  {'Targets':>12}  {'NLL':>11}  {'PPL':>13}")
    for checkpoint in checkpoints:
        for name, metrics in checkpoint["slices"].items():
            print(f"{checkpoint['label']:<{width}}  {name:<13}  {metrics['tokens_evaluated']:>12,}"
                  f"  {metrics['nll']:>11.6f}  {metrics['ppl']:>13.6g}")

    if alpha_check is not None:
        print(f"\nBlock 0 alpha check ({alpha_check['path']})")
        print(f"{'Slice':<13}  {'Alpha':>5}  {'Baseline NLL':>13}  {'Intervened NLL':>14}  {'Delta NLL':>12}")
        for name, metrics in alpha_check["slices"].items():
            for row in metrics["alphas"]:
                print(f"{name:<13}  {row['alpha']:>5.1f}  {row['baseline_nll']:>13.6f}"
                      f"  {row['intervened_nll']:>14.6f}  {row['delta_nll']:>+12.6f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data-dir", type=Path)
    data.add_argument("--val-bin", type=Path)
    parser.add_argument("--checkpoints", nargs="+", required=True, type=checkpoint_arg, metavar="LABEL=PATH")
    parser.add_argument("--out-json", type=Path, default=Path("results/full_val_audit/full_val_summary.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prefix-tokens", type=int, default=262144)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--alpha-check-ckpt", type=Path)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.prefix_tokens) < 1:
        parser.error("--batch-size and --prefix-tokens must be positive")

    device = args.device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_path = args.val_bin if args.val_bin is not None else args.data_dir / "val.bin"
    try:
        val_tokens = load_token_bin(val_path)
        if args.prefix_tokens >= len(val_tokens) - 1:
            raise ValueError("--prefix-tokens must leave targets for disjoint_tail")

        # Training evaluations repeatedly score a fixed 262k-target prefix.
        # The tail tests whether checkpoint comparisons and intervention effects
        # persist on held-out targets beyond that prefix. The boundary token is
        # the last prefix target and the first tail input, so targets are disjoint.
        slices = {
            "prefix": val_tokens[:args.prefix_tokens + 1],
            "disjoint_tail": val_tokens[args.prefix_tokens:],
            "full_val": val_tokens,
        }
        checkpoints = []
        for label, path in args.checkpoints:
            metrics = evaluate_slices(load_model(path, device), slices, args.batch_size, device, args.precision)
            checkpoints.append({"label": label, "path": str(path), "slices": metrics})

        alpha_check = None
        if args.alpha_check_ckpt is not None:
            alpha_check = evaluate_alpha_check(
                args.alpha_check_ckpt,
                {name: slices[name] for name in ("prefix", "disjoint_tail")},
                args.batch_size, device, args.precision,
            )

        summary = {
            "val_bin": str(val_path),
            "prefix_tokens": args.prefix_tokens,
            "batch_size": args.batch_size,
            "device": str(device),
            "precision": args.precision,
            "checkpoints": checkpoints,
            "alpha_check": alpha_check,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print_summary(checkpoints, alpha_check)
    print(f"\nSummary written to {args.out_json}")


if __name__ == "__main__":
    main()
