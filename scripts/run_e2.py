"""Evaluate single-layer attention-to-MLP interventions on checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from plot_e2_heatmap import plot_heatmap
from why_wait.data import load_token_bin
from why_wait.eval_intervene import run_e2_intervention


def manifest_checkpoints(run_dir: Path) -> list[Path]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("parallel") and not manifest.get("config", {}).get("model", {}).get("serial_layers"):
        raise ValueError("E2 requires a Serial run manifest.")

    paths = []
    for checkpoint in sorted(manifest["checkpoints"], key=lambda entry: int(entry["step"])):
        path = Path(checkpoint["path"])
        # A run copied from the training server can still resolve checkpoints
        # whose original absolute paths are absent on the evaluation machine.
        candidates = (run_dir / path, path, run_dir / "checkpoints" / path.name)
        paths.append(next((candidate for candidate in candidates if candidate.is_file()), path))
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--serial-run-dir", type=Path)
    checkpoints.add_argument("--checkpoint-dir", type=Path)
    checkpoints.add_argument("--checkpoints", nargs="+", type=Path)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--data-dir", type=Path)
    data.add_argument("--val-bin", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/e2_run"))
    parser.add_argument("--alphas", nargs="+", type=float)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--resample", dest="mode", action="store_const", const="resample",
                          help="Give the Serial MLP another sequence's attention output")
    controls.add_argument("--reverse-injection", dest="mode", action="store_const", const="reverse_injection",
                          help="Give the Parallel MLP its own attention output at alpha=1 by default")
    parser.set_defaults(mode="alpha")
    parser.add_argument("--skip-heatmaps", action="store_true", help="Write only the intervention CSV")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", type=torch.device)
    args = parser.parse_args(argv)

    if min(args.batch_size, args.max_batches) < 1:
        parser.error("--batch-size and --max-batches must be positive")
    if args.mode == "resample" and args.alphas is not None:
        parser.error("--resample cannot be combined with --alphas")
    alphas = list(dict.fromkeys(args.alphas or ([0.0] if args.mode == "alpha" else [1.0])))
    if not all(map(math.isfinite, alphas)):
        parser.error("--alphas must be finite")

    stem = "intervention" if args.mode == "alpha" else args.mode
    out_csv = args.out_dir / f"e2_{stem}.csv"
    try:
        if args.checkpoints is not None:
            paths = args.checkpoints
        elif args.serial_run_dir is not None:
            paths = manifest_checkpoints(args.serial_run_dir)
        else:
            paths = sorted(args.checkpoint_dir.glob("step_*.pt"), key=lambda p: int(p.stem[5:]))
        if not paths:
            raise ValueError("No E2 checkpoints found.")
        val_path = args.val_bin if args.val_bin is not None else args.data_dir / "val.bin"
        # At alpha=0 the selected Serial MLP stops seeing its own attention
        # output. The residual attention contribution and all weights stay fixed.
        run_e2_intervention(
            paths, load_token_bin(val_path), out_csv, batch_size=args.batch_size,
            alphas=None if args.mode == "resample" else alphas,
            precision=args.precision, max_batches=args.max_batches, device=args.device, mode=args.mode,
        )
        if not args.skip_heatmaps:
            for alpha in alphas:
                name = f"alpha_{alpha}" if args.mode == "alpha" else f"{args.mode}_alpha_{alpha}"
                plot_heatmap(out_csv, args.out_dir / f"e2_heatmap_{name}.png", alpha=alpha)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    print(f"E2 CSV written to {out_csv}")
    if not args.skip_heatmaps:
        print(f"E2 heatmaps written to {args.out_dir}")


if __name__ == "__main__":
    main()
