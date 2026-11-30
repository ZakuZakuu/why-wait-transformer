"""Evaluate single-layer attention-to-MLP interventions on Serial checkpoints."""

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
    if manifest.get("parallel"):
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
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0])
    parser.add_argument("--skip-heatmaps", action="store_true", help="Write only the intervention CSV")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=16)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--device", type=torch.device)
    args = parser.parse_args(argv)

    if min(args.batch_size, args.max_batches) < 1:
        parser.error("--batch-size and --max-batches must be positive")
    if not all(map(math.isfinite, args.alphas)):
        parser.error("--alphas must be finite")

    out_csv = args.out_dir / "e2_intervention.csv"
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
        alphas = list(dict.fromkeys(args.alphas))

        # At alpha=0 the selected Serial MLP stops seeing its own attention
        # output. The residual attention contribution and all weights stay fixed.
        run_e2_intervention(
            paths, load_token_bin(val_path), out_csv, batch_size=args.batch_size,
            alphas=alphas, precision=args.precision, max_batches=args.max_batches, device=args.device,
        )
        if not args.skip_heatmaps:
            for alpha in alphas:
                plot_heatmap(out_csv, args.out_dir / f"e2_heatmap_alpha_{alpha}.png", alpha=alpha)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    print(f"E2 CSV written to {out_csv}")
    if not args.skip_heatmaps:
        print(f"E2 heatmaps written to {args.out_dir}")


if __name__ == "__main__":
    main()
