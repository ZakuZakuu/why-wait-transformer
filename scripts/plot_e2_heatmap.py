"""Plot Checkpoint × Layer delta_NLL heatmap from E2 intervention CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_heatmap(csv_path: Path, out_png: Path, alpha: float = 0.0) -> None:
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if abs(float(r["alpha"]) - alpha) < 1e-6:
                rows.append(r)

    if not rows:
        raise ValueError(f"No rows found for alpha={alpha} in {csv_path}")

    steps = sorted({int(r["step"]) for r in rows})
    layers = sorted({int(r["layer"]) for r in rows})
    tok_by_step = {int(r["step"]): int(r["tokens_seen"]) for r in rows}

    mat = np.zeros((len(layers), len(steps)), dtype=np.float64)
    for r in rows:
        li = layers.index(int(r["layer"]))
        si = steps.index(int(r["step"]))
        mat[li, si] = float(r["delta_nll"])

    fig, ax = plt.subplots(figsize=(max(5.5, len(steps) * 1.1), max(3.5, len(layers) * 0.65)))
    vmax = max(abs(float(mat.min())), abs(float(mat.max())), 1e-4)
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([f"{tok_by_step[s]}\n(s={s})" for s in steps], fontsize=9)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels([f"Block {l}" for l in layers], fontsize=9)
    ax.set_xlabel("Tokens Seen (Step)")
    ax.set_ylabel("Intervened Layer")
    ax.set_title(f"E2 Sensitivity Heatmap: delta_NLL at alpha={alpha}")

    for i in range(len(layers)):
        for j in range(len(steps)):
            ax.text(j, i, f"{mat[i, j]:+.4f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("delta_NLL (nats/token)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()
    plot_heatmap(args.csv, args.out, alpha=args.alpha)
    print(f"Saved heatmap to {args.out}")


if __name__ == "__main__":
    main()
