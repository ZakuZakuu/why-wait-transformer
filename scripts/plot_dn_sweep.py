"""Tokens-per-parameter sweep (Amendment 3): tuned Parallel - Serial NLL gap vs D/N.

Reads committed full-validation JSONs (disjoint-tail NLL) and the per-arm lr selections,
writes `results/phase4/dn_sweep_points.csv` and `results/phase4/fig_dn_sweep.{png,pdf}`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

N_PARAMS = {256: 8_524_032, 512: 29_893_120, 768: 64_107_264}
COLORS = {256: "#257de0", 512: "#f47230", 768: "#00b894"}  # validated categorical slots 1-3
MARKERS = {256: "o", 512: "s", 768: "^"}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def tail_nll(path: Path) -> dict[str, float]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {c["label"]: c["slices"]["disjoint_tail"]["nll"] for c in doc["checkpoints"]}


def collect(results: Path) -> list[dict]:
    """Return one row per (size, budget, seed) with tuned Serial and Parallel tail NLL."""
    rows: list[dict] = []

    def add(width: int, budget_m: int, seed: int, serial: float, parallel: float, source: str) -> None:
        rows.append({"d_model": width, "budget_m": budget_m, "seed": seed,
                     "tokens_per_param": budget_m * 1e6 / N_PARAMS[width],
                     "serial": serial, "parallel": parallel, "gap": parallel - serial, "source": source})

    # Phase 4 cells, at the lr selected per arm on seed 42 (selections.tsv).
    phase4 = results / "phase4"
    selected = {}
    for line in (phase4 / "selections.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        cell, arm, lr = line.split("\t")
        selected[cell, arm] = lr
    nll = {}
    for path in phase4.glob("full_val_*.json"):
        nll.update(tail_nll(path))
    for cell in sorted({cell for cell, _ in selected}):
        width, budget = map(int, re.fullmatch(r"d(\d+)_(\d+)m", cell).groups())
        for seed in (42, 123):
            serial = nll[f"{cell}_lr{selected[cell, 'serial']}_seed{seed}_serial"]
            parallel = nll[f"{cell}_lr{selected[cell, 'parallel']}_seed{seed}_parallel"]
            add(width, budget, seed, serial, parallel, "phase4")

    # Earlier tuned points.
    width_fv = tail_nll(results / "phase3/full_val_width.json")
    for width, lr in ((256, "4.8e-3"), (768, "1.2e-3")):
        for seed in (42, 123):
            add(width, 100, seed, width_fv[f"width_d{width}_lr{lr}_seed{seed}_serial"],
                width_fv[f"width_d{width}_lr{lr}_seed{seed}_parallel"], "phase3 width sweep")
    grid = tail_nll(results / "phase2_tuning_grid/full_val_summary_ext.json")
    add(512, 100, 42, grid["lr1.2e-3_w300_serial"], grid["lr2.4e-3_w300_seed42_parallel"], "phase2 grid")
    add(512, 100, 123, grid["lr1.2e-3_w300_seed123_serial"], grid["lr2.4e-3_w300_seed123_parallel"], "phase2 grid")
    long_serial = tail_nll(results / "e1_500m_tuned_full_val.json")
    long_parallel = tail_nll(results / "phase3/full_val_500m.json")  # lr 1.2e-3 = P_best by prefix (Amendment 2)
    for seed in (42, 123):
        add(512, 500, seed, long_serial[f"500m_tuned_s{seed}_serial"],
            long_parallel[f"e1_500m_parallel_lr1.2e-3_seed{seed}"], "slurm13 + phase3 500M")
    return sorted(rows, key=lambda r: (r["d_model"], r["budget_m"], r["seed"]))


def plot(rows: list[dict], out_stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    zoom = (-0.10, 0.05)
    for ax, ylim in zip(axes, (None, zoom)):
        ax.axhline(0, color=MUTED, lw=1, zorder=1)
        for width in (256, 512, 768):
            pts = [r for r in rows if r["d_model"] == width]
            budgets = sorted({r["budget_m"] for r in pts})
            xs = [budget * 1e6 / N_PARAMS[width] for budget in budgets]
            means = [sum(r["gap"] for r in pts if r["budget_m"] == b) / 2 for b in budgets]
            ax.plot(xs, means, color=COLORS[width], lw=2, marker=MARKERS[width], ms=7,
                    mec="white", mew=1.2, zorder=3, label=f"d{width} ({N_PARAMS[width] / 1e6:.1f}M params)")
            ax.scatter([r["tokens_per_param"] for r in pts], [r["gap"] for r in pts], s=18,
                       facecolors="none", edgecolors=COLORS[width], lw=1, zorder=2)
        ax.set_xscale("log")
        ax.set_xticks([2, 5, 10, 20, 50])
        ax.set_xticklabels(["2", "5", "10", "20", "50"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("training tokens per parameter (D/N, log scale)")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel("tuned Parallel − Serial val NLL\n(< 0: Parallel better)")
    axes[0].set_title("All budgets", loc="left", fontsize=10, color=TEXT)
    axes[1].set_title(f"Zoom: y in [{zoom[0]}, +{zoom[1]}]", loc="left", fontsize=10, color=TEXT)
    axes[1].text(0.98, 0.96, "Serial better ↑", transform=axes[1].transAxes, ha="right", va="top", color=MUTED)
    axes[1].text(0.98, 0.04, "Parallel better ↓", transform=axes[1].transAxes, ha="right", va="bottom", color=MUTED)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Tuned Parallel − Serial validation NLL vs. tokens per parameter", x=0.01, ha="left",
                 fontsize=12, color=TEXT)
    fig.text(0.01, -0.06, "Filled: mean of seeds 42 and 123; hollow: individual seeds. lr tuned per arm and cell "
             "(Amendments 1–3); disjoint 2.44M-token validation tail.\nScope: 8.5M–64M parameters, 25M–500M tokens, "
             "single A100. Not extrapolated to modern LLM regimes (D/N in the hundreds to thousands).",
             ha="left", va="top", fontsize=8, color=MUTED)
    for suffix in (".png", ".pdf"):
        fig.savefig(out_stem.with_suffix(suffix), dpi=200, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    rows = collect(args.results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "dn_sweep_points.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.out_dir / "fig_dn_sweep")


if __name__ == "__main__":
    main()
