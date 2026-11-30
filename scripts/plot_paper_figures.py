"""Render the E1–E3 report figures from local experiment artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLUE = "#0072B2"
ORANGE = "#B84B00"
GREEN = "#00775F"
INK = "#202B36"
MUTED = "#526171"
GRID = "#DAE0E6"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.axisbelow": True,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": GRID,
    "grid.linewidth": 0.65,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
}


def load_e1(dirs):
    curves = {"serial": [], "parallel": []}
    final_ppl = {"serial": [], "parallel": []}
    checkpoints = None
    for directory in dirs:
        for variant in curves:
            path = directory / variant / "metrics.jsonl"
            with path.open(encoding="utf-8") as handle:
                records = (json.loads(line) for line in handle if line.strip())
                rows = [row for row in records if "val_nll" in row]
            rows.sort(key=lambda row: row["step"])
            grid = [(row["step"], row["tokens_seen"]) for row in rows]
            if len(grid) < 2 or any(
                step1 >= step2 or tokens1 >= tokens2
                for (step1, tokens1), (step2, tokens2) in zip(grid, grid[1:])
            ):
                raise ValueError(f"Expected increasing validation checkpoints in {path}")
            if checkpoints is None:
                checkpoints = grid
            if grid != checkpoints:
                raise ValueError(f"E1 validation steps and token counts must match across runs: {path}")
            curves[variant].append([row["val_nll"] for row in rows])
            final = rows[-1]
            final_ppl[variant].append(final.get("val_ppl", math.exp(final["val_nll"])))
    steps, tokens = np.asarray(checkpoints).T
    return steps, tokens / 1e6, np.asarray(curves["serial"]), np.asarray(curves["parallel"]), final_ppl


def plot_curve(ax, x, runs, color, *, linestyle="-", marker="o", label=None):
    if runs.shape[0] > 1:
        ax.fill_between(x, runs.min(axis=0), runs.max(axis=0), color=color, alpha=0.16, linewidth=0)
    ax.plot(
        x, runs.mean(axis=0), color=color, linestyle=linestyle, marker=marker,
        markersize=3.8, linewidth=1.7, label=label,
    )


def plot_e1(dirs, out):
    steps, tokens, serial, parallel, final_ppl = load_e1(dirs)
    shown = steps >= 250
    if shown.sum() < 2:
        shown = np.ones(steps.shape, dtype=bool)

    fig, (loss_ax, gap_ax) = plt.subplots(1, 2, figsize=(10.0, 3.85), layout="constrained")
    loss_ax.set_title("A  Validation loss", loc="left")
    loss_ax.set(xlabel="Tokens seen (M)", ylabel="Validation NLL")
    gap_ax.set_title("B  Validation loss gap", loc="left")
    gap_ax.set(
        xlabel="Tokens seen (M)",
        ylabel="Parallel − Serial validation NLL",
    )
    for ax in (loss_ax, gap_ax):
        ax.grid(axis="y")
        ax.xaxis.set_major_locator(MaxNLocator(6))
    gap_ax.axhline(0, color=MUTED, linewidth=0.9, linestyle="--")

    late = shown & (tokens >= tokens[-1] - 0.26 * (tokens[-1] - tokens[0]))
    if late.sum() < 2:
        late = shown.copy()
    inset = loss_ax.inset_axes([0.55, 0.37, 0.41, 0.38])
    inset.set_title("Final evaluations", fontsize=8, fontweight="normal", pad=4)
    inset.grid(axis="y")
    inset.spines[["top", "right"]].set_visible(True)
    inset.tick_params(labelsize=7, length=2)
    inset.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
    inset.yaxis.set_major_locator(MaxNLocator(4))
    inset.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))

    for name, runs, color, linestyle, marker in (
        ("serial", serial, BLUE, "-", "o"),
        ("parallel", parallel, ORANGE, "--", "s"),
    ):
        label = f"{name.title()}  {runs[:, -1].mean():.3f}  /  {np.mean(final_ppl[name]):.2f}"
        plot_curve(loss_ax, tokens[shown], runs[:, shown], color, linestyle=linestyle, marker=marker, label=label)
        plot_curve(inset, tokens[late], runs[:, late], color, linestyle=linestyle, marker=marker)
    loss_ax.legend(loc="upper right", title="Final NLL / PPL", title_fontsize=8)
    loss_ax.set_xlim(left=tokens[shown][0] - 0.015 * np.ptp(tokens))
    inset.margins(x=0.08, y=0.14)

    gaps = parallel - serial
    gap = gaps.mean(axis=0)
    plot_curve(gap_ax, tokens, gaps, GREEN)
    early = np.flatnonzero(steps > 0)[0]
    for index, offset, alignment in ((early, (13, 8), "left"), (-1, (-2, -13), "right")):
        gap_ax.annotate(
            f"{gap[index]:+.3f}", (tokens[index], gap[index]),
            xytext=offset, textcoords="offset points", ha=alignment,
            va="bottom" if offset[1] > 0 else "top", color=GREEN, fontweight="bold",
        )
    if gap[early] < gap[-1] < 0:
        reduction = 100 * (1 - gap[-1] / gap[early])
        gap_ax.text(
            0.97, 0.31, f"Gap magnitude fell {reduction:.1f}%\nby {tokens[-1]:.3g}M tokens",
            transform=gap_ax.transAxes, ha="right", va="center", color=GREEN,
        )
    if len(dirs) > 1:
        gap_ax.text(
            0.98, 0.04, f"{len(dirs)} seeds · mean and min–max",
            transform=gap_ax.transAxes, ha="right", color=MUTED, fontsize=8,
        )
    return save(fig, out / "fig1_e1_loss_and_gap.png")


def load_e2(dirs):
    alphas = (0.0, 0.5)
    matrices = []
    reference_steps = None
    for directory in dirs:
        path = directory / "e2_intervention.csv"
        values = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                alpha = float(row["alpha"])
                if alpha in alphas:
                    key = (alpha, int(row["layer"]), int(row["step"]))
                    if key in values:
                        raise ValueError(f"Duplicate E2 result {key} in {path}")
                    values[key] = float(row["delta_nll"])
        steps = sorted({key[2] for key in values})
        layers = sorted({key[1] for key in values})
        if not steps or layers != list(range(8)):
            raise ValueError(f"Expected E2 checkpoints for blocks 0–7 in {path}")
        if reference_steps is not None and steps != reference_steps:
            raise ValueError(f"E2 checkpoint steps must match across runs: {path}")
        reference_steps = steps
        try:
            matrices.append([
                [[values[alpha, layer, step] for step in steps] for layer in layers]
                for alpha in alphas
            ])
        except KeyError as exc:
            raise ValueError(f"Missing E2 result {exc.args[0]} in {path}") from exc
    return steps, layers, np.mean(matrices, axis=0)


def draw_heatmap(fig, ax, steps, layers, values, labels):
    im = ax.imshow(
        values, aspect="auto", interpolation="nearest", cmap="cividis_r",
        vmin=min(0, values.min()), vmax=max(1e-4, values.max()),
    )
    ax.set_xticks(range(len(steps)), [str(step) for step in steps], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(layers)), layers)
    ax.set(xlabel="Checkpoint step", ylabel="Block")
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xticks(np.arange(len(steps) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(layers) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", alpha=0.65, linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for row, col in labels:
        value = values[row, col]
        red, green, blue, _ = im.cmap(im.norm(value))
        brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax.text(
            col, row, f"{value:+.3f}", ha="center", va="center", fontsize=6.3,
            fontweight="bold", color=INK if brightness > 0.54 else "white",
        )
    bar = fig.colorbar(im, ax=ax, location="bottom", aspect=24, shrink=0.90, pad=0.10)
    bar.set_label("ΔNLL")
    bar.locator = MaxNLocator(5)
    bar.update_ticks()


def plot_e2(dirs, out):
    steps, layers, (zero, half) = load_e2(dirs)
    fig, (full_ax, zoom_ax, final_ax) = plt.subplots(
        1, 3, figsize=(11.9, 3.9), width_ratios=(1.13, 1.13, 1), layout="constrained",
    )
    full_ax.set_title("A  Blocks 0–7 · α = 0", loc="left")
    zoom_ax.set_title("B  Blocks 1–7 · α = 0", loc="left")
    final_ax.set_title(f"C  Final checkpoint · step {steps[-1]}", loc="left")
    transition = {50, 150, steps[-1]}
    draw_heatmap(
        fig, full_ax, steps, layers, zero,
        [(0, index) for index, step in enumerate(steps) if step in transition],
    )
    draw_heatmap(
        fig, zoom_ax, steps, layers[1:], zero[1:],
        [(index, len(steps) - 1) for index in range(len(layers) - 1)],
    )

    final_ax.set_yscale("symlog", linthresh=0.001)
    final_ax.axhline(0, color=MUTED, linewidth=0.8)
    final_ax.grid(axis="y")
    for values, color, marker, offset, label in (
        (zero, BLUE, "o", -0.14, "α = 0"),
        (half, ORANGE, "s", 0.14, "α = 0.5"),
    ):
        x = np.asarray(layers) + offset
        final_ax.scatter(x, values[:, -1], color=color, marker=marker, s=27, label=label, zorder=3)
        value = values[0, -1]
        final_ax.annotate(
            f"{value:+.3f}" if marker == "o" else f"{value:+.4f}",
            (x[0], value), xytext=(7, 0), textcoords="offset points",
            va="center", color=color, fontweight="bold", fontsize=8,
        )
    final_ax.set_xticks(layers)
    final_ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    final_ax.set(xlabel="Block", ylabel="ΔNLL (symlog)")
    final_ax.margins(x=0.09, y=0.10)
    final_ax.legend(loc="upper right")
    return save(fig, out / "fig2_e2_sensitivity_panels.png")


def load_cuda_ops(path):
    lines = iter(path.read_text(encoding="utf-8").splitlines())
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if "Self CUDA %" in columns:
            cuda_index = columns.index("Self CUDA %")
            name_index = columns.index("Name")
            break
    else:
        raise ValueError(f"No Self CUDA % column in {path}")
    ops = []
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if len(columns) > cuda_index and re.fullmatch(r"\d+(?:\.\d+)?%", columns[cuda_index]):
            percentage = float(columns[cuda_index].rstrip("%"))
            if percentage > 0:
                ops.append((columns[name_index], percentage))
    if not ops:
        raise ValueError(f"No nonzero self CUDA percentages in {path}")
    return sorted(ops, key=lambda op: op[1], reverse=True)


def plot_e3(directory, out):
    rows = json.loads((directory / "e3_system_bench.json").read_text(encoding="utf-8"))
    rows.sort(key=lambda row: row["micro_batch_size"])
    throughput = np.array([row["tokens_per_second"] for row in rows]) / 1e3
    memory = np.array([row["peak_memory_allocated_mb"] for row in rows]) / 1024
    names = [row["variant"] for row in rows]
    baseline, knee, largest = (names.index(name) for name in ("mb4_ga8", "mb16_ga2", "mb32_ga1"))
    speedup = throughput[knee] / throughput[baseline]
    extra = 100 * (throughput[largest] / throughput[knee] - 1)
    ops = load_cuda_ops(directory / "profile_mb16_ga2.txt")[:6]

    fig, (pareto_ax, cuda_ax) = plt.subplots(
        1, 2, figsize=(10.0, 3.85), width_ratios=(1.2, 1), layout="constrained",
    )
    pareto_ax.set_title("A  Throughput and peak memory", loc="left")
    pareto_ax.set(xlabel="Throughput (k tokens/s)", ylabel="Peak GPU memory (GiB)")
    pareto_ax.grid()
    pareto_ax.plot(throughput, memory, color=BLUE, linewidth=1.4, marker="o", markersize=5)
    pareto_ax.scatter(throughput[knee], memory[knee], s=75, color=ORANGE, edgecolor="white", zorder=3)
    for index, name in enumerate(names):
        if index in (knee, largest):
            continue
        pareto_ax.annotate(
            name, (throughput[index], memory[index]), xytext=(0, 8),
            textcoords="offset points", ha="center", va="bottom", fontsize=9,
        )
    for index, label, color in (
        (knee, f"mb16_ga2 · Pareto knee\n{speedup:.2f}× baseline at {memory[knee]:.1f} GiB", ORANGE),
        (largest, f"mb32_ga1\n{extra:+.1f}% vs. knee at {memory[largest]:.1f} GiB", INK),
    ):
        pareto_ax.annotate(
            label, (throughput[index], memory[index]), xytext=(-12, 1),
            textcoords="offset points", ha="right", va="center", fontsize=9, color=color,
        )
    pareto_ax.margins(x=0.10, y=0.14)

    cuda_ax.set_title("B  Profiled CUDA ops · mb16_ga2", loc="left")
    cuda_ax.set_xlabel("Self CUDA time (% of total)")
    cuda_ax.grid(axis="x")
    op_names, percentages = zip(*ops)
    colors = [ORANGE if name in ("aten::copy_", "aten::mul") else BLUE for name in op_names]
    bars = cuda_ax.barh(op_names, percentages, color=colors, height=0.53)
    cuda_ax.invert_yaxis()
    cuda_ax.tick_params(axis="y", length=0, pad=7)
    cuda_ax.set_xlim(0, max(percentages) * 1.24)
    cuda_ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    cuda_ax.xaxis.set_major_locator(MaxNLocator(6))
    cuda_ax.bar_label(bars, labels=[f"{value:.1f}%" for value in percentages], padding=5, color=INK)
    return save(fig, out / "fig3_e3_pareto_and_profiler.png")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Runs within each experiment must share the same evaluation grid.",
    )
    parser.add_argument("--e1-dirs", nargs="+", type=Path, default=[RESULTS / "e1_a100_seed42"])
    parser.add_argument("--e2-dirs", nargs="+", type=Path, default=[RESULTS / "e2_a100_seed42"])
    parser.add_argument("--e3-dir", type=Path, default=RESULTS / "e3_a100_seed42")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for plot, runs in ((plot_e1, args.e1_dirs), (plot_e2, args.e2_dirs), (plot_e3, args.e3_dir)):
            print(f"Saved {plot(runs, args.out_dir)}")


if __name__ == "__main__":
    main()
