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
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BLUE = "#0072B2"
ORANGE = "#B84B00"
GREEN = "#00775F"
PURPLE = "#8E4D90"

SERIAL_STYLE = {"color": BLUE, "linestyle": "-", "marker": "o"}
PARALLEL_STYLE = {"color": ORANGE, "linestyle": "--", "marker": "s"}
HYBRID_STYLE = {"color": GREEN, "linestyle": "-.", "marker": "D"}
WARMUP_STYLE = {"color": PURPLE, "linestyle": "-", "marker": "^"}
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


def load_e1_run(directory, checkpoints=None):
    path = directory / "metrics.jsonl"
    with path.open(encoding="utf-8") as handle:
        records = (json.loads(line) for line in handle if line.strip())
        rows = sorted((row for row in records if "val_nll" in row), key=lambda row: row["step"])
    grid = [(row["step"], row["tokens_seen"]) for row in rows]
    if len(grid) < 2 or any(
        step1 >= step2 or tokens1 >= tokens2
        for (step1, tokens1), (step2, tokens2) in zip(grid, grid[1:])
    ):
        raise ValueError(f"Expected increasing validation checkpoints in {path}")
    if checkpoints is not None and grid != checkpoints:
        raise ValueError(f"E1 validation steps and token counts must match across runs: {path}")
    final = rows[-1]
    return grid, [row["val_nll"] for row in rows], final.get("val_ppl", math.exp(final["val_nll"]))


def load_e1(dirs, grid=None):
    curves = {"serial": [], "parallel": []}
    perplexities = {"serial": [], "parallel": []}
    for directory in dirs:
        for variant in curves:
            grid, curve, ppl = load_e1_run(directory / variant, grid)
            curves[variant].append(curve)
            perplexities[variant].append(ppl)
    return grid, np.asarray(curves["serial"]), np.asarray(curves["parallel"]), perplexities


def plot_curve(ax, x, runs, color, *, linestyle="-", marker="o", label=None):
    if runs.shape[0] > 1:
        ax.fill_between(x, runs.min(axis=0), runs.max(axis=0), color=color, alpha=0.18, linewidth=0)
    ax.plot(
        x, runs.mean(axis=0), color=color, linestyle=linestyle, marker=marker,
        markersize=3.8, linewidth=1.65, label=label,
    )


def e1_axes(budget, gap_title):
    fig, (loss_ax, gap_ax) = plt.subplots(1, 2, figsize=(11.5, 4.25), layout="constrained")
    loss_ax.set_title(f"A   {budget} validation loss", loc="left")
    loss_ax.set_ylabel("Validation NLL")
    gap_ax.set_title(f"B   {gap_title}", loc="left")
    gap_ax.axhline(0, color=MUTED, linewidth=0.9, linestyle="--")
    for ax in (loss_ax, gap_ax):
        ax.set_xlabel("Training tokens (M)")
        ax.grid(axis="y")
        ax.xaxis.set_major_locator(MaxNLocator(6))
    return fig, loss_ax, gap_ax


def draw_loss(ax, tokens, series, zoom_start, zoom_ticks, legend_title):
    inset = ax.inset_axes([0.49, 0.24, 0.465, 0.40])
    inset.set_title(f"{zoom_start}–{tokens[-1]:.0f}M tokens", fontsize=9, fontweight="normal", pad=5)
    inset.grid(axis="y")
    inset.spines[["top", "right"]].set_visible(True)
    inset.tick_params(labelsize=8, length=2)
    inset.set_xticks(zoom_ticks)
    inset.yaxis.set_major_locator(MaxNLocator(4))
    # Leave the step-zero loss out of the main panel to resolve the trained models.
    trained = tokens > 0
    for name, runs, ppl, style in series:
        label = f"{name}  {runs[:, -1].mean():.3f} / {np.mean(ppl):.2f}"
        plot_curve(ax, tokens[trained], runs[:, trained], label=label, **style)
        plot_curve(inset, tokens, runs, **style)
    inset.set_xlim(zoom_start, tokens[-1] + 0.025 * (tokens[-1] - zoom_start))
    late = tokens >= zoom_start
    visible = [
        np.r_[np.interp(zoom_start, tokens, run), run[late]]
        for _, runs, _, _ in series
        for run in runs
    ]
    low, high = min(run.min() for run in visible), max(run.max() for run in visible)
    inset.set_ylim(low - 0.10 * (high - low), high + 0.13 * (high - low))
    ax.legend(loc="upper right", title=legend_title, title_fontsize=9)


def annotate(ax, text, point, *, location, color, ha="left"):
    ax.annotate(
        text, point, xytext=location, textcoords="axes fraction", ha=ha, va="center",
        color=color, fontsize=9, linespacing=1.25,
        arrowprops={"arrowstyle": "-", "color": color, "lw": 0.85},
    )


def plot_e1(dirs, hybrid_dir, warmup_dir, out):
    grid, serial, parallel, ppl = load_e1(dirs)
    steps, token_counts = np.asarray(grid).T
    tokens = token_counts / 1e6
    seeds = [
        json.loads((directory / "serial" / "run_manifest.json").read_text(encoding="utf-8"))["seed"]
        for directory in dirs
    ]
    hybrid_manifest = json.loads((hybrid_dir / "run_manifest.json").read_text(encoding="utf-8"))
    seed = hybrid_manifest["seed"]
    warmup_manifest = json.loads((warmup_dir / "serial" / "run_manifest.json").read_text(encoding="utf-8"))
    warmup_seed = warmup_manifest["seed"]
    for reference_seed in (seed, warmup_seed):
        if seeds.count(reference_seed) != 1:
            raise ValueError(f"Expected one E1 reference pair for seed {reference_seed}")
    seed_index = seeds.index(seed)
    warmup_index = seeds.index(warmup_seed)
    _, hybrid_curve, hybrid_ppl = load_e1_run(hybrid_dir, grid)
    hybrid = np.asarray([hybrid_curve])
    _, warmup_serial, warmup_parallel, _ = load_e1([warmup_dir], grid)

    fig, loss_ax, gap_ax = e1_axes("100M", "Hybrid recovery and warmup reversal")
    draw_loss(
        loss_ax, tokens,
        (
            ("Serial", serial, ppl["serial"], SERIAL_STYLE),
            ("Parallel", parallel, ppl["parallel"], PARALLEL_STYLE),
            (f"Hybrid-L0-Serial (seed {seed})", hybrid, hybrid_ppl, HYBRID_STYLE),
        ),
        80, [80, 85, 90, 95, 100],
        f"150-step warmup · Final NLL / PPL\nSerial / Parallel · {len(dirs)} seeds, mean + min–max",
    )
    gaps = parallel - serial
    hybrid_gap = hybrid - serial[seed_index]
    warmup_gap = warmup_parallel - warmup_serial
    plot_curve(gap_ax, tokens, gaps, label=f"Parallel − Serial · warmup 150 ({len(dirs)} seeds)", **PARALLEL_STYLE)
    plot_curve(gap_ax, tokens, warmup_gap, label=f"Parallel − Serial · warmup 300 (seed {warmup_seed})", **WARMUP_STYLE)
    plot_curve(gap_ax, tokens, hybrid_gap, label=f"Hybrid-L0 − Serial · warmup 150 (seed {seed})", **HYBRID_STYLE)
    gap_ax.set_ylabel("Validation NLL gap")
    gap_ax.set_ylim(top=0.47)
    gap_ax.legend(loc="upper right")
    early = steps.tolist().index(250)
    caught_up = steps.tolist().index(1000)
    lag_share = 100 * (1 - hybrid_gap[0, early] / gaps[seed_index, early])
    annotate(
        gap_ax, f"Step 250 · seed {seed}\nSerial Block 0 reproduces\n{lag_share:.1f}% of Serial’s lag",
        (tokens[early], hybrid_gap[0, early]), location=(0.06, 0.76), color=GREEN,
    )
    annotate(
        gap_ax, f"Step 1000\nHybrid catches Parallel\n({hybrid[0, caught_up] - parallel[seed_index, caught_up]:+.3f} NLL, seed {seed})",
        (tokens[caught_up], hybrid_gap[0, caught_up]), location=(0.42, 0.30), color=GREEN,
    )
    serial_change = warmup_serial[0, -1] - serial[warmup_index, -1]
    parallel_change = warmup_parallel[0, -1] - parallel[warmup_index, -1]
    final_gap = warmup_gap[0, -1]
    annotate(
        gap_ax,
        f"Warmup 150 → 300 flips the winner (seed {warmup_seed})\n"
        f"Serial leads by ≈{round(final_gap, 2):+.3f} NLL at {tokens[-1]:.0f}M\n"
        f"Final NLL change · Serial {serial_change:+.3f}, Parallel {parallel_change:+.3f}",
        (tokens[-1], final_gap), location=(0.96, 0.72), color=PURPLE, ha="right",
    )
    return save(fig, out / "fig1_e1_100m_and_hybrid.png")


def plot_e1_long(dirs, out):
    grid, serial, parallel, ppl = load_e1(dirs)
    steps, token_counts = np.asarray(grid).T
    tokens = token_counts / 1e6
    band_label = f"{len(dirs)} seeds · mean + min–max" if len(dirs) > 1 else "Single seed"
    fig, loss_ax, gap_ax = e1_axes("500M", "Crossover and sustained Serial lead")
    draw_loss(
        loss_ax, tokens,
        (
            ("Serial", serial, ppl["serial"], SERIAL_STYLE),
            ("Parallel", parallel, ppl["parallel"], PARALLEL_STYLE),
        ),
        200, [200, 300, 400, 500], f"Final NLL / PPL\n{band_label}",
    )
    gaps = parallel - serial
    gap = gaps.mean(axis=0)
    before = steps.tolist().index(500)
    after = steps.tolist().index(1000)
    gap_ax.axvspan(tokens[before], tokens[after], color=ORANGE, alpha=0.14, linewidth=0)
    plot_curve(gap_ax, tokens, gaps, label=band_label, **PARALLEL_STYLE)
    gap_ax.set(ylabel="Parallel − Serial validation NLL", xlim=(-10, 512))
    gap_ax.set_ylim(bottom=min(gaps.min() - 0.04, -0.2), top=max(gaps.max() + 0.08, 0.16))
    gap_ax.legend(loc="upper left")
    gap_ax.text(0.98, -0.009, "Equal NLL (zero)", transform=gap_ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=9, color=MUTED)
    annotate(
        gap_ax, f"Crossover window · {tokens[before]:.1f}M → {tokens[after]:.1f}M",
        (tokens[before], gap[before]), location=(0.17, 0.15), color=ORANGE,
    )
    annotate(
        gap_ax, f"Mean gap {gap[before]:+.3f} → {gap[after]:+.3f}",
        (tokens[after], gap[after]), location=(0.24, 0.41), color=ORANGE,
    )
    annotate(
        gap_ax, f"Serial stays ahead after crossover\n{gap[-1]:+.4f} NLL at {tokens[-1]:.0f}M",
        (tokens[-1], gap[-1]), location=(0.93, 0.85), color=ORANGE, ha="right",
    )
    return save(fig, out / "fig2_e1_500m_crossover.png")


def load_e2(dirs, alphas):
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
    return steps, layers, np.asarray(matrices)


def draw_heatmap(fig, ax, steps, layers, values, labels):
    im = ax.imshow(
        values, aspect="auto", interpolation="nearest", cmap="YlGnBu",
        vmin=min(0, values.min()), vmax=max(1e-4, values.max()),
    )
    ax.set_xticks(range(len(steps)), [str(step) for step in steps], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(layers)), layers)
    ax.set(xlabel="Checkpoint step", ylabel="Block")
    ax.tick_params(length=0)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xticks(np.arange(len(steps) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(layers) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", alpha=0.72, linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for row, col in labels:
        value = values[row, col]
        red, green, blue, _ = im.cmap(im.norm(value))
        brightness = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        ax.text(
            col, row, f"{value:.3f}", ha="center", va="center", fontsize=6.6,
            fontweight="bold", color=INK if brightness > 0.54 else "white",
        )
    bar = fig.colorbar(im, ax=ax, location="bottom", aspect=24, shrink=0.90, pad=0.15)
    bar.set_label("Mean ΔNLL")
    bar.locator = MaxNLocator(5)
    bar.update_ticks()


def plot_e2(dirs, sweep_dirs, out):
    steps, layers, matrices = load_e2(dirs, (0.0,))
    zero = matrices[:, 0].mean(axis=0)
    alphas = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
    sweep_steps, _, sweep = load_e2(sweep_dirs, alphas)
    if sweep_steps != [steps[-1]]:
        raise ValueError("Expected the E2 alpha sweep at the final heatmap checkpoint")

    fig, (full_ax, zoom_ax, sweep_ax) = plt.subplots(
        1, 3, figsize=(14.6, 4.55), width_ratios=(1, 1, 1.27), layout="constrained",
    )
    full_ax.set_title("A   Blocks 0–7 · α = 0", loc="left")
    zoom_ax.set_title("B   Blocks 1–7 · α = 0", loc="left")
    sweep_ax.set_title(f"C   Alpha sweep · step {sweep_steps[0]}", loc="left")
    draw_heatmap(
        fig, full_ax, steps, layers, zero,
        [(0, index) for index, step in enumerate(steps) if step in {150, 600, steps[-1]}],
    )
    draw_heatmap(
        fig, zoom_ax, steps, layers[1:], zero[1:],
        [(index, len(steps) - 1) for index in range(len(layers) - 1)],
    )

    sweep_ax.set_yscale("symlog", linthresh=0.001)
    sweep_ax.axhline(0, color=MUTED, linewidth=0.8)
    sweep_ax.grid(axis="y")
    for block, style in (
        (0, SERIAL_STYLE), (1, PARALLEL_STYLE), (4, HYBRID_STYLE),
        (7, {"color": PURPLE, "linestyle": ":", "marker": "^"}),
    ):
        plot_curve(sweep_ax, alphas, sweep[:, :, block, 0], label=f"Block {block}", **style)
    cliff = sweep[:, :, 0, 0].mean(axis=0)
    for index, location in ((0, (0.13, 0.95)), (1, (0.22, 0.84)), (2, (0.32, 0.77)), (5, (0.44, 0.32))):
        precision = 4 if index == 5 else 3
        annotate(sweep_ax, f"{cliff[index]:+.{precision}f}", (alphas[index], cliff[index]),
                 location=location, color=BLUE, ha="right" if index == 5 else "left")
    sweep_ax.set(
        xlabel="Intervention strength α", ylabel="ΔNLL (symlog)",
        xlim=(-0.035, 1.04), ylim=(-0.00025, 1.9),
    )
    sweep_ax.set_xticks([0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    sweep_ax.set_xticks([0.05], minor=True)
    sweep_ax.set_yticks([0, 0.001, 0.01, 0.1, 1.0], ["0", "0.001", "0.01", "0.1", "1"])
    sweep_ax.yaxis.set_minor_locator(NullLocator())
    sweep_ax.legend(loc="upper right", ncol=2, title=f"{len(sweep_dirs)} seeds · mean and min–max",
                    title_fontsize=9)
    return save(fig, out / "fig3_e2_sensitivity_and_alpha_cliff.png")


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
    ops = {}
    for line in lines:
        columns = re.split(r"\s{2,}", line.strip())
        if len(columns) > cuda_index and re.fullmatch(r"\d+(?:\.\d+)?%", columns[cuda_index]):
            ops[columns[name_index]] = float(columns[cuda_index].rstrip("%"))
    return ops


def load_e3(directory):
    rows = json.loads((directory / "e3_system_bench.json").read_text(encoding="utf-8"))
    return {
        row["variant"]: (row["tokens_per_second"] / 1e3, row["peak_memory_allocated_mb"] / 1024)
        for row in sorted(rows, key=lambda row: row["micro_batch_size"])
    }


def plot_e3(eager_dir, sdpa_dir, out):
    eager = load_e3(eager_dir)
    variant = "mb16_ga2"
    knee = eager[variant]
    sdpa = load_e3(sdpa_dir)[variant]
    speed_change = 100 * (sdpa[0] / knee[0] - 1)
    memory_change = 100 * (sdpa[1] / knee[1] - 1)

    fig, (pareto_ax, cuda_ax) = plt.subplots(
        1, 2, figsize=(11.5, 4.25), width_ratios=(1.12, 1), layout="constrained",
    )
    pareto_ax.set_title("A   Throughput and peak memory", loc="left")
    pareto_ax.set(xlabel="Throughput (k tokens/s)", ylabel="Peak GPU memory (GiB)")
    pareto_ax.grid()
    pareto_ax.plot(*zip(*eager.values()), color=BLUE, linewidth=1.4, marker="o", markersize=5)
    pareto_ax.scatter(*knee, s=82, facecolor=BLUE, edgecolor="white", zorder=3)
    pareto_ax.scatter(*sdpa, s=62, color=ORANGE, marker="D", edgecolor="white", zorder=3)
    pareto_ax.annotate(
        "", sdpa, xytext=knee, zorder=2,
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1, "linestyle": "--",
                    "shrinkA": 6, "shrinkB": 6},
    )
    for name, offset in (("mb4_ga8", (7, -2)), ("mb8_ga4", (7, -4)), ("mb32_ga1", (8, 0))):
        pareto_ax.annotate(name, eager[name], xytext=offset, textcoords="offset points",
                           ha="left", va="center", fontsize=9, color=BLUE)
    annotate(pareto_ax, "Eager Pareto knee\nmb16_ga2", knee,
             location=(0.48, 0.65), color=BLUE, ha="right")
    annotate(
        pareto_ax,
        f"mb16_ga2 + SDPA\n{sdpa[0]:.1f}k tok/s · {sdpa[1]:.2f} GiB\n"
        f"{speed_change:+.1f}% throughput\n{memory_change:+.1f}% VRAM",
        sdpa, location=(0.95, 0.63), color=ORANGE, ha="right",
    )
    pareto_ax.set(xlim=(44, 224), ylim=(0.8, 9.25))
    pareto_ax.xaxis.set_major_locator(MaxNLocator(7))
    pareto_ax.yaxis.set_major_locator(MaxNLocator(6))

    cuda_ax.set_title("B   CUDA profiler · mb16_ga2", loc="left")
    cuda_ax.set_xlabel("Self CUDA time (% of total)")
    cuda_ax.grid(axis="x")
    ops = ("aten::copy_", "aten::mul", "aten::mm")
    y = np.arange(len(ops))
    for directory, label, color, offset in (
        (eager_dir, "Eager", BLUE, -0.17),
        (sdpa_dir, "SDPA", ORANGE, 0.17),
    ):
        percentages = load_cuda_ops(directory / f"profile_{variant}.txt")
        bars = cuda_ax.barh(y + offset, [percentages[op] for op in ops], color=color,
                            height=0.27, label=label)
        cuda_ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK, fontsize=9)
    cuda_ax.set_yticks(y, ops)
    cuda_ax.set(xlim=(0, 31), ylim=(2.55, -1.0))
    cuda_ax.tick_params(axis="y", length=0, pad=7)
    cuda_ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    cuda_ax.set_xticks(range(0, 31, 5))
    cuda_ax.legend(loc="upper left", ncol=2)
    return save(fig, out / "fig4_e3_pareto_sdpa_profiler.png")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Runs within each experiment must share the same evaluation grid.",
    )
    parser.add_argument("--e1-dirs", nargs="+", type=Path,
                        default=[RESULTS / f"e1_a100_seed{seed}" for seed in (42, 123)])
    parser.add_argument("--hybrid-dir", type=Path, default=RESULTS / "e1_hybrid_l0_a100_seed42")
    parser.add_argument("--e1-w300-dir", type=Path, default=RESULTS / "e1_w300_a100_seed42")
    parser.add_argument("--e1-500m-dirs", "--e1-long-dir", nargs="+", type=Path,
                        default=[RESULTS / f"e1_500m_a100_seed{seed}" for seed in (42, 123)])
    parser.add_argument("--e2-dirs", nargs="+", type=Path,
                        default=[RESULTS / f"e2_a100_seed{seed}" for seed in (42, 123)])
    parser.add_argument("--sweep-dirs", nargs="+", type=Path,
                        default=[RESULTS / f"e2_alpha_sweep_seed{seed}" for seed in (42, 123)])
    parser.add_argument("--e3-dir", type=Path, default=RESULTS / "e3_a100_seed42")
    parser.add_argument("--sdpa-dir", type=Path, default=RESULTS / "e3_a100_sdpa_seed42")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for plot, inputs in (
            (plot_e1, (args.e1_dirs, args.hybrid_dir, args.e1_w300_dir)),
            (plot_e1_long, (args.e1_500m_dirs,)),
            (plot_e2, (args.e2_dirs, args.sweep_dirs)),
            (plot_e3, (args.e3_dir, args.sdpa_dir)),
        ):
            print(f"Saved {plot(*inputs, args.out_dir)}")

    for obsolete in (
        "fig1_e1_loss_and_gap.png",
        "fig2_e2_sensitivity_panels.png",
        "fig3_e3_pareto_and_profiler.png",
    ):
        (args.out_dir / obsolete).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
