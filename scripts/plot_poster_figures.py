"""Poster figures (A2 portrait, two columns): one consistent style, Serial = blue, Parallel = orange.

All numbers are read from committed result files; nothing is simulated.
Outputs go to `poster/figures/` as PNG (300 dpi) and PDF.

    uv run python scripts/plot_poster_figures.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_dn_sweep import N_PARAMS, collect  # noqa: E402

SERIAL, SERIAL_LIGHT = "#257de0", "#84b9f3"
PARALLEL, PARALLEL_LIGHT = "#f47230", "#f9b48f"
SIZE_INK = {256: "#a3a3a3", 512: "#666666", 768: "#191919"}  # ordinal grays: small -> large
SIZE_MARKER = {256: "o", 512: "s", 768: "^"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TINT_S, TINT_P = "#eaf3fd", "#fdeee6"  # region tints: Serial better / Parallel better
WIDTH_IN = 7.4  # one poster column (~18.8 cm)

# Figure sizes (inches) per output medium. Fonts scale with FS / 12.
SIZES = {
    "poster": {"blocks": (WIDTH_IN, 4.2), "quality": (WIDTH_IN * 2 + 0.4, 4.6), "mechanism": (WIDTH_IN, 4.4),
               "system": (WIDTH_IN, 4.0)},
    "paper": {"blocks": (5.2, 2.9), "quality": (7.6, 3.0), "mechanism": (6.6, 2.7), "system": (6.6, 2.5)},
}
MODE = "poster"
FS = 12.0


def fs(size: float) -> float:
    return size * FS / 12.0

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
}


def save(fig, out: Path, name: str) -> None:
    for suffix in (".png", ".pdf"):
        fig.savefig(out / f"{name}{suffix}", bbox_inches="tight")
    plt.close(fig)


def gap_axes(ax, lo: float, hi: float) -> None:
    ax.axhspan(0, hi, color=TINT_S, zorder=0, lw=0)
    ax.axhspan(lo, 0, color=TINT_P, zorder=0, lw=0)
    ax.axhline(0, color=MUTED, lw=1, zorder=1)
    ax.set_ylim(lo, hi)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.text(0.985, 0.97, "Serial better ↑", transform=ax.transAxes, ha="right", va="top", color=SERIAL, fontsize=fs(11),
            weight="bold")
    ax.text(0.985, 0.03, "Parallel better ↓", transform=ax.transAxes, ha="right", va="bottom", color=PARALLEL,
            fontsize=fs(11), weight="bold")


# ---------------------------------------------------------------- Figure 1: quality vs training amount
def read_curve(path: Path) -> dict[int, tuple[int, float]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "val_nll" in row:
            out[row["step"]] = (row["tokens_seen"], row["val_nll"])
    return out


def fig_quality(results: Path, out: Path) -> None:
    lo, hi = -0.12, 0.06
    fig, (a, b) = plt.subplots(1, 2, figsize=SIZES[MODE]["quality"], constrained_layout=True,
                               gridspec_kw={"width_ratios": [1, 1.15]})

    # A: one long run (d512, 500M tokens), tuned lr per arm.
    gaps = []
    for seed in (42, 123):
        s = read_curve(results / f"e1_500m_tuned_seed{seed}/serial/metrics.jsonl")
        p = read_curve(results / f"phase3/e1_500m_parallel_lr1.2e-3_seed{seed}/metrics.jsonl")
        gaps.append({step: (s[step][0], p[step][1] - s[step][1]) for step in s if step in p and step > 0})
    steps = sorted(set(gaps[0]) & set(gaps[1]))
    xs = [gaps[0][st][0] / 1e6 for st in steps]
    per_seed = [[g[st][1] for st in steps] for g in gaps]
    mean = [(u + v) / 2 for u, v in zip(*per_seed)]
    gap_axes(a, lo, hi)
    a.fill_between(xs, [min(u, v) for u, v in zip(*per_seed)], [max(u, v) for u, v in zip(*per_seed)],
                   color=SIZE_INK[512], alpha=0.25, lw=0, zorder=2)
    a.plot(xs, mean, color=INK, lw=2, zorder=3)
    first = next(i for i, m in enumerate(mean) if m > lo)
    a.annotate(f"{mean[0]:+.2f} at {xs[0]:.0f}M tokens\n(off scale)", xy=(xs[first], lo), xytext=(55, -0.095),
               fontsize=fs(10), color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    cross = next(xs[i] for i in range(1, len(mean)) if mean[i - 1] < 0 <= mean[i])
    a.axvline(cross, color=MUTED, lw=0.8, ls=":")
    a.text(cross + 8, -0.045, f"crossover\n≈{cross:.0f}M tokens", fontsize=fs(10), color=MUTED)
    a.set_xlim(0, 500)
    a.set_xlabel("training tokens (millions)")
    a.set_ylabel("Parallel − Serial val NLL")
    a.set_title("A  One 500M-token run (d512, 30M params)")

    # B: many runs, gap at the end of training vs tokens per parameter.
    rows = collect(results)
    gap_axes(b, lo, hi)
    for width in (256, 512, 768):
        pts = [r for r in rows if r["d_model"] == width]
        budgets = sorted({r["budget_m"] for r in pts})
        bx = [bb * 1e6 / N_PARAMS[width] for bb in budgets]
        by = [statistics.mean(r["gap"] for r in pts if r["budget_m"] == bb) for bb in budgets]
        b.plot(bx, by, color=SIZE_INK[width], lw=2, marker=SIZE_MARKER[width], ms=fs(8), mec="white", mew=1.2,
               zorder=4, label=f"d{width} ({N_PARAMS[width] / 1e6:.0f}M params)")
        b.scatter([r["tokens_per_param"] for r in pts], [r["gap"] for r in pts], s=20, facecolors="none",
                  edgecolors=SIZE_INK[width], lw=1, zorder=3)
        for x, y in zip(bx, by):
            if y < lo:
                b.annotate(f"{y:+.2f}", xy=(x, lo), xytext=(x, lo + 0.018), ha="center", fontsize=fs(10),
                           color=SIZE_INK[width] if width != 256 else MUTED, weight="bold",
                           arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1})
    b.axvline(10, color=SERIAL, lw=0.8, ls=":")
    b.text(21, -0.012, "D/N ≳ 10: Serial ahead\nin 8/8 seeds", fontsize=fs(10), color=SERIAL, va="top")
    b.set_xscale("log")
    b.set_xlim(1.3, 75)
    b.set_xticks([2, 5, 10, 20, 50])
    b.set_xticklabels(["2", "5", "10", "20", "50"])
    b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    b.set_xlabel("training tokens per parameter, D/N (log scale)")
    b.set_title("B  End-of-training gap, 11 size × budget cells")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, out, "fig_quality")


# ---------------------------------------------------------------- Figure 2: E2 per-layer dependence
def read_final(path: Path, alpha: float) -> dict[int, float]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    last = max(int(r["step"]) for r in rows)
    return {int(r["layer"]): float(r["delta_nll"]) for r in rows
            if int(r["step"]) == last and abs(float(r["alpha"]) - alpha) < 1e-9}


def fig_mechanism(results: Path, out: Path) -> None:
    series = [("Serial: remove attention output (α = 0)", "e2_intervention.csv", 0.0, SERIAL),
              ("Serial: replace with another text's output", "e2_resample.csv", 1.0, SERIAL_LIGHT),
              ("Parallel: inject attention output", "e2_reverse_injection.csv", 1.0, PARALLEL)]
    fig, ax = plt.subplots(figsize=SIZES[MODE]["mechanism"], constrained_layout=True)
    width = 0.26
    for k, (label, name, alpha, color) in enumerate(series):
        seeds = [read_final(results / f"phase2_e2_fusion/500m_tuned_seed{s}/{name}", alpha) for s in (42, 123)]
        layers = sorted(seeds[0])
        means = [statistics.mean(sd[layer] for sd in seeds) for layer in layers]
        xs = [layer + (k - 1) * (width + 0.03) for layer in layers]
        ax.bar(xs, means, width=width, color=color, label=label, zorder=3, edgecolor="white", linewidth=1)
        for x, layer in zip(xs, layers):
            ax.scatter([x, x], [sd[layer] for sd in seeds], s=9, color=INK, zorder=4, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(0.002, 12)
    ax.set_xticks(range(8))
    ax.set_xticklabels([f"L{i}" for i in range(8)])
    ax.set_xlabel("layer (block)")
    ax.set_ylabel("Δ val NLL when edited (log)")
    ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper right", fontsize=fs(10.5))
    ax.text(3.2, 0.3, "middle layers L2–L4:\nevery edit costs < 0.08 nats", ha="center", color=MUTED, fontsize=fs(10.5))
    ax.set_title("Final checkpoints, d512 / 500M tokens; bars = mean, dots = 2 seeds", fontsize=fs(11.5),
                 weight="normal", color=MUTED)
    save(fig, out, "fig_mechanism")


# ---------------------------------------------------------------- Figure 3: system benefit
def medians(path: Path) -> dict[str, dict[str, float]]:
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    out: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        lat = {f"lat{x['seq_len']}": x["median_ms"] for x in r["forward_latency"] if x["batch_size"] == 1}
        d = out.setdefault(r["variant"], {})
        for key, val in {"tps": r["tokens_per_second"], **lat}.items():
            d.setdefault(key, []).append(val)
    return {v: {k: statistics.median(xs) for k, xs in d.items()} for v, d in out.items()}


def system_numbers(results: Path) -> list[tuple[str, float, float]]:
    eager = medians(results / "phase3/fusion_v2_eager/e3_fusion_bench.json")
    sdpa = medians(results / "phase3/fusion_v2_sdpa/e3_fusion_bench.json")
    a30e = medians(results / "phase3_a30/latency_eager/e3_fusion_bench.json")
    a30s = medians(results / "phase3_a30/latency_sdpa/e3_fusion_bench.json")
    saved = statistics.median(m["estimated_parallel_savings_us"] for rep in (1, 2)
                              for m in json.loads((results / f"phase3_a30/comm_bench_repeat{rep}.json")
                                                  .read_text(encoding="utf-8"))["measurements"]
                              if m["workload"] == "prefill") / 1000

    def both(f):
        return f(eager, a30e), f(sdpa, a30s)

    return [
        ("1 GPU, no fusion\ntraining throughput", *both(lambda d, _: 100 * (d["parallel"]["tps"] / d["serial"]["tps"] - 1))),
        ("1 GPU, best fusion each\ntraining throughput",
         *both(lambda d, _: 100 * (d["parallel_fused_inout"]["tps"] / d["serial_fused"]["tps"] - 1))),
        ("1 GPU, best fusion each\nbatch-1 latency saved",
         *both(lambda d, _: 100 * (1 - d["parallel_fused_inout"]["lat128"] / d["serial_fused"]["lat128"]))),
        ("2 GPUs, tensor parallel\nprefill time saved (est.)", *both(lambda _, a: 100 * saved / a["serial"]["lat512"])),
    ]


def fig_system(results: Path, out: Path) -> None:
    rows = system_numbers(results)
    fig, ax = plt.subplots(figsize=SIZES[MODE]["system"], constrained_layout=True)
    h = 0.36
    for i, (label, e, s) in enumerate(rows):
        y = len(rows) - 1 - i
        for dy, val, color, name in ((h / 2 + 0.02, e, PARALLEL_LIGHT, "eager attention"),
                                     (-h / 2 - 0.02, s, PARALLEL, "fused SDPA attention")):
            ax.barh(y + dy, val, height=h, color=color, zorder=3, label=name if i == 0 else None)
            ax.text(max(val, 0) + 0.4, y + dy, f"{val:+.1f}%", va="center", fontsize=fs(11), color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=fs(11), color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlim(-1, 25)
    ax.set_xlabel("Parallel's speed advantage over Serial (%)")
    ax.grid(True, axis="x", color=GRID, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper right")
    ax.set_title("d512 model; 1 GPU = A100, 2 GPUs = 2×A30 over PCIe (all-reduce measured, not full TP)",
                 fontsize=fs(11), weight="normal", color=MUTED)
    save(fig, out, "fig_system")


# ---------------------------------------------------------------- Figure 0: block diagrams
def fig_blocks(out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=SIZES[MODE]["blocks"])

    def box(ax, x, y, text, color, w=1.7, hgt=0.55):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - hgt / 2), w, hgt, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=color, ec="none", zorder=3))
        ax.text(x, y, text, ha="center", va="center", color="white", fontsize=fs(12), weight="bold", zorder=4)

    def norm(ax, x, y):
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.18), 1.1, 0.36, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#efefef", ec=AXIS, zorder=3))
        ax.text(x, y, "RMSNorm", ha="center", va="center", fontsize=fs(10), color=INK, zorder=4)

    def arrow(ax, p, q, color=INK, lw=1.6):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, zorder=2,
                                     shrinkA=0, shrinkB=0))

    def line(ax, *pts, color=INK, lw=1.6):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, zorder=2, solid_capstyle="round")

    def plus(ax, x, y):
        ax.plot([x], [y], marker="o", ms=fs(19), mfc="white", mec=INK, mew=1.4, zorder=3)
        ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=fs(13), zorder=4)

    for ax, title, parallel in ((axes[0], "Serial (GPT-2, Llama, …)", False),
                                (axes[1], "Parallel (GPT-J, PaLM, …)", True)):
        ax.set_xlim(0, 4)
        ax.set_ylim(-0.2, 6.0)
        ax.axis("off")
        ax.set_title(title, color=SERIAL if not parallel else PARALLEL)
        rx = 0.45  # residual stream
        arrow(ax, (rx, -0.1), (rx, 5.7))
        ax.text(rx - 0.15, -0.05, "x", ha="right", fontsize=fs(13), style="italic")
        ax.text(rx - 0.15, 5.55, "y", ha="right", fontsize=fs(13), style="italic")
        if not parallel:
            line(ax, (rx, 0.3), (2.0, 0.3)); arrow(ax, (2.0, 0.3), (2.0, 0.67))
            norm(ax, 2.0, 0.85); arrow(ax, (2.0, 1.03), (2.0, 1.37)); box(ax, 2.0, 1.65, "Attention", SERIAL)
            line(ax, (2.0, 1.92), (2.0, 2.4)); arrow(ax, (2.0, 2.4), (rx + 0.2, 2.4))
            ax.text(2.1, 2.15, "a", fontsize=fs(13), style="italic", color=SERIAL, weight="bold")
            plus(ax, rx, 2.4)
            line(ax, (rx, 2.85), (2.0, 2.85)); arrow(ax, (2.0, 2.85), (2.0, 3.17))
            ax.text(1.0, 2.95, "x + a", fontsize=fs(11), color=SERIAL, weight="bold")
            norm(ax, 2.0, 3.35); arrow(ax, (2.0, 3.53), (2.0, 3.87)); box(ax, 2.0, 4.15, "MLP", SERIAL)
            line(ax, (2.0, 4.42), (2.0, 4.85)); arrow(ax, (2.0, 4.85), (rx + 0.2, 4.85))
            ax.text(2.1, 4.55, "m", fontsize=fs(13), style="italic", color=SERIAL, weight="bold")
            plus(ax, rx, 4.85)
            ax.text(2.2, 5.55, "m = MLP(norm(x + a))", ha="center", fontsize=fs(11), color=INK)
        else:
            line(ax, (rx, 0.7), (3.2, 0.7))
            arrow(ax, (1.55, 0.7), (1.55, 1.12)); arrow(ax, (3.2, 0.7), (3.2, 1.12))
            norm(ax, 1.55, 1.3); norm(ax, 3.2, 1.3)
            arrow(ax, (1.55, 1.48), (1.55, 2.12)); arrow(ax, (3.2, 1.48), (3.2, 2.12))
            box(ax, 1.55, 2.4, "Attention", PARALLEL, w=1.45); box(ax, 3.2, 2.4, "MLP", PARALLEL, w=1.2)
            line(ax, (1.55, 2.67), (1.55, 3.6)); line(ax, (3.2, 2.67), (3.2, 3.6))
            ax.text(1.65, 3.0, "a", fontsize=fs(13), style="italic", color=PARALLEL, weight="bold")
            ax.text(3.3, 3.0, "m", fontsize=fs(13), style="italic", color=PARALLEL, weight="bold")
            arrow(ax, (3.2, 3.6), (rx + 0.2, 3.6))
            plus(ax, rx, 3.6)
            ax.text(2.2, 5.55, "m = MLP(norm(x))", ha="center", fontsize=fs(11), color=INK)
        ax.text(2.2, 5.15, "y = x + a + m", ha="center", fontsize=fs(11), color=MUTED)
    fig.tight_layout()
    save(fig, out, "fig_blocks")


def main() -> None:
    global MODE, FS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--paper", action="store_true", help="report-sized figures (8 pt) into report/figures/")
    args = parser.parse_args()
    MODE, FS = ("paper", 8.0) if args.paper else ("poster", 12.0)
    out = args.out_dir or Path("report/figures" if args.paper else "poster/figures")
    out.mkdir(parents=True, exist_ok=True)
    style = dict(STYLE)
    for key in ("font.size", "axes.titlesize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize"):
        style[key] = fs(STYLE[key])
    plt.rcParams.update(style)
    fig_blocks(out)
    fig_quality(args.results, out)
    fig_mechanism(args.results, out)
    fig_system(args.results, out)
    for label, e, s in system_numbers(args.results):
        print(f"{label.replace(chr(10), ' / '):55s} eager {e:+.1f}%  sdpa {s:+.1f}%")


if __name__ == "__main__":
    main()
