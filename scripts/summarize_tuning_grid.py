"""Summarize the preregistered tuning grid from a full-validation audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean


ARMS = ("serial", "parallel")
LEARNING_RATES = ("3e-4", "6e-4", "1.2e-3")
WARMUPS = (150, 300)
SEEDS = (42, 123)
SLICES = ("prefix", "disjoint_tail")
GRID_LABEL = re.compile(
    r"(?:lr(?P<lr>\d+(?:\.\d+)?e-\d+)_)?w(?P<warmup>\d+)"
    r"(?:_seed(?P<seed>42|123))?_(?P<arm>serial|parallel)"
)


def checkpoint_entries(audit: dict) -> dict[str, dict]:
    checkpoints = {}
    for entry in audit["checkpoints"]:
        label = entry["label"]
        if label in checkpoints:
            raise ValueError(f"Duplicate checkpoint label in audit: {label}")
        checkpoints[label] = entry
    return checkpoints


def checkpoint_row(entry: dict, arm: str, seed: int, lr: str, warmup: int) -> dict:
    row = {"arm": arm, "seed": seed, "lr": lr, "warmup_steps": warmup, "checkpoint": entry["path"]}
    for name in SLICES:
        metrics = entry["slices"][name]
        for metric in ("tokens_evaluated", "nll", "ppl"):
            value = metrics[metric]
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {name} {metric} for {entry['label']}")
            row[f"{name}_{metric}"] = value
    return row


def summarize_grid(audit: dict) -> list[dict]:
    checkpoints = checkpoint_entries(audit)
    rows = []
    for arm in ARMS:
        arm_rows = []
        for lr in LEARNING_RATES:
            for warmup in WARMUPS:
                label = f"lr{lr}_w{warmup}_{arm}"
                arm_rows.append(checkpoint_row(checkpoints[label], arm, 42, lr, warmup))

        best_nll = min(row["prefix_nll"] for row in arm_rows)
        for row in arm_rows:
            row["best_by_prefix"] = row["prefix_nll"] == best_nll
            row["best_at_lr_edge"] = row["best_by_prefix"] and row["lr"] in (LEARNING_RATES[0], LEARNING_RATES[-1])
        rows.extend(arm_rows)
    return rows


def summarize_two_seed_grid(audit: dict) -> tuple[list[dict], list[dict]]:
    cells: dict[tuple[str, str, int], dict[int, dict]] = {}
    for label, entry in checkpoint_entries(audit).items():
        match = GRID_LABEL.fullmatch(label)
        if match is None:
            # Dense Serial checkpoints are reruns for E2.
            continue
        arm = match["arm"]
        lr = match["lr"] or "6e-4"  # The original replication labels omit the LR.
        warmup = int(match["warmup"])
        seed = int(match["seed"] or 42)
        by_seed = cells.setdefault((arm, lr, warmup), {})
        if seed in by_seed:
            raise ValueError(f"Duplicate checkpoint for {arm} lr={lr} warmup={warmup} seed={seed}")
        by_seed[seed] = checkpoint_row(entry, arm, seed, lr, warmup)
    if not cells:
        raise ValueError("No grid checkpoints found in audit")

    rows = []
    aggregated = []
    for arm in ARMS:
        arm_cells = sorted(
            (cell for cell in cells if cell[0] == arm),
            key=lambda cell: (float(cell[1]), cell[2]),
        )
        arm_rows = []
        for cell in arm_cells:
            _, lr, warmup = cell
            by_seed = cells[cell]
            row = {"arm": arm, "lr": lr, "warmup_steps": warmup, "n_seeds": len(by_seed)}
            for name in SLICES:
                metric = f"{name}_nll"
                for seed in SEEDS:
                    row[f"{metric}_seed{seed}"] = by_seed[seed][metric] if seed in by_seed else None
                values = [seed_row[metric] for seed_row in by_seed.values()]
                row[f"{metric}_mean"] = mean(values)
                row[f"{metric}_min"] = min(values)
                row[f"{metric}_max"] = max(values)
            arm_rows.append(row)

        # The ordering breaks exact ties by lower LR, then shorter warmup.
        candidates = (row for row in arm_rows if row["n_seeds"] == len(SEEDS))
        best = min(candidates, key=lambda row: row["prefix_nll_mean"], default=None)
        for row in arm_rows:
            by_seed = cells[(arm, row["lr"], row["warmup_steps"])]
            row["best_by_mean_prefix"] = row is best
            row["best_at_lr_edge"] = row is best and row["lr"] in (arm_cells[0][1], arm_cells[-1][1])
            row["needs_seed123"] = (
                best is not None and by_seed.keys() == {42}
                and row["prefix_nll_seed42"] < best["prefix_nll_seed42"]
            )
            for seed in sorted(by_seed):
                seed_row = by_seed[seed]
                seed_row["best_by_prefix"] = row["best_by_mean_prefix"]
                seed_row["best_at_lr_edge"] = row["best_at_lr_edge"]
                rows.append(seed_row)
        aggregated.extend(arm_rows)
    return rows, aggregated


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_two_seed_selection(rows: list[dict]) -> None:
    for arm in ARMS:
        if not any(row["arm"] == arm and row["best_by_mean_prefix"] for row in rows):
            print(f"{arm} has no candidate with seeds 42 and 123.")
    for row in rows:
        cell = f"{row['arm']} lr={row['lr']}, warmup={row['warmup_steps']}"
        if row["best_by_mean_prefix"]:
            print(f"{cell} best by mean prefix NLL: {row['prefix_nll_mean']:.6f}")
            print(
                f"  Disjoint tail NLL (n={row['n_seeds']}): mean={row['disjoint_tail_nll_mean']:.6f}, "
                f"seed 42={row['disjoint_tail_nll_seed42']:.6f}, "
                f"seed 123={row['disjoint_tail_nll_seed123']:.6f}, "
                f"min–max={row['disjoint_tail_nll_min']:.6f}–{row['disjoint_tail_nll_max']:.6f}"
            )
        if row["best_at_lr_edge"]:
            print(f"{cell} is at the LR grid edge. Extend the grid before drawing conclusions.")
        if row["needs_seed123"]:
            print(f"{cell} beats the selected cell on seed 42. Run seed 123 before drawing conclusions.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-aggregated-csv", type=Path, help="Apply two-seed selection and write per-cell statistics.")
    args = parser.parse_args(argv)

    try:
        audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
        if args.out_aggregated_csv is not None:
            rows, aggregated = summarize_two_seed_grid(audit)
            write_csv(args.out_csv, rows)
            write_csv(args.out_aggregated_csv, aggregated)
            print_two_seed_selection(aggregated)
            print(f"Aggregated grid CSV written to {args.out_aggregated_csv}")
            print(f"Grid CSV written to {args.out_csv}")
            return
        rows = summarize_grid(audit)
        write_csv(args.out_csv, rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    for row in rows:
        if row["best_by_prefix"]:
            print(f"{row['arm']} best by prefix NLL: lr={row['lr']}, warmup={row['warmup_steps']}")
            if row["best_at_lr_edge"]:
                print("Best cell is at the LR grid edge. Extend the grid in that direction before drawing conclusions.")
    print(f"Grid CSV written to {args.out_csv}")


if __name__ == "__main__":
    main()
