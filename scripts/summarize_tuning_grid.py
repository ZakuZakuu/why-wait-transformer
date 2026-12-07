"""Summarize the preregistered seed-42 tuning grid from a full-validation audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


ARMS = ("serial", "parallel")
LEARNING_RATES = ("3e-4", "6e-4", "1.2e-3")
WARMUPS = (150, 300)


def summarize_grid(audit: dict) -> list[dict]:
    checkpoints = {}
    for entry in audit["checkpoints"]:
        label = entry["label"]
        if label in checkpoints:
            raise ValueError(f"Duplicate checkpoint label in audit: {label}")
        checkpoints[label] = entry

    rows = []
    for arm in ARMS:
        arm_rows = []
        for lr in LEARNING_RATES:
            for warmup in WARMUPS:
                label = f"lr{lr}_w{warmup}_{arm}"
                entry = checkpoints[label]
                row = {"arm": arm, "seed": 42, "lr": lr, "warmup_steps": warmup, "checkpoint": entry["path"]}
                for name in ("prefix", "disjoint_tail"):
                    metrics = entry["slices"][name]
                    for metric in ("tokens_evaluated", "nll", "ppl"):
                        value = metrics[metric]
                        if not math.isfinite(value):
                            raise ValueError(f"Non-finite {name} {metric} for {label}")
                        row[f"{name}_{metric}"] = value
                arm_rows.append(row)

        best_nll = min(row["prefix_nll"] for row in arm_rows)
        for row in arm_rows:
            row["best_by_prefix"] = row["prefix_nll"] == best_nll
            row["best_at_lr_edge"] = row["best_by_prefix"] and row["lr"] in (LEARNING_RATES[0], LEARNING_RATES[-1])
        rows.extend(arm_rows)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        rows = summarize_grid(json.loads(args.audit_json.read_text(encoding="utf-8")))
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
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
