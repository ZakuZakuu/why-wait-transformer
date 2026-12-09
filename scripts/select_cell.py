"""Select a learning rate by final validation-prefix NLL on a complete grid."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path


def select_cell(grid: list[str], seeds: list[int], manifests: list[Path]) -> tuple[str, str, str]:
    spellings = {Decimal(lr): lr for lr in grid}
    if (not 1 <= len(seeds) <= 2 or len(set(seeds)) != len(seeds)
            or len(spellings) != len(grid) or not all(lr.is_finite() and lr > 0 for lr in spellings)):
        raise ValueError("Expected distinct positive LRs and one or two distinct seeds.")
    expected = {(seed, lr) for seed in seeds for lr in spellings}
    scores = {}
    for path in manifests:
        doc = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        cell = (int(doc["seed"]), Decimal(doc["config"]["train"]["lr"]))
        nll = Decimal(doc["final_val_nll"])
        if cell not in expected or cell in scores or not nll.is_finite():
            raise ValueError(f"Unexpected, duplicate, or non-finite cell in {path}.")
        scores[cell] = nll
    if scores.keys() != expected:
        missing = ", ".join(f"seed {seed}, lr {lr}" for seed, lr in sorted(expected - scores.keys()))
        raise ValueError(f"Missing manifest cells: {missing}")

    # A tie goes to the smaller learning rate.
    best = min(spellings, key=lambda lr: (sum(scores[seed, lr] for seed in seeds), lr))
    if len(seeds) != 1 or len(spellings) == 1:
        return spellings[best], "none", "-"
    if best == min(spellings):
        return spellings[best], "low", f"{(best / 2).normalize():e}"
    if best == max(spellings):
        return spellings[best], "high", f"{(best * 2).normalize():e}"
    return spellings[best], "none", "-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lrs", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--manifests", nargs="+", required=True, type=Path, help="Paths to run_manifest.json files")
    parser.epilog = "Standard output is TSV: selected LR, edge (low/high/none), outward LR (or -)."
    args = parser.parse_args()
    try:
        print(*select_cell(args.lrs, args.seeds, args.manifests), sep="\t")
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
