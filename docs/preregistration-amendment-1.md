# Pre-registration Amendment 1 (2026-12-07)

**Context (disclosed):** this amendment was written **after** seeing the seed-42 tuning grid from Slurm 10 (`results/phase2_tuning_grid/SUMMARY.md`). In that grid both arms' best cells are at the upper lr edge (1.2e-3). The original pre-registration (`docs/preregistration.md`, commit 3c87b6a) is unchanged. This file only **adds** runs and tightens the selection rule. It does not alter any earlier prediction.

## Added runs (Slurm 12)

1. **Mandatory edge extension (rule in the original pre-registration):** seed 42, `lr = 2.4e-3`, `warmup ∈ {150, 300}`, `{Serial, Parallel}`.
2. **Pre-emptive second extension:** seed 42, `lr = 4.8e-3`, same warmups and arms. This avoids another round trip if 2.4e-3 is again at the edge.
3. **Second seed for the high-lr region:** seed 123, `lr ∈ {1.2e-3, 2.4e-3}`, `warmup ∈ {150, 300}`, `{Serial, Parallel}`.

All other settings are as in the original grid (100M tokens, `min_lr = lr / 10`, shared init per seed).

## Selection rule (replaces "seed-42 prefix only")

- **Candidate cells** are the cells that have both seeds (42 and 123).
- Each arm's best cell has the lowest **mean prefix NLL over the two seeds**.
- If a seed-42-only cell (lr = 4.8e-3) has a lower seed-42 prefix NLL than the seed-42 prefix NLL of the chosen candidate, run seed 123 for that cell before concluding.
- If the best cell is still at the edge, extend lr once more.
- The headline 100M comparison is the **mean disjoint-tail NLL over two seeds** at each arm's best cell. Report the per-seed values and the min–max.

## Predictions for the added runs (written after seeing seed-42 data, so weaker evidence than the originals)

- A1.1: At the best cells, Parallel stays ahead of Serial on both seeds. If the sign differs between seeds, we report "no reliable difference after tuning".
- A1.2: Serial's warmup sensitivity stays larger than Parallel's at `lr = 2.4e-3` (same metric as P1.2).
- A1.3: At least one arm degrades or becomes unstable at `lr = 4.8e-3`.

## Downstream (unchanged rule, restated)

The best cells are not `(6e-4, 300)`, so **500M is rerun** for both arms with each arm's selected cell, on seeds 42 and 123. Slurm 11 (E2 controls + fusion benchmark) then uses the selected Serial recipe for the dense-checkpoint E2.
