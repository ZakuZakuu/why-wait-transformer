# Pre-registration: Phase-2 Experiments (written before any Phase-2 run)

Written on 2026-12-06, **before** running any of the experiments below. Commit this file before submitting Slurm 1. Any later change must be a new commit with a stated reason. Do not silently edit the predictions.

Story question: *Why did parallel Attention+MLP blocks disappear from mainstream LLMs?* See `docs/related-work.md`.

---

## Exp-1 Fair tuning grid (Slurm 1)

**Design**: 100M tokens, seed 42. The grid is `lr ∈ {3e-4, 6e-4, 1.2e-3}` × `warmup ∈ {150, 300}` × `{Serial, Parallel}`, with `min_lr = lr / 10` and everything else as in the current E1 configs. Two of the six cells, `(6e-4, 150)` and `(6e-4, 300)`, already exist, so 8 runs are new. Also run w300 seed 123 for both arms. Rerun w300 Serial for seed 42 and seed 123 with dense checkpoints for Exp-2.

**Selection protocol (fixed now)**:
- Pick each arm's best `(lr, warmup)` by the final NLL on the **262k validation prefix**.
- Report the headline comparison on the **disjoint 2.44M validation tail**. This keeps the selection and reporting sets separate.
- If the best cell is at the grid edge (`lr = 1.2e-3` or `3e-4`), add one more lr in that direction before drawing conclusions.

**Predictions (priors, not results)**:
- P1.1: The best-of-each gap (Parallel − Serial) is between 0 and +0.05 NLL, so Serial is still slightly better. Confidence: moderate.
- P1.2: Parallel is less sensitive to warmup than Serial. Measure: at each lr, compute the absolute change in final NLL between warmup 150 and 300, then take the mean over lrs. Prediction: Serial's value > 2× Parallel's value. Confidence: moderate-high, based on the existing 0.093 vs 0.004.
- P1.3: The sign of (Parallel − Serial) differs across at least one pair of grid cells. If this holds, report "the sign of the gap depends on the recipe".

**Decision rule**: if either arm's best cell is not `(6e-4, 300)`, rerun 500M for both arms with each arm's own best cell (about 2h). If both arms' best cell is `(6e-4, 300)`, the existing 500M results stand.

## Exp-2 E2 on the matched recipe and controls (Slurm 2)

**Design**: run the α-intervention on the dense-checkpoint Serial runs with the recipe chosen in Exp-1 (expected: w300, seeds 42 and 123) and on the final 500M Serial checkpoints. Add two controls:
- (a) **resample**: the MLP input uses `x + a_perm`, where `a_perm` is the same layer's attention output from a different sequence in the batch;
- (b) **reverse injection** on Parallel checkpoints: the MLP input uses `x + a`, the inverse of Serial's α=0.

**Predictions**:
- P2.1: The Block 0 ΔNLL(α=0) at the final checkpoint stays ≥ 0.5 under the matched recipe. In other words, the Block 0 cliff is not an artifact of warmup=150.
- P2.2 (timing): define t\* as the first checkpoint where the Block 0 ΔNLL(α=0) is > 0.5. We do not commit to a direction. If t\* moves from about step 150 to about step 300 with warmup, report it as "linked to the schedule". If it stays near step 150, report it as "driven by data or optimization, independent of warmup end".
- P2.3: The Block 0 ΔNLL under resample is ≥ 50% of its ΔNLL under zero-ablation. If it is lower, the α=0 effect is mostly out-of-distribution, and the E2 claims are downgraded in the report.
- P2.4: Reverse injection into Parallel Block 0 gives a ΔNLL smaller than Serial's Block 0 ΔNLL at α=0. If it is comparable, E2 mainly measures generic sensitivity to perturbation, and we say so.

## Exp-3 Fusion benchmark (Slurm 2)

**Design**: compare four variants: Serial, Parallel (unfused), Parallel fused-input (QKV + W1 + W3 in one matmul, gains folded in), and Parallel fused-input+output (`[Wo | W2]` in one matmul). Run each in eager and SDPA attention modes. Measure (i) training throughput at the E3 knee `mb16_ga2` and (ii) forward latency at batch 1 with seq ∈ {128, 512}. The fused model must match the unfused Parallel model (fp32 `allclose`, forward and backward).

**Predictions** (low confidence; this has never been measured at this scale):
- P3.1: Unfused Parallel vs Serial training throughput stays within ±3%. This is consistent with the existing +1%.
- P3.2: Fused Parallel vs unfused Parallel gives ≤ +10% training throughput at this size (d_model = 512).
- P3.3: SDPA alone gives a larger speedup than fusion alone. Existing data: SDPA +51%.

## Optional: Hybrid-L0-Serial under the matched recipe (Slurm 2, about 12 min)

- P4.1: The final NLL falls between Parallel and Serial. No direction committed. Compare qualitatively with FAL (first-layer attention matters most).

## Reporting commitments

- Report every grid cell. Do not report only the winner.
- Label n for every number. With n ≤ 2, report min–max, not a CI.
- Claims about multi-GPU communication, MoE and large scale are **inferences from the literature**. Label them as such and keep them separate from what we measured.
