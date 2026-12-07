# Codex Task Brief: Phase-2 Code (do NOT run any GPU training)

Read `AGENTS.md`, `docs/preregistration.md`, and `README.md` first. Follow every rule in `AGENTS.md`:
- Core modules stay self-implemented.
- No HF / `torch.optim.AdamW`.
- **Do not change the production Serial/Parallel forward paths or the existing configs/results.**
- Finish with `uv run pytest -v`. All tests must pass.

## Task 1: Fused-projection Parallel benchmark (E3 extension)

Goal: show how much speed Parallel gains when its independence is exploited by fusing matmuls. The fused model must be **mathematically identical** to the trained Parallel model.

- Add a benchmark-only module, e.g. `src/why_wait/fused_parallel.py`. **Do not modify `model.py`'s `TransformerBlock`.**
  - `FusedParallelBlock`: built from an existing Parallel `TransformerBlock` and shares its parameters.
  - Math: `RMSNorm(x) = g ⊙ x / rms(x)`. Compute `u = x / rms(x)` once. Then
    - `W_in = cat([wq.W * g1, wk.W * g1, wv.W * g1, w1.W * g2, w3.W * g2], dim=0)` (`W` has shape `(out, in)`; `g` broadcasts over the input dim), and
    - one `F.linear(u, W_in)`, then split into q, k, v, h1, h3.
  - Use the same RMSNorm eps and dtype handling as `model.RMSNorm`. Read it and match it exactly.
  - Output fusion variant: `y = x + F.linear(cat([attn_heads_out, silu(h1) * h3], -1), cat([wo.W, w2.W], dim=1))`.
  - Training mode: build `W_in` inside `forward()` from live parameters, so gradients reach the original `wq/wk/wv/w1/w3/g1/g2`. Inference mode: an optional `fold()` that precomputes static weights.
  - Must support `use_sdpa` True/False. Reuse `apply_rotary_emb` and the attention math from `model.py`.
  - A helper that converts a whole `GPTModel` with `parallel=True` (no `serial_layers`) into a fused model. Raise an error for Serial or hybrid models.
- Tests (`tests/test_fused_parallel.py`, CPU, fp32, small config):
  - forward logits `allclose` to the unfused Parallel model (atol around 1e-5);
  - **gradients of every original parameter** `allclose` after `loss.backward()`;
  - both input-only and input+output fusion; both `use_sdpa` settings;
  - rejects Serial models.
- Extend the benchmark (`profile_bench.py` and/or `scripts/run_e3.py`, flag-gated, existing behaviour unchanged):
  - variants: `serial`, `parallel`, `parallel_fused_in`, `parallel_fused_inout`, each crossed with `--use-sdpa`;
  - (i) training tokens/s and peak memory at `mb16_ga2` (same shared init, same data);
  - (ii) forward latency at batch 1 with seq ∈ {128, 512}: warmup iterations, `torch.cuda.synchronize`, median of N runs;
  - write a JSON similar to the existing `e3_system_bench.json`.

## Task 2: E2 controls

In `src/why_wait/eval_intervene.py` and `scripts/run_e2.py`, add new modes behind flags. The default output must stay byte-identical.
- **resample**: for the target layer, the MLP input is `norm2(x + a_perm)`, where `a_perm = a[perm]` over the batch dim (fixed-seed derangement, so no sequence keeps its own `a`). This needs a new hook in the forward pass. Do it without changing the default path. One option is an optional `intervene_attn_override` argument that is `None` by default.
- **reverse injection on Parallel checkpoints**: the existing `intervene_alpha` branch already computes `norm2(x + α·a)` regardless of `self.parallel`. However, `run_e2_intervention` asserts that α=1.0 is a no-op, which is **false for Parallel blocks**: for Parallel blocks, α=0 is the no-op. Make the no-op check aware of the block type, including `serial_layers` hybrids.
- Tests: the default path is unchanged; resample with the identity permutation equals the baseline; the Parallel no-op check passes at α=0; reverse injection at α=1 on a Parallel model changes the output.

## Task 3: Configs and Slurm (do not submit)

Follow the existing naming and the style of `slurm/0*.sbatch`.
- **Slurm 1** `slurm/10_tuning_grid_a100.sbatch` plus configs:
  - 8 new grid runs: `lr ∈ {3e-4, 1.2e-3}` × `warmup ∈ {150, 300}` × {S, P}, seed 42, 100M tokens, `min_lr = lr/10`;
  - w300 seed 123 for S and P;
  - w300 Serial with dense `checkpoint_steps` `[0, 50, 150, 300, 450, 600, 1000, 1500, 2000, 3052]` for seeds 42 and 123;
  - use the existing shared init per seed, the same way the existing seed-123 runs do;
  - also run `scripts/eval_full_val.py` on every final checkpoint, so the 262k prefix and the disjoint tail are both available.
- **Slurm 2** `slurm/11_e2_fusion_a100.sbatch`:
  - leave the recipe as a variable (`LR`, `WARMUP`). It is filled in after Slurm 1;
  - E2 (α ∈ {0, 0.05, 0.1, 0.5, 1}) plus resample on the dense Serial runs and on the 500M final Serial checkpoints;
  - reverse injection on the Parallel finals;
  - the fusion benchmark;
  - an optional Hybrid-L0-Serial run under the chosen recipe.
- Add a small script that summarizes the grid into a CSV, with every cell, both validation slices, and each arm's best cell marked under the pre-registered rule.

## Out of scope

Do not write a FAL implementation. Do not do a per-layer hybrid sweep, multi-GPU, Triton/CUDA kernels, or `torch.compile`. Do not edit README result tables.

## Deliverable

A summary of the changed files, the new tests, and the full `uv run pytest -v` output. Do not commit. A human and Claude will review first.
