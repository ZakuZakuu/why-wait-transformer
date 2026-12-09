# Codex brief — Phase 3 / Slurm 14 (final experimental batch)

Read first: `AGENTS.md`, `docs/preregistration-amendment-2.md` (the design; follow it exactly), `slurm/13_run_500m_tuned_a100.sbatch` and `slurm/11_e2_fusion_a100.sbatch` (templates), `src/why_wait/fused_parallel.py`, `src/why_wait/profile_bench.py`, `scripts/run_e1.py` (how `shared_init.pt` is created), `scripts/run_single.py`, `scripts/eval_full_val.py`, `tests/test_slurm_phase2.py` (mock-based Slurm test pattern).

Hard rules: keep core modules self-implemented (no HF / tiktoken / torch.optim.AdamW). Do not change behaviour of any existing default code path; all existing tests must still pass. Do not touch `notebooks/`, `uv.lock`, or anything under `results/`. Do not commit; leave changes in the working tree. Finish by running `uv run pytest -v` and reporting the result.

## 1. Residual-scaled init (model.py)

- Add `ModelConfig.init_scheme: str = "normal"`; allowed values `"normal"`, `"residual_scaled"`; reject others.
- `"residual_scaled"`: `attention.wo.weight` and `mlp.w2.weight` get std `0.02 / sqrt(2 * n_layers)`; everything else unchanged.
- `"normal"` must be **bit-identical** to the current init for the same seed (test it by comparing to a state dict produced by the current code path, e.g. hard-code a checksum computed before your change, or build it via the same RNG sequence).
- Legacy configs/checkpoints without the field keep working.

## 2. Benchmark-only fusion variants

Extend `fused_parallel.py` (or add `fused_blocks.py`, re-exporting the old names):
- **Grouped fusion** for one block (serial or parallel): QKV as one matmul on `rms(x)` with `norm1` gains folded into the weight; W1/W3 as one matmul on the MLP input with `norm2` gains folded. MLP input is `x + a` for serial blocks, `x` for parallel blocks. Separate `wo` and `w2` outputs.
- Keep the existing full fusion (`FusedParallelBlock`) unchanged.
- `fuse_model(model, mode)`, `mode ∈ {"grouped", "full_in", "full_inout"}`. For a hybrid model with `mode="full_inout"`: serial layers → grouped, parallel layers → full in+out. `fuse_parallel_model` stays backward compatible.
- `fold()` / eval / grad semantics same as the existing class.
- Tests (CPU, fp32): fused forward == unfused forward (atol 1e-5) for serial grouped, parallel grouped, hybrid {0,1,7} full_inout; gradients flow in train mode.

In `profile_bench.py` / `run_e3.py`:
- New variants: `serial_fused` (serial + grouped), `parallel_grouped`, `hybrid017` (serial_layers `[0, 1, n_layers-1]`, unfused), `hybrid017_fused`.
- Add `--fusion-variants NAME ...`. Without it, `--fusion-benchmark` keeps running exactly the old 4 variants (backward compatible).
- Rotation, repeats, latency settings, output JSON format unchanged.

## 3. 2-GPU all-reduce microbenchmark

`scripts/comm_bench.py`, launched as `torchrun --standalone --nproc_per_node 2 scripts/comm_bench.py ...`:
- NCCL `all_reduce` (sum) on bf16 tensors of shapes `1x1xd`, `1x512xd`, `16x512xd` with `d=512` (CLI configurable); 20 warmup and 200 timed iterations (CUDA events, barrier before each timed op); report median, p10, p90 in microseconds, bytes, and algorithmic bandwidth.
- Rank 0 writes JSON, including torch/NCCL versions and the output of `nvidia-smi topo -m` (captured with subprocess; tolerate failure).
- `--backend gloo --device cpu` option so a CPU test can run it with world size 2 (tiny iteration counts).

## 4. Helpers

- `scripts/make_shared_init.py --cfg CFG --seed S --out PATH`: reproduce exactly what `run_e1.py` does (`set_seed(seed)`, build `GPTModel` on CPU, save `state_dict`). Test that it matches `run_e1.py`'s file for the same config/seed. Refuse to overwrite an existing file with different content; skip if identical.
- `scripts/make_config.py --base CFG --out PATH [--lr X] [--warmup N] [--seed S] [--d-model D --n-heads H --d-ff F] [--serial-layers ...] [--init-scheme ...] [--target-tokens T] [--final-only-checkpoint] [--run-name NAME]`: writes a derived config; `min_lr = lr/10` (Decimal); `--final-only-checkpoint` sets `checkpoint_steps` to just the final step (computed as in the existing configs: 100M → 3052, 500M → 15259; derive it from target_tokens and tokens_per_step the same way the training loop does).
- `scripts/select_cell.py`: reads `run_manifest.json` files (selection metric = `final_val_nll`, the 262k prefix) and implements (a) best lr for one seed, reporting whether it is at a grid edge, (b) best lr by two-seed mean. Prints machine-readable output for bash. Unit-tested on fake manifests.

## 5. `slurm/14_final_batch_a100.sbatch`

The user submits by **pasting the script into a web page: no env vars arrive**. Every parameter must have a hard-coded default (env vars may override). `#SBATCH --gres=gpu:a100:2 --cpus-per-task=8 --time=20:00:00`. Same git fetch/checkout/venv preamble as Slurm 13. Data: `data/prepared_fineweb_100m` for 100M runs, `data/prepared_fineweb_500m` for 500M runs. All outputs under `results/phase3/`. New runs save **only the final checkpoint**.

Phases:
- **Phase 0 (nothing else running)**: (0a) fusion benchmark with all 8 variants, eager then SDPA, d512 model cfg `configs/e1_serial_a100.json`, shared init `results/e1_a100_seed42/shared_init.pt`, on GPU 0 → `results/phase3/fusion_v2_{eager,sdpa}`. (0b) comm bench across both GPUs → `results/phase3/comm_bench.json`.
- **Phase 1: two background streams**, `CUDA_VISIBLE_DEVICES=0` and `=1`, each logging to `results/phase3/logs/stream{0,1}.log`; `wait` on both and record exit codes; Phase 2 runs regardless.
  - **Stream 0 — width sweep** (100M, warmup 300, 8 layers, head_dim 64, `d_ff = 2.75 d`): d256 (4 heads, d_ff 704) lr {1.2e-3, 2.4e-3, 4.8e-3}; d768 (12 heads, d_ff 2112) lr {6e-4, 1.2e-3, 2.4e-3}; Serial and Parallel; seed 42. Per (size, arm): pick best by seed-42 prefix; if at a grid edge, run one more lr step outward (×2 or ÷2) once, then re-select. Then run seed 123 at each (size, arm) best. Shared init per (size, seed) via `make_shared_init.py` (base cfg = the serial cfg of that size; both arms load it). Layout `results/phase3/width_d{D}/lr{LR}_seed{S}/{serial,parallel}` (an extension run of only one arm only creates that arm).
  - **Stream 1**, in order:
    1. 500M Parallel lr 1.2e-3 w300, seeds 42/123, init `results/e1_a100_seed{S}/shared_init.pt` → `results/phase3/e1_500m_parallel_lr1.2e-3_seed{S}`.
    2. Hybrid serial_layers [0,1,7], 100M, lr {1.2e-3, 2.4e-3} × seeds {42,123}, same shared inits → `results/phase3/hybrid017/lr{LR}_seed{S}`; select by two-seed mean prefix; then 500M at that lr, seeds 42/123 → `results/phase3/hybrid017_500m_lr{LR}_seed{S}`.
    3. Seed 7, 100M, Serial (1.2e-3, 300) and Parallel (2.4e-3, 300); shared init created for seed 7 from the d512 serial cfg → `results/phase3/seed7/{serial,parallel}`.
    4. Residual-scaled init, 100M, Serial (1.2e-3, 300) and Parallel (2.4e-3, 300), seeds 42/123; new shared init per seed with `init_scheme=residual_scaled` → `results/phase3/resinit_seed{S}/{serial,parallel}`.
  - Verify the data order depends only on the config seed, so arms with the same seed see identical batches (state it in your report).
  - **Resume safety**: skip any run whose `run_manifest.json` already exists. A failed run is logged, and the stream continues with steps that do not depend on it.
- **Phase 2**: `eval_full_val.py` (batch 32, prefix 262144) on every new final checkpoint → `results/phase3/full_val_{width,500m,hybrid,seed7,resinit}.json` with clear labels; write `results/phase3/run_status.txt` (each run: ok / failed / skipped). Pack `~/phase3_final_results.tar.gz` with `--exclude='*.pt'` containing `results/phase3`.
- Print the date at each phase boundary.

Test `slurm/14` like `tests/test_slurm_phase2.py`: mock `git`, `python`, `torchrun`, `nvidia-smi` and the selection outputs; with **no env vars set**, check the planned commands (counts, lrs, seeds, GPU assignment per stream, the edge-extension path, final-only checkpoints, archive command).

## Report

When done, summarise: files changed, how each requirement was met, anything you could not do or deviated on, the expected wall time per stream, and the full `uv run pytest -v` tail.
