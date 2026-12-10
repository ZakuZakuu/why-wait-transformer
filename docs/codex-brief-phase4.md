# Codex brief — Phase 4 / Slurm 16 (tokens-per-parameter sweep)

Read first: `AGENTS.md`, `docs/preregistration-amendment-3.md` (the design; follow it exactly), `slurm/14_final_batch_a100.sbatch` (reuse its helpers and style: `run_cell`, `prepare_init`, `record_run`, resume-by-manifest, status files, audit, archive), `scripts/make_config.py`, `scripts/make_shared_init.py`, `scripts/select_cell.py`, `tests/test_slurm_phase3.py` (mock-based test pattern).

Hard rules: no changes to `src/why_wait/` are expected; do not change behaviour of existing scripts (additive options only, if any). Do not touch `notebooks/`, `uv.lock`, `results/`. Do not commit. Finish with `uv run pytest -v` and report the tail.

## Deliverable: `slurm/16_dn_sweep_a100.sbatch` + `tests/test_slurm_phase4.py`

The user submits with `sbatch` from the repo on the login node, but every parameter must still have a hard-coded default (no env vars required). Header: `--partition=gpu --gres=gpu:a100:1 --cpus-per-task=4 --time=23:00:00`, job name `ww-dn-sweep`. Same git fetch/checkout/venv preamble as Slurm 14. Single GPU, everything sequential. Outputs under `results/phase4/`. Final-only checkpoints.

### Cells (in this order, cheapest first)

| size | d_model / n_heads / d_ff | budgets (tokens) | base lr S / P |
|---|---|---|---|
| d256 | 256 / 4 / 704 | 25M, 50M, 200M, 500M | 4.8e-3 / 4.8e-3 |
| d512 | 512 / 8 / 1408 | 50M, 200M | 1.2e-3 / 2.4e-3 |
| d768 | 768 / 12 / 2112 | 300M | 1.2e-3 / 1.2e-3 |

Order: d256 25M → 50M → 200M → 500M, then d512 50M → 200M, then d768 300M.

### Per cell and arm (Serial uses `configs/e1_serial_a100.json` as base, Parallel `configs/e1_parallel_a100.json`)

- `warmup = min(300, round(0.1 * steps))`, `steps = ceil(tokens / 32768)` (25M → 763 steps → 76; 50M → 1526 → 153; ≥100M → 300). Compute in a small Python/`Decimal` helper or bash integer math; test the three values.
- Data dir: `data/prepared_fineweb_100m` if tokens ≤ 100M, else `data/prepared_fineweb_500m`.
- Shared init per (size, seed): d512 → `results/e1_a100_seed{S}/shared_init.pt`; d256/d768 → `prepare_init` with the same labels/paths as Slurm 14 (`results/phase3/inits/width_d{D}_seed{S}/shared_init.pt`; `make_shared_init.py` skips identical files and refuses different ones). Both arms load the same file.
- seed 42: run `base` and `shifted` lr, where shifted = base×2 if tokens < 100M, base/2 if tokens > 100M (format lrs like Slurm 14, e.g. `9.6e-3`, `2.4e-3`, `6e-4`, `3e-4`).
- Select with `select_cell.py --seeds 42` over {base, shifted}. **One-directional extension**: if the best is `shifted`, run one more step in the same direction (×2 or /2) and re-select over all three; if the best is `base`, stop. At most one extension. If re-selection fails, keep the earlier best.
- Run seed 123 at the selected lr.
- Layout: `results/phase4/d{D}_{TOKENS}/lr{LR}_seed{S}/{serial,parallel}` with TOKENS like `25m`, `50m`, `200m`, `300m`, `500m`.
- Resume safety and failure isolation as in Slurm 14 (skip runs with `run_manifest.json`; a failed run is recorded and the job continues with independent work; a failed selection skips only that arm's seed 123).

### End of job

- Full-val audit (`eval_full_val.py`, batch 32, prefix 262144) of every new final checkpoint, one JSON per size: `results/phase4/full_val_d{256,512,768}.json`; use the 500M data dir for cells > 100M, the 100M data dir otherwise (val.bin is byte-identical; if a size mixes both, split into two audit calls/JSONs such as `full_val_d256_short.json` / `full_val_d256_long.json`).
- `results/phase4/run_status.txt` (ok / failed / skipped per run, plus the selected lr per cell and arm in a `selections.tsv`).
- Archive `~/phase4_dn_results.tar.gz` with `--exclude='*.pt'` containing `results/phase4`.
- Print the date at each cell boundary; print an estimated remaining-time line using these A100 rates: d256 6.0 min / 100M tokens, d512 11.7, d768 17.6.

### Test (`tests/test_slurm_phase4.py`)

Mock `git`, `python`, `nvidia-smi`, `tar` like `test_slurm_phase3.py`; with no env vars: check the full planned run list (dirs, lrs, seeds, warmups, target tokens, data dirs, init paths, final-only checkpoints) for a scenario that exercises (a) best = base (no extension), (b) best = shifted then extension, for both directions (<100M and >100M); check resume (second invocation reruns only removed runs) and that audit + archive run after a failure.

## Report

Files changed, how each rule was implemented, expected total wall time, deviations, `uv run pytest -v` tail.
