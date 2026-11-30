# Why Wait? Exploring the Value of Sequential Computation in Transformers

CUHKSZ NLP Final Project (Fall 2026, Group 44, Track B2) × Stanford CS336.

Research proposal: [`docs/research-proposal.md`](docs/research-proposal.md)

## Research Questions

- **RQ1 (E1)**: Under matched parameters, data, and token budget, how do Serial (`norm2(x + a)`) and Parallel (`norm2(x)`) Transformer blocks compare in held-out loss/PPL, throughput (`tokens/s`), peak memory, and wall-clock time?
- **RQ2 (E2)**: On a trained Serial model, how does sensitivity to severing the same-layer `Attention → MLP` path (`alpha = 0` at a single layer) evolve across training checkpoints and layer depth?
- **B2 System Control (E3)**: Fixing the Serial model and effective batch size, how do different `(micro_batch_size, grad_accum_steps)` settings trade off throughput and peak GPU memory?

## Repository Structure

```text
why-wait-transformer/
├── README.md
├── pyproject.toml
├── .gitignore
├── docs/
│   └── research-proposal.md      # Research proposal (v0.2)
├── configs/                      # JSON configs for smoke, E1 (A100), and E3
├── src/why_wait/
│   ├── tokenizer.py              # Self-implemented byte-level BPE tokenizer
│   ├── model.py                  # RMSNorm, RoPE, Causal MHA, SwiGLU, Serial/Parallel blocks
│   ├── optimizer.py              # Self-implemented AdamW + cosine LR schedule
│   ├── data.py                   # Deterministic doc split & resumable token stream
│   ├── train.py                  # Training loop, grad accum, checkpoint/resume, timing
│   ├── eval_intervene.py         # E2: Checkpoint × Layer alpha-intervention evaluation
│   └── profile_bench.py          # E3: Micro-batch / grad-accum benchmark & PyTorch Profiler
├── tests/                        # Fast CPU unit tests (tokenizer, model, optimizer)
├── scripts/
│   ├── run_smoke.py              # End-to-end E0 smoke test (Colab / local)
│   └── plot_e2_heatmap.py        # Generate delta_NLL heatmap from E2 CSV
├── notebooks/
│   └── colab_smoke_entry.ipynb   # Colab Pro entry point
├── results/                      # Lightweight CSVs, plots, run manifests
└── report/                       # Poster and 6-page final report sources
```

## Quick Start (Local / Colab)

```bash
# 1. Install in editable mode
pip install -e ".[dev]"

# 2. Run CPU unit tests (no large downloads required)
pytest -v

# 3. Run E0 end-to-end smoke test (train Serial & Parallel, resume check, E2 CSV + heatmap, E3 micro-batch bench)
python scripts/run_smoke.py --out-dir results/smoke_run
```

## Current Status

- [x] Research proposal finalized (`docs/research-proposal.md`)
- [x] Repository skeleton & self-implemented core modules (`src/why_wait/`)
- [x] E0 Colab Pro smoke test verified with real logs (`results/smoke_run/`)
- [ ] A100 pilot & frozen formal config
- [ ] E1–E3 formal experiments

## E0 Verified GPU Smoke Test (2026-11-30)

- **Environment**: Google Colab Pro (`Tesla T4`), Python `3.13.16`, PyTorch `2.14.1+cu130`, `BF16 supported: True`
- **Repro Commands**:
  ```bash
  pytest -v
  python scripts/run_smoke.py --out-dir results/smoke_run
  ```
- **Results** (`6 passed` unit tests; E0 smoke wall time: `7.70s`):
  - **Serial** (`464,128` params): `val_nll` `6.1851 → 4.2119` (PPL `67.49`), `19,824 tok/s`, peak alloc `32.00 MB`
  - **Parallel** (`464,128` params): `val_nll` `6.1791 → 3.9790` (PPL `53.46`), `20,887 tok/s`, peak alloc `31.75 MB`
  - **Checkpoint Resume Consistency**: `|val_nll_resumed - val_nll_full| = 0.0` (bit-exact match from `step 6 → 12`)
  - **E2 & E3 Artifacts**: `results/smoke_run/e2_smoke.csv`, `results/smoke_run/e2_smoke_heatmap.png`, `results/smoke_run/e3_bench/e3_system_bench.json` (`mb4_ga2`: `20,944 tok/s` / `32.00 MB` vs. `mb8_ga1`: `24,774 tok/s` / `36.22 MB`), and `profile_mb*.txt`
