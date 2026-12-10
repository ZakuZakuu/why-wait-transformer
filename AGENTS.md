# Workspace Rules (`why-wait-transformer`)

These rules apply to all coding agents (Antigravity, Codex CLI, etc.) working in this repository.

## 1. Frozen Experiment Scope (E0–E3 Only)

- Reference proposal: `docs/research-proposal.md` (v0.2, CUHKSZ NLP Final Project Track B2 × Stanford CS336).
- **In scope**:
  - **E0**: Self-implemented core pipeline & Colab Pro GPU smoke test (`scripts/run_smoke.py`).
  - **E1**: Matched-budget Serial vs. Parallel pretraining comparison (loss/PPL, throughput, peak memory, wall time, 8–10 checkpoints).
  - **E2**: Checkpoint × Layer single-layer `alpha = 0` intervention (`src/why_wait/eval_intervene.py`, `delta_NLL` heatmap).
  - **E3**: B2 system control fixing effective batch size while varying `(micro_batch_size, grad_accum_steps)` + `torch.profiler` (`src/why_wait/profile_bench.py`).
  - **E4 (optional, inference-only)**: Lightweight prefix/repetition probe if time permits.
- **Explicitly out of scope (DO NOT implement or expand into)**:
  - Cross-depth full pretraining, multi-GPU distributed training, CUDA Streams / custom operator fusion, custom Triton kernels, large downstream benchmark suites, or 0.5B-scale training.
- **Approved exceptions (2026-12-09, Amendment 2)**: a 2-GPU NCCL all-reduce **communication-only** microbenchmark (no distributed training; run on a 2×A30 pair via `slurm/15_comm_bench_a30.sbatch`, because the A100 `gpu` partition allows 1 GPU per job), a width sweep up to d_model 768 (~64M params, 100M tokens), and benchmark-only `serial_fused` / `parallel_grouped` / hybrid fusion variants built from plain `torch` matmuls (no custom kernels). Slurm 14 was declared final; **Amendment 3 (2026-12-10)** adds Slurm 16, a tokens-per-parameter sweep (d256/d512/d768, 25M–500M tokens, single A100) to test a hypothesis raised by Slurm 14.

## 2. Mandatory Self-Implementation & Experimental Controls

- Core modules under `src/why_wait/` **MUST remain self-implemented**:
  - `tokenizer.py`: byte-level BPE (`ByteBPETokenizer`).
  - `model.py`: `RMSNorm`, RoPE, `CausalSelfAttention`, `SwiGLU`, `TransformerBlock`, `GPTModel`.
  - `optimizer.py`: decoupled `AdamW`, `cosine_lr_schedule`, `clip_grad_norm`.
  - `data.py`, `train.py`, `eval_intervene.py`, `profile_bench.py`.
- **DO NOT** replace core components with Hugging Face `transformers`, `tokenizers`, `tiktoken`, `torch.optim.AdamW`, or high-level Trainer frameworks.
- Preserve strict controlled-experiment parity between Serial and Parallel runs:
  - Independent `norm1` and `norm2` (`RMSNorm`) in both Serial and Parallel blocks.
  - Production Parallel forward path MUST use `self.mlp(self.norm2(x))` directly (no `0 * a` pseudo-dependency during training).
  - Match tokenizer, document-level train/val split, data order, shared initial weights, effective batch size, optimizer, LR schedule, precision, and token budget.

## 3. Environment, Workflow & Verification

- **Local Python**: Use `uv` (`.venv` at repo root). Run unit tests with `uv run pytest -v`.
- **Compute split**:
  - Local: development, CPU unit tests, plotting, report writing.
  - Colab Pro: E0 GPU smoke tests, quick debugging, lightweight inference/eval (`notebooks/` stays a thin launcher calling `.py` scripts).
  - A100 dev server: reserved strictly for verified formal runs (E1/E3). Code is synced via Gitee mirror (`https://gitee.com/ZakuZakuu/why-wait-transformer.git`); always remind the user to click Gitee's sync button after pushing new commits to GitHub before submitting a Slurm job.
- **Artifacts**: Never commit `.venv/`, large `.pt` checkpoints, or raw datasets. Commit only lightweight CSVs, plots, configs, and run manifests.
- **Verification**: Always run `uv run pytest -v` after modifying `src/why_wait/` or `scripts/` and confirm all tests pass.
