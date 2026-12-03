# Why Wait? Exploring the Value of Sequential Computation in Transformers

CUHKSZ NLP Final Project (Fall 2026, Group 44, Track B2) × Stanford CS336.

Research proposal: [`docs/research-proposal.md`](docs/research-proposal.md)

## Research Questions

- **RQ1 (E1)**: Under matched parameters (`29.89M`), data, initial weights, and token budget, how do Serial (`norm2(x + a)`) and Parallel (`norm2(x)`) Transformer blocks compare in held-out loss/PPL, throughput (`tokens/s`), peak memory, and wall-clock time across short (`100M` tokens, 2 seeds) and long (`500M` tokens, ~`16.7 tok/param`) horizons?
- **RQ2 (E2 + Hybrid-L0-Serial)**: On trained Serial checkpoints, how does sensitivity to scaling the same-layer `Attention → MLP` edge (`m = mlp(norm2(x + α·a))`) evolve across checkpoints, layer depth, and intervention strength `α ∈ [0, 1]`? Does training a hybrid block (`Hybrid-L0-Serial`, only Block 0 serial) isolate the early-training effect?
- **B2 System Control (E3)**: Fixing the Serial model and effective batch size (`32` sequences = `16,384` tokens/step), how do `(micro_batch_size, grad_accum_steps)` and `use_sdpa` trade off throughput, peak GPU memory, and CUDA operator bottlenecks (`torch.profiler`)?

## Repository Structure

```text
why-wait-transformer/
├── README.md
├── AGENTS.md                     # Workspace rules & frozen scope
├── pyproject.toml
├── .gitignore
├── docs/
│   └── research-proposal.md      # Research proposal (v0.2)
├── configs/                      # JSON configs for E0 smoke, E1 (100M/500M/Hybrid), and E3
├── src/why_wait/
│   ├── tokenizer.py              # Self-implemented byte-level BPE (inverted index + lazy heap + chunk cache)
│   ├── model.py                  # RMSNorm, RoPE, Causal MHA, SwiGLU, Serial/Parallel/Hybrid blocks & α-hook
│   ├── optimizer.py              # Self-implemented decoupled AdamW + cosine LR schedule + grad clip
│   ├── data.py                   # Deterministic doc split, uint16 packing, SHA-256 & resumable TokenStream
│   ├── train.py                  # Training loop, grad accum, bit-exact checkpoint/resume, CUDA timing
│   ├── eval_intervene.py         # E2: Checkpoint × Layer α-intervention evaluation (with α=1 no-op check)
│   └── profile_bench.py          # E3: Fixed-effective-batch micro-batch benchmark & PyTorch Profiler
├── tests/                        # 29 fast offline CPU unit tests (tokenizer, model, optimizer, data, runners)
├── scripts/
│   ├── run_smoke.py              # End-to-end E0 smoke test
│   ├── prepare_data.py           # FineWeb-Edu streaming / local corpus -> doc split -> 8192 BPE -> .bin
│   ├── extend_train_data.py      # Zero-leakage extension of train.bin to >=520M tokens (frozen BPE & val.bin)
│   ├── run_e1.py                 # Paired Serial vs Parallel runner with strict parity & SHA-256 checks
│   ├── run_single.py             # Single-config runner (used for Hybrid-L0-Serial with shared_init.pt)
│   ├── run_e2.py                 # E2 intervention CSV & heatmap runner (supports multi-ckpt & single-ckpt sweep)
│   ├── run_e3.py                 # E3 system control runner (supports --use-sdpa and --variants)
│   ├── plot_e2_heatmap.py        # Single-CSV E2 heatmap plotter
│   └── plot_paper_figures.py     # Generates the 4 final 300 DPI publication figures under results/figures/
├── slurm/                        # Reproducible Slurm sbatch scripts (01_prepare_data .. 07_run_500m)
├── notebooks/
│   └── colab_smoke_entry.ipynb   # Thin Colab Pro launcher for E0 smoke test
├── results/                      # Committed lightweight JSON manifests, JSONL metrics, CSVs, profiler tables, PNGs
└── report/                       # Poster and 6-page final report sources
```

## Current Status

- [x] Research proposal finalized (`docs/research-proposal.md`)
- [x] 100% self-implemented core modules & 29 offline unit tests (`src/why_wait/`, `tests/`)
- [x] E0 Colab Pro (`Tesla T4`) GPU smoke test verified (`results/smoke_run/`, bit-exact resume diff `0.0`)
- [x] FineWeb-Edu 100M & 500M zero-leakage datasets prepared with self-implemented 8,192 BPE
- [x] Formal E1 (100M × 2 seeds, Hybrid-L0-Serial, 500M crossover), E2 (10 ckpt × 8 layers + 8-point `α` sweep), and E3 (4-point Pareto + SDPA + Profiler) completed on `A100-PCIE-40GB`
- [x] Final 4 publication-grade 300 DPI figures generated (`results/figures/`)
- [ ] Poster (due 2026-12-17 17:00) & 6-page Final Report (due 2026-12-25 23:59)

---

## Summary of Verified Formal Results (`NVIDIA A100-PCIE-40GB`, BF16)

All formal E1–E3 models share exact architecture (`vocab=8192, ctx=512, d_model=512, n_layers=8, n_heads=8, d_ff=1408, tie_embeddings=True`, **`29,893,120` parameters**) and `lr=6e-4 → 6e-5`, `wd=0.1`. Validation NLL in E1 (`32×16×512`) and E2 (`16×32×512`) is evaluated on the exact same fixed `262,144`-token validation prefix for paired comparison.

### E1: Serial vs. Parallel, Hybrid-L0-Serial, Warmup Ablation & 500M Replication

| Recipe / Horizon | Schedule (`warmup` / `steps`) | Seeds | Serial Val NLL / PPL (262k prefix) | Parallel Val NLL / PPL (262k prefix) | Gap (`P − S`, prefix) | Full 2.72M Val (`S / P`) | Throughput (`S / P`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **100M (`warmup=150`)** | `150 / 3,052` | `42, 123` (`n=2`) | `3.7204 / 41.28` | `3.6785 / 39.59` | `-0.0419` (Parallel) | `3.7232 / 3.6804` | `142.7k / 144.2k` |
| **100M Hybrid-L0-Serial** | `150 / 3,052` | `42` (`n=1`) | `3.6841 / 39.81` (Hybrid) | — | `-0.0411` vs Serial | `3.6880` (Hybrid) | `144.1k` |
| **100M (`warmup=300`)** | `300 / 3,052` | `42` (`n=1`) | **`3.6322 / 37.79`** | `3.6716 / 39.32` | **`+0.0395` (Serial wins)** | — | `142.6k / 144.1k` |
| **500M (`warmup=300`)** | `300 / 15,259` | `42` | **`3.1764 / 23.96`** | `3.2179 / 24.98` | **`+0.0415` (Serial wins)** | `3.1824 / 3.2234` | `132.8k / 136.0k` |
| **500M (`warmup=300`)** | `300 / 15,259` | `123` | **`3.1803 / 24.05`** | `3.2310 / 25.31` | **`+0.0507` (Serial wins)** | `3.1865 / 3.2328` | `133k / 136k` |
| **500M 2-seed Mean** | `300 / 15,259` | `n=2` | **`3.1784 / 24.01`** | `3.2245 / 25.14` | **`+0.0461` (Serial wins)** | **`3.1845 / 3.2281`** | `~1.05h`/branch |

- **Key E1 causal isolation**: Under `warmup=150` (100M, `n=2`), Parallel leads early (`-0.541` at step 250) and finishes `-0.0419` ahead, while `Hybrid-L0-Serial` reproduces `86.6%` of Serial's early lag at step 250 before catching Parallel (`3.6841`). Increasing **only** `warmup_steps: 150 → 300` at 100M barely moves Parallel (`-0.0039` NLL) but dramatically improves Serial by **`-0.0930` NLL** (`3.7252 → 3.6322`), flipping 100M to a **`+0.0395` Serial win**. On 500M tokens (`n=2`), Serial crosses over Parallel between `16.4M` and `32.8M` tokens on **both seeds** and maintains a **`+0.0461` NLL** lead (`+0.0437` on full `2.72M` val, PPL `24.16` vs `25.23`).
- **Full-Val 2.72M & Disjoint 2.44M Tail Audit** (`results/full_val_audit/full_val_summary.json`): All 9 final checkpoints preserve 100% identical rankings across the `262k` prefix, the completely disjoint `2.44M` tail, and the full `2.72M` validation stream (within `~0.003–0.006` NLL). Block 0's `α` cliff replicates identically on the `2.44M` disjoint tail (`+1.0078` at `α=0.0`, `+0.1086` at `α=0.1`, `+0.0028` at `α=0.5`).

### E2: Single-Layer `α` Intervention on Serial Checkpoints (`n=2` seeds)

- **Block 0 phase transition & cliff**: At `α=0.0`, Block 0 `ΔNLL` jumps from `+0.004` (step 50) to `+0.538` (step 150) and `+0.995` (step 3052; `+0.9970 / +0.9937`). Across the 8-point `α` sweep at step 3052, Block 0 drops sharply from `+0.995` (`α=0.0`) → `+0.281` (`α=0.05`) → `+0.105` (`α=0.10`) → `+0.0028` (`α=0.50`).
- **Blocks 1–7 U-shaped profile** (step 3052, `α=0.0`, 2-seed mean): `Block 1 (+0.133)` > `Blocks 2–5 (+0.013–0.016)` < `Block 6 (+0.025)` < `Block 7 (+0.044)`.

### E3: B2 System Control (Fixed Effective Batch = `32` seqs) & PyTorch Profiler

| Variant | Attention | Micro × Accum | Throughput (`tok/s`) | Speedup vs `4×8` | Peak Alloc VRAM | Top Self CUDA Ops |
| :--- | :---: | :---: | ---: | :---: | ---: | :--- |
| `mb4_ga8` | Eager | `4 × 8` | `57,674` | `1.00×` | `1,585.9 MiB` | `aten::copy_`, `aten::mul`, `aten::mm` (`2,736` calls) |
| `mb8_ga4` | Eager | `8 × 4` | `96,740` | `1.68×` | `2,638.0 MiB` | `aten::copy_`, `aten::mul`, `aten::mm` |
| **`mb16_ga2` (Pareto knee)** | Eager | `16 × 2` | **`135,514`** | **`2.35×`** | **`4,686.0 MiB`** | `aten::copy_` (`24.0%`), `aten::mul` (`20.5%`), `aten::mm` (`16.9%`, `684` calls) |
| `mb32_ga1` | Eager | `32 × 1` | `137,027` | `2.38×` | `8,702.4 MiB` | `+1.1%` throughput vs knee at `+85.7%` VRAM |
| **`mb16_ga2 + SDPA`** | SDPA | `16 × 2` | **`205,078`** | **`3.56×` (`+51.3%` vs Eager)** | **`3,207.4 MiB` (`-31.6%`)** | **`aten::mm` (`26.5%`)**, `aten::mul` (`20.7%`), `aten::copy_` (`16.8%`) |

### Data & Artifact Provenance

- **Corpus**: `HuggingFaceFW/fineweb-edu` (`sample-10BT`, split `train`), document-level split (`seed=42`, `val_ratio=0.02`), self-implemented `8,192`-vocab `ByteBPETokenizer` trained on `2,000,000` train-only chars.
- **100M Dataset (`prepared_fineweb_100m`)**: `129,302,505` train tokens (`sha256: 7ba092d2cc10daee2824d4e6299fae5e289f7db43a6f74d7a743783ae97cdffb`), `2,717,829` val tokens (`sha256: e19037bbc0e8da8d5fcd9700d6585732821835f6386ca71d2f8f1915ee86e374`).
- **500M Dataset (`prepared_fineweb_500m`)**: Zero-leakage extension reusing exact 100M train prefix + frozen `bpe.json` + verbatim `val.bin` (`520,000,060` train tokens, `sha256: 005e70d7dbd5d5c91b500f06d7c920a56908fc52923ac79ef4cd90e6c8b13942`).

---

## Quick Start & Full Reproduction

### 1. Install & Run Unit Tests (Local CPU)

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest -v   # 29 passed
```

### 2. Regenerate All 4 Publication Figures from Committed Logs (No GPU Needed)

```bash
.venv/bin/python scripts/plot_paper_figures.py
# Outputs under results/figures/ (300 DPI):
#   fig1_e1_100m_and_hybrid.png
#   fig2_e1_500m_crossover.png
#   fig3_e2_sensitivity_and_alpha_cliff.png
#   fig4_e3_pareto_sdpa_profiler.png
```

### 3. E0 End-to-End Smoke Test (Local CPU or Colab Pro GPU)

```bash
python scripts/run_smoke.py --out-dir results/smoke_run
```

Verified on Colab Pro (`Tesla T4`, Python `3.13.16`, PyTorch `2.14.1+cu130`, `BF16 supported: True`, wall time `7.70s`): `|val_nll_resumed - val_nll_full| = 0.0` (bit-exact checkpoint resume from step 6 → 12).

### 4. Full A100 Formal Experiment Reproduction (CLI / Slurm)

```bash
# 1. Prepare 100M FineWeb-Edu subset + self-implemented 8192 BPE (0 GPU; see slurm/01_prepare_data.sbatch)
python scripts/prepare_data.py --max-chars 500000000 --val-ratio 0.02 --seed 42 --vocab-size 8192 --out-dir data/prepared_fineweb_100m

# 2. Formal E1 (100M, seed=42), E2 (10 ckpts x 8 layers), and E3 (4-point eager) (see slurm/03_run_e1_e2_e3_a100.sbatch)
python scripts/run_e1.py --data-dir data/prepared_fineweb_100m --out-dir results/e1_a100_seed42
python scripts/run_e2.py --serial-run-dir results/e1_a100_seed42/serial --data-dir data/prepared_fineweb_100m --out-dir results/e2_a100_seed42 --alphas 0.0 0.5 --batch-size 16 --max-batches 32
python scripts/run_e3.py --data-dir data/prepared_fineweb_100m --out-dir results/e3_a100_seed42 --init-weights results/e1_a100_seed42/shared_init.pt

# 3. Seed 123 replication (see slurm/04_run_seed123_a100.sbatch)
python scripts/run_e1.py --data-dir data/prepared_fineweb_100m --serial-cfg configs/e1_serial_a100_seed123.json --parallel-cfg configs/e1_parallel_a100_seed123.json --out-dir results/e1_a100_seed123
python scripts/run_e2.py --serial-run-dir results/e1_a100_seed123/serial --data-dir data/prepared_fineweb_100m --out-dir results/e2_a100_seed123 --alphas 0.0 0.5 --batch-size 16 --max-batches 32

# 4. Hybrid-L0-Serial, 8-point alpha sweep, and E3 SDPA control (see slurm/05_run_hybrid_alpha_sdpa_a100.sbatch)
python scripts/run_single.py --cfg configs/e1_hybrid_l0_a100.json --data-dir data/prepared_fineweb_100m --out-dir results/e1_hybrid_l0_a100_seed42 --init-weights results/e1_a100_seed42/shared_init.pt
python scripts/run_e2.py --checkpoints results/e1_a100_seed42/serial/checkpoints/step_003052.pt --data-dir data/prepared_fineweb_100m --out-dir results/e2_alpha_sweep_seed42 --alphas 0.0 0.05 0.1 0.2 0.3 0.5 0.75 1.0 --batch-size 16 --max-batches 32 --skip-heatmaps
python scripts/run_e3.py --data-dir data/prepared_fineweb_100m --out-dir results/e3_a100_sdpa_seed42 --init-weights results/e1_a100_seed42/shared_init.pt --use-sdpa --variants mb16_ga2

# 5. Zero-leakage 500M extension & long-horizon E1 (see slurm/06_extend_data_500m.sbatch & slurm/07_run_500m_a100.sbatch)
python scripts/extend_train_data.py --base-dir data/prepared_fineweb_100m --out-dir data/prepared_fineweb_500m --target-train-tokens 520000000
python scripts/run_e1.py --data-dir data/prepared_fineweb_500m --serial-cfg configs/e1_serial_500m_a100.json --parallel-cfg configs/e1_parallel_500m_a100.json --out-dir results/e1_500m_a100_seed42 --init-weights results/e1_a100_seed42/shared_init.pt
```
