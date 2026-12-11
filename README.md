# Why Did Most Transformers Return to Serial Blocks?

**A controlled, from-scratch comparison of Parallel and Serial Attention + MLP blocks**

CSC5051 NLP final project at CUHK-SZ (Track B2, adapted from Stanford CS336) · Fall 2026 · single author

<p align="center">
  <img src="poster/figures/fig_quality.png" width="100%" alt="Parallel minus Serial validation NLL: over one 500M-token run (left) and at the end of training across 11 size × budget cells (right)">
</p>

> Parallel's quality edge is an early-training effect. Once a model sees about 10 or more training tokens per parameter, Serial wins in every cell and seed, by a small, stable 0.01–0.03 nats.

---

## The question

Stanford CS336 (Lecture 3) notes that *"a few models (GPT-J, PaLM, GPT-NeoX) do parallel layers … most models now use serial layers"*, but does not say why.

A **Parallel** block feeds the same input to Attention and MLP, so the two run side by side and can share matrix multiplies. PaLM reported about 15% faster training at scale. Yet Llama, Qwen and DeepSeek all use **Serial** blocks. Cohere's Command A is an exception.

**Is Parallel avoided because of a quality cost, or because its speed gain only pays off in some settings?**

<p align="center"><img src="poster/figures/fig_blocks.png" width="560" alt="Serial block: m = MLP(norm(x + a)); Parallel block: m = MLP(norm(x)); both output y = x + a + m"></p>

## Findings

| | Finding | Key numbers |
|---|---|---|
| 1 | **Parallel's quality edge is an early-training effect.** It leads when models are under-trained; Serial leads once training is long enough. | Parallel ahead by up to 0.46 nats early. Serial ahead by 0.01–0.03 nats in all 4 cells (8/8 seeds) with ≳ 10 tokens/param |
| 2 | **Serial's MLP reads the same-layer attention output, mostly in the outer layers.** | Replacing *a* hurts at least as much as removing it. Middle layers: < 0.08 nats |
| 3 | **The speed gain is small on one GPU and larger across GPUs.** | +7–9% throughput and −16–20% batch-1 latency vs. the best Serial fusion. About 12–14% of prefill time saved in 2-way tensor parallelism (estimated) |

**Takeaway.** Modern LLMs train on hundreds of tokens per parameter, far past the point where Parallel's quality edge disappears. Meanwhile its speed gain matters mainly for multi-GPU inference. A small but consistent quality cost, set against a speed gain that depends on the setting, is plausibly *one reason* most models returned to Serial blocks.

**What did not hold.** Every prediction was committed before its run, and several were falsified. We report them:

- The pre-registered prediction that "the gap keeps growing with tokens per parameter" was not supported. The gap plateaus instead.
- Injecting the attention output into Parallel's layer 0 hurt 13× *more* than removing it from Serial's layer 0. We had predicted the opposite.
- A hybrid design (Serial in layers 0, 1 and 7) was worse than both pure designs.

<table>
<tr>
<td width="50%"><img src="poster/figures/fig_mechanism.png" alt="Per-layer change in validation NLL when editing the attention-to-MLP path"></td>
<td width="50%"><img src="poster/figures/fig_system.png" alt="Parallel's speed advantage over Serial in four settings"></td>
</tr>
</table>

## How the comparison is controlled

- **Everything is written from scratch** (`src/why_wait/`): a byte-level BPE tokenizer, RMSNorm, RoPE, causal attention, SwiGLU, Serial/Parallel blocks, a decoupled AdamW optimizer, a cosine schedule, and a training loop with bit-exact resume. There is no Hugging Face code and no `torch.optim`.
- **Matched across arms**: tokenizer, FineWeb-Edu documents and their order, initial weights (a shared `shared_init.pt`), a 32K-token batch, schedule, bf16, and token budget. Both blocks keep two independent RMSNorms.
- **Each arm gets its own learning rate.** With one shared learning rate, the 500M-token gap looked 3× larger (0.043 vs. 0.014 nats).
- **Scale**: 8-layer models with d_model 256, 512 and 768 (9–64M parameters), trained on 25M–500M tokens. Every cell uses 2 seeds. Evaluation uses a held-out 2.44M-token document split.
- **Pre-registration**: [`docs/preregistration.md`](docs/preregistration.md) and amendments [1](docs/preregistration-amendment-1.md), [2](docs/preregistration-amendment-2.md) and [3](docs/preregistration-amendment-3.md). Each was committed before the runs it covers.

## Reproduce

```bash
uv sync --extra dev
uv run pytest -v                                   # 71 CPU tests

# Rebuild all figures and the 11-point table from the committed logs (no GPU needed)
uv run python scripts/plot_dn_sweep.py             # results/phase4/dn_sweep_points.csv + figure
uv run python scripts/plot_poster_figures.py       # poster/figures/*.png|pdf
```

Training runs use one A100 through the Slurm scripts in [`slurm/`](slurm/), numbered in the order they ran. Each script has hard-coded defaults and writes the result layout committed under `results/`.

| Step | Script | What it runs |
|---|---|---|
| Data | `01`, `06` | FineWeb-Edu → 8192-token BPE → 100M and 500M train splits (validation is shared and byte-identical) |
| Quality | `10`, `12`, `13`, `14`, `16` | Learning-rate × warmup grid, 500M runs, width sweep, tokens-per-parameter sweep |
| Mechanism | `11` | Attention→MLP edits on checkpoints (remove / resample / inject) |
| Speed | `03`, `05`, `11`, `14`, `15` | Micro-batch × grad-accum control, profiler, fusion variants, 2×A30 all-reduce |

## Results index

Each Slurm batch has its own summary (in Chinese) with every table and the verdict on each prediction:

| Topic | Summary |
|---|---|
| Learning-rate × warmup grid (100M) | [`results/phase2_tuning_grid/SUMMARY.md`](results/phase2_tuning_grid/SUMMARY.md) |
| 500M tuned runs and crossover | [`results/e1_500m_tuned_SUMMARY.md`](results/e1_500m_tuned_SUMMARY.md) |
| Attention→MLP edits and fusion v1 | [`results/phase2_e2_fusion/SUMMARY.md`](results/phase2_e2_fusion/SUMMARY.md) |
| Width sweep, hybrid, seeds, init, fusion v2 | [`results/phase3/SUMMARY.md`](results/phase3/SUMMARY.md) |
| 2×A30 all-reduce benchmark | [`results/phase3_a30/SUMMARY.md`](results/phase3_a30/SUMMARY.md) |
| Tokens-per-parameter sweep | [`results/phase4/SUMMARY.md`](results/phase4/SUMMARY.md) |
| Related work | [`docs/related-work.md`](docs/related-work.md) |

## Repository layout

```text
src/why_wait/     tokenizer, model, optimizer, data, train loop, interventions, profiling (all from scratch)
scripts/          runners (run_e1/e2/e3, run_single), data prep, evaluation, plotting, poster build
configs/          JSON run configs
slurm/            01–16 cluster scripts, in execution order
results/          lightweight logs, CSV/JSON results and per-batch SUMMARY.md (no checkpoints)
docs/             proposal, pre-registrations, related work
poster/           A2 poster (template, figures, poster.pptx/pdf) and talk notes (talk.md)
report/           final report (NeurIPS-style template)
tests/            CPU unit tests
```

## Limitations

- **Small scale.** Models have at most 64M parameters and see at most 500M tokens, or at most 59 tokens per parameter. We do not extrapolate to modern LLM scale.
- **Limited tuning and seeds.** Learning rates come from a coarse ×2 grid, warmup was not tuned per cell, and each cell has 2 seeds.
- **Confounded training axes.** Tokens per parameter, step count and warmup length vary together in our design.
- **Multi-GPU gain is estimated.** It comes from a measured all-reduce benchmark on PCIe A30s, not from a tensor-parallel training run.

## Acknowledgements and AI use

The topic comes from the Stanford CS336 course materials, and the project was done for CSC5051 at CUHK-SZ.

Generative AI helped substantially. Codex CLI wrote much of the experiment and Slurm code under review. Claude was used for code review, analysis and figure scripts, and drafting.

All design decisions, pre-registrations and final claims were checked by the author against the committed results.
