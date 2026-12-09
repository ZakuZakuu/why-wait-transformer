"""E3: Independent B2 system benchmark (fixed effective batch, varying micro-batch & grad_accum)."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import TokenStream
from .fused_parallel import FusedParallelBlock, GroupedFusedBlock, fuse_model
from .model import GPTModel, ModelConfig
from .optimizer import AdamW, clip_grad_norm
from .train import evaluate_nll, resolve_autocast, set_seed, sync_device


FUSION_VARIANTS = ("serial", "parallel", "parallel_fused_in", "parallel_fused_inout")
FUSION_MODES = {
    "parallel_fused_in": "full_in",
    "parallel_fused_inout": "full_inout",
    "serial_fused": "grouped",
    "parallel_grouped": "grouped",
    "hybrid017_fused": "full_inout",
}
ALL_FUSION_VARIANTS = (*FUSION_VARIANTS, "serial_fused", "parallel_grouped", "hybrid017", "hybrid017_fused")


@torch.inference_mode()
def measure_forward_latency(
    model: GPTModel,
    train_tokens: np.ndarray,
    lengths: Sequence[int],
    warmup: int,
    runs: int,
    device: torch.device,
    precision: str,
) -> List[Dict[str, Any]]:
    model.eval()
    with resolve_autocast(device, precision):
        folded_dtype = torch.bfloat16 if device.type == "cuda" and torch.is_autocast_enabled() else None
    for block in model.blocks:
        if isinstance(block, (FusedParallelBlock, GroupedFusedBlock)):
            block.fold(dtype=folded_dtype)

    measurements = []
    for length in lengths:
        x = torch.tensor(train_tokens[:length], device=device, dtype=torch.long).unsqueeze(0)
        timings = []
        with resolve_autocast(device, precision):
            for _ in range(warmup):
                model(x)
            sync_device(device)
            for _ in range(runs):
                start = time.perf_counter()
                model(x)
                sync_device(device)
                timings.append((time.perf_counter() - start) * 1000)
        p10, p50, p90 = np.percentile(timings, [10, 50, 90]).tolist()
        measurements.append({
            "batch_size": 1, "seq_len": length, "median_ms": p50, "p10_ms": p10, "p90_ms": p90,
            "warmup_runs": warmup, "measured_runs": runs,
        })
    return measurements


def run_e3_system_benchmark(
    model_cfg: ModelConfig,
    init_state_dict: Dict[str, torch.Tensor],
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    variants: Sequence[Tuple[str, int, int]],
    out_dir: Path,
    warmup_steps: int = 2,
    measure_steps: int = 8,
    lr: float = 1e-3,
    precision: str = "bf16",
    device: Optional[torch.device] = None,
    eval_batch_size: Optional[int] = None,
    *,
    forward_lengths: Sequence[int] = (),
    latency_warmup: int = 20,
    latency_runs: int = 200,
    fusion_repeats: int = 3,
) -> List[Dict[str, Any]]:
    """Compare micro-batches or, with forward lengths, projection-fusion variants."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: List[Dict[str, Any]] = []
    fusion_benchmark = bool(forward_lengths)
    if fusion_benchmark:
        if any(not 0 < length <= model_cfg.context_length for length in forward_lengths):
            raise ValueError("Forward lengths must be positive and fit the model context.")
        if any(name not in ALL_FUSION_VARIANTS or (mb, ga) != (16, 2) for name, mb, ga in variants):
            raise ValueError("Fusion variants must use mb16_ga2.")
        if latency_warmup < 0 or latency_runs < 1 or fusion_repeats < 1:
            raise ValueError("Fusion requires non-negative latency warmup and positive latency runs and repeats.")

    if any(min(mb, ga) < 1 for _, mb, ga in variants):
        raise ValueError("E3 micro_batch_size and grad_accum_steps must be positive.")
    eff_batches = {mb * ga for _, mb, ga in variants}
    if len(eff_batches) != 1:
        raise ValueError(f"All E3 variants must share the same effective batch size, got {eff_batches}")

    tokens_per_step = next(iter(eff_batches)) * model_cfg.context_length
    # Wrap only at whole effective batches so variants consume the same tokens.
    usable_tokens = (len(train_tokens) - 1) // tokens_per_step * tokens_per_step
    if usable_tokens < tokens_per_step:
        raise ValueError("Training tokens are too few for one E3 effective batch.")
    train_tokens = train_tokens[:usable_tokens + 1]
    if eval_batch_size is None:
        eval_batch_size = min(micro_bs for _, micro_bs, _ in variants)
    out_dir.mkdir(parents=True, exist_ok=True)

    repeats = fusion_repeats if fusion_benchmark else 1
    for run_index in range(len(variants) * repeats):
        repeat, position = divmod(run_index, len(variants))
        # Rotate which variant starts each repeat.
        name, micro_bs, grad_accum = variants[(position + repeat) % len(variants)]
        set_seed(42)
        cfg = model_cfg
        if fusion_benchmark:
            cfg = replace(
                model_cfg,
                parallel=name not in ("serial", "serial_fused"),
                serial_layers=[0, 1, model_cfg.n_layers - 1]
                if name in ("hybrid017", "hybrid017_fused") else None,
            )
        model = GPTModel(cfg).to(device)
        model.load_state_dict(init_state_dict)
        if fusion_benchmark and name in FUSION_MODES:
            fuse_model(model, FUSION_MODES[name])
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        stream = TokenStream(train_tokens, model_cfg.context_length, micro_bs)
        ctx = resolve_autocast(device, precision)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def train_step() -> None:
            optimizer.zero_grad(set_to_none=True)
            for _ in range(grad_accum):
                x, y = stream.next_batch(device)
                with ctx:
                    _, loss = model(x, targets=y)
                assert loss is not None
                (loss / grad_accum).backward()
            clip_grad_norm(model.parameters(), 1.0)
            optimizer.step()

        total_steps = warmup_steps + measure_steps
        measured_time = 0.0
        measured_tokens = 0
        for step in range(total_steps):
            sync_device(device)
            t0 = time.perf_counter()
            train_step()
            sync_device(device)
            dt = time.perf_counter() - t0
            if step >= warmup_steps:
                measured_time += dt
                measured_tokens += tokens_per_step

        peak_alloc_mb = 0.0
        if fusion_benchmark and device.type == "cuda":
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        val_nll = evaluate_nll(model, val_tokens, eval_batch_size, device, precision=precision, max_batches=8)

        # Profile the same accumulated optimizer step used in the timed pass.
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            for _ in range(2):
                train_step()
        sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
        prof_table = prof.key_averages().table(sort_by=sort_key, row_limit=10)
        repeat_suffix = f"_repeat{repeat}" if repeat else ""
        profile_path = out_dir / f"profile_{name}{repeat_suffix}.txt"
        profile_path.write_text(prof_table, encoding="utf-8")

        if not fusion_benchmark and device.type == "cuda":
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        row = {
            "variant": name,
            "micro_batch_size": micro_bs,
            "grad_accum_steps": grad_accum,
            "effective_batch_seqs": micro_bs * grad_accum,
            "tokens_per_second": measured_tokens / max(measured_time, 1e-9),
            "peak_memory_allocated_mb": peak_alloc_mb,
            "val_nll": val_nll,
            "profile_summary_path": str(profile_path),
        }
        if fusion_benchmark:
            del optimizer
            model.zero_grad(set_to_none=True)
            model.load_state_dict(init_state_dict)
            row["use_sdpa"] = cfg.use_sdpa
            row["repeat"] = repeat
            row["forward_latency"] = measure_forward_latency(
                model, train_tokens, forward_lengths, latency_warmup, latency_runs, device, precision
            )
        results.append(row)

    if fusion_benchmark:
        summary = []
        for name, _, _ in variants:
            rows = [row for row in results if row["variant"] == name]
            summary.append({
                "variant": name,
                "use_sdpa": model_cfg.use_sdpa,
                "median_tokens_per_second": median(row["tokens_per_second"] for row in rows),
                "forward_latency": [
                    {
                        "batch_size": 1,
                        "seq_len": length,
                        "median_ms": median(row["forward_latency"][index]["median_ms"] for row in rows),
                    }
                    for index, length in enumerate(forward_lengths)
                ],
            })
        output = {"rows": results, "summary": summary}
        filename = "e3_fusion_bench.json"
    else:
        output = results
        filename = "e3_system_bench.json"
    (out_dir / filename).write_text(json.dumps(output, indent=2), encoding="utf-8")
    return results
