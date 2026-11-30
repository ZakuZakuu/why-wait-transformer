"""E3: Independent B2 system benchmark (fixed effective batch, varying micro-batch & grad_accum)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import TokenStream
from .model import GPTModel, ModelConfig
from .optimizer import AdamW, clip_grad_norm
from .train import evaluate_nll, resolve_autocast, set_seed, sync_device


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
) -> List[Dict[str, Any]]:
    """Compare (micro_batch_size, grad_accum_steps) pairs with identical effective batch size."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: List[Dict[str, Any]] = []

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

    for name, micro_bs, grad_accum in variants:
        set_seed(42)
        model = GPTModel(model_cfg).to(device)
        model.load_state_dict(init_state_dict)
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
        (out_dir / f"profile_{name}.txt").write_text(prof_table, encoding="utf-8")

        peak_alloc_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )

        results.append(
            {
                "variant": name,
                "micro_batch_size": micro_bs,
                "grad_accum_steps": grad_accum,
                "effective_batch_seqs": micro_bs * grad_accum,
                "tokens_per_second": measured_tokens / max(measured_time, 1e-9),
                "peak_memory_allocated_mb": peak_alloc_mb,
                "val_nll": val_nll,
                "profile_summary_path": str(out_dir / f"profile_{name}.txt"),
            }
        )

    (out_dir / "e3_system_bench.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
