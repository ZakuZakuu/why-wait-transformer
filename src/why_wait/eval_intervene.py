"""E2: Checkpoint × Layer alpha, resampling, and reverse-injection evaluations."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import torch

from .model import GPTModel, ModelConfig
from .train import evaluate_nll


def resample_permutation(batch_size: int, seed: int = 42) -> torch.Tensor:
    """Draw a reproducible derangement without changing the global RNG state."""
    if batch_size < 2:
        raise ValueError("Resampling requires at least two sequences per batch.")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.arange(batch_size)
    while True:
        permutation = torch.randperm(batch_size, generator=generator)
        if not (permutation == indices).any():
            return permutation


def run_e2_intervention(
    checkpoint_paths: Sequence[Path],
    val_tokens: np.ndarray,
    out_csv: Path,
    batch_size: int = 4,
    alphas: Optional[Sequence[float]] = None,
    precision: str = "bf16",
    max_batches: int = 16,
    device: Optional[torch.device] = None,
    *,
    mode: Literal["alpha", "resample", "reverse_injection"] = "alpha",
) -> List[Dict[str, float]]:
    """Evaluate delta_NLL = NLL_intervened - NLL_baseline for each checkpoint and layer."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, float]] = []
    if mode not in ("alpha", "resample", "reverse_injection"):
        raise ValueError(f"Unknown E2 mode: {mode}")
    permutation = None
    if mode == "resample":
        if alphas is not None:
            raise ValueError("Resampling uses unit strength and does not take alphas.")
        permutation = resample_permutation(batch_size).to(device)
    if alphas is None:
        alphas = (0.0,) if mode == "alpha" else (1.0,)

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig(**ckpt["model_config"])
        model = GPTModel(mcfg).to(device)
        serial_layers = [i for i, block in enumerate(model.blocks) if not block.parallel]
        parallel_layers = [i for i, block in enumerate(model.blocks) if block.parallel]
        if mode == "reverse_injection":
            if not parallel_layers:
                raise ValueError(f"Reverse injection requires Parallel layers: {ckpt_path}")
            target_layers = parallel_layers
        else:
            if not serial_layers:
                raise ValueError(f"E2 requires Serial layers: {ckpt_path}")
            target_layers = serial_layers if mode == "resample" else range(mcfg.n_layers)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])

        baseline_nll = evaluate_nll(
            model, val_tokens, batch_size, device, precision=precision, max_batches=max_batches
        )

        # Explicit alpha must restore the ordinary routing of each block.
        noop_alphas = {i: 0.0 if block.parallel else 1.0 for i, block in enumerate(model.blocks)}
        noop_nll = evaluate_nll(
            model,
            val_tokens,
            batch_size,
            device,
            precision=precision,
            max_batches=max_batches,
            layer_alphas=noop_alphas,
        )
        if abs(noop_nll - baseline_nll) > 1e-4:
            raise AssertionError(
                f"Alpha no-op mismatch at step {step}: baseline={baseline_nll}, noop={noop_nll}"
            )

        for layer_idx in target_layers:
            for alpha in alphas:
                intervention = (
                    {"layer_alphas": {layer_idx: float(alpha)}} if permutation is None
                    else {"layer_attn_permutations": {layer_idx: permutation}}
                )
                intervened_nll = evaluate_nll(
                    model,
                    val_tokens,
                    batch_size,
                    device,
                    precision=precision,
                    max_batches=max_batches,
                    **intervention,
                )
                delta_nll = intervened_nll - baseline_nll
                rows.append(
                    {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "layer": layer_idx,
                        "alpha": float(alpha),
                        "baseline_nll": baseline_nll,
                        "intervened_nll": intervened_nll,
                        "delta_nll": delta_nll,
                    }
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "tokens_seen",
        "layer",
        "alpha",
        "baseline_nll",
        "intervened_nll",
        "delta_nll",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows
