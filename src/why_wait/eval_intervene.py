"""E2: Checkpoint × Layer alpha-intervention evaluation on Serial checkpoints."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .model import GPTModel, ModelConfig
from .train import evaluate_nll


def run_e2_intervention(
    checkpoint_paths: Sequence[Path],
    val_tokens: np.ndarray,
    out_csv: Path,
    batch_size: int = 4,
    alphas: Sequence[float] = (0.0,),
    precision: str = "bf16",
    max_batches: int = 16,
    device: Optional[torch.device] = None,
) -> List[Dict[str, float]]:
    """Evaluate delta_NLL = NLL_intervened - NLL_baseline for each checkpoint and layer."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, float]] = []

    for ckpt_path in checkpoint_paths:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mcfg = ModelConfig(**ckpt["model_config"])
        if mcfg.parallel:
            raise ValueError(f"E2 requires Serial checkpoints: {ckpt_path}")
        model = GPTModel(mcfg).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])

        # Unintervened baseline (alpha = 1.0 everywhere)
        baseline_nll = evaluate_nll(
            model, val_tokens, batch_size, device, precision=precision, max_batches=max_batches
        )

        # Sanity check: alpha=1.0 explicit intervention must match baseline
        noop_alphas = {i: 1.0 for i in range(mcfg.n_layers)}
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
                f"alpha=1.0 no-op mismatch at step {step}: baseline={baseline_nll}, noop={noop_nll}"
            )

        for layer_idx in range(mcfg.n_layers):
            for alpha in alphas:
                intervened_nll = evaluate_nll(
                    model,
                    val_tokens,
                    batch_size,
                    device,
                    precision=precision,
                    max_batches=max_batches,
                    layer_alphas={layer_idx: float(alpha)},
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
