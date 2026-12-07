"""Training loop with gradient accumulation, checkpoint/resume, and accurate timing."""

from __future__ import annotations

import json
import math
import platform
import random
import subprocess
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .data import TokenStream
from .model import GPTModel, ModelConfig
from .optimizer import AdamW, clip_grad_norm, cosine_lr_schedule


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "untracked"


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_autocast(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate_nll(
    model: GPTModel,
    val_tokens: np.ndarray,
    batch_size: int,
    device: torch.device,
    precision: str = "bf16",
    max_batches: Optional[int] = None,
    layer_alphas: Optional[Dict[int, float]] = None,
    *,
    layer_attn_permutations: Optional[Dict[int, torch.Tensor]] = None,
) -> float:
    """Compute exact token-weighted mean NLL on a fixed validation sequence."""
    model.eval()
    stream = TokenStream(val_tokens, model.cfg.context_length, batch_size)
    n_available = (len(val_tokens) - 1) // (batch_size * model.cfg.context_length)
    n_batches = n_available if max_batches is None else min(n_available, max_batches)
    if n_batches <= 0:
        raise ValueError("Validation token array too small for even 1 batch.")

    total_nll = 0.0
    total_tokens = 0
    ctx = resolve_autocast(device, precision)
    intervention: Dict[str, Any] = {"layer_alphas": layer_alphas}
    if layer_attn_permutations is not None:
        intervention["layer_attn_permutations"] = layer_attn_permutations
    for _ in range(n_batches):
        x, y = stream.next_batch(device)
        with ctx:
            _, loss = model(x, targets=y, **intervention)
        assert loss is not None
        ntok = y.numel()
        total_nll += float(loss.item()) * ntok
        total_tokens += ntok

    model.train()
    return total_nll / total_tokens


def save_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: AdamW,
    step: int,
    tokens_seen: int,
    stream: TokenStream,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model_config": asdict(model.cfg),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "stream_state": stream.state_dict(),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["rng_cuda"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: GPTModel,
    optimizer: Optional[AdamW] = None,
    stream: Optional[TokenStream] = None,
    device: Optional[torch.device] = None,
    restore_rng: bool = True,
) -> Tuple[int, int]:
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
    if "model_config" in ckpt and ModelConfig(**ckpt["model_config"]) != model.cfg:
        raise ValueError(f"Checkpoint model config does not match the requested model: {path}")
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if stream is not None and "stream_state" in ckpt:
        stream.load_state_dict(ckpt["stream_state"])
    if restore_rng:
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and "rng_cuda" in ckpt:
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ckpt["rng_cuda"]])
    return int(ckpt["step"]), int(ckpt["tokens_seen"])


def train_run(
    cfg_dict: Dict[str, Any],
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    out_dir: str | Path,
    init_weights_path: Optional[Path] = None,
    resume_from: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg_dict.get("seed", 42))
    set_seed(seed)

    mcfg = ModelConfig(**cfg_dict["model"])
    tcfg = cfg_dict["train"]
    model = GPTModel(mcfg).to(device)

    if init_weights_path is not None and init_weights_path.exists():
        state = torch.load(init_weights_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

    optimizer = AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )

    micro_bs = int(tcfg["micro_batch_size"])
    grad_accum = int(tcfg["grad_accum_steps"])
    tokens_per_step = micro_bs * grad_accum * mcfg.context_length
    if "max_steps" in tcfg:
        max_steps = int(tcfg["max_steps"])
    else:
        max_steps = math.ceil(int(tcfg["target_tokens"]) / tokens_per_step)

    stream = TokenStream(train_tokens, mcfg.context_length, micro_bs)
    start_step = 0
    tokens_seen = 0
    if resume_from is not None:
        start_step, tokens_seen = load_checkpoint(
            resume_from, model, optimizer=optimizer, stream=stream, device=device, restore_rng=True
        )

    precision = str(tcfg.get("precision", "bf16"))
    checkpoint_steps = set(int(s) for s in tcfg.get("checkpoint_steps", [0, max_steps]))
    eval_interval = int(tcfg.get("eval_interval", max(1, max_steps // 2)))
    warmup_steps = int(tcfg.get("warmup_steps", 0))
    min_lr = float(tcfg.get("min_lr", float(tcfg["lr"]) * 0.1))
    grad_clip = float(tcfg.get("grad_clip", 1.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    metrics_path = out_dir / "metrics.jsonl"
    saved_ckpts: List[Dict[str, Any]] = []
    if resume_from is not None and start_step > 0:
        # Keep the checkpoint used for resuming visible to downstream evaluation.
        if resume_from.resolve().parent == ckpt_dir.resolve():
            for step in sorted(checkpoint_steps):
                path = ckpt_dir / f"step_{step:06d}.pt"
                if step < start_step and path.is_file():
                    saved_ckpts.append({"step": step, "tokens_seen": step * tokens_per_step, "path": str(path)})
        saved_ckpts.append({"step": start_step, "tokens_seen": tokens_seen, "path": str(resume_from.resolve())})

    def maybe_save_ckpt(step: int, toks: int) -> None:
        if step in checkpoint_steps:
            p = ckpt_dir / f"step_{step:06d}.pt"
            save_checkpoint(p, model, optimizer, step, toks, stream)
            saved_ckpts.append({"step": step, "tokens_seen": toks, "path": str(p)})

    t_wall_start = time.perf_counter()
    if start_step == 0:
        val_nll = evaluate_nll(model, val_tokens, micro_bs, device, precision=precision, max_batches=16)
        maybe_save_ckpt(0, 0)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"step": 0, "tokens_seen": 0, "val_nll": val_nll, "val_ppl": math.exp(min(val_nll, 20.0))}) + "\n")

    pure_train_seconds = 0.0
    measured_tokens = 0
    last_train_loss = float("nan")
    last_val_nll = float("nan")

    for step in range(start_step + 1, max_steps + 1):
        lr = cosine_lr_schedule(step - 1, float(tcfg["lr"]), min_lr, warmup_steps, max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        sync_device(device)
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        ctx = resolve_autocast(device, precision)
        for _ in range(grad_accum):
            x, y = stream.next_batch(device)
            with ctx:
                _, loss = model(x, targets=y)
            assert loss is not None
            scaled = loss / grad_accum
            scaled.backward()
            step_loss += float(loss.item()) / grad_accum

        grad_norm = clip_grad_norm(model.parameters(), grad_clip)
        optimizer.step()

        sync_device(device)
        dt = time.perf_counter() - t0
        # Exclude step 1 from throughput measurement as warmup
        if step > start_step + 1 or max_steps - start_step == 1:
            pure_train_seconds += dt
            measured_tokens += tokens_per_step

        tokens_seen += tokens_per_step
        last_train_loss = step_loss

        record: Dict[str, Any] = {
            "step": step,
            "tokens_seen": tokens_seen,
            "train_loss": step_loss,
            "lr": lr,
            "grad_norm": grad_norm,
            "step_ms": dt * 1000.0,
        }

        if step % eval_interval == 0 or step == max_steps:
            last_val_nll = evaluate_nll(model, val_tokens, micro_bs, device, precision=precision, max_batches=16)
            record["val_nll"] = last_val_nll
            record["val_ppl"] = math.exp(min(last_val_nll, 20.0))

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        maybe_save_ckpt(step, tokens_seen)

    wall_total = time.perf_counter() - t_wall_start
    peak_alloc_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    peak_reserved_mb = (
        torch.cuda.max_memory_reserved(device) / (1024**2) if device.type == "cuda" else 0.0
    )

    manifest = {
        "run_name": cfg_dict.get("run_name", "unnamed"),
        "git_commit": get_git_commit(),
        "seed": seed,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "num_parameters": model.num_parameters(),
        "parallel": mcfg.parallel,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": tokens_seen,
        "final_train_loss": last_train_loss,
        "final_val_nll": last_val_nll,
        "tokens_per_second": measured_tokens / max(pure_train_seconds, 1e-9),
        "pure_train_seconds": pure_train_seconds,
        "wall_total_seconds": wall_total,
        "peak_memory_allocated_mb": peak_alloc_mb,
        "peak_memory_reserved_mb": peak_reserved_mb,
        "checkpoints": saved_ckpts,
        "config": cfg_dict,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
