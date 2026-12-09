"""Measure two-rank bf16 all-reduce latency without running a model."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def measure(shape: tuple[int, int, int], device: torch.device, warmup: int, iterations: int) -> dict:
    payload = torch.ones(shape, dtype=torch.bfloat16, device=device)
    use_cuda = device.type == "cuda"
    if use_cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

    for _ in range(warmup):
        payload.fill_(1)
        dist.all_reduce(payload, op=dist.ReduceOp.SUM)

    timings = []
    for _ in range(iterations):
        payload.fill_(1)
        dist.barrier()
        if use_cuda:
            start_event.record()
            dist.all_reduce(payload, op=dist.ReduceOp.SUM)
            end_event.record()
            end_event.synchronize()
            elapsed_us = start_event.elapsed_time(end_event) * 1000
        else:
            start_ns = time.perf_counter_ns()
            dist.all_reduce(payload, op=dist.ReduceOp.SUM)
            elapsed_us = (time.perf_counter_ns() - start_ns) / 1000
        timings.append(elapsed_us)

    # Measure the slower participant for each collective. This reduction is untimed.
    samples = torch.tensor(timings, dtype=torch.float64, device=device)
    dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    p10, p50, p90 = np.percentile(samples.cpu().numpy(), [10, 50, 90]).tolist()
    nbytes = payload.numel() * payload.element_size()
    return {
        "shape": list(shape), "bytes": nbytes, "median_us": p50, "p10_us": p10, "p90_us": p90,
        "algorithmic_bandwidth_gb_s": nbytes / (1000 * p50) if p50 > 0 else None,
    }


def topology() -> str | None:
    try:
        result = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True,
                                text=True, check=True, timeout=10)
        return result.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def compare_prefill(savings_us: float, paths: list[Path]) -> list[dict]:
    comparisons = []
    for path in paths:
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        for variant in summary:
            for row in variant["forward_latency"]:
                if row["seq_len"] == 512:
                    forward_us = row["median_ms"] * 1000
                    comparisons.append({
                        "variant": variant["variant"], "use_sdpa": variant["use_sdpa"],
                        "batch_size": 1, "seq_len": 512, "single_gpu_forward_us": forward_us,
                        "saved_all_reduce_fraction_of_forward": savings_us / forward_us,
                    })
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--fusion-json", type=Path, nargs="+", default=[],
                        help="Optional E3 summaries for comparison at batch 1, sequence 512")
    args = parser.parse_args()
    if (args.backend, args.device) not in (("nccl", "cuda"), ("gloo", "cpu")):
        parser.error("Use NCCL with CUDA or Gloo with CPU.")
    if min(args.d_model, args.iterations, args.n_layers) < 1 or args.warmup < 0:
        parser.error("Width, layer count and iterations must be positive, and warmup must be non-negative.")
    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("Launch with torchrun --standalone --nproc_per_node 2.")

    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend)
    try:
        rows = []
        for name, batch, length in (("decode", 1, 1), ("prefill", 1, 512), ("train_microbatch", 16, 512)):
            row = measure((batch, length, args.d_model), device, args.warmup, args.iterations)
            row.update(workload=name, estimated_parallel_savings_us=args.n_layers * row["median_us"])
            rows.append(row)
        rank = dist.get_rank()
    finally:
        dist.destroy_process_group()

    if rank == 0:
        summary = {
            "backend": args.backend, "device": args.device, "world_size": 2, "dtype": "bfloat16",
            "torch_version": torch.__version__,
            "nccl_version": torch.cuda.nccl.version() if args.backend == "nccl" else None,
            "nvidia_smi_topo_m": topology(), "warmup_iterations": args.warmup,
            "timed_iterations": args.iterations, "n_layers": args.n_layers, "measurements": rows,
            "prefill_comparisons": compare_prefill(rows[1]["estimated_parallel_savings_us"], args.fusion_json),
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
