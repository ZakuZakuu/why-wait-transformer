"""Benchmark micro-batching and gradient accumulation at fixed effective batch size."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from why_wait.data import load_token_bin
from why_wait.model import GPTModel, ModelConfig
from why_wait.profile_bench import ALL_FUSION_VARIANTS, FUSION_VARIANTS, run_e3_system_benchmark
from why_wait.train import set_seed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-cfg", type=Path, default=Path("configs/e1_serial_a100.json"))
    parser.add_argument("--e3-cfg", type=Path, default=Path("configs/e3_sys_bench.json"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/e3_run"))
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--measure-steps", type=int)
    parser.add_argument("--latency-warmup", type=int, default=20,
                        help="Warmup forwards per sequence length in fusion mode (default: 20)")
    parser.add_argument("--latency-runs", type=int, default=200,
                        help="Timed forwards per sequence length in fusion mode (default: 200)")
    parser.add_argument("--fusion-repeats", type=int, default=3,
                        help="Repeats of the full fusion benchmark in rotated order (default: 3)")
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--use-sdpa", action="store_true", help="Enable PyTorch SDPA in attention")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--variants", nargs="+", type=str, help="Run only the named E3 variants")
    mode.add_argument("--fusion-benchmark", action="store_true",
                      help="Compare Serial, Parallel, and both fused modes at mb16_ga2 and batch 1")
    parser.add_argument("--fusion-variants", nargs="+", choices=ALL_FUSION_VARIANTS,
                        help="Select and order the variants for --fusion-benchmark")
    args = parser.parse_args(argv)
    if args.fusion_variants is not None and not args.fusion_benchmark:
        parser.error("--fusion-variants requires --fusion-benchmark")
    if args.fusion_variants and len(set(args.fusion_variants)) != len(args.fusion_variants):
        parser.error("--fusion-variants must be unique")

    try:
        model_doc = json.loads(args.model_cfg.read_text(encoding="utf-8"))
        model_cfg = ModelConfig(**model_doc.get("model", model_doc))
        if args.use_sdpa:
            model_cfg.use_sdpa = True
        config = json.loads(args.e3_cfg.read_text(encoding="utf-8"))
        variants = [
            (variant["name"], int(variant["micro_batch_size"]), int(variant["grad_accum_steps"]))
            for variant in config["variants"]
        ]
        # Keep the same validation batches when timing a subset or a single variant.
        eval_batch_size = min((micro for _, micro, _ in variants), default=None)
        if args.variants is not None:
            requested = set(args.variants)
            unknown = requested - {name for name, _, _ in variants}
            if unknown:
                raise ValueError(f"Unknown E3 variants: {', '.join(sorted(unknown))}")
            variants = [variant for variant in variants if variant[0] in requested]
        fusion_options = {}
        if args.fusion_benchmark:
            variants = [(name, 16, 2) for name in (args.fusion_variants or FUSION_VARIANTS)]
            fusion_options = {
                "forward_lengths": (128, 512),
                "latency_warmup": args.latency_warmup,
                "latency_runs": args.latency_runs,
                "fusion_repeats": args.fusion_repeats,
            }
        warmup = args.warmup_steps if args.warmup_steps is not None else int(config["warmup_steps"])
        measure = args.measure_steps if args.measure_steps is not None else int(config["measure_steps"])
        if warmup < 0 or measure < 1:
            raise ValueError("E3 requires non-negative warmup steps and positive measure steps.")

        if args.init_weights is None:
            set_seed(int(config.get("seed", 42)))
            state = GPTModel(model_cfg).state_dict()
        else:
            state = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        # The benchmark holds tokens per optimizer update fixed so throughput
        # differences reflect how the batch is split into micro-batches.
        results = run_e3_system_benchmark(
            model_cfg, state, load_token_bin(args.data_dir / "train.bin"),
            load_token_bin(args.data_dir / "val.bin"), variants, out_dir=args.out_dir,
            warmup_steps=warmup, measure_steps=measure, precision=args.precision, device=args.device,
            eval_batch_size=eval_batch_size, **fusion_options,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    print(f"{'Variant':<16} {'Micro':>6} {'Accum':>6} {'Batch':>6} {'Tokens/s':>12} {'Peak MiB':>10} {'Val NLL':>9}")
    for row in results:
        print(
            f"{row['variant']:<16} {row['micro_batch_size']:>6} {row['grad_accum_steps']:>6} "
            f"{row['effective_batch_seqs']:>6} {row['tokens_per_second']:>12,.0f} "
            f"{row['peak_memory_allocated_mb']:>10.1f} {row['val_nll']:>9.4f}"
        )


if __name__ == "__main__":
    main()
