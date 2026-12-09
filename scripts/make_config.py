"""Write a derived training config from an existing experiment config."""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run_e1 import training_controls
from why_wait.model import ModelConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=Decimal)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--d-ff", type=int)
    parser.add_argument("--serial-layers", nargs="*", type=int)
    parser.add_argument("--init-scheme", choices=("normal", "residual_scaled"))
    parser.add_argument("--target-tokens", type=int)
    parser.add_argument("--final-only-checkpoint", action="store_true")
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)

    try:
        config = json.loads(args.base.read_text(encoding="utf-8"), parse_float=Decimal)
        for name in ("seed", "run_name"):
            if getattr(args, name) is not None:
                config[name] = getattr(args, name)
        model = config["model"]
        for name in ("d_model", "n_heads", "d_ff", "serial_layers", "init_scheme"):
            if getattr(args, name) is not None:
                model[name] = getattr(args, name)
        model_cfg = ModelConfig(**model)
        train = config["train"]
        lr = args.lr if args.lr is not None else Decimal(train["lr"])
        if not lr.is_finite() or lr <= 0:
            raise ValueError("LR must be finite and positive.")
        train.update(lr=lr, min_lr=lr / 10)
        if args.warmup is not None:
            train["warmup_steps"] = args.warmup
        if args.target_tokens is not None:
            train["target_tokens"] = args.target_tokens
            train.pop("max_steps", None)
        controls = training_controls(config)
        if args.final_only_checkpoint:
            tokens_per_step = controls["effective_batch_size"] * model_cfg.context_length
            if controls["max_steps"] is not None:
                final_step = int(controls["max_steps"])
            else:
                final_step = math.ceil(int(controls["target_tokens"]) / tokens_per_step)
            train["checkpoint_steps"] = [final_step]

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(config, indent=2, default=float) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
