"""Train a single model configuration on prepared tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from run_e1 import load_prepared_tokens, override_max_steps, training_controls
from why_wait.model import ModelConfig
from why_wait.train import train_run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--device", type=torch.device)
    args = parser.parse_args(argv)

    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")

    try:
        config = json.loads(args.cfg.read_text(encoding="utf-8"))
        model_cfg = ModelConfig(**config["model"])
        if args.max_steps is not None:
            override_max_steps(config, args.max_steps)
        training_controls(config)
        if args.init_weights is not None and not args.init_weights.is_file():
            raise ValueError(f"Initial weights file does not exist: {args.init_weights}")
        tokens, _ = load_prepared_tokens(args.data_dir, model_cfg.vocab_size)
        train_run(
            config, tokens["train"], tokens["val"], args.out_dir.resolve(),
            init_weights_path=args.init_weights, resume_from=args.resume_from, device=args.device,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    print(f"Run manifest written to {args.out_dir / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
