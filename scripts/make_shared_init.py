"""Create or verify the seeded CPU state dict shared by matched runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from why_wait.model import GPTModel, ModelConfig
from why_wait.train import set_seed


def verify_existing(path: Path, state: dict[str, torch.Tensor]) -> None:
    existing = torch.load(path, map_location="cpu", weights_only=True)
    if (isinstance(existing, dict) and existing.keys() == state.keys()
            and all(isinstance(existing[name], torch.Tensor)
                    and existing[name].dtype == weight.dtype
                    and torch.equal(existing[name], weight) for name, weight in state.items())):
        print(f"Using existing shared init at {path}")
        return
    raise ValueError(f"Refusing to overwrite different shared init at {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        config = json.loads(args.cfg.read_text(encoding="utf-8"))
        set_seed(args.seed)
        state = GPTModel(ModelConfig(**config["model"])).state_dict()
        if args.out.exists():
            verify_existing(args.out, state)
            return

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as temporary_dir:
            temporary_path = Path(temporary_dir) / args.out.name
            torch.save(state, temporary_path)
            # Publish a complete file without replacing another writer's result.
            try:
                args.out.hardlink_to(temporary_path)
            except FileExistsError:
                verify_existing(args.out, state)
                return
        print(f"Shared init written to {args.out}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
