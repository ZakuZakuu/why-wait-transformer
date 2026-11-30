"""Deterministic document split and resumable token stream loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, TypeVar

import numpy as np
import torch


Document = TypeVar("Document")


def split_documents(
    docs: Sequence[Document],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Document], List[Document]]:
    """Document-level split to prevent train/val leakage before BPE or LM training."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(docs))
    rng.shuffle(indices)
    n_val = max(1, int(len(docs) * val_ratio))
    val_idx = set(indices[:n_val].tolist())
    train_docs = [d for i, d in enumerate(docs) if i not in val_idx]
    val_docs = [d for i, d in enumerate(docs) if i in val_idx]
    return train_docs, val_docs


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


class TokenStream:
    """Deterministic, checkpoint-resumable sequential token batch loader."""

    def __init__(self, tokens: np.ndarray, context_length: int, batch_size: int) -> None:
        self.tokens = np.asarray(tokens, dtype=np.int64)
        self.context_length = context_length
        self.batch_size = batch_size
        self.stride = context_length * batch_size
        if len(self.tokens) < self.stride + 1:
            raise ValueError(
                f"Token buffer ({len(self.tokens)}) too small for batch_size*context_length+1 ({self.stride + 1})"
            )
        self.cursor = 0

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cursor + self.stride + 1 > len(self.tokens):
            self.cursor = 0
        chunk = self.tokens[self.cursor : self.cursor + self.stride + 1]
        self.cursor += self.stride
        x = torch.from_numpy(chunk[:-1].reshape(self.batch_size, self.context_length).copy())
        y = torch.from_numpy(chunk[1:].reshape(self.batch_size, self.context_length).copy())
        return x.to(device), y.to(device)

    def state_dict(self) -> Dict[str, int]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: Dict[str, int]) -> None:
        self.cursor = int(state["cursor"])


def save_token_bin(tokens: Sequence[int], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(path)
    return array_sha256(arr)


def load_token_bin(path: str | Path) -> np.ndarray:
    return np.fromfile(Path(path), dtype=np.uint16).astype(np.int64)
