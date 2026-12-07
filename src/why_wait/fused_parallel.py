"""Benchmark-only projection fusion for the pure Parallel Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import GPTModel, TransformerBlock


class FusedParallelBlock(nn.Module):
    """Reuse a Parallel block's parameters with fused linear projections."""

    def __init__(self, block: TransformerBlock, *, fuse_output: bool = False) -> None:
        super().__init__()
        if not isinstance(block, TransformerBlock) or not block.parallel:
            raise ValueError("Fusion requires a Parallel TransformerBlock.")
        if block.norm1.eps != block.norm2.eps:
            raise ValueError("Input fusion requires both RMSNorms to use the same epsilon.")
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attention = block.attention
        self.mlp = block.mlp
        self.fuse_output = fuse_output
        self.register_buffer("_folded_input", None, persistent=False)
        self.register_buffer("_folded_output", None, persistent=False)
        self.train(block.training)

    def _input_weight(self) -> torch.Tensor:
        attn, mlp = self.attention, self.mlp
        g1, g2 = self.norm1.weight, self.norm2.weight
        return torch.cat((attn.wq.weight * g1, attn.wk.weight * g1, attn.wv.weight * g1,
                          mlp.w1.weight * g2, mlp.w3.weight * g2), dim=0)

    def _output_weight(self) -> torch.Tensor:
        return torch.cat((self.attention.wo.weight, self.mlp.w2.weight), dim=1)

    @torch.no_grad()
    def fold(self, *, dtype: torch.dtype | None = None) -> None:
        """Snapshot the fused weights for inference after loading the desired state."""
        if self.training:
            raise ValueError("Call eval() before folding inference weights.")
        self._folded_input = self._input_weight().to(dtype=dtype)
        self._folded_output = self._output_weight().to(dtype=dtype) if self.fuse_output else None

    def train(self, mode: bool = True) -> FusedParallelBlock:
        super().train(mode)
        if mode:
            self._folded_input = None
            self._folded_output = None
        return self

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, intervene_alpha: float | None = None
    ) -> torch.Tensor:
        if intervene_alpha is not None:
            raise ValueError("Fused benchmark blocks do not support interventions.")

        # Match RMSNorm's float32 reduction and cast before applying gains.
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.norm1.eps)
        u = (x_f32 * inv_rms).to(x.dtype)

        folded = not torch.is_grad_enabled() and self._folded_input is not None
        w_in = self._folded_input if folded else self._input_weight()
        attn = self.attention
        d_model, d_ff = self.norm1.weight.numel(), self.mlp.w1.out_features
        q, k, v, h1, h3 = F.linear(u, w_in).split((d_model, d_model, d_model, d_ff, d_ff), dim=-1)

        bsz, seq_len, _ = x.shape
        q, k, v = (
            t.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2) for t in (q, k, v)
        )
        heads = attn.attend(q, k, v, cos, sin)
        hidden = F.silu(h1) * h3
        if self.fuse_output:
            w_out = self._folded_output if folded else self._output_weight()
            return x + F.linear(torch.cat((heads, hidden), dim=-1), w_out)
        return x + attn.wo(heads) + self.mlp.w2(hidden)


def fuse_parallel_model(model: GPTModel, *, fuse_output: bool = False) -> GPTModel:
    """Replace the blocks in a pure Parallel model in place, keeping its parameters."""
    if not model.cfg.parallel or model.cfg.serial_layers:
        raise ValueError("Fusion requires a pure Parallel GPTModel.")
    model.blocks = nn.ModuleList(
        FusedParallelBlock(block, fuse_output=fuse_output) for block in model.blocks
    )
    return model
