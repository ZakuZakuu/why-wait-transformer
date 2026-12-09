"""Benchmark-only projection fusion for Transformer blocks."""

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


class GroupedFusedBlock(nn.Module):
    """Fuse the attention and MLP input projections within their respective groups."""

    def __init__(self, block: TransformerBlock) -> None:
        super().__init__()
        self.parallel = block.parallel
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attention = block.attention
        self.mlp = block.mlp
        self.register_buffer("_folded_qkv", None, persistent=False)
        self.register_buffer("_folded_w13", None, persistent=False)
        self.train(block.training)

    def _qkv_weight(self) -> torch.Tensor:
        attn, gain = self.attention, self.norm1.weight
        return torch.cat((attn.wq.weight * gain, attn.wk.weight * gain, attn.wv.weight * gain), dim=0)

    def _w13_weight(self) -> torch.Tensor:
        mlp, gain = self.mlp, self.norm2.weight
        return torch.cat((mlp.w1.weight * gain, mlp.w3.weight * gain), dim=0)

    @staticmethod
    def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x_f32 * inv_rms).to(x.dtype)

    @torch.no_grad()
    def fold(self, *, dtype: torch.dtype | None = None) -> None:
        """Snapshot the fused weights for inference after loading the desired state."""
        if self.training:
            raise ValueError("Call eval() before folding inference weights.")
        self._folded_qkv = self._qkv_weight().to(dtype=dtype)
        self._folded_w13 = self._w13_weight().to(dtype=dtype)

    def train(self, mode: bool = True) -> GroupedFusedBlock:
        super().train(mode)
        if mode:
            self._folded_qkv = None
            self._folded_w13 = None
        return self

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, intervene_alpha: float | None = None
    ) -> torch.Tensor:
        if intervene_alpha is not None:
            raise ValueError("Fused benchmark blocks do not support interventions.")

        folded = not torch.is_grad_enabled() and self._folded_qkv is not None
        qkv_weight = self._folded_qkv if folded else self._qkv_weight()
        attn = self.attention
        bsz, seq_len, _ = x.shape
        projected = F.linear(self._rms(x, self.norm1.eps), qkv_weight).chunk(3, dim=-1)
        q, k, v = (
            t.view(bsz, seq_len, attn.n_heads, attn.head_dim).transpose(1, 2) for t in projected
        )
        a = attn.wo(attn.attend(q, k, v, cos, sin))
        residual = x + a
        mlp_input = x if self.parallel else residual
        w13_weight = self._folded_w13 if folded else self._w13_weight()
        h1, h3 = F.linear(self._rms(mlp_input, self.norm2.eps), w13_weight).chunk(2, dim=-1)
        return residual + self.mlp.w2(F.silu(h1) * h3)


def fuse_model(model: GPTModel, mode: str) -> GPTModel:
    """Replace blocks in place, retaining parameters and each block's routing."""
    if mode not in ("grouped", "full_in", "full_inout"):
        raise ValueError(f"Unknown fusion mode: {mode!r}")
    model.blocks = nn.ModuleList(
        FusedParallelBlock(block, fuse_output=mode == "full_inout")
        if block.parallel and mode != "grouped" else GroupedFusedBlock(block)
        for block in model.blocks
    )
    return model
