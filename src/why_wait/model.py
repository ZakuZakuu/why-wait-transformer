"""Self-implemented Modern Decoder Transformer supporting Serial & Parallel blocks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    context_length: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 1408
    parallel: bool = False
    use_sdpa: bool = False
    rope_base: float = 10000.0
    rms_eps: float = 1e-6
    tie_embeddings: bool = True
    # Legacy checkpoints omit this field and keep their global parallel setting.
    serial_layers: Optional[List[int]] = None
    init_scheme: str = "normal"

    def __post_init__(self) -> None:
        if self.init_scheme not in ("normal", "residual_scaled"):
            raise ValueError(f"Unknown init_scheme: {self.init_scheme!r}")

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        dim = self.d_model // self.n_heads
        if dim % 2 != 0:
            raise ValueError(f"head_dim ({dim}) must be even for RoPE")
        return dim


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(in_dtype) * self.weight


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    half_dim = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D block-diagonal RoPE rotation to x of shape (B, H, T, D)."""
    in_dtype = x.dtype
    x_f32 = x.float()
    x_even = x_f32[..., 0::2]
    x_odd = x_f32[..., 1::2]
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(in_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.use_sdpa = cfg.use_sdpa

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        return self.wo(self.attend(q, k, v, cos, sin))

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Apply causal attention to projected heads, before the output projection."""
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if self.use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            seq_len = q.size(-2)
            mask = torch.triu(
                torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(mask, float("-inf"))
            attn = F.softmax(scores.float(), dim=-1).to(v.dtype)
            y = torch.matmul(attn, v)

        return y.transpose(1, 2).contiguous().flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """Transformer block with independent RMSNorms for fair Serial vs Parallel comparison."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.parallel = cfg.parallel
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.attention = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        intervene_alpha: Optional[float] = None,
        *,
        intervene_attn_permutation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a = self.attention(self.norm1(x), cos, sin)

        if intervene_attn_permutation is not None:
            if intervene_alpha is not None:
                raise ValueError("Attention resampling and alpha cannot target the same layer.")
            m = self.mlp(self.norm2(x + a.index_select(0, intervene_attn_permutation)))
        elif intervene_alpha is None:
            # Clean production paths: avoid 0 * a pseudo-dependency in parallel mode
            if self.parallel:
                m = self.mlp(self.norm2(x))
            else:
                m = self.mlp(self.norm2(x + a))
        else:
            if intervene_alpha == 0.0:
                m = self.mlp(self.norm2(x))
            elif intervene_alpha == 1.0:
                m = self.mlp(self.norm2(x + a))
            else:
                m = self.mlp(self.norm2(x + intervene_alpha * a))

        return x + a + m


class GPTModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        serial_layers = cfg.serial_layers
        if serial_layers is not None and any(
            type(idx) is not int or not 0 <= idx < cfg.n_layers for idx in serial_layers
        ):
            raise ValueError(f"serial_layers must contain integer indices in [0, {cfg.n_layers - 1}]")
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        if serial_layers is not None:
            # Only routing changes: selected MLPs see x + a, while the other
            # MLPs read x directly. The blocks retain identical parameters.
            for idx, block in enumerate(self.blocks):
                block.parallel = idx not in serial_layers
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.context_length, cfg.head_dim, base=cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if cfg.init_scheme == "residual_scaled" and self.blocks:
            residual_projections = {projection for block in self.blocks
                                    for projection in (block.attention.wo, block.mlp.w2)}
            residual_std = 0.02 / math.sqrt(2 * cfg.n_layers)

            def init_residual_scaled(module: nn.Module) -> None:
                if module in residual_projections:
                    nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                else:
                    self._init_weights(module)

            self.apply(init_residual_scaled)
        else:
            self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, count_tied_once: bool = True) -> int:
        if count_tied_once:
            seen = set()
            total = 0
            for p in self.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
            return total
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        layer_alphas: Optional[Dict[int, float]] = None,
        *,
        layer_attn_permutations: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = input_ids.shape
        if seq_len > self.cfg.context_length:
            raise ValueError(f"seq_len ({seq_len}) exceeds context_length ({self.cfg.context_length})")

        x = self.tok_emb(input_ids)
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        for idx, block in enumerate(self.blocks):
            alpha = None if layer_alphas is None else layer_alphas.get(idx, None)
            permutation = None if layer_attn_permutations is None else layer_attn_permutations.get(idx)
            if permutation is None:
                x = block(x, cos, sin, intervene_alpha=alpha)
            else:
                x = block(x, cos, sin, intervene_alpha=alpha, intervene_attn_permutation=permutation)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
