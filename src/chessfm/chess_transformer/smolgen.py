"""RMSNorm, Smolgen dynamic attention bias, Geometric Attention Bias (GAB), and SDPA/FlexAttention dispatch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention
except Exception:  # pragma: no cover - PyTorch < 2.5 or CPU build without flex_attention
    _flex_attention = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with unit-initialized learnable gain."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms * self.weight.float()).to(orig_dtype)


class SmolgenBias(nn.Module):
    """Board-conditioned 64x64 dynamic attention bias generator (Lc0 Smolgen).

    Compresses each square token ``d_model -> c_h``, flattens the board once into a
    global bottleneck ``64*c_h -> d_g -> H*d_p``, and projects to ``(B, H, 64, 64)``
    via a cross-layer shared ``Linear(d_p, 4096, bias=False)``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        c_h: int = 16,
        d_g: int = 128,
        d_p: int = 128,
        seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.c_h = c_h
        self.d_g = d_g
        self.d_p = d_p
        self.seq_len = seq_len

        self.compress = nn.Linear(d_model, c_h, bias=False)
        self.fc1 = nn.Linear(seq_len * c_h, d_g, bias=False)
        self.norm1 = RMSNorm(d_g)
        self.fc2 = nn.Linear(d_g, n_heads * d_p, bias=False)
        self.norm2 = RMSNorm(n_heads * d_p)

    def forward(
        self,
        x: torch.Tensor,
        shared_proj: nn.Linear,
        active_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute board-conditioned attention bias of shape ``(B, H, S, S)``."""
        batch_size, seq_len, _ = x.shape
        z = self.compress(x)  # (B, S, c_h)
        if seq_len < self.seq_len:
            if active_indices is not None:
                board_z = torch.zeros(
                    (batch_size, self.seq_len, self.c_h),
                    dtype=z.dtype,
                    device=z.device,
                )
                scatter_idx = active_indices.unsqueeze(-1).expand(-1, -1, self.c_h)
                z = board_z.scatter(1, scatter_idx, z)
            else:
                pad = torch.zeros(
                    (batch_size, self.seq_len - seq_len, self.c_h),
                    dtype=z.dtype,
                    device=z.device,
                )
                z = torch.cat((z, pad), dim=1)
        z_flat = z.reshape(batch_size, self.seq_len * self.c_h)
        g = self.norm1(F.silu(self.fc1(z_flat)))  # (B, d_g)
        p = self.norm2(F.silu(self.fc2(g))).reshape(batch_size, self.n_heads, self.d_p)
        bias = shared_proj(p).reshape(batch_size, self.n_heads, self.seq_len, self.seq_len)
        if seq_len < self.seq_len:
            if active_indices is not None:
                b_idx = torch.arange(batch_size, device=bias.device)[:, None, None, None]
                h_idx = torch.arange(self.n_heads, device=bias.device)[None, :, None, None]
                row_idx = active_indices[:, None, :, None]
                col_idx = active_indices[:, None, None, :]
                return bias[b_idx, h_idx, row_idx, col_idx]
            return bias[:, :, :seq_len, :seq_len]
        return bias


class GeometricAttentionBias(nn.Module):
    """Static learned 2D relative offset attention bias (15x15 table per head)."""

    def __init__(self, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.rel_table = nn.Parameter(torch.zeros(n_heads, 15, 15))

        squares = torch.arange(64, dtype=torch.long)
        ranks = squares // 8
        files = squares % 8
        dr = (ranks.unsqueeze(1) - ranks.unsqueeze(0)) + 7  # (64, 64) in 0..14
        df = (files.unsqueeze(1) - files.unsqueeze(0)) + 7  # (64, 64) in 0..14
        self.register_buffer("dr_idx", dr, persistent=False)
        self.register_buffer("df_idx", df, persistent=False)

    def forward(
        self,
        seq_len: int = 64,
        active_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return relative geometric bias of shape ``(1, H, S, S)`` or ``(B, H, S, S)``."""
        bias_3d = self.rel_table[:, self.dr_idx, self.df_idx]  # (H, 64, 64)
        if active_indices is not None:
            h_idx = torch.arange(self.n_heads, device=bias_3d.device)[None, :, None, None]
            row_idx = active_indices[:, None, :, None]
            col_idx = active_indices[:, None, None, :]
            return bias_3d[h_idx, row_idx, col_idx]
        bias = bias_3d.unsqueeze(0)  # (1, H, 64, 64)
        if seq_len < 64:
            return bias[:, :, :seq_len, :seq_len]
        return bias


class StaticBias64(nn.Module):
    """Simple learned static ``(1, H, 64, 64)`` attention bias table."""

    def __init__(self, n_heads: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, n_heads, 64, 64))

    def forward(
        self,
        seq_len: int = 64,
        active_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if active_indices is not None:
            n_heads = self.bias.shape[1]
            h_idx = torch.arange(n_heads, device=self.bias.device)[None, :, None, None]
            row_idx = active_indices[:, None, :, None]
            col_idx = active_indices[:, None, None, :]
            return self.bias[0][h_idx, row_idx, col_idx]
        if seq_len < 64:
            return self.bias[:, :, :seq_len, :seq_len]
        return self.bias


def attention_with_bias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    use_flex: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bidirectional scaled dot-product attention with additive bias and max-logit tracking.

    Args:
        q, k, v: Tensors of shape ``(B, H, S, d_h)``.
        bias: Optional additive attention bias of shape ``(B, H, S, S)`` or ``(1, H, S, S)``.
        dropout_p: Attention dropout probability when ``training=True``.
        training: Whether the caller is in training mode.
        use_flex: Attempt to use PyTorch ``flex_attention`` when available and on CUDA.

    Returns:
        ``(out, max_attn_logit)`` where ``out`` has shape ``(B, H, S, d_h)`` and
        ``max_attn_logit`` is a detached scalar tensor recording the maximum raw
        ``Q K^T / sqrt(d_h)`` logit for QK-Clip monitoring.
    """
    d_head = q.shape[-1]
    scale = 1.0 / math.sqrt(d_head)

    with torch.no_grad():
        raw_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        max_attn_logit = raw_scores.amax()

    eff_dropout = dropout_p if training else 0.0

    if use_flex and _flex_attention is not None and q.is_cuda and eff_dropout == 0.0:
        if bias is None:
            out = _flex_attention(q, k, v)
        else:

            def score_mod(
                score: torch.Tensor,
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                b_idx = b if bias.shape[0] > 1 else 0
                return score + bias[b_idx, h, q_idx, kv_idx]

            out = _flex_attention(q, k, v, score_mod=score_mod)
        return out, max_attn_logit

    attn_mask = bias.to(q.dtype) if bias is not None else None
    out = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=eff_dropout,
        is_causal=False,
    )
    return out, max_attn_logit
