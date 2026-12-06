"""Core 64-square bidirectional Chess Transformer architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.heads import ChessOutputHeads
from chessfm.chess_transformer.smolgen import (
    GeometricAttentionBias,
    RMSNorm,
    SmolgenBias,
    StaticBias64,
    attention_with_bias,
)


class DualModeBoardEmbedder(nn.Module):
    """Embeds ``(B, 64, 112)`` board planes with learned per-square positional embeddings."""

    def __init__(self, config: ChessTransformerConfig) -> None:
        super().__init__()
        self.fp32_precision = bool(config.fp32_embed_and_heads)
        self.proj = nn.Linear(config.input_channels, config.d_model, bias=False)
        self.pos_emb = nn.Embedding(config.seq_len, config.d_model)
        self.register_buffer(
            "pos_ids",
            torch.arange(config.seq_len, dtype=torch.long),
            persistent=False,
        )
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(B, 64, C_in)`` planes into ``(B, 64, d_model)`` square tokens."""
        if self.fp32_precision and torch.is_autocast_enabled(x.device.type):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                x_f32 = x.float()
                return self.proj(x_f32) + self.pos_emb(self.pos_ids[: x.shape[1]])
        if self.fp32_precision and x.dtype != torch.float32:
            x = x.float()
        return self.proj(x) + self.pos_emb(self.pos_ids[: x.shape[1]])


class SwiGLU(nn.Module):
    """Gated SwiGLU feed-forward block: ``W_down(SiLU(W_gate(x)) * W_up(x))``."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ChessBlock(nn.Module):
    """Pre-RMSNorm bidirectional Chess Transformer block with QK-Norm, Smolgen/GAB, and SwiGLU."""

    def __init__(
        self,
        config: ChessTransformerConfig,
        layer_depth: int = 16,
        shared_smolgen_proj: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.n_heads = config.n_heads
        self.d_head = config.d_head
        self.dropout = config.dropout

        self.norm1 = RMSNorm(config.d_model)
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        self.q_norm: RMSNorm | None = RMSNorm(self.d_head) if config.use_qk_norm else None
        self.k_norm: RMSNorm | None = RMSNorm(self.d_head) if config.use_qk_norm else None

        # Attention bias module
        self.smolgen: SmolgenBias | None = None
        self.gab: GeometricAttentionBias | None = None
        self.static_bias: StaticBias64 | None = None

        if config.bias_type in ("smolgen", "smolgen_gab"):
            self.smolgen = SmolgenBias(
                d_model=config.d_model,
                n_heads=config.n_heads,
                c_h=config.smolgen_c_h,
                d_g=config.smolgen_d_g,
                d_p=config.smolgen_d_p,
                seq_len=config.seq_len,
            )
            if shared_smolgen_proj is None:
                self._owned_smolgen_proj: nn.Linear | None = nn.Linear(
                    config.smolgen_d_p, config.seq_len * config.seq_len, bias=False
                )
                self._shared_smolgen_ref: tuple[nn.Linear | None] = (self._owned_smolgen_proj,)
            else:
                # Hold non-module reference to prevent duplicate state_dict keys when shared.
                self._owned_smolgen_proj = None
                self._shared_smolgen_ref = (shared_smolgen_proj,)
            if config.bias_type == "smolgen_gab":
                self.gab = GeometricAttentionBias(config.n_heads)
        elif config.bias_type == "gab":
            self.gab = GeometricAttentionBias(config.n_heads)
            self._owned_smolgen_proj = None
            self._shared_smolgen_ref = (None,)
        else:
            self.static_bias = StaticBias64(config.n_heads)
            self._owned_smolgen_proj = None
            self._shared_smolgen_ref = (None,)

        self.norm2 = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config.d_model, config.d_ff)

        # Depth-scaled residual output projection initialization
        residual_std = 0.02 / math.sqrt(2.0 * max(1, layer_depth))
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=residual_std)
        nn.init.normal_(self.ffn.w_down.weight, mean=0.0, std=residual_std)

    def _compute_bias(
        self,
        h: torch.Tensor,
        shared_smolgen_proj: nn.Linear | None = None,
        active_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        seq_len = h.shape[1]
        if self.smolgen is not None:
            proj = (
                shared_smolgen_proj
                if shared_smolgen_proj is not None
                else self._shared_smolgen_ref[0]
            )
            if proj is None:
                raise RuntimeError("SmolgenBias requires a shared_smolgen_proj Linear layer")
            bias = self.smolgen(h, proj, active_indices=active_indices)
            if self.gab is not None:
                bias = bias + self.gab(seq_len=seq_len, active_indices=active_indices)
            return bias
        if self.gab is not None:
            return self.gab(seq_len=seq_len, active_indices=active_indices)
        if self.static_bias is not None:
            return self.static_bias(seq_len=seq_len, active_indices=active_indices)
        return None

    def forward(
        self,
        x: torch.Tensor,
        shared_smolgen_proj: nn.Linear | None = None,
        active_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one Pre-RMSNorm attention + SwiGLU block.

        Returns:
            ``(hidden, max_attn_logit)`` where ``hidden`` has shape ``(B, S, d_model)``
            and ``max_attn_logit`` is a detached scalar tensor for QK-Clip.
        """
        batch_size, seq_len, d_model = x.shape
        h = self.norm1(x)

        qkv = self.qkv_proj(h).reshape(batch_size, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, S, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        bias = self._compute_bias(
            h,
            shared_smolgen_proj=shared_smolgen_proj,
            active_indices=active_indices,
        )
        attn_out, max_attn_logit = attention_with_bias(
            q,
            k,
            v,
            bias=bias,
            dropout_p=self.dropout,
            training=self.training,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch_size, seq_len, d_model)
        x = x + self.o_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, max_attn_logit


class ChessTransformer(nn.Module):
    """Dense 64-square bidirectional Chess Transformer with multi-task output heads."""

    def __init__(self, config: ChessTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedder = DualModeBoardEmbedder(config)

        if config.bias_type in ("smolgen", "smolgen_gab"):
            self.shared_smolgen_proj: nn.Linear | None = nn.Linear(
                config.smolgen_d_p, config.seq_len * config.seq_len, bias=False
            )
        else:
            self.shared_smolgen_proj = None

        self.blocks = nn.ModuleList(
            [
                ChessBlock(
                    config,
                    layer_depth=config.n_layers,
                    shared_smolgen_proj=self.shared_smolgen_proj,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.heads = ChessOutputHeads(config)

    def forward_features(
        self,
        x: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        """Run forward pass and return ``(outputs_dict, per_layer_hidden_states)``."""
        h = self.embedder(x)
        features: list[torch.Tensor] = []
        max_logits: list[torch.Tensor] = []

        for block in self.blocks:
            h, max_logit = block(h, shared_smolgen_proj=self.shared_smolgen_proj)
            features.append(h)
            max_logits.append(max_logit)

        if self.config.fp32_embed_and_heads and torch.is_autocast_enabled(h.device.type):
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_out = self.final_norm(h.float())
                outputs = self.heads(h_out)
        else:
            if self.config.fp32_embed_and_heads and h.dtype != torch.float32:
                h = h.float()
            h_out = self.final_norm(h)
            outputs = self.heads(h_out)
        layer_max = torch.stack(max_logits)
        outputs["layer_max_attn_logits"] = layer_max
        outputs["max_attn_logit"] = layer_max.amax()
        return outputs, features

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass and return multi-task output dictionary."""
        outputs, _ = self.forward_features(x)
        return outputs

    def parameter_count(self, trainable_only: bool = False) -> int:
        """Return exact total (or trainable-only) parameter count."""
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))
