"""Track A-Loop: Latent-Recurrent / Looped 64-Square Chess Transformer.

Implements ``LoopChessTransformer`` with a weight-tied sandwich topology
(``n_prelude`` prelude blocks -> ``n_core`` shared recurrent core blocks looped
``R`` times -> ``n_coda`` coda blocks -> ``ChessOutputHeads``) and zero
autoregressive KV cache (``O(1)`` recurrent state ``h^{(r)} in R^{B x 64 x d}``).

Supports all four verified looped training regimes via ``config.loop_regime``:
1. ``ouro_halt``: Deep per-loop supervision + ``LearnedHaltingGate`` +
   entropy-regularized expected loss (``compute_ouro_loss``).
2. ``huginn_dory``: Pluggable input injection (``concat``, ``ortho_inj``,
   ``dory_ngpt``) + Poisson log-normal depth sampling (``sample_pln_loops``) +
   truncated BPTT (``bptt_k``).
3. ``mor_expert_choice``: Expert-Choice fixed-capacity Per-Square Mixture of
   Recursions using compile-time static ``k_r`` schedule (``config.mor_schedule``)
   for 100% static shapes (``torch.compile`` & JAX/XLA friendly).
4. ``uploop_loopres``: Loop-aware residual scaling (``LoopRes``) + zero-extra-FLOP
   dense-to-loop upcycling (``upcycle_dense_to_loop``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.heads import ChessOutputHeads, LearnedHaltingGate
from chessfm.chess_transformer.model import ChessBlock, ChessTransformer, DualModeBoardEmbedder
from chessfm.chess_transformer.smolgen import RMSNorm


def sample_pln_loops(
    mean_loops: float = 8.0,
    sigma: float = 0.5,
    min_loops: int = 1,
    max_loops: int = 16,
    *,
    generator: torch.Generator | None = None,
) -> int:
    """Sample a randomized training loop count from a Poisson log-normal distribution.

    Draws ``log_rate ~ Normal(log(mean_loops) - 0.5 * sigma^2, sigma^2)`` so
    ``E[exp(log_rate)] == mean_loops``, then ``r ~ Poisson(exp(log_rate))``,
    clamped to ``[min_loops, max_loops]`` (Huginn-0125, Geiping et al., 2025).
    """
    if mean_loops <= 0.0:
        raise ValueError(f"mean_loops must be positive, got {mean_loops}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if min_loops < 1 or max_loops < min_loops:
        raise ValueError(f"Invalid loop bounds: min_loops={min_loops}, max_loops={max_loops}")

    mu = math.log(mean_loops) - 0.5 * (sigma**2)
    z = torch.randn((), generator=generator).item()
    rate = math.exp(mu + sigma * z)
    sampled = int(torch.poisson(torch.tensor([rate]), generator=generator).item())
    return max(min_loops, min(max_loops, sampled))


def compute_ouro_loss(
    loop_losses: Sequence[torch.Tensor] | torch.Tensor,
    halt_probs: torch.Tensor,
    *,
    beta: float = 0.01,
    prior_probs: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Ouro-style expected per-loop loss with entropy/prior regularization.

    ``L_ouro = E_{r ~ p}[L^{(r)}] - beta * H(p)`` (or ``+ beta * KL(p || prior)``
    when ``prior_probs`` is specified).

    Args:
        loop_losses: Sequence of ``R`` tensors (scalar or shape ``(B,)``) or a
            stacked tensor of shape ``(R,)`` or ``(B, R)``.
        halt_probs: Halting probability distribution of shape ``(B, R)`` summing
            to 1 along the loop axis.
        beta: Entropy/KL regularization weight.
        prior_probs: Optional target depth prior of shape ``(R,)`` or ``(B, R)``.
        eps: Numerical stability floor for logarithms.

    Returns:
        ``(total_loss, metrics_dict)`` where ``metrics_dict`` contains
        ``expected_loss``, ``entropy``, ``reg_term``, and ``mean_loops``.
    """
    if isinstance(loop_losses, torch.Tensor):
        losses_t = loop_losses
    else:
        if len(loop_losses) == 0:
            raise ValueError("loop_losses must be non-empty.")
        losses_t = torch.stack(list(loop_losses), dim=-1)

    if halt_probs.ndim != 2:
        raise ValueError(f"halt_probs must have shape (B, R), got {tuple(halt_probs.shape)}")
    batch_size, n_loops = halt_probs.shape

    if losses_t.ndim == 1:
        if losses_t.shape[0] != n_loops:
            raise ValueError(f"loop_losses length ({losses_t.shape[0]}) != R ({n_loops})")
        losses_br = losses_t.unsqueeze(0).expand(batch_size, n_loops)
    elif losses_t.ndim == 2:
        if losses_t.shape != (batch_size, n_loops):
            raise ValueError(
                f"loop_losses shape {tuple(losses_t.shape)} != halt_probs shape {(batch_size, n_loops)}"
            )
        losses_br = losses_t
    else:
        raise ValueError(f"loop_losses must be 1D or 2D, got {losses_t.ndim}D")

    probs = halt_probs.clamp(min=eps)
    probs = probs / probs.sum(dim=-1, keepdim=True)

    expected_loss = (probs * losses_br).sum(dim=-1).mean()
    entropy = -(probs * probs.log()).sum(dim=-1).mean()

    if prior_probs is not None:
        prior = prior_probs.to(device=probs.device, dtype=probs.dtype).clamp(min=eps)
        if prior.ndim == 1:
            prior = prior.unsqueeze(0).expand(batch_size, n_loops)
        prior = prior / prior.sum(dim=-1, keepdim=True)
        kl = (probs * (probs.log() - prior.log())).sum(dim=-1).mean()
        reg_term = beta * kl
        total_loss = expected_loss + reg_term
    else:
        reg_term = -beta * entropy
        total_loss = expected_loss + reg_term

    loop_indices = torch.arange(1, n_loops + 1, device=probs.device, dtype=probs.dtype)
    mean_loops = (probs * loop_indices.unsqueeze(0)).sum(dim=-1).mean()

    return total_loss, {
        "expected_loss": expected_loss.detach(),
        "entropy": entropy.detach(),
        "reg_term": reg_term.detach(),
        "mean_loops": mean_loops.detach(),
    }


class LoopInputInjector(nn.Module):
    """Pluggable prelude-to-core input injection for Huginn/Dory recurrence.

    Supports:
    - ``concat``: Huginn-style ``Linear(2d -> d)([h, e])``.
    - ``ortho_inj``: Orthogonal projection of ``e`` w.r.t. ``h`` (arXiv:2610.06833).
    - ``dory_ngpt``: L2-normalized spherical residual reinjection (arXiv:2611.03998).
    """

    def __init__(self, d_model: int, injection_type: str = "concat") -> None:
        super().__init__()
        if injection_type not in {"concat", "ortho_inj", "dory_ngpt"}:
            raise ValueError(f"Unsupported injection_type: {injection_type!r}")
        self.d_model = d_model
        self.injection_type = injection_type

        if injection_type == "concat":
            self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        elif injection_type == "ortho_inj":
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.alpha = nn.Parameter(torch.full((d_model,), 0.25))
        else:  # dory_ngpt
            self.alpha = nn.Parameter(torch.full((d_model,), 0.25))

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if self.injection_type == "concat":
            return self.proj(torch.cat((h, e), dim=-1))
        if self.injection_type == "ortho_inj":
            h_unit = F.normalize(h.float(), dim=-1, eps=1e-6).to(h.dtype)
            dot = (e * h_unit).sum(dim=-1, keepdim=True)
            e_orth = e - dot * h_unit
            return h + self.alpha * self.proj(e_orth)
        # dory_ngpt: L2-normalized additive spherical reinjection
        h_norm = F.normalize(h.float(), dim=-1, eps=1e-6)
        e_norm = F.normalize(e.float(), dim=-1, eps=1e-6)
        alpha = self.alpha.float().clamp(0.0, 1.0)
        mixed = h_norm + alpha * (e_norm - h_norm)
        return F.normalize(mixed, dim=-1, eps=1e-6).to(h.dtype)


OURO_SUPERVISED_REGIMES = frozenset({"ouro_halt", "gram_schmidt", "loop_mup", "arloop", "mhc_loop"})


def sinkhorn_knopp(
    logits: torch.Tensor,
    n_iters: int = 10,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project unconstrained ``(..., K, K)`` logits onto doubly-stochastic matrices.

    Performs alternating log-domain row and column normalizations via ``logsumexp``
    in FP32 onto the Birkhoff polytope so every entry is non-negative and every
    row/column sums to 1 (spectral norm ``<= 1``; DeepSeek mHC, arXiv:2512.24880),
    eliminating underflow and NaN gradients even at extreme logit gaps.
    """
    del eps  # Retained for signature backward compatibility; log-domain needs no eps.
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")
    log_p = logits.float()
    for _ in range(n_iters):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return torch.exp(log_p)


class ARLoopDepthAttention(nn.Module):
    """Causal sliding-window depth attention over the last ``W`` loop states (arXiv:2611.05234).

    Uses a static FIFO ring buffer ``history`` of shape ``(B, W, 64, d)`` where slot
    ``W - 1`` holds the current state ``h_r``, masking slots earlier than loop 0 so
    there is strictly zero future-loop leakage and 100% static shapes for XLA ``nn.scan``.
    """

    def __init__(
        self,
        d_model: int,
        window_size: int = 4,
        residual_std: float = 0.02,
    ) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.d_model = d_model
        self.window_size = window_size
        self.d_attn = max(1, d_model // 4)
        self.norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, self.d_attn, bias=False)
        self.k_proj = nn.Linear(d_model, self.d_attn, bias=False)
        self.v_proj = nn.Linear(d_model, self.d_attn, bias=False)
        self.o_proj = nn.Linear(self.d_attn, d_model, bias=False)
        nn.init.normal_(self.o_proj.weight, std=residual_std)

    def forward(
        self,
        h: torch.Tensor,
        history: torch.Tensor,
        loop_idx: int,
    ) -> torch.Tensor:
        w = history.shape[1]
        h_norm = self.norm(h)
        hist_norm = self.norm(history)
        q = self.q_proj(h_norm)  # (B, 64, d_attn)
        k = self.k_proj(hist_norm)  # (B, W, 64, d_attn)
        v = self.v_proj(hist_norm)  # (B, W, 64, d_attn)

        scores = torch.einsum("bsd,bwsd->bsw", q.float(), k.float()) * (self.d_attn**-0.5)
        slot_idx = torch.arange(w, device=h.device)
        valid_mask = slot_idx >= (w - 1 - loop_idx)
        scores = scores.masked_fill(~valid_mask.view(1, 1, w), -1e9)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        ctx = torch.einsum("bsw,bwsd->bsd", attn, v)
        return h + self.o_proj(ctx)


class MHCLoopMixer(nn.Module):
    """Manifold-constrained Hyper-Connection (mHC) multi-stream mixer (arXiv:2512.24880).

    Maintains ``K`` parallel residual streams ``(B, K, 64, d)`` mixed at each loop step
    by a doubly-stochastic ``K x K`` Sinkhorn-Knopp matrix (spectral norm ``<= 1``),
    while reading a single convex-combined stream into the shared core blocks to stay
    iso-FLOP with single-stream looping.
    """

    def __init__(self, num_streams: int = 2, sinkhorn_iters: int = 10) -> None:
        super().__init__()
        if num_streams < 2:
            raise ValueError(f"num_streams must be >= 2, got {num_streams}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")
        self.num_streams = num_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.res_logits = nn.Parameter(2.0 * torch.eye(num_streams, dtype=torch.float32))
        self.pre_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.post_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.out_logits = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def mixing_matrix(self) -> torch.Tensor:
        """Return the current ``(K, K)`` doubly-stochastic Sinkhorn-Knopp mixing matrix."""
        return sinkhorn_knopp(self.res_logits, n_iters=self.sinkhorn_iters)

    def mix_and_read(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mix ``K`` streams via doubly-stochastic ``H_res`` and read single-stream core input."""
        h_res = self.mixing_matrix()
        w_pre = torch.softmax(self.pre_logits.float(), dim=0)
        streams_f = streams.float()
        mixed = torch.einsum("ij,bjsd->bisd", h_res, streams_f).to(streams.dtype)
        h_in = torch.einsum("k,bksd->bsd", w_pre, streams_f).to(streams.dtype)
        return mixed, h_in

    def write_and_readout(
        self,
        mixed_streams: torch.Tensor,
        delta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write core delta into all ``K`` streams and collapse to a single readout state."""
        w_post = 2.0 * torch.sigmoid(self.post_logits.float())
        w_out = torch.softmax(self.out_logits.float(), dim=0)
        streams_next = (
            mixed_streams.float() + torch.einsum("k,bsd->bksd", w_post, delta.float())
        ).to(mixed_streams.dtype)
        h_out = torch.einsum("k,bksd->bsd", w_out, streams_next.float()).to(mixed_streams.dtype)
        return streams_next, h_out


class LoopChessTransformer(nn.Module):
    """Weight-tied Looped 64-Square Bidirectional Chess Transformer (Track A-Loop)."""

    def __init__(self, config: ChessTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.embedder = DualModeBoardEmbedder(config)

        # Cross-layer shared Smolgen projection (when Smolgen bias is active).
        if config.bias_type in {"smolgen", "smolgen_gab"}:
            self.shared_smolgen_proj: nn.Linear | None = nn.Linear(
                config.smolgen_d_p, config.seq_len * config.seq_len, bias=False
            )
        else:
            self.shared_smolgen_proj = None

        total_depth = max(config.n_prelude + config.n_core + config.n_coda, 1)
        self.prelude_blocks = nn.ModuleList(
            [
                ChessBlock(
                    config, layer_depth=total_depth, shared_smolgen_proj=self.shared_smolgen_proj
                )
                for _ in range(config.n_prelude)
            ]
        )
        self.core_blocks = nn.ModuleList(
            [
                ChessBlock(
                    config, layer_depth=total_depth, shared_smolgen_proj=self.shared_smolgen_proj
                )
                for _ in range(config.n_core)
            ]
        )
        self.coda_blocks = nn.ModuleList(
            [
                ChessBlock(
                    config, layer_depth=total_depth, shared_smolgen_proj=self.shared_smolgen_proj
                )
                for _ in range(config.n_coda)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.heads = ChessOutputHeads(config)

        # Regime-specific modules
        self.halting_gate: LearnedHaltingGate | None = (
            LearnedHaltingGate(config.d_model, fp32_precision=config.fp32_embed_and_heads)
            if config.loop_regime in OURO_SUPERVISED_REGIMES
            else None
        )
        self.input_injector: LoopInputInjector | None = (
            LoopInputInjector(config.d_model, config.injection_type)
            if config.loop_regime == "huginn_dory"
            else None
        )
        self.mor_router: nn.Linear | None = (
            nn.Linear(config.d_model, 1, bias=True)
            if config.loop_regime == "mor_expert_choice"
            else None
        )
        if config.loop_regime == "uploop_loopres":
            self.loop_res_scales: nn.Parameter | None = nn.Parameter(
                torch.ones(config.max_loops, config.d_model)
            )
            self.loop_embed: nn.Embedding | None = nn.Embedding(config.max_loops, config.d_model)
            nn.init.zeros_(self.loop_embed.weight)
        else:
            self.loop_res_scales = None
            self.loop_embed = None

        # 2026 Architecture Shootout v2 regime modules (strictly flag-gated)
        self.gs_alpha: nn.Parameter | None = (
            nn.Parameter(torch.full((1,), float(config.gs_alpha_init), dtype=torch.float32))
            if config.loop_regime == "gram_schmidt"
            else None
        )
        residual_std = 0.02 / math.sqrt(2.0 * total_depth)
        self.arloop_attn: ARLoopDepthAttention | None = (
            ARLoopDepthAttention(
                config.d_model,
                window_size=config.arloop_window,
                residual_std=residual_std,
            )
            if config.loop_regime == "arloop"
            else None
        )
        self.mhc_mixer: MHCLoopMixer | None = (
            MHCLoopMixer(
                num_streams=config.mhc_streams,
                sinkhorn_iters=config.mhc_sinkhorn_iters,
            )
            if config.loop_regime == "mhc_loop"
            else None
        )

    def _mor_capacity(self, loop_idx: int) -> int:
        """Return compile-time static Expert-Choice capacity ``k_r`` for ``loop_idx``."""
        schedule = self.config.mor_schedule
        if not schedule:
            return self.config.seq_len
        idx = min(max(loop_idx, 0), len(schedule) - 1)
        return max(1, min(int(schedule[idx]), self.config.seq_len))

    def _run_core_blocks_with_logits(
        self,
        h: torch.Tensor,
        active_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        block_maxes: list[torch.Tensor] = []
        for block in self.core_blocks:
            h, block_max = block(h, active_indices=active_indices)
            block_maxes.append(block_max)
        return h, block_maxes

    def _run_core_blocks(
        self,
        h: torch.Tensor,
        active_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, block_maxes = self._run_core_blocks_with_logits(h, active_indices=active_indices)
        max_logit = torch.stack(block_maxes).amax() if block_maxes else h.new_zeros(())
        return h, max_logit

    def _forward_prelude_with_logits(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.embedder(x)
        prelude_maxes: list[torch.Tensor] = []
        for block in self.prelude_blocks:
            h, block_max = block(h)
            prelude_maxes.append(block_max)
        return h, prelude_maxes

    def forward_prelude(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input planes ``(B, 64, C_in)`` through embedder and prelude blocks."""
        h, _ = self._forward_prelude_with_logits(x)
        return h

    def _forward_core_step_full(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        loop_idx: int = 0,
        total_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
        """Run one recurrent core iteration, returning ``(h_next, core_block_maxes, mor_mask, mor_scores)``."""
        if total_loops is not None and total_loops < 1:
            raise ValueError(f"total_loops must be >= 1, got {total_loops}")
        regime = self.config.loop_regime
        mor_mask: torch.Tensor | None = None
        mor_scores: torch.Tensor | None = None

        if regime == "huginn_dory" and self.input_injector is not None:
            h_in = self.input_injector(h, e)
            h_next, block_maxes = self._run_core_blocks_with_logits(h_in)
            return h_next, block_maxes, None, None

        if regime == "mor_expert_choice" and self.mor_router is not None:
            batch_size, seq_len, d_model = h.shape
            mor_scores = torch.sigmoid(self.mor_router(h).squeeze(-1))  # (B, 64)
            k_r = self._mor_capacity(loop_idx)

            if k_r >= seq_len:
                h_updated, block_maxes = self._run_core_blocks_with_logits(h)
                mor_mask = torch.ones((batch_size, seq_len), dtype=h.dtype, device=h.device)
                h_next = h + ((h_updated - h) * mor_scores.unsqueeze(-1)).to(h.dtype)
                return h_next, block_maxes, mor_mask, mor_scores

            topk_vals, topk_idx = torch.topk(mor_scores, k=k_r, dim=-1)  # (B, k_r)
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, d_model)  # (B, k_r, d)
            h_active = torch.gather(h, dim=1, index=gather_idx)  # (B, k_r, d)
            h_updated, block_maxes = self._run_core_blocks_with_logits(
                h_active, active_indices=topk_idx
            )

            gated_delta = ((h_updated - h_active) * topk_vals.unsqueeze(-1)).to(h.dtype)
            h_next = h.scatter_add(1, gather_idx, gated_delta)

            mor_mask = torch.zeros((batch_size, seq_len), dtype=h.dtype, device=h.device)
            mor_mask.scatter_(1, topk_idx, 1.0)
            return h_next, block_maxes, mor_mask, mor_scores

        if (
            regime == "uploop_loopres"
            and self.loop_res_scales is not None
            and self.loop_embed is not None
        ):
            r_clamped = min(max(loop_idx, 0), self.config.max_loops - 1)
            idx_t = torch.tensor(r_clamped, device=h.device, dtype=torch.long)
            h_in = h + self.loop_embed(idx_t).view(1, 1, -1)
            h_core, block_maxes = self._run_core_blocks_with_logits(h_in)
            scale = self.loop_res_scales[r_clamped].view(1, 1, -1)
            h_next = h + (scale * (h_core - h)).to(h.dtype)
            return h_next, block_maxes, None, None

        if regime == "loop_mup":
            h_core, block_maxes = self._run_core_blocks_with_logits(h)
            denom = float(self.config.default_loops if total_loops is None else total_loops)
            scale = (
                float(self.config.loop_mup_alpha)
                if self.config.loop_mup_alpha is not None
                else (1.0 / denom)
            )
            h_next = h + ((h_core - h).float() * scale).to(h.dtype)
            return h_next, block_maxes, None, None

        # Default / ouro_halt / none: standard recurrent core iteration
        h_next, block_maxes = self._run_core_blocks_with_logits(h)
        return h_next, block_maxes, None, None

    def _forward_core_step_with_meta(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        loop_idx: int = 0,
        total_loops: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run one recurrent core iteration, returning ``(h_next, max_attn_logit, mor_mask, mor_scores)``."""
        h_next, block_maxes, mor_mask, mor_scores = self._forward_core_step_full(
            h, e, loop_idx=loop_idx, total_loops=total_loops
        )
        max_logit = torch.stack(block_maxes).amax() if block_maxes else h.new_zeros(())
        return h_next, max_logit, mor_mask, mor_scores

    def forward_core_step(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        loop_idx: int = 0,
        total_loops: int | None = None,
    ) -> torch.Tensor:
        """Run one recurrent core iteration (also used by split ONNX WebGPU export).

        For ``loop_mup`` without an explicit ``loop_mup_alpha``, scales the core delta
        by ``1 / (total_loops or self.config.default_loops)``.
        """
        h_next, _, _, _ = self._forward_core_step_full(
            h, e, loop_idx=loop_idx, total_loops=total_loops
        )
        return h_next

    def _forward_coda_with_logits(
        self,
        h: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        coda_maxes: list[torch.Tensor] = []
        for block in self.coda_blocks:
            h, block_max = block(h)
            coda_maxes.append(block_max)
        if self.config.fp32_embed_and_heads and torch.is_autocast_enabled(h.device.type):
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_f32 = self.final_norm(h.float())
                outputs = self.heads(h_f32)
        else:
            if self.config.fp32_embed_and_heads and h.dtype != torch.float32:
                h = h.float()
            h = self.final_norm(h)
            outputs = self.heads(h)
        outputs["max_attn_logit"] = (
            torch.stack(coda_maxes).amax() if coda_maxes else h.new_zeros(())
        )
        return outputs, coda_maxes

    def forward_coda(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Apply coda blocks, final RMSNorm, and multi-task output heads."""
        outputs, _ = self._forward_coda_with_logits(h)
        return outputs

    def _resolve_num_loops(self, num_loops: int | None) -> int:
        if num_loops is not None:
            if num_loops < 1:
                raise ValueError(f"num_loops must be >= 1, got {num_loops}")
            return int(num_loops)
        if self.training and self.config.loop_regime == "huginn_dory":
            return sample_pln_loops(
                mean_loops=float(self.config.default_loops),
                min_loops=1,
                max_loops=self.config.max_loops,
            )
        return int(self.config.default_loops)

    def _compute_halting_distribution(
        self,
        loop_states: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Ouro halting & survival probabilities ``(B, R)`` from loop states."""
        assert self.halting_gate is not None
        stacked = torch.stack(loop_states, dim=1)  # (B, R, 64, d)
        try:
            out = self.halting_gate(stacked)
            if isinstance(out, tuple) and len(out) == 2 and out[0].shape[:2] == stacked.shape[:2]:
                return out[0], out[1]
        except Exception:
            pass

        # Fallback if LearnedHaltingGate expects per-step (B, 64, d) tensors returning hazards.
        hazards: list[torch.Tensor] = []
        for state in loop_states:
            step_out = self.halting_gate(state)
            hazard = step_out[0] if isinstance(step_out, tuple) else step_out
            hazards.append(hazard.reshape(state.shape[0]))
        hazards_t = torch.stack(hazards, dim=1).clamp(1e-6, 1.0 - 1e-6)  # (B, R)

        batch_size, n_loops = hazards_t.shape
        survival = torch.ones((batch_size, n_loops), dtype=hazards_t.dtype, device=hazards_t.device)
        halt_probs = torch.zeros_like(hazards_t)
        rem = torch.ones(batch_size, dtype=hazards_t.dtype, device=hazards_t.device)
        for r in range(n_loops):
            survival[:, r] = rem
            if r == n_loops - 1:
                halt_probs[:, r] = rem
            else:
                p_r = rem * hazards_t[:, r]
                halt_probs[:, r] = p_r
                rem = rem * (1.0 - hazards_t[:, r])
        return halt_probs, survival

    def forward_trajectory(
        self,
        x: torch.Tensor,
        num_loops: int | None = None,
        *,
        compute_all_loop_outputs: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Run full prelude -> R core loops -> coda and return ``(outputs, trajectory)``."""
        r_total = self._resolve_num_loops(num_loops)
        regime = self.config.loop_regime
        e, prelude_maxes = self._forward_prelude_with_logits(x)
        h = e

        states: list[torch.Tensor] = [h]
        loop_outputs: list[dict[str, torch.Tensor]] = []
        mor_masks: list[torch.Tensor] = []
        mor_scores: list[torch.Tensor] = []
        core_maxes: list[torch.Tensor] | None = None
        coda_maxes: list[torch.Tensor] | None = None

        # Truncated BPTT for Huginn/Dory during training: detach first R - k loops.
        detach_before = 0
        if self.training and regime == "huginn_dory" and r_total > self.config.bptt_k:
            detach_before = r_total - self.config.bptt_k

        eval_each_loop = compute_all_loop_outputs or (
            self.training and regime in OURO_SUPERVISED_REGIMES
        )

        # Regime-specific loop carry states (allocated strictly when active)
        prev_dh: torch.Tensor | None = torch.zeros_like(h) if regime == "gram_schmidt" else None
        ar_hist: torch.Tensor | None = None
        if regime == "arloop":
            w_ar = self.config.arloop_window
            ar_hist = h.new_zeros((h.shape[0], w_ar, h.shape[1], h.shape[2]))
            ar_hist[:, -1] = h
        mhc_streams: torch.Tensor | None = (
            h.unsqueeze(1).expand(-1, self.config.mhc_streams, -1, -1).clone()
            if regime == "mhc_loop"
            else None
        )
        mup_scale = (
            float(self.config.loop_mup_alpha)
            if self.config.loop_mup_alpha is not None
            else (1.0 / float(r_total))
        )

        for loop_idx in range(r_total):
            mask: torch.Tensor | None = None
            scores: torch.Tensor | None = None
            if regime == "gram_schmidt":
                h_raw, step_core_maxes = self._run_core_blocks_with_logits(h)
                dh = h_raw - h
                if loop_idx > 0 and self.gs_alpha is not None and prev_dh is not None:
                    dh_f = dh.float()
                    prev_f = prev_dh.float()
                    num = (dh_f * prev_f).sum(dim=-1, keepdim=True)
                    den = (prev_f * prev_f).sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    proj = (num / den) * prev_f
                    gate = torch.sigmoid(self.gs_alpha.float())
                    dh_orth = (dh_f - gate * proj).to(h.dtype)
                else:
                    dh_orth = dh
                h = h + dh_orth
                prev_dh = dh_orth
            elif regime == "loop_mup":
                h_raw, step_core_maxes = self._run_core_blocks_with_logits(h)
                h = h + ((h_raw - h).float() * mup_scale).to(h.dtype)
            elif regime == "arloop" and self.arloop_attn is not None and ar_hist is not None:
                h_mixed = self.arloop_attn(h, ar_hist, loop_idx=loop_idx)
                h, step_core_maxes = self._run_core_blocks_with_logits(h_mixed)
                if ar_hist.shape[1] > 1:
                    ar_hist = torch.cat((ar_hist[:, 1:], h.unsqueeze(1)), dim=1)
                else:
                    ar_hist = h.unsqueeze(1)
            elif regime == "mhc_loop" and self.mhc_mixer is not None and mhc_streams is not None:
                mixed_streams, h_in = self.mhc_mixer.mix_and_read(mhc_streams)
                h_core, step_core_maxes = self._run_core_blocks_with_logits(h_in)
                delta = h_core - h_in
                mhc_streams, h = self.mhc_mixer.write_and_readout(mixed_streams, delta)
            elif detach_before > 0 and loop_idx < detach_before:
                with torch.no_grad():
                    h, step_core_maxes, mask, scores = self._forward_core_step_full(
                        h, e, loop_idx=loop_idx
                    )
                if loop_idx == detach_before - 1:
                    h = h.detach()
            else:
                h, step_core_maxes, mask, scores = self._forward_core_step_full(
                    h, e, loop_idx=loop_idx
                )

            if core_maxes is None:
                core_maxes = list(step_core_maxes)
            else:
                core_maxes = [
                    torch.maximum(prev, cur)
                    for prev, cur in zip(core_maxes, step_core_maxes, strict=True)
                ]
            states.append(h)

            if mask is not None:
                mor_masks.append(mask)
            if scores is not None:
                mor_scores.append(scores)
            if eval_each_loop:
                out_r, step_coda_maxes = self._forward_coda_with_logits(h)
                if coda_maxes is None:
                    coda_maxes = list(step_coda_maxes)
                else:
                    coda_maxes = [
                        torch.maximum(prev, cur)
                        for prev, cur in zip(coda_maxes, step_coda_maxes, strict=True)
                    ]
                loop_outputs.append(out_r)

        if loop_outputs:
            outputs = dict(loop_outputs[-1])
        else:
            outputs, coda_maxes = self._forward_coda_with_logits(h)
            loop_outputs = [outputs]

        all_block_maxes = prelude_maxes + (core_maxes or []) + (coda_maxes or [])
        if all_block_maxes:
            layer_max = torch.stack(all_block_maxes)
            overall_max = layer_max.amax()
        else:
            layer_max = h.new_zeros((0,))
            overall_max = h.new_zeros(())

        outputs["layer_max_attn_logits"] = layer_max
        outputs["max_attn_logit"] = overall_max

        halt_probs: torch.Tensor | None = None
        survival_probs: torch.Tensor | None = None
        if regime in OURO_SUPERVISED_REGIMES and self.halting_gate is not None:
            halt_probs, survival_probs = self._compute_halting_distribution(states[1:])
            outputs["halt_probs"] = halt_probs

        square_recursion_counts: torch.Tensor | None = None
        if mor_masks:
            square_recursion_counts = torch.stack(mor_masks, dim=0).sum(dim=0)  # (B, 64)

        trajectory: dict[str, Any] = {
            "states": states,
            "loop_outputs": loop_outputs,
            "halt_probs": halt_probs,
            "survival_probs": survival_probs,
            "mor_masks": mor_masks if mor_masks else None,
            "mor_scores": mor_scores if mor_scores else None,
            "square_recursion_counts": square_recursion_counts,
            "num_loops": r_total,
            "max_attn_logit": overall_max,
            "layer_max_attn_logits": layer_max,
        }
        return outputs, trajectory

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int | None = None,
        *,
        return_loop_outputs: bool = False,
    ) -> dict[str, Any]:
        """Forward pass returning multi-task head outputs dict.

        When ``return_loop_outputs=True``, includes ``"loop_outputs"`` (list of
        per-loop head output dicts) for Ouro deep per-loop supervision while
        keeping default ``forward()`` output keys 100% backward-compatible.
        """
        outputs, trajectory = self.forward_trajectory(
            x,
            num_loops=num_loops,
            compute_all_loop_outputs=return_loop_outputs,
        )
        if return_loop_outputs:
            outputs = dict(outputs)
            outputs["loop_outputs"] = trajectory["loop_outputs"]
        return outputs

    def parameter_count(self, trainable_only: bool = False) -> int:
        """Return exact total (or trainable-only) parameter count."""
        return sum(p.numel() for p in self.parameters() if (not trainable_only or p.requires_grad))


def upcycle_dense_to_loop(
    dense_model: ChessTransformer,
    loop_config: ChessTransformerConfig | None = None,
) -> LoopChessTransformer:
    """Convert a dense ``ChessTransformer`` into a ``LoopChessTransformer`` (UpLoop).

    Copies embedder, shared Smolgen projection, final norm, and output heads,
    and maps the dense layer stack into ``prelude_blocks``, ``core_blocks``, and
    ``coda_blocks`` without requiring any extra pretraining FLOPs.
    """
    dense_cfg = dense_model.config
    dense_blocks = list(dense_model.blocks)
    n_dense = len(dense_blocks)

    if loop_config is None:
        if n_dense >= 4:
            n_prelude = min(2, n_dense // 4)
            n_coda = min(2, n_dense // 4)
            n_core = max(1, n_dense - n_prelude - n_coda)
        elif n_dense >= 2:
            n_prelude = 1
            n_core = n_dense - 1
            n_coda = 0
        else:
            n_prelude = 0
            n_core = 1
            n_coda = 0

        loop_config = replace(
            dense_cfg,
            name=f"{dense_cfg.name}_uploop",
            loop_regime="uploop_loopres",
            n_prelude=n_prelude,
            n_core=n_core,
            n_coda=n_coda,
            default_loops=min(4, dense_cfg.max_loops),
        )

    loop_model = LoopChessTransformer(loop_config)

    # Copy shared top-level modules
    loop_model.embedder.load_state_dict(dense_model.embedder.state_dict())
    loop_model.final_norm.load_state_dict(dense_model.final_norm.state_dict())
    loop_model.heads.load_state_dict(dense_model.heads.state_dict())
    if (
        loop_model.shared_smolgen_proj is not None
        and getattr(dense_model, "shared_smolgen_proj", None) is not None
    ):
        loop_model.shared_smolgen_proj.load_state_dict(dense_model.shared_smolgen_proj.state_dict())

    # Map dense blocks -> prelude, core, coda
    n_p = len(loop_model.prelude_blocks)
    n_k = len(loop_model.core_blocks)
    n_c = len(loop_model.coda_blocks)

    for i, block in enumerate(loop_model.prelude_blocks):
        src_idx = min(i, n_dense - 1)
        block.load_state_dict(dense_blocks[src_idx].state_dict())

    core_start = min(n_p, max(n_dense - 1, 0))
    core_end = max(core_start + 1, n_dense - n_c)
    core_span = max(core_end - core_start, 1)
    for i, block in enumerate(loop_model.core_blocks):
        if n_k == 1:
            src_idx = core_start
        else:
            offset = int(round(i * (core_span - 1) / (n_k - 1)))
            src_idx = min(core_start + offset, n_dense - 1)
        block.load_state_dict(dense_blocks[src_idx].state_dict())

    coda_start = max(0, n_dense - n_c)
    for i, block in enumerate(loop_model.coda_blocks):
        src_idx = min(coda_start + i, n_dense - 1)
        block.load_state_dict(dense_blocks[src_idx].state_dict())

    return loop_model
