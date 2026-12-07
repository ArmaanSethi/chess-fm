"""Multi-task output heads, HL-Gauss targets, learned halting gate, and composite loss."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.move_vocab import (
    MOVE_FROM_SQ,
    MOVE_PROMO_SLOT,
    MOVE_TO_SQ,
    VOCAB_SIZE,
)
from chessfm.chess_transformer.smolgen import RMSNorm
from chessfm.coach.classifier import _LICHESS_CP_COEFF, win_prob_from_cp


def cp_to_win_prob_01(
    cp: float | torch.Tensor,
    mate: int | None = None,
) -> float | torch.Tensor:
    """Convert side-to-move centipawn (or mate) evaluation to win probability in ``[0.0, 1.0]``.

    Delegates scalar conversions to ``chessfm.coach.classifier.win_prob_from_cp(cp) / 100.0``
    and uses the identical Lichess logistic constant for vectorized PyTorch tensors.
    Mate scores encoded as ``|cp| > 30000`` (from ``ChessPos64``) or via ``mate`` map to
    ``1.0`` (positive) / ``0.0`` (negative).
    """
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    if isinstance(cp, torch.Tensor):
        cp_f = cp.float()
        exponent = torch.clamp(-_LICHESS_CP_COEFF * cp_f, min=-500.0, max=500.0)
        prob = 0.5 + 0.5 * (2.0 / (1.0 + torch.exp(exponent)) - 1.0)
        prob = torch.where(cp_f > 30000.0, torch.ones_like(prob), prob)
        prob = torch.where(cp_f < -30000.0, torch.zeros_like(prob), prob)
        return torch.clamp(prob, min=0.0, max=1.0)
    if cp > 30000.0:
        return 1.0
    if cp < -30000.0:
        return 0.0
    return win_prob_from_cp(float(cp)) / 100.0


def hl_gauss_targets(
    win_prob_01: torch.Tensor,
    num_bins: int = 128,
    sigma: float = 0.75 / 128,
) -> torch.Tensor:
    """Compute Histogram-Loss Gaussian (HL-Gauss) categorical target distributions over ``[0, 1]``.

    Integrates a Gaussian ``N(y, sigma^2)`` over ``num_bins`` uniform bin intervals
    spanning ``[0.0, 1.0]`` via ``erf`` and normalizes to sum to ``1.0``.
    """
    y = win_prob_01.float().clamp(0.0, 1.0).unsqueeze(-1)
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=y.device, dtype=torch.float32)
    denom = sigma * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + torch.erf((edges - y) / denom))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


class SpatialUnsharedPolicyHead(nn.Module):
    """Per-square unshared projection ``W in R^{64 x d x 68}`` with static gather to 1,968 UCI moves.

    Slots ``0..63`` encode destination-square logits for each origin square; slots
    ``64..67`` encode additive promotion-piece biases for ``(q, r, b, n)``.
    """

    def __init__(self, d_model: int, num_moves: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_moves = num_moves
        self.weight = nn.Parameter(torch.empty(64, d_model, 68))
        self.bias = nn.Parameter(torch.zeros(64, 68))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        from_idx = torch.tensor(MOVE_FROM_SQ[:num_moves], dtype=torch.long)
        to_idx = torch.tensor(MOVE_TO_SQ[:num_moves], dtype=torch.long)
        promo_raw = torch.tensor(MOVE_PROMO_SLOT[:num_moves], dtype=torch.long)
        is_promo = promo_raw >= 0
        promo_slot = torch.where(is_promo, 64 + promo_raw, torch.zeros_like(promo_raw))

        self.register_buffer("from_idx", from_idx, persistent=False)
        self.register_buffer("to_idx", to_idx, persistent=False)
        self.register_buffer("promo_slot", promo_slot, persistent=False)
        self.register_buffer("is_promo", is_promo, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map ``(B, 64, d_model)`` square embeddings to ``(B, num_moves)`` policy logits."""
        raw = torch.einsum("bsd,sdk->bsk", h, self.weight) + self.bias  # (B, 64, 68)
        base = raw[:, self.from_idx, self.to_idx]
        promo_bonus = raw[:, self.from_idx, self.promo_slot]
        return base + torch.where(self.is_promo, promo_bonus, torch.zeros_like(promo_bonus))


class Lc0AttentionPolicyHead(nn.Module):
    """Lc0-style bilinear ``Q_from K_to^T`` policy head with destination promotion bias."""

    def __init__(
        self,
        d_model: int,
        d_policy: int = 128,
        num_moves: int = VOCAB_SIZE,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_policy = d_policy
        self.num_moves = num_moves

        self.q_proj = nn.Linear(d_model, d_policy, bias=False)
        self.k_proj = nn.Linear(d_model, d_policy, bias=False)
        self.promo_proj = nn.Linear(d_model, 4, bias=True)

        from_idx = torch.tensor(MOVE_FROM_SQ[:num_moves], dtype=torch.long)
        to_idx = torch.tensor(MOVE_TO_SQ[:num_moves], dtype=torch.long)
        promo_raw = torch.tensor(MOVE_PROMO_SLOT[:num_moves], dtype=torch.long)
        is_promo = promo_raw >= 0
        promo_piece = torch.where(is_promo, promo_raw, torch.zeros_like(promo_raw))

        self.register_buffer("from_idx", from_idx, persistent=False)
        self.register_buffer("to_idx", to_idx, persistent=False)
        self.register_buffer("promo_piece", promo_piece, persistent=False)
        self.register_buffer("is_promo", is_promo, persistent=False)
        self.register_buffer("flat_pair_idx", from_idx * 64 + to_idx, persistent=False)
        self.register_buffer("flat_promo_idx", to_idx * 4 + promo_piece, persistent=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map ``(B, 64, d_model)`` square embeddings to ``(B, num_moves)`` policy logits."""
        batch_size = h.shape[0]
        q = self.q_proj(h)
        k = self.k_proj(h)
        pair_logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_policy**-0.5)
        promo_logits = self.promo_proj(h)  # (B, 64, 4)

        base = pair_logits.reshape(batch_size, 4096).index_select(1, self.flat_pair_idx)
        promo_bonus = promo_logits.reshape(batch_size, 256).index_select(1, self.flat_promo_idx)
        return base + torch.where(self.is_promo, promo_bonus, torch.zeros_like(promo_bonus))


class HLGaussWDLValueHead(nn.Module):
    """Dual value head predicting 128-bin HL-Gauss win probability and 3-class WDL logits."""

    def __init__(
        self,
        d_model: int,
        hl_gauss_bins: int = 128,
        seq_len: int = 64,
        trunk_dim: int = 256,
        compress_dim: int = 32,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.compress_dim = compress_dim
        self.trunk_dim = trunk_dim
        self.compress = nn.Linear(d_model, compress_dim, bias=False)
        flat_dim = seq_len * compress_dim
        self.w_gate = nn.Linear(flat_dim, trunk_dim, bias=False)
        self.w_up = nn.Linear(flat_dim, trunk_dim, bias=False)
        self.w_down = nn.Linear(trunk_dim, trunk_dim, bias=False)
        self.norm = RMSNorm(trunk_dim)

        self.hl_gauss_proj = nn.Linear(trunk_dim, hl_gauss_bins)
        self.wdl_proj = nn.Linear(trunk_dim, 3)

    def _forward_impl(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = h.shape[0]
        z = self.compress(h).reshape(batch_size, -1)
        trunk = self.norm(self.w_down(F.silu(self.w_gate(z)) * self.w_up(z)))
        return self.hl_gauss_proj(trunk), self.wdl_proj(trunk), trunk

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(hl_gauss_logits (B, bins), wdl_logits (B, 3), trunk (B, trunk_dim))``.

        SwiGLU activations in the flattened 64-square value trunk can exceed FP16's
        dynamic range (65,504) on sharp positions, producing ``inf``/``NaN`` after
        ``RMSNorm``. Run the value head in FP32 whenever FP16 inputs or FP16 autocast
        are active while keeping state_dict keys and FP32 outputs unchanged.
        """
        device_type = h.device.type
        in_fp16_autocast = (
            torch.is_autocast_enabled(device_type)
            and torch.get_autocast_dtype(device_type) == torch.float16
        )
        if h.dtype == torch.float16 or in_fp16_autocast:
            with torch.amp.autocast(device_type=device_type, enabled=False):
                if self.compress.weight.dtype == torch.float32:
                    return self._forward_impl(h.float())
                h32 = h.float()
                batch_size = h32.shape[0]
                z = F.linear(h32, self.compress.weight.float()).reshape(batch_size, -1)
                gate = F.silu(F.linear(z, self.w_gate.weight.float()))
                up = F.linear(z, self.w_up.weight.float())
                down = F.linear(gate * up, self.w_down.weight.float())
                rms = torch.rsqrt(down.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
                trunk = down * rms * self.norm.weight.float()
                hl_bias = (
                    self.hl_gauss_proj.bias.float() if self.hl_gauss_proj.bias is not None else None
                )
                wdl_bias = self.wdl_proj.bias.float() if self.wdl_proj.bias is not None else None
                hl_logits = F.linear(trunk, self.hl_gauss_proj.weight.float(), hl_bias)
                wdl_logits = F.linear(trunk, self.wdl_proj.weight.float(), wdl_bias)
                return hl_logits, wdl_logits, trunk
        return self._forward_impl(h)


class MovesLeftHead(nn.Module):
    """Scalar Moves-Left Head (MLH) predicting ``log(1 + plies_remaining)``."""

    def __init__(self, in_dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, 1)

    def forward(self, trunk: torch.Tensor) -> torch.Tensor:
        if trunk.dtype != self.proj.weight.dtype and not torch.is_autocast_enabled(
            trunk.device.type
        ):
            trunk = trunk.to(self.proj.weight.dtype)
        return self.proj(trunk)


class MultiPlyPVHead(nn.Module):
    """Factorized ``(from_sq, to_sq)`` Principal Variation auxiliary head for plies ``t+1..t+K``."""

    def __init__(self, d_model: int, pv_horizon: int = 3) -> None:
        super().__init__()
        self.pv_horizon = pv_horizon
        self.proj = nn.Linear(d_model, pv_horizon * 2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Map ``(B, 64, d_model)`` to ``(B, pv_horizon, 2, 64)`` factorized move logits."""
        batch_size, seq_len, _ = h.shape
        out = self.proj(h).reshape(batch_size, seq_len, self.pv_horizon, 2)
        return out.permute(0, 2, 3, 1).contiguous()


class LearnedHaltingGate(nn.Module):
    """Learned sigmoid halting hazard gate for Ouro / adaptive-depth Looped Transformers."""

    def __init__(self, d_model: int, fp32_precision: bool = False) -> None:
        super().__init__()
        self.fp32_precision = bool(fp32_precision)
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, 1)

    def _hazard_from_state(self, h: torch.Tensor) -> torch.Tensor:
        if self.fp32_precision and torch.is_autocast_enabled(h.device.type):
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_f32 = h.float()
                pooled = self.norm(h_f32).mean(dim=-2)  # (..., d_model)
                return torch.sigmoid(self.proj(pooled)).squeeze(-1)
        if self.fp32_precision and h.dtype != torch.float32:
            h = h.float()
        pooled = self.norm(h).mean(dim=-2)  # (..., d_model)
        return torch.sigmoid(self.proj(pooled)).squeeze(-1)

    def forward(
        self,
        hidden_states: torch.Tensor | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(halt_probs, survival_probs)`` for a single step or a loop trajectory.

        - If ``hidden_states`` is a single ``(B, 64, d)`` tensor, returns
          ``(hazard (B, 1), survival (B, 1))`` where ``survival = 1 - hazard``.
        - If ``hidden_states`` is a sequence of ``R`` tensors ``[(B, 64, d), ...]`` or a
          stacked ``(B, R, 64, d)`` tensor, computes the normalized geometric halting
          distribution ``halt_probs (B, R)`` (summing to 1.0, with step ``R-1`` absorbing
          remaining survival mass) and ``survival_probs (B, R)``.
        """
        if isinstance(hidden_states, torch.Tensor) and hidden_states.ndim == 3:
            hazard = self._hazard_from_state(hidden_states).unsqueeze(-1)
            return hazard, 1.0 - hazard

        stacked = (
            torch.stack(list(hidden_states), dim=1)
            if not isinstance(hidden_states, torch.Tensor)
            else hidden_states
        )
        # stacked: (B, R, 64, d)
        hazards = self._hazard_from_state(stacked)  # (B, R)
        batch_size, num_steps = hazards.shape

        halt_list: list[torch.Tensor] = []
        surv_list: list[torch.Tensor] = []
        remaining = torch.ones(batch_size, device=hazards.device, dtype=hazards.dtype)

        for r in range(num_steps):
            if r == num_steps - 1:
                p_halt = remaining
                next_remaining = torch.zeros_like(remaining)
            else:
                h_r = hazards[:, r]
                p_halt = remaining * h_r
                next_remaining = remaining * (1.0 - h_r)
            halt_list.append(p_halt)
            surv_list.append(next_remaining)
            remaining = next_remaining

        return torch.stack(halt_list, dim=1), torch.stack(surv_list, dim=1)


class ChessOutputHeads(nn.Module):
    """Combined Policy, HL-Gauss + WDL Value, Moves-Left, and Multi-Ply PV heads."""

    def __init__(self, config: ChessTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.fp32_precision = bool(config.fp32_embed_and_heads)
        d_policy = (
            config.policy_head_dim if config.policy_head_dim is not None else config.smolgen_d_p
        )
        if config.policy_head_type == "spatial_unshared":
            self.policy_head: nn.Module = SpatialUnsharedPolicyHead(
                d_model=config.d_model,
                num_moves=config.num_policy_moves,
            )
        else:
            self.policy_head = Lc0AttentionPolicyHead(
                d_model=config.d_model,
                d_policy=d_policy,
                num_moves=config.num_policy_moves,
            )

        self.value_head = HLGaussWDLValueHead(
            d_model=config.d_model,
            hl_gauss_bins=config.hl_gauss_bins,
            seq_len=config.seq_len,
            trunk_dim=config.value_trunk_dim,
            compress_dim=config.value_compress_dim,
        )
        self.mlh_head = MovesLeftHead(in_dim=config.value_trunk_dim)
        self.pv_head = MultiPlyPVHead(d_model=config.d_model, pv_horizon=config.pv_horizon)

    def _forward_heads(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        policy_logits = self.policy_head(h)
        hl_gauss_logits, wdl_logits, trunk = self.value_head(h)
        mlh = self.mlh_head(trunk)
        pv_logits = self.pv_head(h)
        return {
            "policy_logits": policy_logits,
            "hl_gauss_logits": hl_gauss_logits,
            "wdl_logits": wdl_logits,
            "mlh": mlh,
            "pv_logits": pv_logits,
        }

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return dict with ``policy_logits``, ``hl_gauss_logits``, ``wdl_logits``, ``mlh``, ``pv_logits``."""
        if self.fp32_precision and torch.is_autocast_enabled(h.device.type):
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                return self._forward_heads(h.float())
        if self.fp32_precision and h.dtype != torch.float32:
            h = h.float()
        return self._forward_heads(h)


class ChessMultiTaskLoss(nn.Module):
    """Composite multi-task training loss: Policy + HL-Gauss + WDL + MLH + Multi-Ply PV."""

    def __init__(
        self,
        config: ChessTransformerConfig,
        lambda_hl: float = 0.5,
        lambda_wdl: float = 0.25,
        lambda_mlh: float = 0.05,
        lambda_pv: float = 0.20,
        pv_gamma: float = 0.7,
    ) -> None:
        super().__init__()
        self.config = config
        self.lambda_hl = lambda_hl
        self.lambda_wdl = lambda_wdl
        self.lambda_mlh = lambda_mlh
        self.lambda_pv = lambda_pv
        self.pv_gamma = pv_gamma

        self.register_buffer(
            "move_from_sq", torch.tensor(MOVE_FROM_SQ, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "move_to_sq", torch.tensor(MOVE_TO_SQ, dtype=torch.long), persistent=False
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute weighted total loss and per-head diagnostic components."""
        policy_logits = outputs["policy_logits"]
        device = policy_logits.device
        zero = torch.zeros((), device=device, dtype=torch.float32)

        # 1. Policy loss (soft KL/CE if soft_policy_targets provided, else hard CE)
        if "soft_policy_targets" in targets:
            soft_t = targets["soft_policy_targets"].float()
            log_probs = F.log_softmax(policy_logits.float(), dim=-1)
            policy_loss = -(soft_t * log_probs).sum(dim=-1).mean()
        elif "target_move" in targets:
            policy_loss = F.cross_entropy(policy_logits.float(), targets["target_move"].long())
        else:
            policy_loss = zero

        # 2. HL-Gauss loss
        if "win_prob_01" in targets or "cp_eval" in targets:
            if "win_prob_01" in targets:
                wp01 = targets["win_prob_01"].float()
            else:
                wp01 = cp_to_win_prob_01(targets["cp_eval"])
            hl_t = hl_gauss_targets(
                wp01,
                num_bins=self.config.hl_gauss_bins,
                sigma=self.config.hl_gauss_sigma,
            )
            hl_log_probs = F.log_softmax(outputs["hl_gauss_logits"].float(), dim=-1)
            hl_gauss_loss = -(hl_t * hl_log_probs).sum(dim=-1).mean()
        else:
            hl_gauss_loss = zero

        # 3. 3-Class WDL loss
        if "wdl_targets" in targets:
            wdl_t = targets["wdl_targets"].float()
            wdl_log_probs = F.log_softmax(outputs["wdl_logits"].float(), dim=-1)
            wdl_loss = -(wdl_t * wdl_log_probs).sum(dim=-1).mean()
        else:
            wdl_loss = zero

        # 4. Moves-Left Head (MLH) Smooth-L1 loss (masked when mlh_plies == 255 or < 0; sync-free)
        if "mlh_plies" in targets:
            raw_mlh = targets["mlh_plies"].long()
            valid = (raw_mlh >= 0) & (raw_mlh < 255)
            valid_f = valid.to(torch.float32)
            pred_mlh = outputs["mlh"].float().squeeze(-1)
            clamped = raw_mlh.clamp(0, int(self.config.mlh_max_plies)).float()
            target_mlh = torch.log1p(clamped)
            per_elem = F.smooth_l1_loss(pred_mlh, target_mlh, reduction="none")
            mlh_loss = (per_elem * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        else:
            mlh_loss = zero

        # 5. Multi-Ply PV auxiliary loss (masked when pv_moves == 65535 or < 0; sync-free)
        if "pv_moves" in targets:
            pv_moves = targets["pv_moves"].long()
            pv_logits = outputs["pv_logits"].float()  # (B, K, 2, 64)
            horizon = min(self.config.pv_horizon, pv_moves.shape[1])
            move_from_sq = (
                self.move_from_sq
                if self.move_from_sq.device == device
                else self.move_from_sq.to(device)
            )
            move_to_sq = (
                self.move_to_sq if self.move_to_sq.device == device else self.move_to_sq.to(device)
            )
            pv_loss = zero
            for k in range(horizon):
                moves_k = pv_moves[:, k]
                valid_k = (moves_k >= 0) & (moves_k < VOCAB_SIZE)
                safe_idx = torch.where(valid_k, moves_k, torch.zeros_like(moves_k))
                from_t = torch.where(
                    valid_k, move_from_sq[safe_idx], torch.full_like(safe_idx, -100)
                )
                to_t = torch.where(valid_k, move_to_sq[safe_idx], torch.full_like(safe_idx, -100))
                denom_k = valid_k.to(torch.float32).sum().clamp_min(1.0)
                loss_from = (
                    F.cross_entropy(
                        pv_logits[:, k, 0], from_t, ignore_index=-100, reduction="none"
                    ).sum()
                    / denom_k
                )
                loss_to = (
                    F.cross_entropy(
                        pv_logits[:, k, 1], to_t, ignore_index=-100, reduction="none"
                    ).sum()
                    / denom_k
                )
                pv_loss = pv_loss + (self.pv_gamma**k) * 0.5 * (loss_from + loss_to)
        else:
            pv_loss = zero

        total = (
            policy_loss
            + self.lambda_hl * hl_gauss_loss
            + self.lambda_wdl * wdl_loss
            + self.lambda_mlh * mlh_loss
            + self.lambda_pv * pv_loss
        )
        return {
            "loss": total,
            "policy_loss": policy_loss,
            "hl_gauss_loss": hl_gauss_loss,
            "wdl_loss": wdl_loss,
            "mlh_loss": mlh_loss,
            "pv_loss": pv_loss,
        }
