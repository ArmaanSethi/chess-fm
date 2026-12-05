"""Stage A3 Prior-Directed Exploration Self-Play RL (arXiv:2608.27757).

Implements synchronous on-policy self-play RL primitives for ChessTransformer:
- Value-entropy adaptive sampling temperature ``tau(s) = clamp(H(p), min_temp, max_temp)``
- Mass-covering forward KL regularization ``KL(p_ref || p_student)`` toward a frozen
  base policy (explicitly **without** a vanilla entropy bonus)
- Alternating-turn EMA value baseline advantage ``A(s, a) = (1 - v_ema(s')) - v(s)``
- Soft/Boltzmann WSD checkpoint entropy guard (rejects peaked 1-hot CE checkpoints)
- EMA weight updates and a self-contained CPU-testable ``selfplay_rl_step``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

_EPS = 1e-12


@dataclass
class SelfPlayRLConfig:
    """Configuration for Prior-Directed Exploration Self-Play RL."""

    kl_beta: float = 0.05
    ema_decay: float = 0.995
    min_temp: float = 0.25
    max_temp: float = 1.5
    max_plies: int = 200
    require_soft_checkpoint: bool = True
    min_checkpoint_entropy: float = 0.15
    value_loss_weight: float = 0.5
    grad_clip_norm: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.kl_beta < 0.0:
            raise ValueError("kl_beta must be non-negative")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0.0, 1.0)")
        if self.min_temp <= 0.0 or self.max_temp < self.min_temp:
            raise ValueError("Require 0 < min_temp <= max_temp")
        if self.max_plies <= 0:
            raise ValueError("max_plies must be positive")


def _policy_entropy(policy_probs: torch.Tensor) -> torch.Tensor:
    """Compute Shannon entropy ``H(p) = -sum_a p(a) log p(a)`` along the last dim."""
    probs = policy_probs.clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(_EPS)
    active = probs > _EPS
    log_p = torch.log(probs.clamp_min(_EPS))
    terms = torch.where(active, -probs * log_p, torch.zeros_like(probs))
    return terms.sum(dim=-1)


def compute_adaptive_temperature(
    policy_probs: torch.Tensor,
    min_temp: float = 0.25,
    max_temp: float = 1.5,
) -> torch.Tensor:
    """Compute value-entropy adaptive sampling temperature ``tau(s) = clamp(H(p), min, max)``."""
    if min_temp <= 0.0 or max_temp < min_temp:
        raise ValueError("Require 0 < min_temp <= max_temp")
    entropy = _policy_entropy(policy_probs)
    return entropy.clamp(min=min_temp, max=max_temp)


def compute_forward_kl_loss(
    student_logits: torch.Tensor,
    ref_probs: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute mass-covering forward KL ``E[sum_a p_ref(a) (log p_ref(a) - log p_student(a))]``.

    Explicitly omits any vanilla entropy bonus so exploration stays prior-directed
    toward the frozen base policy ``p_ref``.
    """
    if legal_mask is not None:
        mask = legal_mask.to(dtype=torch.bool, device=student_logits.device)
        masked_logits = student_logits.masked_fill(~mask, float("-inf"))
        p_ref = torch.where(mask, ref_probs.clamp_min(0.0), torch.zeros_like(ref_probs))
    else:
        mask = torch.ones_like(student_logits, dtype=torch.bool)
        masked_logits = student_logits
        p_ref = ref_probs.clamp_min(0.0)

    p_ref = p_ref / p_ref.sum(dim=-1, keepdim=True).clamp_min(_EPS)
    log_p_student = F.log_softmax(masked_logits, dim=-1)
    log_p_ref = torch.log(p_ref.clamp_min(_EPS))

    active = mask & (p_ref > _EPS)
    safe_log_student = torch.where(active, log_p_student, torch.zeros_like(log_p_student))
    kl_terms = torch.where(active, p_ref * (log_p_ref - safe_log_student), torch.zeros_like(p_ref))
    kl_per_sample = kl_terms.sum(dim=-1).clamp_min(0.0)
    return kl_per_sample.mean()


def compute_ema_advantage(
    next_value_ema: torch.Tensor,
    curr_value: torch.Tensor,
) -> torch.Tensor:
    """Compute zero-sum alternating-turn EMA advantage ``(1 - v_ema(s')) - v(s)``."""
    return (1.0 - next_value_ema) - curr_value


def validate_soft_checkpoint_entropy(
    policy_probs: torch.Tensor,
    min_entropy: float = 0.15,
) -> tuple[bool, float]:
    """Verify the base policy checkpoint has sufficient entropy (soft/Boltzmann WSD).

    Prevents branching RL from a collapsed/peaked 1-hot cross-entropy checkpoint.
    Returns ``(is_valid, mean_entropy)``.
    """
    mean_entropy = float(_policy_entropy(policy_probs).mean().detach().item())
    return (mean_entropy >= min_entropy), mean_entropy


@torch.no_grad()
def update_ema_weights(
    ema_model: nn.Module,
    online_model: nn.Module,
    decay: float = 0.995,
) -> None:
    """Update ``ema_model`` parameters in-place as an exponential moving average of ``online_model``."""
    if not (0.0 <= decay < 1.0):
        raise ValueError("decay must be in [0.0, 1.0)")
    for ema_p, online_p in zip(ema_model.parameters(), online_model.parameters(), strict=True):
        ema_p.mul_(decay).add_(online_p.detach(), alpha=1.0 - decay)
    for ema_b, online_b in zip(ema_model.buffers(), online_model.buffers(), strict=True):
        ema_b.copy_(online_b.detach())


def _expected_value_from_outputs(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Extract expected score ``E[v] = P_win + 0.5 * P_draw`` in ``[0, 1]`` from model outputs."""
    if "wdl_logits" in outputs:
        wdl_probs = F.softmax(outputs["wdl_logits"], dim=-1)
        return wdl_probs[..., 0] + 0.5 * wdl_probs[..., 1]
    if "hl_gauss_logits" in outputs:
        probs = F.softmax(outputs["hl_gauss_logits"], dim=-1)
        num_bins = probs.shape[-1]
        centers = torch.linspace(
            0.5 / num_bins, 1.0 - 0.5 / num_bins, num_bins, device=probs.device, dtype=probs.dtype
        )
        return (probs * centers).sum(dim=-1)
    raise KeyError("Model outputs must contain 'wdl_logits' or 'hl_gauss_logits'")


def selfplay_rl_step(
    online_model: nn.Module,
    ref_model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    states: torch.Tensor,
    next_states: torch.Tensor,
    actions: torch.Tensor,
    legal_masks: torch.Tensor,
    config: SelfPlayRLConfig | None = None,
    done_mask: torch.Tensor | None = None,
    terminal_values: torch.Tensor | None = None,
) -> dict[str, float]:
    """Execute one Prior-Directed Exploration Self-Play RL update step (CPU/GPU).

    Args:
        online_model: Policy/value network being optimized.
        ref_model: Frozen soft/Boltzmann base model providing ``p_ref``.
        ema_model: Exponential moving average target network providing ``v_ema(s')``.
        optimizer: Optimizer bound to ``online_model.parameters()``.
        states: Current board tensors ``(B, 64, 112)``.
        next_states: Successor board tensors ``(B, 64, 112)`` (opponent STM POV).
        actions: Chosen move indices ``(B,)`` in ``[0, 1968)``.
        legal_masks: Boolean legal move masks ``(B, 1968)`` for ``states``.
        config: Optional ``SelfPlayRLConfig`` (defaults used if omitted).
        done_mask: Optional boolean tensor ``(B,)`` marking terminal transitions.
        terminal_values: Optional target values in ``[0, 1]`` for terminal states.
    """
    cfg = config or SelfPlayRLConfig()
    device = next(online_model.parameters()).device

    states = states.to(device)
    next_states = next_states.to(device)
    actions = actions.to(device, dtype=torch.long)
    legal_masks = legal_masks.to(device, dtype=torch.bool)

    ref_model.eval()
    ema_model.eval()
    online_model.train()

    with torch.no_grad():
        ref_out = ref_model(states)
        ref_logits = ref_out["policy_logits"].masked_fill(~legal_masks, float("-inf"))
        ref_probs = F.softmax(ref_logits, dim=-1)

        is_soft, ref_entropy = validate_soft_checkpoint_entropy(
            ref_probs, min_entropy=cfg.min_checkpoint_entropy
        )
        if cfg.require_soft_checkpoint and not is_soft:
            raise ValueError(
                f"Ref checkpoint policy entropy {ref_entropy:.4f} < {cfg.min_checkpoint_entropy:.4f}; "
                "Prior-Directed RL must branch from a soft/Boltzmann WSD checkpoint, not a peaked 1-hot CE model."
            )

        adaptive_temp = compute_adaptive_temperature(
            ref_probs, min_temp=cfg.min_temp, max_temp=cfg.max_temp
        )

        next_out_ema = ema_model(next_states)
        next_v_ema = _expected_value_from_outputs(next_out_ema)
        target_v = 1.0 - next_v_ema
        if done_mask is not None and terminal_values is not None:
            d_mask = done_mask.to(device, dtype=torch.bool)
            t_vals = terminal_values.to(device, dtype=target_v.dtype)
            target_v = torch.where(d_mask, t_vals, target_v)

    online_out = online_model(states)
    student_logits = online_out["policy_logits"]
    curr_v = _expected_value_from_outputs(online_out)

    # Advantage A(s, a) = target_v - v(s) where target_v = (1 - v_ema(s')) for non-terminal
    if done_mask is not None and terminal_values is not None:
        advantage = target_v - curr_v.detach()
    else:
        advantage = compute_ema_advantage(next_v_ema, curr_v.detach())

    masked_student_logits = student_logits.masked_fill(~legal_masks, float("-inf"))
    log_probs = F.log_softmax(masked_student_logits, dim=-1)
    chosen_log_probs = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    pg_loss = -(chosen_log_probs * advantage).mean()
    kl_loss = compute_forward_kl_loss(student_logits, ref_probs, legal_masks)
    value_loss = F.mse_loss(curr_v, target_v.detach())
    total_loss = pg_loss + cfg.kl_beta * kl_loss + cfg.value_loss_weight * value_loss

    optimizer.zero_grad(set_to_none=True)
    total_loss.backward()
    if cfg.grad_clip_norm > 0:
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(online_model.parameters(), cfg.grad_clip_norm)
        )
    else:
        grad_norm = 0.0
    optimizer.step()

    update_ema_weights(ema_model, online_model, decay=cfg.ema_decay)

    return {
        "total_loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "forward_kl": float(kl_loss.detach().item()),
        "value_loss": float(value_loss.detach().item()),
        "mean_advantage": float(advantage.mean().detach().item()),
        "ref_entropy": ref_entropy,
        "mean_adaptive_temp": float(adaptive_temp.mean().detach().item()),
        "grad_norm": grad_norm,
    }
