"""Muon / NorMuon orthogonalized optimizers, hybrid parameter grouping, and QK-Clip."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the polar-factor orthogonalization of a 2D matrix via 5-step Newton-Schulz.

    Uses the standard Muon quintic polynomial coefficients ``(3.4445, -4.7750, 2.0315)``
    in ``bfloat16`` followed by Moonlight RMS update scaling ``0.2 * sqrt(max(m, n))``.
    """
    if grad.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got shape {grad.shape}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    a, b, c = 3.4445, -4.7750, 2.0315
    m, n = grad.shape
    x = grad.to(torch.bfloat16)
    tall = m > n
    if tall:
        x = x.T

    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if tall:
        x = x.T

    rms_scale = 0.2 * math.sqrt(max(m, n))
    return (x * rms_scale).to(grad.dtype)


class Muon(Optimizer):
    """Momentum Orthogonalized by Newton-Schulz (Muon) optimizer for 2D hidden matrices."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)

    def _post_orthogonalize(self, update: torch.Tensor) -> torch.Tensor:
        return update

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            weight_decay: float = group["weight_decay"]
            ns_steps: int = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters, got shape {tuple(p.shape)}"
                    )

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf: torch.Tensor = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)

                g_eff = grad.add(buf, alpha=momentum) if nesterov else buf
                update = zeropower_via_newtonschulz5(g_eff, steps=ns_steps)
                update = self._post_orthogonalize(update)

                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                p.add_(update, alpha=-lr)

        return loss


class NorMuon(Muon):
    """Neuron-wise Normalized Muon (NorMuon) applying row-wise RMS normalization after NS5."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        norm_eps: float = 1e-8,
    ) -> None:
        self.norm_eps = norm_eps
        super().__init__(
            params=params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )

    def _post_orthogonalize(self, update: torch.Tensor) -> torch.Tensor:
        # Preserve overall RMS magnitude while normalizing each output neuron (row) to equal RMS.
        target_rms = update.float().pow(2).mean().sqrt().clamp_min(self.norm_eps)
        row_rms = update.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(self.norm_eps)
        return (update.float() * (target_rms / row_rms)).to(update.dtype)


class HybridOptimizer:
    """Unified wrapper coordinating Muon/NorMuon (2D hidden matrices) and AdamW (other params)."""

    def __init__(self, muon: Muon | None, adamw: AdamW | None) -> None:
        self.muon = muon
        self.adamw = adamw
        self.optimizers: list[Optimizer] = [opt for opt in (muon, adamw) if opt is not None]

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for opt in self.optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self.optimizers:
            opt.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self.muon is not None and state_dict.get("muon") is not None:
            self.muon.load_state_dict(state_dict["muon"])
        if self.adamw is not None and state_dict.get("adamw") is not None:
            self.adamw.load_state_dict(state_dict["adamw"])


def _is_muon_parameter(name: str, param: torch.nn.Parameter, muon_smolgen: bool) -> bool:
    """Return True if ``param`` belongs in the Muon/NorMuon 2D hidden matrix group."""
    if param.ndim != 2:
        return False
    lower = name.lower()
    if any(
        token in lower
        for token in (
            "embedder",
            "pos_emb",
            "heads.",
            "policy_head",
            "value_head",
            "mlh_head",
            "pv_head",
            "shared_smolgen",
            "_owned_smolgen_proj",
            "halting",
            "router",
            "norm",
            "loop_embed",
            "loop_res_scales",
            "gs_alpha",
            "mhc_mixer",
            "res_logits",
            "pre_logits",
            "post_logits",
            "out_logits",
        )
    ):
        return False
    if "smolgen" in lower:
        return muon_smolgen or min(param.shape) > 256
    return True


def build_hybrid_optimizer(
    model: nn.Module,
    lr_muon: float = 0.02,
    lr_adamw: float = 3e-4,
    momentum: float = 0.95,
    weight_decay_muon: float = 0.01,
    weight_decay_adamw: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    use_normuon: bool = False,
    muon_smolgen: bool = False,
) -> HybridOptimizer:
    """Partition model parameters into Gate-K4 Muon/NorMuon + Fused AdamW groups.

    - **Group 1 (Muon / NorMuon):** 2D hidden Transformer matrices (``qkv_proj``, ``o_proj``,
      ``w_gate``, ``w_up``, ``w_down``, and optionally Smolgen interior maps ``>256d``).
    - **Group 2 (AdamW, WD=``weight_decay_adamw``):** Output head weight tensors (``heads.*``,
      ``ndim >= 2``).
    - **Group 3 (AdamW, WD=``0.0``):** Embeddings, 1D RMSNorm scales/biases, small Smolgen
      projections (``<=256d``), shared Smolgen ``d_p -> 4096``, geometric bias tables, and
      halting/routing gates.
    """
    muon_params: list[torch.nn.Parameter] = []
    adamw_decay_params: list[torch.nn.Parameter] = []
    adamw_nodecay_params: list[torch.nn.Parameter] = []

    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))

        if _is_muon_parameter(name, param, muon_smolgen=muon_smolgen):
            muon_params.append(param)
        elif param.ndim >= 2 and (
            "heads." in name
            or "policy_head" in name
            or "value_head" in name
            or "mlh_head" in name
            or "pv_head" in name
        ):
            adamw_decay_params.append(param)
        else:
            adamw_nodecay_params.append(param)

    muon_cls = NorMuon if use_normuon else Muon
    muon_opt = (
        muon_cls(
            muon_params,
            lr=lr_muon,
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay_muon,
        )
        if muon_params
        else None
    )

    adamw_groups: list[dict[str, Any]] = []
    if adamw_decay_params:
        adamw_groups.append(
            {
                "params": adamw_decay_params,
                "weight_decay": weight_decay_adamw,
                "group_name": "heads",
            }
        )
    if adamw_nodecay_params:
        adamw_groups.append(
            {"params": adamw_nodecay_params, "weight_decay": 0.0, "group_name": "embed_norm_small"}
        )

    adamw_all = adamw_decay_params + adamw_nodecay_params
    use_fused = bool(adamw_all) and all(p.is_cuda for p in adamw_all)
    adamw_opt = (
        AdamW(adamw_groups, lr=lr_adamw, betas=betas, eps=eps, fused=use_fused)
        if adamw_groups
        else None
    )
    return HybridOptimizer(muon=muon_opt, adamw=adamw_opt)


@torch.no_grad()
def apply_qk_clip(
    model: nn.Module,
    max_attn_logits: torch.Tensor | Sequence[float],
    tau: float = 100.0,
) -> list[int]:
    """Rescale ``W_q`` and ``W_k`` in-place by ``sqrt(tau / S_max)`` whenever ``S_max > tau``.

    Scans ``model`` for attention blocks exposing ``qkv_proj`` (shape ``(3*d, d)``)
    and clips the first ``2*d`` rows (``Q`` and ``K`` projections) for every layer
    whose maximum attention logit exceeds ``tau``.

    Returns:
        List of 0-based layer indices that were clipped.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")

    if isinstance(max_attn_logits, torch.Tensor):
        logit_values = [float(v) for v in max_attn_logits.detach().reshape(-1).tolist()]
    else:
        logit_values = [float(v) for v in max_attn_logits]

    qkv_modules: list[nn.Linear] = [
        mod.qkv_proj
        for mod in model.modules()
        if hasattr(mod, "qkv_proj") and isinstance(mod.qkv_proj, nn.Linear)
    ]

    clipped: list[int] = []
    for idx, (qkv_proj, s_max) in enumerate(zip(qkv_modules, logit_values, strict=False)):
        if s_max > tau:
            gamma = math.sqrt(tau / s_max)
            qk_rows = (2 * qkv_proj.weight.shape[0]) // 3
            qkv_proj.weight[:qk_rows].mul_(gamma)
            if qkv_proj.bias is not None:
                qkv_proj.bias[:qk_rows].mul_(gamma)
            clipped.append(idx)
    return clipped
