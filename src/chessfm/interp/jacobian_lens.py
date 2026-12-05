"""Virtual-Unrolling Jacobian Lens for looped chess transformers (INTERP #6-v2).

Implements Wenlong Wang (2026, arXiv:2609.01924):
1. ``compute_virtual_unrolling_jacobians``: estimates the ``R x R`` upper-triangular
   matrix of mean input-output Jacobian Frobenius norms
   ``J_{r->t} = ||d h^{(t)} / d h^{(r)}||_F`` via either autograd VJP Hutchinson
   probes or gradient-free central finite differences.
2. ``classify_transport_regime``: distinguishes Huginn-style sliding-window
   transport from Ouro-style full-workspace reconstruction using super-diagonal
   bandwidth and lag-2/lag-1 decay ratio.
3. ``sustained_multi_loop_intervention``: compares single-loop vs. sustained
   multi-loop causal state interventions on final policy and WDL outputs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _rademacher_probes(
    shape: tuple[int, ...],
    num_probes: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    """Generate ``(num_probes, *shape)`` Rademacher ``{-1, +1}`` probe tensors."""
    bits = torch.randint(0, 2, (num_probes, *shape), generator=generator, device="cpu")
    probes = bits.to(device=device, dtype=dtype) * 2.0 - 1.0
    return probes


def _unroll_core_range(
    model: nn.Module,
    h_start: torch.Tensor,
    e: torch.Tensor,
    start_idx: int,
    end_idx: int,
) -> torch.Tensor:
    """Apply ``model.forward_core_step`` from ``start_idx`` up to ``end_idx`` (exclusive)."""
    h = h_start
    for loop_idx in range(start_idx, end_idx):
        h = model.forward_core_step(h, e, loop_idx=loop_idx)
    return h


def compute_virtual_unrolling_jacobians(
    model: nn.Module,
    x: torch.Tensor,
    num_loops: int = 4,
    *,
    method: str = "autograd",
    num_probes: int = 8,
    eps: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute ``R x R`` virtual-unrolling Jacobian Frobenius-norm matrix.

    Wraps any looped model exposing ``forward_prelude(x)`` and
    ``forward_core_step(h, e, loop_idx=...)``. Entry ``(r, t)`` for
    ``0 <= r < t < num_loops`` estimates the batch-mean Frobenius norm
    ``||d h^{(t)} / d h^{(r)}||_F`` using unbiased Rademacher Hutchinson probes
    (``E[||v^T J||_2^2] = ||J||_F^2``).

    Args:
        model: Looped transformer exposing ``forward_prelude`` and
            ``forward_core_step``.
        x: Input board tensor ``(B, 64, C_in)``.
        num_loops: Number of loop states ``R >= 2`` to unroll.
        method: ``"autograd"`` (VJP via ``torch.autograd.grad``) or
            ``"finite_diff"`` (central finite differences under ``no_grad``).
        num_probes: Number of Rademacher probes per ``(r, t)`` pair.
        eps: Perturbation step size for ``method="finite_diff"``.
        seed: RNG seed for reproducible probe sampling.

    Returns:
        Dictionary with ``jacobian_matrix`` (``torch.Tensor`` of shape ``(R, R)``),
        ``diagonal_profile`` (super-diagonal means for lags ``1 .. R - 1``),
        ``effective_transport_horizon``, ``method``, and ``num_loops``.
    """
    if num_loops < 2:
        raise ValueError(f"num_loops must be >= 2, got {num_loops}")
    if method not in {"autograd", "finite_diff"}:
        raise ValueError(f"method must be 'autograd' or 'finite_diff', got {method!r}")
    if num_probes < 1:
        raise ValueError(f"num_probes must be >= 1, got {num_probes}")

    was_training = model.training
    model.eval()

    try:
        # Capture baseline states h^{(0)}, h^{(1)}, ..., h^{(R-1)} without grad.
        with torch.no_grad():
            e = model.forward_prelude(x)
            states: list[torch.Tensor] = [e.detach()]
            h_curr = e
            for loop_idx in range(num_loops - 1):
                h_curr = model.forward_core_step(h_curr, e, loop_idx=loop_idx)
                states.append(h_curr.detach())

        e_detached = e.detach()
        jacobian_matrix = torch.zeros((num_loops, num_loops), dtype=torch.float32)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        for r in range(num_loops - 1):
            base_hr = states[r]
            if method == "autograd":
                for t in range(r + 1, num_loops):
                    h_in = base_hr.detach().clone().requires_grad_(True)
                    h_out = _unroll_core_range(model, h_in, e_detached, r, t)
                    probes = _rademacher_probes(
                        tuple(h_out.shape),
                        num_probes,
                        device=h_out.device,
                        dtype=h_out.dtype,
                        generator=gen,
                    )
                    sq_norms = torch.zeros(h_out.shape[0], device=h_out.device, dtype=torch.float32)
                    for p in range(num_probes):
                        v = probes[p]
                        grad_in = torch.autograd.grad(
                            outputs=(h_out * v).sum(),
                            inputs=h_in,
                            retain_graph=(p < num_probes - 1),
                            create_graph=False,
                            allow_unused=True,
                        )[0]
                        if grad_in is not None:
                            sq_norms += grad_in.detach().float().flatten(1).pow(2).sum(dim=-1)
                    frob_est = (sq_norms / float(num_probes)).sqrt().mean().item()
                    jacobian_matrix[r, t] = float(frob_est)
            else:
                with torch.no_grad():
                    probes = _rademacher_probes(
                        tuple(base_hr.shape),
                        num_probes,
                        device=base_hr.device,
                        dtype=base_hr.dtype,
                        generator=gen,
                    )
                    # Unroll all probes simultaneously across t = r+1 .. num_loops-1.
                    sq_accum = [
                        torch.zeros(base_hr.shape[0], device=base_hr.device, dtype=torch.float32)
                        for _ in range(num_loops - 1 - r)
                    ]
                    for p in range(num_probes):
                        v = probes[p]
                        h_plus = base_hr + eps * v
                        h_minus = base_hr - eps * v
                        for offset, loop_idx in enumerate(range(r, num_loops - 1)):
                            h_plus = model.forward_core_step(h_plus, e_detached, loop_idx=loop_idx)
                            h_minus = model.forward_core_step(
                                h_minus, e_detached, loop_idx=loop_idx
                            )
                            jvp = (h_plus - h_minus) / (2.0 * eps)
                            sq_accum[offset] += jvp.float().flatten(1).pow(2).sum(dim=-1)
                    for offset in range(num_loops - 1 - r):
                        t = r + 1 + offset
                        frob_est = (sq_accum[offset] / float(num_probes)).sqrt().mean().item()
                        jacobian_matrix[r, t] = float(frob_est)

        diagonal_profile = [
            float(torch.diagonal(jacobian_matrix, offset=lag).mean().item())
            for lag in range(1, num_loops)
        ]
        lag1 = diagonal_profile[0] if diagonal_profile else 0.0
        effective_horizon = (
            float(sum(d / (lag1 + 1e-8) for d in diagonal_profile)) if lag1 > 0.0 else 0.0
        )

        return {
            "jacobian_matrix": jacobian_matrix,
            "diagonal_profile": diagonal_profile,
            "effective_transport_horizon": effective_horizon,
            "method": method,
            "num_loops": num_loops,
        }
    finally:
        model.train(was_training)


def classify_transport_regime(
    jacobian_matrix: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.25,
) -> dict[str, Any]:
    """Classify looped transport regime from an ``R x R`` Jacobian norm matrix.

    Distinguishes:
    - ``"huginn_sliding_transport"``: persistent multi-loop linear transport
      (``lag2 / lag1 >= threshold``).
    - ``"ouro_workspace_reconstruction"``: sharp single-loop transport decay
      where each loop reconstructs the workspace (``lag2 / lag1 < threshold``).

    Args:
        jacobian_matrix: ``(R, R)`` upper-triangular matrix of Jacobian norms.
        threshold: Decay-ratio cutoff separating Ouro vs. Huginn transport.

    Returns:
        Dictionary with ``regime``, ``decay_ratio``, ``diagonal_bandwidth``,
        ``effective_bandwidth``, ``diagonal_profile``,
        ``ouro_reconstruction_score``, and ``huginn_transport_score``.
    """
    mat = np.asarray(
        jacobian_matrix.detach().cpu().numpy()
        if isinstance(jacobian_matrix, torch.Tensor)
        else jacobian_matrix,
        dtype=np.float64,
    )
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"jacobian_matrix must be square (R, R) with R >= 2, got {mat.shape}")

    r_dim = mat.shape[0]
    diagonal_profile = [float(np.mean(np.diagonal(mat, offset=lag))) for lag in range(1, r_dim)]
    lag1 = diagonal_profile[0]
    lag2 = diagonal_profile[1] if len(diagonal_profile) >= 2 else 0.0
    decay_ratio = float(lag2 / (lag1 + 1e-8)) if lag1 > 0.0 else 0.0

    # Largest lag k whose normalized super-diagonal stays >= threshold.
    bandwidth = 0
    for idx, val in enumerate(diagonal_profile, start=1):
        if lag1 > 0.0 and (val / (lag1 + 1e-8)) >= threshold:
            bandwidth = idx
        else:
            break

    effective_bandwidth = (
        float(sum(val / (lag1 + 1e-8) for val in diagonal_profile)) if lag1 > 0.0 else 0.0
    )
    regime = (
        "ouro_workspace_reconstruction" if decay_ratio < threshold else "huginn_sliding_transport"
    )
    clipped_ratio = min(max(decay_ratio, 0.0), 1.0)

    return {
        "regime": regime,
        "decay_ratio": decay_ratio,
        "diagonal_bandwidth": bandwidth,
        "effective_bandwidth": effective_bandwidth,
        "diagonal_profile": diagonal_profile,
        "ouro_reconstruction_score": float(1.0 - clipped_ratio),
        "huginn_transport_score": float(clipped_ratio),
    }


def _policy_kl(base_logits: torch.Tensor, patched_logits: torch.Tensor) -> float:
    """Mean KL(p_base || p_patched) across batch."""
    p_base = F.softmax(base_logits.float(), dim=-1)
    log_p_base = F.log_softmax(base_logits.float(), dim=-1)
    log_p_patched = F.log_softmax(patched_logits.float(), dim=-1)
    kl = (p_base * (log_p_base - log_p_patched)).sum(dim=-1).clamp(min=0.0)
    return float(kl.mean().item())


def _wdl_ev(wdl_logits: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(wdl_logits.float(), dim=-1)
    return probs[:, 0] + 0.5 * probs[:, 1]


def sustained_multi_loop_intervention(
    model: nn.Module,
    x: torch.Tensor,
    intervention_fn: Callable[[torch.Tensor, int], torch.Tensor],
    start_loop: int,
    end_loop: int,
    num_loops: int,
) -> dict[str, Any]:
    """Compare single-loop vs. sustained multi-loop causal interventions.

    Runs the looped model three times on ``x``:
    1. Baseline (unperturbed).
    2. Single-loop intervention: applies ``intervention_fn(h, loop_idx)`` only
       at ``loop_idx == start_loop``.
    3. Sustained intervention: applies ``intervention_fn(h, loop_idx)`` at
       every loop ``start_loop <= loop_idx <= end_loop``.

    Args:
        model: Looped transformer exposing ``forward_prelude``,
            ``forward_core_step``, and ``forward_coda``.
        x: Input board tensor ``(B, 64, C_in)``.
        intervention_fn: Callable ``(h, loop_idx) -> h_modified`` applied after
            the core step at the selected loop(s).
        start_loop: 0-indexed first loop for intervention.
        end_loop: 0-indexed inclusive last loop for sustained intervention.
        num_loops: Total recurrent iterations ``R``.

    Returns:
        Dictionary with policy KL, logit L2 shift, top-1 flip rate, WDL shift,
        ``causal_persistence_gap``, ``persistence_ratio``, and raw output dicts.
    """
    if not (0 <= start_loop <= end_loop < num_loops):
        raise ValueError(
            f"Expected 0 <= start_loop <= end_loop < num_loops, "
            f"got start_loop={start_loop}, end_loop={end_loop}, num_loops={num_loops}"
        )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            e = model.forward_prelude(x)

            def _run(mode: str) -> dict[str, torch.Tensor]:
                h = e
                for loop_idx in range(num_loops):
                    h = model.forward_core_step(h, e, loop_idx=loop_idx)
                    if mode == "single" and loop_idx == start_loop:
                        h = intervention_fn(h, loop_idx)
                    elif mode == "sustained" and start_loop <= loop_idx <= end_loop:
                        h = intervention_fn(h, loop_idx)
                return model.forward_coda(h)

            base_out = _run("baseline")
            single_out = _run("single")
            sustained_out = _run("sustained")

        base_pol = base_out["policy_logits"].detach().float()
        single_pol = single_out["policy_logits"].detach().float()
        sustained_pol = sustained_out["policy_logits"].detach().float()

        single_kl = _policy_kl(base_pol, single_pol)
        sustained_kl = _policy_kl(base_pol, sustained_pol)
        single_l2 = float((single_pol - base_pol).norm(dim=-1).mean().item())
        sustained_l2 = float((sustained_pol - base_pol).norm(dim=-1).mean().item())

        base_top1 = base_pol.argmax(dim=-1)
        single_flip = float((single_pol.argmax(dim=-1) != base_top1).float().mean().item())
        sustained_flip = float((sustained_pol.argmax(dim=-1) != base_top1).float().mean().item())

        result: dict[str, Any] = {
            "single_policy_kl": single_kl,
            "sustained_policy_kl": sustained_kl,
            "single_policy_l2": single_l2,
            "sustained_policy_l2": sustained_l2,
            "single_top1_flip_rate": single_flip,
            "sustained_top1_flip_rate": sustained_flip,
            "causal_persistence_gap": sustained_kl - single_kl,
            "persistence_ratio": float(sustained_kl / (single_kl + 1e-8)),
            "start_loop": start_loop,
            "end_loop": end_loop,
            "num_loops": num_loops,
            "baseline_outputs": base_out,
            "single_outputs": single_out,
            "sustained_outputs": sustained_out,
        }

        if (
            "wdl_logits" in base_out
            and "wdl_logits" in single_out
            and "wdl_logits" in sustained_out
        ):
            base_ev = _wdl_ev(base_out["wdl_logits"].detach())
            single_ev = _wdl_ev(single_out["wdl_logits"].detach())
            sustained_ev = _wdl_ev(sustained_out["wdl_logits"].detach())
            result["single_wdl_shift"] = float((single_ev - base_ev).abs().mean().item())
            result["sustained_wdl_shift"] = float((sustained_ev - base_ev).abs().mean().item())

        return result
    finally:
        model.train(was_training)
