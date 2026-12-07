"""INTERP #10-v2: Zero-Gradient Surgical Weight-Space Editing (WSP) for Looped Chess Transformers.

Implements closed-form, strictly zero-gradient (``torch.no_grad()`` throughout) weight-space
editing operators for ``LoopChessTransformer`` inspired by MIT CSAIL's Weight-Space Editing
paradigm, paired with exact tensor-diff parameter-budget accounting and disjoint-split guards:

1. **Halt-Gate Bias / Temperature Surgery** (``edit_halt_gate_surgery``):
   Inspects ``halting_gate`` pre-sigmoid logits on a small calibration slice and applies a
   closed-form affine transformation ``(alpha, bias_shift)`` (found by exact 1D bisection,
   zero gradients) to ``halting_gate.proj`` (513 params = 0.00126% of ``LoopChess-50M``) to
   un-saturate late-loop ``halt_probs[9..16]`` and match a target expected loop depth ``E[R]``.
2. **Residual-Drift Subspace Extraction** (``compute_drift_subspace``):
   Collects hidden-state residual increments ``Delta h_r = h_{r+1} - h_r`` on calibration
   boards and extracts an orthonormal rank-``k`` drift basis ``V_k in R^{d x k}`` via either
   exact covariance eigendecomposition (equivalent to thin SVD of late ``Delta h_r``) or a
   generalized late-vs-early contrast eigendecomposition, alongside per-column activation
   statistics for ``core_blocks[*].{o_proj, ffn.w_down}``.
3. **Strict < 0.2% Sparse-Channel Neuron Surgery** (``apply_sparse_channel_drift_surgery``):
   Identifies the top ``m`` drift-aligned output columns across target core blocks and damps
   ONLY those ``m`` columns (``m * d_model`` scalar weights, strictly ``< 0.2%`` of total
   parameters) via directional projection ``(I - lambda V_k V_k^T) W[:, j]`` or scalar
   channel damping ``(1 - lambda) W[:, j]``.
4. **Low-Rank SVD Projection Damping Ablation** (``apply_drift_projection_edit``):
   Applies ``(I - lambda V_k V_k^T) W`` across full target output projection matrices,
   reporting BOTH low-rank degrees of freedom (``k * d_model``) and exact modified scalar
   matrix entries.
5. **Ultra-Sparse Core RMSNorm Surgical Damping** (``apply_core_norm_damping``):
   Applies uniform or drift-subspace-weighted coordinate damping directly to
   ``core_blocks[*].{norm1, norm2}.weight`` (0.0075%--0.015% of total parameters).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.smolgen import attention_with_bias


@dataclass(frozen=True)
class WeightEditReport:
    """Exact elementwise parameter-edit accounting against a pre-edit baseline snapshot."""

    total_params: int
    edited_params: int
    edited_pct: float
    edited_rank_dof: int
    edited_rank_dof_pct: float
    within_0p2_pct_budget: bool
    max_abs_delta: float
    l2_delta: float
    per_tensor_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-safe dictionary."""
        return {
            "total_params": int(self.total_params),
            "edited_params": int(self.edited_params),
            "edited_pct": round(float(self.edited_pct), 6),
            "edited_rank_dof": int(self.edited_rank_dof),
            "edited_rank_dof_pct": round(float(self.edited_rank_dof_pct), 6),
            "within_0p2_pct_budget": bool(self.within_0p2_pct_budget),
            "max_abs_delta": float(self.max_abs_delta),
            "l2_delta": float(self.l2_delta),
            "per_tensor_counts": dict(self.per_tensor_counts),
        }


@dataclass
class DriftSubspaceResult:
    """Calibration-only late-loop residual drift subspace and column activation statistics."""

    basis: torch.Tensor  # (d_model, k), orthonormal columns
    singular_values: torch.Tensor  # (d_model,) descending
    mode: str
    early_range: tuple[int, int]
    late_range: tuple[int, int]
    late_variance_explained: float
    early_variance_explained: float
    late_to_early_ratio: float
    o_proj_act_early: list[torch.Tensor]
    o_proj_act_late: list[torch.Tensor]
    ffn_act_early: list[torch.Tensor]
    ffn_act_late: list[torch.Tensor]
    halt_logits: torch.Tensor | None  # (N_calib, max_r)
    num_calibration_boards: int

    def summary_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable diagnostics for the extracted drift subspace."""
        top_sv = [round(float(x), 4) for x in self.singular_values[:8].tolist()]
        return {
            "mode": self.mode,
            "rank_k": int(self.basis.shape[1]),
            "d_model": int(self.basis.shape[0]),
            "early_range": list(self.early_range),
            "late_range": list(self.late_range),
            "num_calibration_boards": int(self.num_calibration_boards),
            "late_variance_explained": round(float(self.late_variance_explained), 6),
            "early_variance_explained": round(float(self.early_variance_explained), 6),
            "late_to_early_ratio": round(float(self.late_to_early_ratio), 4),
            "top_singular_values": top_sv,
        }


@torch.no_grad()
def snapshot_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached CPU clone of all trainable parameter tensors in ``model``."""
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters()}


@torch.no_grad()
def compute_weight_edit_budget(
    baseline_state: dict[str, torch.Tensor],
    edited_model: nn.Module,
    *,
    edited_rank_dof: int | None = None,
    atol: float = 0.0,
) -> WeightEditReport:
    """Count exact modified scalar parameter entries vs. ``baseline_state``.

    Args:
        baseline_state: Pre-edit snapshot from :func:`snapshot_state_dict`.
        edited_model: Model after zero-gradient surgical editing.
        edited_rank_dof: Optional effective low-rank degrees of freedom (defaults to
            exact ``edited_params``).
        atol: Absolute tolerance above which a scalar weight entry counts as modified.
            Default ``0.0`` checks strict ``!=`` bit inequality.
    """
    total_params = 0
    edited_params = 0
    max_abs_delta = 0.0
    l2_sq = 0.0
    per_tensor_counts: dict[str, int] = {}

    for name, param in edited_model.named_parameters():
        if name not in baseline_state:
            raise KeyError(f"Parameter {name!r} missing from baseline_state snapshot.")
        orig = baseline_state[name].to(device=param.device, dtype=torch.float32)
        curr = param.detach().float()
        if orig.shape != curr.shape:
            raise ValueError(f"Shape mismatch for {name!r}: {orig.shape} vs {curr.shape}")

        total_params += int(curr.numel())
        diff = (curr - orig).abs()
        changed_mask = diff > atol
        n_changed = int(changed_mask.sum().item())
        if n_changed > 0:
            edited_params += n_changed
            per_tensor_counts[name] = n_changed
            t_max = float(diff.max().item())
            if t_max > max_abs_delta:
                max_abs_delta = t_max
            l2_sq += float((curr - orig).pow(2).sum().item())

    if total_params <= 0:
        raise ValueError("Model has zero parameters.")

    eff_dof = int(edited_params if edited_rank_dof is None else edited_rank_dof)
    edited_pct = 100.0 * edited_params / total_params
    edited_rank_dof_pct = 100.0 * eff_dof / total_params
    return WeightEditReport(
        total_params=total_params,
        edited_params=edited_params,
        edited_pct=edited_pct,
        edited_rank_dof=eff_dof,
        edited_rank_dof_pct=edited_rank_dof_pct,
        within_0p2_pct_budget=(edited_pct < 0.2),
        max_abs_delta=max_abs_delta,
        l2_delta=float(l2_sq**0.5),
        per_tensor_counts=per_tensor_counts,
    )


def assert_disjoint_splits(
    calib_range: tuple[int, int],
    eval_range: tuple[int, int],
    *,
    calib_fens: Sequence[str] | None = None,
    eval_fens: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assert strictly 0.00% overlap between calibration and evaluation splits.

    Checks both index-range disjointness on ``val_shard.bin`` and optional board-FEN
    (piece placement + side to move + castling + ep) set disjointness.
    """
    c_start, c_end = int(calib_range[0]), int(calib_range[1])
    e_start, e_end = int(eval_range[0]), int(eval_range[1])
    if c_start < 0 or c_end <= c_start:
        raise ValueError(f"Invalid calibration range: {calib_range}")
    if e_start < 0 or e_end <= e_start:
        raise ValueError(f"Invalid evaluation range: {eval_range}")

    index_overlap = max(0, min(c_end, e_end) - max(c_start, e_start))
    if index_overlap > 0:
        raise ValueError(
            f"Calibration range [{c_start}, {c_end}) overlaps evaluation range "
            f"[{e_start}, {e_end}) by {index_overlap} positions!"
        )

    fen_overlap = 0
    if calib_fens is not None and eval_fens is not None:

        def _norm_fen(fen: str) -> str:
            parts = fen.strip().split()
            return " ".join(parts[:4]) if len(parts) >= 4 else fen.strip()

        c_set = {_norm_fen(f) for f in calib_fens}
        e_set = {_norm_fen(f) for f in eval_fens}
        fen_overlap = len(c_set & e_set)
        if fen_overlap > 0:
            raise ValueError(
                f"Calibration and evaluation FEN sets overlap on {fen_overlap} positions!"
            )

    return {
        "calib_range": [c_start, c_end],
        "eval_range": [e_start, e_end],
        "index_overlap": index_overlap,
        "fen_overlap": fen_overlap,
        "disjoint_verified": True,
    }


def halt_probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute Ouro geometric halting distribution ``(B, R)`` from pre-sigmoid logits."""
    if logits.ndim != 2 or logits.shape[1] < 1:
        raise ValueError(f"Expected 2D logits (B, R), got shape {tuple(logits.shape)}")
    hazards = torch.sigmoid(logits.float())
    batch_size, n_steps = hazards.shape
    remaining = torch.ones(batch_size, device=hazards.device, dtype=torch.float32)
    probs: list[torch.Tensor] = []
    for r in range(n_steps):
        if r == n_steps - 1:
            probs.append(remaining)
        else:
            p_r = remaining * hazards[:, r]
            probs.append(p_r)
            remaining = remaining * (1.0 - hazards[:, r])
    return torch.stack(probs, dim=1)


def expected_halt_depth(halt_probs: torch.Tensor) -> torch.Tensor:
    """Return per-position expected loop depth ``E[R]`` from ``halt_probs (B, R)``."""
    steps = torch.arange(
        1, halt_probs.shape[1] + 1, device=halt_probs.device, dtype=torch.float32
    ).unsqueeze(0)
    return (halt_probs.float() * steps).sum(dim=-1)


def _solve_bias_shift_for_target_depth(
    base_logits: torch.Tensor,
    temp_scale: float,
    target_mean_depth: float,
    *,
    max_iter: int = 64,
    bracket: tuple[float, float] = (-25.0, 25.0),
) -> float:
    """Solve ``E[R | temp_scale * logits + delta] = target_mean_depth`` by exact 1D bisection.

    ``E[R]`` is strictly monotonically decreasing in ``delta`` (higher logit => higher hazard
    => earlier halting), so bisection converges globally to machine precision with zero gradients.
    """
    n_steps = int(base_logits.shape[1])
    if not (1.0 <= target_mean_depth <= float(n_steps)):
        raise ValueError(f"target_mean_depth must lie in [1.0, {n_steps}], got {target_mean_depth}")

    scaled = base_logits.float() * float(temp_scale)
    lo, hi = float(bracket[0]), float(bracket[1])

    def _mean_depth(delta: float) -> float:
        hp = halt_probs_from_logits(scaled + delta)
        return float(expected_halt_depth(hp).mean().item())

    # Note: higher delta -> lower E[R], so _mean_depth(lo) >= _mean_depth(hi).
    if _mean_depth(lo) <= target_mean_depth:
        return lo
    if _mean_depth(hi) >= target_mean_depth:
        return hi

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        val = _mean_depth(mid)
        if val > target_mean_depth:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@torch.no_grad()
def collect_halt_gate_logits(
    model: nn.Module,
    calib_planes: torch.Tensor,
    *,
    max_loops: int = 16,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract pre-sigmoid halting-gate logits ``(N, max_loops)`` with zero gradients."""
    gate = getattr(model, "halting_gate", None)
    if gate is None:
        raise ValueError("Model does not have a halting_gate module (requires ouro_halt regime).")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    all_logits: list[torch.Tensor] = []

    try:
        for start in range(0, calib_planes.shape[0], max(1, batch_size)):
            xb = calib_planes[start : start + max(1, batch_size)].to(device)
            e = model.forward_prelude(xb)
            h = e
            states: list[torch.Tensor] = []
            for step_idx in range(max_loops):
                h = model.forward_core_step(h, e, loop_idx=step_idx)
                states.append(h)
            stacked = torch.stack(states, dim=1)  # (B, R, 64, d)
            pooled = gate.norm(stacked.float()).mean(dim=-2)
            logits = gate.proj(pooled).squeeze(-1)  # (B, R)
            all_logits.append(logits.cpu())
    finally:
        if was_training:
            model.train()

    return torch.cat(all_logits, dim=0)


@torch.no_grad()
def edit_halt_gate_surgery(
    model: nn.Module,
    calib_planes: torch.Tensor | None = None,
    *,
    calib_logits: torch.Tensor | None = None,
    temp_scale: float = 0.5,
    target_mean_depth: float | None = 8.4,
    bias_shift: float | None = None,
    max_loops: int = 16,
    batch_size: int = 32,
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply closed-form affine bias/temperature surgery to ``halting_gate.proj``.

    Modifies ONLY ``halting_gate.proj.weight`` and ``halting_gate.proj.bias`` (``d_model + 1``
    = 513 params = ``0.00126%`` of ``LoopChess-50M``) via:

    ``w' = temp_scale * w``, ``b' = temp_scale * b + delta``

    where ``delta`` is either supplied explicitly via ``bias_shift`` or solved via exact 1D
    bisection on calibration logits so ``E[R] == target_mean_depth``. If ``temp_scale == 1.0``
    and ``delta == 0.0``, returns a bit-exact copy with ``edited_params == 0``.
    """
    if temp_scale <= 0.0:
        raise ValueError(f"temp_scale must be positive, got {temp_scale}")
    if getattr(model, "halting_gate", None) is None:
        raise ValueError("Model has no halting_gate (requires ouro_halt regime).")

    edited = model if inplace else copy.deepcopy(model)
    baseline_state = snapshot_state_dict(edited)

    if calib_logits is None:
        if calib_planes is None:
            if bias_shift is None:
                raise ValueError(
                    "Provide calib_planes or calib_logits when target_mean_depth is used."
                )
            logits = None
        else:
            logits = collect_halt_gate_logits(
                edited, calib_planes, max_loops=max_loops, batch_size=batch_size
            )
    else:
        logits = calib_logits.detach().float().cpu()

    if bias_shift is not None:
        delta = float(bias_shift)
    else:
        assert logits is not None and target_mean_depth is not None
        delta = _solve_bias_shift_for_target_depth(logits, temp_scale, float(target_mean_depth))

    # Bit-exact identity no-op when temp_scale == 1.0 and delta == 0.0
    if temp_scale != 1.0 or delta != 0.0:
        proj = edited.halting_gate.proj
        proj.weight.mul_(float(temp_scale))
        if proj.bias is not None:
            proj.bias.mul_(float(temp_scale)).add_(float(delta))

    budget = compute_weight_edit_budget(baseline_state, edited)
    info: dict[str, Any] = {
        "temp_scale": float(temp_scale),
        "bias_shift": float(delta),
        "target_mean_depth": float(target_mean_depth) if target_mean_depth is not None else None,
        "budget": budget.to_dict(),
    }

    if logits is not None:
        hp_before = halt_probs_from_logits(logits)
        hp_after = halt_probs_from_logits(logits * float(temp_scale) + float(delta))
        info["calib_before"] = {
            "mean_halt_depth": round(float(expected_halt_depth(hp_before).mean().item()), 6),
            "mass_9_16": (
                round(float(hp_before[:, 8:].sum(dim=-1).mean().item()), 6)
                if hp_before.shape[1] > 8
                else 0.0
            ),
            "mass_12_16": (
                round(float(hp_before[:, 11:].sum(dim=-1).mean().item()), 6)
                if hp_before.shape[1] > 11
                else 0.0
            ),
            "mean_halt_probs": [round(float(v), 5) for v in hp_before.mean(dim=0).tolist()],
        }
        info["calib_after"] = {
            "mean_halt_depth": round(float(expected_halt_depth(hp_after).mean().item()), 6),
            "mass_9_16": (
                round(float(hp_after[:, 8:].sum(dim=-1).mean().item()), 6)
                if hp_after.shape[1] > 8
                else 0.0
            ),
            "mass_12_16": (
                round(float(hp_after[:, 11:].sum(dim=-1).mean().item()), 6)
                if hp_after.shape[1] > 11
                else 0.0
            ),
            "mean_halt_probs": [round(float(v), 5) for v in hp_after.mean(dim=0).tolist()],
        }

    return edited, info


def _build_subspace_from_moments(
    c_early: torch.Tensor,
    c_late: torch.Tensor,
    n_late_tokens: int,
    *,
    rank_k: int,
    mode: str,
    contrast_reg: float,
    early_range: tuple[int, int],
    late_range: tuple[int, int],
    o_early_mean: list[torch.Tensor],
    o_late_mean: list[torch.Tensor],
    f_early_mean: list[torch.Tensor],
    f_late_mean: list[torch.Tensor],
    halt_logits: torch.Tensor | None,
    n_calib: int,
) -> DriftSubspaceResult:
    """Build a ``DriftSubspaceResult`` from pre-accumulated ``C_early`` and ``C_late`` moments."""
    d_model = int(c_late.shape[0])
    eigvals_late, eigvecs_late = torch.linalg.eigh(c_late)
    eigvals_late = eigvals_late.clamp_min(0.0).flip(dims=[0])
    v_svd = eigvecs_late.flip(dims=[1])
    singular_values = torch.sqrt(eigvals_late * float(max(1, n_late_tokens))).float()

    if mode == "svd":
        basis = v_svd[:, :rank_k].float()
    else:
        tr_early = float(torch.trace(c_early).item())
        gamma = max(1e-8, float(contrast_reg) * tr_early / d_model)
        reg_early = c_early + gamma * torch.eye(d_model, dtype=torch.float64)
        l_chol = torch.linalg.cholesky(reg_early)
        l_inv = torch.linalg.inv(l_chol)
        m_sym = l_inv @ c_late @ l_inv.T
        m_sym = 0.5 * (m_sym + m_sym.T)
        _, eigvecs_c = torch.linalg.eigh(m_sym)
        raw_basis = l_inv.T @ eigvecs_c[:, -rank_k:].flip(dims=[1])
        q_orth, _ = torch.linalg.qr(raw_basis)
        basis = q_orth[:, :rank_k].float()

    basis_f64 = basis.double()
    late_total = max(1e-12, float(torch.trace(c_late).item()))
    early_total = max(1e-12, float(torch.trace(c_early).item()))
    late_proj = float(torch.trace(basis_f64.T @ c_late @ basis_f64).item())
    early_proj = float(torch.trace(basis_f64.T @ c_early @ basis_f64).item())
    late_var = late_proj / late_total
    early_var = early_proj / early_total
    ratio = late_var / max(early_var, 1e-12)

    return DriftSubspaceResult(
        basis=basis,
        singular_values=singular_values,
        mode=mode,
        early_range=early_range,
        late_range=late_range,
        late_variance_explained=late_var,
        early_variance_explained=early_var,
        late_to_early_ratio=ratio,
        o_proj_act_early=o_early_mean,
        o_proj_act_late=o_late_mean,
        ffn_act_early=f_early_mean,
        ffn_act_late=f_late_mean,
        halt_logits=halt_logits,
        num_calibration_boards=n_calib,
    )


@torch.no_grad()
def compute_drift_subspaces_pair(
    model: nn.Module,
    calib_planes: torch.Tensor,
    *,
    rank_k: int = 8,
    early_range: tuple[int, int] = (0, 8),
    late_range: tuple[int, int] = (8, 16),
    contrast_reg: float = 0.05,
    batch_size: int = 32,
) -> tuple[DriftSubspaceResult, DriftSubspaceResult]:
    """Compute both ``('svd', 'contrast')`` drift subspaces in a single zero-gradient pass."""
    if rank_k < 1:
        raise ValueError(f"rank_k must be >= 1, got {rank_k}")
    e_start, e_end = early_range
    l_start, l_end = late_range
    if e_start < 0 or e_end <= e_start or l_start < 0 or l_end <= l_start:
        raise ValueError(f"Invalid step ranges: early={early_range}, late={late_range}")

    max_r = max(e_end, l_end)
    n_calib = int(calib_planes.shape[0])
    if n_calib < 1:
        raise ValueError("calib_planes must contain at least 1 board.")

    d_model = int(model.config.d_model)
    n_core = len(model.core_blocks)
    if rank_k > d_model:
        raise ValueError(f"rank_k ({rank_k}) cannot exceed d_model ({d_model})")

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    c_early_sum = torch.zeros((d_model, d_model), dtype=torch.float64)
    c_late_sum = torch.zeros((d_model, d_model), dtype=torch.float64)
    n_early_tokens = 0
    n_late_tokens = 0

    o_act_early = [torch.zeros(d_model, dtype=torch.float64) for _ in range(n_core)]
    o_act_late = [torch.zeros(d_model, dtype=torch.float64) for _ in range(n_core)]
    d_ff = int(model.core_blocks[0].ffn.w_down.in_features) if n_core > 0 else 0
    f_act_early = [torch.zeros(d_ff, dtype=torch.float64) for _ in range(n_core)]
    f_act_late = [torch.zeros(d_ff, dtype=torch.float64) for _ in range(n_core)]
    n_early_steps = 0
    n_late_steps = 0

    has_halt = getattr(model, "halting_gate", None) is not None
    halt_logits_chunks: list[torch.Tensor] = []

    try:
        for start in range(0, n_calib, max(1, batch_size)):
            xb = calib_planes[start : start + max(1, batch_size)].to(device)
            bsz = int(xb.shape[0])
            e = model.forward_prelude(xb)
            h = e
            states_after_core: list[torch.Tensor] = []

            for step_idx in range(max_r):
                h_prev = h
                in_early = e_start <= step_idx < e_end
                in_late = l_start <= step_idx < l_end

                if model.config.loop_regime in {"ouro_halt", "none"}:
                    for bi, blk in enumerate(model.core_blocks):
                        hn1 = blk.norm1(h)
                        bsz_c, slen, dm = h.shape
                        qkv = blk.qkv_proj(hn1).reshape(bsz_c, slen, 3, blk.n_heads, blk.d_head)
                        q, k, v = qkv.unbind(dim=2)
                        q = q.transpose(1, 2)
                        k = k.transpose(1, 2)
                        v = v.transpose(1, 2)
                        if blk.q_norm is not None:
                            q = blk.q_norm(q)
                        if blk.k_norm is not None:
                            k = blk.k_norm(k)
                        bias = blk._compute_bias(hn1)
                        aout, _ = attention_with_bias(
                            q, k, v, bias=bias, dropout_p=0.0, training=False
                        )
                        aout = aout.transpose(1, 2).contiguous().reshape(bsz_c, slen, dm)
                        h = h + blk.o_proj(aout)

                        hn2 = blk.norm2(h)
                        hid = F.silu(blk.ffn.w_gate(hn2)) * blk.ffn.w_up(hn2)
                        h = h + blk.ffn.w_down(hid)

                        if in_early:
                            o_act_early[bi] += aout.abs().sum(dim=(0, 1)).double().cpu()
                            f_act_early[bi] += hid.abs().sum(dim=(0, 1)).double().cpu()
                        if in_late:
                            o_act_late[bi] += aout.abs().sum(dim=(0, 1)).double().cpu()
                            f_act_late[bi] += hid.abs().sum(dim=(0, 1)).double().cpu()
                else:
                    h = model.forward_core_step(h, e, loop_idx=step_idx)

                delta = (h - h_prev).reshape(-1, d_model).double().cpu()
                if in_early:
                    c_early_sum += delta.T @ delta
                    n_early_tokens += int(delta.shape[0])
                    n_early_steps += bsz * int(h.shape[1])
                if in_late:
                    c_late_sum += delta.T @ delta
                    n_late_tokens += int(delta.shape[0])
                    n_late_steps += bsz * int(h.shape[1])
                if has_halt:
                    states_after_core.append(h)

            if has_halt and states_after_core:
                stacked = torch.stack(states_after_core, dim=1)
                pooled = model.halting_gate.norm(stacked.float()).mean(dim=-2)
                halt_logits_chunks.append(model.halting_gate.proj(pooled).squeeze(-1).cpu())
    finally:
        if was_training:
            model.train()

    c_early = c_early_sum / max(1, n_early_tokens)
    c_late = c_late_sum / max(1, n_late_tokens)
    c_early = 0.5 * (c_early + c_early.T)
    c_late = 0.5 * (c_late + c_late.T)

    o_early_mean = [(t / max(1, n_early_steps)).float() for t in o_act_early]
    o_late_mean = [(t / max(1, n_late_steps)).float() for t in o_act_late]
    f_early_mean = [(t / max(1, n_early_steps)).float() for t in f_act_early]
    f_late_mean = [(t / max(1, n_late_steps)).float() for t in f_act_late]
    halt_logits = torch.cat(halt_logits_chunks, dim=0) if halt_logits_chunks else None

    svd_res = _build_subspace_from_moments(
        c_early,
        c_late,
        n_late_tokens,
        rank_k=rank_k,
        mode="svd",
        contrast_reg=contrast_reg,
        early_range=early_range,
        late_range=late_range,
        o_early_mean=o_early_mean,
        o_late_mean=o_late_mean,
        f_early_mean=f_early_mean,
        f_late_mean=f_late_mean,
        halt_logits=halt_logits,
        n_calib=n_calib,
    )
    contrast_res = _build_subspace_from_moments(
        c_early,
        c_late,
        n_late_tokens,
        rank_k=rank_k,
        mode="contrast",
        contrast_reg=contrast_reg,
        early_range=early_range,
        late_range=late_range,
        o_early_mean=o_early_mean,
        o_late_mean=o_late_mean,
        f_early_mean=f_early_mean,
        f_late_mean=f_late_mean,
        halt_logits=halt_logits,
        n_calib=n_calib,
    )
    return svd_res, contrast_res


@torch.no_grad()
def compute_drift_subspace(
    model: nn.Module,
    calib_planes: torch.Tensor,
    *,
    rank_k: int = 4,
    mode: str = "svd",
    early_range: tuple[int, int] = (0, 8),
    late_range: tuple[int, int] = (8, 16),
    contrast_reg: float = 0.05,
    batch_size: int = 32,
) -> DriftSubspaceResult:
    """Extract late-loop residual drift subspace ``V_k`` and column activation stats (zero-grad)."""
    if mode not in {"svd", "contrast"}:
        raise ValueError(f"Unsupported drift subspace mode: {mode!r} (use 'svd' or 'contrast')")
    svd_res, contrast_res = compute_drift_subspaces_pair(
        model,
        calib_planes,
        rank_k=rank_k,
        early_range=early_range,
        late_range=late_range,
        contrast_reg=contrast_reg,
        batch_size=batch_size,
    )
    return svd_res if mode == "svd" else contrast_res


def _resolve_target_blocks(model: nn.Module, target_blocks: Sequence[int] | None) -> list[int]:
    n_core = len(model.core_blocks)
    if target_blocks is None:
        return [n_core - 1]
    resolved: list[int] = []
    for idx in target_blocks:
        b = int(idx)
        if b < 0:
            b = n_core + b
        if not (0 <= b < n_core):
            raise ValueError(f"Invalid core block index {idx} for n_core={n_core}")
        if b not in resolved:
            resolved.append(b)
    return resolved


@torch.no_grad()
def apply_sparse_channel_drift_surgery(
    model: nn.Module,
    drift_result: DriftSubspaceResult,
    *,
    num_channels: int = 150,
    damping_lambda: float = 1.0,
    rank_k: int | None = None,
    target_blocks: Sequence[int] | None = None,
    target_sublayers: Sequence[str] = ("o_proj", "ffn"),
    ranking_mode: str = "late_contrib",
    edit_mode: str = "project",
    max_edit_pct: float | None = 0.2,
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply strict ``< 0.2%`` zero-gradient sparse-channel neuron surgery.

    Scores candidate output projection columns ``W[:, j]`` across ``target_blocks`` and
    ``target_sublayers`` using zero-gradient calibration activations and alignment with the
    drift subspace ``V_k``, then damps ONLY the top ``num_channels`` columns (exactly
    ``num_channels * d_model`` scalar weight entries).

    Args:
        model: ``LoopChessTransformer`` instance.
        drift_result: Output of :func:`compute_drift_subspace` on disjoint calibration boards.
        num_channels: Number of output columns ``m`` to edit.
        damping_lambda: Damping strength ``lambda in [0, 1]`` (``0.0`` is a bit-exact no-op).
        rank_k: Optional truncation of ``drift_result.basis`` columns.
        target_blocks: Core block indices to consider (default: all core blocks).
        target_sublayers: Subset of ``("o_proj", "ffn")``.
        ranking_mode: ``"late_contrib"`` (``|a_late[j]| * ||V_k^T W[:, j]||``) or
            ``"selectivity"`` (late drift contribution divided by early orthogonal contribution).
        edit_mode: ``"project"`` (``(I - lambda V_k V_k^T) W[:, j]``) or ``"scale"``
            (``(1 - lambda) W[:, j]``).
        max_edit_pct: If not None, raises ``ValueError`` if modified scalar % >= ``max_edit_pct``.
        inplace: Edit ``model`` in place if True; otherwise deep-copy first.
    """
    if num_channels < 0:
        raise ValueError(f"num_channels must be >= 0, got {num_channels}")
    if not (0.0 <= damping_lambda <= 1.0):
        raise ValueError(f"damping_lambda must lie in [0, 1], got {damping_lambda}")
    if ranking_mode not in {"late_contrib", "selectivity"}:
        raise ValueError(f"Unsupported ranking_mode: {ranking_mode!r}")
    if edit_mode not in {"project", "scale"}:
        raise ValueError(f"Unsupported edit_mode: {edit_mode!r}")
    for sub in target_sublayers:
        if sub not in {"o_proj", "ffn"}:
            raise ValueError(f"Unsupported sublayer: {sub!r}")

    edited = model if inplace else copy.deepcopy(model)
    baseline_state = snapshot_state_dict(edited)

    blocks = (
        list(range(len(edited.core_blocks)))
        if target_blocks is None
        else _resolve_target_blocks(edited, target_blocks)
    )
    k_use = int(drift_result.basis.shape[1] if rank_k is None else rank_k)
    if k_use < 1 or k_use > int(drift_result.basis.shape[1]):
        raise ValueError(
            f"Invalid rank_k={k_use} for basis with {drift_result.basis.shape[1]} cols"
        )

    device = next(edited.parameters()).device
    v_k = drift_result.basis[:, :k_use].to(device=device, dtype=torch.float32)
    d_model = int(v_k.shape[0])

    # Score candidate columns strictly from zero-gradient calibration stats + static weights
    candidates: list[tuple[float, int, str, int]] = []
    for bi in blocks:
        blk = edited.core_blocks[bi]
        if "o_proj" in target_sublayers:
            w_o = blk.o_proj.weight.detach().float()
            proj_o = (v_k.T @ w_o).norm(dim=0)
            a_late = drift_result.o_proj_act_late[bi].to(device)
            if ranking_mode == "late_contrib":
                scores = a_late * proj_o
            else:
                perp_o = (w_o - v_k @ (v_k.T @ w_o)).norm(dim=0)
                a_early = drift_result.o_proj_act_early[bi].to(device)
                scores = (a_late * proj_o) / (a_early * perp_o + 1e-4)
            for j in range(w_o.shape[1]):
                candidates.append((float(scores[j].item()), bi, "o_proj", j))
        if "ffn" in target_sublayers:
            w_f = blk.ffn.w_down.weight.detach().float()
            proj_f = (v_k.T @ w_f).norm(dim=0)
            a_late = drift_result.ffn_act_late[bi].to(device)
            if ranking_mode == "late_contrib":
                scores = a_late * proj_f
            else:
                perp_f = (w_f - v_k @ (v_k.T @ w_f)).norm(dim=0)
                a_early = drift_result.ffn_act_early[bi].to(device)
                scores = (a_late * proj_f) / (a_early * perp_f + 1e-4)
            for j in range(w_f.shape[1]):
                candidates.append((float(scores[j].item()), bi, "ffn", j))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[: min(num_channels, len(candidates))]

    if damping_lambda > 0.0 and selected:
        proj_mat = torch.eye(d_model, device=device, dtype=torch.float32) - float(
            damping_lambda
        ) * (v_k @ v_k.T)
        for _, bi, sub, col_idx in selected:
            param = (
                edited.core_blocks[bi].o_proj.weight
                if sub == "o_proj"
                else edited.core_blocks[bi].ffn.w_down.weight
            )
            if edit_mode == "project":
                new_col = proj_mat @ param[:, col_idx].float()
                param[:, col_idx].copy_(new_col.to(param.dtype))
            else:
                param[:, col_idx].mul_(1.0 - float(damping_lambda))

    budget = compute_weight_edit_budget(baseline_state, edited)
    if max_edit_pct is not None and budget.edited_pct >= float(max_edit_pct):
        raise ValueError(
            f"Sparse-channel edit exceeded max_edit_pct={max_edit_pct}%: "
            f"{budget.edited_params}/{budget.total_params} ({budget.edited_pct:.4f}%)"
        )

    by_block_sub: dict[str, int] = {}
    for _, bi, sub, _ in selected:
        key = f"core_blocks.{bi}.{sub}"
        by_block_sub[key] = by_block_sub.get(key, 0) + 1

    return edited, {
        "operator": "sparse_channel_drift_surgery",
        "num_channels_requested": int(num_channels),
        "num_channels_edited": len(selected) if damping_lambda > 0.0 else 0,
        "damping_lambda": float(damping_lambda),
        "rank_k": k_use,
        "ranking_mode": ranking_mode,
        "edit_mode": edit_mode,
        "target_blocks": blocks,
        "target_sublayers": list(target_sublayers),
        "selected_channel_distribution": by_block_sub,
        "budget": budget.to_dict(),
    }


@torch.no_grad()
def apply_drift_projection_edit(
    model: nn.Module,
    drift_basis: torch.Tensor,
    *,
    damping_lambda: float = 0.5,
    rank_k: int | None = None,
    target_blocks: Sequence[int] | None = None,
    target_sublayers: Sequence[str] = ("ffn",),
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply low-rank SVD projection damping ``W <- (I - lambda V_k V_k^T) W`` (ablation).

    Explicitly reports BOTH low-rank degrees of freedom (``k * d_model``) and exact modified
    scalar weight entries in the target projection matrices. ``damping_lambda == 0.0`` is a
    bit-exact identity no-op.
    """
    if not (0.0 <= damping_lambda <= 1.0):
        raise ValueError(f"damping_lambda must lie in [0, 1], got {damping_lambda}")
    if drift_basis.ndim != 2:
        raise ValueError(f"drift_basis must be 2D (d_model, k), got {tuple(drift_basis.shape)}")
    for sub in target_sublayers:
        if sub not in {"o_proj", "ffn"}:
            raise ValueError(f"Unsupported sublayer: {sub!r}")

    edited = model if inplace else copy.deepcopy(model)
    baseline_state = snapshot_state_dict(edited)
    blocks = _resolve_target_blocks(edited, target_blocks)

    k_use = int(drift_basis.shape[1] if rank_k is None else rank_k)
    if k_use < 1 or k_use > int(drift_basis.shape[1]):
        raise ValueError(f"Invalid rank_k={k_use} for drift_basis shape {tuple(drift_basis.shape)}")

    device = next(edited.parameters()).device
    v_k = drift_basis[:, :k_use].to(device=device, dtype=torch.float32)
    d_model = int(v_k.shape[0])
    if d_model != int(edited.config.d_model):
        raise ValueError(f"drift_basis dim ({d_model}) != model d_model ({edited.config.d_model})")

    if damping_lambda > 0.0:
        proj_mat = torch.eye(d_model, device=device, dtype=torch.float32) - float(
            damping_lambda
        ) * (v_k @ v_k.T)
        for bi in blocks:
            blk = edited.core_blocks[bi]
            if "o_proj" in target_sublayers:
                w = blk.o_proj.weight
                w.copy_((proj_mat @ w.float()).to(w.dtype))
            if "ffn" in target_sublayers:
                w = blk.ffn.w_down.weight
                w.copy_((proj_mat @ w.float()).to(w.dtype))

    rank_dof = (k_use * d_model) if damping_lambda > 0.0 else 0
    budget = compute_weight_edit_budget(baseline_state, edited, edited_rank_dof=rank_dof)
    return edited, {
        "operator": "low_rank_drift_projection",
        "damping_lambda": float(damping_lambda),
        "rank_k": k_use,
        "target_blocks": blocks,
        "target_sublayers": list(target_sublayers),
        "budget": budget.to_dict(),
    }


@torch.no_grad()
def apply_core_norm_damping(
    model: nn.Module,
    *,
    damping_lambda: float = 0.1,
    drift_basis: torch.Tensor | None = None,
    target_blocks: Sequence[int] | None = None,
    target_norms: Sequence[str] = ("norm2",),
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply ultra-sparse RMSNorm surgical damping on ``core_blocks[*].{norm1, norm2}.weight``.

    Modifies only 1D RMSNorm gain vectors (``512`` params per norm layer -> ``0.0075%`` for
    all 6 ``norm2`` layers, or ``0.0150%`` for both ``norm1`` and ``norm2``).
    - When ``drift_basis`` is None, multiplies targeted norm weights uniformly by ``1 - lambda``.
    - When ``drift_basis`` is supplied, computes normalized diagonal drift energy
      ``d_i = diag(V_k V_k^T)_i / max_j diag(V_k V_k^T)_j`` and damps each coordinate by
      ``1 - lambda * d_i`` (bit-exact identity at ``damping_lambda == 0.0``).
    """
    if not (0.0 <= damping_lambda < 1.0):
        raise ValueError(f"damping_lambda must lie in [0, 1), got {damping_lambda}")
    for nm in target_norms:
        if nm not in {"norm1", "norm2"}:
            raise ValueError(f"Unsupported norm name: {nm!r}")

    edited = model if inplace else copy.deepcopy(model)
    baseline_state = snapshot_state_dict(edited)
    blocks = (
        list(range(len(edited.core_blocks)))
        if target_blocks is None
        else _resolve_target_blocks(edited, target_blocks)
    )
    device = next(edited.parameters()).device
    d_model = int(edited.config.d_model)

    if damping_lambda > 0.0:
        if drift_basis is not None:
            v_k = drift_basis.to(device=device, dtype=torch.float32)
            diag_energy = (v_k * v_k).sum(dim=1)
            diag_norm = diag_energy / diag_energy.max().clamp_min(1e-12)
            scale_vec = 1.0 - float(damping_lambda) * diag_norm
        else:
            scale_vec = torch.full(
                (d_model,), 1.0 - float(damping_lambda), device=device, dtype=torch.float32
            )

        for bi in blocks:
            blk = edited.core_blocks[bi]
            for nm in target_norms:
                w = getattr(blk, nm).weight
                w.copy_((w.float() * scale_vec).to(w.dtype))

    budget = compute_weight_edit_budget(baseline_state, edited)
    return edited, {
        "operator": "core_norm_damping",
        "damping_lambda": float(damping_lambda),
        "drift_weighted": drift_basis is not None,
        "target_blocks": blocks,
        "target_norms": list(target_norms),
        "budget": budget.to_dict(),
    }


@torch.no_grad()
def evaluate_loop_sweep_tensors(
    model: nn.Module,
    planes: torch.Tensor,
    target_moves: torch.Tensor,
    *,
    loops: Sequence[int] = (1, 2, 4, 8, 12, 16, 32, 64),
    batch_size: int = 32,
    halt_horizon: int = 16,
    dynamics_horizon: int = 32,
    legal_masks: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Single-pass multi-loop evaluation returning accuracy, CE loss, Ouro halting, and drift stats.

    Evaluates all requested ``loops`` in ONE ``max(loops)`` core trajectory per batch,
    computing policy top-1, top-5, CE loss, Ouro ``E[R]`` & ``halt_probs[1..halt_horizon]``,
    and residual-state ``||Delta h_r||`` & ``norm_growth_ratio`` over ``r = 1..dynamics_horizon``.
    When ``legal_masks`` (boolean ``(N, vocab)``) is supplied, illegal moves are masked to
    ``-1e9`` prior to top-k and CE calculation (matching ``eval_benchmark_200.jsonl`` E7 protocol).
    """
    sorted_loops = sorted(set(int(r) for r in loops))
    if not sorted_loops or sorted_loops[0] < 1:
        raise ValueError(f"Invalid loops: {loops!r}")
    max_r = sorted_loops[-1]
    loop_set = set(sorted_loops)

    n_eval = int(planes.shape[0])
    if n_eval < 1 or int(target_moves.shape[0]) != n_eval:
        raise ValueError(
            f"Mismatched planes ({planes.shape[0]}) and target_moves ({target_moves.shape[0]})"
        )
    if legal_masks is not None and int(legal_masks.shape[0]) != n_eval:
        raise ValueError(f"Mismatched legal_masks ({legal_masks.shape[0]}) and planes ({n_eval})")

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    has_halt = getattr(model, "halting_gate", None) is not None
    halt_r = min(max_r, int(halt_horizon))
    dyn_r = min(max_r, int(dynamics_horizon))

    stats: dict[int, dict[str, float]] = {
        r: {"top1": 0.0, "top5": 0.0, "ce_sum": 0.0} for r in sorted_loops
    }
    halt_depth_sum = 0.0
    halt_prob_sum = np.zeros(halt_r, dtype=np.float64)
    halt_mass_9_16_sum = 0.0
    halt_mass_12_16_sum = 0.0

    step_delta_sum = np.zeros(dyn_r, dtype=np.float64)
    state_norm_sum = np.zeros(dyn_r + 1, dtype=np.float64)
    ngr_sum = 0.0

    try:
        for start in range(0, n_eval, max(1, batch_size)):
            end = min(n_eval, start + max(1, batch_size))
            xb = planes[start:end].to(device)
            tb = target_moves[start:end].to(device, dtype=torch.long)
            lmask_b = (
                legal_masks[start:end].to(device, dtype=torch.bool)
                if legal_masks is not None
                else None
            )

            e = model.forward_prelude(xb)
            h = e
            batch_norms: list[torch.Tensor] = [h.flatten(1).norm(dim=-1).float()]
            batch_deltas: list[torch.Tensor] = []
            halt_states: list[torch.Tensor] = []

            for step_idx in range(max_r):
                h_prev = h
                h = model.forward_core_step(h, e, loop_idx=step_idx)
                r_num = step_idx + 1

                if r_num <= dyn_r:
                    batch_norms.append(h.flatten(1).norm(dim=-1).float())
                    batch_deltas.append((h - h_prev).flatten(1).norm(dim=-1).float())
                if has_halt and r_num <= halt_r:
                    halt_states.append(h)

                if r_num in loop_set:
                    out = model.forward_coda(h)
                    logits = out["policy_logits"].float()
                    if lmask_b is not None:
                        logits = logits.masked_fill(~lmask_b, -1e9)
                    ce = F.cross_entropy(logits, tb, reduction="sum")
                    k_max = min(5, logits.shape[-1])
                    topk = logits.topk(k=k_max, dim=-1).indices
                    st = stats[r_num]
                    st["top1"] += float((topk[:, 0] == tb).sum().item())
                    st["top5"] += float((topk == tb.unsqueeze(1)).any(dim=-1).sum().item())
                    st["ce_sum"] += float(ce.item())

            norms_t = torch.stack(batch_norms, dim=1)  # (B, dyn_r + 1)
            deltas_t = torch.stack(batch_deltas, dim=1)  # (B, dyn_r)
            ref_norm = norms_t[:, 1].clamp_min(1e-8)
            ngr_batch = norms_t.max(dim=-1).values / ref_norm
            ngr_sum += float(ngr_batch.sum().item())
            state_norm_sum += norms_t.sum(dim=0).cpu().numpy()
            step_delta_sum += deltas_t.sum(dim=0).cpu().numpy()

            if has_halt and halt_states:
                stacked = torch.stack(halt_states, dim=1)
                hp, _ = model.halting_gate(stacked)
                hp_f = hp.float()
                exp_r = expected_halt_depth(hp_f)
                halt_depth_sum += float(exp_r.sum().item())
                halt_prob_sum += hp_f.sum(dim=0).cpu().numpy()
                if halt_r > 8:
                    halt_mass_9_16_sum += float(hp_f[:, 8:].sum(dim=-1).sum().item())
                if halt_r > 11:
                    halt_mass_12_16_sum += float(hp_f[:, 11:].sum(dim=-1).sum().item())
    finally:
        if was_training:
            model.train()

    results_by_loop: dict[str, dict[str, Any]] = {}
    for r_num in sorted_loops:
        st = stats[r_num]
        results_by_loop[str(r_num)] = {
            "num_loops": int(r_num),
            "num_positions": n_eval,
            "top1_acc": round(st["top1"] / n_eval, 6),
            "top5_acc": round(st["top5"] / n_eval, 6),
            "policy_ce": round(st["ce_sum"] / n_eval, 6),
        }

    mean_deltas = (step_delta_sum / n_eval).tolist()
    mean_norms = (state_norm_sum / n_eval).tolist()
    late_delta_slice = mean_deltas[8:] if len(mean_deltas) > 8 else mean_deltas
    dynamics = {
        "dynamics_horizon": dyn_r,
        "norm_growth_ratio": round(ngr_sum / n_eval, 6),
        "mean_late_step_delta": round(float(np.mean(late_delta_slice)), 4),
        "final_step_delta": round(float(mean_deltas[-1]), 4),
        "mean_step_deltas": [round(float(v), 3) for v in mean_deltas],
        "mean_state_norms": [round(float(v), 3) for v in mean_norms],
    }

    halting: dict[str, Any] | None = None
    if has_halt:
        halting = {
            "halt_horizon": halt_r,
            "mean_halt_depth": round(halt_depth_sum / n_eval, 6),
            "mass_9_16": round(halt_mass_9_16_sum / n_eval, 6),
            "mass_12_16": round(halt_mass_12_16_sum / n_eval, 6),
            "mean_halt_probs": [round(float(v / n_eval), 5) for v in halt_prob_sum],
        }

    return {
        "num_positions": n_eval,
        "evaluated_loops": sorted_loops,
        "results_by_loop": results_by_loop,
        "halting": halting,
        "dynamics": dynamics,
    }
