"""Frontier mechanistic interpretability diagnostics for looped chess transformers.

Implements pure-PyTorch/NumPy (zero SciPy dependency) diagnostics for Track A-Loop:
1. INTERP #5-v2: Cyclic fixed-point detection, trajectory step deltas, and
   quiet-vs-sharp settling-time hypothesis tests (Blayney et al., 2026).
2. INTERP #7a-v2: Sylvester oscillatory bottleneck & quotient early-halting
   analysis (Park & Rusch, 2026).
3. INTERP #7b-v2: Loop-by-loop logit lens, entropy/KL convergence, and
   early-completion / tactical-reversal diagnostics (Kohli et al., 2026).
4. INTERP #7c-v2: Per-square Mixture-of-Recursions (MoR) halting heatmaps vs.
   tactical PV squares via exact AUROC and top-k IoU (Bae et al., 2025).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Pure-NumPy/Math statistical primitives (no scipy dependency)
# ---------------------------------------------------------------------------


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(
    x: Sequence[float] | np.ndarray | torch.Tensor,
    y: Sequence[float] | np.ndarray | torch.Tensor,
) -> tuple[float, float]:
    """Compute exact Spearman rank correlation and two-sided normal-approx p-value.

    Returns ``(rho, p_value)``. For constant arrays or ``n < 3``, returns
    ``(0.0, 1.0)``.
    """
    x_arr = np.asarray(
        x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x, dtype=np.float64
    ).ravel()
    y_arr = np.asarray(
        y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y, dtype=np.float64
    ).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(f"x and y must have identical lengths, got {x_arr.size} vs {y_arr.size}")
    n = x_arr.size
    if n < 3:
        return 0.0, 1.0

    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c * rx_c) * np.sum(ry_c * ry_c)))
    if denom <= 1e-15:
        return 0.0, 1.0

    rho = float(np.clip(np.sum(rx_c * ry_c) / denom, -1.0, 1.0))
    if abs(rho) >= 1.0 - 1e-15:
        return rho, 0.0

    # Fisher-z / asymptotic normal approximation for p-value without scipy.
    z = 0.5 * math.log((1.0 + rho) / (1.0 - rho)) * math.sqrt(max(n - 3, 1))
    p_value = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return rho, min(max(p_value, 0.0), 1.0)


def mann_whitney_u(
    x: Sequence[float] | np.ndarray | torch.Tensor,
    y: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    alternative: str = "two-sided",
) -> tuple[float, float]:
    """Compute exact Mann-Whitney U statistic and tie-corrected p-value.

    Args:
        x: First sample (e.g., sharp-position settling times).
        y: Second sample (e.g., quiet-position settling times).
        alternative: ``"two-sided"``, ``"greater"`` (x > y), or ``"less"`` (x < y).

    Returns:
        ``(u_stat, p_value)`` where ``u_stat`` is the Mann-Whitney U for ``x``.
    """
    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError(f"Unsupported alternative: {alternative!r}")

    x_arr = np.asarray(
        x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x, dtype=np.float64
    ).ravel()
    y_arr = np.asarray(
        y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else y, dtype=np.float64
    ).ravel()
    n1, n2 = x_arr.size, y_arr.size
    if n1 == 0 or n2 == 0:
        raise ValueError("Both x and y must be non-empty for Mann-Whitney U test.")

    combined = np.concatenate([x_arr, y_arr])
    ranks = _average_ranks(combined)
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2.0

    # Tie-corrected variance of U under H0.
    n = n1 + n2
    _, tie_counts = np.unique(combined, return_counts=True)
    tie_term = float(np.sum(tie_counts * (tie_counts * tie_counts - 1.0)))
    denom = float(n * (n - 1))
    tie_corr = 1.0 - tie_term / (denom * (n + 1.0)) if denom > 0 else 1.0
    mu = 0.5 * n1 * n2
    var_u = (n1 * n2 * (n + 1.0) / 12.0) * max(tie_corr, 0.0)
    if var_u <= 1e-15:
        return float(u1), 1.0

    sigma = math.sqrt(var_u)
    if alternative == "two-sided":
        z = (abs(u1 - mu) - 0.5) / sigma
        z = max(z, 0.0)
        p_val = math.erfc(z / math.sqrt(2.0))
    elif alternative == "greater":
        z = (u1 - mu - 0.5) / sigma
        p_val = 0.5 * math.erfc(z / math.sqrt(2.0))
    else:
        z = (mu - u1 - 0.5) / sigma
        p_val = 0.5 * math.erfc(z / math.sqrt(2.0))
    return float(u1), float(min(max(p_val, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Internal state normalization helper
# ---------------------------------------------------------------------------


def _stack_states(states: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Normalize trajectory states into float32 tensor of shape ``(T, B, S, D)``.

    Accepts:
    - Sequence of ``T`` tensors of shape ``(B, S, D)``, ``(S, D)``, or ``(B, D)``.
    - Pre-stacked tensor of shape ``(T, B, S, D)`` or ``(T, S, D)``.
    """
    if isinstance(states, torch.Tensor):
        stacked = states.detach().float()
    else:
        if len(states) < 2:
            raise ValueError("Trajectory must contain at least 2 states (T >= 2).")
        stacked = torch.stack([s.detach().float() for s in states], dim=0)

    if stacked.ndim == 2:
        # (T, D) -> (T, 1, 1, D)
        stacked = stacked.unsqueeze(1).unsqueeze(2)
    elif stacked.ndim == 3:
        # (T, S, D) -> (T, 1, S, D)
        stacked = stacked.unsqueeze(1)
    elif stacked.ndim != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D stacked states, got shape {tuple(stacked.shape)}")

    if stacked.shape[0] < 2:
        raise ValueError("Trajectory must contain at least 2 states (T >= 2).")
    return stacked


# ---------------------------------------------------------------------------
# INTERP #5-v2: Cyclic Fixed Points & Settling-Time Analysis
# ---------------------------------------------------------------------------


def compute_step_deltas(
    states: Sequence[torch.Tensor] | torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute trajectory step norms ``||h^{(r+1)} - h^{(r)}||_2`` (INTERP #5-v2).

    Args:
        states: Sequence of ``R + 1`` hidden states ``[h^{(0)}, ..., h^{(R)}]``
            (each ``(B, 64, D)`` or ``(64, D)``) or stacked tensor.
        eps: Numerical floor for relative delta normalization.

    Returns:
        Dictionary with:
        - ``global_deltas``: ``(B, R)`` L2 norm over ``(S, D)`` per loop step.
        - ``per_square_deltas``: ``(B, R, S)`` per-square L2 norm over ``D``.
        - ``relative_deltas``: ``(B, R)`` step delta normalized by ``||h^{(r)}||_2``.
        - ``state_norms``: ``(B, R + 1)`` L2 norm of each state ``h^{(r)}``.
        - ``norm_growth_ratio``: ``(B,)`` ``max_r ||h^{(r)}||_2 / ||h^{(1)}||_2``
          (Gate K6 stability metric).
    """
    h = _stack_states(states)  # (T, B, S, D), T = R + 1
    diffs = h[1:] - h[:-1]  # (R, B, S, D)

    per_square_deltas = diffs.norm(dim=-1).permute(1, 0, 2).contiguous()  # (B, R, S)
    global_deltas = diffs.flatten(2).norm(dim=-1).transpose(0, 1).contiguous()  # (B, R)
    state_norms = h.flatten(2).norm(dim=-1).transpose(0, 1).contiguous()  # (B, R + 1)
    relative_deltas = global_deltas / (state_norms[:, :-1] + eps)

    ref_norm = state_norms[:, 1] if state_norms.shape[1] > 1 else state_norms[:, 0]
    norm_growth_ratio = state_norms.max(dim=-1).values / (ref_norm + eps)

    return {
        "global_deltas": global_deltas,
        "per_square_deltas": per_square_deltas,
        "relative_deltas": relative_deltas,
        "state_norms": state_norms,
        "norm_growth_ratio": norm_growth_ratio,
    }


def detect_cyclic_fixed_points(
    states: Sequence[torch.Tensor] | torch.Tensor,
    *,
    periods: tuple[int, ...] = (1, 2, 4),
    tol: float = 1e-2,
) -> dict[str, Any]:
    """Detect fixed points and period-k limit cycles ``X' = S^k(X')`` (INTERP #5-v2).

    Evaluates ``E_k(r) = ||h^{(r+k)} - h^{(r)}||_2`` for each period ``k`` in
    ``periods`` and identifies the minimal-error period ``best_period``.

    Args:
        states: Sequence of ``R + 1`` trajectory states or stacked tensor.
        periods: Candidate cycle periods ``k`` to test.
        tol: Convergence threshold ``epsilon`` for settling-loop detection.

    Returns:
        Dictionary with ``period_errors``, ``final_errors``, ``settling_loops``,
        ``best_period``, ``best_final_error``, ``is_converged``, and ``tol``.
    """
    h = _stack_states(states)  # (T, B, S, D)
    total_states, batch_size = h.shape[0], h.shape[1]
    flat = h.flatten(2)  # (T, B, S*D)

    period_errors: dict[int, torch.Tensor] = {}
    final_errors: dict[int, float] = {}
    settling_loops: dict[int, torch.Tensor] = {}

    valid_periods = [k for k in periods if 1 <= k < total_states]
    if not valid_periods:
        raise ValueError(
            f"No valid periods in {periods} for trajectory with {total_states} states."
        )

    for k in valid_periods:
        err = (flat[k:] - flat[:-k]).norm(dim=-1).transpose(0, 1).contiguous()  # (B, T - k)
        period_errors[k] = err
        final_errors[k] = float(err[:, -1].mean().item())

        # Earliest r where E_k(r) < tol; defaults to T - k if never settled.
        settled = torch.full((batch_size,), err.shape[1], dtype=torch.long)
        below = err < tol
        for b in range(batch_size):
            hits = torch.nonzero(below[b], as_tuple=False)
            if hits.numel() > 0:
                settled[b] = int(hits[0].item())
        settling_loops[k] = settled

    best_period = min(valid_periods, key=lambda k: (final_errors[k], k))
    best_final_error = final_errors[best_period]

    return {
        "period_errors": period_errors,
        "final_errors": final_errors,
        "settling_loops": settling_loops,
        "best_period": best_period,
        "best_final_error": best_final_error,
        "is_converged": bool(best_final_error < tol),
        "tol": float(tol),
    }


def _extract_settling_times(deltas: torch.Tensor | np.ndarray, tol: float) -> np.ndarray:
    """Return 1-indexed first loop where delta < tol (or R + 1 if unsettled)."""
    arr = np.asarray(
        deltas.detach().cpu().numpy() if isinstance(deltas, torch.Tensor) else deltas,
        dtype=np.float64,
    )
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D delta array (N, R), got shape {arr.shape}")

    n_pos, n_loops = arr.shape
    taus = np.full(n_pos, float(n_loops + 1), dtype=np.float64)
    for i in range(n_pos):
        hits = np.flatnonzero(arr[i] < tol)
        if hits.size > 0:
            taus[i] = float(hits[0] + 1)
    return taus


def compare_quiet_vs_sharp_settling(
    quiet_deltas: torch.Tensor | np.ndarray,
    sharp_deltas: torch.Tensor | np.ndarray,
    *,
    tol: float = 1e-2,
) -> dict[str, Any]:
    """Compare settling times between quiet positional and sharp tactical boards.

    Uses exact pure-NumPy Mann-Whitney U (one-sided ``sharp > quiet`` and
    two-sided) and Spearman rank correlation between sharpness label and
    settling time ``tau_eps``.
    """
    quiet_taus = _extract_settling_times(quiet_deltas, tol)
    sharp_taus = _extract_settling_times(sharp_deltas, tol)

    u_stat, p_greater = mann_whitney_u(sharp_taus, quiet_taus, alternative="greater")
    _, p_two_sided = mann_whitney_u(sharp_taus, quiet_taus, alternative="two-sided")

    labels = np.concatenate(
        [np.zeros(quiet_taus.size, dtype=np.float64), np.ones(sharp_taus.size, dtype=np.float64)]
    )
    all_taus = np.concatenate([quiet_taus, sharp_taus])
    rho, spearman_p = spearman_rank_correlation(labels, all_taus)

    quiet_mean = float(np.mean(quiet_taus))
    sharp_mean = float(np.mean(sharp_taus))
    return {
        "quiet_mean_settling": quiet_mean,
        "sharp_mean_settling": sharp_mean,
        "settling_gap": sharp_mean - quiet_mean,
        "mann_whitney_u": u_stat,
        "p_value": p_greater,
        "p_value_two_sided": p_two_sided,
        "spearman_rho": rho,
        "spearman_p_value": spearman_p,
        "quiet_settling_loops": quiet_taus,
        "sharp_settling_loops": sharp_taus,
        "tol": float(tol),
    }


# ---------------------------------------------------------------------------
# INTERP #7a-v2: Sylvester Oscillatory Bottleneck & Quotient Early Halting
# ---------------------------------------------------------------------------


def analyze_sylvester_oscillation(
    states: Sequence[torch.Tensor] | torch.Tensor,
    *,
    loop_outputs: Sequence[dict[str, torch.Tensor]] | None = None,
    tol: float = 1e-2,
) -> dict[str, Any]:
    """Quantify Sylvester oscillatory residual modes vs. quotient-space settling.

    Separates non-DC oscillatory spectral energy and alternating odd-even
    period-2 energy in ``delta_h^{(r)} = h^{(r+1)} - h^{(r)}`` from quotient-space
    solution stabilization (Park & Rusch, 2026).

    Args:
        states: Sequence of ``R + 1`` trajectory states or stacked tensor.
        loop_outputs: Optional per-loop output dicts (with ``policy_logits`` and
            optional ``wdl_logits``) to measure exact quotient completion loop
            ``r_quot``; when omitted, estimates ``r_quot`` from the dominant
            monotonic subspace projection.
        tol: Raw norm settling threshold ``epsilon``.

    Returns:
        Dictionary with ``oscillation_ratio``, ``period2_energy_ratio``,
        ``mean_consecutive_delta_cosine``, ``raw_settling_loop``,
        ``quotient_completion_loop``, ``raw_minus_quotient_gap``, and
        ``step_deltas``.
    """
    h = _stack_states(states)  # (T, B, S, D), T = R + 1
    diffs = (h[1:] - h[:-1]).flatten(2)  # (R, B, S*D)
    n_steps, batch_size, _ = diffs.shape

    step_deltas = diffs.norm(dim=-1).transpose(0, 1).contiguous()  # (B, R)

    # Real FFT along loop axis: DC bin (k=0) vs oscillatory non-DC bins (k>=1).
    fft_coeffs = torch.fft.rfft(diffs, dim=0)  # (F, B, S*D)
    power = (fft_coeffs.real.pow(2) + fft_coeffs.imag.pow(2)).sum(dim=-1)  # (F, B)
    total_energy = power.sum(dim=0).clamp(min=1e-12)  # (B,)
    if power.shape[0] > 1:
        osc_energy = power[1:].sum(dim=0)
        oscillation_ratio = float((osc_energy / total_energy).mean().item())
    else:
        oscillation_ratio = 0.0

    # Odd-even period-2 alternating energy: project deltas onto (-1)^r basis.
    alt_signs = torch.tensor(
        [1.0 if r % 2 == 0 else -1.0 for r in range(n_steps)],
        dtype=diffs.dtype,
        device=diffs.device,
    ).view(n_steps, 1, 1)
    alt_proj = (diffs * alt_signs).sum(dim=0) / math.sqrt(n_steps)  # (B, S*D)
    alt_energy = alt_proj.pow(2).sum(dim=-1)  # (B,)
    raw_energy = diffs.pow(2).sum(dim=(0, 2)).clamp(min=1e-12)  # (B,)
    period2_energy_ratio = float((alt_energy / raw_energy).mean().item())

    # Consecutive delta cosine similarity (negative => sign-flipping oscillation).
    if n_steps >= 2:
        cos = F.cosine_similarity(diffs[:-1], diffs[1:], dim=-1)  # (R - 1, B)
        mean_consec_cos = float(cos.mean().item())
    else:
        mean_consec_cos = 0.0

    # Raw norm settling loop r_raw (1-indexed, or R if never < tol).
    raw_loops = _extract_settling_times(step_deltas, tol)
    raw_settling_loop = float(np.mean(np.minimum(raw_loops, float(n_steps))))

    # Quotient completion loop r_quot.
    if loop_outputs is not None and len(loop_outputs) > 0:
        lens = loop_logit_lens(loop_outputs)
        quotient_completion_loop = float(lens["mean_r_complete"])
    else:
        # Estimate quotient mode via projection onto final displacement direction (h_R - h_0).
        flat_h = h.flatten(2)  # (T, B, S*D)
        disp = flat_h[-1] - flat_h[0]  # (B, S*D)
        disp_norm = disp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        unit_dir = disp / disp_norm  # (B, S*D)
        proj = ((flat_h - flat_h[0].unsqueeze(0)) * unit_dir.unsqueeze(0)).sum(dim=-1)  # (T, B)
        quot_deltas = (proj[1:] - proj[:-1]).abs().transpose(0, 1)  # (B, R)
        quot_loops = _extract_settling_times(quot_deltas, tol)
        quotient_completion_loop = float(np.mean(np.minimum(quot_loops, float(n_steps))))

    return {
        "oscillation_ratio": oscillation_ratio,
        "period2_energy_ratio": period2_energy_ratio,
        "mean_consecutive_delta_cosine": mean_consec_cos,
        "raw_settling_loop": raw_settling_loop,
        "quotient_completion_loop": quotient_completion_loop,
        "raw_minus_quotient_gap": raw_settling_loop - quotient_completion_loop,
        "step_deltas": step_deltas,
        "batch_size": batch_size,
    }


# ---------------------------------------------------------------------------
# INTERP #7b-v2: Loop-by-Loop Logit Lens & Early Completion
# ---------------------------------------------------------------------------


def loop_logit_lens(
    loop_outputs: Sequence[dict[str, torch.Tensor]],
    target_move_idx: torch.Tensor | Sequence[int] | None = None,
) -> dict[str, Any]:
    """Analyze loop-by-loop policy/WDL predictions and early completion (INTERP #7b-v2).

    Args:
        loop_outputs: Sequence of ``R`` output dicts, each containing
            ``"policy_logits"`` of shape ``(B, V)`` (and optionally ``"wdl_logits"``
            of shape ``(B, 3)``).
        target_move_idx: Optional ground-truth move indices of shape ``(B,)``.

    Returns:
        Dictionary containing ``top1_moves`` ``(B, R)``, ``entropies`` ``(B, R)``,
        ``kl_to_final`` ``(B, R)``, ``r_complete`` ``(B,)`` (1-indexed earliest
        stabilization loop), ``mean_r_complete``, ``mean_entropies``,
        ``mean_kl_to_final``, ``tactical_reversal_rate``, and optional
        ``per_loop_accuracy``, ``r_lock_correct``, and ``wdl_expected_values``.
    """
    if len(loop_outputs) == 0:
        raise ValueError("loop_outputs must be a non-empty sequence.")

    logits_list = [out["policy_logits"].detach().float() for out in loop_outputs]
    # Normalize unbatched (V,) to (1, V)
    logits_list = [lg.unsqueeze(0) if lg.ndim == 1 else lg for lg in logits_list]
    n_loops = len(logits_list)
    batch_size = logits_list[0].shape[0]

    log_probs_list = [F.log_softmax(lg, dim=-1) for lg in logits_list]
    probs_list = [lp.exp() for lp in log_probs_list]

    final_probs = probs_list[-1]
    final_log_probs = log_probs_list[-1]

    top1_moves = torch.stack([lg.argmax(dim=-1) for lg in logits_list], dim=1)  # (B, R)
    entropies = torch.stack(
        [-(p * lp).sum(dim=-1) for p, lp in zip(probs_list, log_probs_list, strict=True)],
        dim=1,
    )  # (B, R)
    kl_to_final = torch.stack(
        [
            (final_probs * (final_log_probs - lp)).sum(dim=-1).clamp(min=0.0)
            for lp in log_probs_list
        ],
        dim=1,
    )  # (B, R)

    # Earliest 1-indexed loop r_complete where top1(r') == top1(R) for all r' >= r.
    final_top1 = top1_moves[:, -1]
    r_complete = torch.full((batch_size,), n_loops, dtype=torch.long)
    for b in range(batch_size):
        earliest = n_loops
        for r in range(n_loops - 1, -1, -1):
            if int(top1_moves[b, r].item()) == int(final_top1[b].item()):
                earliest = r + 1
            else:
                break
        r_complete[b] = earliest

    tactical_reversal_rate = float((top1_moves[:, 0] != final_top1).float().mean().item())

    result: dict[str, Any] = {
        "top1_moves": top1_moves,
        "entropies": entropies,
        "kl_to_final": kl_to_final,
        "r_complete": r_complete,
        "mean_r_complete": float(r_complete.float().mean().item()),
        "mean_entropies": [float(entropies[:, r].mean().item()) for r in range(n_loops)],
        "mean_kl_to_final": [float(kl_to_final[:, r].mean().item()) for r in range(n_loops)],
        "tactical_reversal_rate": tactical_reversal_rate,
        "num_loops": n_loops,
    }

    if target_move_idx is not None:
        targets = (
            target_move_idx.detach().long().view(-1).to(device=top1_moves.device)
            if isinstance(target_move_idx, torch.Tensor)
            else torch.tensor(list(target_move_idx), dtype=torch.long, device=top1_moves.device)
        )
        if targets.shape[0] != batch_size:
            raise ValueError(
                f"target_move_idx length ({targets.shape[0]}) != batch size ({batch_size})"
            )
        correct = top1_moves == targets.unsqueeze(1)  # (B, R)
        result["per_loop_accuracy"] = [
            float(correct[:, r].float().mean().item()) for r in range(n_loops)
        ]

        r_lock_correct = torch.full((batch_size,), n_loops + 1, dtype=torch.long)
        for b in range(batch_size):
            if bool(correct[b, -1].item()):
                earliest = n_loops
                for r in range(n_loops - 1, -1, -1):
                    if bool(correct[b, r].item()):
                        earliest = r + 1
                    else:
                        break
                r_lock_correct[b] = earliest
        result["r_lock_correct"] = r_lock_correct

    if all("wdl_logits" in out for out in loop_outputs):
        wdl_evs = []
        for out in loop_outputs:
            w = out["wdl_logits"].detach().float()
            if w.ndim == 1:
                w = w.unsqueeze(0)
            p_wdl = F.softmax(w, dim=-1)
            ev = p_wdl[:, 0] + 0.5 * p_wdl[:, 1]
            wdl_evs.append(ev)
        result["wdl_expected_values"] = torch.stack(wdl_evs, dim=1)  # (B, R)

    return result


# ---------------------------------------------------------------------------
# INTERP #7c-v2: Per-Square MoR Halting Heatmaps vs. Tactical PV Squares
# ---------------------------------------------------------------------------


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute exact binary ROC-AUC via trapezoidal integration with tie handling."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels, dtype=np.float64).ravel() > 0.5).astype(np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort descending by score; group ties so ROC steps are exact.
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    tps = [0.0]
    fps = [0.0]
    tp = 0.0
    fp = 0.0
    i = 0
    n = s_sorted.size
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        group_pos = float(np.sum(y_sorted[i:j] == 1))
        group_neg = float((j - i) - group_pos)
        tp += group_pos
        fp += group_neg
        tps.append(tp / n_pos)
        fps.append(fp / n_neg)
        i = j

    # Trapezoidal integration over (fps, tps).
    fps_arr = np.asarray(fps, dtype=np.float64)
    tps_arr = np.asarray(tps, dtype=np.float64)
    auc = float(np.sum(np.diff(fps_arr) * 0.5 * (tps_arr[:-1] + tps_arr[1:])))
    return float(min(max(auc, 0.0), 1.0))


def compute_mor_tactical_alignment(
    square_recursion_counts: torch.Tensor | np.ndarray,
    tactical_square_mask: torch.Tensor | np.ndarray,
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Evaluate alignment between MoR per-square recursion depth and tactical squares.

    Args:
        square_recursion_counts: Array/tensor of shape ``(B, 64)`` or ``(64,)``
            giving per-square recursion counts or halting scores.
        tactical_square_mask: Binary mask of same shape marking contested /
            Stockfish PV / tactical squares.
        top_k: Optional fixed ``k`` for top-k IoU; defaults to the exact count
            of positive squares on each board.

    Returns:
        Dictionary with ``pooled_auroc``, ``macro_auroc``, ``mean_iou``,
        ``per_board_auroc``, and ``per_board_iou``.
    """
    counts = np.asarray(
        square_recursion_counts.detach().cpu().numpy()
        if isinstance(square_recursion_counts, torch.Tensor)
        else square_recursion_counts,
        dtype=np.float64,
    )
    mask = np.asarray(
        tactical_square_mask.detach().cpu().numpy()
        if isinstance(tactical_square_mask, torch.Tensor)
        else tactical_square_mask,
        dtype=np.float64,
    )

    if counts.ndim == 1:
        counts = counts[None, :]
    if mask.ndim == 1:
        mask = mask[None, :]
    if counts.shape != mask.shape or counts.ndim != 2:
        raise ValueError(
            f"counts and mask must have matching 2D shape (B, S), got {counts.shape} vs {mask.shape}"
        )

    mask_bool = mask > 0.5
    pooled_auroc = _binary_auroc(counts.ravel(), mask_bool.ravel())

    per_board_auroc: list[float | None] = []
    per_board_iou: list[float] = []
    num_boards, num_squares = counts.shape

    for b in range(num_boards):
        per_board_auroc.append(_binary_auroc(counts[b], mask_bool[b]))
        true_set = mask_bool[b]
        n_true = int(np.sum(true_set))
        k = top_k if top_k is not None else max(n_true, 1)
        k = max(1, min(k, num_squares))

        # Top-k indices (stable descending sort).
        top_idx = np.argsort(-counts[b], kind="mergesort")[:k]
        pred_set = np.zeros(num_squares, dtype=bool)
        pred_set[top_idx] = True

        union = int(np.sum(pred_set | true_set))
        inter = int(np.sum(pred_set & true_set))
        per_board_iou.append(float(inter / union) if union > 0 else 0.0)

    valid_aurocs = [a for a in per_board_auroc if a is not None]
    macro_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else float("nan")

    return {
        "pooled_auroc": float(pooled_auroc) if pooled_auroc is not None else float("nan"),
        "macro_auroc": macro_auroc,
        "mean_iou": float(np.mean(per_board_iou)) if per_board_iou else 0.0,
        "per_board_auroc": per_board_auroc,
        "per_board_iou": per_board_iou,
    }
