"""INTERP #18: Zero-Gradient Platonic Transfer Beyond Puzzles (Full-Game bench200 & High-Power N=64 MCTS-64).

Tests whether closed-form Orthogonal / Semi-Orthogonal Procrustes latent steering
("Plato's Key", zero gradient descent) generalizes beyond Lichess tactical puzzles to:

1. **Part 18A — Full-Game ``bench200`` (``N=200``, ``nodes=1``, Stockfish 17.1 ``depth=12``):**
   - Same-scale ``Dense-58M (L12) -> Loop-50M Base (r4)`` linear steering at pre-registered
     ``ZG-1A`` strengths ``alpha in {0.2, 0.5, 0.9}``, entropy-gated top-25% steering, and
     3-seed Haar random orthogonal controls.
   - Cross-scale ``Dense-58M (L12) -> Loop-1M (r4)`` (``62.7x`` smaller) norm-preserving
     SLERP (``alpha = 0.4``) ungated vs calibration/entropy-gated top-20% / top-25%
     (exact ``ZG-1B`` recipe) vs 3-seed Haar controls.
   - Feature-space ``Loop-50M PLN (r4) -> Loop-50M Base (r4)`` orthogonal Procrustes
     injection (``alpha in {0.5, 1.0}``), directly testing feature-space alignment against
     ``INTERP #17``'s weight-space grafting.

2. **Part 18B — High-Power ``N=64`` Paired Gumbel ``MCTS-64`` & Root-Only Platonic MCTS:**
   - Doubles ``INTERP #15-#17`` search power (``N=32 -> N=64`` phase-stratified roots
     strictly nesting Phase 13/14's exact ``32`` roots for ``100%`` replay parity) across
     ``loop50m_base_r8``, ``loop50m_pln_r8``, ``loop50m_pln_r12``, and ``dense_58m``.
   - Tests **Root-Only Platonic MCTS** (:class:`RootOverrideMCTSBackend`): injects
     ``Dense-58M L12 -> Loop-50M Base r4`` at the **root node only** (``1`` teacher pass
     vs ``64`` tree nodes = ``~1.5%`` compute overhead) while keeping all interior tree
     leaves strictly on ``Loop-50M Base R=8``, paired against matched Haar root controls.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import chess
import numpy as np
import torch

from chessfm.engine.mcts import BatchInferenceBackend
from chessfm.interp.circuit_breaker import paired_bootstrap_mean_diff_ci
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    compare_models_paired_13b,
)
from chessfm.interp.interp14 import canonical_fen4, compute_move_cp_loss_metrics
from chessfm.interp.interp15 import canonical_fen5, compute_move_agreement_summary
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    compute_orthogonality_error,
    holm_bonferroni_adjust,
)
from chessfm.interp.zero_grad_lab import (
    linear_interpolate_states,
    paired_permutation_diff_pvalue,
    slerp_preserve_norm,
)

CANONICAL_INTERP18A_CONDITIONS: tuple[str, ...] = (
    "loop50m_base_r8",
    "dense_58m",
    "loop50m_pln_r8",
    "platonic_50m_lin_a02",
    "platonic_50m_lin_a05",
    "platonic_50m_lin_a09",
    "platonic_50m_gated_top25_a05",
    "platonic_50m_gated_top25_a09",
    "haar_50m_ctrl_a05",
    "haar_50m_ctrl_a09",
    "loop1m_base_r8",
    "platonic_1m_slerp_a04",
    "platonic_1m_gated_top20_a04",
    "platonic_1m_gated_top25_a04",
    "haar_1m_ctrl_a04",
    "feat_pln_to_base_a05",
    "feat_pln_to_base_a10",
)

CANONICAL_INTERP18B_MODELS: tuple[str, ...] = (
    "loop50m_base_r8",
    "loop50m_pln_r8",
    "loop50m_pln_r12",
    "dense_58m",
    "platonic_root_mcts64_a05",
    "platonic_root_mcts64_a09",
    "platonic_root_haar_ctrl_a05",
    "platonic_root_haar_ctrl_a09",
)

_MOVE_METRICS: tuple[str, ...] = (
    "cp_loss",
    "is_blunder_100cp",
    "is_severe_300cp",
    "sf_best_match",
)


# ---------------------------------------------------------------------------
# Integrity & Zero-Overlap Verification Helpers
# ---------------------------------------------------------------------------


def verify_zero_fen4_overlap(
    calib_fens: Sequence[str],
    eval_fens: Sequence[str],
    *,
    raise_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify strictly zero board overlap on canonical 4-field FENs between splits."""
    if not calib_fens or not eval_fens:
        raise ValueError("calib_fens and eval_fens must both be non-empty")
    calib_set = {canonical_fen4(f) for f in calib_fens}
    eval_set = {canonical_fen4(f) for f in eval_fens}
    overlap = sorted(calib_set.intersection(eval_set))
    report = {
        "n_calib_fens": len(calib_fens),
        "n_calib_unique_fen4": len(calib_set),
        "n_eval_fens": len(eval_fens),
        "n_eval_unique_fen4": len(eval_set),
        "n_overlap_fen4": len(overlap),
        "overlap_examples": overlap[:5],
        "passed": len(overlap) == 0,
    }
    if raise_on_overlap and overlap:
        raise ValueError(
            f"Found {len(overlap)} overlapping canonical 4-field FENs between "
            f"calibration and evaluation splits (first: {overlap[0]!r})"
        )
    return report


def verify_procrustes_map_integrity(
    transform: PlatosKeyTransform,
    *,
    max_ortho_tol: float = 1e-12,
    label: str = "platos_key",
) -> dict[str, Any]:
    """Audit orthogonality error, positive scale, finiteness, and dimensions of a Procrustes map."""
    rot = np.asarray(transform.rotation)
    if rot.ndim != 2:
        raise ValueError(
            f"Procrustes integrity failed for {label!r}: rotation must be 2D, got shape {rot.shape}"
        )
    d_don, d_rec = rot.shape
    mu_don = np.asarray(transform.mu_donor)
    mu_rec = np.asarray(transform.mu_recipient)
    if mu_don.shape != (d_don,) or mu_rec.shape != (d_rec,):
        raise ValueError(
            f"Procrustes integrity failed for {label!r}: mean shapes "
            f"mu_donor={mu_don.shape}, mu_recipient={mu_rec.shape} inconsistent with "
            f"rotation shape {rot.shape}"
        )

    ortho_err = compute_orthogonality_error(rot)
    scale = float(transform.scale)
    means_finite = bool(
        np.all(np.isfinite(mu_don))
        and np.all(np.isfinite(mu_rec))
        and np.all(np.isfinite(rot))
        and math.isfinite(scale)
    )
    scale_positive = bool(math.isfinite(scale) and scale > 0.0)
    passed = bool(means_finite and scale_positive and ortho_err <= max_ortho_tol)
    if not passed:
        raise ValueError(
            f"Procrustes integrity failed for {label!r}: ortho_err={ortho_err:.3e} "
            f"(tol={max_ortho_tol:.1e}), means_finite={means_finite}, scale={scale}"
        )
    return {
        "label": str(label),
        "donor_dim": int(d_don),
        "recipient_dim": int(d_rec),
        "scale": scale,
        "orthogonality_error": float(ortho_err),
        "max_ortho_tol": float(max_ortho_tol),
        "means_finite": means_finite,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Uncertainty Gating & Platonic Latent Blending
# ---------------------------------------------------------------------------


def compute_legal_policy_entropy(
    policy_logits: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute per-position Shannon entropy (nats) over legal moves."""
    lg = (
        policy_logits.detach().cpu().numpy()
        if isinstance(policy_logits, torch.Tensor)
        else np.asarray(policy_logits)
    ).astype(np.float64, copy=False)
    mk = (
        legal_masks.detach().cpu().numpy()
        if isinstance(legal_masks, torch.Tensor)
        else np.asarray(legal_masks)
    ).astype(bool, copy=False)
    if lg.ndim != 2 or mk.shape != lg.shape:
        raise ValueError(f"Expected matching 2D (N, V) arrays, got {lg.shape} vs {mk.shape}")
    out = np.zeros(lg.shape[0], dtype=np.float64)
    for i in range(lg.shape[0]):
        row_mask = mk[i]
        if not np.any(row_mask):
            out[i] = 0.0
            continue
        vals = lg[i, row_mask]
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite legal policy logits at row {i}")
        shifted = vals - float(np.max(vals))
        ex = np.exp(shifted)
        probs = ex / float(np.sum(ex))
        out[i] = float(-np.sum(probs * np.log(np.clip(probs, eps, 1.0))))
    return out


def select_entropy_gate_mask(
    policy_logits: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor,
    *,
    trigger_fraction: float | None = 0.25,
    threshold: float | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Select high-entropy positions for uncertainty-gated Platonic steering.

    When ``threshold`` is provided (e.g., fit strictly on disjoint calibration boards),
    triggers where ``H(p) >= threshold``. Otherwise triggers the top ``trigger_fraction``
    quantile of ``H(p)``.
    """
    entropies = compute_legal_policy_entropy(policy_logits, legal_masks)
    if entropies.size == 0:
        raise ValueError("Cannot select entropy gate mask for empty batch (N=0)")
    if threshold is not None:
        thr = float(threshold)
        if not math.isfinite(thr):
            raise ValueError(f"threshold must be finite, got {threshold!r}")
        mask = entropies >= thr
        return mask, thr, entropies

    if trigger_fraction is None or not (0.0 <= float(trigger_fraction) <= 1.0):
        raise ValueError(f"trigger_fraction must be in [0, 1], got {trigger_fraction!r}")
    frac = float(trigger_fraction)
    if frac <= 0.0:
        return np.zeros_like(entropies, dtype=bool), float("inf"), entropies
    if frac >= 1.0:
        return np.ones_like(entropies, dtype=bool), float("-inf"), entropies
    thr = float(np.quantile(entropies, 1.0 - frac))
    mask = entropies >= thr
    return mask, thr, entropies


def blend_platonic_states(
    h_recipient: np.ndarray | torch.Tensor,
    h_donor: np.ndarray | torch.Tensor,
    transform: PlatosKeyTransform,
    *,
    alpha: float,
    mode: Literal["linear", "slerp"] = "linear",
    gate_mask: np.ndarray | Sequence[bool] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Map donor states through ``transform`` and blend with recipient states at ``alpha``.

    When ``gate_mask`` is provided, ungated positions retain ``h_recipient`` bit-identically.
    """
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if mode not in ("linear", "slerp"):
        raise ValueError(f"mode must be 'linear' or 'slerp', got {mode!r}")

    rec = (
        h_recipient.detach().cpu().numpy()
        if isinstance(h_recipient, torch.Tensor)
        else np.asarray(h_recipient)
    ).astype(np.float32, copy=False)
    don = (
        h_donor.detach().cpu().numpy() if isinstance(h_donor, torch.Tensor) else np.asarray(h_donor)
    ).astype(np.float32, copy=False)
    if rec.ndim != 3 or don.ndim != 3 or rec.shape[:2] != don.shape[:2]:
        raise ValueError(f"Expected 3D (N, 64, D) states, got rec={rec.shape}, don={don.shape}")
    if rec.shape[0] == 0:
        raise ValueError("Cannot blend empty state batch (N=0)")

    mapped = np.asarray(transform.transform(don), dtype=np.float32)
    if mapped.shape != rec.shape:
        raise ValueError(f"Mapped donor shape {mapped.shape} != recipient shape {rec.shape}")

    collinear_frac = 0.0
    if mode == "linear":
        blended = np.asarray(linear_interpolate_states(rec, mapped, float(alpha)), dtype=np.float32)
    else:
        blended_arr, collinear_frac = slerp_preserve_norm(rec, mapped, float(alpha))
        blended = np.asarray(blended_arr, dtype=np.float32)

    if gate_mask is not None:
        gmask = np.asarray(gate_mask, dtype=bool)
        if gmask.ndim != 1 or gmask.shape[0] != rec.shape[0]:
            raise ValueError(
                f"gate_mask must be 1D with length {rec.shape[0]}, got shape {gmask.shape}"
            )
        out = np.where(gmask[:, None, None], blended, rec)
        trigger_rate = float(np.mean(gmask))
    else:
        out = blended
        trigger_rate = 1.0

    stats = {
        "alpha": float(alpha),
        "trigger_rate": trigger_rate,
        "collinear_fraction": float(collinear_frac),
    }
    return np.ascontiguousarray(out, dtype=np.float32), stats


# ---------------------------------------------------------------------------
# Root-Only Platonic MCTS Backend Wrapper
# ---------------------------------------------------------------------------


class RootOverrideMCTSBackend(BatchInferenceBackend):
    """MCTS inference backend that overrides ONLY specified root ``canonical_fen5`` boards.

    Delegates every interior tree node (and any non-overridden root) directly to
    ``base_backend``, isolating root-level Platonic policy+value injection (1 teacher
    pass per move) from interior tree evaluation while reusing ``base_backend`` caches.
    """

    def __init__(
        self,
        base_backend: BatchInferenceBackend,
        root_overrides: Mapping[str, tuple[np.ndarray, np.ndarray, float]],
    ) -> None:
        self.base_backend = base_backend
        self.root_overrides: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for fen_key, (pol, wdl, mlh) in root_overrides.items():
            norm_key = canonical_fen5(str(fen_key))
            pol_arr = np.asarray(pol, dtype=np.float32).ravel().copy()
            wdl_arr = np.asarray(wdl, dtype=np.float32).ravel().copy()
            if wdl_arr.shape != (3,):
                raise ValueError(
                    f"WDL override for {fen_key!r} must have shape (3,), got {wdl_arr.shape}"
                )
            self.root_overrides[norm_key] = (pol_arr, wdl_arr, float(mlh))
        self.root_override_hits = 0
        self.interior_delegations = 0

    def evaluate_batch(
        self,
        boards: list[chess.Board],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate boards using root overrides on matched ``canonical_fen5`` keys."""
        if not boards:
            return (
                np.empty((0, 0), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        keys = [canonical_fen5(b.fen()) for b in boards]
        miss_indices: list[int] = []
        miss_boards: list[chess.Board] = []
        for idx, (board, key) in enumerate(zip(boards, keys, strict=True)):
            if key not in self.root_overrides:
                miss_indices.append(idx)
                miss_boards.append(board)

        if miss_boards:
            base_pol, base_wdl, base_mlh = self.base_backend.evaluate_batch(miss_boards)
            self.interior_delegations += len(miss_boards)
            vocab_size = int(base_pol.shape[1])
        else:
            first_pol = next(iter(self.root_overrides.values()))[0]
            vocab_size = int(first_pol.shape[0])
            base_pol = np.empty((0, vocab_size), dtype=np.float32)
            base_wdl = np.empty((0, 3), dtype=np.float32)
            base_mlh = np.empty((0,), dtype=np.float32)

        n = len(boards)
        pol_out = np.empty((n, vocab_size), dtype=np.float32)
        wdl_out = np.empty((n, 3), dtype=np.float32)
        mlh_out = np.empty((n,), dtype=np.float32)

        for local_i, orig_i in enumerate(miss_indices):
            pol_out[orig_i] = base_pol[local_i]
            wdl_out[orig_i] = base_wdl[local_i]
            mlh_out[orig_i] = base_mlh[local_i]

        for idx, key in enumerate(keys):
            if key in self.root_overrides:
                p_ov, w_ov, m_ov = self.root_overrides[key]
                if p_ov.shape[0] != vocab_size:
                    raise ValueError(
                        f"Override policy size {p_ov.shape[0]} != base vocab size {vocab_size}"
                    )
                pol_out[idx] = p_ov
                wdl_out[idx] = w_ov
                mlh_out[idx] = m_ov
                self.root_override_hits += 1

        return pol_out, wdl_out, mlh_out

    def telemetry(self) -> dict[str, int]:
        """Return exact root-override vs interior-delegation counts."""
        return {
            "n_registered_roots": len(self.root_overrides),
            "root_override_hits": int(self.root_override_hits),
            "interior_delegations": int(self.interior_delegations),
        }


# ---------------------------------------------------------------------------
# Statistical Summaries & Evaluation Orchestrators
# ---------------------------------------------------------------------------


def _paired_contrast_entry(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute exact paired permutation p-values + 2K paired bootstrap 95% CI."""
    a = np.asarray(a_vals, dtype=np.float64).ravel()
    b = np.asarray(b_vals, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Expected equal non-empty 1D arrays, got {a.shape} vs {b.shape}")
    perm = paired_permutation_diff_pvalue(a, b, n_permutations=n_permutations, seed=seed)
    boot = paired_bootstrap_mean_diff_ci(a, b, n_bootstrap=n_bootstrap, seed=seed)
    return {
        "n_paired": int(a.size),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_a_minus_b": float(np.mean(a - b)),
        "ci95_low": float(boot["ci_low"]),
        "ci95_high": float(boot["ci_high"]),
        "p_one_sided_greater": float(perm["p_one_sided_greater"]),
        "p_one_sided_less": float(perm["p_one_sided_less"]),
        "p_two_sided": float(perm["p_two_sided"]),
        "exact_perm": bool(perm["exact"]),
        "n_nonzero": int(perm["n_nonzero"]),
    }


def _gap_closed_pct(
    variant_cp: float,
    base_cp: float,
    ceiling_cp: float,
    *,
    eps: float = 1e-9,
) -> float | None:
    """Compute fraction (%) of ``base_cp - ceiling_cp`` closed by ``variant_cp``."""
    denom = float(base_cp) - float(ceiling_cp)
    if abs(denom) <= eps:
        return None
    return float(100.0 * (float(base_cp) - float(variant_cp)) / denom)


def _metric_vectors_from_records(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {
        "cp_loss": np.asarray([float(r["cp_loss"]) for r in records], dtype=np.float64),
        "is_blunder_100cp": np.asarray(
            [1.0 if float(r["cp_loss"]) >= 100.0 else 0.0 for r in records], dtype=np.float64
        ),
        "is_severe_300cp": np.asarray(
            [1.0 if float(r["cp_loss"]) >= 300.0 else 0.0 for r in records], dtype=np.float64
        ),
        "sf_best_match": np.asarray(
            [1.0 if bool(r.get("sf_best_match", False)) else 0.0 for r in records],
            dtype=np.float64,
        ),
    }


def evaluate_interp18a_nodes1(
    *,
    condition_cp_losses: Mapping[str, Sequence[float] | np.ndarray],
    condition_sf_top1: Mapping[str, Sequence[bool] | np.ndarray],
    condition_wdl_probs: Mapping[str, np.ndarray],
    sf_wdl_probs: np.ndarray,
    condition_entropies: Mapping[str, Sequence[float] | np.ndarray],
    condition_trigger_rates: Mapping[str, float] | None = None,
    contrasts: Sequence[tuple[str, str]] | None = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate Part 18A full-game ``bench200`` ``nodes=1`` zero-gradient Platonic transfer."""
    cond_names = list(condition_cp_losses.keys())
    if not cond_names:
        raise ValueError("condition_cp_losses must be non-empty")
    sf_wdl = np.asarray(sf_wdl_probs, dtype=np.float64)
    if sf_wdl.ndim != 2 or sf_wdl.shape[1] != 3:
        raise ValueError(f"sf_wdl_probs must have shape (N, 3), got {sf_wdl.shape}")
    n_pos = int(sf_wdl.shape[0])
    if n_pos == 0:
        raise ValueError("sf_wdl_probs must be non-empty (N > 0)")

    trigger_map = dict(condition_trigger_rates or {})
    per_condition: dict[str, Any] = {}
    vec_cache: dict[str, dict[str, np.ndarray]] = {}

    for name in cond_names:
        cps = np.asarray(condition_cp_losses[name], dtype=np.float64).ravel()
        top1 = np.asarray(condition_sf_top1[name], dtype=bool).ravel()
        wdl = np.asarray(condition_wdl_probs[name], dtype=np.float64)
        ents = np.asarray(condition_entropies[name], dtype=np.float64).ravel()
        if (
            cps.shape[0] != n_pos
            or top1.shape[0] != n_pos
            or wdl.shape != (n_pos, 3)
            or ents.shape[0] != n_pos
        ):
            raise ValueError(f"Condition {name!r} array shapes do not match N={n_pos}")

        mv = compute_move_cp_loss_metrics(cps, top1)
        brier_vec = np.sum((wdl - sf_wdl) ** 2, axis=-1)
        ev_pred = wdl[:, 0] + 0.5 * wdl[:, 1]
        ev_sf = sf_wdl[:, 0] + 0.5 * sf_wdl[:, 1]
        ev_brier_vec = (ev_pred - ev_sf) ** 2
        cal = {
            "wdl_brier_3class": float(np.mean(brier_vec)),
            "wdl_brier_ev": float(np.mean(ev_brier_vec)),
            "ev_mae": float(np.mean(np.abs(ev_pred - ev_sf))),
        }
        vec_cache[name] = {
            "cp_loss": cps,
            "is_blunder_100cp": (cps >= 100.0).astype(np.float64),
            "sf_best_match": top1.astype(np.float64),
            "wdl_brier": brier_vec,
        }
        per_condition[name] = {
            "move_metrics": mv,
            "wdl_calibration": cal,
            "policy_entropy_mean": float(np.mean(ents)),
            "policy_entropy_std": float(np.std(ents)),
            "trigger_rate": float(trigger_map.get(name, 1.0)),
        }

    # Add gap-closing percentage toward dense_58m when references exist
    if "loop50m_base_r8" in per_condition and "dense_58m" in per_condition:
        base50_cp = float(per_condition["loop50m_base_r8"]["move_metrics"]["mean_cp_loss"])
        dense_cp = float(per_condition["dense_58m"]["move_metrics"]["mean_cp_loss"])
        for name in cond_names:
            c_cp = float(per_condition[name]["move_metrics"]["mean_cp_loss"])
            per_condition[name]["gap_closed_pct_50m_to_dense"] = _gap_closed_pct(
                c_cp, base50_cp, dense_cp
            )
    if "loop1m_base_r8" in per_condition and "dense_58m" in per_condition:
        base1_cp = float(per_condition["loop1m_base_r8"]["move_metrics"]["mean_cp_loss"])
        dense_cp = float(per_condition["dense_58m"]["move_metrics"]["mean_cp_loss"])
        for name in cond_names:
            if "1m" in name:
                c_cp = float(per_condition[name]["move_metrics"]["mean_cp_loss"])
                per_condition[name]["gap_closed_pct_1m_to_dense"] = _gap_closed_pct(
                    c_cp, base1_cp, dense_cp
                )

    if contrasts is None:
        auto_contrasts: list[tuple[str, str]] = []
        for name in cond_names:
            if name != "loop50m_base_r8" and "loop50m_base_r8" in vec_cache and "1m" not in name:
                auto_contrasts.append((name, "loop50m_base_r8"))
            if name != "loop1m_base_r8" and "loop1m_base_r8" in vec_cache and "1m" in name:
                auto_contrasts.append((name, "loop1m_base_r8"))
        # Also include direct Platonic vs Haar geometric specificity pairs
        for p_name, h_name in (
            ("platonic_50m_lin_a05", "haar_50m_ctrl_a05"),
            ("platonic_50m_lin_a09", "haar_50m_ctrl_a09"),
            ("platonic_1m_slerp_a04", "haar_1m_ctrl_a04"),
            ("platonic_1m_gated_top20_a04", "haar_1m_ctrl_a04"),
            ("platonic_1m_gated_top25_a04", "haar_1m_ctrl_a04"),
        ):
            if p_name in vec_cache and h_name in vec_cache:
                auto_contrasts.append((p_name, h_name))
        contrasts = auto_contrasts

    contrast_results: dict[str, dict[str, Any]] = {}
    cp_pvals: list[float] = []
    brier_pvals: list[float] = []
    contrast_keys: list[str] = []

    for idx_c, (a_name, b_name) in enumerate(contrasts):
        if a_name not in vec_cache or b_name not in vec_cache:
            raise KeyError(f"Unknown contrast model(s): ({a_name!r}, {b_name!r})")
        ckey = f"{a_name}_vs_{b_name}"
        if ckey in contrast_results:
            raise ValueError(f"Duplicate contrast key: {ckey!r}")
        contrast_keys.append(ckey)
        entry: dict[str, Any] = {}
        for m_i, metric in enumerate(("cp_loss", "is_blunder_100cp", "sf_best_match", "wdl_brier")):
            res = _paired_contrast_entry(
                vec_cache[a_name][metric],
                vec_cache[b_name][metric],
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=seed + idx_c * 31 + m_i,
            )
            entry[metric] = res
        cp_pvals.append(entry["cp_loss"]["p_two_sided"])
        brier_pvals.append(entry["wdl_brier"]["p_two_sided"])
        contrast_results[ckey] = entry

    if contrast_keys:
        cp_holm = holm_bonferroni_adjust(dict(zip(contrast_keys, cp_pvals, strict=True)))
        brier_holm = holm_bonferroni_adjust(dict(zip(contrast_keys, brier_pvals, strict=True)))
        for ckey in contrast_keys:
            contrast_results[ckey]["cp_loss"]["p_two_holm_across_contrasts"] = float(cp_holm[ckey])
            contrast_results[ckey]["wdl_brier"]["p_two_holm_across_contrasts"] = float(
                brier_holm[ckey]
            )

    return sanitize_for_json(
        {
            "n_positions": n_pos,
            "n_conditions": len(cond_names),
            "condition_order": cond_names,
            "conditions": per_condition,
            "paired_contrasts": contrast_results,
        }
    )


def evaluate_interp18b_mcts64_n64(
    *,
    model_records: Mapping[str, Sequence[Mapping[str, Any]]],
    nested_n32_mask: Sequence[bool] | np.ndarray,
    contrasts: Sequence[tuple[str, str]] | None = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate Part 18B high-power ``N=64`` paired ``MCTS-64`` & Root-Only Platonic MCTS."""
    model_names = list(model_records.keys())
    if not model_names:
        raise ValueError("model_records must be non-empty")

    n_total = len(model_records[model_names[0]])
    if n_total == 0:
        raise ValueError("model_records entries must be non-empty")
    for m in model_names:
        if len(model_records[m]) != n_total:
            raise ValueError(f"Model {m!r} has {len(model_records[m])} records, expected {n_total}")

    nested_mask = np.asarray(nested_n32_mask, dtype=bool)
    if nested_mask.ndim != 1 or nested_mask.shape[0] != n_total:
        raise ValueError(
            f"nested_n32_mask must be 1D with length {n_total}, got shape {nested_mask.shape}"
        )
    new_mask = ~nested_mask

    def _summarize_slice(mask: np.ndarray, *, include_vecs: bool = False) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        sub_models: dict[str, Any] = {}
        sub_vecs: dict[str, dict[str, np.ndarray]] = {}
        for m in model_names:
            recs = [model_records[m][int(i)] for i in idx]
            vecs = _metric_vectors_from_records(recs)
            if include_vecs:
                sub_vecs[m] = vecs
            sub_models[m] = compute_move_cp_loss_metrics(
                vecs["cp_loss"],
                vecs["sf_best_match"].astype(bool),
            )

        if "loop50m_base_r8" in sub_models and "dense_58m" in sub_models:
            base_cp = float(sub_models["loop50m_base_r8"]["mean_cp_loss"])
            dense_cp = float(sub_models["dense_58m"]["mean_cp_loss"])
            for m in model_names:
                sub_models[m]["gap_closed_pct_to_dense58m"] = _gap_closed_pct(
                    float(sub_models[m]["mean_cp_loss"]), base_cp, dense_cp
                )

        out: dict[str, Any] = {"n_samples": int(idx.size), "models": sub_models}
        if include_vecs:
            out["_vecs"] = sub_vecs
        return out

    full_slice = _summarize_slice(np.ones(n_total, dtype=bool), include_vecs=True)
    nested_slice = _summarize_slice(nested_mask) if np.any(nested_mask) else None
    new_slice = _summarize_slice(new_mask) if np.any(new_mask) else None

    if contrasts is None:
        default_pairs = [
            ("loop50m_pln_r8", "loop50m_base_r8"),
            ("loop50m_pln_r12", "loop50m_base_r8"),
            ("loop50m_pln_r12", "loop50m_pln_r8"),
            ("dense_58m", "loop50m_base_r8"),
            ("dense_58m", "loop50m_pln_r12"),
            ("platonic_root_mcts64_a05", "loop50m_base_r8"),
            ("platonic_root_mcts64_a09", "loop50m_base_r8"),
            ("platonic_root_mcts64_a05", "platonic_root_haar_ctrl_a05"),
            ("platonic_root_mcts64_a09", "platonic_root_haar_ctrl_a09"),
            ("platonic_root_mcts64_a05", "dense_58m"),
            ("platonic_root_mcts64_a09", "dense_58m"),
            ("platonic_root_haar_ctrl_a05", "loop50m_base_r8"),
            ("platonic_root_haar_ctrl_a09", "loop50m_base_r8"),
        ]
        contrasts = [(a, b) for a, b in default_pairs if a in model_records and b in model_records]

    vecs_full = full_slice.pop("_vecs")
    paired_contrasts: dict[str, Any] = {}
    move_agreement: dict[str, Any] = {}
    for c_idx, (a_name, b_name) in enumerate(contrasts):
        if a_name not in vecs_full or b_name not in vecs_full:
            raise KeyError(f"Unknown contrast model(s): ({a_name!r}, {b_name!r})")
        ckey = f"{a_name}_vs_{b_name}"
        if ckey in paired_contrasts:
            raise ValueError(f"Duplicate contrast key: {ckey!r}")
        paired_contrasts[ckey] = compare_models_paired_13b(
            vecs_full[a_name],
            vecs_full[b_name],
            metrics=_MOVE_METRICS,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + c_idx * 41,
        )
        move_agreement[ckey] = compute_move_agreement_summary(
            [str(r["selected_move"]) for r in model_records[a_name]],
            [str(r["selected_move"]) for r in model_records[b_name]],
            vecs_full[a_name]["cp_loss"],
            vecs_full[b_name]["cp_loss"],
        )

    if paired_contrasts:
        paired_contrasts = adjust_pairwise_contrasts_holm(paired_contrasts)

    # Record nested_n32 vs new_n32 slice summaries alongside full_n64
    stability: dict[str, Any] = {
        "n_full": n_total,
        "n_nested": int(np.sum(nested_mask)),
        "n_new": int(np.sum(new_mask)),
    }
    if nested_slice is not None:
        stability["nested_n32"] = nested_slice
    if new_slice is not None:
        stability["new_n32"] = new_slice

    ranked = sorted(model_names, key=lambda m: float(full_slice["models"][m]["mean_cp_loss"]))

    return sanitize_for_json(
        {
            "n_samples": n_total,
            "model_order": model_names,
            "ranked_by_mean_cp_loss": ranked,
            "full_n64": full_slice,
            "paired_contrasts": paired_contrasts,
            "move_agreement": move_agreement,
            "nested_stability": stability,
        }
    )
