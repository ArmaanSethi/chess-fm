"""INTERP #17: Causal Module-Level Weight Surgery & Zero-Gradient Weight-Space Merging.

Follows up directly on ``INTERP #15`` (``PLN``'s Policy head drives 88.0% of its
Gumbel ``MCTS-64`` advantage over ``Base``) and ``INTERP #16`` (96.4% of the
``MCTS-64`` gain already lives in ``PLN``'s weights at iso-FLOP ``R=8``, while
``PLN R=8`` incurs a ``-85.3`` Elo ``nodes=1`` weight tax and worse WDL Brier).

Provides deterministic, zero-gradient, FP32-exact primitives for:

1. **Exact 5-Group Disjoint Module Partitioning** (:func:`classify_loop_param_key`,
   :func:`classify_loop_submodule_key`, :func:`validate_and_partition_state_dicts`):
   Partitions 100% of ``LoopChessTransformer`` tensors (``162`` tensors,
   ``40,821,387`` params on ``loop_50m``, ``0`` leftovers, ``0`` overlaps) into
   ``("prelude", "core", "coda", "policy_head", "value_head")`` plus 18 fine-grained
   sub-modules.
2. **Zero-Gradient Surgical Grafting & Weight-Space Model Soups**
   (:func:`build_surgical_graft_state_dict`, :func:`build_linear_soup_state_dict`,
   :func:`build_interp17_variant_state_dict`):
   Builds all 12 canonical iso-FLOP ``R=8`` models (2 references, 7 surgical
   grafts, and 3 linear weight soups ``theta(lambda) = (1-lambda)*theta_Base + lambda*theta_PLN``).
3. **Part 17A — Weight-Diff & Spectral Forensics** (:func:`compute_tensor_spectral_stats`,
   :func:`compute_weight_diff_forensics`):
   Per-group, per-submodule, and per-tensor Frobenius drift ``||Delta W||_F``,
   relative drift ``||Delta W||_F / ||W_base||_F``, cosine similarity, top-5
   singular values, Roy-Vetterli effective rank ``exp(H(p))`` with
   ``p_i = sigma_i / sum(sigma)``, and stable rank ``||Delta W||_F^2 / sigma_1^2``.
4. **Part 17C-4 — Exact Linear CKA & Latent Trajectory Geometry**
   (:func:`compute_linear_cka`, :func:`compute_latent_geometry_metrics`,
   :func:`compute_latent_geometry_from_deltas`):
   Per-step latent velocity ``||h_t - h_{t-1}||_2``, WSP contraction ratios
   (``r8/r1`` and ``late/early``), ``norm_growth_ratio``, exact centered dual
   Gram-matrix Linear CKA, mean board/square cosine alignment, and relative L2
   distance against ``base_r8``.
5. **Exact FP32 Trunk-Sharing Acceleration** (:class:`CachedTrunkBackend`,
   :class:`TrunkSharedReadoutBackend`):
   Shares pre-coda ``h_R`` states across variants with identical prelude + core
   weights (e.g., all 4 post-core grafts share ``base`` trunk; ``graft_core`` and
   ``graft_core_coda_pol`` share ``base_pre_pln_core`` trunk) with ``< 1e-6``
   numerical parity against full forward passes.
6. **Part 17C-1/2/3 — Multi-Regime Paired Evaluators & Pareto Frontier**
   (:func:`evaluate_interp17_nodes1`, :func:`evaluate_interp17_puzzles`,
   :func:`evaluate_interp17_mcts64_causal`, :func:`compute_pareto_frontier`):
   Paired permutation tests, 2K bootstrap CIs, exact McNemar tests, Wilson 95%
   CIs, Holm-Bonferroni corrections vs BOTH ``base_r8`` and ``pln_r8``, and
   Pareto-dominance analysis across ``nodes=1``, disjoint tactics, and ``MCTS-64``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import chess
import numpy as np
import torch

from chessfm.chess_transformer.move_vocab import VOCAB_SIZE
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    compare_models_paired_13b,
    compute_policy_breadth_and_sharpness,
    compute_wdl_calibration_metrics,
)
from chessfm.interp.interp14 import compute_move_cp_loss_metrics
from chessfm.interp.interp15 import canonical_fen5, policy_probs_from_raw_logits
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.loop_dynamics import compute_step_deltas
from chessfm.interp.platos_key import (
    compute_dark_tactics_contingency,
    holm_bonferroni_adjust,
    wilson_proportion_ci,
)

# Exact 5-way disjoint architectural partition of LoopChessTransformer.
CANONICAL_MODULE_GROUPS: tuple[str, ...] = (
    "prelude",
    "core",
    "coda",
    "policy_head",
    "value_head",
)

# All 12 canonical iso-FLOP R=8 models evaluated in INTERP #17.
CANONICAL_INTERP17_VARIANTS: tuple[str, ...] = (
    "base_r8",
    "pln_r8",
    "graft_prelude",
    "graft_core",
    "graft_coda",
    "graft_policy_head",
    "graft_value_head",
    "graft_core_coda_pol",
    "graft_coda_pol",
    "soup_025",
    "soup_050",
    "soup_075",
)

# Deterministic construction specs and exact trunk-sharing families.
INTERP17_VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "base_r8": {
        "kind": "reference",
        "graft_groups": (),
        "lam": 0.0,
        "trunk_family": "base",
        "description": "Base LoopChess-50M reference at R=8",
    },
    "pln_r8": {
        "kind": "reference",
        "graft_groups": CANONICAL_MODULE_GROUPS,
        "lam": 1.0,
        "trunk_family": "pln",
        "description": "LoopChess-50M-PLN reference at R=8",
    },
    "graft_prelude": {
        "kind": "graft",
        "graft_groups": ("prelude",),
        "lam": None,
        "trunk_family": "graft_prelude",
        "description": "PLN prelude (embedder + prelude_blocks) grafted onto Base",
    },
    "graft_core": {
        "kind": "graft",
        "graft_groups": ("core",),
        "lam": None,
        "trunk_family": "base_pre_pln_core",
        "description": "PLN recurrent core (core_blocks + shared_smolgen_proj + halting_gate) grafted onto Base",
    },
    "graft_coda": {
        "kind": "graft",
        "graft_groups": ("coda",),
        "lam": None,
        "trunk_family": "base",
        "description": "PLN coda (coda_blocks + final_norm) grafted onto Base",
    },
    "graft_policy_head": {
        "kind": "graft",
        "graft_groups": ("policy_head",),
        "lam": None,
        "trunk_family": "base",
        "description": "PLN policy head (policy_head + pv_head) grafted onto Base",
    },
    "graft_value_head": {
        "kind": "graft",
        "graft_groups": ("value_head",),
        "lam": None,
        "trunk_family": "base",
        "description": "PLN value head (value_head + mlh_head) grafted onto Base",
    },
    "graft_core_coda_pol": {
        "kind": "graft",
        "graft_groups": ("core", "coda", "policy_head"),
        "lam": None,
        "trunk_family": "base_pre_pln_core",
        "description": "PLN core + coda + policy_head grafted onto Base prelude + Base value_head",
    },
    "graft_coda_pol": {
        "kind": "graft",
        "graft_groups": ("coda", "policy_head"),
        "lam": None,
        "trunk_family": "base",
        "description": "PLN coda + policy_head grafted onto Base trunk + Base value_head",
    },
    "soup_025": {
        "kind": "soup",
        "graft_groups": (),
        "lam": 0.25,
        "trunk_family": "soup_025",
        "description": "Linear weight soup 0.75 * Base + 0.25 * PLN",
    },
    "soup_050": {
        "kind": "soup",
        "graft_groups": (),
        "lam": 0.50,
        "trunk_family": "soup_050",
        "description": "Linear weight soup 0.50 * Base + 0.50 * PLN",
    },
    "soup_075": {
        "kind": "soup",
        "graft_groups": (),
        "lam": 0.75,
        "trunk_family": "soup_075",
        "description": "Linear weight soup 0.25 * Base + 0.75 * PLN",
    },
}

_NODES1_PAIRED_METRICS: tuple[str, ...] = (
    "cp_loss",
    "is_blunder_100cp",
    "sf_best_match",
    "brier_wdl_3class",
    "brier_expected_score",
    "entropy",
)

_MCTS_PAIRED_METRICS: tuple[str, ...] = (
    "cp_loss",
    "is_blunder_100cp",
    "is_severe_300cp",
    "sf_best_match",
)

_SINGLE_MODULE_GRAFTS: tuple[tuple[str, str], ...] = (
    ("prelude", "graft_prelude"),
    ("core", "graft_core"),
    ("coda", "graft_coda"),
    ("policy_head", "graft_policy_head"),
    ("value_head", "graft_value_head"),
)


# ---------------------------------------------------------------------------
# 1. Exact Key Classification & Disjoint State-Dict Partitioning
# ---------------------------------------------------------------------------


def classify_loop_param_key(key: str) -> str:
    """Map a ``LoopChessTransformer`` state-dict key to its canonical 5-way group.

    Group ownership:
    - ``"prelude"``: ``embedder.*``, ``prelude_blocks.*``
    - ``"core"``: ``core_blocks.*``, ``shared_smolgen_proj.*``, ``halting_gate.*``
      (``shared_smolgen_proj`` executes 48/52 = 92.3% of calls inside the core
      and assigning it to ``core`` guarantees 100% bit-identical ``h_0..h_8``
      for all post-core grafts).
    - ``"coda"``: ``coda_blocks.*``, ``final_norm.*``
    - ``"policy_head"``: ``heads.policy_head.*``, ``heads.pv_head.*``
    - ``"value_head"``: ``heads.value_head.*``, ``heads.mlh_head.*``

    Raises:
        KeyError: If ``key`` does not match any canonical ``LoopChessTransformer`` prefix.
    """
    if key.startswith(("embedder.", "prelude_blocks.")):
        return "prelude"
    if key.startswith(("core_blocks.", "shared_smolgen_proj.", "halting_gate.")):
        return "core"
    if key.startswith(("coda_blocks.", "final_norm.")):
        return "coda"
    if key.startswith(("heads.policy_head.", "heads.pv_head.")):
        return "policy_head"
    if key.startswith(("heads.value_head.", "heads.mlh_head.")):
        return "value_head"
    raise KeyError(f"Unrecognized LoopChessTransformer parameter key: {key!r}")


def classify_loop_submodule_key(key: str) -> str:
    """Map a ``LoopChessTransformer`` state-dict key to its fine-grained sub-module.

    Distinguishes individual transformer blocks (``prelude_blocks.0..1``,
    ``core_blocks.0..5``, ``coda_blocks.0..1``), shared components
    (``embedder``, ``shared_smolgen_proj``, ``halting_gate``, ``final_norm``),
    and all four heads (``heads.policy_head``, ``heads.pv_head``,
    ``heads.value_head``, ``heads.mlh_head``).
    """
    parts = key.split(".")
    if key.startswith("embedder."):
        return "embedder"
    if key.startswith(("prelude_blocks.", "core_blocks.", "coda_blocks.")) and len(parts) >= 3:
        return f"{parts[0]}.{parts[1]}"
    if key.startswith("shared_smolgen_proj."):
        return "shared_smolgen_proj"
    if key.startswith("halting_gate."):
        return "halting_gate"
    if key.startswith("final_norm."):
        return "final_norm"
    if key.startswith("heads.") and len(parts) >= 3:
        sub = f"{parts[0]}.{parts[1]}"
        if sub in {"heads.policy_head", "heads.pv_head", "heads.value_head", "heads.mlh_head"}:
            return sub
    raise KeyError(f"Unrecognized LoopChessTransformer submodule key: {key!r}")


def validate_and_partition_state_dicts(
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Validate 100% key/shape/dtype identity and partition into 5 disjoint groups.

    Raises:
        ValueError: If state dicts are empty or differ in keys, shapes, or dtypes.
        KeyError: If any key cannot be mapped to a canonical module group.
    """
    if not base_sd or not pln_sd:
        raise ValueError("base_sd and pln_sd must be non-empty state dicts")

    base_keys = sorted(base_sd.keys())
    pln_keys = sorted(pln_sd.keys())
    if base_keys != pln_keys:
        only_base = sorted(set(base_keys) - set(pln_keys))
        only_pln = sorted(set(pln_keys) - set(base_keys))
        raise ValueError(
            f"State-dict key mismatch: only_in_base={only_base[:5]}, only_in_pln={only_pln[:5]}"
        )

    group_keys: dict[str, list[str]] = {g: [] for g in CANONICAL_MODULE_GROUPS}
    submodule_keys: dict[str, list[str]] = {}
    total_params = 0

    for k in base_keys:
        tb = base_sd[k]
        tp = pln_sd[k]
        if tb.shape != tp.shape:
            raise ValueError(
                f"Shape mismatch for key {k!r}: {tuple(tb.shape)} vs {tuple(tp.shape)}"
            )
        if tb.dtype != tp.dtype:
            raise ValueError(f"Dtype mismatch for key {k!r}: {tb.dtype} vs {tp.dtype}")
        grp = classify_loop_param_key(k)
        sub = classify_loop_submodule_key(k)
        group_keys[grp].append(k)
        submodule_keys.setdefault(sub, []).append(k)
        total_params += int(tb.numel())

    assigned_keys = [k for g in CANONICAL_MODULE_GROUPS for k in group_keys[g]]
    if len(assigned_keys) != len(base_keys) or len(set(assigned_keys)) != len(base_keys):
        raise RuntimeError("Partition is not disjoint and exhaustive")

    groups_meta: dict[str, dict[str, Any]] = {}
    for g in CANONICAL_MODULE_GROUPS:
        g_params = sum(int(base_sd[k].numel()) for k in group_keys[g])
        groups_meta[g] = {
            "keys": group_keys[g],
            "n_tensors": len(group_keys[g]),
            "n_params": g_params,
            "param_fraction": float(g_params / total_params) if total_params > 0 else 0.0,
        }

    submodules_meta: dict[str, dict[str, Any]] = {}
    for sub, keys in submodule_keys.items():
        s_params = sum(int(base_sd[k].numel()) for k in keys)
        submodules_meta[sub] = {
            "group": classify_loop_param_key(keys[0]),
            "keys": keys,
            "n_tensors": len(keys),
            "n_params": s_params,
            "param_fraction": float(s_params / total_params) if total_params > 0 else 0.0,
        }

    return {
        "total_tensors": len(base_keys),
        "total_params": total_params,
        "n_leftover_keys": 0,
        "n_overlap_keys": 0,
        "groups": groups_meta,
        "submodules": submodules_meta,
    }


# ---------------------------------------------------------------------------
# 2. Zero-Gradient State-Dict Surgery & Linear Weight Soups
# ---------------------------------------------------------------------------


def build_surgical_graft_state_dict(
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
    graft_groups: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Construct a detached CPU FP32 state dict grafting ``graft_groups`` from PLN onto Base."""
    validate_and_partition_state_dicts(base_sd, pln_sd)
    unknown = [g for g in graft_groups if g not in CANONICAL_MODULE_GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown graft_groups {unknown!r}; expected subset of {CANONICAL_MODULE_GROUPS}"
        )
    graft_set = set(graft_groups)

    out: dict[str, torch.Tensor] = {}
    for k in sorted(base_sd.keys()):
        grp = classify_loop_param_key(k)
        src = pln_sd[k] if grp in graft_set else base_sd[k]
        t = src.detach().to(device="cpu")
        out[k] = t.to(dtype=torch.float32).clone() if t.is_floating_point() else t.clone()
    return out


def build_linear_soup_state_dict(
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
    lam: float,
) -> dict[str, torch.Tensor]:
    """Construct exact linear weight soup ``theta(lam) = (1 - lam) * Base + lam * PLN``.

    Guarantees bit-exact identity at ``lam == 0.0`` (``Base``) and ``lam == 1.0``
    (``PLN``), with detached CPU FP32 tensors and zero aliasing.
    """
    validate_and_partition_state_dicts(base_sd, pln_sd)
    lam_f = float(lam)
    if not math.isfinite(lam_f) or lam_f < 0.0 or lam_f > 1.0:
        raise ValueError(f"lam must be finite and in [0.0, 1.0], got {lam!r}")

    out: dict[str, torch.Tensor] = {}
    for k in sorted(base_sd.keys()):
        tb = base_sd[k].detach().to(device="cpu")
        tp = pln_sd[k].detach().to(device="cpu")
        if lam_f == 0.0:
            out[k] = tb.to(dtype=torch.float32).clone() if tb.is_floating_point() else tb.clone()
        elif lam_f == 1.0:
            out[k] = tp.to(dtype=torch.float32).clone() if tp.is_floating_point() else tp.clone()
        elif tb.is_floating_point():
            mixed = (1.0 - lam_f) * tb.to(dtype=torch.float64) + lam_f * tp.to(dtype=torch.float64)
            out[k] = mixed.to(dtype=torch.float32).contiguous()
        else:
            out[k] = tb.clone()
    return out


def build_interp17_variant_state_dict(
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
    variant_name: str,
) -> dict[str, torch.Tensor]:
    """Build the exact FP32 state dict for any canonical INTERP #17 variant name."""
    if variant_name not in INTERP17_VARIANT_SPECS:
        raise KeyError(
            f"Unknown INTERP #17 variant {variant_name!r}; expected one of {CANONICAL_INTERP17_VARIANTS}"
        )
    spec = INTERP17_VARIANT_SPECS[variant_name]
    kind = spec["kind"]
    if kind in {"reference", "graft"}:
        return build_surgical_graft_state_dict(base_sd, pln_sd, spec["graft_groups"])
    return build_linear_soup_state_dict(base_sd, pln_sd, float(spec["lam"]))


# ---------------------------------------------------------------------------
# 3. Part 17A: Weight-Diff & Spectral Forensics
# ---------------------------------------------------------------------------


def _matricize_for_svd(t: torch.Tensor) -> torch.Tensor:
    """Convert an arbitrary parameter delta tensor into a 2D FP64 matrix for exact SVD.

    - 1D tensors ``(D,)`` -> ``(1, D)`` (rank 1).
    - 2D tensors ``(M, N)`` -> ``(M, N)``.
    - 3D tensors ``(S, D, O)`` (e.g., ``SpatialUnsharedPolicyHead`` ``(64, 512, 68)``) ->
      ``(S * O, D)`` via ``permute(0, 2, 1).reshape(-1, D)`` so the full ``D``-dim
      feature readout rank is preserved rather than artificially capped at ``S = 64``.
    - Higher-dimensional tensors -> ``(shape[0], -1)``.
    """
    t64 = t.detach().to(device="cpu", dtype=torch.float64)
    if t64.ndim <= 1:
        return t64.reshape(1, -1)
    if t64.ndim == 2:
        return t64
    if t64.ndim == 3:
        return t64.permute(0, 2, 1).reshape(-1, int(t64.shape[1]))
    return t64.reshape(int(t64.shape[0]), -1)


def compute_tensor_spectral_stats(
    delta_w: torch.Tensor,
    *,
    top_k: int = 5,
    sv_eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact SVD spectral statistics for a single weight-diff tensor ``Delta W``.

    Uses the **Roy & Vetterli (2007)** effective rank definition:
    ``p_i = sigma_i / sum_j sigma_j`` over ``sigma_i > sv_eps``,
    ``effective_rank = exp(-sum_i p_i * log(p_i))``, alongside the
    **stable rank** ``||Delta W||_F^2 / sigma_1^2``.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    mat = _matricize_for_svd(delta_w)
    m_rows, m_cols = int(mat.shape[0]), int(mat.shape[1])
    max_rank = min(m_rows, m_cols)
    frob = float(torch.linalg.norm(mat).item())

    if frob <= sv_eps:
        return {
            "shape": [int(s) for s in delta_w.shape],
            "matricized_shape": [m_rows, m_cols],
            "numel": int(delta_w.numel()),
            "frobenius_norm": frob,
            "max_rank": max_rank,
            "spectral_norm": 0.0,
            "top_singular_values": [0.0] * min(top_k, max_rank),
            "effective_rank": 0.0,
            "effective_rank_ratio": 0.0,
            "stable_rank": 0.0,
            "top1_energy_fraction": 0.0,
            "top5_energy_fraction": 0.0,
        }

    sv = torch.linalg.svdvals(mat).numpy()  # descending FP64
    sv_pos = sv[sv > sv_eps]
    if sv_pos.size == 0:
        eff_rank = 0.0
        stable_rank = 0.0
    else:
        p = sv_pos / float(np.sum(sv_pos))
        entropy = float(-np.sum(p * np.log(p)))
        eff_rank = float(math.exp(entropy))
        stable_rank = float((frob * frob) / (float(sv[0]) * float(sv[0])))

    frob_sq = frob * frob
    top1_energy = float((sv[0] * sv[0]) / frob_sq)
    top5_energy = float(np.sum(sv[:5] ** 2) / frob_sq)

    return {
        "shape": [int(s) for s in delta_w.shape],
        "matricized_shape": [m_rows, m_cols],
        "numel": int(delta_w.numel()),
        "frobenius_norm": frob,
        "max_rank": max_rank,
        "spectral_norm": float(sv[0]),
        "top_singular_values": [float(x) for x in sv[:top_k]],
        "effective_rank": eff_rank,
        "effective_rank_ratio": float(eff_rank / max_rank) if max_rank > 0 else 0.0,
        "stable_rank": stable_rank,
        "top1_energy_fraction": top1_energy,
        "top5_energy_fraction": top5_energy,
    }


def _aggregate_key_collection_forensics(
    keys: Sequence[str],
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
    per_tensor: Mapping[str, dict[str, Any]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Aggregate exact L2/cosine/spectral statistics over a subset of state-dict keys."""
    frob_diff_sq = 0.0
    base_norm_sq = 0.0
    pln_norm_sq = 0.0
    dot_bp = 0.0
    param_count = 0

    mat_eranks: list[float] = []
    mat_sranks: list[float] = []
    mat_weights: list[float] = []
    all_svs: list[float] = []
    dominant_key = ""
    dominant_frob = -1.0

    for k in keys:
        tb = base_sd[k].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        tp = pln_sd[k].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        td = tp - tb
        d_sq = float(torch.dot(td, td).item())
        b_sq = float(torch.dot(tb, tb).item())
        p_sq = float(torch.dot(tp, tp).item())
        dot_bp += float(torch.dot(tb, tp).item())

        frob_diff_sq += d_sq
        base_norm_sq += b_sq
        pln_norm_sq += p_sq
        n_el = int(tb.numel())
        param_count += n_el

        t_stat = per_tensor[k]
        if t_stat["frobenius_norm"] > dominant_frob:
            dominant_frob = float(t_stat["frobenius_norm"])
            dominant_key = k
        all_svs.extend(t_stat["top_singular_values"])
        if t_stat["max_rank"] > 1:
            mat_eranks.append(float(t_stat["effective_rank"]))
            mat_sranks.append(float(t_stat["stable_rank"]))
            mat_weights.append(float(n_el))

    frob_diff = math.sqrt(max(frob_diff_sq, 0.0))
    base_norm = math.sqrt(max(base_norm_sq, 0.0))
    pln_norm = math.sqrt(max(pln_norm_sq, 0.0))
    rel_drift = float(frob_diff / base_norm) if base_norm > 1e-12 else 0.0
    denom = base_norm * pln_norm
    cos_sim = float(np.clip(dot_bp / denom, -1.0, 1.0)) if denom > 1e-12 else 1.0

    if mat_eranks:
        w_arr = np.asarray(mat_weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        erank_mean = float(np.mean(mat_eranks))
        erank_weighted = float(np.sum(np.asarray(mat_eranks) * w_arr) / w_sum)
        srank_mean = float(np.mean(mat_sranks))
        srank_weighted = float(np.sum(np.asarray(mat_sranks) * w_arr) / w_sum)
    else:
        erank_mean = 1.0 if frob_diff > 1e-12 else 0.0
        erank_weighted = erank_mean
        srank_mean = erank_mean
        srank_weighted = erank_mean

    top_svs_sorted = sorted(all_svs, reverse=True)[:top_k]

    return {
        "n_tensors": len(keys),
        "param_count": param_count,
        "frobenius_diff": frob_diff,
        "base_norm": base_norm,
        "pln_norm": pln_norm,
        "relative_drift": rel_drift,
        "cosine_similarity": cos_sim,
        "n_matrix_tensors": len(mat_eranks),
        "effective_rank_mean": erank_mean,
        "effective_rank_param_weighted": erank_weighted,
        "stable_rank_mean": srank_mean,
        "stable_rank_param_weighted": srank_weighted,
        "top5_singular_values_across_tensors": top_svs_sorted,
        "dominant_tensor": dominant_key,
        "dominant_tensor_frobenius_diff": max(dominant_frob, 0.0),
    }


def compute_weight_diff_forensics(
    base_sd: Mapping[str, torch.Tensor],
    pln_sd: Mapping[str, torch.Tensor],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute full Part 17A weight-diff & spectral forensics (global, 5 groups, 18 submodules, all tensors)."""
    partition = validate_and_partition_state_dicts(base_sd, pln_sd)
    all_keys = sorted(base_sd.keys())

    per_tensor: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        tb = base_sd[k].detach().to(device="cpu", dtype=torch.float64)
        tp = pln_sd[k].detach().to(device="cpu", dtype=torch.float64)
        delta = tp - tb
        spec = compute_tensor_spectral_stats(delta, top_k=top_k)
        b_norm = float(torch.linalg.norm(tb).item())
        p_norm = float(torch.linalg.norm(tp).item())
        denom = b_norm * p_norm
        cos = float(np.clip(torch.sum(tb * tp).item() / denom, -1.0, 1.0)) if denom > 1e-12 else 1.0
        per_tensor[k] = {
            "group": classify_loop_param_key(k),
            "submodule": classify_loop_submodule_key(k),
            "base_norm": b_norm,
            "pln_norm": p_norm,
            "relative_drift": float(spec["frobenius_norm"] / b_norm) if b_norm > 1e-12 else 0.0,
            "cosine_similarity": cos,
            **spec,
        }

    global_stats = _aggregate_key_collection_forensics(
        all_keys, base_sd, pln_sd, per_tensor, top_k=top_k
    )
    by_group: dict[str, dict[str, Any]] = {}
    for g in CANONICAL_MODULE_GROUPS:
        g_keys = partition["groups"][g]["keys"]
        by_group[g] = {
            "param_fraction": partition["groups"][g]["param_fraction"],
            **_aggregate_key_collection_forensics(g_keys, base_sd, pln_sd, per_tensor, top_k=top_k),
        }

    by_submodule: dict[str, dict[str, Any]] = {}
    for sub, sub_meta in partition["submodules"].items():
        by_submodule[sub] = {
            "group": sub_meta["group"],
            "param_fraction": sub_meta["param_fraction"],
            **_aggregate_key_collection_forensics(
                sub_meta["keys"], base_sd, pln_sd, per_tensor, top_k=top_k
            ),
        }

    ranked_groups_by_rel_drift = sorted(
        CANONICAL_MODULE_GROUPS,
        key=lambda g: by_group[g]["relative_drift"],
        reverse=True,
    )
    ranked_submodules_by_rel_drift = sorted(
        by_submodule.keys(),
        key=lambda s: by_submodule[s]["relative_drift"],
        reverse=True,
    )

    return sanitize_for_json(
        {
            "effective_rank_definition": (
                "Roy-Vetterli (2007): exp(-sum_i p_i log p_i) with p_i = sigma_i / sum_j sigma_j"
            ),
            "stable_rank_definition": "||Delta W||_F^2 / sigma_1^2",
            "partition_verification": {
                "total_tensors": partition["total_tensors"],
                "total_params": partition["total_params"],
                "n_leftover_keys": partition["n_leftover_keys"],
                "n_overlap_keys": partition["n_overlap_keys"],
                "group_param_counts": {
                    g: partition["groups"][g]["n_params"] for g in CANONICAL_MODULE_GROUPS
                },
                "group_tensor_counts": {
                    g: partition["groups"][g]["n_tensors"] for g in CANONICAL_MODULE_GROUPS
                },
            },
            "global": global_stats,
            "by_group": by_group,
            "by_submodule": by_submodule,
            "ranked_groups_by_relative_drift": ranked_groups_by_rel_drift,
            "ranked_submodules_by_relative_drift": ranked_submodules_by_rel_drift,
            "per_tensor": per_tensor,
        }
    )


# ---------------------------------------------------------------------------
# 4. Part 17C-4: Exact Linear CKA & Latent Trajectory Geometry
# ---------------------------------------------------------------------------


def _to_2d_f64(arr: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        a = arr.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        a = np.asarray(arr, dtype=np.float64)
    if a.ndim < 2:
        raise ValueError(f"{name} must have ndim >= 2, got shape {a.shape}")
    if a.shape[0] < 2:
        raise ValueError(f"{name} must have at least 2 samples, got {a.shape[0]}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(a.reshape(a.shape[0], -1), dtype=np.float64)


def compute_linear_cka(
    x: np.ndarray | torch.Tensor,
    y: np.ndarray | torch.Tensor,
) -> float:
    """Compute exact centered Linear CKA (Kornblith et al., 2019) via dual Gram matrices.

    For column-centered ``X_c (N, D_x)`` and ``Y_c (N, D_y)``, the Gram matrices
    ``K = X_c X_c^T`` and ``L = Y_c Y_c^T`` are already doubly centered, so
    ``tr(K L) / (||K||_F * ||L||_F) == ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)``
    exactly while costing only ``O(N^2 (D_x + D_y))`` (``< 15 ms`` for ``N=200, D=32768``).
    """
    x2 = _to_2d_f64(x, "x")
    y2 = _to_2d_f64(y, "y")
    if x2.shape[0] != y2.shape[0]:
        raise ValueError(f"Sample count mismatch: x has {x2.shape[0]}, y has {y2.shape[0]}")

    xc = x2 - np.mean(x2, axis=0, keepdims=True)
    yc = y2 - np.mean(y2, axis=0, keepdims=True)

    k_gram = xc @ xc.T
    l_gram = yc @ yc.T

    norm_k = float(np.linalg.norm(k_gram, ord="fro"))
    norm_l = float(np.linalg.norm(l_gram, ord="fro"))
    if norm_k <= 1e-15 or norm_l <= 1e-15:
        return 0.0

    hsic_xy = float(np.sum(k_gram * l_gram))
    return float(np.clip(hsic_xy / (norm_k * norm_l), 0.0, 1.0))


def compute_latent_geometry_from_deltas(
    global_deltas: np.ndarray | torch.Tensor,
    relative_deltas: np.ndarray | torch.Tensor,
    final_state: np.ndarray | torch.Tensor,
    base_final_state: np.ndarray | torch.Tensor,
    *,
    state_norms: np.ndarray | torch.Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute WSP contraction, velocity profile, CKA, cosine, and L2 drift at ``r=R``."""
    g_del = (
        global_deltas.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(global_deltas, torch.Tensor)
        else np.asarray(global_deltas, dtype=np.float64)
    )
    r_del = (
        relative_deltas.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(relative_deltas, torch.Tensor)
        else np.asarray(relative_deltas, dtype=np.float64)
    )
    if g_del.ndim != 2 or r_del.shape != g_del.shape:
        raise ValueError(
            f"global_deltas {g_del.shape} and relative_deltas {r_del.shape} must be matching 2D (N, R)"
        )
    n_samples, n_loops = int(g_del.shape[0]), int(g_del.shape[1])
    if n_samples < 2 or n_loops < 2:
        raise ValueError(f"Need N >= 2 and R >= 2, got N={n_samples}, R={n_loops}")

    h_var = (
        final_state.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(final_state, torch.Tensor)
        else np.asarray(final_state, dtype=np.float64)
    )
    h_base = (
        base_final_state.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(base_final_state, torch.Tensor)
        else np.asarray(base_final_state, dtype=np.float64)
    )
    if h_var.shape != h_base.shape or h_var.shape[0] != n_samples:
        raise ValueError(
            f"final_state {h_var.shape} and base_final_state {h_base.shape} must match (N={n_samples}, ...)"
        )

    # Reconstruct state norms (N, R+1) if only pre-cached global & relative deltas were passed.
    if state_norms is not None:
        s_norms = (
            state_norms.detach().cpu().numpy().astype(np.float64, copy=False)
            if isinstance(state_norms, torch.Tensor)
            else np.asarray(state_norms, dtype=np.float64)
        )
        if s_norms.shape != (n_samples, n_loops + 1):
            raise ValueError(
                f"state_norms must have shape ({n_samples}, {n_loops + 1}), got {s_norms.shape}"
            )
    else:
        s_norms = np.empty((n_samples, n_loops + 1), dtype=np.float64)
        s_norms[:, :n_loops] = g_del / np.maximum(r_del, 1e-8)
        s_norms[:, n_loops] = np.linalg.norm(h_var.reshape(n_samples, -1), axis=-1)

    mean_vel = np.mean(g_del, axis=0)
    mean_rel_vel = np.mean(r_del, axis=0)
    mean_norms = np.mean(s_norms, axis=0)

    # Per-position and aggregate WSP contraction ratios
    ratio_r_over_1_per_pos = g_del[:, -1] / np.maximum(g_del[:, 0], eps)
    mid = n_loops // 2
    early_mean_per_pos = np.mean(g_del[:, :mid], axis=1)
    late_mean_per_pos = np.mean(g_del[:, mid:], axis=1)
    late_over_early_per_pos = late_mean_per_pos / np.maximum(early_mean_per_pos, eps)

    step_ratios = g_del[:, 1:] / np.maximum(g_del[:, :-1], eps)
    geom_step_factor_per_pos = np.exp(np.mean(np.log(np.maximum(step_ratios, eps)), axis=1))

    norm_growth_per_pos = np.max(s_norms[:, 1:], axis=1) / np.maximum(s_norms[:, 1], eps)

    # Alignment against base_r8 at r=R
    cka = compute_linear_cka(h_var, h_base)

    v_flat = h_var.reshape(n_samples, -1)
    b_flat = h_base.reshape(n_samples, -1)
    v_norm_row = np.linalg.norm(v_flat, axis=1)
    b_norm_row = np.linalg.norm(b_flat, axis=1)
    board_cos = np.sum(v_flat * b_flat, axis=1) / np.maximum(v_norm_row * b_norm_row, eps)
    board_cos = np.clip(board_cos, -1.0, 1.0)

    if h_var.ndim == 3:
        v_sq = np.linalg.norm(h_var, axis=-1)
        b_sq = np.linalg.norm(h_base, axis=-1)
        sq_cos = np.sum(h_var * h_base, axis=-1) / np.maximum(v_sq * b_sq, eps)
        mean_sq_cos = float(np.mean(np.clip(sq_cos, -1.0, 1.0)))
    else:
        mean_sq_cos = float(np.mean(board_cos))

    rel_l2 = float(
        np.linalg.norm(v_flat - b_flat, ord="fro")
        / max(float(np.linalg.norm(b_flat, ord="fro")), eps)
    )

    return sanitize_for_json(
        {
            "n_samples": n_samples,
            "num_loops": n_loops,
            "mean_step_velocity": [float(x) for x in mean_vel],
            "mean_relative_step_velocity": [float(x) for x in mean_rel_vel],
            "mean_state_norm": [float(x) for x in mean_norms],
            "contraction_ratio_r8_over_r1_ratio_of_means": float(
                mean_vel[-1] / max(float(mean_vel[0]), eps)
            ),
            "contraction_ratio_r8_over_r1_mean": float(np.mean(ratio_r_over_1_per_pos)),
            "late_to_early_velocity_ratio_ratio_of_means": float(
                np.mean(mean_vel[mid:]) / max(float(np.mean(mean_vel[:mid])), eps)
            ),
            "late_to_early_velocity_ratio_mean": float(np.mean(late_over_early_per_pos)),
            "mean_step_contraction_factor": float(np.mean(geom_step_factor_per_pos)),
            "norm_growth_ratio_mean": float(np.mean(norm_growth_per_pos)),
            "cka_vs_base_r8": cka,
            "mean_board_cosine_vs_base_r8": float(np.mean(board_cos)),
            "mean_square_cosine_vs_base_r8": mean_sq_cos,
            "relative_l2_vs_base_r8": rel_l2,
        }
    )


def compute_latent_geometry_metrics(
    states_seq: Sequence[torch.Tensor | np.ndarray],
    base_final_state: torch.Tensor | np.ndarray,
) -> dict[str, Any]:
    """Compute WSP trajectory geometry and Base-alignment directly from ``[h_0..h_R]``."""
    if len(states_seq) < 3:
        raise ValueError(f"states_seq must contain at least R+1 >= 3 states, got {len(states_seq)}")
    state_tensors = [
        s.detach().to(device="cpu", dtype=torch.float32)
        if isinstance(s, torch.Tensor)
        else torch.from_numpy(np.asarray(s, dtype=np.float32))
        for s in states_seq
    ]
    deltas = compute_step_deltas(state_tensors)
    return compute_latent_geometry_from_deltas(
        deltas["global_deltas"],
        deltas["relative_deltas"],
        state_tensors[-1],
        base_final_state,
        state_norms=deltas["state_norms"],
    )


# ---------------------------------------------------------------------------
# 5. Exact FP32 Trunk-Sharing Acceleration (Zero Numerical Approximation)
# ---------------------------------------------------------------------------


class CachedTrunkBackend:
    """FEN5-keyed FP32 cache of pre-coda recurrent states ``h_R (64, D)``.

    Any two ``LoopChessTransformer`` variants with identical ``prelude`` and
    ``core`` weights (for example, ``base_r8`` with all 4 post-core grafts, OR
    ``graft_core`` with ``graft_core_coda_pol``) execute identical FP32 operations
    through loop ``R`` and can share a single ``CachedTrunkBackend`` with ``< 1e-6``
    bit-identity to full forward passes.
    """

    def __init__(
        self,
        trunk_model: torch.nn.Module | None,
        *,
        num_loops: int = 8,
        device: str | torch.device = "cpu",
    ) -> None:
        self.trunk_model = trunk_model
        if self.trunk_model is not None:
            self.trunk_model.eval()
        self.num_loops = int(num_loops)
        self.device = torch.device(device)
        self._cache: dict[str, np.ndarray] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_trunk_evals: int = 0

    def __len__(self) -> int:
        return len(self._cache)

    def stats(self) -> dict[str, int]:
        """Return exact cache telemetry counters."""
        return {
            "cache_size": len(self._cache),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "total_trunk_evals": int(self.total_trunk_evals),
        }

    def put_cached(self, fen5: str, state_h: np.ndarray) -> None:
        """Insert a precomputed ``(64, D)`` FP32 trunk state under canonical ``fen5``."""
        key = canonical_fen5(fen5)
        self._cache[key] = np.ascontiguousarray(state_h, dtype=np.float32).copy()

    def get_cached(self, fen5: str) -> np.ndarray | None:
        """Retrieve a cached ``(64, D)`` FP32 trunk state if present."""
        entry = self._cache.get(fen5)
        if entry is not None:
            return entry
        try:
            key = canonical_fen5(fen5)
        except ValueError:
            return None
        return self._cache.get(key)

    def _run_trunk_batch(self, boards: list[chess.Board]) -> np.ndarray:
        from chessfm.chess_transformer.board_encoding import encode_fen_mode0

        if self.trunk_model is None:
            raise RuntimeError("CachedTrunkBackend has trunk_model=None on a cache miss")
        encoded = np.stack([encode_fen_mode0(b.fen(), flip_if_black=True) for b in boards], axis=0)
        x = torch.from_numpy(encoded).to(device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            e = self.trunk_model.forward_prelude(x)
            h = e
            for loop_idx in range(self.num_loops):
                h = self.trunk_model.forward_core_step(
                    h, e, loop_idx=loop_idx, total_loops=self.num_loops
                )
        return np.ascontiguousarray(h.detach().cpu().to(dtype=torch.float32).numpy())

    def get_or_compute_trunk_states(
        self,
        boards: Sequence[chess.Board],
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return ``(B, 64, D)`` FP32 trunk states, computing only cache-missing FEN5s."""
        if not boards:
            return np.zeros((0, 64, 0), dtype=np.float32)

        keys = [canonical_fen5(b.fen()) for b in boards]
        missing_boards: list[chess.Board] = []
        missing_keys: list[str] = []
        queued: set[str] = set()

        for b, key in zip(boards, keys, strict=True):
            if key in self._cache or key in queued:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                queued.add(key)
                missing_keys.append(key)
                missing_boards.append(b)

        if missing_boards:
            bs = max(1, int(batch_size))
            for start in range(0, len(missing_boards), bs):
                chunk_b = missing_boards[start : start + bs]
                chunk_k = missing_keys[start : start + bs]
                states = self._run_trunk_batch(chunk_b)
                for idx, key in enumerate(chunk_k):
                    self._cache[key] = np.ascontiguousarray(states[idx], dtype=np.float32).copy()
                self.total_trunk_evals += len(chunk_b)

        first = self._cache[keys[0]]
        out = np.empty((len(keys), first.shape[0], first.shape[1]), dtype=np.float32)
        for i, key in enumerate(keys):
            out[i] = self._cache[key]
        return out


class TrunkSharedReadoutBackend:
    """Exact FP32 readout backend sharing a :class:`CachedTrunkBackend` across coda/head variants.

    Implements both :class:`~chessfm.interp.interp15.RawLogitBackend`
    (``evaluate_raw_batch``) and :class:`~chessfm.engine.mcts.BatchInferenceBackend`
    (``evaluate_batch``), matching :class:`~chessfm.interp.interp15.PyTorchRawLogitBackend`
    verbatim.
    """

    def __init__(
        self,
        trunk_cache: CachedTrunkBackend,
        readout_model: torch.nn.Module,
        *,
        device: str | torch.device = "cpu",
        trunk_batch_size: int = 32,
    ) -> None:
        self.trunk_cache = trunk_cache
        self.readout_model = readout_model
        self.readout_model.eval()
        self.device = torch.device(device)
        self.trunk_batch_size = max(1, int(trunk_batch_size))
        self.total_readout_evals: int = 0

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run ``readout_model.forward_coda`` on cached/computed FP32 trunk states."""
        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, VOCAB_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        h_arr = self.trunk_cache.get_or_compute_trunk_states(
            boards, batch_size=self.trunk_batch_size
        )
        h_t = torch.from_numpy(h_arr).to(device=self.device, dtype=torch.float32)
        with torch.inference_mode():
            outputs = self.readout_model.forward_coda(h_t)
            policy_logits = outputs["policy_logits"].float()
            wdl_probs = torch.softmax(outputs["wdl_logits"].float(), dim=-1)
            raw_mlh = outputs["mlh"].float().squeeze(-1)
            mlh_plies = torch.expm1(raw_mlh.clamp(min=0.0, max=6.0)).clamp(min=0.0, max=200.0)

        self.total_readout_evals += batch_size
        return (
            policy_logits.cpu().numpy().astype(np.float32),
            wdl_probs.cpu().numpy().astype(np.float32),
            mlh_plies.cpu().numpy().astype(np.float32),
        )

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return legal-masked FP32 ``(policy_probs, wdl_probs, mlh_plies)`` at ``tau=1.0``."""
        raw_logits, wdl_probs, mlh_plies = self.evaluate_raw_batch(boards)
        pol_probs = policy_probs_from_raw_logits(raw_logits, boards, temperature=1.0)
        return pol_probs, wdl_probs, mlh_plies


# ---------------------------------------------------------------------------
# 6. Part 17C-1/2/3: Multi-Regime Paired Evaluators & Pareto Frontier
# ---------------------------------------------------------------------------


def _build_reference_contrasts(
    per_pos_by_variant: Mapping[str, Mapping[str, np.ndarray]],
    variant_order: Sequence[str],
    *,
    reference_name: str,
    metrics: Sequence[str],
    n_permutations: int,
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    raw_contrasts: dict[str, dict[str, Any]] = {}
    for i, var in enumerate(variant_order):
        if var == reference_name:
            continue
        cname = f"{var}_vs_{reference_name}"
        raw_contrasts[cname] = compare_models_paired_13b(
            per_pos_by_variant[var],
            per_pos_by_variant[reference_name],
            metrics=metrics,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + 100 * i,
        )
    return adjust_pairwise_contrasts_holm(raw_contrasts)


def evaluate_interp17_nodes1(
    policy_logits_by_variant: Mapping[str, np.ndarray | torch.Tensor],
    wdl_logits_by_variant: Mapping[str, np.ndarray | torch.Tensor],
    cp_losses_by_variant: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_variant: Mapping[str, Sequence[bool | float] | np.ndarray],
    *,
    sf_wdl_probs: np.ndarray | torch.Tensor,
    sf_cp: np.ndarray | torch.Tensor,
    legal_masks: np.ndarray | torch.Tensor,
    sf_best_idx: np.ndarray | torch.Tensor,
    reference_base: str = "base_r8",
    reference_pln: str = "pln_r8",
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate all variants on paired ``bench200`` ``nodes=1`` (CP loss, WDL calibration, entropy)."""
    variant_order = list(policy_logits_by_variant.keys())
    if not variant_order:
        raise ValueError("policy_logits_by_variant must be non-empty")
    for req in (reference_base, reference_pln):
        if req not in policy_logits_by_variant:
            raise KeyError(f"Missing required reference variant {req!r}")

    variants_summary: dict[str, dict[str, Any]] = {}
    per_pos_by_variant: dict[str, dict[str, np.ndarray]] = {}

    for var in variant_order:
        move_m = compute_move_cp_loss_metrics(
            cp_losses_by_variant[var],
            sf_match_by_variant[var],
        )
        wdl_m = compute_wdl_calibration_metrics(
            wdl_logits_by_variant[var],
            sf_wdl_probs,
            sf_cp,
        )
        pol_m = compute_policy_breadth_and_sharpness(
            policy_logits_by_variant[var],
            legal_masks,
            sf_best_idx,
            sf_best_idx=sf_best_idx,
            ks=(1, 3, 5),
        )
        variants_summary[var] = {
            "n_samples": move_m["n_samples"],
            "mean_cp_loss": move_m["mean_cp_loss"],
            "std_cp_loss": move_m["std_cp_loss"],
            "median_cp_loss": move_m["median_cp_loss"],
            "n_blunders_100cp": move_m["n_blunders_100cp"],
            "blunder_rate_100cp": move_m["blunder_rate_100cp"],
            "n_severe_300cp": move_m["n_severe_300cp"],
            "severe_blunder_rate_300cp": move_m["severe_blunder_rate_300cp"],
            "n_sf_top1_matches": move_m["n_sf_top1_matches"],
            "sf_top1_match_rate": move_m["sf_top1_match_rate"],
            "brier_wdl_3class": wdl_m["brier_wdl_3class"],
            "brier_expected_score": wdl_m["brier_expected_score"],
            "ece": wdl_m["ece"],
            "mae_expected_score": wdl_m["mae_expected_score"],
            "spearman_r_wdl": wdl_m["spearman_r_wdl"],
            "entropy_mean": pol_m["entropy_mean"],
            "norm_entropy_mean": pol_m["norm_entropy_mean"],
            "eff_branching_mean": pol_m["eff_branching_mean"],
            "top1_recall_sf": pol_m["top1_recall_sf"],
            "top3_recall_sf": pol_m["top3_recall_sf"],
            "top5_recall_sf": pol_m["top5_recall_sf"],
        }
        per_pos_by_variant[var] = {
            "cp_loss": move_m["per_position"]["cp_loss"],
            "is_blunder_100cp": move_m["per_position"]["is_blunder_100cp"],
            "sf_best_match": move_m["per_position"]["sf_best_match"],
            "brier_wdl_3class": wdl_m["per_position"]["brier_wdl_3class"],
            "brier_expected_score": wdl_m["per_position"]["brier_expected_score"],
            "entropy": pol_m["per_position"]["entropy"],
        }

    contrasts_vs_base = _build_reference_contrasts(
        per_pos_by_variant,
        variant_order,
        reference_name=reference_base,
        metrics=_NODES1_PAIRED_METRICS,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    contrasts_vs_pln = _build_reference_contrasts(
        per_pos_by_variant,
        variant_order,
        reference_name=reference_pln,
        metrics=_NODES1_PAIRED_METRICS,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 50_000,
    )

    return sanitize_for_json(
        {
            "n_variants": len(variant_order),
            "variant_order": variant_order,
            "reference_base": reference_base,
            "reference_pln": reference_pln,
            "variants": variants_summary,
            "contrasts_vs_base_r8": contrasts_vs_base,
            "contrasts_vs_pln_r8": contrasts_vs_pln,
        }
    )


def evaluate_interp17_puzzles(
    solved_full_by_variant: Mapping[str, Sequence[bool] | np.ndarray],
    solved_ply1_by_variant: Mapping[str, Sequence[bool] | np.ndarray],
    *,
    reference_base: str = "base_r8",
    reference_pln: str = "pln_r8",
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate all variants on disjoint Lichess tactics with Wilson CIs, McNemar, and Holm-Bonferroni."""
    variant_order = list(solved_full_by_variant.keys())
    if not variant_order:
        raise ValueError("solved_full_by_variant must be non-empty")
    if set(variant_order) != set(solved_ply1_by_variant.keys()):
        raise ValueError("solved_full_by_variant and solved_ply1_by_variant keys must match")
    for req in (reference_base, reference_pln):
        if req not in solved_full_by_variant:
            raise KeyError(f"Missing required reference variant {req!r}")

    full_arrs: dict[str, np.ndarray] = {}
    ply1_arrs: dict[str, np.ndarray] = {}
    per_pos: dict[str, dict[str, np.ndarray]] = {}
    variants_summary: dict[str, dict[str, Any]] = {}

    n_ref: int | None = None
    for var in variant_order:
        f_arr = np.asarray(solved_full_by_variant[var], dtype=bool).ravel()
        p_arr = np.asarray(solved_ply1_by_variant[var], dtype=bool).ravel()
        if f_arr.size == 0 or f_arr.size != p_arr.size:
            raise ValueError(
                f"Invalid puzzle vector lengths for {var!r}: {f_arr.size}, {p_arr.size}"
            )
        if n_ref is None:
            n_ref = int(f_arr.size)
        elif int(f_arr.size) != n_ref:
            raise ValueError(f"Puzzle length mismatch for {var!r}: {f_arr.size} != {n_ref}")
        full_arrs[var] = f_arr
        ply1_arrs[var] = p_arr
        per_pos[var] = {
            "solved_full": f_arr.astype(np.float64),
            "solved_ply1": p_arr.astype(np.float64),
        }
        n_full = int(np.sum(f_arr))
        n_ply1 = int(np.sum(p_arr))
        full_ci = wilson_proportion_ci(n_full, n_ref)
        ply1_ci = wilson_proportion_ci(n_ply1, n_ref)
        variants_summary[var] = {
            "n_puzzles": n_ref,
            "n_solved_full": n_full,
            "full_solve_acc": full_ci["rate"],
            "full_solve_wilson_ci95": [full_ci["ci_low"], full_ci["ci_high"]],
            "n_solved_ply1": n_ply1,
            "ply1_acc": ply1_ci["rate"],
            "ply1_wilson_ci95": [ply1_ci["ci_low"], ply1_ci["ci_high"]],
        }

    def _puzzle_family_contrasts(ref_name: str, seed_offset: int) -> dict[str, Any]:
        perm_contrasts = _build_reference_contrasts(
            per_pos,
            variant_order,
            reference_name=ref_name,
            metrics=("solved_full", "solved_ply1"),
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + seed_offset,
        )
        mcnemar_full_ps: dict[str, float] = {}
        mcnemar_ply1_ps: dict[str, float] = {}
        contingencies: dict[str, dict[str, Any]] = {}
        for var in variant_order:
            if var == ref_name:
                continue
            cname = f"{var}_vs_{ref_name}"
            c_full = compute_dark_tactics_contingency(full_arrs[ref_name], full_arrs[var])
            c_ply1 = compute_dark_tactics_contingency(ply1_arrs[ref_name], ply1_arrs[var])
            mcnemar_full_ps[cname] = float(c_full["mcnemar_net"]["p_two_sided"])
            mcnemar_ply1_ps[cname] = float(c_ply1["mcnemar_net"]["p_two_sided"])
            contingencies[cname] = {
                "full": {
                    "n_recovered": c_full["n_recovered"],
                    "n_regressed": c_full["n_regressed"],
                    "net_gain_count": c_full["net_gain_count"],
                    "net_delta_acc": c_full["net_delta_acc"],
                    "mcnemar_p_two": c_full["mcnemar_net"]["p_two_sided"],
                    "mcnemar_p_one": c_full["mcnemar_net"]["p_one_sided"],
                },
                "ply1": {
                    "n_recovered": c_ply1["n_recovered"],
                    "n_regressed": c_ply1["n_regressed"],
                    "net_gain_count": c_ply1["net_gain_count"],
                    "net_delta_acc": c_ply1["net_delta_acc"],
                    "mcnemar_p_two": c_ply1["mcnemar_net"]["p_two_sided"],
                    "mcnemar_p_one": c_ply1["mcnemar_net"]["p_one_sided"],
                },
            }

        holm_full = holm_bonferroni_adjust(mcnemar_full_ps)
        holm_ply1 = holm_bonferroni_adjust(mcnemar_ply1_ps)
        merged: dict[str, Any] = {}
        for cname in contingencies:
            contingencies[cname]["full"]["mcnemar_p_two_holm"] = float(holm_full[cname])
            contingencies[cname]["ply1"]["mcnemar_p_two_holm"] = float(holm_ply1[cname])
            merged[cname] = {
                "mcnemar": contingencies[cname],
                "paired_permutation": perm_contrasts[cname],
            }
        return merged

    return sanitize_for_json(
        {
            "n_puzzles": n_ref,
            "n_variants": len(variant_order),
            "variant_order": variant_order,
            "reference_base": reference_base,
            "reference_pln": reference_pln,
            "variants": variants_summary,
            "contrasts_vs_base_r8": _puzzle_family_contrasts(reference_base, 0),
            "contrasts_vs_pln_r8": _puzzle_family_contrasts(reference_pln, 50_000),
        }
    )


def compute_pareto_frontier(
    points: Mapping[str, tuple[float, float]],
    *,
    minimize_x: bool = True,
    minimize_y: bool = True,
) -> dict[str, Any]:
    """Identify the exact non-dominated Pareto frontier over named 2D points.

    Point ``A`` dominates ``B`` iff ``A`` is at least as good as ``B`` on both
    objectives and strictly better on at least one objective (tolerance ``1e-12``).
    """
    if not points:
        raise ValueError("points must be non-empty")

    sx = 1.0 if minimize_x else -1.0
    sy = 1.0 if minimize_y else -1.0
    scaled = {name: (sx * float(x), sy * float(y)) for name, (x, y) in points.items()}

    frontier: list[str] = []
    dominated_by: dict[str, list[str]] = {}
    for name, (ax, ay) in scaled.items():
        doms = [
            other
            for other, (bx, by) in scaled.items()
            if other != name
            and bx <= ax + 1e-12
            and by <= ay + 1e-12
            and (bx < ax - 1e-12 or by < ay - 1e-12)
        ]
        if doms:
            dominated_by[name] = sorted(doms)
        else:
            frontier.append(name)

    frontier.sort(key=lambda n: (scaled[n][0], scaled[n][1], n))
    return sanitize_for_json(
        {
            "minimize_x": bool(minimize_x),
            "minimize_y": bool(minimize_y),
            "pareto_optimal": frontier,
            "dominated_by": dominated_by,
            "points": {k: [float(v[0]), float(v[1])] for k, v in points.items()},
        }
    )


def evaluate_interp17_mcts64_causal(
    cp_losses_by_variant: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_variant: Mapping[str, Sequence[bool | float] | np.ndarray],
    *,
    nodes1_summary: Mapping[str, Mapping[str, Any]] | None = None,
    puzzles_summary: Mapping[str, Mapping[str, Any]] | None = None,
    blend50_reference_cp_loss: float = 8.71875,
    reference_base: str = "base_r8",
    reference_pln: str = "pln_r8",
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate all variants on paired ``MCTS-64`` with localization & Pareto-dominance analysis."""
    variant_order = list(cp_losses_by_variant.keys())
    if not variant_order:
        raise ValueError("cp_losses_by_variant must be non-empty")
    if set(variant_order) != set(sf_match_by_variant.keys()):
        raise ValueError("cp_losses_by_variant and sf_match_by_variant keys must match")
    for req in (reference_base, reference_pln):
        if req not in cp_losses_by_variant:
            raise KeyError(f"Missing required reference variant {req!r}")

    variants_summary: dict[str, dict[str, Any]] = {}
    per_pos: dict[str, dict[str, np.ndarray]] = {}
    for var in variant_order:
        m = compute_move_cp_loss_metrics(cp_losses_by_variant[var], sf_match_by_variant[var])
        variants_summary[var] = {k: v for k, v in m.items() if k != "per_position"}
        per_pos[var] = m["per_position"]

    contrasts_vs_base = _build_reference_contrasts(
        per_pos,
        variant_order,
        reference_name=reference_base,
        metrics=_MCTS_PAIRED_METRICS,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    contrasts_vs_pln = _build_reference_contrasts(
        per_pos,
        variant_order,
        reference_name=reference_pln,
        metrics=_MCTS_PAIRED_METRICS,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed + 50_000,
    )

    base_cp = float(variants_summary[reference_base]["mean_cp_loss"])
    pln_cp = float(variants_summary[reference_pln]["mean_cp_loss"])
    gap_base_minus_pln = base_cp - pln_cp

    def _gap_recovery(cp_val: float) -> float | None:
        if abs(gap_base_minus_pln) <= 1e-12:
            return None
        return float((base_cp - cp_val) / gap_base_minus_pln)

    single_module_attribution: dict[str, dict[str, Any]] = {}
    for grp, g_var in _SINGLE_MODULE_GRAFTS:
        if g_var in variants_summary:
            g_cp = float(variants_summary[g_var]["mean_cp_loss"])
            single_module_attribution[grp] = {
                "variant": g_var,
                "mean_cp_loss": g_cp,
                "delta_vs_base_r8": float(g_cp - base_cp),
                "delta_vs_pln_r8": float(g_cp - pln_cp),
                "mcts64_gap_recovery_fraction": _gap_recovery(g_cp),
            }

    soup_vs_blend50: dict[str, dict[str, Any]] = {}
    for s_var in ("soup_025", "soup_050", "soup_075"):
        if s_var in variants_summary:
            s_cp = float(variants_summary[s_var]["mean_cp_loss"])
            soup_vs_blend50[s_var] = {
                "mean_cp_loss": s_cp,
                "delta_vs_base_r8": float(s_cp - base_cp),
                "delta_vs_pln_r8": float(s_cp - pln_cp),
                "delta_vs_phase13_logit_blend50": float(s_cp - float(blend50_reference_cp_loss)),
                "beats_phase13_logit_blend50": bool(s_cp < float(blend50_reference_cp_loss)),
                "mcts64_gap_recovery_fraction": _gap_recovery(s_cp),
            }

    pareto: dict[str, Any] = {}
    if nodes1_summary is not None:
        shared_n1 = [v for v in variant_order if v in nodes1_summary]
        if shared_n1:
            pareto["nodes1_cp_loss_vs_mcts64_cp_loss"] = compute_pareto_frontier(
                {
                    v: (
                        float(nodes1_summary[v]["mean_cp_loss"]),
                        float(variants_summary[v]["mean_cp_loss"]),
                    )
                    for v in shared_n1
                },
                minimize_x=True,
                minimize_y=True,
            )
            pareto["nodes1_wdl_brier_vs_mcts64_cp_loss"] = compute_pareto_frontier(
                {
                    v: (
                        float(nodes1_summary[v]["brier_wdl_3class"]),
                        float(variants_summary[v]["mean_cp_loss"]),
                    )
                    for v in shared_n1
                },
                minimize_x=True,
                minimize_y=True,
            )
    if puzzles_summary is not None:
        shared_p = [v for v in variant_order if v in puzzles_summary]
        if shared_p:
            pareto["puzzles_full_acc_vs_mcts64_cp_loss"] = compute_pareto_frontier(
                {
                    v: (
                        float(puzzles_summary[v]["full_solve_acc"]),
                        float(variants_summary[v]["mean_cp_loss"]),
                    )
                    for v in shared_p
                },
                minimize_x=False,
                minimize_y=True,
            )

    ranked_by_mcts64 = sorted(
        variant_order,
        key=lambda v: (
            float(variants_summary[v]["mean_cp_loss"]),
            -float(variants_summary[v]["sf_top1_match_rate"]),
            v,
        ),
    )

    return sanitize_for_json(
        {
            "n_variants": len(variant_order),
            "variant_order": variant_order,
            "reference_base": reference_base,
            "reference_pln": reference_pln,
            "phase13_logit_blend50_reference_cp_loss": float(blend50_reference_cp_loss),
            "ranked_by_mcts64_cp_loss": ranked_by_mcts64,
            "variants": variants_summary,
            "contrasts_vs_base_r8": contrasts_vs_base,
            "contrasts_vs_pln_r8": contrasts_vs_pln,
            "single_module_attribution": single_module_attribution,
            "soup_vs_phase13_logit_blend50": soup_vs_blend50,
            "pareto_frontiers": pareto,
        }
    )


__all__ = [
    "CANONICAL_INTERP17_VARIANTS",
    "CANONICAL_MODULE_GROUPS",
    "CachedTrunkBackend",
    "INTERP17_VARIANT_SPECS",
    "TrunkSharedReadoutBackend",
    "build_interp17_variant_state_dict",
    "build_linear_soup_state_dict",
    "build_surgical_graft_state_dict",
    "classify_loop_param_key",
    "classify_loop_submodule_key",
    "compute_latent_geometry_from_deltas",
    "compute_latent_geometry_metrics",
    "compute_linear_cka",
    "compute_pareto_frontier",
    "compute_tensor_spectral_stats",
    "compute_weight_diff_forensics",
    "evaluate_interp17_mcts64_causal",
    "evaluate_interp17_nodes1",
    "evaluate_interp17_puzzles",
    "validate_and_partition_state_dicts",
]
