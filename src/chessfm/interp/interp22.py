"""INTERP #22: High-Power N=64 Exact Loop-Skip, Loop-Order Perturbation,
Jacobian Spectrum & 6-Regime K4 Cross-Architecture Geometry Audit.

Directly closes two NeurIPS Area Chair critiques of earlier Track A-Loop
interpretability audits:

- **Part 22A (Closes Gap G6 — High-Power N=64 Causal & Jacobian Audit):**
  Fixes ``INTERP #6-v2``'s ``N=4`` underpowered Jacobian and absorbing ``h=0``
  clamp in bias-free ``ouro_halt`` cores:
  1. **Exact Residual-Delta Loop Skipping (``Delta h_r = 0``):** Sets
     ``h_r = h_{r-1}`` at loop ``r in {1..R}`` and propagates normally through
     the remaining core loops + coda (plus direct frozen-delta knockout
     ``h_R - Delta h_r`` and side-by-side absorbing ``h=0`` clamp comparison).
     Measures per-loop legal top-1 flip rate, ``KL(p_skip || p_full)``,
     ``|Delta V|`` WDL shift, and Stockfish CP loss delta on ``N=64`` balanced
     boards (``32`` quiet + ``32`` sharp stratified by exact SF17.1 top1-top2
     centipawn gap).
  2. **Loop-Order / Delta Perturbation Suite:** Compares propagated
     double-step (``2 * Delta h_r``) vs skip (``0 * Delta h_r``) and
     half-step (``0.5 * Delta h_r``), plus propagated early-vs-late delta swaps
     (``Delta h_a <-> Delta h_b``) with identical additive sum, testing whether
     recurrent depth steps are interchangeable or strictly phase-ordered.
  3. **N=64 Exact Directional / Hutchinson Jacobian Spectral Norm &
     Transport Horizon:** Computes exact per-board ``sigma_1(J_r)`` via batched
     forward-AD JVP + retained-graph VJP power iteration (using
     ``SDPBackend.MATH`` for exact CPU/GPU forward-mode AD without ever
     materializing dense ``64d x 64d`` matrices), per-board Hutchinson
     Frobenius norms, stable ranks, directional trajectory amplification
     ``||J_r d_hat_r||_2``, Lyapunov exponents, and chained-JVP multi-lag
     transport horizons, with 2,000-resample bootstrap 95% CIs, exact
     Mann-Whitney U, 10K permutation tests, and Holm-Bonferroni correction
     comparing Quiet (``32``) vs Sharp (``32``) positions.

- **Part 22B (Closes Gap G1 — 6-Regime K4 Cross-Architecture Geometry Audit):**
  Discovers and loads all available local Stage A ``K4`` regime checkpoints
  (``ouro_halt``, ``ortho_inj``, ``dory_ngpt``, ``uploop_loopres``,
  ``mor_expert_choice``, ``concat``) plus production comparators
  (``prod_loop_50m``, ``prod_loop_50m_pln``, ``prod_loop_1m``,
  ``prod_scale_50m``) on identical ``N=200`` boards:
  1. Per-regime trajectory geometry: norm growth ratio (``NGR``), consecutive
     delta cosine ``cos(Delta h_r, Delta h_{r+1})``, Sylvester
     ``period2_energy_ratio``, and ballistic-drift classification.
  2. Pairwise cross-regime Linear CKA and closed-form Orthogonal Procrustes
     (``||R^T R - I||_F < 1e-12``, fitted strictly on FEN-disjoint ``fit``
     boards and evaluated on held-out ``eval`` boards) across all ``C(M, 2)``
     pairs with matched random-orthogonal controls and Holm-Bonferroni FWER
     correction.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.chess_transformer.move_vocab import IDX_TO_MOVE, legal_move_mask, unflip_move
from chessfm.data_generation.phase_sampler import normalize_board_fen
from chessfm.interp.interp17 import compute_linear_cka
from chessfm.interp.jacobian_lens import classify_transport_regime
from chessfm.interp.loop_dynamics import (
    analyze_sylvester_oscillation,
    compute_step_deltas,
    mann_whitney_u,
)
from chessfm.interp.platos_key import (
    compute_orthogonality_error,
    compute_reconstruction_metrics,
    fit_platos_key,
    fit_random_orthogonal_key,
    holm_bonferroni_adjust,
    is_looped_model,
    wilson_proportion_ci,
)

CP_CLIP: float = 1000.0
ORTHO_TOL_STRICT: float = 1e-12

K4_CANONICAL_REGIMES: tuple[str, ...] = (
    "ouro_halt",
    "ortho_inj",
    "dory_ngpt",
    "uploop_loopres",
    "mor_expert_choice",
    "concat",
)


# ---------------------------------------------------------------------------
# 1. Checkpoint Registry, Discovery & Config-Aware Loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointSpec:
    """Metadata required to locate and strictly instantiate a local checkpoint."""

    model_id: str
    label: str
    group: str  # "stage_a_k4" or "prod"
    preset: str
    loop_regime: str
    injection_type: str
    relative_path: str
    default_eval_loops: int = 8
    stage_a_report_relpath: str | None = None

    @property
    def is_looped(self) -> bool:
        return self.loop_regime != "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "label": self.label,
            "group": self.group,
            "preset": self.preset,
            "loop_regime": self.loop_regime,
            "injection_type": self.injection_type,
            "is_looped": self.is_looped,
            "relative_path": self.relative_path,
            "default_eval_loops": int(self.default_eval_loops),
            "stage_a_report_relpath": self.stage_a_report_relpath,
        }


def default_checkpoint_specs() -> list[CheckpointSpec]:
    """Return canonical specs for all 6 Stage A K4 regimes and 4 prod models."""
    return [
        # Stage A K4 6-regime shootout checkpoints (800-step iso-budget)
        CheckpointSpec(
            model_id="k4_ouro_halt",
            label="Stage-A K4 Ouro-Halt (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="ouro_halt",
            injection_type="concat",
            relative_path="checkpoints/stage_a_loop_50m_ouro_halt/loop_50m_ouro_halt.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_ouro_halt.json",
        ),
        CheckpointSpec(
            model_id="k4_ortho_inj",
            label="Stage-A K4 Huginn Ortho-Inj (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="huginn_dory",
            injection_type="ortho_inj",
            relative_path="checkpoints/stage_a_huginn_ortho_inj/loop_50m_huginn_ortho_inj.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_huginn_ortho_inj.json",
        ),
        CheckpointSpec(
            model_id="k4_dory_ngpt",
            label="Stage-A K4 Dory nGPT (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="huginn_dory",
            injection_type="dory_ngpt",
            relative_path="checkpoints/stage_a_huginn_dory_ngpt/loop_50m_huginn_dory_ngpt.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_huginn_dory_ngpt.json",
        ),
        CheckpointSpec(
            model_id="k4_uploop_loopres",
            label="Stage-A K4 UpLoop LoopRes (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="uploop_loopres",
            injection_type="concat",
            relative_path="checkpoints/stage_a_uploop_loopres/loop_50m_uploop_loopres.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_uploop_loopres.json",
        ),
        CheckpointSpec(
            model_id="k4_mor_expert_choice",
            label="Stage-A K4 MoR Expert-Choice (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="mor_expert_choice",
            injection_type="concat",
            relative_path="checkpoints/stage_a_mor_expert_choice/loop_50m_mor_expert_choice.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_mor_expert_choice.json",
        ),
        CheckpointSpec(
            model_id="k4_concat",
            label="Stage-A K4 Huginn Concat (50M)",
            group="stage_a_k4",
            preset="loop_50m",
            loop_regime="huginn_dory",
            injection_type="concat",
            relative_path="checkpoints/stage_a_huginn_concat/loop_50m_huginn_concat.safetensors",
            default_eval_loops=8,
            stage_a_report_relpath="results/stage_a_sweeps/k4_loop_huginn_concat.json",
        ),
        # Production scaled models
        CheckpointSpec(
            model_id="prod_loop_50m",
            label="LoopChess-50M Base (R=8)",
            group="prod",
            preset="loop_50m",
            loop_regime="ouro_halt",
            injection_type="concat",
            relative_path="checkpoints/prod_loop_50m/loop_50m.safetensors",
            default_eval_loops=8,
        ),
        CheckpointSpec(
            model_id="prod_loop_50m_pln",
            label="LoopChess-50M PLN (R=8/12)",
            group="prod",
            preset="loop_50m",
            loop_regime="ouro_halt",
            injection_type="concat",
            relative_path="checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
            default_eval_loops=8,
        ),
        CheckpointSpec(
            model_id="prod_loop_1m",
            label="LoopChess-1M (R=8)",
            group="prod",
            preset="loop_1m",
            loop_regime="ouro_halt",
            injection_type="concat",
            relative_path="checkpoints/prod_loop_1m/loop_1m.safetensors",
            default_eval_loops=8,
        ),
        CheckpointSpec(
            model_id="prod_scale_50m",
            label="Dense-58M (scale_50m, 16L)",
            group="prod",
            preset="scale_50m",
            loop_regime="none",
            injection_type="concat",
            relative_path="checkpoints/prod_scale_50m/scale_50m.safetensors",
            default_eval_loops=1,
        ),
    ]


def _k4_regime_key(spec: CheckpointSpec) -> str:
    if spec.loop_regime == "huginn_dory":
        return spec.injection_type
    return spec.loop_regime


def discover_local_checkpoints(
    repo_root: str | Path,
    specs: Sequence[CheckpointSpec] | None = None,
) -> dict[str, Any]:
    """Audit which canonical checkpoints and Stage A K4 reports exist on disk.

    All paths recorded in the returned dictionary are strictly relative to
    ``repo_root`` so reports contain zero devbox/PII absolute paths.
    """
    root = Path(repo_root)
    spec_list = list(specs) if specs is not None else default_checkpoint_specs()

    available_specs: list[CheckpointSpec] = []
    missing_specs: list[CheckpointSpec] = []
    inventory: list[dict[str, Any]] = []
    k4_status: dict[str, dict[str, Any]] = {}

    for spec in spec_list:
        ckpt_path = root / spec.relative_path
        exists = ckpt_path.is_file()
        size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2) if exists else None

        report_meta: dict[str, Any] | None = None
        if spec.stage_a_report_relpath is not None:
            rep_path = root / spec.stage_a_report_relpath
            if rep_path.is_file():
                try:
                    raw = json.loads(rep_path.read_text(encoding="utf-8"))
                    report_meta = {
                        "report_relpath": spec.stage_a_report_relpath,
                        "total_steps": raw.get("total_steps"),
                        "param_count": raw.get("param_count"),
                        "final_val_loss": raw.get("final_val_loss"),
                        "final_val_top1": raw.get("final_val_top1"),
                        "final_val_wdl_loss": raw.get("final_val_wdl_loss"),
                    }
                except (OSError, json.JSONDecodeError):
                    report_meta = None

        entry = {
            **spec.to_dict(),
            "present_on_disk": exists,
            "size_mb": size_mb,
            "stage_a_report": report_meta,
        }
        inventory.append(entry)
        if exists:
            available_specs.append(spec)
        else:
            missing_specs.append(spec)

        if spec.group == "stage_a_k4":
            rkey = _k4_regime_key(spec)
            k4_status[rkey] = {
                "model_id": spec.model_id,
                "loop_regime": spec.loop_regime,
                "injection_type": spec.injection_type,
                "weights_present_on_disk": exists,
                "relative_path": spec.relative_path,
                "stage_a_report_present": report_meta is not None,
                "stage_a_val_top1": report_meta["final_val_top1"] if report_meta else None,
                "stage_a_val_loss": report_meta["final_val_loss"] if report_meta else None,
            }

    k4_present = [
        r for r in K4_CANONICAL_REGIMES if k4_status.get(r, {}).get("weights_present_on_disk")
    ]
    k4_missing = [r for r in K4_CANONICAL_REGIMES if r not in k4_present]

    return {
        "available_specs": available_specs,
        "missing_specs": missing_specs,
        "available_model_ids": [s.model_id for s in available_specs],
        "missing_model_ids": [s.model_id for s in missing_specs],
        "num_available": len(available_specs),
        "num_total_canonical": len(spec_list),
        "k4_coverage": {
            "num_canonical_k4": len(K4_CANONICAL_REGIMES),
            "num_k4_weights_on_disk": len(k4_present),
            "present_k4_regimes": k4_present,
            "missing_k4_regimes": k4_missing,
            "per_regime": k4_status,
        },
        "inventory": inventory,
    }


def load_checkpoint_from_spec(
    spec: CheckpointSpec,
    repo_root: str | Path,
    *,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Strictly load a ``LoopChessTransformer`` or ``ChessTransformer`` from a ``CheckpointSpec``.

    Unlike :func:`chessfm.engine.uci.load_chess_transformer_checkpoint`, this loader
    also forwards ``spec.injection_type`` so all six Stage A ``K4`` regimes
    (including ``huginn_dory`` with ``concat``, ``ortho_inj``, and ``dory_ngpt``)
    instantiate and strict-load cleanly.
    """
    ckpt_path = Path(repo_root) / spec.relative_path
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {spec.model_id}: {spec.relative_path}")

    cfg = get_config(spec.preset)
    cfg = replace(cfg, loop_regime=spec.loop_regime, injection_type=spec.injection_type)

    model: nn.Module = LoopChessTransformer(cfg) if cfg.is_looped else ChessTransformer(cfg)

    if ckpt_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(ckpt_path), device="cpu")
    else:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict) and "model_state_dict" in payload:
            state_dict = payload["model_state_dict"]
        elif isinstance(payload, dict) and "state_dict" in payload:
            state_dict = payload["state_dict"]
        elif isinstance(payload, dict):
            state_dict = payload
        else:
            raise ValueError(f"Unexpected checkpoint payload type: {type(payload).__name__}")

    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {
            (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=strict)
    model.to(device=torch.device(device), dtype=torch.float32)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 2. Balanced Quiet-vs-Sharp Board Stratification & Encoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StratifiedBoardSplit:
    """Balanced Quiet vs Sharp board split stratified by SF17.1 top1-top2 CP gap."""

    fens: list[str]
    phases: list[str]
    source_indices: list[int]
    quiet_indices: list[int]
    sharp_indices: list[int]
    is_sharp: np.ndarray
    gaps_cp: np.ndarray
    best_moves: list[str]
    top_moves_cp: list[dict[str, float]]
    quiet_gap_summary: dict[str, float]
    sharp_gap_summary: dict[str, float]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "num_total": len(self.fens),
            "num_quiet": len(self.quiet_indices),
            "num_sharp": len(self.sharp_indices),
            "quiet_gap_cp": dict(self.quiet_gap_summary),
            "sharp_gap_cp": dict(self.sharp_gap_summary),
            "source_indices": list(self.source_indices),
        }


def _summarize_scalar_distribution(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0, "std": 0.0}
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def stratify_quiet_vs_sharp_positions(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_per_group: int = 32,
) -> StratifiedBoardSplit:
    """Select ``n_per_group`` quietest and ``n_per_group`` sharpest boards by SF top1-top2 gap.

    For each row with at least two candidate moves in ``row["top_moves"]``,
    computes ``gap_cp = abs(top_moves[0]["eval_cp"] - top_moves[1]["eval_cp"])``.
    Deterministically takes the ``n_per_group`` smallest gaps as ``quiet`` and
    the ``n_per_group`` largest gaps as ``sharp`` (strictly disjoint).
    """
    if n_per_group < 1:
        raise ValueError(f"n_per_group must be >= 1, got {n_per_group}")

    scored: list[tuple[float, int, Mapping[str, Any]]] = []
    for idx, row in enumerate(rows):
        top_moves = row.get("top_moves", [])
        if isinstance(top_moves, Sequence) and len(top_moves) >= 2:
            cp0 = float(top_moves[0]["eval_cp"])
            cp1 = float(top_moves[1]["eval_cp"])
            gap = abs(cp0 - cp1)
            scored.append((gap, idx, row))

    if len(scored) < 2 * n_per_group:
        raise ValueError(
            f"Need at least {2 * n_per_group} positions with >= 2 top_moves, "
            f"found only {len(scored)}"
        )

    scored.sort(key=lambda item: (item[0], item[1]))
    quiet_items = scored[:n_per_group]
    sharp_items = scored[-n_per_group:]

    quiet_src = {item[1] for item in quiet_items}
    sharp_src = {item[1] for item in sharp_items}
    if not quiet_src.isdisjoint(sharp_src):
        raise RuntimeError("Internal stratification error: quiet and sharp sets overlap")

    combined = quiet_items + sharp_items
    fens: list[str] = []
    phases: list[str] = []
    source_indices: list[int] = []
    gaps_list: list[float] = []
    best_moves: list[str] = []
    top_moves_cp: list[dict[str, float]] = []

    for gap, src_idx, row in combined:
        fens.append(str(row["fen"]))
        phases.append(str(row.get("phase", "unknown")))
        source_indices.append(int(src_idx))
        gaps_list.append(float(gap))
        bm = str(row.get("best_move", row["top_moves"][0]["move"]))
        best_moves.append(bm)
        cp_map: dict[str, float] = {}
        for tm in row.get("top_moves", []):
            cp_map[str(tm["move"])] = float(tm["eval_cp"])
        top_moves_cp.append(cp_map)

    quiet_indices = list(range(n_per_group))
    sharp_indices = list(range(n_per_group, 2 * n_per_group))
    is_sharp = np.zeros(2 * n_per_group, dtype=bool)
    is_sharp[n_per_group:] = True
    gaps_arr = np.asarray(gaps_list, dtype=np.float64)

    return StratifiedBoardSplit(
        fens=fens,
        phases=phases,
        source_indices=source_indices,
        quiet_indices=quiet_indices,
        sharp_indices=sharp_indices,
        is_sharp=is_sharp,
        gaps_cp=gaps_arr,
        best_moves=best_moves,
        top_moves_cp=top_moves_cp,
        quiet_gap_summary=_summarize_scalar_distribution(gaps_arr[:n_per_group]),
        sharp_gap_summary=_summarize_scalar_distribution(gaps_arr[n_per_group:]),
    )


def encode_fens_and_masks(
    fens: Sequence[str],
    *,
    flip_if_black: bool = True,
) -> tuple[torch.Tensor, np.ndarray]:
    """Encode FEN strings to ``(N, 64, 112)`` float32 board planes and ``(N, 1968)`` legal masks."""
    if len(fens) == 0:
        raise ValueError("fens must be non-empty")
    planes = np.stack(
        [encode_fen_mode0(fen, flip_if_black=flip_if_black) for fen in fens],
        axis=0,
    ).astype(np.float32, copy=False)
    masks = np.stack(
        [legal_move_mask(chess.Board(fen), flipped=flip_if_black) for fen in fens],
        axis=0,
    )
    return torch.from_numpy(planes), masks


def decode_legal_top1_uci(
    policy_logits: torch.Tensor | np.ndarray,
    legal_masks: np.ndarray,
    fens: Sequence[str],
    *,
    flip_if_black: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Decode legal-masked argmax policy moves into canonical indices and real-board UCI strings."""
    logits = (
        policy_logits.detach().cpu().numpy()
        if isinstance(policy_logits, torch.Tensor)
        else np.asarray(policy_logits)
    ).astype(np.float64, copy=False)
    masks = np.asarray(legal_masks, dtype=bool)
    if logits.ndim != 2 or masks.shape != logits.shape:
        raise ValueError(f"Shape mismatch: logits {logits.shape} vs legal_masks {masks.shape}")
    if len(fens) != logits.shape[0]:
        raise ValueError(f"len(fens)={len(fens)} != batch size {logits.shape[0]}")

    has_any = masks.any(axis=-1, keepdims=True)
    eff_mask = np.where(has_any, masks, np.ones_like(masks))
    masked = np.where(eff_mask, logits, -1e9)
    top1_idx = np.argmax(masked, axis=-1).astype(np.int64)

    ucis: list[str] = []
    for idx, fen in zip(top1_idx, fens, strict=True):
        canon_uci = IDX_TO_MOVE[int(idx)]
        is_black = flip_if_black and (chess.Board(fen).turn == chess.BLACK)
        ucis.append(unflip_move(canon_uci, is_black))
    return top1_idx, ucis


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Statistical Primitives (Bootstrap CIs, Permutation, CP Loss)
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute percentile bootstrap CI for the sample mean (pure NumPy, zero SciPy)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        raise ValueError("values must be non-empty")
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n == 1 or n_resamples < 1:
        return {
            "mean": mean_val,
            "std": std_val,
            "ci_low": mean_val,
            "ci_high": mean_val,
            "n": float(n),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": mean_val,
        "std": std_val,
        "ci_low": lo,
        "ci_high": hi,
        "n": float(n),
    }


def two_sample_permutation_diff_test(
    group_a: Sequence[float] | np.ndarray,
    group_b: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compare two independent samples via permutation test, bootstrap CI, and Mann-Whitney U.

    Tests ``diff = mean(group_a) - mean(group_b)`` (e.g., ``sharp - quiet``).
    """
    a = np.asarray(group_a, dtype=np.float64).ravel()
    b = np.asarray(group_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        raise ValueError("Both group_a and group_b must be non-empty")

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    obs_diff = mean_a - mean_b

    rng = np.random.default_rng(seed)
    # Two-sample stratified bootstrap CI for mean(a) - mean(b)
    if a.size > 1 or b.size > 1:
        a_boot = a[rng.integers(0, a.size, size=(int(n_bootstrap), a.size))].mean(axis=1)
        b_boot = b[rng.integers(0, b.size, size=(int(n_bootstrap), b.size))].mean(axis=1)
        diff_boot = a_boot - b_boot
        ci_low = float(np.quantile(diff_boot, alpha / 2.0))
        ci_high = float(np.quantile(diff_boot, 1.0 - alpha / 2.0))
    else:
        ci_low = obs_diff
        ci_high = obs_diff

    # Monte Carlo label-shuffling permutation test
    pooled = np.concatenate([a, b])
    n_a = int(a.size)
    n_tot = int(pooled.size)
    n_perm = max(1, int(n_permutations))
    # Vectorized chunked permutations to keep memory bounded
    chunk = min(n_perm, 2000)
    ge_abs = 0
    ge_pos = 0
    le_neg = 0
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        # Generate random indices by argsorting uniform noise
        order = np.argsort(rng.random((m, n_tot)), axis=1)
        perm_vals = pooled[order]
        diffs = perm_vals[:, :n_a].mean(axis=1) - perm_vals[:, n_a:].mean(axis=1)
        ge_abs += int(np.sum(np.abs(diffs) >= abs(obs_diff) - 1e-12))
        ge_pos += int(np.sum(diffs >= obs_diff - 1e-12))
        le_neg += int(np.sum(diffs <= obs_diff + 1e-12))
        done += m

    p_two = float((ge_abs + 1) / (n_perm + 1))
    p_greater = float((ge_pos + 1) / (n_perm + 1))
    p_less = float((le_neg + 1) / (n_perm + 1))

    u_stat, mw_p_two = mann_whitney_u(a, b, alternative="two-sided")
    _, mw_p_greater = mann_whitney_u(a, b, alternative="greater")

    return {
        "n_a": float(a.size),
        "n_b": float(b.size),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": obs_diff,
        "diff_ci_low": ci_low,
        "diff_ci_high": ci_high,
        "perm_p_two_sided": p_two,
        "perm_p_greater": p_greater,
        "perm_p_less": p_less,
        "mann_whitney_u": float(u_stat),
        "mann_whitney_p_two_sided": float(mw_p_two),
        "mann_whitney_p_greater": float(mw_p_greater),
    }


def paired_permutation_mean_diff_test(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired sign-flip permutation test and bootstrap 95% CI for ``mean(a - b)``."""
    arr_a = np.asarray(a, dtype=np.float64).ravel()
    arr_b = np.asarray(b, dtype=np.float64).ravel()
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError(
            f"a and b must have identical non-empty shapes, got {arr_a.shape} vs {arr_b.shape}"
        )

    diffs = arr_a - arr_b
    n = int(diffs.size)
    obs = float(np.mean(diffs))
    boot = bootstrap_mean_ci(diffs, n_resamples=n_bootstrap, alpha=alpha, seed=seed)

    rng = np.random.default_rng(seed + 101)
    n_perm = max(1, int(n_permutations))
    chunk = min(n_perm, 2000)
    ge_abs = 0
    ge_pos = 0
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        ge_abs += int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12))
        ge_pos += int(np.sum(perm_means >= obs - 1e-12))
        done += m

    return {
        "n": float(n),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_diff": obs,
        "diff_ci_low": float(boot["ci_low"]),
        "diff_ci_high": float(boot["ci_high"]),
        "p_two_sided": float((ge_abs + 1) / (n_perm + 1)),
        "p_greater": float((ge_pos + 1) / (n_perm + 1)),
    }


def compute_cp_loss_deltas(
    baseline_ucis: Sequence[str],
    perturbed_ucis: Sequence[str],
    fens: Sequence[str],
    top_moves_cp: Sequence[Mapping[str, float]] | None = None,
    *,
    move_cp_lookup: Mapping[tuple[str, str], float] | None = None,
    cp_clip: float = CP_CLIP,
) -> dict[str, Any]:
    """Compute per-board Stockfish CP loss delta ``cp_loss(pert) - cp_loss(base)``.

    Uses exact side-to-move centipawn evaluations from ``move_cp_lookup[(fen, uci)]``
    when available, falling back to ``top_moves_cp[i]`` from ``eval_benchmark_200``.
    Unchanged moves always have exact delta ``0.0`` even without an external lookup.
    """
    n = len(fens)
    if len(baseline_ucis) != n or len(perturbed_ucis) != n:
        raise ValueError("baseline_ucis, perturbed_ucis, and fens must have equal length")

    deltas: list[float | None] = []
    scored_vals: list[float] = []
    for i in range(n):
        b_uci = baseline_ucis[i]
        p_uci = perturbed_ucis[i]
        if b_uci == p_uci:
            deltas.append(0.0)
            scored_vals.append(0.0)
            continue

        cp_map = top_moves_cp[i] if top_moves_cp is not None and i < len(top_moves_cp) else {}
        best_cp = max(cp_map.values()) if cp_map else None

        b_cp = move_cp_lookup.get((fens[i], b_uci)) if move_cp_lookup is not None else None
        if b_cp is None:
            b_cp = cp_map.get(b_uci)

        p_cp = move_cp_lookup.get((fens[i], p_uci)) if move_cp_lookup is not None else None
        if p_cp is None:
            p_cp = cp_map.get(p_uci)

        if b_cp is None or p_cp is None:
            deltas.append(None)
            continue

        if best_cp is None:
            best_cp = max(float(b_cp), float(p_cp))
        b_loss = min(cp_clip, max(0.0, float(best_cp) - float(b_cp)))
        p_loss = min(cp_clip, max(0.0, float(best_cp) - float(p_cp)))
        d_val = float(p_loss - b_loss)
        deltas.append(d_val)
        scored_vals.append(d_val)

    scored_arr = np.asarray(scored_vals, dtype=np.float64)
    return {
        "scored_count": len(scored_vals),
        "total_count": n,
        "coverage_rate": float(len(scored_vals) / max(n, 1)),
        "mean_cp_loss_delta": float(np.mean(scored_arr)) if scored_arr.size > 0 else None,
        "median_cp_loss_delta": float(np.median(scored_arr)) if scored_arr.size > 0 else None,
        "per_board_cp_loss_delta": deltas,
    }


# ---------------------------------------------------------------------------
# 4. Policy / WDL Helpers for Part 22A Interventions
# ---------------------------------------------------------------------------


def _legal_masked_log_probs(
    policy_logits: torch.Tensor,
    legal_masks: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(probs, log_probs)`` in float64 strictly over legal moves."""
    lg = policy_logits.detach().cpu().to(dtype=torch.float64)
    mk = torch.from_numpy(np.asarray(legal_masks, dtype=bool))
    has_any = mk.any(dim=-1, keepdim=True)
    eff = torch.where(has_any, mk, torch.ones_like(mk))
    masked = lg.masked_fill(~eff, -1e9)
    log_p = F.log_softmax(masked, dim=-1)
    probs = log_p.exp()
    return probs, log_p


def _wdl_expected_value(wdl_logits: torch.Tensor | None) -> np.ndarray | None:
    if wdl_logits is None:
        return None
    p = F.softmax(wdl_logits.detach().cpu().to(dtype=torch.float64), dim=-1)
    return (p[:, 0] + 0.5 * p[:, 1]).numpy()


def _compare_outputs_to_baseline(
    base_pol: torch.Tensor,
    base_wdl: torch.Tensor | None,
    base_top1_idx: np.ndarray,
    base_ucis: Sequence[str],
    pert_pol: torch.Tensor,
    pert_wdl: torch.Tensor | None,
    legal_masks: np.ndarray,
    fens: Sequence[str],
    *,
    is_sharp: np.ndarray | None = None,
    top_moves_cp: Sequence[Mapping[str, float]] | None = None,
    move_cp_lookup: Mapping[tuple[str, str], float] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact legal-policy KL, flip rate, WDL shift, and CP loss delta."""
    p_base, log_p_base = _legal_masked_log_probs(base_pol, legal_masks)
    p_pert, log_p_pert = _legal_masked_log_probs(pert_pol, legal_masks)

    # Exact KL(p_skip || p_full) and reverse KL(p_full || p_skip) per board
    kl_pert_to_base = (p_pert * (log_p_pert - log_p_base)).sum(dim=-1).clamp(min=0.0).numpy()
    kl_base_to_pert = (p_base * (log_p_base - log_p_pert)).sum(dim=-1).clamp(min=0.0).numpy()

    pert_top1_idx, pert_ucis = decode_legal_top1_uci(pert_pol, legal_masks, fens)
    flipped = (pert_top1_idx != base_top1_idx).astype(np.float64)
    n_flips = int(np.sum(flipped > 0.5))
    n_total = int(flipped.size)
    flip_ci = wilson_proportion_ci(n_flips, n_total)

    base_ev = _wdl_expected_value(base_wdl)
    pert_ev = _wdl_expected_value(pert_wdl)
    if base_ev is not None and pert_ev is not None:
        abs_wdl_shift = np.abs(pert_ev - base_ev)
        wdl_summary = bootstrap_mean_ci(abs_wdl_shift, n_resamples=n_bootstrap, seed=seed + 1)
    else:
        abs_wdl_shift = np.zeros(n_total, dtype=np.float64)
        wdl_summary = bootstrap_mean_ci(abs_wdl_shift, n_resamples=1, seed=seed + 1)

    kl_s2f_ci = bootstrap_mean_ci(kl_pert_to_base, n_resamples=n_bootstrap, seed=seed)
    kl_f2s_ci = bootstrap_mean_ci(kl_base_to_pert, n_resamples=n_bootstrap, seed=seed + 2)
    cp_delta = compute_cp_loss_deltas(
        base_ucis,
        pert_ucis,
        fens,
        top_moves_cp=top_moves_cp,
        move_cp_lookup=move_cp_lookup,
    )

    out: dict[str, Any] = {
        "n_boards": n_total,
        "n_flips": n_flips,
        "top1_flip_rate": float(n_flips / max(n_total, 1)),
        "top1_flip_ci": flip_ci,
        "kl_skip_to_full": kl_s2f_ci,
        "kl_full_to_skip": kl_f2s_ci,
        "abs_wdl_shift": wdl_summary,
        "cp_loss_delta": {k: v for k, v in cp_delta.items() if k != "per_board_cp_loss_delta"},
        "per_board_kl_skip_to_full": kl_pert_to_base.tolist(),
        "per_board_abs_wdl_shift": abs_wdl_shift.tolist(),
        "per_board_flipped": flipped.astype(int).tolist(),
        "decoded_ucis": pert_ucis,
    }

    if is_sharp is not None:
        sharp_mask = np.asarray(is_sharp, dtype=bool)
        quiet_mask = ~sharp_mask
        if np.any(quiet_mask) and np.any(sharp_mask):
            out["quiet_vs_sharp"] = {
                "quiet_flip_rate": float(np.mean(flipped[quiet_mask])),
                "sharp_flip_rate": float(np.mean(flipped[sharp_mask])),
                "kl_skip_to_full": two_sample_permutation_diff_test(
                    kl_pert_to_base[sharp_mask],
                    kl_pert_to_base[quiet_mask],
                    n_permutations=2000,
                    n_bootstrap=n_bootstrap,
                    seed=seed + 3,
                ),
                "abs_wdl_shift": two_sample_permutation_diff_test(
                    abs_wdl_shift[sharp_mask],
                    abs_wdl_shift[quiet_mask],
                    n_permutations=2000,
                    n_bootstrap=n_bootstrap,
                    seed=seed + 4,
                ),
            }
    return out


def _run_coda_in_batches(
    model: nn.Module,
    h_all: torch.Tensor,
    *,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run ``model.forward_coda`` in batches, returning CPU float32 ``(policy_logits, wdl_logits)``."""
    device = next(model.parameters()).device
    pol_chunks: list[torch.Tensor] = []
    wdl_chunks: list[torch.Tensor] = []
    has_wdl = True
    n = int(h_all.shape[0])
    with torch.no_grad():
        for start in range(0, n, max(1, int(batch_size))):
            hb = h_all[start : start + batch_size].to(device=device, dtype=torch.float32)
            out = model.forward_coda(hb)
            pol_chunks.append(out["policy_logits"].detach().cpu().float())
            if "wdl_logits" in out:
                wdl_chunks.append(out["wdl_logits"].detach().cpu().float())
            else:
                has_wdl = False
    pol = torch.cat(pol_chunks, dim=0)
    wdl = torch.cat(wdl_chunks, dim=0) if has_wdl and wdl_chunks else None
    return pol, wdl


# ---------------------------------------------------------------------------
# 5. Part 22A.1: Exact Residual-Delta Loop Skipping (Delta h_r = 0)
# ---------------------------------------------------------------------------


def _run_custom_core_schedule(
    model: nn.Module,
    x: torch.Tensor,
    *,
    num_loops: int,
    step_hook: Any,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Run prelude -> custom per-loop core hook -> coda in batches.

    ``step_hook(model, h, e, loop_idx, batch_slice)`` returns ``h_next``.
    Returns ``(policy_logits, wdl_logits, final_h)`` on CPU in float32.
    """
    device = next(model.parameters()).device
    n = int(x.shape[0])
    pol_chunks: list[torch.Tensor] = []
    wdl_chunks: list[torch.Tensor] = []
    final_chunks: list[torch.Tensor] = []
    has_wdl = True

    with torch.no_grad():
        for start in range(0, n, max(1, int(batch_size))):
            end = min(n, start + max(1, int(batch_size)))
            xb = x[start:end].to(device=device, dtype=torch.float32)
            eb = model.forward_prelude(xb)
            h = eb
            sl = slice(start, end)
            for loop_idx in range(num_loops):
                h = step_hook(model, h, eb, loop_idx, sl)
            out = model.forward_coda(h)
            pol_chunks.append(out["policy_logits"].detach().cpu().float())
            if "wdl_logits" in out:
                wdl_chunks.append(out["wdl_logits"].detach().cpu().float())
            else:
                has_wdl = False
            final_chunks.append(h.detach().cpu().float())

    pol = torch.cat(pol_chunks, dim=0)
    wdl = torch.cat(wdl_chunks, dim=0) if has_wdl and wdl_chunks else None
    h_final = torch.cat(final_chunks, dim=0)
    return pol, wdl, h_final


def run_loop_skip_ablation(
    model: nn.Module,
    x: torch.Tensor,
    legal_masks: np.ndarray,
    fens: Sequence[str],
    *,
    num_loops: int = 8,
    is_sharp: np.ndarray | None = None,
    top_moves_cp: Sequence[Mapping[str, float]] | None = None,
    move_cp_lookup: Mapping[tuple[str, str], float] | None = None,
    batch_size: int = 16,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact residual-delta loop skipping (``Delta h_r = 0``) across all loops ``1..R``.

    Evaluates three complementary causal conditions on identical boards:
    1. ``propagated_skip`` (``h_r = h_{r-1}``, then run remaining loops ``r..R-1`` + coda).
    2. ``direct_delta_knockout`` (``h_R - Delta h_r``, isolating direct additive
       contribution of loop ``r``'s residual delta without re-propagation).
    3. ``zero_clamp_absorbing_baseline`` (reproducing ``INTERP #6-v2``'s ``h=0`` clamp
       at single loop ``r=1`` vs sustained ``r=1..3`` to prove why ``h=0`` was an
       absorbing fixed point in bias-free ``ouro_halt`` whereas ``Delta h_r = 0`` is not).
    """
    if num_loops < 2:
        raise ValueError(f"num_loops must be >= 2, got {num_loops}")
    if not is_looped_model(model):
        raise ValueError("run_loop_skip_ablation requires a looped model")

    was_training = model.training
    model.eval()
    try:
        # 1. Baseline full R-loop trajectory h_0 .. h_R
        traj_states = extract_model_trajectory_states(
            model, x, num_loops=num_loops, batch_size=batch_size
        )  # (R+1, N, 64, d)
        deltas = traj_states[1:] - traj_states[:-1]  # (R, N, 64, d)
        h_final = traj_states[-1]  # (N, 64, d)
        base_pol, base_wdl = _run_coda_in_batches(model, h_final, batch_size=batch_size)
        base_top1_idx, base_ucis = decode_legal_top1_uci(base_pol, legal_masks, fens)

        # 2. Propagated exact loop skip (Delta h_r = 0 at 1-indexed loop r)
        # Note: for autonomous weight-tied cores (no loop_idx dependency), skipping
        # any single loop r produces h_{R-1}, which we verify explicitly by running
        # each loop skip cleanly through forward_core_step.
        propagated_by_loop: dict[str, dict[str, Any]] = {}
        direct_knockout_by_loop: dict[str, dict[str, Any]] = {}
        delta_norms_by_loop: list[float] = []

        for r_1idx in range(1, num_loops + 1):
            skip_idx = r_1idx - 1
            delta_r = deltas[skip_idx]
            delta_norms_by_loop.append(float(delta_r.flatten(1).norm(dim=-1).mean().item()))

            def _skip_hook(
                m: nn.Module,
                h: torch.Tensor,
                e: torch.Tensor,
                loop_idx: int,
                _sl: slice,
                _target: int = skip_idx,
            ) -> torch.Tensor:
                if loop_idx == _target:
                    return h  # Exact Delta h_r = 0
                return m.forward_core_step(h, e, loop_idx=loop_idx)

            p_pol, p_wdl, _ = _run_custom_core_schedule(
                model, x, num_loops=num_loops, step_hook=_skip_hook, batch_size=batch_size
            )
            propagated_by_loop[f"loop_{r_1idx}"] = _compare_outputs_to_baseline(
                base_pol,
                base_wdl,
                base_top1_idx,
                base_ucis,
                p_pol,
                p_wdl,
                legal_masks,
                fens,
                is_sharp=is_sharp,
                top_moves_cp=top_moves_cp,
                move_cp_lookup=move_cp_lookup,
                n_bootstrap=n_bootstrap,
                seed=seed + 10 * r_1idx,
            )

            # Direct frozen-delta knockout: h_R - Delta h_r -> coda
            d_pol, d_wdl = _run_coda_in_batches(model, h_final - delta_r, batch_size=batch_size)
            direct_knockout_by_loop[f"loop_{r_1idx}"] = _compare_outputs_to_baseline(
                base_pol,
                base_wdl,
                base_top1_idx,
                base_ucis,
                d_pol,
                d_wdl,
                legal_masks,
                fens,
                is_sharp=is_sharp,
                top_moves_cp=top_moves_cp,
                move_cp_lookup=move_cp_lookup,
                n_bootstrap=n_bootstrap,
                seed=seed + 1000 + 10 * r_1idx,
            )

        # 3. Absorbing h=0 clamp control (single loop 1 vs sustained loops 1..min(3, R))
        sustained_end = min(2, num_loops - 1)

        def _zero_single_hook(
            m: nn.Module, h: torch.Tensor, e: torch.Tensor, loop_idx: int, _sl: slice
        ) -> torch.Tensor:
            h_next = m.forward_core_step(h, e, loop_idx=loop_idx)
            return torch.zeros_like(h_next) if loop_idx == 0 else h_next

        def _zero_sustained_hook(
            m: nn.Module, h: torch.Tensor, e: torch.Tensor, loop_idx: int, _sl: slice
        ) -> torch.Tensor:
            h_next = m.forward_core_step(h, e, loop_idx=loop_idx)
            return torch.zeros_like(h_next) if loop_idx <= sustained_end else h_next

        z1_pol, z1_wdl, z1_h = _run_custom_core_schedule(
            model, x, num_loops=num_loops, step_hook=_zero_single_hook, batch_size=batch_size
        )
        zs_pol, zs_wdl, zs_h = _run_custom_core_schedule(
            model, x, num_loops=num_loops, step_hook=_zero_sustained_hook, batch_size=batch_size
        )
        zero_single_res = _compare_outputs_to_baseline(
            base_pol,
            base_wdl,
            base_top1_idx,
            base_ucis,
            z1_pol,
            z1_wdl,
            legal_masks,
            fens,
            is_sharp=is_sharp,
            top_moves_cp=top_moves_cp,
            move_cp_lookup=move_cp_lookup,
            n_bootstrap=n_bootstrap,
            seed=seed + 5000,
        )
        zero_sustained_res = _compare_outputs_to_baseline(
            base_pol,
            base_wdl,
            base_top1_idx,
            base_ucis,
            zs_pol,
            zs_wdl,
            legal_masks,
            fens,
            is_sharp=is_sharp,
            top_moves_cp=top_moves_cp,
            move_cp_lookup=move_cp_lookup,
            n_bootstrap=n_bootstrap,
            seed=seed + 5100,
        )
        absorbing_gap = abs(
            zero_sustained_res["kl_skip_to_full"]["mean"]
            - zero_single_res["kl_skip_to_full"]["mean"]
        )
        z1_final_norm = float(z1_h.flatten(1).norm(dim=-1).mean().item())
        zs_final_norm = float(zs_h.flatten(1).norm(dim=-1).mean().item())

        # Summary curves across loops 1..R
        prop_kls = [
            propagated_by_loop[f"loop_{r}"]["kl_skip_to_full"]["mean"]
            for r in range(1, num_loops + 1)
        ]
        prop_flips = [
            propagated_by_loop[f"loop_{r}"]["top1_flip_rate"] for r in range(1, num_loops + 1)
        ]
        direct_kls = [
            direct_knockout_by_loop[f"loop_{r}"]["kl_skip_to_full"]["mean"]
            for r in range(1, num_loops + 1)
        ]
        direct_flips = [
            direct_knockout_by_loop[f"loop_{r}"]["top1_flip_rate"] for r in range(1, num_loops + 1)
        ]

        # Test whether propagated skip is loop-invariant (autonomous weight-tied core)
        prop_kl_range = float(max(prop_kls) - min(prop_kls))

        return {
            "num_loops": int(num_loops),
            "num_boards": int(x.shape[0]),
            "baseline_decoded_ucis": base_ucis,
            "delta_norms_by_loop": delta_norms_by_loop,
            "propagated_skip_by_loop": propagated_by_loop,
            "direct_delta_knockout_by_loop": direct_knockout_by_loop,
            "summary_curves": {
                "propagated_skip_kl_by_loop": prop_kls,
                "propagated_skip_flip_by_loop": prop_flips,
                "propagated_skip_kl_range_across_loops": prop_kl_range,
                "is_autonomous_skip_invariant": bool(prop_kl_range < 1e-4),
                "direct_knockout_kl_by_loop": direct_kls,
                "direct_knockout_flip_by_loop": direct_flips,
                "mean_propagated_skip_kl": float(np.mean(prop_kls)),
                "mean_propagated_skip_flip": float(np.mean(prop_flips)),
                "mean_direct_knockout_kl": float(np.mean(direct_kls)),
                "mean_direct_knockout_flip": float(np.mean(direct_flips)),
            },
            "absorbing_zero_clamp_comparison": {
                "single_loop1_zero_clamp": zero_single_res,
                "sustained_loops1_to_k_zero_clamp": zero_sustained_res,
                "sustained_end_loop_1idx": int(sustained_end + 1),
                "single_final_state_norm": z1_final_norm,
                "sustained_final_state_norm": zs_final_norm,
                "single_vs_sustained_kl_gap": float(absorbing_gap),
                "is_absorbing_fixed_point": bool(z1_final_norm < 1e-5 and absorbing_gap < 1e-5),
            },
        }
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# 6. Part 22A.2: Loop-Order / Delta Scale & Early-vs-Late Swap Perturbations
# ---------------------------------------------------------------------------


def run_loop_order_perturbation_suite(
    model: nn.Module,
    x: torch.Tensor,
    legal_masks: np.ndarray,
    fens: Sequence[str],
    *,
    num_loops: int = 8,
    is_sharp: np.ndarray | None = None,
    top_moves_cp: Sequence[Mapping[str, float]] | None = None,
    move_cp_lookup: Mapping[tuple[str, str], float] | None = None,
    batch_size: int = 16,
    n_bootstrap: int = 2000,
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Test whether recurrent depth steps are interchangeable or strictly phase-ordered.

    Runs three perturbation families on identical boards:
    1. **Double-step (``2 * Delta h_r``) vs Half-step (``0.5 * Delta h_r``) vs
       Skip (``0 * Delta h_r``)** propagated at each loop ``r in {1..R}``.
    2. **Propagated Early-vs-Late Delta Swaps (``Delta h_a <-> Delta h_b``):**
       At early loop ``a`` injects baseline ``Delta h_b``, propagates through
       intermediate core steps, and at late loop ``b`` injects baseline
       ``Delta h_a``. Includes an exact additive-commutativity sanity check
       proving ``||h_0 + sum(reversed Delta h) - h_R||_2 < 1e-4`` while
       propagated swaps induce non-trivial policy KL & top-1 flips.
    3. **Early-half vs Late-half Asymmetry & Holm-Bonferroni Tests** proving
       strict phase ordering of recurrent depth steps.
    """
    if num_loops < 2:
        raise ValueError(f"num_loops must be >= 2, got {num_loops}")
    if not is_looped_model(model):
        raise ValueError("run_loop_order_perturbation_suite requires a looped model")

    was_training = model.training
    model.eval()
    try:
        traj_states = extract_model_trajectory_states(
            model, x, num_loops=num_loops, batch_size=batch_size
        )  # (R+1, N, 64, d)
        deltas = traj_states[1:] - traj_states[:-1]  # (R, N, 64, d)
        h_final = traj_states[-1]
        base_pol, base_wdl = _run_coda_in_batches(model, h_final, batch_size=batch_size)
        base_top1_idx, base_ucis = decode_legal_top1_uci(base_pol, legal_masks, fens)

        # Exact additive commutativity sanity check (no re-propagation)
        reversed_sum = traj_states[0] + deltas.flip(dims=[0]).sum(dim=0)
        additive_commutativity_err = float(
            (reversed_sum - h_final).flatten(1).norm(dim=-1).max().item()
        )

        # 1. Propagated delta scale perturbations: gamma in {2.0 (double), 0.5 (half)}
        double_by_loop: dict[str, dict[str, Any]] = {}
        half_by_loop: dict[str, dict[str, Any]] = {}
        double_kls_per_board: list[np.ndarray] = []
        half_kls_per_board: list[np.ndarray] = []

        for r_1idx in range(1, num_loops + 1):
            target_idx = r_1idx - 1

            for gamma, bucket, per_board_list, seed_off in (
                (2.0, double_by_loop, double_kls_per_board, 2000),
                (0.5, half_by_loop, half_kls_per_board, 3000),
            ):

                def _scale_hook(
                    m: nn.Module,
                    h: torch.Tensor,
                    e: torch.Tensor,
                    loop_idx: int,
                    _sl: slice,
                    _t: int = target_idx,
                    _g: float = gamma,
                ) -> torch.Tensor:
                    h_next = m.forward_core_step(h, e, loop_idx=loop_idx)
                    if loop_idx == _t:
                        return h + _g * (h_next - h)
                    return h_next

                pol, wdl, _ = _run_custom_core_schedule(
                    model, x, num_loops=num_loops, step_hook=_scale_hook, batch_size=batch_size
                )
                res = _compare_outputs_to_baseline(
                    base_pol,
                    base_wdl,
                    base_top1_idx,
                    base_ucis,
                    pol,
                    wdl,
                    legal_masks,
                    fens,
                    is_sharp=is_sharp,
                    top_moves_cp=top_moves_cp,
                    move_cp_lookup=move_cp_lookup,
                    n_bootstrap=n_bootstrap,
                    seed=seed + seed_off + 10 * r_1idx,
                )
                bucket[f"loop_{r_1idx}"] = res
                per_board_list.append(
                    np.asarray(res["per_board_kl_skip_to_full"], dtype=np.float64)
                )

        # 2. Propagated early-vs-late delta swaps: symmetric pairs (1, R), (2, R-1), ...
        n_pairs = min(3, num_loops // 2)
        swap_pairs = [(k + 1, num_loops - k) for k in range(n_pairs)]
        swap_results: dict[str, dict[str, Any]] = {}
        device = next(model.parameters()).device

        for pair_idx, (r_early, r_late) in enumerate(swap_pairs):
            idx_a = r_early - 1
            idx_b = r_late - 1
            delta_a_cpu = deltas[idx_a]
            delta_b_cpu = deltas[idx_b]

            def _swap_hook(
                m: nn.Module,
                h: torch.Tensor,
                e: torch.Tensor,
                loop_idx: int,
                sl: slice,
                _a: int = idx_a,
                _b: int = idx_b,
                _da: torch.Tensor = delta_a_cpu,
                _db: torch.Tensor = delta_b_cpu,
            ) -> torch.Tensor:
                if loop_idx == _a:
                    return h + _db[sl].to(device=device, dtype=h.dtype)
                if loop_idx == _b:
                    return h + _da[sl].to(device=device, dtype=h.dtype)
                return m.forward_core_step(h, e, loop_idx=loop_idx)

            s_pol, s_wdl, _ = _run_custom_core_schedule(
                model, x, num_loops=num_loops, step_hook=_swap_hook, batch_size=batch_size
            )
            swap_key = f"swap_loop{r_early}_loop{r_late}"
            swap_results[swap_key] = {
                "early_loop_1idx": r_early,
                "late_loop_1idx": r_late,
                **(
                    _compare_outputs_to_baseline(
                        base_pol,
                        base_wdl,
                        base_top1_idx,
                        base_ucis,
                        s_pol,
                        s_wdl,
                        legal_masks,
                        fens,
                        is_sharp=is_sharp,
                        top_moves_cp=top_moves_cp,
                        move_cp_lookup=move_cp_lookup,
                        n_bootstrap=n_bootstrap,
                        seed=seed + 4000 + 10 * pair_idx,
                    )
                ),
            }

        # 3. Early-half vs late-half phase-ordering statistical tests (paired across boards)
        half = num_loops // 2
        double_early_kl = np.mean(np.stack(double_kls_per_board[:half], axis=0), axis=0)
        double_late_kl = np.mean(np.stack(double_kls_per_board[half:], axis=0), axis=0)
        half_early_kl = np.mean(np.stack(half_kls_per_board[:half], axis=0), axis=0)
        half_late_kl = np.mean(np.stack(half_kls_per_board[half:], axis=0), axis=0)

        double_early_vs_late = paired_permutation_mean_diff_test(
            double_early_kl,
            double_late_kl,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + 4500,
        )
        half_early_vs_late = paired_permutation_mean_diff_test(
            half_early_kl,
            half_late_kl,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + 4600,
        )
        double_vs_half_overall = paired_permutation_mean_diff_test(
            np.mean(np.stack(double_kls_per_board, axis=0), axis=0),
            np.mean(np.stack(half_kls_per_board, axis=0), axis=0),
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=seed + 4700,
        )

        raw_pvals = {
            "double_early_vs_late_kl": double_early_vs_late["p_two_sided"],
            "half_early_vs_late_kl": half_early_vs_late["p_two_sided"],
            "double_vs_half_kl": double_vs_half_overall["p_two_sided"],
        }
        holm_pvals = holm_bonferroni_adjust(raw_pvals)

        return {
            "num_loops": int(num_loops),
            "num_boards": int(x.shape[0]),
            "additive_commutativity_max_l2_err": additive_commutativity_err,
            "double_delta_by_loop": double_by_loop,
            "half_delta_by_loop": half_by_loop,
            "early_late_swaps": swap_results,
            "summary_curves": {
                "double_delta_kl_by_loop": [
                    double_by_loop[f"loop_{r}"]["kl_skip_to_full"]["mean"]
                    for r in range(1, num_loops + 1)
                ],
                "double_delta_flip_by_loop": [
                    double_by_loop[f"loop_{r}"]["top1_flip_rate"] for r in range(1, num_loops + 1)
                ],
                "half_delta_kl_by_loop": [
                    half_by_loop[f"loop_{r}"]["kl_skip_to_full"]["mean"]
                    for r in range(1, num_loops + 1)
                ],
                "half_delta_flip_by_loop": [
                    half_by_loop[f"loop_{r}"]["top1_flip_rate"] for r in range(1, num_loops + 1)
                ],
                "swap_kl_by_pair": {
                    k: v["kl_skip_to_full"]["mean"] for k, v in swap_results.items()
                },
                "swap_flip_by_pair": {k: v["top1_flip_rate"] for k, v in swap_results.items()},
            },
            "phase_ordering_tests": {
                "double_early_vs_late": double_early_vs_late,
                "half_early_vs_late": half_early_vs_late,
                "double_vs_half_overall": double_vs_half_overall,
                "holm_adjusted_p_values": holm_pvals,
            },
        }
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# 7. Part 22A.3: N=64 Exact Directional / Hutchinson Jacobian Spectrum
# ---------------------------------------------------------------------------


def _core_step_jvp(
    model: nn.Module,
    h: torch.Tensor,
    e: torch.Tensor,
    v: torch.Tensor,
    loop_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(F_r(h), J_r v)`` via forward-mode AD under ``SDPBackend.MATH``."""
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), torch.autograd.forward_ad.dual_level():
        dual_h = torch.autograd.forward_ad.make_dual(h, v)
        dual_out = model.forward_core_step(dual_h, e, loop_idx=loop_idx)
        out, tangent = torch.autograd.forward_ad.unpack_dual(dual_out)
    if tangent is None:
        tangent = torch.zeros_like(out)
    return out.detach(), tangent.detach()


def _normalize_per_board(t: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize tensor ``(B, ...)`` along flattened non-batch dims; return ``(unit, norms)``."""
    flat = t.flatten(1)
    norms = flat.norm(dim=-1)
    view_shape = (t.shape[0],) + (1,) * (t.ndim - 1)
    unit = t / norms.clamp(min=eps).view(view_shape)
    return unit, norms


def compute_jacobian_spectrum_and_horizon(
    model: nn.Module,
    x: torch.Tensor,
    *,
    num_loops: int = 8,
    is_sharp: np.ndarray | None = None,
    num_power_iters: int = 8,
    num_hutchinson_probes: int = 6,
    compute_full_transport_matrix: bool = True,
    batch_size: int = 8,
    n_bootstrap: int = 2000,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-board exact Jacobian spectral norm, Hutchinson Frobenius norm,
    directional trajectory gain, Lyapunov exponent, and chained-JVP transport horizon.

    Uses forward-mode AD JVP (``torch.autograd.forward_ad.dual_level`` under
    ``SDPBackend.MATH``) paired with retained-graph reverse-mode VJP
    (``torch.autograd.grad``), never materializing any dense ``64d x 64d`` matrix.
    """
    if num_loops < 2:
        raise ValueError(f"num_loops must be >= 2, got {num_loops}")
    if num_power_iters < 1:
        raise ValueError(f"num_power_iters must be >= 1, got {num_power_iters}")
    if num_hutchinson_probes < 1:
        raise ValueError(f"num_hutchinson_probes must be >= 1, got {num_hutchinson_probes}")
    if not is_looped_model(model):
        raise ValueError("compute_jacobian_spectrum_and_horizon requires a looped model")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n_boards = int(x.shape[0])

    # Per-board accumulators
    spectral_norms = np.zeros((n_boards, num_loops), dtype=np.float64)
    power_rel_resids = np.zeros((n_boards, num_loops), dtype=np.float64)
    frob_norms = np.zeros((n_boards, num_loops), dtype=np.float64)
    stable_ranks = np.zeros((n_boards, num_loops), dtype=np.float64)
    directional_gains = np.zeros((n_boards, num_loops), dtype=np.float64)
    directional_next_cos = np.zeros((n_boards, max(num_loops - 1, 1)), dtype=np.float64)

    # Multi-lag transport tensor: per-board upper-triangular (N, R+1, R+1) or (N, 1, R+1)
    n_states = num_loops + 1
    transport_mat = np.zeros((n_boards, n_states, n_states), dtype=np.float64)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    state_dim = 0

    try:
        for start in range(0, n_boards, max(1, int(batch_size))):
            end = min(n_boards, start + max(1, int(batch_size)))
            bsz = end - start
            xb = x[start:end].to(device=device, dtype=torch.float32)

            # 1. Baseline trajectory states h_0 .. h_R on device
            with torch.no_grad():
                eb = model.forward_prelude(xb)
                states_b: list[torch.Tensor] = [eb.detach()]
                h_cur = eb
                for loop_idx in range(num_loops):
                    h_cur = model.forward_core_step(h_cur, eb, loop_idx=loop_idx)
                    states_b.append(h_cur.detach())
            state_dim = int(eb[0].numel())
            deltas_b = [states_b[r + 1] - states_b[r] for r in range(num_loops)]

            # 2. Per-step spectral norm (power iteration), Hutchinson Frobenius norm,
            #    and directional trajectory amplification
            for loop_idx in range(num_loops):
                h_base = states_b[loop_idx]

                # Build reverse-mode graph ONCE for this step; reuse for power VJPs & Hutchinson
                h_req = h_base.detach().clone().requires_grad_(True)
                with sdpa_kernel(SDPBackend.MATH):
                    out_req = model.forward_core_step(h_req, eb, loop_idx=loop_idx)

                # Initialize per-board unit vector v_0 deterministically
                v_init = torch.randn(h_base.shape, generator=gen, dtype=torch.float32).to(device)
                v, _ = _normalize_per_board(v_init)
                prev_sigma = torch.zeros(bsz, device=device, dtype=torch.float32)
                sigma = torch.zeros(bsz, device=device, dtype=torch.float32)

                total_vjps = num_power_iters + num_hutchinson_probes
                vjp_used = 0
                for it in range(num_power_iters):
                    _, u = _core_step_jvp(model, h_base, eb, v, loop_idx)
                    u_unit, sigma = _normalize_per_board(u)
                    vjp_used += 1
                    retain = vjp_used < total_vjps
                    w = torch.autograd.grad(
                        outputs=(out_req * u_unit).sum(),
                        inputs=h_req,
                        retain_graph=retain,
                        create_graph=False,
                        allow_unused=True,
                    )[0]
                    if w is None:
                        w = torch.zeros_like(h_base)
                    v, _ = _normalize_per_board(w.detach())
                    if it == num_power_iters - 2:
                        prev_sigma = sigma.detach().clone()

                # Final exact Rayleigh quotient ||J_r v_K||_2
                _, u_final = _core_step_jvp(model, h_base, eb, v, loop_idx)
                _, sigma_final = _normalize_per_board(u_final)
                if num_power_iters == 1:
                    prev_sigma = sigma_final
                rel_resid = (sigma_final - prev_sigma).abs() / sigma_final.clamp(min=1e-12)

                # Hutchinson Frobenius norm via VJP on the SAME retained graph (0 extra forwards!)
                sq_frob = torch.zeros(bsz, device=device, dtype=torch.float64)
                for _p in range(num_hutchinson_probes):
                    bits = torch.randint(0, 2, h_base.shape, generator=gen, device="cpu")
                    z = bits.to(device=device, dtype=torch.float32) * 2.0 - 1.0
                    vjp_used += 1
                    retain = vjp_used < total_vjps
                    g_in = torch.autograd.grad(
                        outputs=(out_req * z).sum(),
                        inputs=h_req,
                        retain_graph=retain,
                        create_graph=False,
                        allow_unused=True,
                    )[0]
                    if g_in is not None:
                        sq_frob += g_in.detach().to(torch.float64).flatten(1).pow(2).sum(dim=-1)
                frob_b = (sq_frob / float(num_hutchinson_probes)).sqrt()

                # Free reverse-mode graph explicitly before next step
                del out_req, h_req

                # Directional trajectory amplification along actual delta_r = h_{r+1} - h_r
                d_unit, _ = _normalize_per_board(deltas_b[loop_idx])
                _, j_d = _core_step_jvp(model, h_base, eb, d_unit, loop_idx)
                _, dir_gain = _normalize_per_board(j_d)
                if loop_idx < num_loops - 1:
                    cos_next = F.cosine_similarity(
                        j_d.flatten(1).float(),
                        deltas_b[loop_idx + 1].flatten(1).float(),
                        dim=-1,
                    )
                    directional_next_cos[start:end, loop_idx] = cos_next.cpu().numpy()

                sig_np = sigma_final.detach().cpu().numpy().astype(np.float64)
                frob_np = frob_b.detach().cpu().numpy().astype(np.float64)
                spectral_norms[start:end, loop_idx] = sig_np
                power_rel_resids[start:end, loop_idx] = rel_resid.detach().cpu().numpy()
                frob_norms[start:end, loop_idx] = frob_np
                stable_ranks[start:end, loop_idx] = (frob_np**2) / np.maximum(sig_np**2, 1e-12)
                directional_gains[start:end, loop_idx] = dir_gain.detach().cpu().numpy()

            # 3. Multi-lag transport via chained forward-mode JVP (O(R * P) forward passes!)
            start_indices = range(num_loops) if compute_full_transport_matrix else range(1)
            for r_src in start_indices:
                sq_accum = [
                    torch.zeros(bsz, device=device, dtype=torch.float64)
                    for _ in range(num_loops - r_src)
                ]
                for _p in range(num_hutchinson_probes):
                    bits = torch.randint(0, 2, eb.shape, generator=gen, device="cpu")
                    tangent = bits.to(device=device, dtype=torch.float32) * 2.0 - 1.0
                    h_chain = states_b[r_src]
                    for offset, l_idx in enumerate(range(r_src, num_loops)):
                        h_chain, tangent = _core_step_jvp(model, h_chain, eb, tangent, l_idx)
                        sq_accum[offset] += tangent.to(torch.float64).flatten(1).pow(2).sum(dim=-1)
                for offset in range(num_loops - r_src):
                    t_dst = r_src + 1 + offset
                    est = (sq_accum[offset] / float(num_hutchinson_probes)).sqrt()
                    transport_mat[start:end, r_src, t_dst] = est.cpu().numpy()

        # Per-board derived summary quantities
        rms_singular_vals = frob_norms / math.sqrt(max(state_dim, 1))
        mean_spectral_per_board = spectral_norms.mean(axis=1)
        max_spectral_per_board = spectral_norms.max(axis=1)
        lyapunov_per_board = np.log(np.maximum(spectral_norms, 1e-12)).mean(axis=1)
        mean_stable_rank_per_board = stable_ranks.mean(axis=1)
        mean_dir_gain_per_board = directional_gains.mean(axis=1)

        # Per-board transport profile & effective horizon
        # Use the (R x R) submatrix on states 0..R-1 (matches INTERP #6-v2 convention)
        # AND full (R+1 x R+1) matrix on states 0..R.
        horizons_per_board = np.zeros(n_boards, dtype=np.float64)
        decay_ratio_per_board = np.zeros(n_boards, dtype=np.float64)
        for b in range(n_boards):
            if compute_full_transport_matrix:
                prof = [
                    float(np.mean(np.diagonal(transport_mat[b], offset=lag)))
                    for lag in range(1, n_states)
                ]
            else:
                prof = [float(transport_mat[b, 0, lag]) for lag in range(1, n_states)]
            lag1 = prof[0] if prof else 0.0
            lag2 = prof[1] if len(prof) >= 2 else 0.0
            horizons_per_board[b] = (
                float(sum(d / (lag1 + 1e-8) for d in prof)) if lag1 > 0.0 else 0.0
            )
            decay_ratio_per_board[b] = float(lag2 / (lag1 + 1e-8)) if lag1 > 0.0 else 0.0

        mean_transport_mat = transport_mat.mean(axis=0)
        transport_classification = classify_transport_regime(mean_transport_mat)

        result: dict[str, Any] = {
            "num_loops": int(num_loops),
            "num_boards": n_boards,
            "state_dim": int(state_dim),
            "num_power_iters": int(num_power_iters),
            "num_hutchinson_probes": int(num_hutchinson_probes),
            "compute_full_transport_matrix": bool(compute_full_transport_matrix),
            "per_loop_spectral_norm_mean": [
                bootstrap_mean_ci(spectral_norms[:, r], n_resamples=n_bootstrap, seed=seed + r)
                for r in range(num_loops)
            ],
            "per_loop_frob_norm_mean": [
                bootstrap_mean_ci(frob_norms[:, r], n_resamples=n_bootstrap, seed=seed + 100 + r)
                for r in range(num_loops)
            ],
            "per_loop_rms_singular_mean": [
                float(rms_singular_vals[:, r].mean()) for r in range(num_loops)
            ],
            "per_loop_stable_rank_mean": [
                float(stable_ranks[:, r].mean()) for r in range(num_loops)
            ],
            "per_loop_directional_gain_mean": [
                float(directional_gains[:, r].mean()) for r in range(num_loops)
            ],
            "per_loop_directional_next_cos_mean": (
                [float(directional_next_cos[:, r].mean()) for r in range(num_loops - 1)]
                if num_loops >= 2
                else []
            ),
            "power_iter_max_rel_residual": float(np.max(power_rel_resids)),
            "power_iter_mean_rel_residual": float(np.mean(power_rel_resids)),
            "overall_summary": {
                "mean_spectral_norm": bootstrap_mean_ci(
                    mean_spectral_per_board, n_resamples=n_bootstrap, seed=seed + 200
                ),
                "max_spectral_norm": bootstrap_mean_ci(
                    max_spectral_per_board, n_resamples=n_bootstrap, seed=seed + 201
                ),
                "lyapunov_exponent": bootstrap_mean_ci(
                    lyapunov_per_board, n_resamples=n_bootstrap, seed=seed + 202
                ),
                "mean_stable_rank": bootstrap_mean_ci(
                    mean_stable_rank_per_board, n_resamples=n_bootstrap, seed=seed + 203
                ),
                "mean_directional_gain": bootstrap_mean_ci(
                    mean_dir_gain_per_board, n_resamples=n_bootstrap, seed=seed + 204
                ),
                "effective_transport_horizon": bootstrap_mean_ci(
                    horizons_per_board, n_resamples=n_bootstrap, seed=seed + 205
                ),
                "lag2_over_lag1_decay_ratio": bootstrap_mean_ci(
                    decay_ratio_per_board, n_resamples=n_bootstrap, seed=seed + 206
                ),
            },
            "mean_transport_matrix": mean_transport_mat.tolist(),
            "transport_regime": transport_classification,
            "per_board_metrics": {
                "mean_spectral_norm": mean_spectral_per_board.tolist(),
                "max_spectral_norm": max_spectral_per_board.tolist(),
                "lyapunov_exponent": lyapunov_per_board.tolist(),
                "mean_stable_rank": mean_stable_rank_per_board.tolist(),
                "mean_directional_gain": mean_dir_gain_per_board.tolist(),
                "effective_transport_horizon": horizons_per_board.tolist(),
                "lag2_over_lag1_decay_ratio": decay_ratio_per_board.tolist(),
            },
        }

        # Quiet vs Sharp hypothesis battery with 2K bootstrap CIs + Mann-Whitney + 10K perm + Holm
        if is_sharp is not None:
            sharp_mask = np.asarray(is_sharp, dtype=bool)
            quiet_mask = ~sharp_mask
            if np.any(quiet_mask) and np.any(sharp_mask):
                metrics_map: dict[str, np.ndarray] = {
                    "mean_spectral_norm": mean_spectral_per_board,
                    "max_spectral_norm": max_spectral_per_board,
                    "lyapunov_exponent": lyapunov_per_board,
                    "mean_stable_rank": mean_stable_rank_per_board,
                    "mean_directional_gain": mean_dir_gain_per_board,
                    "effective_transport_horizon": horizons_per_board,
                    "lag2_over_lag1_decay_ratio": decay_ratio_per_board,
                }
                qvs_tests: dict[str, dict[str, Any]] = {}
                perm_p_raw: dict[str, float] = {}
                mw_p_raw: dict[str, float] = {}
                for m_idx, (m_name, vals) in enumerate(metrics_map.items()):
                    test = two_sample_permutation_diff_test(
                        vals[sharp_mask],
                        vals[quiet_mask],
                        n_permutations=n_permutations,
                        n_bootstrap=n_bootstrap,
                        seed=seed + 300 + m_idx,
                    )
                    qvs_tests[m_name] = {
                        "quiet_ci": bootstrap_mean_ci(
                            vals[quiet_mask], n_resamples=n_bootstrap, seed=seed + 400 + m_idx
                        ),
                        "sharp_ci": bootstrap_mean_ci(
                            vals[sharp_mask], n_resamples=n_bootstrap, seed=seed + 500 + m_idx
                        ),
                        **test,
                    }
                    perm_p_raw[m_name] = test["perm_p_two_sided"]
                    mw_p_raw[m_name] = test["mann_whitney_p_two_sided"]

                result["quiet_vs_sharp"] = {
                    "num_quiet": int(np.sum(quiet_mask)),
                    "num_sharp": int(np.sum(sharp_mask)),
                    "tests": qvs_tests,
                    "holm_adjusted_perm_p_two_sided": holm_bonferroni_adjust(perm_p_raw),
                    "holm_adjusted_mw_p_two_sided": holm_bonferroni_adjust(mw_p_raw),
                }

        return result
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# 8. Part 22B: 6-Regime K4 Cross-Architecture Geometry & Platonic Alignment
# ---------------------------------------------------------------------------


def extract_model_trajectory_states(
    model: nn.Module,
    x: torch.Tensor,
    *,
    num_loops: int = 8,
    batch_size: int = 16,
) -> torch.Tensor:
    """Extract full trajectory hidden states ``(T, N, 64, d)`` on CPU in float32.

    - For ``LoopChessTransformer``: ``T = num_loops + 1``, states ``[h_0, ..., h_R]``
      where ``h_0 = forward_prelude(x)`` and ``h_r = forward_core_step(h_{r-1}, h_0)``.
    - For dense ``ChessTransformer``: ``T = n_layers + 1``, states ``[h_0, ..., h_L]``
      where ``h_0 = embedder(x)`` and ``h_l`` is the output of ``blocks[l-1]``.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n = int(x.shape[0])
    looped = is_looped_model(model)

    chunks_per_step: list[list[torch.Tensor]] | None = None
    try:
        with torch.no_grad():
            for start in range(0, n, max(1, int(batch_size))):
                end = min(n, start + max(1, int(batch_size)))
                xb = x[start:end].to(device=device, dtype=torch.float32)
                if looped:
                    _, traj = model.forward_trajectory(
                        xb, num_loops=num_loops, compute_all_loop_outputs=False
                    )
                    step_states = [s.detach().cpu().float() for s in traj["states"]]
                else:
                    h = model.embedder(xb)
                    step_states = [h.detach().cpu().float()]
                    for block in model.blocks:
                        h, _ = block(h)
                        step_states.append(h.detach().cpu().float())

                if chunks_per_step is None:
                    chunks_per_step = [[] for _ in range(len(step_states))]
                for t_idx, st in enumerate(step_states):
                    chunks_per_step[t_idx].append(st)

        assert chunks_per_step is not None
        return torch.stack([torch.cat(c, dim=0) for c in chunks_per_step], dim=0)
    finally:
        model.train(was_training)


def classify_trajectory_geometry_regime(
    *,
    norm_growth_ratio: float,
    mean_consecutive_delta_cosine: float,
    period2_energy_ratio: float,
    final_relative_delta: float,
    is_looped: bool,
) -> str:
    """Classify a model's trajectory dynamics into an interpretable geometric regime."""
    if not is_looped:
        return "dense_feedforward"
    if abs(norm_growth_ratio - 1.0) <= 0.05 and norm_growth_ratio <= 1.05:
        if period2_energy_ratio >= 0.25:
            return "hyperspherical_oscillatory"
        return "hyperspherical_bounded"
    if period2_energy_ratio >= 0.25 or mean_consecutive_delta_cosine <= -0.15:
        return "sylvester_oscillatory"
    if mean_consecutive_delta_cosine >= 0.30 and norm_growth_ratio > 1.15:
        return "ballistic_drift"
    if final_relative_delta < 0.05:
        return "contractive_fixed_point"
    return "bounded_non_ballistic"


def analyze_regime_trajectory_geometry(
    states: torch.Tensor,
    *,
    model_id: str,
    loop_regime: str,
    injection_type: str = "concat",
    is_looped: bool = True,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute NGR, consecutive delta cosine, Sylvester period-2 ratio, and regime label.

    Args:
        states: Trajectory tensor of shape ``(T, N, 64, d)`` with ``T >= 2``.
    """
    if states.ndim != 4 or states.shape[0] < 2:
        raise ValueError(
            f"Expected 4D trajectory tensor (T>=2, N, S, D), got {tuple(states.shape)}"
        )

    step_stats = compute_step_deltas(states)
    sylv = analyze_sylvester_oscillation(states)

    ngr_per_board = step_stats["norm_growth_ratio"].detach().cpu().numpy().astype(np.float64)
    state_norms = step_stats["state_norms"].detach().cpu().numpy().astype(np.float64)  # (N, T)
    global_deltas = step_stats["global_deltas"].detach().cpu().numpy().astype(np.float64)  # (N, R)
    rel_deltas = step_stats["relative_deltas"].detach().cpu().numpy().astype(np.float64)  # (N, R)

    final_over_init = state_norms[:, -1] / np.maximum(state_norms[:, 0], 1e-8)
    final_over_r1 = state_norms[:, -1] / np.maximum(state_norms[:, 1], 1e-8)

    diffs = (states[1:] - states[:-1]).flatten(2).float()  # (R, N, S*D)
    n_steps = int(diffs.shape[0])
    if n_steps >= 2:
        consec_cos = (
            F.cosine_similarity(diffs[:-1], diffs[1:], dim=-1).cpu().numpy().astype(np.float64)
        )  # (R-1, N)
        per_board_consec_cos = consec_cos.mean(axis=0)
        consec_cos_by_step = [float(consec_cos[r].mean()) for r in range(n_steps - 1)]
    else:
        per_board_consec_cos = np.zeros(states.shape[1], dtype=np.float64)
        consec_cos_by_step = []

    ngr_ci = bootstrap_mean_ci(ngr_per_board, n_resamples=n_bootstrap, seed=seed)
    cos_ci = bootstrap_mean_ci(per_board_consec_cos, n_resamples=n_bootstrap, seed=seed + 1)
    foi_ci = bootstrap_mean_ci(final_over_init, n_resamples=n_bootstrap, seed=seed + 2)

    regime_label = classify_trajectory_geometry_regime(
        norm_growth_ratio=ngr_ci["mean"],
        mean_consecutive_delta_cosine=cos_ci["mean"],
        period2_energy_ratio=float(sylv["period2_energy_ratio"]),
        final_relative_delta=float(rel_deltas[:, -1].mean()),
        is_looped=is_looped,
    )

    return {
        "model_id": model_id,
        "loop_regime": loop_regime,
        "injection_type": injection_type,
        "is_looped": bool(is_looped),
        "num_steps": n_steps,
        "num_boards": int(states.shape[1]),
        "d_model": int(states.shape[-1]),
        "norm_growth_ratio": ngr_ci,
        "final_over_initial_norm_ratio": foi_ci,
        "final_over_step1_norm_ratio_mean": float(np.mean(final_over_r1)),
        "mean_consecutive_delta_cosine": cos_ci,
        "consecutive_delta_cosines_by_step": consec_cos_by_step,
        "period2_energy_ratio": float(sylv["period2_energy_ratio"]),
        "oscillation_ratio": float(sylv["oscillation_ratio"]),
        "state_norms_by_step": [float(state_norms[:, t].mean()) for t in range(states.shape[0])],
        "global_deltas_by_step": [float(global_deltas[:, r].mean()) for r in range(n_steps)],
        "relative_deltas_by_step": [float(rel_deltas[:, r].mean()) for r in range(n_steps)],
        "geometry_regime_label": regime_label,
    }


def make_disjoint_fen_split(
    fens: Sequence[str],
    *,
    fit_fraction: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split board indices into strictly FEN-disjoint ``(fit_indices, eval_indices)``.

    Groups identical normalized board positions (``normalize_board_fen``) so zero
    positions can leak between Procrustes fitting and held-out evaluation.
    """
    n = len(fens)
    if n < 2:
        raise ValueError(f"Need at least 2 FENs for disjoint split, got {n}")
    if not (0.0 < fit_fraction < 1.0):
        raise ValueError(f"fit_fraction must be in (0, 1), got {fit_fraction}")

    groups: dict[str, list[int]] = {}
    for idx, fen in enumerate(fens):
        key = normalize_board_fen(fen)
        groups.setdefault(key, []).append(idx)

    unique_keys = list(groups.keys())
    if len(unique_keys) < 2:
        raise ValueError("Need at least 2 unique normalized board FENs for a disjoint split")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_keys))
    n_fit_groups = max(1, min(len(unique_keys) - 1, int(round(len(unique_keys) * fit_fraction))))

    fit_idx = sorted(i for k_i in perm[:n_fit_groups] for i in groups[unique_keys[int(k_i)]])
    eval_idx = sorted(i for k_i in perm[n_fit_groups:] for i in groups[unique_keys[int(k_i)]])

    fit_keys = {normalize_board_fen(fens[i]) for i in fit_idx}
    eval_keys = {normalize_board_fen(fens[i]) for i in eval_idx}
    if not fit_keys.isdisjoint(eval_keys):
        raise RuntimeError("Disjoint FEN split invariant violated")

    return np.asarray(fit_idx, dtype=np.int64), np.asarray(eval_idx, dtype=np.int64)


def _per_board_cosine(x_pred: np.ndarray, x_true: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute per-board cosine similarity between ``(N, 64, d)`` tensors."""
    a = x_pred.reshape(x_pred.shape[0], -1).astype(np.float64, copy=False)
    b = x_true.reshape(x_true.shape[0], -1).astype(np.float64, copy=False)
    dot = np.sum(a * b, axis=1)
    denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), eps)
    return np.clip(dot / denom, -1.0, 1.0)


def _fit_orthogonal_procrustes_safe(
    x_donor: np.ndarray,
    x_recipient: np.ndarray,
    *,
    eps: float = 1e-12,
) -> Any:
    """Numerically hardened closed-form Orthogonal Procrustes via QR-reduced SVD fallback.

    Calls :func:`fit_platos_key` first; if LAPACK ``dgesdd`` fails to converge on
    rank-deficient or high-dynamic-range matrices, factors ``X_dc^T = Q_1 R_1`` and
    ``X_rc^T = Q_2 R_2`` via complete QR, solves the Frobenius-scaled small core SVD
    ``R_1 R_2^T = U_k S_k V_k^T``, and embeds into exact orthogonal/semi-orthogonal
    ``R`` satisfying ``||R^T R - I||_F < 1e-12``.
    """
    from chessfm.interp.platos_key import PlatosKeyTransform

    try:
        return fit_platos_key(x_donor, x_recipient, eps=eps)
    except np.linalg.LinAlgError:
        pass

    x_d = np.asarray(x_donor, dtype=np.float64).reshape(-1, x_donor.shape[-1])
    x_r = np.asarray(x_recipient, dtype=np.float64).reshape(-1, x_recipient.shape[-1])
    n_rows, d1 = x_d.shape
    d2 = x_r.shape[1]
    d_min = min(d1, d2)

    mu_d = x_d.mean(axis=0)
    mu_r = x_r.mean(axis=0)
    x_dc = x_d - mu_d
    x_rc = x_r - mu_r

    q1_full, r1_full = np.linalg.qr(x_dc.T, mode="complete")
    q2_full, r2_full = np.linalg.qr(x_rc.T, mode="complete")
    k1 = min(n_rows, d1)
    k2 = min(n_rows, d2)
    core = r1_full[:k1, :] @ r2_full[:k2, :].T  # (k1, k2)
    c_norm = float(np.linalg.norm(core, ord="fro"))
    core_scaled = core / c_norm if c_norm > eps else core
    u_k, s_scaled, vt_k = np.linalg.svd(core_scaled, full_matrices=False)
    s_vals = s_scaled * (c_norm if c_norm > eps else 1.0)

    if n_rows < d_min:
        k = int(n_rows)
        block = np.eye(d_min, dtype=np.float64)
        block[:k, :k] = u_k @ vt_k
        rotation = np.ascontiguousarray(
            q1_full[:, :d_min] @ block @ q2_full[:, :d_min].T, dtype=np.float64
        )
    else:
        u_rot = q1_full[:, :k1] @ u_k
        v_rot = q2_full[:, :k2] @ vt_k.T
        rotation = np.ascontiguousarray(u_rot @ v_rot.T, dtype=np.float64)

    projected = x_dc @ rotation
    denom = float(np.sum(projected * projected))
    numer = float(np.sum(projected * x_rc))
    scale = 1.0 if denom <= eps else max(numer / denom, eps)
    x_pred = mu_r + scale * projected
    metrics = compute_reconstruction_metrics(x_pred, x_r, eps=eps)
    ortho_err = compute_orthogonality_error(rotation)

    return PlatosKeyTransform(
        mu_donor=np.ascontiguousarray(mu_d, dtype=np.float64),
        mu_recipient=np.ascontiguousarray(mu_r, dtype=np.float64),
        rotation=rotation,
        scale=float(scale),
        singular_values=np.ascontiguousarray(s_vals, dtype=np.float64),
        fit_r2=metrics["r2"],
        fit_cosine=metrics["cosine"],
        orthogonality_error=ortho_err,
    )


def evaluate_pairwise_regime_alignment(
    final_states_by_model: Mapping[str, np.ndarray | torch.Tensor],
    fens: Sequence[str],
    *,
    fit_fraction: float = 0.5,
    ortho_tol: float = ORTHO_TOL_STRICT,
    n_bootstrap: int = 2000,
    n_permutations: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute pairwise Linear CKA and disjoint-split Orthogonal Procrustes across all ``C(M, 2)`` pairs.

    For every pair ``(A, B)``:
    - Splits ``fens`` strictly at the normalized board FEN level into ``fit`` and ``eval``.
    - Evaluates held-out **board-level Linear CKA** (on ``(N_eval, 64*d)``) and
      **mean-pooled Linear CKA** (on ``(N_eval, d)``).
    - Fits exact float64 Orthogonal Procrustes (``fit_platos_key``) on ``fit`` boards
      in both ``A -> B`` and ``B -> A`` directions, enforcing
      ``||R^T R - I||_F < ortho_tol`` (default ``1e-12``).
    - Evaluates held-out cosine, ``R^2``, 2K bootstrap CI, and matched
      random-orthogonal control with paired permutation p-values + Holm-Bonferroni FWER.
    """
    model_ids = list(final_states_by_model.keys())
    m = len(model_ids)
    if m < 2:
        raise ValueError(f"Need at least 2 models for pairwise alignment, got {m}")

    arrays: dict[str, np.ndarray] = {}
    for mid in model_ids:
        raw = final_states_by_model[mid]
        arr = (
            raw.detach().cpu().numpy() if isinstance(raw, torch.Tensor) else np.asarray(raw)
        ).astype(np.float64, copy=False)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D state array (N, 64, d) for {mid}, got {arr.shape}")
        if arr.shape[0] != len(fens):
            raise ValueError(f"Board count mismatch for {mid}: {arr.shape[0]} vs {len(fens)} FENs")
        arrays[mid] = arr

    fit_idx, eval_idx = make_disjoint_fen_split(fens, fit_fraction=fit_fraction, seed=seed)

    cka_board_mat = np.eye(m, dtype=np.float64)
    cka_pooled_mat = np.eye(m, dtype=np.float64)
    proc_cos_mat = np.eye(m, dtype=np.float64)
    proc_r2_mat = np.eye(m, dtype=np.float64)

    pairs: dict[str, dict[str, Any]] = {}
    perm_p_raw: dict[str, float] = {}
    max_ortho_err = 0.0
    all_ortho_pass = True

    pair_counter = 0
    for i in range(m):
        for j in range(i + 1, m):
            pair_counter += 1
            id_a, id_b = model_ids[i], model_ids[j]
            pair_key = f"{id_a}__vs__{id_b}"

            xa_fit = arrays[id_a][fit_idx]
            xb_fit = arrays[id_b][fit_idx]
            xa_eval = arrays[id_a][eval_idx]
            xb_eval = arrays[id_b][eval_idx]

            # Held-out Linear CKA (board-flattened and square-mean-pooled)
            board_cka = (
                compute_linear_cka(xa_eval, xb_eval) if xa_eval.shape[0] >= 2 else float("nan")
            )
            pooled_cka = (
                compute_linear_cka(xa_eval.mean(axis=1), xb_eval.mean(axis=1))
                if xa_eval.shape[0] >= 2
                else float("nan")
            )

            # Both directions of closed-form Orthogonal Procrustes fitted strictly on fit_idx
            dir_reports: dict[str, dict[str, Any]] = {}
            for dir_label, x_d_fit, x_r_fit, x_d_eval, x_r_eval, d_seed in (
                ("a_to_b", xa_fit, xb_fit, xa_eval, xb_eval, seed + 100 * pair_counter),
                ("b_to_a", xb_fit, xa_fit, xb_eval, xa_eval, seed + 100 * pair_counter + 50),
            ):
                key = _fit_orthogonal_procrustes_safe(x_d_fit, x_r_fit)
                ortho_err = float(compute_orthogonality_error(key.rotation))
                ortho_ok = bool(ortho_err < ortho_tol)
                max_ortho_err = max(max_ortho_err, ortho_err)
                all_ortho_pass = all_ortho_pass and ortho_ok

                x_pred_eval = key.transform(x_d_eval)
                eval_metrics = compute_reconstruction_metrics(x_pred_eval, x_r_eval)
                per_board_cos = _per_board_cosine(x_pred_eval, x_r_eval)
                cos_ci = bootstrap_mean_ci(per_board_cos, n_resamples=n_bootstrap, seed=d_seed)

                # Matched random orthogonal control
                rand_key = fit_random_orthogonal_key(x_d_fit, x_r_fit, seed=d_seed + 1)
                x_rand_eval = rand_key.transform(x_d_eval)
                rand_metrics = compute_reconstruction_metrics(x_rand_eval, x_r_eval)
                rand_per_board_cos = _per_board_cosine(x_rand_eval, x_r_eval)
                perm_vs_rand = paired_permutation_mean_diff_test(
                    per_board_cos,
                    rand_per_board_cos,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                    seed=d_seed + 2,
                )

                dir_reports[dir_label] = {
                    "d_donor": int(x_d_fit.shape[-1]),
                    "d_recipient": int(x_r_fit.shape[-1]),
                    "scale": float(key.scale),
                    "orthogonality_error": ortho_err,
                    "orthogonality_pass": ortho_ok,
                    "fit_cosine": float(key.fit_cosine),
                    "fit_r2": float(key.fit_r2),
                    "eval_cosine": float(eval_metrics["cosine"]),
                    "eval_r2": float(eval_metrics["r2"]),
                    "eval_per_board_cosine": cos_ci,
                    "random_ortho_eval_cosine": float(rand_metrics["cosine"]),
                    "random_ortho_eval_r2": float(rand_metrics["r2"]),
                    "vs_random_ortho_test": perm_vs_rand,
                }

            sym_cos = 0.5 * (
                dir_reports["a_to_b"]["eval_cosine"] + dir_reports["b_to_a"]["eval_cosine"]
            )
            sym_r2 = 0.5 * (dir_reports["a_to_b"]["eval_r2"] + dir_reports["b_to_a"]["eval_r2"])

            cka_board_mat[i, j] = cka_board_mat[j, i] = board_cka
            cka_pooled_mat[i, j] = cka_pooled_mat[j, i] = pooled_cka
            proc_cos_mat[i, j] = proc_cos_mat[j, i] = sym_cos
            proc_r2_mat[i, j] = proc_r2_mat[j, i] = sym_r2

            # Primary p-value per pair: conservative max of both directions' one-sided > random
            p_pair = max(
                dir_reports["a_to_b"]["vs_random_ortho_test"]["p_greater"],
                dir_reports["b_to_a"]["vs_random_ortho_test"]["p_greater"],
            )
            perm_p_raw[pair_key] = float(p_pair)

            pairs[pair_key] = {
                "model_a": id_a,
                "model_b": id_b,
                "eval_board_linear_cka": board_cka,
                "eval_pooled_linear_cka": pooled_cka,
                "symmetric_eval_procrustes_cosine": float(sym_cos),
                "symmetric_eval_procrustes_r2": float(sym_r2),
                "a_to_b": dir_reports["a_to_b"],
                "b_to_a": dir_reports["b_to_a"],
            }

    holm_pvals = holm_bonferroni_adjust(perm_p_raw)
    for pk, p_adj in holm_pvals.items():
        pairs[pk]["holm_adjusted_p_vs_random_ortho"] = float(p_adj)

    off_diag_cka = [
        float(p["eval_board_linear_cka"])
        for p in pairs.values()
        if math.isfinite(float(p["eval_board_linear_cka"]))
    ]
    off_diag_proc = [float(p["symmetric_eval_procrustes_cosine"]) for p in pairs.values()]

    return {
        "model_ids": model_ids,
        "num_models": m,
        "num_pairs": len(pairs),
        "num_fit_boards": int(fit_idx.size),
        "num_eval_boards": int(eval_idx.size),
        "disjoint_fen_verified": True,
        "ortho_tol": float(ortho_tol),
        "max_orthogonality_error": float(max_ortho_err),
        "all_orthogonality_pass": bool(all_ortho_pass),
        "summary": {
            "mean_off_diag_board_cka": float(np.mean(off_diag_cka)) if off_diag_cka else None,
            "min_off_diag_board_cka": float(np.min(off_diag_cka)) if off_diag_cka else None,
            "max_off_diag_board_cka": float(np.max(off_diag_cka)) if off_diag_cka else None,
            "mean_off_diag_procrustes_cosine": float(np.mean(off_diag_proc)),
            "min_off_diag_procrustes_cosine": float(np.min(off_diag_proc)),
            "max_off_diag_procrustes_cosine": float(np.max(off_diag_proc)),
            "all_pairs_beat_random_ortho_holm_0_05": bool(
                all(p < 0.05 for p in holm_pvals.values())
            ),
        },
        "matrices": {
            "board_linear_cka": cka_board_mat.tolist(),
            "pooled_linear_cka": cka_pooled_mat.tolist(),
            "procrustes_eval_cosine": proc_cos_mat.tolist(),
            "procrustes_eval_r2": proc_r2_mat.tolist(),
        },
        "pairs": pairs,
        "holm_adjusted_p_values": holm_pvals,
    }
