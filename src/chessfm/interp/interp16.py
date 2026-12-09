"""INTERP #16: Weight vs Depth (R=8 -> R=12) Causal Decomposition & Policy-Ranking Audit.

Follows up directly on ``INTERP #15``'s discovery that ``LoopChess-50M-PLN (R=12)``'s
Policy head causally accounts for 88.0% of its Gumbel ``MCTS-64`` advantage over
``Base LoopChess-50M (R=8)`` via structural move-ranking quality rather than scalar
temperature sharpening. Provides reusable, zero-gradient primitives for:

1. **Part 16A — Weight vs Depth (``R=8 -> R=12``) Causal Decomposition:**
   Evaluates exact position-by-position telescoping identities separating
   randomized-horizon weight training (``Base R=8 -> PLN R=8``) from extra recurrent
   unrolling depth (``PLN R=8 -> PLN R=12``), both in the Full-Model track and in
   the Policy-Isolated track (holding Value+MLH fixed at ``Base R=8`` via
   :class:`~chessfm.interp.interp15.SwappedPolicyValueBackend`):
   - Full-Model: ``(PLN_R12 - Base_R8) == (PLN_R8 - Base_R8) + (PLN_R12 - PLN_R8)``
   - Policy-Isolated: ``(PB_R12 - Base_R8) == (PB_R8 - Base_R8) + (PB_R12 - PB_R8)``
   Enforces exact ``< 1e-12`` identity checks, paired permutation ``p_one``/``p_two``,
   paired bootstrap 95% CIs, and Holm-Bonferroni correction.

2. **Part 16B-i — Structural Move-Ranking Audit (Roots & Depth 1-4 Interior Nodes):**
   Measures exact 1-indexed Stockfish-best move rank, MRR, Top-1/3/5 hit rates,
   SF-best probability, logit gap to Top-1, and motif stratification
   (precedence ``check > capture > quiet``) across roots and expanded MCTS interior
   nodes via :func:`classify_move_motif`, :func:`compute_sf_best_move_ranks`,
   :func:`compute_rank_shift_summary`, :func:`collect_depth1_children_for_roots`,
   and :func:`evaluate_interp16b_move_ranking_audit`.

3. **Part 16B-ii — Zero-Gradient 50/50 Policy-Logit Blend:**
   Implements :class:`BlendedPolicyValueBackend` combining pre-softmax FP32 policy
   logits (exact geometric mean / product-of-experts at ``w_a = 0.5``) paired with
   transparent value/MLH routing (``"a"``, ``"b"``, or ``"blend"``), and evaluates
   all blend variants against BOTH pure ``Base R=8`` and pure ``PLN R=12`` via
   :func:`evaluate_interp16b_policy_blend`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import chess
import numpy as np
import torch

from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, VOCAB_SIZE, flip_move_uci
from chessfm.engine.mcts import BatchedMCTSEngine
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    compare_models_paired_13b,
)
from chessfm.interp.interp14 import canonical_fen4, compute_move_cp_loss_metrics
from chessfm.interp.interp15 import (
    RawLogitBackend,
    canonical_fen5,
    compute_move_agreement_summary,
    policy_probs_from_raw_logits,
)
from chessfm.interp.latent_safety import sanitize_for_json

# Canonical 5-cell Weight-vs-Depth decomposition keys in deterministic order.
CANONICAL_DECOMP_CELLS: tuple[str, ...] = (
    "base_r8",
    "pln_r8",
    "pln_r12",
    "pln_r8_pol_base_r8_val",
    "pln_r12_pol_base_r8_val",
)

# Canonical 3 value-pairing variants for the zero-gradient 50/50 policy-logit blend.
CANONICAL_BLEND_VARIANTS: tuple[str, ...] = (
    "blend50_pol_base_val",
    "blend50_pol_pln12_val",
    "blend50_pol_blend50_val",
)

# Mutually exclusive tactical move motif labels (precedence: check > capture > quiet).
MOTIF_LABELS: tuple[Literal["check", "capture", "quiet"], ...] = (
    "check",
    "capture",
    "quiet",
)

_MOVE_METRICS: tuple[str, ...] = (
    "cp_loss",
    "is_blunder_100cp",
    "is_severe_300cp",
    "sf_best_match",
)

_RANK_METRICS: tuple[str, ...] = (
    "reciprocal_rank",
    "rank",
    "top1",
    "top3",
    "top5",
    "sf_best_prob",
)

_DECOMP_PAIRWISE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("pln_r8", "base_r8"),
    ("pln_r12", "pln_r8"),
    ("pln_r12", "base_r8"),
    ("pln_r8_pol_base_r8_val", "base_r8"),
    ("pln_r12_pol_base_r8_val", "pln_r8_pol_base_r8_val"),
    ("pln_r12_pol_base_r8_val", "base_r8"),
    ("pln_r8_pol_base_r8_val", "pln_r8"),
    ("pln_r12_pol_base_r8_val", "pln_r12"),
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _to_f64_1d(values: Sequence[float] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    arr = np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_unit_weight(weight: float, name: str) -> float:
    w = float(weight)
    if not math.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {weight!r}")
    return w


def _validate_temperature(temperature: float) -> float:
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    return temp


def _to_logits_2d_f32(raw_logits: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(raw_logits, torch.Tensor):
        arr = raw_logits.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(raw_logits, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [B, V], got shape {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(arr, dtype=np.float32)


# ---------------------------------------------------------------------------
# 1. Zero-Gradient Blended Policy & Value Backend
# ---------------------------------------------------------------------------


class BlendedPolicyValueBackend:
    """Zero-gradient MCTS backend blending raw pre-softmax FP32 policy logits.

    Computes ``w_p * logits_a + (1 - w_p) * logits_b`` in FP32 prior to legal-move
    masking and softmax (at ``w_p = 0.5`` this equals the exact geometric mean /
    product-of-experts ``p_blend(m) proportional to sqrt(p_a(m) * p_b(m))``), and
    routes WDL/MLH evaluations from ``"a"``, ``"b"``, or their renormalized convex
    combination ``"blend"``. Implements :class:`~chessfm.engine.mcts.BatchInferenceBackend`.
    """

    def __init__(
        self,
        raw_backend_a: RawLogitBackend,
        raw_backend_b: RawLogitBackend,
        *,
        policy_weight_a: float = 0.5,
        value_source: Literal["a", "b", "blend"] = "b",
        value_weight_a: float | None = None,
        temperature: float = 1.0,
    ) -> None:
        self.raw_backend_a = raw_backend_a
        self.raw_backend_b = raw_backend_b
        self.policy_weight_a: float = _validate_unit_weight(policy_weight_a, "policy_weight_a")
        if value_source not in ("a", "b", "blend"):
            raise ValueError(f"value_source must be 'a', 'b', or 'blend', got {value_source!r}")
        self.value_source: Literal["a", "b", "blend"] = value_source
        self.value_weight_a: float = (
            self.policy_weight_a
            if value_weight_a is None
            else _validate_unit_weight(value_weight_a, "value_weight_a")
        )
        self.temperature: float = _validate_temperature(temperature)

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` returning blended legal policy probabilities, WDL, and MLH."""
        if not boards:
            logits_empty, wdl_empty, mlh_empty = self.raw_backend_a.evaluate_raw_batch([])
            probs_empty = policy_probs_from_raw_logits(
                logits_empty, [], temperature=self.temperature
            )
            return (
                probs_empty,
                np.asarray(wdl_empty, dtype=np.float32),
                np.asarray(mlh_empty, dtype=np.float32),
            )

        if self.raw_backend_a is self.raw_backend_b:
            logits_a, wdl_a, mlh_a = self.raw_backend_a.evaluate_raw_batch(boards)
            probs = policy_probs_from_raw_logits(logits_a, boards, temperature=self.temperature)
            return (
                probs,
                np.asarray(wdl_a, dtype=np.float32),
                np.asarray(mlh_a, dtype=np.float32),
            )

        need_a = self.policy_weight_a > 0.0 or self.value_source in ("a", "blend")
        need_b = self.policy_weight_a < 1.0 or self.value_source in ("b", "blend")

        logits_a: np.ndarray | None = None
        wdl_a: np.ndarray | None = None
        mlh_a: np.ndarray | None = None
        logits_b: np.ndarray | None = None
        wdl_b: np.ndarray | None = None
        mlh_b: np.ndarray | None = None

        if need_a:
            la, wa, ma = self.raw_backend_a.evaluate_raw_batch(boards)
            logits_a = np.asarray(la, dtype=np.float32)
            wdl_a = np.asarray(wa, dtype=np.float32)
            mlh_a = np.asarray(ma, dtype=np.float32).ravel()
        if need_b:
            lb, wb, mb = self.raw_backend_b.evaluate_raw_batch(boards)
            logits_b = np.asarray(lb, dtype=np.float32)
            wdl_b = np.asarray(wb, dtype=np.float32)
            mlh_b = np.asarray(mb, dtype=np.float32).ravel()

        if self.policy_weight_a == 1.0:
            assert logits_a is not None
            blended_logits = logits_a
        elif self.policy_weight_a == 0.0:
            assert logits_b is not None
            blended_logits = logits_b
        else:
            assert logits_a is not None and logits_b is not None
            w_p = np.float32(self.policy_weight_a)
            w_pb = np.float32(1.0 - self.policy_weight_a)
            blended_logits = (w_p * logits_a) + (w_pb * logits_b)

        pol_probs = policy_probs_from_raw_logits(
            blended_logits, boards, temperature=self.temperature
        )

        if self.value_source == "a":
            assert wdl_a is not None and mlh_a is not None
            wdl_out = wdl_a
            mlh_out = mlh_a
        elif self.value_source == "b":
            assert wdl_b is not None and mlh_b is not None
            wdl_out = wdl_b
            mlh_out = mlh_b
        else:
            assert wdl_a is not None and wdl_b is not None
            assert mlh_a is not None and mlh_b is not None
            w_v = float(self.value_weight_a)
            wdl_mix = (w_v * wdl_a.astype(np.float64)) + ((1.0 - w_v) * wdl_b.astype(np.float64))
            wdl_mix = np.clip(wdl_mix, 0.0, None)
            row_sums = np.sum(wdl_mix, axis=-1, keepdims=True)
            safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
            wdl_out = np.where(row_sums > 0.0, wdl_mix / safe_sums, 1.0 / 3.0).astype(np.float32)
            mlh_out = (
                (w_v * mlh_a.astype(np.float64)) + ((1.0 - w_v) * mlh_b.astype(np.float64))
            ).astype(np.float32)

        return pol_probs, wdl_out, mlh_out


# ---------------------------------------------------------------------------
# 2. Tactical Motif Classification & SF-Best Move-Ranking Metrics
# ---------------------------------------------------------------------------


def classify_move_motif(board: chess.Board, move_uci: str) -> Literal["check", "capture", "quiet"]:
    """Classify a legal chess move into a mutually exclusive tactical motif.

    Enforces strict priority ``check > capture > quiet`` so checking captures
    (e.g. ``Qxf7+``) map deterministically to ``"check"``, while non-checking
    captures (including en passant) map to ``"capture"``. Raises ``ValueError``
    if ``move_uci`` is malformed or illegal on ``board``.
    """
    uci_str = str(move_uci).strip()
    try:
        move = chess.Move.from_uci(uci_str)
    except ValueError as exc:
        raise ValueError(f"Invalid UCI move string {move_uci!r}") from exc
    if move not in board.legal_moves:
        raise ValueError(f"Move {move_uci!r} is not legal on board {board.fen()!r}")
    if board.gives_check(move):
        return "check"
    if board.is_capture(move):
        return "capture"
    return "quiet"


def compute_sf_best_move_ranks(
    boards: Sequence[chess.Board],
    raw_logits: np.ndarray | torch.Tensor,
    sf_best_ucis: Sequence[str],
) -> dict[str, Any]:
    """Compute exact 1-indexed Stockfish-best move ranks and ranking metrics.

    Maps every legal move into the canonical 1,968-move vocabulary (applying
    vertical flipping via :func:`flip_move_uci` when Black is to move, matching
    ``mcts.py`` and ``interp15.py``), breaks exact logit ties deterministically
    by ascending UCI string, and returns both aggregate statistics and
    ``per_position`` arrays ready for paired statistical testing.
    """
    logits_arr = _to_logits_2d_f32(raw_logits, "raw_logits")
    n = int(logits_arr.shape[0])
    vocab = int(logits_arr.shape[1])
    if n == 0:
        raise ValueError("boards and raw_logits must be non-empty")
    if len(boards) != n or len(sf_best_ucis) != n:
        raise ValueError(
            f"Batch size mismatch: raw_logits={n}, boards={len(boards)}, "
            f"sf_best_ucis={len(sf_best_ucis)}"
        )
    if vocab != VOCAB_SIZE:
        raise ValueError(f"raw_logits vocab size {vocab} != expected VOCAB_SIZE={VOCAB_SIZE}")

    probs = policy_probs_from_raw_logits(logits_arr, boards, temperature=1.0).astype(np.float64)

    ranks = np.empty(n, dtype=np.float64)
    rrs = np.empty(n, dtype=np.float64)
    top1 = np.zeros(n, dtype=np.float64)
    top3 = np.zeros(n, dtype=np.float64)
    top5 = np.zeros(n, dtype=np.float64)
    sf_probs = np.empty(n, dtype=np.float64)
    logit_gaps = np.empty(n, dtype=np.float64)
    n_legals = np.empty(n, dtype=np.int64)
    motifs: list[str] = []
    motif_counts: dict[str, int] = {m: 0 for m in MOTIF_LABELS}

    for i, (board, sf_uci_raw) in enumerate(zip(boards, sf_best_ucis, strict=True)):
        sf_uci = str(sf_uci_raw).strip()
        motif = classify_move_motif(board, sf_uci)
        motifs.append(motif)
        motif_counts[motif] += 1

        is_black = board.turn == chess.BLACK
        legal_entries: list[tuple[float, str, int]] = []
        for mv in board.legal_moves:
            uci = mv.uci()
            canon = flip_move_uci(uci) if is_black else uci
            idx = MOVE_TO_IDX[canon]
            legal_entries.append((float(logits_arr[i, idx]), uci, idx))

        # Deterministic descending logit order, tie-breaking by ascending UCI
        legal_entries.sort(key=lambda item: (-item[0], item[1]))
        top1_logit = legal_entries[0][0]
        n_legals[i] = len(legal_entries)

        found_rank = -1
        sf_logit = 0.0
        sf_idx = -1
        for pos_1idx, (mv_logit, mv_uci, mv_idx) in enumerate(legal_entries, start=1):
            if mv_uci == sf_uci:
                found_rank = pos_1idx
                sf_logit = mv_logit
                sf_idx = mv_idx
                break

        assert found_rank >= 1 and sf_idx >= 0
        ranks[i] = float(found_rank)
        rrs[i] = 1.0 / float(found_rank)
        top1[i] = 1.0 if found_rank <= 1 else 0.0
        top3[i] = 1.0 if found_rank <= 3 else 0.0
        top5[i] = 1.0 if found_rank <= 5 else 0.0
        sf_probs[i] = float(probs[i, sf_idx])
        logit_gaps[i] = float(max(0.0, top1_logit - sf_logit))

    return {
        "n_positions": n,
        "mrr": float(np.mean(rrs)),
        "top1_rate": float(np.mean(top1)),
        "top3_rate": float(np.mean(top3)),
        "top5_rate": float(np.mean(top5)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "q25_rank": float(np.quantile(ranks, 0.25)),
        "q75_rank": float(np.quantile(ranks, 0.75)),
        "mean_sf_best_prob": float(np.mean(sf_probs)),
        "mean_logit_gap_to_top1": float(np.mean(logit_gaps)),
        "mean_n_legal_moves": float(np.mean(n_legals)),
        "motif_counts": motif_counts,
        "per_position": {
            "rank": ranks,
            "reciprocal_rank": rrs,
            "top1": top1,
            "top3": top3,
            "top5": top5,
            "sf_best_prob": sf_probs,
            "logit_gap_to_top1": logit_gaps,
            "n_legal_moves": n_legals,
            "motif": motifs,
        },
    }


def compute_rank_shift_summary(
    ranks_a: Sequence[int | float] | np.ndarray,
    ranks_b: Sequence[int | float] | np.ndarray,
) -> dict[str, Any]:
    """Summarize paired 1-indexed move-rank shifts between Model A and Model B.

    Lower rank is better (``rank == 1`` is Stockfish Top-1). Thus
    ``n_a_better_rank`` counts positions where ``rank_a < rank_b``, while
    ``delta_mrr_a_minus_b > 0`` and ``mean_rank_delta_a_minus_b < 0`` both
    indicate Model A ranks the Stockfish-best move higher than Model B.
    """
    ra = _to_f64_1d(ranks_a, "ranks_a")
    rb = _to_f64_1d(ranks_b, "ranks_b")
    if ra.size == 0:
        raise ValueError("ranks_a must be non-empty")
    if ra.size != rb.size:
        raise ValueError(f"ranks_b length {rb.size} != ranks_a length {ra.size}")
    if np.any(ra < 1.0) or np.any(rb < 1.0):
        raise ValueError("All ranks must be >= 1")

    n = int(ra.size)
    n_a_better = int(np.sum(ra < rb))
    n_b_better = int(np.sum(rb < ra))
    n_tied = int(n - n_a_better - n_b_better)

    mrr_a = float(np.mean(1.0 / ra))
    mrr_b = float(np.mean(1.0 / rb))

    return sanitize_for_json(
        {
            "n_positions": n,
            "n_a_better_rank": n_a_better,
            "n_b_better_rank": n_b_better,
            "n_tied_rank": n_tied,
            "mean_rank_a": float(np.mean(ra)),
            "mean_rank_b": float(np.mean(rb)),
            "mean_rank_delta_a_minus_b": float(np.mean(ra - rb)),
            "mrr_a": mrr_a,
            "mrr_b": mrr_b,
            "delta_mrr_a_minus_b": float(mrr_a - mrr_b),
            "top1_gain_a_minus_b": float(np.mean(ra <= 1.0) - np.mean(rb <= 1.0)),
            "top3_gain_a_minus_b": float(np.mean(ra <= 3.0) - np.mean(rb <= 3.0)),
            "top5_gain_a_minus_b": float(np.mean(ra <= 5.0) - np.mean(rb <= 5.0)),
        }
    )


def collect_depth1_children_for_roots(
    boards: Sequence[chess.Board],
    raw_logits_list: Sequence[np.ndarray | torch.Tensor],
    *,
    root_indices: Sequence[int],
    model_names: Sequence[str] | None = None,
    gumbel_m: int = 16,
    nodes_budget: int = 16,
) -> list[dict[str, Any]]:
    """Collect deduplicated non-terminal Gumbel Phase-0 depth-1 children across models.

    Takes the exact union of Gumbel Phase-0 child boards (under ``gumbel_noise=False``)
    across all supplied root logit matrices to preserve multi-model origin symmetry,
    deduplicates by :func:`canonical_fen5`, excludes terminal children, and returns
    records in deterministic ``(root_idx, move_uci, fen5)`` order.
    """
    n_roots = len(boards)
    if n_roots == 0:
        raise ValueError("boards must be non-empty")
    if len(root_indices) != n_roots:
        raise ValueError(f"root_indices length {len(root_indices)} != boards length {n_roots}")
    if not raw_logits_list:
        raise ValueError("raw_logits_list must be non-empty")
    if gumbel_m < 1:
        raise ValueError(f"gumbel_m must be >= 1, got {gumbel_m}")
    if nodes_budget < 1:
        raise ValueError(f"nodes_budget must be >= 1, got {nodes_budget}")

    if model_names is None:
        names = [f"model_{k}" for k in range(len(raw_logits_list))]
    else:
        names = [str(m) for m in model_names]
        if len(names) != len(raw_logits_list):
            raise ValueError(
                f"model_names length {len(names)} != raw_logits_list length {len(raw_logits_list)}"
            )

    records_by_fen5: dict[str, dict[str, Any]] = {}
    remaining = max(0, int(nodes_budget) - 1)

    for m_name, raw_logits in zip(names, raw_logits_list, strict=True):
        logits_arr = _to_logits_2d_f32(raw_logits, f"raw_logits[{m_name!r}]")
        if logits_arr.shape[0] != n_roots or logits_arr.shape[1] != VOCAB_SIZE:
            raise ValueError(
                f"raw_logits[{m_name!r}] shape {tuple(logits_arr.shape)} != ({n_roots}, {VOCAB_SIZE})"
            )
        probs_mat = policy_probs_from_raw_logits(logits_arr, boards, temperature=1.0)
        for board, r_idx, pol_row in zip(boards, root_indices, probs_mat, strict=True):
            legal_moves = list(board.legal_moves)
            if len(legal_moves) <= 1 or remaining <= 0:
                continue
            priors = BatchedMCTSEngine._extract_legal_priors(board, pol_row)
            mv_logits = {mv: math.log(max(priors.get(mv.uci(), 0.0), 1e-12)) for mv in legal_moves}
            m_top = min(max(1, int(gumbel_m)), len(legal_moves))
            candidates = sorted(legal_moves, key=lambda mv: mv_logits[mv], reverse=True)[:m_top]
            for mv in candidates[:remaining]:
                child = board.copy(stack=False)
                child.push(mv)
                if child.is_game_over():
                    continue
                child_fen = child.fen()
                f5 = canonical_fen5(child_fen)
                existing = records_by_fen5.get(f5)
                if existing is None:
                    records_by_fen5[f5] = {
                        "fen": child_fen,
                        "fen4": canonical_fen4(child_fen),
                        "fen5": f5,
                        "root_idx": int(r_idx),
                        "move_uci": mv.uci(),
                        "depth": 1,
                        "motif": classify_move_motif(board, mv.uci()),
                        "source_models": [m_name],
                    }
                elif m_name not in existing["source_models"]:
                    existing["source_models"].append(m_name)

    ordered = sorted(
        records_by_fen5.values(),
        key=lambda rec: (rec["root_idx"], rec["move_uci"], rec["fen5"]),
    )
    for rec in ordered:
        rec["source_models"] = sorted(rec["source_models"])
    return ordered


# ---------------------------------------------------------------------------
# 3. Part 16A: Exact Weight vs Depth (R=8 -> R=12) Telescoping Decomposition
# ---------------------------------------------------------------------------


def evaluate_interp16a_weight_vs_depth(
    cp_losses_by_cell: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_cell: Mapping[str, Sequence[bool | float] | np.ndarray],
    moves_by_cell: Mapping[str, Sequence[str]],
    *,
    phases: Sequence[str] | None = None,
    nodes1_cp_losses: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    nodes1_sf_match: Mapping[str, Sequence[bool | float] | np.ndarray] | None = None,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate exact Weight vs Depth (``R=8 -> R=12``) telescoping decompositions.

    Requires all 5 canonical cells (``base_r8``, ``pln_r8``, ``pln_r12``,
    ``pln_r8_pol_base_r8_val``, ``pln_r12_pol_base_r8_val``) with aligned
    per-position vectors. Verifies BOTH exact telescoping identities to
    ``< 1e-12``, runs paired permutation ``p_one``/``p_two`` + bootstrap 95% CIs
    with Holm-Bonferroni correction across each ``{weight, depth}`` family and
    across all 8 structured pairwise contrasts, and reports move agreement,
    optional ``search_gains_vs_nodes1``, and optional ``by_phase`` breakdowns.
    """
    missing_cp = [c for c in CANONICAL_DECOMP_CELLS if c not in cp_losses_by_cell]
    missing_sf = [c for c in CANONICAL_DECOMP_CELLS if c not in sf_match_by_cell]
    missing_mv = [c for c in CANONICAL_DECOMP_CELLS if c not in moves_by_cell]
    if missing_cp or missing_sf or missing_mv:
        raise ValueError(
            f"Missing canonical decomposition cell keys: cp={missing_cp}, "
            f"sf={missing_sf}, moves={missing_mv}"
        )

    losses: dict[str, np.ndarray] = {}
    matches: dict[str, np.ndarray] = {}
    moves: dict[str, list[str]] = {}
    n_ref: int | None = None

    for cell in CANONICAL_DECOMP_CELLS:
        arr_l = _to_f64_1d(cp_losses_by_cell[cell], f"cp_losses[{cell!r}]")
        arr_m = _to_f64_1d(sf_match_by_cell[cell], f"sf_match[{cell!r}]")
        mv_list = [str(m) for m in moves_by_cell[cell]]
        if arr_l.size == 0:
            raise ValueError(f"Cell {cell!r} must be non-empty")
        if arr_l.size != arr_m.size or arr_l.size != len(mv_list):
            raise ValueError(
                f"Cell {cell!r} length mismatch: cp={arr_l.size}, sf={arr_m.size}, "
                f"moves={len(mv_list)}"
            )
        if n_ref is None:
            n_ref = int(arr_l.size)
        elif arr_l.size != n_ref:
            raise ValueError(f"Cell {cell!r} length {arr_l.size} != {n_ref}")
        losses[cell] = arr_l
        matches[cell] = arr_m
        moves[cell] = mv_list

    assert n_ref is not None
    if phases is not None and len(phases) != n_ref:
        raise ValueError(f"phases length {len(phases)} != {n_ref}")

    if (nodes1_cp_losses is None) ^ (nodes1_sf_match is None):
        raise ValueError("Provide both nodes1_cp_losses and nodes1_sf_match, or neither")

    n1_losses_for_cell: dict[str, np.ndarray] | None = None
    n1_matches_for_cell: dict[str, np.ndarray] | None = None
    if nodes1_cp_losses is not None and nodes1_sf_match is not None:
        n1_losses_for_cell = {}
        n1_matches_for_cell = {}
        policy_source_key = {
            "base_r8": "base_r8",
            "pln_r8": "pln_r8",
            "pln_r12": "pln_r12",
            "pln_r8_pol_base_r8_val": "pln_r8",
            "pln_r12_pol_base_r8_val": "pln_r12",
        }
        for cell in CANONICAL_DECOMP_CELLS:
            src_key = cell if cell in nodes1_cp_losses else policy_source_key[cell]
            if src_key not in nodes1_cp_losses or src_key not in nodes1_sf_match:
                raise ValueError(
                    f"nodes1 baselines must supply either cell key {cell!r} or "
                    f"policy-source key {policy_source_key[cell]!r}"
                )
            al = _to_f64_1d(nodes1_cp_losses[src_key], f"nodes1_cp_losses[{src_key!r}]")
            am = _to_f64_1d(nodes1_sf_match[src_key], f"nodes1_sf_match[{src_key!r}]")
            if al.size != n_ref or am.size != n_ref:
                raise ValueError(
                    f"nodes1 baseline {src_key!r} lengths ({al.size}, {am.size}) != {n_ref}"
                )
            n1_losses_for_cell[cell] = al
            n1_matches_for_cell[cell] = am

    def _compute_telescoping_track(
        per_pos: dict[str, dict[str, np.ndarray]],
        *,
        c_start: str,
        c_mid: str,
        c_end: str,
        weight_key: str,
        depth_key: str,
        total_key: str,
        zeros_map: dict[str, np.ndarray],
        track_seed: int,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        w_vecs: dict[str, np.ndarray] = {}
        d_vecs: dict[str, np.ndarray] = {}
        t_vecs: dict[str, np.ndarray] = {}
        id_errs: dict[str, float] = {}
        shares: dict[str, dict[str, float | None]] = {}

        for m in _MOVE_METRICS:
            y0 = per_pos[c_start][m]
            y1 = per_pos[c_mid][m]
            y2 = per_pos[c_end][m]
            w_vec = y1 - y0
            d_vec = y2 - y1
            t_vec = y2 - y0
            err = float(np.max(np.abs(t_vec - (w_vec + d_vec))))
            if err >= 1e-12:
                raise RuntimeError(
                    f"Telescoping identity violation ({c_start}->{c_mid}->{c_end}) on {m!r}: "
                    f"max_abs_err={err:.3e}"
                )
            w_vecs[m] = w_vec
            d_vecs[m] = d_vec
            t_vecs[m] = t_vec
            id_errs[m] = err

            mean_w = float(np.mean(w_vec))
            mean_d = float(np.mean(d_vec))
            mean_t = float(np.mean(t_vec))
            if abs(mean_t) >= 1e-12:
                shares[m] = {
                    "weight_share_of_total": float(mean_w / mean_t),
                    "depth_share_of_total": float(mean_d / mean_t),
                }
            else:
                shares[m] = {
                    "weight_share_of_total": None,
                    "depth_share_of_total": None,
                }

        raw_two = {
            weight_key: compare_models_paired_13b(
                w_vecs,
                zeros_map,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=track_seed + 100,
            ),
            depth_key: compare_models_paired_13b(
                d_vecs,
                zeros_map,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=track_seed + 200,
            ),
        }
        adj_track = adjust_pairwise_contrasts_holm(raw_two)
        adj_track[total_key] = compare_models_paired_13b(
            t_vecs,
            zeros_map,
            metrics=_MOVE_METRICS,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=track_seed + 300,
        )
        adj_track["shares_of_total"] = shares
        adj_track["telescoping_identity_max_abs_err"] = id_errs
        return adj_track, id_errs

    def _eval_slice(indices: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        n_slice = int(indices.size)
        cell_summary: dict[str, dict[str, Any]] = {}
        per_pos: dict[str, dict[str, np.ndarray]] = {}
        slice_moves: dict[str, list[str]] = {}

        for cell in CANONICAL_DECOMP_CELLS:
            res = compute_move_cp_loss_metrics(
                losses[cell][indices],
                matches[cell][indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            per_pos[cell] = res["per_position"]
            cell_summary[cell] = {k: v for k, v in res.items() if k != "per_position"}
            slice_moves[cell] = [moves[cell][int(i)] for i in indices]

        zeros_map = {m: np.zeros(n_slice, dtype=np.float64) for m in _MOVE_METRICS}

        full_decomp, full_errs = _compute_telescoping_track(
            per_pos,
            c_start="base_r8",
            c_mid="pln_r8",
            c_end="pln_r12",
            weight_key="weight_effect_pln8_minus_base8",
            depth_key="depth_effect_pln12_minus_pln8",
            total_key="total_effect_pln12_minus_base8",
            zeros_map=zeros_map,
            track_seed=slice_seed,
        )
        pol_decomp, pol_errs = _compute_telescoping_track(
            per_pos,
            c_start="base_r8",
            c_mid="pln_r8_pol_base_r8_val",
            c_end="pln_r12_pol_base_r8_val",
            weight_key="policy_weight_effect",
            depth_key="policy_depth_effect",
            total_key="policy_total_effect",
            zeros_map=zeros_map,
            track_seed=slice_seed + 500,
        )

        raw_pairwise: dict[str, dict[str, Any]] = {}
        move_agreement: dict[str, dict[str, Any]] = {}
        for idx_c, (c_a, c_b) in enumerate(_DECOMP_PAIRWISE_CONTRASTS):
            cname = f"{c_a}_vs_{c_b}"
            raw_pairwise[cname] = compare_models_paired_13b(
                per_pos[c_a],
                per_pos[c_b],
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 1_000 + idx_c * 100,
            )
            move_agreement[cname] = compute_move_agreement_summary(
                slice_moves[c_a],
                slice_moves[c_b],
                per_pos[c_a]["cp_loss"],
                per_pos[c_b]["cp_loss"],
            )
        adj_pairwise = adjust_pairwise_contrasts_holm(raw_pairwise)

        slice_out: dict[str, Any] = {
            "n_samples": n_slice,
            "cells": cell_summary,
            "full_model_decomposition": full_decomp,
            "policy_isolated_decomposition": pol_decomp,
            "telescoping_identity_max_abs_err": {
                "full_model": full_errs,
                "policy_isolated": pol_errs,
            },
            "pairwise_contrasts": adj_pairwise,
            "move_agreement": move_agreement,
        }

        if n1_losses_for_cell is not None and n1_matches_for_cell is not None:
            raw_gains: dict[str, dict[str, Any]] = {}
            for idx_g, cell in enumerate(CANONICAL_DECOMP_CELLS):
                n1_res = compute_move_cp_loss_metrics(
                    n1_losses_for_cell[cell][indices],
                    n1_matches_for_cell[cell][indices],
                    blunder_threshold_cp=blunder_threshold_cp,
                    severe_threshold_cp=severe_threshold_cp,
                )
                raw_gains[f"{cell}_minus_nodes1"] = compare_models_paired_13b(
                    per_pos[cell],
                    n1_res["per_position"],
                    metrics=_MOVE_METRICS,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + 5_000 + idx_g * 100,
                )
            slice_out["search_gains_vs_nodes1"] = adjust_pairwise_contrasts_holm(raw_gains)

        return slice_out

    all_idx = np.arange(n_ref, dtype=np.int64)
    result: dict[str, Any] = {
        "n_positions": n_ref,
        "canonical_cells": list(CANONICAL_DECOMP_CELLS),
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "overall": _eval_slice(all_idx, slice_seed=seed),
    }

    if phases is not None:
        phase_strs = [str(p) for p in phases]
        by_phase: dict[str, Any] = {}
        for p_idx, phase_name in enumerate(sorted(set(phase_strs))):
            idx = np.flatnonzero(np.asarray([p == phase_name for p in phase_strs], dtype=bool))
            by_phase[phase_name] = _eval_slice(idx, slice_seed=seed + 20_000 + p_idx * 1_000)
        result["by_phase"] = by_phase

    return sanitize_for_json(result)


# ---------------------------------------------------------------------------
# 4. Part 16B-i: Structural Move-Ranking Audit Across Roots & Interior Nodes
# ---------------------------------------------------------------------------


def evaluate_interp16b_move_ranking_audit(
    boards: Sequence[chess.Board],
    raw_logits_by_model: Mapping[str, np.ndarray | torch.Tensor],
    sf_best_ucis: Sequence[str],
    *,
    depths: Sequence[int] | None = None,
    strata: Sequence[str] | None = None,
    model_order: Sequence[str] | None = None,
    contrasts: Sequence[tuple[str, str]] | None = None,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Audit Stockfish-best move rankings across models, motifs, depths, and strata.

    Evaluates :func:`compute_sf_best_move_ranks` for every model, computes paired
    Holm-adjusted contrasts on ``(reciprocal_rank, rank, top1, top3, top5,
    sf_best_prob)`` alongside :func:`compute_rank_shift_summary`, and stratifies
    results across ``overall``, ``by_motif`` (``check``/``capture``/``quiet``),
    optional ``by_depth``, and optional ``by_stratum``.
    """
    n = len(boards)
    if n == 0:
        raise ValueError("boards must be non-empty")
    if len(sf_best_ucis) != n:
        raise ValueError(f"sf_best_ucis length {len(sf_best_ucis)} != boards length {n}")
    if len(raw_logits_by_model) < 2:
        raise ValueError("raw_logits_by_model must contain at least 2 models")
    if depths is not None and len(depths) != n:
        raise ValueError(f"depths length {len(depths)} != boards length {n}")
    if strata is not None and len(strata) != n:
        raise ValueError(f"strata length {len(strata)} != boards length {n}")

    available = list(raw_logits_by_model.keys())
    if model_order is None:
        canonical_pref = ("base_r8", "pln_r8", "pln_r12", "blend50")
        ordered_models = [m for m in canonical_pref if m in raw_logits_by_model] + [
            m for m in available if m not in canonical_pref
        ]
    else:
        ordered_models = [str(m) for m in model_order]
        missing_m = [m for m in ordered_models if m not in raw_logits_by_model]
        if missing_m:
            raise ValueError(f"model_order contains unknown models: {missing_m}")
        if len(ordered_models) < 2:
            raise ValueError("model_order must contain at least 2 models")

    if contrasts is None:
        mset = set(ordered_models)
        if {"base_r8", "pln_r8", "pln_r12"}.issubset(mset):
            contrast_list: list[tuple[str, str]] = [
                ("pln_r8", "base_r8"),
                ("pln_r12", "pln_r8"),
                ("pln_r12", "base_r8"),
            ]
            if "blend50" in mset:
                contrast_list.extend([("blend50", "base_r8"), ("blend50", "pln_r12")])
        else:
            contrast_list = [
                (ordered_models[j], ordered_models[i])
                for i in range(len(ordered_models))
                for j in range(i + 1, len(ordered_models))
            ]
    else:
        contrast_list = [(str(a), str(b)) for a, b in contrasts]
        if not contrast_list:
            raise ValueError("contrasts must be non-empty when explicitly provided")
        for m_a, m_b in contrast_list:
            if m_a not in raw_logits_by_model or m_b not in raw_logits_by_model:
                raise ValueError(f"Contrast ({m_a!r}, {m_b!r}) references unknown model")

    # Compute full per-position rank metrics once per model
    full_per_model: dict[str, dict[str, Any]] = {}
    for m in ordered_models:
        full_per_model[m] = compute_sf_best_move_ranks(boards, raw_logits_by_model[m], sf_best_ucis)

    motifs_all: list[str] = list(full_per_model[ordered_models[0]]["per_position"]["motif"])

    def _summarize_model_slice(per_pos_full: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
        r = per_pos_full["rank"][idx]
        rr = per_pos_full["reciprocal_rank"][idx]
        t1 = per_pos_full["top1"][idx]
        t3 = per_pos_full["top3"][idx]
        t5 = per_pos_full["top5"][idx]
        sp = per_pos_full["sf_best_prob"][idx]
        lg = per_pos_full["logit_gap_to_top1"][idx]
        nl = per_pos_full["n_legal_moves"][idx]
        m_counts = {ml: 0 for ml in MOTIF_LABELS}
        for i_val in idx:
            m_counts[motifs_all[int(i_val)]] += 1
        return {
            "n_positions": int(idx.size),
            "mrr": float(np.mean(rr)),
            "top1_rate": float(np.mean(t1)),
            "top3_rate": float(np.mean(t3)),
            "top5_rate": float(np.mean(t5)),
            "mean_rank": float(np.mean(r)),
            "median_rank": float(np.median(r)),
            "q25_rank": float(np.quantile(r, 0.25)),
            "q75_rank": float(np.quantile(r, 0.75)),
            "mean_sf_best_prob": float(np.mean(sp)),
            "mean_logit_gap_to_top1": float(np.mean(lg)),
            "mean_n_legal_moves": float(np.mean(nl)),
            "motif_counts": m_counts,
        }

    def _eval_slice(idx: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        models_out: dict[str, Any] = {}
        slice_pp: dict[str, dict[str, np.ndarray]] = {}
        for m in ordered_models:
            pp_full = full_per_model[m]["per_position"]
            models_out[m] = _summarize_model_slice(pp_full, idx)
            slice_pp[m] = {k: pp_full[k][idx] for k in _RANK_METRICS}

        raw_contrasts: dict[str, dict[str, Any]] = {}
        rank_shifts: dict[str, dict[str, Any]] = {}
        for c_i, (m_a, m_b) in enumerate(contrast_list):
            cname = f"{m_a}_vs_{m_b}"
            raw_contrasts[cname] = compare_models_paired_13b(
                slice_pp[m_a],
                slice_pp[m_b],
                metrics=_RANK_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 100 + c_i * 100,
            )
            rank_shifts[cname] = compute_rank_shift_summary(
                slice_pp[m_a]["rank"],
                slice_pp[m_b]["rank"],
            )

        adj_contrasts = adjust_pairwise_contrasts_holm(raw_contrasts)
        for cname in adj_contrasts:
            adj_contrasts[cname]["rank_shift"] = rank_shifts[cname]

        return {
            "n_positions": int(idx.size),
            "models": models_out,
            "contrasts": adj_contrasts,
        }

    all_idx = np.arange(n, dtype=np.int64)
    overall = _eval_slice(all_idx, slice_seed=seed)

    by_motif: dict[str, Any] = {}
    for m_i, motif_label in enumerate(MOTIF_LABELS):
        idx = np.flatnonzero(np.asarray([m == motif_label for m in motifs_all], dtype=bool))
        if idx.size > 0:
            by_motif[motif_label] = _eval_slice(idx, slice_seed=seed + 10_000 + m_i * 1_000)

    out: dict[str, Any] = {
        "n_positions": n,
        "models": ordered_models,
        "contrast_pairs": [f"{a}_vs_{b}" for a, b in contrast_list],
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "overall": overall,
        "by_motif": by_motif,
    }

    if depths is not None:
        depth_arr = np.asarray([int(d) for d in depths], dtype=np.int64)
        by_depth: dict[str, Any] = {}
        for d_i, d_val in enumerate(sorted(set(int(d) for d in depth_arr))):
            idx = np.flatnonzero(depth_arr == d_val)
            by_depth[f"depth_{d_val}"] = _eval_slice(idx, slice_seed=seed + 30_000 + d_i * 1_000)
        out["by_depth"] = by_depth

    if strata is not None:
        strata_strs = [str(s) for s in strata]
        by_stratum: dict[str, Any] = {}
        for s_i, s_val in enumerate(sorted(set(strata_strs))):
            idx = np.flatnonzero(np.asarray([s == s_val for s in strata_strs], dtype=bool))
            by_stratum[s_val] = _eval_slice(idx, slice_seed=seed + 50_000 + s_i * 1_000)
        out["by_stratum"] = by_stratum

    return sanitize_for_json(out)


# ---------------------------------------------------------------------------
# 5. Part 16B-ii: Zero-Gradient 50/50 Policy-Logit Blend Evaluation
# ---------------------------------------------------------------------------


def evaluate_interp16b_policy_blend(
    cp_losses_by_blend: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_blend: Mapping[str, Sequence[bool | float] | np.ndarray],
    moves_by_blend: Mapping[str, Sequence[str]],
    *,
    base_cp_losses: Sequence[float] | np.ndarray,
    base_sf_match: Sequence[bool | float] | np.ndarray,
    base_moves: Sequence[str],
    pln_cp_losses: Sequence[float] | np.ndarray,
    pln_sf_match: Sequence[bool | float] | np.ndarray,
    pln_moves: Sequence[str],
    phases: Sequence[str] | None = None,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate zero-gradient policy-logit blend variants vs BOTH pure models.

    Tests every supplied blend variant against pure ``Base R=8`` and against
    pure ``PLN R=12`` using paired sign-flip permutation ``p_one``/``p_two``,
    bootstrap 95% CIs, and Holm-Bonferroni correction across blend variants for
    each reference family, alongside move-agreement summaries, a
    ``best_blend_summary`` block, and optional ``by_phase`` breakdowns.
    """
    if not cp_losses_by_blend:
        raise ValueError("cp_losses_by_blend must contain at least 1 blend variant")
    if set(cp_losses_by_blend.keys()) != set(sf_match_by_blend.keys()) or set(
        cp_losses_by_blend.keys()
    ) != set(moves_by_blend.keys()):
        raise ValueError("Blend variant keys must match across cp_losses, sf_match, and moves")

    variant_keys = [v for v in CANONICAL_BLEND_VARIANTS if v in cp_losses_by_blend] + sorted(
        k for k in cp_losses_by_blend if k not in CANONICAL_BLEND_VARIANTS
    )

    base_l = _to_f64_1d(base_cp_losses, "base_cp_losses")
    base_m = _to_f64_1d(base_sf_match, "base_sf_match")
    base_mv = [str(m) for m in base_moves]
    pln_l = _to_f64_1d(pln_cp_losses, "pln_cp_losses")
    pln_m = _to_f64_1d(pln_sf_match, "pln_sf_match")
    pln_mv = [str(m) for m in pln_moves]

    n_ref = int(base_l.size)
    if n_ref == 0:
        raise ValueError("Reference arrays must be non-empty")
    if (
        base_m.size != n_ref
        or len(base_mv) != n_ref
        or pln_l.size != n_ref
        or pln_m.size != n_ref
        or len(pln_mv) != n_ref
    ):
        raise ValueError("All reference arrays and move lists must share the same length")
    if phases is not None and len(phases) != n_ref:
        raise ValueError(f"phases length {len(phases)} != {n_ref}")

    blend_losses: dict[str, np.ndarray] = {}
    blend_matches: dict[str, np.ndarray] = {}
    blend_moves: dict[str, list[str]] = {}
    for vk in variant_keys:
        al = _to_f64_1d(cp_losses_by_blend[vk], f"cp_losses_by_blend[{vk!r}]")
        am = _to_f64_1d(sf_match_by_blend[vk], f"sf_match_by_blend[{vk!r}]")
        mv = [str(m) for m in moves_by_blend[vk]]
        if al.size != n_ref or am.size != n_ref or len(mv) != n_ref:
            raise ValueError(
                f"Blend variant {vk!r} lengths ({al.size}, {am.size}, {len(mv)}) != {n_ref}"
            )
        blend_losses[vk] = al
        blend_matches[vk] = am
        blend_moves[vk] = mv

    def _eval_slice(indices: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        base_res = compute_move_cp_loss_metrics(
            base_l[indices],
            base_m[indices],
            blunder_threshold_cp=blunder_threshold_cp,
            severe_threshold_cp=severe_threshold_cp,
        )
        pln_res = compute_move_cp_loss_metrics(
            pln_l[indices],
            pln_m[indices],
            blunder_threshold_cp=blunder_threshold_cp,
            severe_threshold_cp=severe_threshold_cp,
        )
        base_pp = base_res["per_position"]
        pln_pp = pln_res["per_position"]
        base_slice_mv = [base_mv[int(i)] for i in indices]
        pln_slice_mv = [pln_mv[int(i)] for i in indices]

        variant_summary: dict[str, dict[str, Any]] = {}
        raw_vs_base: dict[str, dict[str, Any]] = {}
        raw_vs_pln: dict[str, dict[str, Any]] = {}
        agree_vs_base: dict[str, dict[str, Any]] = {}
        agree_vs_pln: dict[str, dict[str, Any]] = {}

        for v_i, vk in enumerate(variant_keys):
            v_res = compute_move_cp_loss_metrics(
                blend_losses[vk][indices],
                blend_matches[vk][indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            v_pp = v_res["per_position"]
            v_slice_mv = [blend_moves[vk][int(i)] for i in indices]
            variant_summary[vk] = {k: v for k, v in v_res.items() if k != "per_position"}

            cname_base = f"{vk}_vs_base_r8"
            cname_pln = f"{vk}_vs_pln_r12"
            raw_vs_base[cname_base] = compare_models_paired_13b(
                v_pp,
                base_pp,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 100 + v_i * 100,
            )
            raw_vs_pln[cname_pln] = compare_models_paired_13b(
                v_pp,
                pln_pp,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 1_000 + v_i * 100,
            )
            agree_vs_base[cname_base] = compute_move_agreement_summary(
                v_slice_mv,
                base_slice_mv,
                v_pp["cp_loss"],
                base_pp["cp_loss"],
            )
            agree_vs_pln[cname_pln] = compute_move_agreement_summary(
                v_slice_mv,
                pln_slice_mv,
                v_pp["cp_loss"],
                pln_pp["cp_loss"],
            )

        adj_vs_base = adjust_pairwise_contrasts_holm(raw_vs_base)
        adj_vs_pln = adjust_pairwise_contrasts_holm(raw_vs_pln)

        best_vk = min(
            variant_keys,
            key=lambda vk: (
                float(variant_summary[vk]["mean_cp_loss"]),
                -float(variant_summary[vk]["sf_top1_match_rate"]),
                vk,
            ),
        )
        best_cp = float(variant_summary[best_vk]["mean_cp_loss"])
        base_cp = float(base_res["mean_cp_loss"])
        pln_cp = float(pln_res["mean_cp_loss"])

        best_summary = {
            "best_variant": best_vk,
            "best_mean_cp_loss": best_cp,
            "base_r8_mean_cp_loss": base_cp,
            "pln_r12_mean_cp_loss": pln_cp,
            "delta_vs_base_cp_loss": float(best_cp - base_cp),
            "delta_vs_pln_cp_loss": float(best_cp - pln_cp),
            "beats_base_numerically": bool(best_cp < base_cp),
            "beats_pln_numerically": bool(best_cp < pln_cp),
            "beats_both_numerically": bool(best_cp < base_cp and best_cp < pln_cp),
        }

        return {
            "n_samples": int(indices.size),
            "references": {
                "base_r8": {k: v for k, v in base_res.items() if k != "per_position"},
                "pln_r12": {k: v for k, v in pln_res.items() if k != "per_position"},
            },
            "blend_variants": variant_summary,
            "contrasts_vs_base": adj_vs_base,
            "contrasts_vs_pln": adj_vs_pln,
            "move_agreement_vs_base": agree_vs_base,
            "move_agreement_vs_pln": agree_vs_pln,
            "best_blend_summary": best_summary,
        }

    all_idx = np.arange(n_ref, dtype=np.int64)
    result: dict[str, Any] = {
        "n_positions": n_ref,
        "blend_variants": variant_keys,
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "overall": _eval_slice(all_idx, slice_seed=seed),
    }

    if phases is not None:
        phase_strs = [str(p) for p in phases]
        by_phase: dict[str, Any] = {}
        for p_idx, phase_name in enumerate(sorted(set(phase_strs))):
            idx = np.flatnonzero(np.asarray([p == phase_name for p in phase_strs], dtype=bool))
            by_phase[phase_name] = _eval_slice(idx, slice_seed=seed + 20_000 + p_idx * 1_000)
        result["by_phase"] = by_phase

    return sanitize_for_json(result)


__all__ = [
    "BlendedPolicyValueBackend",
    "classify_move_motif",
    "collect_depth1_children_for_roots",
    "compute_rank_shift_summary",
    "compute_sf_best_move_ranks",
    "evaluate_interp16a_weight_vs_depth",
    "evaluate_interp16b_move_ranking_audit",
    "evaluate_interp16b_policy_blend",
]
