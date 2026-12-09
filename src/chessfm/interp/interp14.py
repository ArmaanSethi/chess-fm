"""INTERP #14: Tree-search leaf WDL calibration and paired MCTS move-quality analysis.

Directly follows up on INTERP #13B's falsification of static root WDL calibration
for ``LoopChess-50M-PLN (R=12)`` vs ``Base LoopChess-50M (R=8)`` by testing:

1. **Part 14A — Off-Distribution Depth 2–4 Interior Tree-Leaf WDL Calibration:**
   Extracts real depth 2–4 non-terminal rollout leaves from BOTH models' Gumbel
   MCTS trees via read-only :class:`LeafRecordingMCTSEngine` (zero search math
   modifications), classifies each leaf deterministically along the root→leaf
   move path (``quiet`` / ``tactical_non_sac`` / ``sacrifice_or_imbalance``),
   constructs a deduplicated, root-excluded, symmetric leaf pool via
   :func:`build_balanced_leaf_pool`, and evaluates WDL calibration (3-class Brier,
   expected-score Brier, 10-bin ECE, MAE, Spearman ``r``, Pearson ``r``) with
   exact paired permutation ``p_one``/``p_two``, 95% bootstrap CIs (including
   ``ΔSpearman r`` and ``ΔPearson r``), and Holm-Bonferroni corrections.
2. **Part 14B — Paired Gumbel MCTS Move Centipawn Loss & Blunder Rate:**
   Compares ``nodes=1``, ``MCTS-16``, and ``MCTS-64`` move quality (clamped
   CP-loss, median/IQR, blunder rate ``>= 100 cp``, severe blunder rate
   ``>= 300 cp``, Stockfish 17.1 Top-1 match rate), within-model search gains,
   and Difference-in-Differences search-gain contrasts across models with exact
   paired permutation tests, bootstrap 95% CIs, Holm/Bonferroni adjustments,
   and game-phase breakdowns.

All statistical routines operate in float64 with deterministic seeds and return
JSON-safe structures via :func:`chessfm.interp.latent_safety.sanitize_for_json`.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

import chess
import numpy as np
import torch

from chessfm.engine.mcts import (
    VOCAB_SIZE,
    BatchedMCTSEngine,
    BatchInferenceBackend,
    SearchResult,
    _MCTSNode,
)
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    compare_models_paired_13b,
    compute_wdl_calibration_metrics,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.loop_dynamics import _average_ranks, spearman_rank_correlation

# Standard piece centipawn values for deterministic material-swing classification.
_PIECE_CP_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def canonical_fen4(fen: str) -> str:
    """Return canonical 4-field FEN (piece placement, side-to-move, castling, ep)."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"Expected FEN with at least 4 fields, got {fen!r}")
    return " ".join(parts[:4])


def _to_f64_1d(values: Sequence[float] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    arr = np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _material_diff_cp(board: chess.Board, pov_color: chess.Color) -> int:
    """Compute material balance in centipawns from ``pov_color``'s perspective."""
    total = 0
    for piece_type, val in _PIECE_CP_VALUES.items():
        if val == 0:
            continue
        own = len(board.pieces(piece_type, pov_color))
        opp = len(board.pieces(piece_type, not pov_color))
        total += (own - opp) * val
    return int(total)


# ---------------------------------------------------------------------------
# 1. Bit-Exact Cached Inference Backend & Read-Only Leaf-Recording MCTS
# ---------------------------------------------------------------------------


class CachedInferenceBackend:
    """FEN4-keyed bit-exact caching wrapper around any ``BatchInferenceBackend``.

    Eliminates redundant neural-network evaluations across overlapping MCTS
    budgets (e.g. ``MCTS-16`` and ``MCTS-64`` with ``gumbel_noise=False``) and
    supports explicit pre-batching via :meth:`precompute` with zero numerical
    drift relative to the underlying FP32 backend.
    """

    def __init__(self, base_backend: BatchInferenceBackend) -> None:
        self.base_backend: BatchInferenceBackend = base_backend
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_nn_evals: int = 0
        self._vocab_size: int = VOCAB_SIZE

    def __len__(self) -> int:
        return len(self._cache)

    def get_cached(self, fen4: str) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return cached ``(policy_probs, wdl_probs, mlh_plies)`` for ``fen4`` if present."""
        return self._cache.get(fen4)

    def stats(self) -> dict[str, int]:
        """Return exact cache telemetry counters."""
        return {
            "cache_size": len(self._cache),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "total_nn_evals": int(self.total_nn_evals),
        }

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` using cached FEN4 entries and batch-evaluating misses."""
        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, self._vocab_size), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        keys = [canonical_fen4(b.fen()) for b in boards]
        missing_boards: list[chess.Board] = []
        missing_keys: list[str] = []
        queued_missing: set[str] = set()

        for b, key in zip(boards, keys, strict=True):
            if key in self._cache or key in queued_missing:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                queued_missing.add(key)
                missing_keys.append(key)
                missing_boards.append(b)

        if missing_boards:
            pol_b, wdl_b, mlh_b = self.base_backend.evaluate_batch(missing_boards)
            pol_arr = np.asarray(pol_b, dtype=np.float32)
            wdl_arr = np.asarray(wdl_b, dtype=np.float32)
            mlh_arr = np.asarray(mlh_b, dtype=np.float32).ravel()
            if pol_arr.ndim == 2 and pol_arr.shape[1] > 0:
                self._vocab_size = int(pol_arr.shape[1])
            for idx, key in enumerate(missing_keys):
                self._cache[key] = (
                    np.ascontiguousarray(pol_arr[idx], dtype=np.float32).copy(),
                    np.ascontiguousarray(wdl_arr[idx], dtype=np.float32).copy(),
                    float(mlh_arr[idx]),
                )
            self.total_nn_evals += len(missing_boards)

        out_pol = np.empty((batch_size, self._vocab_size), dtype=np.float32)
        out_wdl = np.empty((batch_size, 3), dtype=np.float32)
        out_mlh = np.empty((batch_size,), dtype=np.float32)
        for i, key in enumerate(keys):
            p_row, w_row, m_val = self._cache[key]
            out_pol[i] = p_row
            out_wdl[i] = w_row
            out_mlh[i] = m_val

        return out_pol, out_wdl, out_mlh

    def precompute(self, boards: Sequence[chess.Board], *, batch_size: int = 16) -> int:
        """Batch-evaluate any uncached boards in ``boards`` into the cache.

        Returns the number of unique newly evaluated positions.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        unique_missing: list[chess.Board] = []
        seen: set[str] = set()
        for b in boards:
            key = canonical_fen4(b.fen())
            if key not in self._cache and key not in seen:
                seen.add(key)
                unique_missing.append(b)
        if not unique_missing:
            return 0
        for start in range(0, len(unique_missing), int(batch_size)):
            chunk = unique_missing[start : start + int(batch_size)]
            self.evaluate_batch(chunk)
        return len(unique_missing)


class LeafRecordingMCTSEngine(BatchedMCTSEngine):
    """Read-only subclass of :class:`BatchedMCTSEngine` that records rollout leaves.

    Overrides :meth:`_backpropagate` solely to record ``(depth, move_path_uci,
    fen, fen4, is_terminal)`` for rollout paths within ``[min_depth, max_depth]``
    while delegating all search/backprop arithmetic verbatim to
    :class:`BatchedMCTSEngine`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._recording_active: bool = False
        self._recording_root_board: chess.Board | None = None
        self._recording_root_idx: int = -1
        self._recording_min_depth: int = 2
        self._recording_max_depth: int = 4
        self._recorded_leaves: list[dict[str, Any]] = []

    def _backpropagate(  # type: ignore[override]
        self,
        path: list[_MCTSNode],
        leaf_wdl: tuple[float, float, float],
        leaf_mlh: float,
        *,
        revert_virtual_loss: bool = False,
    ) -> None:
        BatchedMCTSEngine._backpropagate(
            path,
            leaf_wdl,
            leaf_mlh,
            revert_virtual_loss=revert_virtual_loss,
        )
        if not self._recording_active or self._recording_root_board is None:
            return
        depth = len(path) - 1
        if depth < self._recording_min_depth or depth > self._recording_max_depth:
            return

        sim_board = self._recording_root_board.copy(stack=False)
        move_path_uci: list[str] = []
        for node in path[1:]:
            if node.move is None:
                return
            move_path_uci.append(node.move.uci())
            sim_board.push(node.move)

        leaf_fen = sim_board.fen()
        leaf_fen4 = canonical_fen4(leaf_fen)
        is_terminal = bool(path[-1].is_terminal or sim_board.is_game_over())
        self._recorded_leaves.append(
            {
                "root_idx": int(self._recording_root_idx),
                "root_fen": self._recording_root_board.fen(),
                "root_fen4": canonical_fen4(self._recording_root_board.fen()),
                "depth": int(depth),
                "move_path_uci": move_path_uci,
                "fen": leaf_fen,
                "fen4": leaf_fen4,
                "is_terminal": is_terminal,
            }
        )

    def search_and_collect_leaves(
        self,
        board: chess.Board,
        *,
        root_idx: int,
        nodes: int | None = None,
        min_depth: int = 2,
        max_depth: int = 4,
        path_hashes: Collection[int] | None = None,
        search_mode: Literal["auto", "gumbel", "puct"] | None = None,
    ) -> tuple[SearchResult, list[dict[str, Any]]]:
        """Run MCTS search from ``board`` and return ``(result, recorded_leaves)``."""
        if min_depth < 1 or max_depth < min_depth:
            raise ValueError(
                f"Invalid depth range [{min_depth}, {max_depth}]; require 1 <= min_depth <= max_depth"
            )
        self._recording_root_board = board.copy(stack=False)
        self._recording_root_idx = int(root_idx)
        self._recording_min_depth = int(min_depth)
        self._recording_max_depth = int(max_depth)
        self._recorded_leaves = []
        self._recording_active = True
        try:
            result = self.search(
                board,
                nodes=nodes,
                path_hashes=path_hashes,
                search_mode=search_mode,
            )
            leaves = list(self._recorded_leaves)
        finally:
            self._recording_active = False
            self._recording_root_board = None
        return result, leaves


# ---------------------------------------------------------------------------
# 2. Deterministic Leaf Classifier & Balanced Symmetric Leaf Pool
# ---------------------------------------------------------------------------


def classify_mcts_leaf(
    root_fen: str,
    move_path_uci: Sequence[str],
) -> dict[str, Any]:
    """Deterministically classify a root→leaf MCTS move sequence without an engine.

    Uses standard piece values ``P=100, N=320, B=330, R=500, Q=900`` from the
    root side-to-move's perspective to separate leaves into:

    - ``"sacrifice_or_imbalance"``: net material swing ``>= 200 cp`` OR an
      unrecaptured capture of value ``>= 200 cp`` on the final ply.
    - ``"tactical_non_sac"``: any capture, check, promotion, or leaf-in-check
      not meeting ``"sacrifice_or_imbalance"``.
    - ``"quiet"``: zero captures, checks, promotions, and not in check at leaf.
    """
    board = chess.Board(root_fen)
    root_stm = board.turn
    root_mat = _material_diff_cp(board, root_stm)

    n_captures = 0
    n_checks = 0
    n_promotions = 0
    prev_capture_sq: chess.Square | None = None
    last_capture_value_cp = 0
    last_move_is_recapture = False

    for uci in move_path_uci:
        move = chess.Move.from_uci(str(uci))
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {uci!r} along path from {root_fen!r}")

        is_cap = board.is_capture(move)
        cap_val = 0
        is_recap = False
        if is_cap:
            n_captures += 1
            if board.is_en_passant(move):
                cap_val = _PIECE_CP_VALUES[chess.PAWN]
            else:
                captured = board.piece_at(move.to_square)
                cap_val = _PIECE_CP_VALUES.get(captured.piece_type, 0) if captured else 0
            is_recap = prev_capture_sq is not None and move.to_square == prev_capture_sq
            prev_capture_sq = move.to_square
        else:
            prev_capture_sq = None

        if move.promotion is not None:
            n_promotions += 1

        board.push(move)
        if board.is_check():
            n_checks += 1

        last_capture_value_cp = cap_val
        last_move_is_recapture = is_recap

    leaf_mat = _material_diff_cp(board, root_stm)
    abs_swing = abs(leaf_mat - root_mat)
    leaf_in_check = bool(board.is_check())
    unrecaptured_final_cap = bool(last_capture_value_cp >= 200 and not last_move_is_recapture)

    is_sac = bool(abs_swing >= 200 or unrecaptured_final_cap)
    is_tactical = bool(
        is_sac or n_captures > 0 or n_checks > 0 or n_promotions > 0 or leaf_in_check
    )
    if is_sac:
        stratum = "sacrifice_or_imbalance"
    elif is_tactical:
        stratum = "tactical_non_sac"
    else:
        stratum = "quiet"

    return {
        "depth": len(move_path_uci),
        "n_captures": int(n_captures),
        "n_checks": int(n_checks),
        "n_promotions": int(n_promotions),
        "leaf_in_check": leaf_in_check,
        "root_material_diff_cp": int(root_mat),
        "leaf_material_diff_cp": int(leaf_mat),
        "abs_material_swing_cp": int(abs_swing),
        "is_tactical": is_tactical,
        "is_sacrifice_or_imbalance": is_sac,
        "stratum": stratum,
    }


def _dedupe_valid_leaves(
    leaves: Sequence[Mapping[str, Any]],
    *,
    excluded_root_fen4s: set[str],
    min_depth: int,
    max_depth: int,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Filter valid non-terminal non-root leaves and deduplicate deterministically by FEN4."""
    by_fen4: dict[str, dict[str, Any]] = {}
    n_excluded = 0
    for rec in leaves:
        depth = int(rec["depth"])
        if depth < min_depth or depth > max_depth:
            continue
        fen = str(rec["fen"])
        fen4 = str(rec.get("fen4") or canonical_fen4(fen))
        if bool(rec.get("is_terminal", False)) or fen4 in excluded_root_fen4s:
            n_excluded += 1
            continue
        board = chess.Board(fen)
        if board.is_game_over():
            n_excluded += 1
            continue

        move_path = [str(m) for m in rec["move_path_uci"]]
        cand = {
            "root_idx": int(rec["root_idx"]),
            "root_fen": str(rec["root_fen"]),
            "root_fen4": canonical_fen4(str(rec["root_fen"])),
            "depth": depth,
            "move_path_uci": move_path,
            "fen": fen,
            "fen4": fen4,
            "is_terminal": False,
        }
        prev = by_fen4.get(fen4)
        if prev is None:
            by_fen4[fen4] = cand
        else:
            prev_key = (prev["depth"], prev["root_idx"], tuple(prev["move_path_uci"]))
            cand_key = (cand["depth"], cand["root_idx"], tuple(cand["move_path_uci"]))
            if cand_key < prev_key:
                by_fen4[fen4] = cand
    return by_fen4, n_excluded


def build_balanced_leaf_pool(
    base_leaves: Sequence[Mapping[str, Any]],
    pln_leaves: Sequence[Mapping[str, Any]],
    *,
    root_fen4s: Collection[str],
    max_leaves: int = 800,
    min_depth: int = 2,
    max_depth: int = 4,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a deduplicated, root-excluded, origin-symmetric depth 2–4 leaf pool.

    Merges leaves collected from both ``Base`` and ``PLN`` MCTS trees, excludes
    all root positions and terminal/checkmate/stalemate boards, tags each leaf's
    tree origin (``"shared"``, ``"base_only"``, ``"pln_only"``) and deterministic
    tactical stratum, and samples up to ``max_leaves`` symmetrically across
    depths and origins so neither model's search tree dominates.
    """
    if max_leaves < 1:
        raise ValueError(f"max_leaves must be >= 1, got {max_leaves}")
    if min_depth < 1 or max_depth < min_depth:
        raise ValueError(f"Invalid depth bounds [{min_depth}, {max_depth}]")

    excluded_roots = {canonical_fen4(f) for f in root_fen4s}
    base_map, excl_base = _dedupe_valid_leaves(
        base_leaves,
        excluded_root_fen4s=excluded_roots,
        min_depth=min_depth,
        max_depth=max_depth,
    )
    pln_map, excl_pln = _dedupe_valid_leaves(
        pln_leaves,
        excluded_root_fen4s=excluded_roots,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    depths = list(range(min_depth, max_depth + 1))
    origins = ("shared", "base_only", "pln_only")

    union_records: list[dict[str, Any]] = []
    all_fen4s = sorted(set(base_map.keys()) | set(pln_map.keys()))
    for fen4 in all_fen4s:
        in_base = fen4 in base_map
        in_pln = fen4 in pln_map
        if in_base and in_pln:
            b_rec = base_map[fen4]
            p_rec = pln_map[fen4]
            chosen = b_rec if b_rec["depth"] <= p_rec["depth"] else p_rec
            rec = dict(chosen)
            rec["source_tree"] = "shared"
            rec["base_depth"] = int(b_rec["depth"])
            rec["pln_depth"] = int(p_rec["depth"])
        elif in_base:
            rec = dict(base_map[fen4])
            rec["source_tree"] = "base_only"
            rec["base_depth"] = int(rec["depth"])
            rec["pln_depth"] = None
        else:
            rec = dict(pln_map[fen4])
            rec["source_tree"] = "pln_only"
            rec["base_depth"] = None
            rec["pln_depth"] = int(rec["depth"])

        cls = classify_mcts_leaf(rec["root_fen"], rec["move_path_uci"])
        rec.update(cls)
        union_records.append(rec)

    # Group into deterministic shuffled buckets by (depth, source_tree)
    rng = np.random.default_rng(seed)
    buckets: dict[tuple[int, str], list[dict[str, Any]]] = {
        (d, o): [] for d in depths for o in origins
    }
    for rec in union_records:
        buckets[(int(rec["depth"]), str(rec["source_tree"]))].append(rec)
    for d in depths:
        for o in origins:
            b_list = buckets[(d, o)]
            b_list.sort(key=lambda r: r["fen4"])
            if len(b_list) > 1:
                perm = rng.permutation(len(b_list))
                buckets[(d, o)] = [b_list[int(i)] for i in perm]

    # Symmetric allocation across depths and origins:
    # Step A: allocate balanced depth targets using shared + matched (base_only, pln_only) pairs.
    quota: dict[tuple[int, str], int] = {(d, o): 0 for d in depths for o in origins}
    target_total = min(int(max_leaves), len(union_records))

    # Even initial per-depth targets
    n_d = len(depths)
    base_per_d = target_total // n_d
    rem_d = target_total % n_d
    depth_targets = {d: base_per_d + (1 if i < rem_d else 0) for i, d in enumerate(depths)}

    def _fill_depth_symmetric(d: int, budget: int) -> int:
        used = 0
        # Target roughly 1/3 shared, 1/3 base_only, 1/3 pln_only while keeping base_only == pln_only
        avail_sh = len(buckets[(d, "shared")]) - quota[(d, "shared")]
        avail_pairs = min(
            len(buckets[(d, "base_only")]) - quota[(d, "base_only")],
            len(buckets[(d, "pln_only")]) - quota[(d, "pln_only")],
        )
        want_pairs = min(avail_pairs, budget // 3)
        quota[(d, "base_only")] += want_pairs
        quota[(d, "pln_only")] += want_pairs
        used += 2 * want_pairs

        want_sh = min(avail_sh, budget - used)
        quota[(d, "shared")] += want_sh
        used += want_sh

        # If budget remains and more symmetric pairs exist, add matched pairs
        rem_pairs = min(
            len(buckets[(d, "base_only")]) - quota[(d, "base_only")],
            len(buckets[(d, "pln_only")]) - quota[(d, "pln_only")],
        )
        extra_pairs = min(rem_pairs, (budget - used) // 2)
        quota[(d, "base_only")] += extra_pairs
        quota[(d, "pln_only")] += extra_pairs
        used += 2 * extra_pairs
        return used

    allocated = 0
    for d in depths:
        allocated += _fill_depth_symmetric(d, depth_targets[d])

    # Step B: redistribute any leftover budget symmetrically across depths (pairs then shared)
    made_progress = True
    while allocated < target_total and made_progress:
        made_progress = False
        for d in depths:
            if allocated + 2 <= target_total:
                rem_pairs = min(
                    len(buckets[(d, "base_only")]) - quota[(d, "base_only")],
                    len(buckets[(d, "pln_only")]) - quota[(d, "pln_only")],
                )
                if rem_pairs > 0:
                    quota[(d, "base_only")] += 1
                    quota[(d, "pln_only")] += 1
                    allocated += 2
                    made_progress = True
            if allocated < target_total:
                rem_sh = len(buckets[(d, "shared")]) - quota[(d, "shared")]
                if rem_sh > 0:
                    quota[(d, "shared")] += 1
                    allocated += 1
                    made_progress = True

    # Step C: only if symmetric capacity < target_total, fill residual slots round-robin
    while allocated < target_total:
        progressed = False
        for d in depths:
            for o in ("base_only", "pln_only", "shared"):
                if allocated >= target_total:
                    break
                if quota[(d, o)] < len(buckets[(d, o)]):
                    quota[(d, o)] += 1
                    allocated += 1
                    progressed = True
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for d in depths:
        for o in origins:
            selected.extend(buckets[(d, o)][: quota[(d, o)]])

    # Sort selected deterministically by (depth, source_tree, root_idx, fen4)
    selected.sort(key=lambda r: (r["depth"], r["source_tree"], r["root_idx"], r["fen4"]))

    def _summarize_records(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_d = {str(d): sum(1 for r in recs if int(r["depth"]) == d) for d in depths}
        by_o = {o: sum(1 for r in recs if str(r["source_tree"]) == o) for o in origins}
        by_s = {
            s: sum(1 for r in recs if str(r["stratum"]) == s)
            for s in ("quiet", "tactical_non_sac", "sacrifice_or_imbalance")
        }
        by_do = {
            f"depth_{d}": {
                o: sum(1 for r in recs if int(r["depth"]) == d and str(r["source_tree"]) == o)
                for o in origins
            }
            for d in depths
        }
        return {
            "count": len(recs),
            "by_depth": by_d,
            "by_source_tree": by_o,
            "by_stratum": by_s,
            "by_depth_and_source_tree": by_do,
        }

    summary = sanitize_for_json(
        {
            "n_raw_base": len(base_leaves),
            "n_raw_pln": len(pln_leaves),
            "n_excluded_root_or_terminal": int(excl_base + excl_pln),
            "n_unique_base": len(base_map),
            "n_unique_pln": len(pln_map),
            "n_unique_union": len(union_records),
            "n_selected": len(selected),
            "max_leaves": int(max_leaves),
            "min_depth": int(min_depth),
            "max_depth": int(max_depth),
            "seed": int(seed),
            "union_distribution": _summarize_records(union_records),
            "selected_distribution": _summarize_records(selected),
        }
    )
    return selected, summary


# ---------------------------------------------------------------------------
# 3. Part 14A: Extended Leaf WDL Calibration & Stratified Paired Contrasts
# ---------------------------------------------------------------------------


def compute_pearson_correlation(
    x: Sequence[float] | np.ndarray | torch.Tensor,
    y: Sequence[float] | np.ndarray | torch.Tensor,
) -> tuple[float, float]:
    """Compute exact Pearson correlation ``r`` and two-sided Fisher-z p-value.

    Returns ``(0.0, 1.0)`` for constant arrays or ``n < 3``.
    """
    x_arr = _to_f64_1d(x, "x")
    y_arr = _to_f64_1d(y, "y")
    if x_arr.size != y_arr.size:
        raise ValueError(f"x and y must have identical lengths, got {x_arr.size} vs {y_arr.size}")
    n = int(x_arr.size)
    if n < 3:
        return 0.0, 1.0

    xc = x_arr - np.mean(x_arr)
    yc = y_arr - np.mean(y_arr)
    denom = float(math.sqrt(float(np.sum(xc * xc) * np.sum(yc * yc))))
    if denom <= 1e-15:
        return 0.0, 1.0

    r = float(np.clip(float(np.sum(xc * yc)) / denom, -1.0, 1.0))
    if abs(r) >= 1.0 - 1e-15:
        return r, 0.0

    z = 0.5 * math.log((1.0 + r) / (1.0 - r)) * math.sqrt(max(n - 3, 1))
    p_value = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return r, min(max(p_value, 0.0), 1.0)


def compute_leaf_wdl_metrics(
    wdl_logits: np.ndarray | torch.Tensor,
    sf_wdl_probs: np.ndarray | torch.Tensor,
    sf_cp: np.ndarray | torch.Tensor,
    *,
    n_bins: int = 10,
    cp_clip: float = 1000.0,
) -> dict[str, Any]:
    """Compute leaf WDL calibration metrics extending INTERP #13B with exact Pearson ``r``."""
    base = compute_wdl_calibration_metrics(
        wdl_logits,
        sf_wdl_probs,
        sf_cp,
        n_bins=n_bins,
        cp_clip=cp_clip,
    )
    pred_ev = base["per_position"]["pred_ev"]
    sf_ev = base["per_position"]["sf_ev"]
    cp_arr = _to_f64_1d(sf_cp, "sf_cp")
    cp_clipped = np.clip(cp_arr, -float(cp_clip), float(cp_clip))

    pr_wdl, pp_wdl = compute_pearson_correlation(pred_ev, sf_ev)
    pr_cp, pp_cp = compute_pearson_correlation(pred_ev, cp_clipped)

    base["pearson_r_wdl"] = float(pr_wdl) if np.isfinite(pr_wdl) else None
    base["pearson_p_wdl"] = float(pp_wdl) if np.isfinite(pp_wdl) else None
    base["pearson_r_cp_clipped"] = float(pr_cp) if np.isfinite(pr_cp) else None
    base["pearson_p_cp_clipped"] = float(pp_cp) if np.isfinite(pp_cp) else None
    return base


def _pearson_batch(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorized row-wise Pearson correlation for 2-D arrays of shape ``(B, N)``."""
    xc = x - np.mean(x, axis=1, keepdims=True)
    yc = y - np.mean(y, axis=1, keepdims=True)
    denom = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
    out = np.zeros(x.shape[0], dtype=np.float64)
    valid = denom > 1e-15
    if np.any(valid):
        out[valid] = np.clip(np.sum(xc[valid] * yc[valid], axis=1) / denom[valid], -1.0, 1.0)
    return out


def _paired_bootstrap_corr_diff(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    target: np.ndarray,
    *,
    method: Literal["spearman", "pearson"],
    n_bootstrap: int = 2_000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired percentile bootstrap 95% CI on ``r(pred_a, target) - r(pred_b, target)``."""
    n = int(target.size)
    if method == "spearman":
        r_a, _ = spearman_rank_correlation(pred_a, target)
        r_b, _ = spearman_rank_correlation(pred_b, target)
    else:
        r_a, _ = compute_pearson_correlation(pred_a, target)
        r_b, _ = compute_pearson_correlation(pred_b, target)

    delta = float(r_a - r_b)
    if n < 3 or n_bootstrap < 1:
        return {
            "n_paired": n,
            "r_a": float(r_a),
            "r_b": float(r_b),
            "delta_a_minus_b": delta,
            "ci95_low": None,
            "ci95_high": None,
        }

    rng = np.random.default_rng(seed)
    diffs = np.empty(int(n_bootstrap), dtype=np.float64)
    if method == "pearson":
        chunk = 250
        done = 0
        while done < n_bootstrap:
            m = min(chunk, n_bootstrap - done)
            idx = rng.integers(0, n, size=(m, n))
            t_b = target[idx]
            ra_b = _pearson_batch(pred_a[idx], t_b)
            rb_b = _pearson_batch(pred_b[idx], t_b)
            diffs[done : done + m] = ra_b - rb_b
            done += m
    else:
        for b_idx in range(int(n_bootstrap)):
            idx = rng.integers(0, n, size=n)
            rt = _average_ranks(target[idx])
            ra = _average_ranks(pred_a[idx])
            rb = _average_ranks(pred_b[idx])
            rt_c = rt - rt.mean()
            ra_c = ra - ra.mean()
            rb_c = rb - rb.mean()
            ss_t = float(np.sum(rt_c * rt_c))
            if ss_t <= 1e-15:
                diffs[b_idx] = 0.0
                continue
            ss_a = float(np.sum(ra_c * ra_c))
            ss_b = float(np.sum(rb_c * rb_c))
            rho_a = (
                float(np.clip(np.sum(ra_c * rt_c) / math.sqrt(ss_a * ss_t), -1.0, 1.0))
                if ss_a > 1e-15
                else 0.0
            )
            rho_b = (
                float(np.clip(np.sum(rb_c * rt_c) / math.sqrt(ss_b * ss_t), -1.0, 1.0))
                if ss_b > 1e-15
                else 0.0
            )
            diffs[b_idx] = rho_a - rho_b

    return {
        "n_paired": n,
        "r_a": float(r_a),
        "r_b": float(r_b),
        "delta_a_minus_b": delta,
        "ci95_low": float(np.quantile(diffs, alpha / 2.0)),
        "ci95_high": float(np.quantile(diffs, 1.0 - alpha / 2.0)),
    }


def evaluate_interp14a_leaf_calibration(
    model_wdl_logits: Mapping[str, np.ndarray | torch.Tensor],
    sf_wdl_probs: np.ndarray | torch.Tensor,
    sf_cp: np.ndarray | torch.Tensor,
    leaf_metadata: Sequence[Mapping[str, Any]],
    *,
    contrasts: Sequence[tuple[str, str]] = (
        ("pln_r12", "base_r8"),
        ("pln_r8", "base_r8"),
        ("pln_r12", "pln_r8"),
    ),
    n_bins: int = 10,
    cp_clip: float = 1000.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate Part 14A leaf WDL calibration overall and across depth/tactical/origin strata."""
    if not model_wdl_logits:
        raise ValueError("model_wdl_logits must be non-empty")
    n = len(leaf_metadata)
    if n == 0:
        raise ValueError("leaf_metadata must be non-empty")

    sf_wdl_arr = np.asarray(
        sf_wdl_probs.detach().cpu().numpy()
        if isinstance(sf_wdl_probs, torch.Tensor)
        else sf_wdl_probs,
        dtype=np.float64,
    )
    sf_cp_arr = _to_f64_1d(sf_cp, "sf_cp")
    if sf_wdl_arr.shape != (n, 3):
        raise ValueError(f"sf_wdl_probs must have shape ({n}, 3), got {sf_wdl_arr.shape}")
    if sf_cp_arr.size != n:
        raise ValueError(f"sf_cp length {sf_cp_arr.size} != {n}")

    logits_map: dict[str, np.ndarray] = {}
    for m_name, raw_logits in model_wdl_logits.items():
        arr = np.asarray(
            raw_logits.detach().cpu().numpy()
            if isinstance(raw_logits, torch.Tensor)
            else raw_logits,
            dtype=np.float64,
        )
        if arr.shape != (n, 3):
            raise ValueError(
                f"model_wdl_logits[{m_name!r}] must have shape ({n}, 3), got {arr.shape}"
            )
        logits_map[str(m_name)] = arr

    for m_a, m_b in contrasts:
        if m_a not in logits_map or m_b not in logits_map:
            raise ValueError(f"Contrast ({m_a!r}, {m_b!r}) references unknown model name")

    paired_metrics = ("brier_wdl_3class", "brier_expected_score", "abs_err_ev")

    def _eval_subset(indices: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        if indices.size == 0:
            return {
                "n_samples": 0,
                "models": {},
                "contrasts": {},
                "correlation_contrasts": {},
            }

        sub_wdl = sf_wdl_arr[indices]
        sub_cp = sf_cp_arr[indices]
        sub_cp_clipped = np.clip(sub_cp, -float(cp_clip), float(cp_clip))

        models_out: dict[str, dict[str, Any]] = {}
        per_pos_map: dict[str, dict[str, np.ndarray]] = {}
        for m_name, m_logits in logits_map.items():
            res = compute_leaf_wdl_metrics(
                m_logits[indices],
                sub_wdl,
                sub_cp,
                n_bins=n_bins,
                cp_clip=cp_clip,
            )
            per_pos_map[m_name] = res["per_position"]
            models_out[m_name] = {k: v for k, v in res.items() if k != "per_position"}

        raw_contrasts: dict[str, dict[str, Any]] = {}
        corr_contrasts: dict[str, dict[str, Any]] = {}
        for c_idx, (m_a, m_b) in enumerate(contrasts):
            cname = f"{m_a}_vs_{m_b}"
            raw_contrasts[cname] = compare_models_paired_13b(
                per_pos_map[m_a],
                per_pos_map[m_b],
                metrics=paired_metrics,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + c_idx * 100,
            )
            pred_a = per_pos_map[m_a]["pred_ev"]
            pred_b = per_pos_map[m_b]["pred_ev"]
            sf_ev_sub = per_pos_map[m_a]["sf_ev"]
            corr_contrasts[cname] = {
                "delta_spearman_r_wdl": _paired_bootstrap_corr_diff(
                    pred_a,
                    pred_b,
                    sf_ev_sub,
                    method="spearman",
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + c_idx * 100 + 11,
                ),
                "delta_pearson_r_wdl": _paired_bootstrap_corr_diff(
                    pred_a,
                    pred_b,
                    sf_ev_sub,
                    method="pearson",
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + c_idx * 100 + 22,
                ),
                "delta_spearman_r_cp_clipped": _paired_bootstrap_corr_diff(
                    pred_a,
                    pred_b,
                    sub_cp_clipped,
                    method="spearman",
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + c_idx * 100 + 33,
                ),
                "delta_pearson_r_cp_clipped": _paired_bootstrap_corr_diff(
                    pred_a,
                    pred_b,
                    sub_cp_clipped,
                    method="pearson",
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + c_idx * 100 + 44,
                ),
            }

        adj_contrasts = adjust_pairwise_contrasts_holm(raw_contrasts) if raw_contrasts else {}
        return {
            "n_samples": int(indices.size),
            "models": models_out,
            "contrasts": adj_contrasts,
            "correlation_contrasts": corr_contrasts,
        }

    all_idx = np.arange(n, dtype=np.int64)
    depths_arr = np.asarray([int(m["depth"]) for m in leaf_metadata], dtype=np.int64)
    strata_arr = [str(m.get("stratum", "quiet")) for m in leaf_metadata]
    tactical_arr = np.asarray(
        [
            bool(m.get("is_tactical", str(m.get("stratum", "quiet")) != "quiet"))
            for m in leaf_metadata
        ],
        dtype=bool,
    )
    origin_arr = [str(m.get("source_tree", "shared")) for m in leaf_metadata]

    by_depth: dict[str, Any] = {}
    for d_idx, d in enumerate((2, 3, 4)):
        idx = np.flatnonzero(depths_arr == d)
        by_depth[str(d)] = _eval_subset(idx, slice_seed=seed + 10_000 + d_idx * 1_000)

    by_tactical: dict[str, Any] = {}
    tactical_masks: dict[str, np.ndarray] = {
        "quiet": np.flatnonzero(np.asarray([s == "quiet" for s in strata_arr], dtype=bool)),
        "tactical_all": np.flatnonzero(tactical_arr),
        "tactical_non_sac": np.flatnonzero(
            np.asarray([s == "tactical_non_sac" for s in strata_arr], dtype=bool)
        ),
        "sacrifice_or_imbalance": np.flatnonzero(
            np.asarray([s == "sacrifice_or_imbalance" for s in strata_arr], dtype=bool)
        ),
    }
    for s_idx, (s_name, idx) in enumerate(tactical_masks.items()):
        by_tactical[s_name] = _eval_subset(idx, slice_seed=seed + 20_000 + s_idx * 1_000)

    by_origin: dict[str, Any] = {}
    for o_idx, origin in enumerate(("shared", "base_only", "pln_only")):
        idx = np.flatnonzero(np.asarray([o == origin for o in origin_arr], dtype=bool))
        by_origin[origin] = _eval_subset(idx, slice_seed=seed + 30_000 + o_idx * 1_000)

    return sanitize_for_json(
        {
            "n_leaves": n,
            "model_names": list(logits_map.keys()),
            "contrasts_evaluated": [f"{a}_vs_{b}" for a, b in contrasts],
            "n_permutations": int(n_permutations),
            "n_bootstrap": int(n_bootstrap),
            "overall": _eval_subset(all_idx, slice_seed=seed),
            "by_depth": by_depth,
            "by_tactical_stratum": by_tactical,
            "by_source_tree": by_origin,
        }
    )


# ---------------------------------------------------------------------------
# 4. Part 14B: Paired MCTS Move Quality, Blunder Rate & DiD Search Gains
# ---------------------------------------------------------------------------


def compute_move_cp_loss_metrics(
    cp_losses: Sequence[float] | np.ndarray | torch.Tensor,
    sf_best_match: Sequence[bool | float] | np.ndarray | torch.Tensor,
    *,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
) -> dict[str, Any]:
    """Compute aggregate and per-position centipawn loss, blunder, and SF-match metrics."""
    losses = _to_f64_1d(cp_losses, "cp_losses")
    if isinstance(sf_best_match, torch.Tensor):
        matches = sf_best_match.detach().cpu().numpy().astype(np.float64, copy=False).ravel()
    else:
        matches = np.asarray(sf_best_match, dtype=np.float64).ravel()

    n = int(losses.size)
    if n == 0:
        raise ValueError("cp_losses must be non-empty")
    if matches.size != n:
        raise ValueError(f"sf_best_match length {matches.size} != cp_losses length {n}")
    if not np.all(np.isfinite(matches)):
        raise ValueError("sf_best_match contains non-finite values")
    if blunder_threshold_cp <= 0.0 or severe_threshold_cp < blunder_threshold_cp:
        raise ValueError(
            "Require 0 < blunder_threshold_cp <= severe_threshold_cp, got "
            f"{blunder_threshold_cp} and {severe_threshold_cp}"
        )

    is_blunder = (losses >= float(blunder_threshold_cp)).astype(np.float64)
    is_severe = (losses >= float(severe_threshold_cp)).astype(np.float64)
    match_bin = (matches > 0.5).astype(np.float64)

    q25 = float(np.quantile(losses, 0.25))
    q75 = float(np.quantile(losses, 0.75))
    return {
        "n_samples": n,
        "mean_cp_loss": float(np.mean(losses)),
        "std_cp_loss": float(np.std(losses, ddof=1)) if n > 1 else 0.0,
        "median_cp_loss": float(np.median(losses)),
        "q25_cp_loss": q25,
        "q75_cp_loss": q75,
        "iqr_cp_loss": float(q75 - q25),
        "blunder_threshold_cp": float(blunder_threshold_cp),
        "severe_threshold_cp": float(severe_threshold_cp),
        "n_blunders_100cp": int(np.sum(is_blunder)),
        "blunder_rate_100cp": float(np.mean(is_blunder)),
        "n_severe_300cp": int(np.sum(is_severe)),
        "severe_blunder_rate_300cp": float(np.mean(is_severe)),
        "n_sf_top1_matches": int(np.sum(match_bin)),
        "sf_top1_match_rate": float(np.mean(match_bin)),
        "per_position": {
            "cp_loss": np.ascontiguousarray(losses, dtype=np.float64),
            "is_blunder_100cp": np.ascontiguousarray(is_blunder, dtype=np.float64),
            "is_severe_300cp": np.ascontiguousarray(is_severe, dtype=np.float64),
            "sf_best_match": np.ascontiguousarray(match_bin, dtype=np.float64),
        },
    }


def evaluate_interp14b_search_comparison(
    cp_losses_by_condition: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_condition: Mapping[str, Sequence[bool | float] | np.ndarray],
    *,
    primary_contrasts: Sequence[tuple[str, str]],
    did_contrasts: Sequence[tuple[str, str, str, str, str]] = (),
    phases: Sequence[str] | None = None,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare search conditions with paired permutation tests, DiD gains, and phase splits.

    Each ``did_contrasts`` entry is ``(name, a_search, a_base, b_search, b_base)``
    evaluating ``(a_search - a_base) - (b_search - b_base)`` on every metric.
    """
    if not cp_losses_by_condition:
        raise ValueError("cp_losses_by_condition must be non-empty")
    if set(cp_losses_by_condition.keys()) != set(sf_match_by_condition.keys()):
        raise ValueError("cp_losses_by_condition and sf_match_by_condition must have matching keys")

    cond_losses: dict[str, np.ndarray] = {}
    cond_matches: dict[str, np.ndarray] = {}
    n_ref: int | None = None
    for cond in cp_losses_by_condition:
        arr_l = _to_f64_1d(cp_losses_by_condition[cond], f"cp_losses[{cond!r}]")
        arr_m = _to_f64_1d(sf_match_by_condition[cond], f"sf_match[{cond!r}]")
        if arr_l.size == 0:
            raise ValueError(f"Condition {cond!r} must be non-empty")
        if arr_l.size != arr_m.size:
            raise ValueError(f"Condition {cond!r} length mismatch: {arr_l.size} vs {arr_m.size}")
        if n_ref is None:
            n_ref = int(arr_l.size)
        elif arr_l.size != n_ref:
            raise ValueError(f"Condition {cond!r} has length {arr_l.size}, expected {n_ref}")
        cond_losses[str(cond)] = arr_l
        cond_matches[str(cond)] = arr_m

    assert n_ref is not None
    for c_a, c_b in primary_contrasts:
        if c_a not in cond_losses or c_b not in cond_losses:
            raise ValueError(f"Primary contrast ({c_a!r}, {c_b!r}) references unknown condition")
    for did_name, a_s, a_b, b_s, b_b in did_contrasts:
        for k in (a_s, a_b, b_s, b_b):
            if k not in cond_losses:
                raise ValueError(f"DiD contrast {did_name!r} references unknown condition {k!r}")

    if phases is not None and len(phases) != n_ref:
        raise ValueError(f"phases length {len(phases)} != {n_ref}")

    metric_order = ("cp_loss", "is_blunder_100cp", "is_severe_300cp", "sf_best_match")

    def _eval_slice(indices: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        cond_summary: dict[str, dict[str, Any]] = {}
        per_pos_map: dict[str, dict[str, np.ndarray]] = {}
        for cond in cond_losses:
            res = compute_move_cp_loss_metrics(
                cond_losses[cond][indices],
                cond_matches[cond][indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            per_pos_map[cond] = res["per_position"]
            cond_summary[cond] = {k: v for k, v in res.items() if k != "per_position"}

        raw_primary: dict[str, dict[str, Any]] = {}
        for idx_c, (c_a, c_b) in enumerate(primary_contrasts):
            cname = f"{c_a}_vs_{c_b}"
            raw_primary[cname] = compare_models_paired_13b(
                per_pos_map[c_a],
                per_pos_map[c_b],
                metrics=metric_order,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + idx_c * 100,
            )
        adj_primary = adjust_pairwise_contrasts_holm(raw_primary) if raw_primary else {}

        raw_did: dict[str, dict[str, Any]] = {}
        for idx_d, (did_name, a_s, a_b, b_s, b_b) in enumerate(did_contrasts):
            gain_a = {m: per_pos_map[a_s][m] - per_pos_map[a_b][m] for m in metric_order}
            gain_b = {m: per_pos_map[b_s][m] - per_pos_map[b_b][m] for m in metric_order}
            raw_did[str(did_name)] = compare_models_paired_13b(
                gain_a,
                gain_b,
                metrics=metric_order,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 5_000 + idx_d * 100,
            )
        adj_did = adjust_pairwise_contrasts_holm(raw_did) if raw_did else {}

        return {
            "n_samples": int(indices.size),
            "conditions": cond_summary,
            "contrasts": adj_primary,
            "did_contrasts": adj_did,
        }

    all_idx = np.arange(n_ref, dtype=np.int64)
    out: dict[str, Any] = {
        "n_positions": n_ref,
        "conditions_evaluated": list(cond_losses.keys()),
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
        out["by_phase"] = by_phase

    return sanitize_for_json(out)


# ---------------------------------------------------------------------------
# 5. Deterministic Phase-Stratified Subset Selector
# ---------------------------------------------------------------------------


def select_phase_stratified_indices(
    phases: Sequence[str],
    target_n: int,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Select ``target_n`` deterministic indices preserving exact game-phase proportions.

    Uses the Largest Remainder (Hamilton) method across sorted phase labels and
    samples without replacement inside each phase using ``seed``. Returns sorted
    int64 indices (or ``0..N-1`` when ``target_n >= len(phases)``).
    """
    n_total = len(phases)
    if n_total == 0:
        raise ValueError("phases must be non-empty")
    if target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n}")
    if target_n >= n_total:
        return np.arange(n_total, dtype=np.int64)

    groups: dict[str, list[int]] = {}
    for idx, p in enumerate(phases):
        groups.setdefault(str(p), []).append(idx)

    phase_names = sorted(groups.keys())
    exact_q = {p: (float(target_n) * len(groups[p])) / float(n_total) for p in phase_names}
    quotas = {p: min(len(groups[p]), int(math.floor(exact_q[p]))) for p in phase_names}
    remainder = int(target_n) - sum(quotas.values())

    if remainder > 0:
        order = sorted(
            phase_names,
            key=lambda p: (exact_q[p] - quotas[p], len(groups[p]), p),
            reverse=True,
        )
        for p in order:
            if remainder <= 0:
                break
            if quotas[p] < len(groups[p]):
                quotas[p] += 1
                remainder -= 1

    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for p in phase_names:
        q = quotas[p]
        if q > 0:
            pool = np.asarray(groups[p], dtype=np.int64)
            picks = rng.choice(pool, size=q, replace=False)
            chosen.extend(int(x) for x in picks)

    return np.sort(np.asarray(chosen, dtype=np.int64))


__all__ = [
    "CachedInferenceBackend",
    "LeafRecordingMCTSEngine",
    "build_balanced_leaf_pool",
    "canonical_fen4",
    "classify_mcts_leaf",
    "compute_leaf_wdl_metrics",
    "compute_move_cp_loss_metrics",
    "compute_pearson_correlation",
    "evaluate_interp14a_leaf_calibration",
    "evaluate_interp14b_search_comparison",
    "select_phase_stratified_indices",
]
