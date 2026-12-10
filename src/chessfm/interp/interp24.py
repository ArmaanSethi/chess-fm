"""INTERP #24: Live CB-64 vs Always-4 Micro-Closure & MCTS-256 Non-Transitivity Autopsy.

Pure, deterministic analysis library closing two NeurIPS Area Chair gaps at ``$0.00``
local CPU compute:

1. **Part 24A — Live ``200g`` ``INTERP #21B`` (``CB-64 vs Always-MCTS-4``) Telemetry,
   Stockfish 17.1 ``d=10`` Micro-Closure & Complete ``1,400g`` 4-Match Circuit-Breaker
   Elo-per-GFLOP Frontier** (Completing Live Gap ``G4`` Closure):
   - Replays the strict-FIDE ``200g`` ``CB-64 vs Always-4`` PGN with exact 1-to-1 join
     against the ``18,332``-row ``per_ply_telemetry.jsonl`` log (zero ``claim_draw``
     shortcuts, zero threshold mismatches).
   - Measures live empirical blunder prevalence ``b_live``, monitor recall ``r_live``,
     direct live rescue ``q_4_live`` (on actual live ``Always-MCTS-4`` game plies) and
     ``q_64_live`` (on live triggered ``CB-64`` plies), critical crossover recall
     ``r*_live = q_4_live / q_64_live`` (both gross and net across ``150/200/300 cp``),
     and directly tests ``q_4_live`` against ``INTERP #21``'s counterfactual ``q_4``.
   - Synthesizes the complete **4-Match ``1,400g`` Circuit-Breaker Elo-per-GFLOP
     Frontier** (``M1: CB-64 vs Rand-64``, ``M2: CB-16 vs Rand-16``, ``M3: CB-64 vs
     Always-16``, ``M4: CB-64 vs Always-4``) and evaluates zero-fit competing-risks
     Score MAE and Elo MAE across all ``1,400`` games (``0`` fitted match-score params).

2. **Part 24B — Super-GM ``MCTS-256`` Non-Transitivity Autopsy (``46g`` Direct
   ``H2H-256 #3`` vs ``160g`` Sealed ``SF-256`` Ladders = ``206g``) & Leave-One-Opening-Out
   (LOO) Jackknife Sensitivity** (Closing Gap ``G5``):
   - Runs Stockfish 17.1 ``d=10`` move-by-move trajectory analysis across all ``206``
     games (``0`` missing non-terminal FEN4s): contested ACPL (``|eval| <= 300 cp``),
     ``>= 150 cp`` / ``>= 200 cp`` / ``>= 300 cp`` blunder rates (overall & by phase:
     Opening / Middlegame / Endgame), first decisive blunder attribution & concordance,
     ``>= +200 cp`` winning-advantage conversion rate, and Stockfish opponent blunder
     rates at each anchor (``SF 2600 / 2800 / 3000 / 3190``).
   - Runs delete-1 Leave-One-Opening-Out (LOO) opening jackknives on both ``80g``
     ``10``-opening ``SF-256`` ladders, their paired indirect gap, and the ``23``-opening
     ``46g`` Direct ``H2H-256 #3`` match — quantifying opening-reuse variance inflation
     (VIF), jackknife SE, and jackknife-adjusted transitivity Wald tests.
   - Runs a pre-registered Holm-Bonferroni contrast suite testing why ``Loop-50M R=8``
     leads on ``SF-256`` (``+48.15`` Elo) while trailing ``Dense-58M`` in Direct
     ``H2H-256 #3`` (``-68.86`` Elo).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chess
import chess.pgn
import numpy as np

from chessfm.interp.interp20 import (
    CONTESTED_EVAL_CAP,
    CP_CLIP,
    PHASES,
    ParsedGame,
    bootstrap_diff_ci,
    bootstrap_proportion_ci,
    canonical_fen4,
    classify_board_phase,
    classify_strict_fide_termination,
    compute_anchor_level_comparison,
    compute_h2h_opening_subset_comparison,
    compute_loo_sf_ladder_sensitivity,
    compute_structural_anatomy,
    exact_binomial_two_sided,
    exact_fisher_two_sided,
    holm_bonferroni_adjust,
    permutation_diff_pvalue,
    score_from_result,
    wald_discrepancy_test,
)
from chessfm.interp.interp21 import (
    TAU_30_PREREG,
    Loop1MInferenceRow,
    bootstrap_auroc_ci,
    paired_permutation_diff_pvalue,
)
from chessfm.interp.latent_safety import sanitize_for_json

M4ArmId = Literal["cb64", "always4"]
BLUNDER_THRESHOLDS_CP: tuple[float, ...] = (150.0, 200.0, 300.0)
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/" + "home/",
    "/" + "Users/",
    "/" + "tmp/",
    "." + "gemini",
)


# ---------------------------------------------------------------------------
# Sanitization & Integrity Verification
# ---------------------------------------------------------------------------


def verify_no_forbidden_paths(payload: Any) -> list[str]:
    """Recursively verify that no devbox/PII path tokens appear in ``payload``."""
    violations: list[str] = []

    def _walk(obj: Any, trail: str) -> None:
        if isinstance(obj, str):
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in obj:
                    violations.append(f"{trail}: contains {tok!r}")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk(k, f"{trail}.<key:{k}>")
                _walk(v, f"{trail}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                _walk(v, f"{trail}[{idx}]")

    _walk(payload, "root")
    return violations


def verify_no_nan_inf(payload: Any) -> list[str]:
    """Recursively verify that every numeric value in ``payload`` is finite."""
    violations: list[str] = []

    def _walk(obj: Any, trail: str) -> None:
        if isinstance(obj, (float, np.floating)):
            if not math.isfinite(float(obj)):
                violations.append(f"{trail}: non-finite value {obj!r}")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk(v, f"{trail}.{k}")
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                _walk(v, f"{trail}[{idx}]")

    _walk(payload, "root")
    return violations


def logistic_elo_from_score(score_rate: float) -> float:
    """Convert a score rate in ``(0, 1)`` to logistic Elo delta."""
    s = max(1e-6, min(1.0 - 1e-6, float(score_rate)))
    return float(-400.0 * math.log10((1.0 - s) / s))


def _norm_sf_two_sided(z: float) -> float:
    """Two-sided standard normal p-value ``2 * (1 - Phi(|z|))``."""
    return float(math.erfc(abs(float(z)) / math.sqrt(2.0)))


def _one_sided_from_two(p_two: float, favorable: bool) -> float:
    """Convert an exact symmetric two-sided p-value into one-sided ``P(effect >= obs)``."""
    half = 0.5 * float(p_two)
    return float(min(1.0, max(0.0, half if favorable else 1.0 - half)))


def _auroc_point(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney U AUROC (handles ties via average ranks)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n = all_scores.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and all_scores[order[j + 1]] == all_scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    r_pos = float(np.sum(ranks[: pos.size]))
    u = r_pos - pos.size * (pos.size + 1.0) / 2.0
    return float(u / (pos.size * neg.size))


# ---------------------------------------------------------------------------
# Part 24A — Live INTERP #21B (CB-64 vs Always-4) Telemetry & Micro-Closure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class M4TelemetryRow:
    """One per-ply telemetry record from ``INTERP #21B`` ``per_ply_telemetry.jsonl``."""

    pair_idx: int
    round_str: str
    ply: int
    side_to_move: str
    arm: M4ArmId
    triggered: bool
    v_swing: float | None
    nodes_used: int
    fast_move_uci: str | None
    move_uci: str
    move_changed: bool | None
    mcts_nn_evals: int
    total_nn_evals: int
    elapsed_ms: float


@dataclass(frozen=True)
class M4ParsedGame:
    """Strict-FIDE parsed game from ``INTERP #21B`` (``CB-64 vs Always-4``)."""

    game_id: str
    pair_idx: int
    round_str: str
    opening_fen4: str
    opening_full_fen: str
    cb64_color: Literal["white", "black"]
    cb64_score: float
    result: str
    termination: str
    plies: int
    moves_uci: tuple[str, ...]
    pre_move_fen4: tuple[str, ...]
    pre_move_full_fen: tuple[str, ...]
    post_move_fen4: tuple[str, ...]
    post_move_full_fen: tuple[str, ...]
    post_move_terminal_eval_white: tuple[float | None, ...]
    mover_arm: tuple[M4ArmId, ...]
    mover_is_white: tuple[bool, ...]
    phase_trajectory: tuple[str, ...]


@dataclass(frozen=True)
class M4PlyMicroRecord:
    """Merged live telemetry + LoopChess-1M + Stockfish 17.1 ``d=10`` ply record."""

    game_id: str
    pair_idx: int
    ply_idx: int
    arm: M4ArmId
    mover_is_white: bool
    phase: str
    pre_fen4: str
    v_before_mover_cp: float
    is_contested: bool
    wdl_swing: float
    entropy_r8: float
    cb_triggered: bool
    live_triggered: bool
    live_v_swing: float | None
    m_raw_uci: str
    m_played_uci: str
    move_overridden: bool
    cp_loss_raw: float
    cp_loss_played: float
    cp_saved: float
    total_nn_evals: int
    elapsed_ms: float


@dataclass(frozen=True)
class CircuitBreakerMatchSpec:
    """Canonical audited summary for one match in the 4-match ``1,400g`` CB frontier."""

    match_id: str
    label: str
    arm1_name: str
    arm2_name: str
    n_games: int
    n_pairs: int
    wins_p1: int
    draws: int
    losses_p1: int
    score_p1: float
    score_rate_p1: float
    elo_delta: float
    elo_ci_low: float
    elo_ci_high: float
    elo_se: float
    pair_perm_p_one: float
    pair_perm_p_two: float
    arm1_gflops_per_move: float
    arm2_gflops_per_move: float
    arm1_nn_evals_per_move: float
    arm2_nn_evals_per_move: float
    mean_plies_per_player: float


def parse_m4_pgn_and_telemetry(
    pgn_path: Path | str,
    telemetry_jsonl_path: Path | str,
    *,
    max_openings: int | None = None,
    tau_30: float = TAU_30_PREREG,
    max_plies: int = 400,
) -> tuple[list[M4ParsedGame], dict[tuple[int, str, int], M4TelemetryRow], dict[str, Any]]:
    """Replay ``INTERP #21B`` PGN under strict FIDE rules and align 1-to-1 with telemetry.

    Enforces zero ``claim_draw`` shortcuts, exact ``move_uci`` alignment across all
    plies, and exact ``|V_8 - V_1| >= tau_30`` threshold fidelity on every ``CB-64`` ply.
    """
    pgn_file = Path(pgn_path)
    tel_file = Path(telemetry_jsonl_path)

    tel_by_key: dict[tuple[int, str, int], M4TelemetryRow] = {}
    with tel_file.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            player_id = str(raw["player_id"])
            arm: M4ArmId = "cb64" if "cb_mcts64" in player_id or "arm_c" in player_id else "always4"
            row = M4TelemetryRow(
                pair_idx=int(raw["pair_idx"]),
                round_str=str(raw["round"]),
                ply=int(raw["ply"]),
                side_to_move=str(raw["side_to_move"]),
                arm=arm,
                triggered=bool(raw["triggered"]),
                v_swing=float(raw["v_swing"]) if raw.get("v_swing") is not None else None,
                nodes_used=int(raw["nodes_used"]),
                fast_move_uci=(
                    str(raw["fast_move_uci"]) if raw.get("fast_move_uci") is not None else None
                ),
                move_uci=str(raw["move_uci"]),
                move_changed=(
                    bool(raw["move_changed"]) if raw.get("move_changed") is not None else None
                ),
                mcts_nn_evals=int(raw["mcts_nn_evals"]),
                total_nn_evals=int(raw["total_nn_evals"]),
                elapsed_ms=float(raw["elapsed_ms"]),
            )
            key = (row.pair_idx, row.round_str, row.ply)
            if key in tel_by_key:
                raise ValueError(f"Duplicate telemetry key: {key}")
            tel_by_key[key] = row

    games: list[M4ParsedGame] = []
    aligned_rows: dict[tuple[int, str, int], M4TelemetryRow] = {}

    join_mismatches = 0
    threshold_mismatches = 0
    illegal_moves = 0
    phase_telemetry: dict[str, dict[str, int]] = {
        ph: {"cb64_moves": 0, "cb64_triggered": 0, "cb64_overridden": 0, "always4_moves": 0}
        for ph in PHASES
    }
    cb_v_swings: list[float] = []
    cb_nn_evals: list[int] = []
    a4_nn_evals: list[int] = []

    with pgn_file.open(encoding="utf-8") as fh:
        game_idx = 0
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            pair_idx = int(game.headers.get("PairIndex", game_idx // 2))
            if max_openings is not None and pair_idx >= int(max_openings):
                game_idx += 1
                continue

            rnd = str(game.headers.get("Round", f"{pair_idx + 1}.{(game_idx % 2) + 1}"))
            white_hdr = str(game.headers.get("White", ""))
            black_hdr = str(game.headers.get("Black", ""))
            if "CB-MCTS64" in white_hdr or "ArmC" in white_hdr:
                cb64_color: Literal["white", "black"] = "white"
            elif "CB-MCTS64" in black_hdr or "ArmC" in black_hdr:
                cb64_color = "black"
            else:
                raise ValueError(
                    f"Cannot identify CB-64 side in headers: {white_hdr} / {black_hdr}"
                )

            result = str(game.headers.get("Result", "*"))
            cb64_score = score_from_result(result, cb64_color)
            fen_hdr = game.headers.get("FEN")
            board = chess.Board(fen_hdr) if fen_hdr else chess.Board()
            opening_full_fen = board.fen()
            opening_fen4 = canonical_fen4(opening_full_fen)

            moves_uci: list[str] = []
            pre_fen4: list[str] = []
            pre_full: list[str] = []
            post_fen4: list[str] = []
            post_full: list[str] = []
            post_term: list[float | None] = []
            mover_arm: list[M4ArmId] = []
            mover_is_white: list[bool] = []
            phases: list[str] = []

            for ply_1, move in enumerate(game.mainline_moves(), start=1):
                if move not in board.legal_moves:
                    illegal_moves += 1
                    raise ValueError(f"Illegal move {move.uci()} at pair={pair_idx} ply={ply_1}")
                cur_white = board.turn == chess.WHITE
                arm: M4ArmId = (
                    "cb64"
                    if (cur_white and cb64_color == "white")
                    or ((not cur_white) and cb64_color == "black")
                    else "always4"
                )
                ph = classify_board_phase(board)
                pre_f = board.fen()
                pre_f4 = canonical_fen4(pre_f)

                key = (pair_idx, rnd, ply_1)
                trow = tel_by_key.get(key)
                if trow is None or trow.move_uci != move.uci() or trow.arm != arm:
                    join_mismatches += 1
                else:
                    aligned_rows[key] = trow
                    if arm == "cb64":
                        phase_telemetry[ph]["cb64_moves"] += 1
                        if trow.triggered:
                            phase_telemetry[ph]["cb64_triggered"] += 1
                        if trow.move_changed:
                            phase_telemetry[ph]["cb64_overridden"] += 1
                        if trow.v_swing is not None:
                            cb_v_swings.append(trow.v_swing)
                            expected_trig = trow.v_swing >= tau_30
                            if expected_trig != trow.triggered:
                                threshold_mismatches += 1
                        cb_nn_evals.append(trow.total_nn_evals)
                    else:
                        phase_telemetry[ph]["always4_moves"] += 1
                        a4_nn_evals.append(trow.total_nn_evals)

                board.push(move)
                p_f = board.fen()
                p_f4 = canonical_fen4(p_f)
                t_eval: float | None = None
                if board.is_checkmate():
                    t_eval = -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
                elif board.is_stalemate() or board.is_insufficient_material():
                    t_eval = 0.0

                moves_uci.append(move.uci())
                pre_fen4.append(pre_f4)
                pre_full.append(pre_f)
                post_fen4.append(p_f4)
                post_full.append(p_f)
                post_term.append(t_eval)
                mover_arm.append(arm)
                mover_is_white.append(cur_white)
                phases.append(ph)

            term = classify_strict_fide_termination(board, len(moves_uci), max_plies=max_plies)
            games.append(
                M4ParsedGame(
                    game_id=f"m4_p{pair_idx:03d}_{rnd}",
                    pair_idx=pair_idx,
                    round_str=rnd,
                    opening_fen4=opening_fen4,
                    opening_full_fen=opening_full_fen,
                    cb64_color=cb64_color,
                    cb64_score=cb64_score,
                    result=result,
                    termination=term,
                    plies=len(moves_uci),
                    moves_uci=tuple(moves_uci),
                    pre_move_fen4=tuple(pre_fen4),
                    pre_move_full_fen=tuple(pre_full),
                    post_move_fen4=tuple(post_fen4),
                    post_move_full_fen=tuple(post_full),
                    post_move_terminal_eval_white=tuple(post_term),
                    mover_arm=tuple(mover_arm),
                    mover_is_white=tuple(mover_is_white),
                    phase_trajectory=tuple(phases),
                )
            )
            game_idx += 1

    phase_summary: dict[str, Any] = {}
    for ph in PHASES:
        d = phase_telemetry[ph]
        cb_m = d["cb64_moves"]
        cb_t = d["cb64_triggered"]
        cb_o = d["cb64_overridden"]
        phase_summary[ph] = {
            "cb64_moves": cb_m,
            "cb64_triggered": cb_t,
            "cb64_trigger_rate": float(cb_t / cb_m) if cb_m > 0 else 0.0,
            "cb64_override_rate_when_triggered": float(cb_o / cb_t) if cb_t > 0 else 0.0,
            "always4_moves": d["always4_moves"],
        }

    total_cb_moves = sum(d["cb64_moves"] for d in phase_telemetry.values())
    total_cb_trig = sum(d["cb64_triggered"] for d in phase_telemetry.values())
    total_cb_over = sum(d["cb64_overridden"] for d in phase_telemetry.values())
    total_a4_moves = sum(d["always4_moves"] for d in phase_telemetry.values())

    telemetry_audit = {
        "n_games_parsed": len(games),
        "n_openings_parsed": len({g.pair_idx for g in games}),
        "total_plies_parsed": sum(g.plies for g in games),
        "aligned_telemetry_rows": len(aligned_rows),
        "join_mismatches": join_mismatches,
        "illegal_moves": illegal_moves,
        "tau_30_prereg": float(tau_30),
        "trigger_threshold_mismatches": threshold_mismatches,
        "cb64_total_moves": total_cb_moves,
        "cb64_triggered_moves": total_cb_trig,
        "cb64_empirical_trigger_rate": (
            float(total_cb_trig / total_cb_moves) if total_cb_moves > 0 else 0.0
        ),
        "cb64_override_rate_when_triggered": (
            float(total_cb_over / total_cb_trig) if total_cb_trig > 0 else 0.0
        ),
        "cb64_mean_nn_evals_per_move": (float(np.mean(cb_nn_evals)) if cb_nn_evals else 0.0),
        "cb64_mean_v_swing": float(np.mean(cb_v_swings)) if cb_v_swings else 0.0,
        "cb64_median_v_swing": float(np.median(cb_v_swings)) if cb_v_swings else 0.0,
        "always4_total_moves": total_a4_moves,
        "always4_mean_nn_evals_per_move": (float(np.mean(a4_nn_evals)) if a4_nn_evals else 0.0),
        "by_phase": phase_summary,
    }
    return games, aligned_rows, telemetry_audit


def collect_m4_unique_pre_fens(games: Sequence[M4ParsedGame]) -> dict[str, str]:
    """Collect unique pre-move ``(fen4 -> full_fen)`` across ``INTERP #21B`` games."""
    out: dict[str, str] = {}
    for g in games:
        for f4, ff in zip(g.pre_move_fen4, g.pre_move_full_fen, strict=True):
            if f4 not in out:
                out[f4] = ff
    return out


def collect_m4_unique_sf_fens(
    games: Sequence[M4ParsedGame],
    loop1m_map: Mapping[str, Loop1MInferenceRow],
) -> dict[str, str]:
    """Collect all unique non-terminal FEN4s needed for ``M4`` SF 17.1 ``d=10`` scoring.

    Includes pre-move FEN4s, played post-move FEN4s, AND counterfactual ``post_raw``
    FEN4s produced by pushing ``LoopChess-1M``'s greedy ``m_raw`` move!
    """
    out: dict[str, str] = {}
    for g in games:
        for idx in range(g.plies):
            pre_f4 = g.pre_move_fen4[idx]
            pre_ff = g.pre_move_full_fen[idx]
            if pre_f4 not in out:
                out[pre_f4] = pre_ff

            if g.post_move_terminal_eval_white[idx] is None:
                post_f4 = g.post_move_fen4[idx]
                if post_f4 not in out:
                    out[post_f4] = g.post_move_full_fen[idx]

            lrow = loop1m_map.get(pre_f4)
            if (
                lrow is not None
                and lrow.post_raw_terminal_eval_white is None
                and lrow.post_raw_fen4 not in out
            ):
                bd = chess.Board(pre_ff)
                bd.push(chess.Move.from_uci(lrow.m_raw_uci))
                out[lrow.post_raw_fen4] = bd.fen()
    return out


def build_m4_micro_records(
    games: Sequence[M4ParsedGame],
    aligned_telemetry: Mapping[tuple[int, str, int], M4TelemetryRow],
    loop1m_map: Mapping[str, Loop1MInferenceRow],
    eval_white_by_fen4: Mapping[str, float],
    *,
    tau_30: float = TAU_30_PREREG,
    contested_cap_cp: float = CONTESTED_EVAL_CAP,
) -> tuple[list[M4PlyMicroRecord], dict[str, Any]]:
    """Build per-ply micro records for ``INTERP #21B`` and verify live fidelity."""
    records: list[M4PlyMicroRecord] = []
    missing_loop1m = 0
    missing_sf = 0
    cb_total_checked = 0
    cb_trigger_agreements = 0
    cb_fast_move_agreements = 0
    cb_v_swing_abs_diffs: list[float] = []

    for g in games:
        for idx in range(g.plies):
            pre_f4 = g.pre_move_fen4[idx]
            lrow = loop1m_map.get(pre_f4)
            if lrow is None:
                missing_loop1m += 1
                continue
            v_before_w = eval_white_by_fen4.get(pre_f4)
            if v_before_w is None:
                missing_sf += 1
                continue

            if g.post_move_terminal_eval_white[idx] is not None:
                v_played_w = float(g.post_move_terminal_eval_white[idx])
            else:
                v_p = eval_white_by_fen4.get(g.post_move_fen4[idx])
                if v_p is None:
                    missing_sf += 1
                    continue
                v_played_w = float(v_p)

            if lrow.post_raw_terminal_eval_white is not None:
                v_raw_w = float(lrow.post_raw_terminal_eval_white)
            else:
                v_r = eval_white_by_fen4.get(lrow.post_raw_fen4)
                if v_r is None:
                    missing_sf += 1
                    continue
                v_raw_w = float(v_r)

            arm = g.mover_arm[idx]
            is_white = g.mover_is_white[idx]
            sign = 1.0 if is_white else -1.0
            v_before_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_before_w)))
            v_raw_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_raw_w)))
            v_played_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_played_w)))

            cp_loss_raw = max(0.0, v_before_m - v_raw_m)
            cp_loss_played = max(0.0, v_before_m - v_played_m)
            cb_trig = bool(lrow.wdl_swing >= tau_30)

            trow = aligned_telemetry.get((g.pair_idx, g.round_str, idx + 1))
            live_trig = bool(trow.triggered) if trow is not None else cb_trig
            live_vs = trow.v_swing if trow is not None else None
            tot_evals = trow.total_nn_evals if trow is not None else 0
            el_ms = trow.elapsed_ms if trow is not None else 0.0

            if arm == "cb64" and trow is not None:
                cb_total_checked += 1
                if live_trig == cb_trig:
                    cb_trigger_agreements += 1
                if trow.fast_move_uci == lrow.m_raw_uci:
                    cb_fast_move_agreements += 1
                if live_vs is not None:
                    cb_v_swing_abs_diffs.append(abs(live_vs - lrow.wdl_swing))

            # On CB-64 arm use live_trig / live_v_swing when available; on Always-4
            # use exact offline Loop1M R=8 wdl_swing >= tau_30!
            effective_trig = live_trig if (arm == "cb64" and trow is not None) else cb_trig
            effective_swing = (
                float(live_vs) if (arm == "cb64" and live_vs is not None) else float(lrow.wdl_swing)
            )

            records.append(
                M4PlyMicroRecord(
                    game_id=g.game_id,
                    pair_idx=g.pair_idx,
                    ply_idx=idx + 1,
                    arm=arm,
                    mover_is_white=is_white,
                    phase=g.phase_trajectory[idx],
                    pre_fen4=pre_f4,
                    v_before_mover_cp=v_before_m,
                    is_contested=abs(v_before_m) <= contested_cap_cp,
                    wdl_swing=effective_swing,
                    entropy_r8=float(lrow.entropy_r8),
                    cb_triggered=effective_trig,
                    live_triggered=live_trig,
                    live_v_swing=live_vs,
                    m_raw_uci=lrow.m_raw_uci,
                    m_played_uci=g.moves_uci[idx],
                    move_overridden=(g.moves_uci[idx] != lrow.m_raw_uci),
                    cp_loss_raw=cp_loss_raw,
                    cp_loss_played=cp_loss_played,
                    cp_saved=float(cp_loss_raw - cp_loss_played),
                    total_nn_evals=tot_evals,
                    elapsed_ms=el_ms,
                )
            )

    fidelity = {
        "total_records_built": len(records),
        "total_contested_records": sum(1 for r in records if r.is_contested),
        "missing_loop1m_fens": missing_loop1m,
        "missing_sf_fens": missing_sf,
        "cb64_checked_plies": cb_total_checked,
        "cb64_fen4_trigger_agreement_rate": (
            float(cb_trigger_agreements / cb_total_checked) if cb_total_checked > 0 else 0.0
        ),
        "cb64_fen4_fast_move_agreement_rate": (
            float(cb_fast_move_agreements / cb_total_checked) if cb_total_checked > 0 else 0.0
        ),
        "cb64_mean_abs_v_swing_diff_fen4": (
            float(np.mean(cb_v_swing_abs_diffs)) if cb_v_swing_abs_diffs else 0.0
        ),
        "cb64_max_abs_v_swing_diff_fen4": (
            float(np.max(cb_v_swing_abs_diffs)) if cb_v_swing_abs_diffs else 0.0
        ),
    }
    return records, fidelity


def _m4_rescue_block(
    rows: Sequence[M4PlyMicroRecord],
    *,
    threshold_cp: float,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    """Compute exact gross rescue ``q_gross``, harm ``h_intro``, net ``q_net``, & CP gain."""
    n = len(rows)
    if n == 0:
        return {
            "n_plies": 0,
            "n_raw_blunders": 0,
            "n_played_blunders": 0,
            "n_rescued": 0,
            "n_introduced": 0,
            "b_raw_subset": 0.0,
            "b_played_subset": 0.0,
            "q_gross": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "h_intro": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "q_net": {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "cp_saved_all": {
                "mean_cp_raw": 0.0,
                "mean_cp_played": 0.0,
                "diff": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "p_one": 1.0,
                "p_two": 1.0,
            },
            "cp_saved_on_blunders": {
                "mean_cp_raw": 0.0,
                "mean_cp_played": 0.0,
                "diff": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "p_one": 1.0,
                "p_two": 1.0,
            },
        }

    cp_raw = np.array([r.cp_loss_raw for r in rows], dtype=np.float64)
    cp_play = np.array([r.cp_loss_played for r in rows], dtype=np.float64)
    thr = float(threshold_cp)
    raw_bl = cp_raw >= thr
    play_bl = cp_play >= thr

    n_raw_bl = int(np.sum(raw_bl))
    n_play_bl = int(np.sum(play_bl))
    n_raw_safe = n - n_raw_bl
    n_rescued = int(np.sum(raw_bl & ~play_bl))
    n_intro = int(np.sum(~raw_bl & play_bl))

    q_gross = bootstrap_proportion_ci(n_rescued, n_raw_bl, n_boot=n_boot, seed=seed)
    h_intro = bootstrap_proportion_ci(n_intro, n_raw_safe, n_boot=n_boot, seed=seed + 1)

    if n_raw_bl > 0:
        q_net_pt = float((n_raw_bl - n_play_bl) / float(n_raw_bl))
        rng = np.random.default_rng(seed + 2)
        rb_f = raw_bl.astype(np.float64)
        pb_f = play_bl.astype(np.float64)
        idx = rng.integers(0, n, size=(n_boot, n))
        rb_b = np.sum(rb_f[idx], axis=1)
        pb_b = np.sum(pb_f[idx], axis=1)
        net_samples = np.where(rb_b > 0.0, (rb_b - pb_b) / np.maximum(rb_b, 1.0), 0.0)
        lo, hi = np.percentile(net_samples, [2.5, 97.5])
        q_net = {"rate": q_net_pt, "ci_low": float(lo), "ci_high": float(hi)}
    else:
        q_net = {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    boot_all = bootstrap_diff_ci(cp_raw, cp_play, n_boot=n_boot, seed=seed + 3, paired=True)
    perm_all = paired_permutation_diff_pvalue(cp_play, cp_raw, n_permutations=n_perm, seed=seed + 4)
    cp_saved_all = {
        "mean_cp_raw": float(np.mean(cp_raw)),
        "mean_cp_played": float(np.mean(cp_play)),
        "diff": float(boot_all["diff"]),
        "ci_low": float(boot_all["ci_low"]),
        "ci_high": float(boot_all["ci_high"]),
        "p_one": float(perm_all["p_one_sided_less"]),
        "p_two": float(perm_all["p_two_sided"]),
    }

    if n_raw_bl > 0:
        bl_raw = cp_raw[raw_bl]
        bl_play = cp_play[raw_bl]
        boot_bl = bootstrap_diff_ci(bl_raw, bl_play, n_boot=n_boot, seed=seed + 5, paired=True)
        perm_bl = paired_permutation_diff_pvalue(
            bl_play, bl_raw, n_permutations=n_perm, seed=seed + 6
        )
        cp_saved_bl = {
            "mean_cp_raw": float(np.mean(bl_raw)),
            "mean_cp_played": float(np.mean(bl_play)),
            "diff": float(boot_bl["diff"]),
            "ci_low": float(boot_bl["ci_low"]),
            "ci_high": float(boot_bl["ci_high"]),
            "p_one": float(perm_bl["p_one_sided_less"]),
            "p_two": float(perm_bl["p_two_sided"]),
        }
    else:
        cp_saved_bl = {
            "mean_cp_raw": 0.0,
            "mean_cp_played": 0.0,
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_one": 1.0,
            "p_two": 1.0,
        }

    return {
        "n_plies": n,
        "n_raw_blunders": n_raw_bl,
        "n_played_blunders": n_play_bl,
        "n_rescued": n_rescued,
        "n_introduced": n_intro,
        "b_raw_subset": float(n_raw_bl / n),
        "b_played_subset": float(n_play_bl / n),
        "q_gross": q_gross,
        "h_intro": h_intro,
        "q_net": q_net,
        "cp_saved_all": cp_saved_all,
        "cp_saved_on_blunders": cp_saved_bl,
    }


def _bootstrap_r_star_ratio(
    a4_rows: Sequence[M4PlyMicroRecord],
    cb64_trig_rows: Sequence[M4PlyMicroRecord],
    *,
    threshold_cp: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap ``r*_live = q_4_live / q_64_live`` (both gross and net)."""
    thr = float(threshold_cp)
    a4_raw = np.array([r.cp_loss_raw >= thr for r in a4_rows], dtype=np.bool_)
    a4_play = np.array([r.cp_loss_played >= thr for r in a4_rows], dtype=np.bool_)
    c64_raw = np.array([r.cp_loss_raw >= thr for r in cb64_trig_rows], dtype=np.bool_)
    c64_play = np.array([r.cp_loss_played >= thr for r in cb64_trig_rows], dtype=np.bool_)

    n_a4_bl = int(np.sum(a4_raw))
    n_c64_bl = int(np.sum(c64_raw))
    if n_a4_bl == 0 or n_c64_bl == 0:
        return {
            "r_star_gross": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
            "r_star_net": {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0},
        }

    q4_g = float(np.sum(a4_raw & ~a4_play) / n_a4_bl)
    q64_g = float(np.sum(c64_raw & ~c64_play) / n_c64_bl)
    q4_n = float((n_a4_bl - int(np.sum(a4_play))) / n_a4_bl)
    q64_n = float((n_c64_bl - int(np.sum(c64_play))) / n_c64_bl)

    r_g_pt = float(q4_g / q64_g) if q64_g > 1e-9 else 0.0
    r_n_pt = float(q4_n / q64_n) if q64_n > 1e-9 else 0.0

    rng = np.random.default_rng(seed)
    idx_a4 = rng.integers(0, a4_raw.size, size=(n_boot, a4_raw.size))
    idx_c64 = rng.integers(0, c64_raw.size, size=(n_boot, c64_raw.size))

    a4_r_b = np.sum(a4_raw[idx_a4], axis=1)
    a4_p_b = np.sum(a4_play[idx_a4], axis=1)
    a4_res_b = np.sum((a4_raw & ~a4_play)[idx_a4], axis=1)

    c64_r_b = np.sum(c64_raw[idx_c64], axis=1)
    c64_p_b = np.sum(c64_play[idx_c64], axis=1)
    c64_res_b = np.sum((c64_raw & ~c64_play)[idx_c64], axis=1)

    q4_g_b = np.where(a4_r_b > 0, a4_res_b / np.maximum(a4_r_b, 1), 0.0)
    q64_g_b = np.where(c64_r_b > 0, c64_res_b / np.maximum(c64_r_b, 1), 0.0)
    valid_g = q64_g_b > 1e-6
    rg_samples = q4_g_b[valid_g] / q64_g_b[valid_g] if np.any(valid_g) else np.array([0.0])

    q4_n_b = np.where(a4_r_b > 0, (a4_r_b - a4_p_b) / np.maximum(a4_r_b, 1), 0.0)
    q64_n_b = np.where(c64_r_b > 0, (c64_r_b - c64_p_b) / np.maximum(c64_r_b, 1), 0.0)
    valid_n = q64_n_b > 0.05
    rn_samples = q4_n_b[valid_n] / q64_n_b[valid_n] if np.any(valid_n) else np.array([0.0])

    g_lo, g_hi = np.percentile(rg_samples, [2.5, 97.5])
    n_lo, n_hi = np.percentile(rn_samples, [2.5, 97.5])
    return {
        "r_star_gross": {"point": r_g_pt, "ci_low": float(g_lo), "ci_high": float(g_hi)},
        "r_star_net": {"point": r_n_pt, "ci_low": float(n_lo), "ci_high": float(n_hi)},
    }


def _competing_risks_pair_score(
    lambda_1: float, lambda_2: float, plies_per_player: float
) -> dict[str, float]:
    """Exact competing-risks analytical score & draw rate for a match of two blunder hazards."""
    l1 = max(1e-9, float(lambda_1))
    l2 = max(1e-9, float(lambda_2))
    lam_sum = l1 + l2
    p_draw = math.exp(-lam_sum * float(plies_per_player))
    p_dec = 1.0 - p_draw
    p_win1 = p_dec * (l2 / lam_sum)
    score1 = p_win1 + 0.5 * p_draw
    return {
        "lambda_arm1": l1,
        "lambda_arm2": l2,
        "predicted_score": float(score1),
        "predicted_elo": logistic_elo_from_score(score1),
        "predicted_draw_rate": float(p_draw),
    }


def compute_m4_live_micro_closure(
    records: Sequence[M4PlyMicroRecord],
    *,
    observed_m4_score: float = 0.5175,
    observed_m4_elo: float = 12.17,
    observed_m4_elo_se: float = 20.44,
    observed_m4_draw_rate: float = 0.285,
    mean_plies_per_player: float = 45.83,
    interp21_counterfactual_q4: Mapping[str, Mapping[str, float]] | None = None,
    thresholds_cp: Sequence[float] = BLUNDER_THRESHOLDS_CP,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure live ``b_live``, ``r_live``, ``q_4_live``, ``q_64_live``, and ``r*_live`` on M4.

    Directly tests whether empirical live ``Always-MCTS-4`` rescue ``q_4_live`` agrees
    with ``INTERP #21``'s counterfactual ``q_4`` estimates across ``150 / 200 / 300 cp``.
    """
    if not records:
        raise ValueError("M4 micro records must be non-empty")

    contested = [r for r in records if r.is_contested]
    n_all = len(records)
    n_con = len(contested)

    a4_all = [r for r in contested if r.arm == "always4"]
    a4_trig = [r for r in a4_all if r.cb_triggered]
    a4_nontrig = [r for r in a4_all if not r.cb_triggered]
    cb64_all = [r for r in contested if r.arm == "cb64"]
    cb64_trig = [r for r in cb64_all if r.cb_triggered]
    cb64_nontrig = [r for r in cb64_all if not r.cb_triggered]

    by_threshold: dict[str, Any] = {}
    for t_idx, thr_val in enumerate(thresholds_cp):
        thr = float(thr_val)
        t_key = f"cp_{int(thr)}"
        base_seed = seed + t_idx * 1000

        raw_bl_flags = np.array(
            [1 if r.cp_loss_raw >= thr else 0 for r in contested], dtype=np.int64
        )
        trig_flags = np.array([1 if r.cb_triggered else 0 for r in contested], dtype=np.int64)
        swings = np.array([r.wdl_swing for r in contested], dtype=np.float64)
        entropies = np.array([r.entropy_r8 for r in contested], dtype=np.float64)

        n_bl = int(np.sum(raw_bl_flags))
        n_tr = int(np.sum(trig_flags))
        a_tb = int(np.sum((trig_flags == 1) & (raw_bl_flags == 1)))
        b_tnb = int(np.sum((trig_flags == 1) & (raw_bl_flags == 0)))
        c_ntb = int(np.sum((trig_flags == 0) & (raw_bl_flags == 1)))
        d_ntnb = int(np.sum((trig_flags == 0) & (raw_bl_flags == 0)))

        b_live_con = bootstrap_proportion_ci(n_bl, n_con, n_boot=n_boot, seed=base_seed + 1)
        b_live_per_ply = bootstrap_proportion_ci(n_bl, n_all, n_boot=n_boot, seed=base_seed + 2)
        p_trig_con = bootstrap_proportion_ci(n_tr, n_con, n_boot=n_boot, seed=base_seed + 3)
        r_live = bootstrap_proportion_ci(a_tb, n_bl, n_boot=n_boot, seed=base_seed + 4)

        rate_trig = float(a_tb / (a_tb + b_tnb)) if (a_tb + b_tnb) > 0 else 0.0
        rate_nontrig = float(c_ntb / (c_ntb + d_ntnb)) if (c_ntb + d_ntnb) > 0 else 0.0
        lift_ratio = float(rate_trig / rate_nontrig) if rate_nontrig > 1e-12 else 0.0
        lift_vs_rand = float(r_live["rate"] / p_trig_con["rate"]) if p_trig_con["rate"] > 0 else 0.0

        fisher_p_two = exact_fisher_two_sided(a_tb, b_tnb, c_ntb, d_ntnb)
        fisher_p_one = _one_sided_from_two(fisher_p_two, rate_trig >= rate_nontrig)

        # Bootstrap lift CI
        rng_l = np.random.default_rng(base_seed + 5)
        idx_l = rng_l.integers(0, n_con, size=(n_boot, n_con))
        tr_b = trig_flags[idx_l]
        bl_b = raw_bl_flags[idx_l]
        tr_n_b = np.sum(tr_b == 1, axis=1)
        nt_n_b = np.sum(tr_b == 0, axis=1)
        rt_b = np.sum((tr_b == 1) & (bl_b == 1), axis=1) / np.maximum(tr_n_b, 1)
        rnt_b = np.sum((tr_b == 0) & (bl_b == 1), axis=1) / np.maximum(nt_n_b, 1)
        valid_l = rnt_b > 1e-9
        lift_samples = rt_b[valid_l] / rnt_b[valid_l] if np.any(valid_l) else np.array([lift_ratio])
        lift_lo, lift_hi = np.percentile(lift_samples, [2.5, 97.5])

        auroc_wdl_pt = _auroc_point(swings, raw_bl_flags)
        auroc_wdl_ci = bootstrap_auroc_ci(
            swings, raw_bl_flags, n_bootstrap=n_boot, seed=base_seed + 6
        )
        auroc_ent_pt = _auroc_point(entropies, raw_bl_flags)
        auroc_ent_ci = bootstrap_auroc_ci(
            entropies, raw_bl_flags, n_bootstrap=n_boot, seed=base_seed + 7
        )

        # Direct live rescue blocks
        q4_all_blk = _m4_rescue_block(
            a4_all, threshold_cp=thr, n_boot=n_boot, n_perm=n_perm, seed=base_seed + 100
        )
        q4_trig_blk = _m4_rescue_block(
            a4_trig, threshold_cp=thr, n_boot=n_boot, n_perm=n_perm, seed=base_seed + 200
        )
        q4_nt_blk = _m4_rescue_block(
            a4_nontrig, threshold_cp=thr, n_boot=n_boot, n_perm=n_perm, seed=base_seed + 300
        )
        q64_trig_blk = _m4_rescue_block(
            cb64_trig, threshold_cp=thr, n_boot=n_boot, n_perm=n_perm, seed=base_seed + 400
        )
        cb64_nt_blk = _m4_rescue_block(
            cb64_nontrig, threshold_cp=thr, n_boot=n_boot, n_perm=n_perm, seed=base_seed + 500
        )

        # Critical recall r*_live = q_4_live / q_64_live
        r_star_live = _bootstrap_r_star_ratio(
            a4_all, cb64_trig, threshold_cp=thr, n_boot=n_boot, seed=base_seed + 600
        )

        # Fisher tests: q_64_live vs q_4_live, and Always-4 triggered vs non-triggered asymmetry
        def _fisher_pair(blk_a: Mapping[str, Any], blk_b: Mapping[str, Any]) -> dict[str, Any]:
            ra, na = int(blk_a["n_rescued"]), int(blk_a["n_raw_blunders"])
            rb, nb = int(blk_b["n_rescued"]), int(blk_b["n_raw_blunders"])
            p_two = exact_fisher_two_sided(ra, max(0, na - ra), rb, max(0, nb - rb))
            qa = float(blk_a["q_gross"]["rate"])
            qb = float(blk_b["q_gross"]["rate"])
            p_one = _one_sided_from_two(p_two, qa >= qb)
            return {
                "q_gross_a": qa,
                "q_gross_b": qb,
                "q_gross_diff": float(qa - qb),
                "q_net_a": float(blk_a["q_net"]["rate"]),
                "q_net_b": float(blk_b["q_net"]["rate"]),
                "q_net_diff": float(blk_a["q_net"]["rate"] - blk_b["q_net"]["rate"]),
                "n_blunders_a": na,
                "n_blunders_b": nb,
                "fisher_p_one": p_one,
                "fisher_p_two": p_two,
            }

        q64_vs_q4 = _fisher_pair(q64_trig_blk, q4_all_blk)
        a4_asymmetry = _fisher_pair(q4_trig_blk, q4_nt_blk)

        # Non-triggered positional drift on Always-4 non-blunder plies
        a4_nt_nonbl = [r for r in a4_nontrig if r.cp_loss_raw < thr]
        if a4_nt_nonbl:
            nt_r = np.array([r.cp_loss_raw for r in a4_nt_nonbl], dtype=np.float64)
            nt_p = np.array([r.cp_loss_played for r in a4_nt_nonbl], dtype=np.float64)
            b_nt = bootstrap_diff_ci(nt_r, nt_p, n_boot=n_boot, seed=base_seed + 700, paired=True)
            p_nt = paired_permutation_diff_pvalue(
                nt_p, nt_r, n_permutations=n_perm, seed=base_seed + 701
            )
            a4_nt_drift = {
                "n_plies": len(a4_nt_nonbl),
                "mean_cp_loss_raw": float(np.mean(nt_r)),
                "mean_cp_loss_played_mcts4": float(np.mean(nt_p)),
                "mean_cp_saved_per_ply": float(b_nt["diff"]),
                "ci95_low": float(b_nt["ci_low"]),
                "ci95_high": float(b_nt["ci_high"]),
                "p_one": float(p_nt["p_one_sided_less"]),
                "p_two": float(p_nt["p_two_sided"]),
            }
        else:
            a4_nt_drift = {
                "n_plies": 0,
                "mean_cp_loss_raw": 0.0,
                "mean_cp_loss_played_mcts4": 0.0,
                "mean_cp_saved_per_ply": 0.0,
                "ci95_low": 0.0,
                "ci95_high": 0.0,
                "p_one": 1.0,
                "p_two": 1.0,
            }

        # Live-parameter zero-fit competing-risks self-consistency on M4
        b_ply = float(b_live_per_ply["rate"])
        r_pt = float(r_live["rate"])
        lam_cb64_net = b_ply * (1.0 - r_pt * float(q64_trig_blk["q_net"]["rate"]))
        lam_a4_net = b_ply * (1.0 - float(q4_all_blk["q_net"]["rate"]))
        pred_live_net = _competing_risks_pair_score(lam_cb64_net, lam_a4_net, mean_plies_per_player)
        elo_res_net = float(observed_m4_elo - pred_live_net["predicted_elo"])
        z_net = float(elo_res_net / observed_m4_elo_se) if observed_m4_elo_se > 0 else 0.0

        lam_cb64_gross = b_ply * (1.0 - r_pt * float(q64_trig_blk["q_gross"]["rate"]))
        lam_a4_gross = b_ply * (1.0 - float(q4_all_blk["q_gross"]["rate"]))
        pred_live_gross = _competing_risks_pair_score(
            lam_cb64_gross, lam_a4_gross, mean_plies_per_player
        )
        elo_res_gross = float(observed_m4_elo - pred_live_gross["predicted_elo"])
        z_gross = float(elo_res_gross / observed_m4_elo_se) if observed_m4_elo_se > 0 else 0.0

        # Direct comparison vs INTERP #21 counterfactual q_4
        cf_cmp: dict[str, Any] | None = None
        if interp21_counterfactual_q4 and t_key in interp21_counterfactual_q4:
            cf = interp21_counterfactual_q4[t_key]
            cf_q4_net = float(cf["q_4_net"])
            cf_q4_gross = float(cf["q_4_gross"])
            cf_r_star_net = float(cf["r_star_net"])
            q4_net_ci = q4_all_blk["q_net"]
            q4_gross_ci = q4_all_blk["q_gross"]
            cf_cmp = {
                "interp21_counterfactual_q4_net": cf_q4_net,
                "live_m4_q4_net": float(q4_net_ci["rate"]),
                "live_minus_counterfactual_q4_net": float(q4_net_ci["rate"] - cf_q4_net),
                "counterfactual_q4_net_inside_live_95ci": bool(
                    float(q4_net_ci["ci_low"]) <= cf_q4_net <= float(q4_net_ci["ci_high"])
                ),
                "interp21_counterfactual_q4_gross": cf_q4_gross,
                "live_m4_q4_gross": float(q4_gross_ci["rate"]),
                "live_minus_counterfactual_q4_gross": float(q4_gross_ci["rate"] - cf_q4_gross),
                "counterfactual_q4_gross_inside_live_95ci": bool(
                    float(q4_gross_ci["ci_low"]) <= cf_q4_gross <= float(q4_gross_ci["ci_high"])
                ),
                "interp21_counterfactual_r_star_net": cf_r_star_net,
                "live_m4_r_star_net": float(r_star_live["r_star_net"]["point"]),
                "live_minus_counterfactual_r_star_net": float(
                    r_star_live["r_star_net"]["point"] - cf_r_star_net
                ),
            }

        by_threshold[t_key] = {
            "blunder_threshold_cp": thr,
            "n_total_plies": n_all,
            "n_contested_plies": n_con,
            "n_raw_blunders_contested": n_bl,
            "b_live_contested": b_live_con,
            "b_live_per_total_ply": b_live_per_ply,
            "p_trig_contested": p_trig_con,
            "r_live": r_live,
            "blunder_rate_when_triggered": rate_trig,
            "blunder_rate_when_nontriggered": rate_nontrig,
            "lift_trig_over_nontrig": {
                "ratio": lift_ratio,
                "ci_low": float(lift_lo),
                "ci_high": float(lift_hi),
            },
            "lift_vs_random": lift_vs_rand,
            "contingency_2x2": {
                "trig_blunder": a_tb,
                "trig_nonblunder": b_tnb,
                "nontrig_blunder": c_ntb,
                "nontrig_nonblunder": d_ntnb,
            },
            "fisher_p_one": fisher_p_one,
            "fisher_p_two": fisher_p_two,
            "auroc_wdl_swing": {
                "point": auroc_wdl_pt,
                "ci95_low": float(
                    auroc_wdl_ci["ci_low"]
                    if auroc_wdl_ci.get("ci_low") is not None
                    else auroc_wdl_pt
                ),
                "ci95_high": float(
                    auroc_wdl_ci["ci_high"]
                    if auroc_wdl_ci.get("ci_high") is not None
                    else auroc_wdl_pt
                ),
            },
            "auroc_entropy_r8": {
                "point": auroc_ent_pt,
                "ci95_low": float(
                    auroc_ent_ci["ci_low"]
                    if auroc_ent_ci.get("ci_low") is not None
                    else auroc_ent_pt
                ),
                "ci95_high": float(
                    auroc_ent_ci["ci_high"]
                    if auroc_ent_ci.get("ci_high") is not None
                    else auroc_ent_pt
                ),
            },
            "q_4_live_all": q4_all_blk,
            "q_4_live_cb_triggered": q4_trig_blk,
            "q_4_live_cb_nontriggered": q4_nt_blk,
            "q_64_live_cb_triggered": q64_trig_blk,
            "cb64_nontriggered_check": cb64_nt_blk,
            "r_star_live": {
                **r_star_live,
                "r_live_minus_r_star_net": float(r_pt - r_star_live["r_star_net"]["point"]),
                "r_live_exceeds_r_star_net": bool(r_pt > r_star_live["r_star_net"]["point"]),
                "r_live_minus_r_star_gross": float(r_pt - r_star_live["r_star_gross"]["point"]),
                "r_live_exceeds_r_star_gross": bool(r_pt > r_star_live["r_star_gross"]["point"]),
            },
            "comparisons": {
                "q_64_live_vs_q_4_live": q64_vs_q4,
                "always4_triggered_vs_nontriggered": a4_asymmetry,
            },
            "always4_nontriggered_positional_drift": a4_nt_drift,
            "live_competing_risks_closure": {
                "observed_m4_score": float(observed_m4_score),
                "observed_m4_elo": float(observed_m4_elo),
                "observed_m4_draw_rate": float(observed_m4_draw_rate),
                "using_q_net": {
                    **pred_live_net,
                    "live_minus_pred_score": float(
                        observed_m4_score - pred_live_net["predicted_score"]
                    ),
                    "live_minus_pred_elo": elo_res_net,
                    "z_stat": z_net,
                    "p_two": _norm_sf_two_sided(z_net),
                },
                "using_q_gross": {
                    **pred_live_gross,
                    "live_minus_pred_score": float(
                        observed_m4_score - pred_live_gross["predicted_score"]
                    ),
                    "live_minus_pred_elo": elo_res_gross,
                    "z_stat": z_gross,
                    "p_two": _norm_sf_two_sided(z_gross),
                },
            },
            "vs_interp21_counterfactual": cf_cmp,
        }

    # Pre-registered Part 24A Holm-Bonferroni contrast suite
    c150 = by_threshold.get("cp_150")
    c200 = by_threshold.get("cp_200")
    contrasts_24a: dict[str, dict[str, Any]] = {}
    if c150 is not None:
        contrasts_24a["A1_live_monitor_enrichment_150cp"] = {
            "description": "Live M4 raw blunder rate (>=150 cp) higher on CB-triggered vs non-triggered plies",
            "effect": float(
                c150["blunder_rate_when_triggered"] - c150["blunder_rate_when_nontriggered"]
            ),
            "lift": float(c150["lift_trig_over_nontrig"]["ratio"]),
            "p_one": float(c150["fisher_p_one"]),
            "p_two": float(c150["fisher_p_two"]),
        }
        contrasts_24a["A2_live_q64_cp_saved_on_blunders_150cp"] = {
            "description": "Live M4 paired CP saved by CB-64 on triggered raw blunders (>=150 cp)",
            "effect": float(c150["q_64_live_cb_triggered"]["cp_saved_on_blunders"]["diff"]),
            "ci95": [
                float(c150["q_64_live_cb_triggered"]["cp_saved_on_blunders"]["ci_low"]),
                float(c150["q_64_live_cb_triggered"]["cp_saved_on_blunders"]["ci_high"]),
            ],
            "p_one": float(c150["q_64_live_cb_triggered"]["cp_saved_on_blunders"]["p_one"]),
            "p_two": float(c150["q_64_live_cb_triggered"]["cp_saved_on_blunders"]["p_two"]),
        }
        contrasts_24a["A3_live_q4_cp_saved_on_blunders_150cp"] = {
            "description": "Live M4 paired CP saved by Always-MCTS-4 on raw blunders (>=150 cp)",
            "effect": float(c150["q_4_live_all"]["cp_saved_on_blunders"]["diff"]),
            "ci95": [
                float(c150["q_4_live_all"]["cp_saved_on_blunders"]["ci_low"]),
                float(c150["q_4_live_all"]["cp_saved_on_blunders"]["ci_high"]),
            ],
            "p_one": float(c150["q_4_live_all"]["cp_saved_on_blunders"]["p_one"]),
            "p_two": float(c150["q_4_live_all"]["cp_saved_on_blunders"]["p_two"]),
        }
        contrasts_24a["A4_live_q64_vs_q4_gross_150cp"] = {
            "description": "Live M4 gross rescue gap q_64_live(CB-trig) - q_4_live(Always-4) at >=150 cp",
            "effect": float(c150["comparisons"]["q_64_live_vs_q_4_live"]["q_gross_diff"]),
            "p_one": float(c150["comparisons"]["q_64_live_vs_q_4_live"]["fisher_p_one"]),
            "p_two": float(c150["comparisons"]["q_64_live_vs_q_4_live"]["fisher_p_two"]),
        }
        contrasts_24a["A5_live_always4_triggered_vs_nontrig_asymmetry_150cp"] = {
            "description": "Live M4 Always-4 rescue asymmetry q_4(CB-trig) - q_4(non-trig) at >=150 cp",
            "effect": float(
                c150["comparisons"]["always4_triggered_vs_nontriggered"]["q_gross_diff"]
            ),
            "p_one": float(
                c150["comparisons"]["always4_triggered_vs_nontriggered"]["fisher_p_one"]
            ),
            "p_two": float(
                c150["comparisons"]["always4_triggered_vs_nontriggered"]["fisher_p_two"]
            ),
        }
        contrasts_24a["A6_live_always4_nontrig_positional_drift_150cp"] = {
            "description": "Live M4 Always-4 paired CP saved on non-triggered non-blunder plies (<150 cp)",
            "effect": float(c150["always4_nontriggered_positional_drift"]["mean_cp_saved_per_ply"]),
            "ci95": [
                float(c150["always4_nontriggered_positional_drift"]["ci95_low"]),
                float(c150["always4_nontriggered_positional_drift"]["ci95_high"]),
            ],
            "p_one": float(c150["always4_nontriggered_positional_drift"]["p_one"]),
            "p_two": float(c150["always4_nontriggered_positional_drift"]["p_two"]),
        }
    if c200 is not None:
        contrasts_24a["A7_live_monitor_enrichment_200cp"] = {
            "description": "Live M4 raw blunder rate (>=200 cp) higher on CB-triggered vs non-triggered plies",
            "effect": float(
                c200["blunder_rate_when_triggered"] - c200["blunder_rate_when_nontriggered"]
            ),
            "lift": float(c200["lift_trig_over_nontrig"]["ratio"]),
            "p_one": float(c200["fisher_p_one"]),
            "p_two": float(c200["fisher_p_two"]),
        }
        contrasts_24a["A8_live_q64_vs_q4_gross_200cp"] = {
            "description": "Live M4 gross rescue gap q_64_live(CB-trig) - q_4_live(Always-4) at >=200 cp",
            "effect": float(c200["comparisons"]["q_64_live_vs_q_4_live"]["q_gross_diff"]),
            "p_one": float(c200["comparisons"]["q_64_live_vs_q_4_live"]["fisher_p_one"]),
            "p_two": float(c200["comparisons"]["q_64_live_vs_q_4_live"]["fisher_p_two"]),
        }

    holm_one = holm_bonferroni_adjust({k: float(v["p_one"]) for k, v in contrasts_24a.items()})
    holm_two = holm_bonferroni_adjust({k: float(v["p_two"]) for k, v in contrasts_24a.items()})
    for k, block in contrasts_24a.items():
        block["p_one_holm"] = float(holm_one[k])
        block["p_two_holm"] = float(holm_two[k])
        block["significant_holm_two_005"] = bool(holm_two[k] < 0.05)

    return sanitize_for_json(
        {
            "n_total_plies": n_all,
            "n_contested_plies": n_con,
            "by_threshold": by_threshold,
            "preregistered_contrasts_holm": contrasts_24a,
        }
    )


def compute_four_match_frontier(
    matches: Sequence[CircuitBreakerMatchSpec],
    interp21_zero_fit: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Quantify the complete 4-Match ``1,400g`` Circuit-Breaker Elo-per-GFLOP Frontier.

    Evaluates zero-fit competing-risks predictions (``0`` fitted match-score parameters
    across ``1,400`` strict-FIDE games) for every ``INTERP #21`` threshold variant
    (``cp_150_q_net``, ``cp_150_q_gross``, ``cp_200_q_net``, ``cp_300_q_net``).
    """
    if len(matches) != 4:
        raise ValueError(f"Expected 4 circuit-breaker matches, got {len(matches)}")

    total_games = sum(m.n_games for m in matches)
    total_pairs = sum(m.n_pairs for m in matches)
    match_by_id = {m.match_id: m for m in matches}

    frontier_rows: list[dict[str, Any]] = []
    for m in matches:
        flop_ratio = (
            float(m.arm1_gflops_per_move / m.arm2_gflops_per_move)
            if m.arm2_gflops_per_move > 0
            else 0.0
        )
        delta_gflops = float(m.arm1_gflops_per_move - m.arm2_gflops_per_move)
        log2_ratio = math.log2(flop_ratio) if flop_ratio > 0 else 0.0
        frontier_rows.append(
            {
                "match_id": m.match_id,
                "label": m.label,
                "arm1_name": m.arm1_name,
                "arm2_name": m.arm2_name,
                "n_games": m.n_games,
                "n_pairs": m.n_pairs,
                "wdl": f"{m.wins_p1}W-{m.draws}D-{m.losses_p1}L",
                "score_p1": m.score_p1,
                "score_rate_p1": m.score_rate_p1,
                "elo_delta": m.elo_delta,
                "elo_ci95": [m.elo_ci_low, m.elo_ci_high],
                "elo_se": m.elo_se,
                "pair_perm_p_one": m.pair_perm_p_one,
                "pair_perm_p_two": m.pair_perm_p_two,
                "arm1_gflops_per_move": m.arm1_gflops_per_move,
                "arm2_gflops_per_move": m.arm2_gflops_per_move,
                "arm1_nn_evals_per_move": m.arm1_nn_evals_per_move,
                "arm2_nn_evals_per_move": m.arm2_nn_evals_per_move,
                "gflops_ratio_arm1_over_arm2": flop_ratio,
                "delta_gflops_arm1_minus_arm2": delta_gflops,
                "elo_per_extra_gflop": (
                    float(m.elo_delta / delta_gflops) if abs(delta_gflops) > 0.1 else None
                ),
                "elo_per_compute_doubling": (
                    float(m.elo_delta / log2_ratio) if abs(log2_ratio) > 0.1 else None
                ),
            }
        )

    # Zero-fit 4-match closure across all 1,400 games (0 fitted match-score parameters!)
    variant_keys = (
        "cp_150_q_net_vs_full_200op",
        "cp_150_q_gross_vs_full_200op",
        "cp_200_q_net_vs_full_200op",
        "cp_300_q_net_vs_full_200op",
    )
    zero_fit_4match: dict[str, Any] = {}
    for vkey in variant_keys:
        if vkey not in interp21_zero_fit:
            continue
        vdata = interp21_zero_fit[vkey]
        triad = vdata["phase5_triad_predictions"]
        m4_pred = vdata["prospective_m4_cb64_vs_always4"]

        per_match_eval: dict[str, Any] = {}
        score_res_list: list[float] = []
        elo_res_list: list[float] = []
        sign_hits = 0
        within_ci_hits = 0

        pred_map = {
            "M1_CB64_vs_Rand64": triad["M1_CB64_vs_Rand64"],
            "M2_CB16_vs_Rand16": triad["M2_CB16_vs_Rand16"],
            "M3_CB64_vs_Always16": triad["M3_CB64_vs_Always16"],
            "M4_CB64_vs_Always4": m4_pred,
        }
        for mid, pblock in pred_map.items():
            if mid not in match_by_id:
                continue
            obs = match_by_id[mid]
            pred_s = float(pblock["predicted_score"])
            pred_e = float(pblock["predicted_elo"])
            s_res = float(obs.score_rate_p1 - pred_s)
            e_res = float(obs.elo_delta - pred_e)
            z_val = float(e_res / obs.elo_se) if obs.elo_se > 0 else 0.0
            p_two = _norm_sf_two_sided(z_val)
            inside = bool(obs.elo_ci_low <= pred_e <= obs.elo_ci_high)
            same_sign = bool(
                (obs.elo_delta >= 0.0 and pred_e >= 0.0) or (obs.elo_delta < 0.0 and pred_e < 0.0)
            )
            if same_sign:
                sign_hits += 1
            if inside:
                within_ci_hits += 1
            score_res_list.append(s_res)
            elo_res_list.append(e_res)
            per_match_eval[mid] = {
                "is_out_of_sample_prospective": bool(mid == "M4_CB64_vs_Always4"),
                "observed_score": obs.score_rate_p1,
                "predicted_score": pred_s,
                "live_minus_pred_score": s_res,
                "observed_elo": obs.elo_delta,
                "predicted_elo": pred_e,
                "live_minus_pred_elo": e_res,
                "z_stat": z_val,
                "p_two": p_two,
                "pred_inside_live_95ci": inside,
                "sign_match": same_sign,
            }

        s_arr = np.asarray(score_res_list, dtype=np.float64)
        e_arr = np.asarray(elo_res_list, dtype=np.float64)
        zero_fit_4match[vkey] = {
            "n_fitted_macro_parameters": 0,
            "n_matches": len(score_res_list),
            "n_games_total": total_games,
            "per_match": per_match_eval,
            "aggregate_4match_metrics": {
                "sign_agreement_count": sign_hits,
                "sign_agreement_total": len(score_res_list),
                "within_95ci_count": within_ci_hits,
                "within_95ci_total": len(score_res_list),
                "score_mae": float(np.mean(np.abs(s_arr))) if s_arr.size else 0.0,
                "score_rmse": float(np.sqrt(np.mean(s_arr**2))) if s_arr.size else 0.0,
                "elo_mae": float(np.mean(np.abs(e_arr))) if e_arr.size else 0.0,
                "elo_rmse": float(np.sqrt(np.mean(e_arr**2))) if e_arr.size else 0.0,
            },
        }

    return sanitize_for_json(
        {
            "total_games": total_games,
            "total_opening_pairs": total_pairs,
            "frontier_matches": frontier_rows,
            "zero_fit_4match_validation": zero_fit_4match,
        }
    )


# ---------------------------------------------------------------------------
# Part 24B — Super-GM MCTS-256 Non-Transitivity Autopsy & LOO Jackknife (G5)
# ---------------------------------------------------------------------------


def _phase_bucket_256_template() -> dict[str, float | int]:
    return {
        "plies": 0,
        "contested_plies": 0,
        "sum_cp_loss_all": 0.0,
        "sum_cp_loss_contested": 0.0,
        "blunders_100_all": 0,
        "blunders_150_all": 0,
        "blunders_200_all": 0,
        "blunders_300_all": 0,
        "blunders_100_contested": 0,
        "blunders_150_contested": 0,
        "blunders_200_contested": 0,
        "blunders_300_contested": 0,
    }


def _finalize_phase_bucket_256(bucket: Mapping[str, float | int]) -> dict[str, float | int]:
    n_all = int(bucket["plies"])
    n_con = int(bucket["contested_plies"])
    return {
        "plies": n_all,
        "contested_plies": n_con,
        "acpl_all": float(bucket["sum_cp_loss_all"]) / n_all if n_all > 0 else 0.0,
        "acpl_contested": float(bucket["sum_cp_loss_contested"]) / n_con if n_con > 0 else 0.0,
        "blunders_100_all": int(bucket["blunders_100_all"]),
        "blunders_150_all": int(bucket["blunders_150_all"]),
        "blunders_200_all": int(bucket["blunders_200_all"]),
        "blunders_300_all": int(bucket["blunders_300_all"]),
        "blunders_100_contested": int(bucket["blunders_100_contested"]),
        "blunders_150_contested": int(bucket["blunders_150_contested"]),
        "blunders_200_contested": int(bucket["blunders_200_contested"]),
        "blunders_300_contested": int(bucket["blunders_300_contested"]),
        "blunder_150_rate_all": int(bucket["blunders_150_all"]) / n_all if n_all > 0 else 0.0,
        "blunder_200_rate_all": int(bucket["blunders_200_all"]) / n_all if n_all > 0 else 0.0,
        "blunder_300_rate_all": int(bucket["blunders_300_all"]) / n_all if n_all > 0 else 0.0,
        "blunder_150_rate_contested": (
            int(bucket["blunders_150_contested"]) / n_con if n_con > 0 else 0.0
        ),
        "blunder_200_rate_contested": (
            int(bucket["blunders_200_contested"]) / n_con if n_con > 0 else 0.0
        ),
        "blunder_300_rate_contested": (
            int(bucket["blunders_300_contested"]) / n_con if n_con > 0 else 0.0
        ),
    }


def analyze_game_trajectory_256(
    game: ParsedGame,
    eval_white_by_fen4: Mapping[str, float],
    *,
    cp_clip: float = CP_CLIP,
    contested_cap: float = CONTESTED_EVAL_CAP,
) -> dict[str, Any]:
    """Run move-by-move Stockfish blunder (``150/200/300 cp``) & conversion autopsy."""
    n_states = len(game.fen4_trajectory)
    eval_white: list[float] = []
    missing_fens = 0
    for idx, fen4 in enumerate(game.fen4_trajectory):
        if idx == n_states - 1 and game.terminal_eval_white is not None:
            val = float(game.terminal_eval_white)
        elif fen4 in eval_white_by_fen4:
            val = float(eval_white_by_fen4[fen4])
        else:
            missing_fens += 1
            val = eval_white[-1] if eval_white else 0.0
        eval_white.append(max(-cp_clip, min(cp_clip, val)))

    focus_sign = 1.0 if game.focus_color == "white" else -1.0
    eval_focus = [focus_sign * v for v in eval_white]

    first_contested_150: dict[str, Any] | None = None
    first_contested_200: dict[str, Any] | None = None
    first_decisive_150: dict[str, Any] | None = None
    first_decisive_200: dict[str, Any] | None = None
    first_decisive_300: dict[str, Any] | None = None

    actor_stats: dict[str, dict[str, dict[str, float | int]]] = {
        "focus": {
            "overall": _phase_bucket_256_template(),
            **{ph: _phase_bucket_256_template() for ph in PHASES},
        },
        "opponent": {
            "overall": _phase_bucket_256_template(),
            **{ph: _phase_bucket_256_template() for ph in PHASES},
        },
    }

    for ply_idx in range(game.plies):
        is_focus = game.mover_is_focus[ply_idx]
        actor = "focus" if is_focus else "opponent"
        mover_sign = focus_sign if is_focus else -focus_sign
        v_before = mover_sign * eval_white[ply_idx]
        v_after = mover_sign * eval_white[ply_idx + 1]
        cp_loss = max(0.0, v_before - v_after)
        phase = game.phase_trajectory[ply_idx]
        contested = abs(v_before) <= contested_cap

        for bkey in ("overall", phase):
            b = actor_stats[actor][bkey]
            b["plies"] = int(b["plies"]) + 1
            b["sum_cp_loss_all"] = float(b["sum_cp_loss_all"]) + cp_loss
            if cp_loss >= 100.0:
                b["blunders_100_all"] = int(b["blunders_100_all"]) + 1
            if cp_loss >= 150.0:
                b["blunders_150_all"] = int(b["blunders_150_all"]) + 1
            if cp_loss >= 200.0:
                b["blunders_200_all"] = int(b["blunders_200_all"]) + 1
            if cp_loss >= 300.0:
                b["blunders_300_all"] = int(b["blunders_300_all"]) + 1
            if contested:
                b["contested_plies"] = int(b["contested_plies"]) + 1
                b["sum_cp_loss_contested"] = float(b["sum_cp_loss_contested"]) + cp_loss
                if cp_loss >= 100.0:
                    b["blunders_100_contested"] = int(b["blunders_100_contested"]) + 1
                if cp_loss >= 150.0:
                    b["blunders_150_contested"] = int(b["blunders_150_contested"]) + 1
                if cp_loss >= 200.0:
                    b["blunders_200_contested"] = int(b["blunders_200_contested"]) + 1
                if cp_loss >= 300.0:
                    b["blunders_300_contested"] = int(b["blunders_300_contested"]) + 1

        event = {
            "ply": ply_idx + 1,
            "actor": actor,
            "phase": phase,
            "move_uci": game.moves_uci[ply_idx],
            "v_before_mover_cp": float(v_before),
            "v_after_mover_cp": float(v_after),
            "cp_loss": float(cp_loss),
        }
        if first_contested_150 is None and contested and cp_loss >= 150.0:
            first_contested_150 = event
        if first_contested_200 is None and contested and cp_loss >= 200.0:
            first_contested_200 = event
        if (
            first_decisive_150 is None
            and v_before >= -100.0
            and cp_loss >= 150.0
            and v_after <= -150.0
        ):
            first_decisive_150 = event
        if (
            first_decisive_200 is None
            and v_before >= -100.0
            and cp_loss >= 200.0
            and v_after <= -150.0
        ):
            first_decisive_200 = event
        if (
            first_decisive_300 is None
            and v_before >= -100.0
            and cp_loss >= 300.0
            and v_after <= -200.0
        ):
            first_decisive_300 = event

    pre_terminal_focus = eval_focus[:-1] if len(eval_focus) > 1 else eval_focus
    max_focus_adv = float(max(pre_terminal_focus))
    min_focus_adv = float(min(pre_terminal_focus))

    endgame_indices = [
        i for i in range(len(pre_terminal_focus)) if game.phase_trajectory[i] == "endgame"
    ]
    endgame_reached = len(endgame_indices) > 0
    endgame_entry_focus_cp = float(eval_focus[endgame_indices[0]]) if endgame_reached else None
    endgame_max_focus = (
        float(max(eval_focus[i] for i in endgame_indices)) if endgame_reached else None
    )
    endgame_min_focus = (
        float(min(eval_focus[i] for i in endgame_indices)) if endgame_reached else None
    )

    def _blunderer_lost(ev: Mapping[str, Any] | None) -> bool | None:
        if ev is None or game.focus_score == 0.5:
            return None
        return (game.focus_score == 0.0) if ev["actor"] == "focus" else (game.focus_score == 1.0)

    return {
        "game_id": game.game_id,
        "pool_id": game.pool_id,
        "anchor_elo": game.anchor_elo,
        "pair_index": game.pair_index,
        "opening_fen4": game.opening_fen4,
        "focus_color": game.focus_color,
        "focus_score": game.focus_score,
        "termination": game.termination,
        "plies": game.plies,
        "final_phase": game.final_phase,
        "missing_fens": missing_fens,
        "opening_eval_focus_cp": float(eval_focus[0]),
        "opening_abs_eval_cp": float(abs(eval_white[0])),
        "max_focus_adv_cp": max_focus_adv,
        "max_opponent_adv_cp": float(-min_focus_adv),
        "focus_reached_200": max_focus_adv >= 200.0,
        "focus_reached_300": max_focus_adv >= 300.0,
        "opponent_reached_200": (-min_focus_adv) >= 200.0,
        "opponent_reached_300": (-min_focus_adv) >= 300.0,
        "endgame_reached": endgame_reached,
        "endgame_entry_focus_cp": endgame_entry_focus_cp,
        "focus_reached_endgame_200": (endgame_max_focus is not None and endgame_max_focus >= 200.0),
        "opponent_reached_endgame_200": (
            endgame_min_focus is not None and (-endgame_min_focus) >= 200.0
        ),
        "first_contested_blunder_150": first_contested_150,
        "first_contested_blunder_200": first_contested_200,
        "first_decisive_blunder_150": first_decisive_150,
        "first_decisive_blunder_200": first_decisive_200,
        "first_decisive_blunder_300": first_decisive_300,
        "first_decisive_150_blunderer_lost": _blunderer_lost(first_decisive_150),
        "first_decisive_200_blunderer_lost": _blunderer_lost(first_decisive_200),
        "actor_raw_buckets": actor_stats,
        "actor_metrics": {
            actor: {k: _finalize_phase_bucket_256(v) for k, v in buckets.items()}
            for actor, buckets in actor_stats.items()
        },
    }


def _aggregate_first_blunder_256(
    trajectories: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, Any]:
    focus_n = 0
    opp_n = 0
    none_n = 0
    by_phase: dict[str, dict[str, int]] = {ph: {"focus": 0, "opponent": 0} for ph in PHASES}
    concordance_hits = 0
    concordance_total = 0

    for t in trajectories:
        ev = t[key]
        if ev is None:
            none_n += 1
            continue
        actor = ev["actor"]
        phase = ev["phase"]
        if actor == "focus":
            focus_n += 1
            by_phase[phase]["focus"] += 1
        else:
            opp_n += 1
            by_phase[phase]["opponent"] += 1
        if t["focus_score"] != 0.5:
            concordance_total += 1
            lost = (t["focus_score"] == 0.0) if actor == "focus" else (t["focus_score"] == 1.0)
            if lost:
                concordance_hits += 1

    attributed = focus_n + opp_n
    p_two = exact_binomial_two_sided(focus_n, attributed, 0.5)
    p_one = _one_sided_from_two(p_two, focus_n >= opp_n)
    return {
        "focus_first": focus_n,
        "opponent_first": opp_n,
        "no_blunder_game": none_n,
        "attributed_games": attributed,
        "focus_share": float(focus_n / attributed) if attributed > 0 else 0.0,
        "opponent_share": float(opp_n / attributed) if attributed > 0 else 0.0,
        "exact_binomial_p_one": p_one,
        "exact_binomial_p_two": p_two,
        "first_blunderer_lost_hits": concordance_hits,
        "first_blunderer_lost_decisive_n": concordance_total,
        "first_blunderer_lost_rate": (
            float(concordance_hits / concordance_total) if concordance_total > 0 else 0.0
        ),
        "by_phase": {
            ph: {
                "focus": by_phase[ph]["focus"],
                "opponent": by_phase[ph]["opponent"],
                "total": by_phase[ph]["focus"] + by_phase[ph]["opponent"],
                "exact_binomial_p_two": exact_binomial_two_sided(
                    by_phase[ph]["focus"],
                    by_phase[ph]["focus"] + by_phase[ph]["opponent"],
                    0.5,
                ),
            }
            for ph in PHASES
        },
    }


def _aggregate_conversion_256(
    trajectories: Sequence[Mapping[str, Any]],
    reached_key: str,
    *,
    is_focus: bool,
    seed: int,
) -> dict[str, Any]:
    reached = [t for t in trajectories if bool(t[reached_key])]
    n_reached = len(reached)
    win_target = 1.0 if is_focus else 0.0
    n_won = sum(1 for t in reached if t["focus_score"] == win_target)
    n_drawn = sum(1 for t in reached if t["focus_score"] == 0.5)
    n_lost = n_reached - n_won - n_drawn
    ci = bootstrap_proportion_ci(n_won, n_reached, n_boot=2000, seed=seed)
    return {
        "n_reached": n_reached,
        "reach_rate": float(n_reached / len(trajectories)) if trajectories else 0.0,
        "n_won": n_won,
        "n_drawn": n_drawn,
        "n_lost": n_lost,
        "n_squandered": n_drawn + n_lost,
        "conversion_rate": float(ci["rate"]),
        "conversion_ci95": [float(ci["ci_low"]), float(ci["ci_high"])],
    }


def aggregate_pool_trajectories_256(
    games: Sequence[ParsedGame],
    eval_white_by_fen4: Mapping[str, float],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate ``150/200/300 cp`` blunder & conversion autopsies overall and per anchor."""
    if not games:
        raise ValueError("Cannot aggregate empty game pool")

    trajectories = [analyze_game_trajectory_256(g, eval_white_by_fen4) for g in games]

    def _summarize(sub: Sequence[Mapping[str, Any]], s_seed: int) -> dict[str, Any]:
        merged: dict[str, dict[str, dict[str, float | int]]] = {
            "focus": {
                "overall": _phase_bucket_256_template(),
                **{ph: _phase_bucket_256_template() for ph in PHASES},
            },
            "opponent": {
                "overall": _phase_bucket_256_template(),
                **{ph: _phase_bucket_256_template() for ph in PHASES},
            },
        }
        for t in sub:
            for actor in ("focus", "opponent"):
                for bkey in ("overall", *PHASES):
                    dst = merged[actor][bkey]
                    src = t["actor_raw_buckets"][actor][bkey]
                    for fkey in dst:
                        dst[fkey] = dst[fkey] + src[fkey]

        finalized = {
            actor: {bkey: _finalize_phase_bucket_256(b) for bkey, b in buckets.items()}
            for actor, buckets in merged.items()
        }

        # Add 2K bootstrap CIs on contested blunder rates for focus & opponent overall
        for actor_idx, actor in enumerate(("focus", "opponent")):
            ov = finalized[actor]["overall"]
            n_con = int(ov["contested_plies"])
            ov["blunder_150_rate_contested_ci95"] = bootstrap_proportion_ci(
                int(ov["blunders_150_contested"]), n_con, n_boot=2000, seed=s_seed + actor_idx * 10
            )
            ov["blunder_200_rate_contested_ci95"] = bootstrap_proportion_ci(
                int(ov["blunders_200_contested"]),
                n_con,
                n_boot=2000,
                seed=s_seed + actor_idx * 10 + 1,
            )

        return {
            "n_games": len(sub),
            "missing_fens": sum(int(t["missing_fens"]) for t in sub),
            "actor_metrics": finalized,
            "first_blunder": {
                "contested_150": _aggregate_first_blunder_256(sub, "first_contested_blunder_150"),
                "contested_200": _aggregate_first_blunder_256(sub, "first_contested_blunder_200"),
                "decisive_150": _aggregate_first_blunder_256(sub, "first_decisive_blunder_150"),
                "decisive_200": _aggregate_first_blunder_256(sub, "first_decisive_blunder_200"),
                "decisive_300": _aggregate_first_blunder_256(sub, "first_decisive_blunder_300"),
            },
            "winning_conversion": {
                "focus_200cp": _aggregate_conversion_256(
                    sub, "focus_reached_200", is_focus=True, seed=s_seed + 100
                ),
                "opponent_200cp": _aggregate_conversion_256(
                    sub, "opponent_reached_200", is_focus=False, seed=s_seed + 101
                ),
                "focus_300cp": _aggregate_conversion_256(
                    sub, "focus_reached_300", is_focus=True, seed=s_seed + 102
                ),
                "opponent_300cp": _aggregate_conversion_256(
                    sub, "opponent_reached_300", is_focus=False, seed=s_seed + 103
                ),
                "focus_endgame_200cp": _aggregate_conversion_256(
                    sub, "focus_reached_endgame_200", is_focus=True, seed=s_seed + 104
                ),
                "opponent_endgame_200cp": _aggregate_conversion_256(
                    sub, "opponent_reached_endgame_200", is_focus=False, seed=s_seed + 105
                ),
            },
        }

    overall = _summarize(trajectories, seed)
    anchors = sorted({t["anchor_elo"] for t in trajectories if t["anchor_elo"] is not None})
    per_anchor = {
        str(anchor): _summarize(
            [t for t in trajectories if t["anchor_elo"] == anchor], seed + int(anchor)
        )
        for anchor in anchors
    }
    compact_games = [{k: v for k, v in t.items() if k != "actor_raw_buckets"} for t in trajectories]
    return {
        "pool_id": games[0].pool_id,
        "overall": overall,
        "per_anchor": per_anchor,
        "per_game": compact_games,
    }


def compute_loo_h2h_opening_jackknife(
    games: Sequence[ParsedGame],
    *,
    bootstrap_se_elo: float | None = None,
) -> dict[str, Any]:
    """Leave-one-opening-out jackknife for a direct H2H match across ``K`` openings."""
    openings = sorted({g.opening_fen4 for g in games})
    if len(openings) < 2:
        raise ValueError("H2H LOO jackknife requires at least 2 distinct openings")

    def _elo_and_rate(sub: Sequence[ParsedGame]) -> tuple[float, float]:
        tot = float(sum(g.focus_score for g in sub))
        n = len(sub)
        sr = tot / n
        return logistic_elo_from_score(sr), sr

    full_elo, full_sr = _elo_and_rate(games)
    loo_elos: list[float] = []
    per_opening: list[dict[str, Any]] = []
    for idx, op in enumerate(openings):
        held = [g for g in games if g.opening_fen4 == op]
        kept = [g for g in games if g.opening_fen4 != op]
        elo_drop, sr_drop = _elo_and_rate(kept)
        loo_elos.append(elo_drop)
        per_opening.append(
            {
                "opening_idx": idx,
                "opening_fen4": op,
                "games_in_opening": len(held),
                "score_in_opening": float(sum(g.focus_score for g in held)),
                "score_rate_in_opening": float(sum(g.focus_score for g in held) / len(held)),
                "loo_elo": elo_drop,
                "elo_leverage": float(full_elo - elo_drop),
                "loo_score_rate": sr_drop,
            }
        )

    arr = np.asarray(loo_elos, dtype=np.float64)
    k = len(loo_elos)
    mean_loo = float(np.mean(arr))
    jack_se = float(math.sqrt(((k - 1) / k) * float(np.sum((arr - mean_loo) ** 2))))
    vif = (
        float((jack_se / bootstrap_se_elo) ** 2)
        if bootstrap_se_elo is not None and bootstrap_se_elo > 1e-9
        else None
    )
    max_pos = max(per_opening, key=lambda r: r["elo_leverage"])
    max_neg = min(per_opening, key=lambda r: r["elo_leverage"])
    return {
        "pool_id": games[0].pool_id,
        "n_openings": k,
        "n_games": len(games),
        "full_elo": full_elo,
        "full_score_rate": full_sr,
        "loo_elo_min": float(np.min(arr)),
        "loo_elo_max": float(np.max(arr)),
        "loo_elo_range": float(np.max(arr) - np.min(arr)),
        "jackknife_se_elo": jack_se,
        "bootstrap_se_elo": float(bootstrap_se_elo) if bootstrap_se_elo is not None else None,
        "variance_inflation_factor_vs_bootstrap": vif,
        "most_favorable_opening": {
            "opening_fen4": max_pos["opening_fen4"],
            "score_in_opening": max_pos["score_in_opening"],
            "elo_leverage": max_pos["elo_leverage"],
        },
        "most_unfavorable_opening": {
            "opening_fen4": max_neg["opening_fen4"],
            "score_in_opening": max_neg["score_in_opening"],
            "elo_leverage": max_neg["elo_leverage"],
        },
        "per_opening": per_opening,
    }


def compute_paired_loo_sf_gap(
    sf_a_games: Sequence[ParsedGame],
    sf_b_games: Sequence[ParsedGame],
    *,
    label_a: str,
    label_b: str,
    bootstrap_se_a: float | None = None,
    bootstrap_se_b: float | None = None,
) -> dict[str, Any]:
    """Compute delete-1 LOO opening jackknives for two matched SF ladders and their gap."""
    loo_a = compute_loo_sf_ladder_sensitivity(sf_a_games)
    loo_b = compute_loo_sf_ladder_sensitivity(sf_b_games)

    if bootstrap_se_a is not None and bootstrap_se_a > 1e-9:
        loo_a["bootstrap_se_elo"] = float(bootstrap_se_a)
        loo_a["variance_inflation_factor_vs_bootstrap"] = float(
            (float(loo_a["jackknife_se_elo"]) / bootstrap_se_a) ** 2
        )
    if bootstrap_se_b is not None and bootstrap_se_b > 1e-9:
        loo_b["bootstrap_se_elo"] = float(bootstrap_se_b)
        loo_b["variance_inflation_factor_vs_bootstrap"] = float(
            (float(loo_b["jackknife_se_elo"]) / bootstrap_se_b) ** 2
        )

    map_a = {r["opening_fen4"]: r for r in loo_a["per_opening"]}
    map_b = {r["opening_fen4"]: r for r in loo_b["per_opening"]}
    shared_ops = sorted(set(map_a) & set(map_b))

    full_gap = float(loo_a["full_bt_elo"] - loo_b["full_bt_elo"])
    loo_gaps: list[float] = []
    per_op_gap: list[dict[str, Any]] = []
    for idx, op in enumerate(shared_ops):
        g_drop = float(map_a[op]["loo_bt_elo"] - map_b[op]["loo_bt_elo"])
        loo_gaps.append(g_drop)
        per_op_gap.append(
            {
                "opening_idx": idx,
                "opening_fen4": op,
                f"{label_a}_score_in_opening": float(map_a[op]["score_in_opening"]),
                f"{label_b}_score_in_opening": float(map_b[op]["score_in_opening"]),
                "score_diff_in_opening": float(
                    map_a[op]["score_in_opening"] - map_b[op]["score_in_opening"]
                ),
                "loo_gap_elo": g_drop,
                "gap_leverage_elo": float(full_gap - g_drop),
            }
        )

    arr = np.asarray(loo_gaps, dtype=np.float64)
    k = len(loo_gaps)
    mean_g = float(np.mean(arr)) if k > 0 else 0.0
    paired_jack_se = (
        float(math.sqrt(((k - 1) / k) * float(np.sum((arr - mean_g) ** 2)))) if k > 1 else 0.0
    )
    unpaired_jack_se = float(
        math.hypot(float(loo_a["jackknife_se_elo"]), float(loo_b["jackknife_se_elo"]))
    )
    naive_comb_se = (
        float(math.hypot(bootstrap_se_a, bootstrap_se_b))
        if bootstrap_se_a is not None and bootstrap_se_b is not None
        else None
    )
    return {
        f"loo_{label_a}": loo_a,
        f"loo_{label_b}": loo_b,
        f"paired_gap_{label_a}_minus_{label_b}": {
            "n_shared_openings": k,
            "full_gap_elo": full_gap,
            "loo_gap_min_elo": float(np.min(arr)) if k > 0 else 0.0,
            "loo_gap_max_elo": float(np.max(arr)) if k > 0 else 0.0,
            "loo_gap_range_elo": float(np.max(arr) - np.min(arr)) if k > 0 else 0.0,
            "paired_jackknife_se_elo": paired_jack_se,
            "unpaired_jackknife_se_elo": unpaired_jack_se,
            "naive_bootstrap_combined_se_elo": naive_comb_se,
            "paired_vif_vs_naive": (
                float((paired_jack_se / naive_comb_se) ** 2)
                if naive_comb_se is not None and naive_comb_se > 1e-9
                else None
            ),
            "per_opening": per_op_gap,
        },
    }


def run_interp24b_mcts256_autopsy(
    games_by_pool: Mapping[str, Sequence[ParsedGame]],
    eval_white_by_fen4: Mapping[str, float],
    *,
    h2h_bt_elo: tuple[float, float] = (-68.86, 48.29),
    sf_loop_bt_elo: tuple[float, float] = (2940.33, 33.66),
    sf_dense_bt_elo: tuple[float, float] = (2892.18, 31.95),
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete ``206g`` Super-GM ``MCTS-256`` Non-Transitivity Autopsy (Gap G5).

    Required pools in ``games_by_pool``:
    - ``h2h256_loop_vs_dense`` (focus = ``Loop-50M R=8``, opp = ``Dense-58M``)
    - ``sf256_loop_r8`` (focus = ``Loop-50M R=8``, opp = ``Stockfish 17.1``)
    - ``sf256_dense_58m`` (focus = ``Dense-58M``, opp = ``Stockfish 17.1``)
    """
    required = ("h2h256_loop_vs_dense", "sf256_loop_r8", "sf256_dense_58m")
    for req in required:
        if req not in games_by_pool or not games_by_pool[req]:
            raise ValueError(f"Missing required non-empty pool: {req!r}")

    structural = {
        pid: compute_structural_anatomy(games, seed=seed + idx * 17)
        for idx, (pid, games) in enumerate(games_by_pool.items())
    }
    trajectories = {
        pid: aggregate_pool_trajectories_256(games, eval_white_by_fen4, seed=seed + idx * 31)
        for idx, (pid, games) in enumerate(games_by_pool.items())
    }

    opening_sets = {pid: {g.opening_fen4 for g in games} for pid, games in games_by_pool.items()}
    overlap_matrix = {
        p1: {p2: len(opening_sets[p1] & opening_sets[p2]) for p2 in games_by_pool}
        for p1 in games_by_pool
    }

    sf_openings = opening_sets["sf256_loop_r8"] | opening_sets["sf256_dense_58m"]
    h2h_subset = compute_h2h_opening_subset_comparison(
        games_by_pool["h2h256_loop_vs_dense"], sf_openings, seed=seed + 101
    )

    anchor_cmp = compute_anchor_level_comparison(
        games_by_pool["sf256_loop_r8"],
        games_by_pool["sf256_dense_58m"],
        label_a="loop50m_r8",
        label_b="dense58m",
        seed=seed + 200,
    )

    # Stockfish opponent blunder rates at each anchor (2600 / 2800 / 3000 / 3190)
    sf_opponent_profile: dict[str, Any] = {}
    anchors = sorted(
        set(trajectories["sf256_loop_r8"]["per_anchor"])
        & set(trajectories["sf256_dense_58m"]["per_anchor"]),
        key=int,
    )
    for anc in anchors:
        l_a = trajectories["sf256_loop_r8"]["per_anchor"][anc]["actor_metrics"]
        d_a = trajectories["sf256_dense_58m"]["per_anchor"][anc]["actor_metrics"]
        sf_opponent_profile[f"sf_{anc}"] = {
            "anchor_elo": int(anc),
            "vs_loop50m_r8": {
                "model_acpl_contested": float(l_a["focus"]["overall"]["acpl_contested"]),
                "model_blunder_150_contested": float(
                    l_a["focus"]["overall"]["blunder_150_rate_contested"]
                ),
                "model_blunder_200_contested": float(
                    l_a["focus"]["overall"]["blunder_200_rate_contested"]
                ),
                "sf_acpl_contested": float(l_a["opponent"]["overall"]["acpl_contested"]),
                "sf_blunder_150_contested": float(
                    l_a["opponent"]["overall"]["blunder_150_rate_contested"]
                ),
                "sf_blunder_200_contested": float(
                    l_a["opponent"]["overall"]["blunder_200_rate_contested"]
                ),
                "sf_contested_plies": int(l_a["opponent"]["overall"]["contested_plies"]),
            },
            "vs_dense58m": {
                "model_acpl_contested": float(d_a["focus"]["overall"]["acpl_contested"]),
                "model_blunder_150_contested": float(
                    d_a["focus"]["overall"]["blunder_150_rate_contested"]
                ),
                "model_blunder_200_contested": float(
                    d_a["focus"]["overall"]["blunder_200_rate_contested"]
                ),
                "sf_acpl_contested": float(d_a["opponent"]["overall"]["acpl_contested"]),
                "sf_blunder_150_contested": float(
                    d_a["opponent"]["overall"]["blunder_150_rate_contested"]
                ),
                "sf_blunder_200_contested": float(
                    d_a["opponent"]["overall"]["blunder_200_rate_contested"]
                ),
                "sf_contested_plies": int(d_a["opponent"]["overall"]["contested_plies"]),
            },
        }

    # LOO Opening Jackknife across all 3 pools (Gap G5)
    loo_sf = compute_paired_loo_sf_gap(
        games_by_pool["sf256_loop_r8"],
        games_by_pool["sf256_dense_58m"],
        label_a="loop50m_r8",
        label_b="dense58m",
        bootstrap_se_a=sf_loop_bt_elo[1],
        bootstrap_se_b=sf_dense_bt_elo[1],
    )
    loo_h2h = compute_loo_h2h_opening_jackknife(
        games_by_pool["h2h256_loop_vs_dense"],
        bootstrap_se_elo=h2h_bt_elo[1],
    )

    # Transitivity Wald tests: naive bootstrap SE vs opening-cluster jackknife SE!
    indirect_delta = float(sf_loop_bt_elo[0] - sf_dense_bt_elo[0])
    indirect_naive_se = float(math.hypot(sf_loop_bt_elo[1], sf_dense_bt_elo[1]))
    indirect_paired_jack_se = float(
        loo_sf["paired_gap_loop50m_r8_minus_dense58m"]["paired_jackknife_se_elo"]
    )
    indirect_unpaired_jack_se = float(
        loo_sf["paired_gap_loop50m_r8_minus_dense58m"]["unpaired_jackknife_se_elo"]
    )
    h2h_jack_se = float(loo_h2h["jackknife_se_elo"])

    wald_naive = wald_discrepancy_test(
        h2h_bt_elo[0], h2h_bt_elo[1], indirect_delta, indirect_naive_se
    )
    wald_paired_jackknife = wald_discrepancy_test(
        h2h_bt_elo[0], h2h_jack_se, indirect_delta, indirect_paired_jack_se
    )
    wald_unpaired_jackknife = wald_discrepancy_test(
        h2h_bt_elo[0], h2h_jack_se, indirect_delta, indirect_unpaired_jack_se
    )

    # Pre-registered Holm-Bonferroni contrast suite for Part 24B
    t_h2h = trajectories["h2h256_loop_vs_dense"]["overall"]
    t_sfl = trajectories["sf256_loop_r8"]["overall"]
    t_sfd = trajectories["sf256_dense_58m"]["overall"]
    pg_h2h = trajectories["h2h256_loop_vs_dense"]["per_game"]
    pg_sfl = trajectories["sf256_loop_r8"]["per_game"]
    pg_sfd = trajectories["sf256_dense_58m"]["per_game"]

    def _game_acpl(pg: Sequence[Mapping[str, Any]], actor: str, phase: str) -> list[float]:
        return [
            float(g["actor_metrics"][actor][phase]["acpl_contested"])
            for g in pg
            if int(g["actor_metrics"][actor][phase]["contested_plies"]) > 0
        ]

    def _blunder_fisher(
        m_a: Mapping[str, Any], m_b: Mapping[str, Any], key_cnt: str, key_rate: str
    ) -> dict[str, Any]:
        ca, na = int(m_a[key_cnt]), int(m_a["contested_plies"])
        cb, nb = int(m_b[key_cnt]), int(m_b["contested_plies"])
        ra, rb = float(m_a[key_rate]), float(m_b[key_rate])
        p_two = exact_fisher_two_sided(ca, max(0, na - ca), cb, max(0, nb - cb))
        p_one = _one_sided_from_two(p_two, ra >= rb)
        return {
            "rate_a": ra,
            "count_a": f"{ca}/{na}",
            "rate_b": rb,
            "count_b": f"{cb}/{nb}",
            "diff_a_minus_b": float(ra - rb),
            "p_one": p_one,
            "p_two": p_two,
        }

    def _conv_fisher(c_a: Mapping[str, Any], c_b: Mapping[str, Any]) -> dict[str, Any]:
        ra, rb = float(c_a["conversion_rate"]), float(c_b["conversion_rate"])
        p_two = exact_fisher_two_sided(
            int(c_a["n_won"]),
            int(c_a["n_squandered"]),
            int(c_b["n_won"]),
            int(c_b["n_squandered"]),
        )
        p_one = _one_sided_from_two(p_two, ra >= rb)
        return {
            "rate_a": ra,
            "n_a": f"{c_a['n_won']}/{c_a['n_reached']}",
            "rate_b": rb,
            "n_b": f"{c_b['n_won']}/{c_b['n_reached']}",
            "diff_a_minus_b": float(ra - rb),
            "p_one": p_one,
            "p_two": p_two,
        }

    h2h_f_acpl = _game_acpl(pg_h2h, "focus", "overall")
    h2h_o_acpl = _game_acpl(pg_h2h, "opponent", "overall")
    h2h_acpl_ci = bootstrap_diff_ci(
        h2h_f_acpl, h2h_o_acpl, n_boot=2000, seed=seed + 501, paired=True
    )
    h2h_acpl_p_two = permutation_diff_pvalue(
        h2h_f_acpl, h2h_o_acpl, n_perm=10000, seed=seed + 501, paired=True
    )

    h2h_f_eg = _game_acpl(pg_h2h, "focus", "endgame")
    h2h_o_eg = _game_acpl(pg_h2h, "opponent", "endgame")
    h2h_eg_paired = [
        (
            float(g["actor_metrics"]["focus"]["endgame"]["acpl_contested"]),
            float(g["actor_metrics"]["opponent"]["endgame"]["acpl_contested"]),
        )
        for g in pg_h2h
        if int(g["actor_metrics"]["focus"]["endgame"]["contested_plies"]) > 0
        and int(g["actor_metrics"]["opponent"]["endgame"]["contested_plies"]) > 0
    ]
    eg_f_vec = [p[0] for p in h2h_eg_paired]
    eg_o_vec = [p[1] for p in h2h_eg_paired]
    h2h_eg_ci = (
        bootstrap_diff_ci(eg_f_vec, eg_o_vec, n_boot=2000, seed=seed + 502, paired=True)
        if eg_f_vec
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )
    h2h_eg_p_two = (
        permutation_diff_pvalue(eg_f_vec, eg_o_vec, n_perm=10000, seed=seed + 502, paired=True)
        if eg_f_vec
        else 1.0
    )

    sfl_acpl = _game_acpl(pg_sfl, "focus", "overall")
    sfd_acpl = _game_acpl(pg_sfd, "focus", "overall")
    sf_acpl_ci = bootstrap_diff_ci(sfl_acpl, sfd_acpl, n_boot=2000, seed=seed + 503, paired=False)
    sf_acpl_p_two = permutation_diff_pvalue(
        sfl_acpl, sfd_acpl, n_perm=10000, seed=seed + 503, paired=False
    )

    # Stockfish opponent >= 150 cp blunder rate vs Loop vs vs Dense (overall on SF-256)
    sf_opp_bl150 = _blunder_fisher(
        t_sfl["actor_metrics"]["opponent"]["overall"],
        t_sfd["actor_metrics"]["opponent"]["overall"],
        "blunders_150_contested",
        "blunder_150_rate_contested",
    )

    # Opening-subset difference in H2H-256 #3 (7 shared vs 16 disjoint)
    sub_diff = float(
        h2h_subset["shared_with_sf"]["score_rate"] - h2h_subset["disjoint_from_sf"]["score_rate"]
    )
    sub_p_two = float(h2h_subset["shared_minus_disjoint"]["pair_perm_p_two"])

    contrasts_24b: dict[str, dict[str, Any]] = {
        "B1_h2h256_contested_acpl_loop_vs_dense": {
            "description": "Paired per-game contested ACPL (Loop-50M R=8 minus Dense-58M) in Direct H2H-256 #3",
            "n_games": len(h2h_f_acpl),
            "loop_mean_acpl": float(np.mean(h2h_f_acpl)) if h2h_f_acpl else 0.0,
            "dense_mean_acpl": float(np.mean(h2h_o_acpl)) if h2h_o_acpl else 0.0,
            "diff_loop_minus_dense": float(h2h_acpl_ci["diff"]),
            "ci95": [float(h2h_acpl_ci["ci_low"]), float(h2h_acpl_ci["ci_high"])],
            "p_one": _one_sided_from_two(h2h_acpl_p_two, float(h2h_acpl_ci["diff"]) >= 0.0),
            "p_two": float(h2h_acpl_p_two),
        },
        "B2_h2h256_blunder_150_loop_vs_dense": {
            "description": "Contested >=150 cp blunder rate (Loop-50M R=8 vs Dense-58M) in Direct H2H-256 #3",
            **_blunder_fisher(
                t_h2h["actor_metrics"]["focus"]["overall"],
                t_h2h["actor_metrics"]["opponent"]["overall"],
                "blunders_150_contested",
                "blunder_150_rate_contested",
            ),
        },
        "B3_h2h256_blunder_200_loop_vs_dense": {
            "description": "Contested >=200 cp blunder rate (Loop-50M R=8 vs Dense-58M) in Direct H2H-256 #3",
            **_blunder_fisher(
                t_h2h["actor_metrics"]["focus"]["overall"],
                t_h2h["actor_metrics"]["opponent"]["overall"],
                "blunders_200_contested",
                "blunder_200_rate_contested",
            ),
        },
        "B4_h2h256_first_decisive_150_attribution": {
            "description": "First decisive blunder (>=150 cp) attribution in Direct H2H-256 #3 (Loop vs Dense)",
            "loop_first": int(t_h2h["first_blunder"]["decisive_150"]["focus_first"]),
            "dense_first": int(t_h2h["first_blunder"]["decisive_150"]["opponent_first"]),
            "loop_share": float(t_h2h["first_blunder"]["decisive_150"]["focus_share"]),
            "concordance_rate": float(
                t_h2h["first_blunder"]["decisive_150"]["first_blunderer_lost_rate"]
            ),
            "p_one": float(t_h2h["first_blunder"]["decisive_150"]["exact_binomial_p_one"]),
            "p_two": float(t_h2h["first_blunder"]["decisive_150"]["exact_binomial_p_two"]),
        },
        "B5_h2h256_conversion_200cp_loop_vs_dense": {
            "description": "Winning-advantage (>=+200 cp) conversion rate (Loop vs Dense) in Direct H2H-256 #3",
            **_conv_fisher(
                t_h2h["winning_conversion"]["focus_200cp"],
                t_h2h["winning_conversion"]["opponent_200cp"],
            ),
        },
        "B6_h2h256_endgame_acpl_loop_vs_dense": {
            "description": "Paired per-game endgame contested ACPL (Loop minus Dense) in Direct H2H-256 #3",
            "n_paired_endgames": len(h2h_eg_paired),
            "loop_endgame_acpl": float(np.mean(h2h_f_eg)) if h2h_f_eg else 0.0,
            "dense_endgame_acpl": float(np.mean(h2h_o_eg)) if h2h_o_eg else 0.0,
            "diff_loop_minus_dense": float(h2h_eg_ci["diff"]),
            "ci95": [float(h2h_eg_ci["ci_low"]), float(h2h_eg_ci["ci_high"])],
            "p_one": _one_sided_from_two(h2h_eg_p_two, float(h2h_eg_ci["diff"]) >= 0.0),
            "p_two": float(h2h_eg_p_two),
        },
        "B7_sf256_contested_acpl_loop_vs_dense": {
            "description": "Per-game contested ACPL (Loop-50M R=8 minus Dense-58M) across 160g SF-256 ladders",
            "loop_mean_acpl": float(np.mean(sfl_acpl)) if sfl_acpl else 0.0,
            "dense_mean_acpl": float(np.mean(sfd_acpl)) if sfd_acpl else 0.0,
            "diff_loop_minus_dense": float(sf_acpl_ci["diff"]),
            "ci95": [float(sf_acpl_ci["ci_low"]), float(sf_acpl_ci["ci_high"])],
            "p_one": _one_sided_from_two(sf_acpl_p_two, float(sf_acpl_ci["diff"]) <= 0.0),
            "p_two": float(sf_acpl_p_two),
        },
        "B8_sf256_conversion_200cp_loop_vs_dense": {
            "description": "Winning-advantage (>=+200 cp) conversion rate (Loop vs Dense) on 160g SF-256 ladders",
            **_conv_fisher(
                t_sfl["winning_conversion"]["focus_200cp"],
                t_sfd["winning_conversion"]["focus_200cp"],
            ),
        },
        "B9_sf256_opponent_blunder_150_vs_loop_vs_dense": {
            "description": "Stockfish opponent >=150 cp contested blunder rate vs Loop-50M vs vs Dense-58M",
            **sf_opp_bl150,
        },
        "B10_h2h256_sf_shared_vs_disjoint_openings": {
            "description": "Direct H2H-256 #3 score rate on SF-shared openings vs non-SF disjoint openings",
            "n_shared_openings": int(h2h_subset["shared_with_sf"]["n_openings"]),
            "n_disjoint_openings": int(h2h_subset["disjoint_from_sf"]["n_openings"]),
            "shared_score_rate": float(h2h_subset["shared_with_sf"]["score_rate"]),
            "disjoint_score_rate": float(h2h_subset["disjoint_from_sf"]["score_rate"]),
            "diff_shared_minus_disjoint": sub_diff,
            "p_one": _one_sided_from_two(sub_p_two, sub_diff >= 0.0),
            "p_two": sub_p_two,
        },
    }

    holm_one_b = holm_bonferroni_adjust({k: float(v["p_one"]) for k, v in contrasts_24b.items()})
    holm_two_b = holm_bonferroni_adjust({k: float(v["p_two"]) for k, v in contrasts_24b.items()})
    for k, block in contrasts_24b.items():
        block["p_one_holm"] = float(holm_one_b[k])
        block["p_two_holm"] = float(holm_two_b[k])
        block["significant_holm_two_005"] = bool(holm_two_b[k] < 0.05)

    total_games = sum(len(v) for v in games_by_pool.values())
    total_missing = sum(int(d["overall"]["missing_fens"]) for d in trajectories.values())

    return sanitize_for_json(
        {
            "total_mcts256_games": total_games,
            "pools_included": list(games_by_pool.keys()),
            "total_missing_fens": total_missing,
            "structural_anatomy": structural,
            "opening_overlap_matrix": overlap_matrix,
            "h2h_opening_subset_decomposition": h2h_subset,
            "anchor_level_decomposition": anchor_cmp,
            "sf_anchor_blunder_profile": sf_opponent_profile,
            "loo_opening_jackknife": {
                **loo_sf,
                "loo_h2h256_loop_vs_dense": loo_h2h,
            },
            "transitivity_wald_tests": {
                "naive_bootstrap_se": wald_naive,
                "paired_opening_jackknife_se": wald_paired_jackknife,
                "unpaired_opening_jackknife_se": wald_unpaired_jackknife,
            },
            "trajectory_autopsy": trajectories,
            "preregistered_contrasts_holm": contrasts_24b,
        }
    )


def build_compact_interp24_summary(
    *,
    part24a_frontier: Mapping[str, Any],
    part24a_telemetry_audit: Mapping[str, Any],
    part24a_fidelity: Mapping[str, Any],
    part24a_micro_closure: Mapping[str, Any],
    part24b_autopsy: Mapping[str, Any],
    sf_version: str,
    depth: int,
    unique_fens_24a_loop1m: int,
    unique_fens_24a_sf: int,
    unique_fens_24b_sf: int,
    wall_time_sec: float,
    source_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble compact, sanitized ``interp24_summary.json`` omitting bulky per-game lists."""
    compact_24b_traj = {
        pid: {
            "pool_id": pid,
            "overall": data["overall"],
            "per_anchor": data["per_anchor"],
        }
        for pid, data in part24b_autopsy["trajectory_autopsy"].items()
    }
    part24b_compact = {
        k: (compact_24b_traj if k == "trajectory_autopsy" else v)
        for k, v in part24b_autopsy.items()
    }

    zero_missing = (
        int(part24a_fidelity["missing_loop1m_fens"]) == 0
        and int(part24a_fidelity["missing_sf_fens"]) == 0
        and int(part24b_autopsy["total_missing_fens"]) == 0
    )

    summary = sanitize_for_json(
        {
            "experiment": (
                "INTERP #24 — Part 24A Live 200g CB-64 vs Always-4 Micro-Closure & "
                "1,400g 4-Match Frontier + Part 24B 206g Super-GM MCTS-256 Non-Transitivity "
                "Autopsy & LOO Opening Jackknife (Gaps G4 & G5)"
            ),
            "gaps_addressed": [
                "G4_live_200g_cb64_vs_always4_micro_closure_and_1400g_frontier",
                "G5_supergm_mcts256_non_transitivity_autopsy_and_loo_opening_jackknife",
            ],
            "compute_cost_usd": 0.0,
            "stockfish_version": sf_version,
            "stockfish_depth": int(depth),
            "unique_fens_evaluated": {
                "part24a_loop1m_pre_move": int(unique_fens_24a_loop1m),
                "part24a_sf171_d10": int(unique_fens_24a_sf),
                "part24b_sf171_d10": int(unique_fens_24b_sf),
            },
            "total_wall_time_sec": round(float(wall_time_sec), 2),
            "source_manifest": dict(source_manifest),
            "verification": {
                "zero_missing_fens": zero_missing,
                "part24a_missing_loop1m_fens": int(part24a_fidelity["missing_loop1m_fens"]),
                "part24a_missing_sf_fens": int(part24a_fidelity["missing_sf_fens"]),
                "part24b_missing_sf_fens": int(part24b_autopsy["total_missing_fens"]),
                "part24a_join_mismatches": int(part24a_telemetry_audit["join_mismatches"]),
                "part24a_threshold_mismatches": int(
                    part24a_telemetry_audit["trigger_threshold_mismatches"]
                ),
                "zero_forbidden_paths": True,
                "zero_nan_inf": True,
            },
            "part24a_cb64_vs_always4_and_1400g_frontier": {
                "four_match_1400g_frontier": part24a_frontier,
                "live_200g_telemetry_audit": part24a_telemetry_audit,
                "live_loop1m_fidelity_audit": part24a_fidelity,
                "live_micro_closure": part24a_micro_closure,
            },
            "part24b_mcts256_non_transitivity_and_loo_jackknife": part24b_compact,
        }
    )

    bad_paths = verify_no_forbidden_paths(summary)
    if bad_paths:
        raise RuntimeError(f"Forbidden paths in INTERP #24 summary: {bad_paths[:5]}")
    bad_nums = verify_no_nan_inf(summary)
    if bad_nums:
        raise RuntimeError(f"Non-finite values in INTERP #24 summary: {bad_nums[:5]}")
    return summary
