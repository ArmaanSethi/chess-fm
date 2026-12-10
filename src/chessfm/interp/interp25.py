"""INTERP #25: Live Stockfish 17.1 d=10 Mechanistic Autopsy of 300g Zero-Gradient Plato's Key 1M H2H.

Pure, deterministic, float64-based analysis library closing NeurIPS Area Chair Gap ``G3``
mechanistically at ``$0.00`` local CPU compute. Given the ``300`` strict-FIDE H2H games
(``24,213`` plies across ``3 x 100g`` color-balanced matches: Match 1 ``Entropy-Procrustes``,
Match 2 ``Random-Procrustes``, Match 3 ``Entropy-Haar``), their exact per-ply JSONL telemetry,
and precomputed Stockfish 17.1 ``depth=10`` FEN4 evaluations (covering every pre-move FEN4,
played post-move FEN4, AND every counterfactual ``m_native`` post-move FEN4 on overridden plies),
this module quantifies four core scientific questions:

1. **Unconfounded Per-Override Counterfactual Anatomy (Procrustes vs. Haar)**:
   On every triggered ply where the zero-gradient graft changed ``LoopChess-1M``'s move
   (``overrode_move == True``), evaluates ``ΔCP_override = CP_loss(m_native) - CP_loss(m_grafted)``
   (positive = graft improved the move), ``>= 150/200/300 cp`` blunder rescue vs. collateral
   blunder injection, net blunder reduction, exact McNemar / paired sign-flip permutation tests,
   and 2K bootstrap 95% CIs across Matches 1, 2, and 3.
2. **Confident-Blunder Rescue Stratification (Why Random-Gated Procrustes Matched/Beat Entropy-Gated)**:
   Stratifies Match 2 (``Random-Procrustes``, ``+66.82`` Elo, ``SPRT = +5.06``) triggered plies
   strictly into the **Confident Zone** (``H < tau_H = 1.480528``, never touched by Entropy-Gated
   Match 1) vs. the **Uncertain Zone** (``H >= tau_H``), and across 4 empirical entropy quartiles
   (``Q1..Q4``), directly testing whether zero-gradient Procrustes SLERP rescues confident
   low-entropy blunders with tiny collateral damage (closing the loop with ``INTERP #13A``'s
   Task-Regime Inversion).
3. **Full-Game Contested ACPL, Blunder Rate, Phase & Winning Conversion (``>= +200 cp``)**:
   Compares Grafted Arm A vs. Native ``LoopChess-1M`` Arm B across all three matches on contested
   ACPL (``|eval| <= 300 cp``), ``>= 150/200/300 cp`` blunder rates, Opening/Middlegame/Endgame
   phases, first decisive blunder (``>= 150 cp`` / ``>= 200 cp``) attribution & concordance, and
   ``>= +200 cp`` / ``>= +300 cp`` winning-advantage conversion.
4. **Static-to-Live Reconciliation (``INTERP #18A`` vs. Live ``300g`` H2H) & Pre-Registered
   Holm-Bonferroni Suite (``C1..C8``)**:
   Reconciles ``INTERP #18A``'s static ``bench200`` ``SLERP α=0.4`` gain (``-5.73 cp`` vs. Native,
   ``-16.85 cp`` vs. Haar) with live per-trigger and per-move ACPL deltas, and runs the 8-contrast
   pre-registered Holm-Bonferroni family (``C1..C8``).

All functions are engine-free (accepting ``eval_white_by_fen4`` maps) and strictly avoid
``claim_draw=True``, devbox absolute paths, and NaN/Inf values.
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

from chessfm.data_generation.phase_sampler import GamePhase
from chessfm.interp.interp20 import (
    CONTESTED_EVAL_CAP,
    CP_CLIP,
    PHASES,
    bootstrap_diff_ci,
    bootstrap_proportion_ci,
    canonical_fen4,
    classify_board_phase,
    classify_strict_fide_termination,
    exact_binomial_two_sided,
    exact_fisher_two_sided,
    holm_bonferroni_adjust,
    score_from_result,
)
from chessfm.interp.interp21 import paired_permutation_diff_pvalue
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.latent_safety import sanitize_for_json

# Calibrated policy-entropy threshold from INTERP #22A fitted_transforms.npz
TAU_H_CALIB: float = 1.480527585386259
BLUNDER_THRESHOLDS_CP: tuple[float, ...] = (150.0, 200.0, 300.0)

MATCH_1_ID: str = "match1_zg1b_entropy_slerp_vs_native"
MATCH_2_ID: str = "match2_random_gated_slerp_vs_native"
MATCH_3_ID: str = "match3_haar_entropy_slerp_vs_native"

MATCH_ORDER: tuple[str, str, str] = (MATCH_1_ID, MATCH_2_ID, MATCH_3_ID)

MATCH_META: dict[str, dict[str, Any]] = {
    MATCH_1_ID: {
        "short_name": "Match 1: Entropy-Procrustes (ZG-1B SLERP a=0.4) vs Native Loop-1M",
        "mode": "entropy_procrustes",
        "player_a_id": "zg1b_entropy_slerp_a04",
        "player_b_id": "native_loop1m_r8",
        "pgn_arm_a_token": "ZG1B-EntropyGated-SLERP",
        "entropy_gated": True,
    },
    MATCH_2_ID: {
        "short_name": "Match 2: Random-Procrustes (Matched-Rate SLERP a=0.4) vs Native Loop-1M",
        "mode": "random_procrustes",
        "player_a_id": "random_gated_slerp_a04",
        "player_b_id": "native_loop1m_r8",
        "pgn_arm_a_token": "RandomGated-SLERP",
        "entropy_gated": False,
    },
    MATCH_3_ID: {
        "short_name": "Match 3: Entropy-Haar (3-Seed SLERP a=0.4) vs Native Loop-1M",
        "mode": "entropy_haar3",
        "player_a_id": "haar3_entropy_slerp_a04",
        "player_b_id": "native_loop1m_r8",
        "pgn_arm_a_token": "Haar3Seed-EntropyGated-SLERP",
        "entropy_gated": True,
    },
}

# Verified INTERP #18A static bench200 (N=200, SF17.1 d=12, 100% trigger rate) reference metrics
DEFAULT_INTERP18A_STATIC: dict[str, float] = {
    "n_positions": 200.0,
    "native_loop_1m_acpl": 36.50,
    "platonic_1m_slerp_a04_acpl": 30.77,
    "haar_1m_ctrl_a04_acpl": 47.61666666666667,
    "procrustes_minus_native_cp": -5.73,
    "procrustes_minus_haar_cp": -16.846666666666668,
    "haar_minus_native_cp": 11.116666666666667,
}

ArmRole = Literal["grafted", "native"]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlyTelemetryRow:
    """Single row from a live ``INTERP #22A`` per-ply JSONL telemetry log."""

    match_id: str
    pair_idx: int
    round_str: str
    ply: int
    side_to_move: str
    player_id: str
    triggered: bool
    policy_entropy: float | None
    native_move_uci: str
    move_uci: str
    move_changed: bool
    donor_calls: int
    elapsed_ms: float


@dataclass(frozen=True)
class PlatosParsedGame:
    """Immutable, strictly replayed strict-FIDE game from ``INTERP #22A``."""

    match_id: str
    game_id: str
    pair_idx: int
    round_str: str
    white: str
    black: str
    arm_a_color: Literal["white", "black"]
    arm_a_score: float
    result_str: str
    termination: str
    opening_fen4: str
    plies: int
    final_phase: GamePhase
    pre_move_fen4: tuple[str, ...]
    pre_move_full_fen: tuple[str, ...]
    post_move_fen4: tuple[str, ...]
    post_move_full_fen: tuple[str, ...]
    post_move_terminal_eval_white: tuple[float | None, ...]
    phase_trajectory: tuple[GamePhase, ...]
    moves_uci: tuple[str, ...]
    mover_is_arm_a: tuple[bool, ...]
    mover_is_white: tuple[bool, ...]


@dataclass(frozen=True)
class PlatosPlyRecord:
    """Evaluated per-ply record combining PGN state, telemetry, and SF17.1 d=10 evals."""

    match_id: str
    game_id: str
    pair_idx: int
    round_str: str
    ply_idx: int
    arm: ArmRole
    mover_is_white: bool
    phase: GamePhase
    pre_fen4: str
    v_before_mover_cp: float
    v_after_played_mover_cp: float
    v_after_native_mover_cp: float
    is_contested: bool
    triggered: bool
    policy_entropy: float | None
    native_move_uci: str
    played_move_uci: str
    overrode_move: bool
    cp_loss_native: float
    cp_loss_played: float
    delta_cp_override: float
    delta_eval_raw: float
    donor_calls: int
    elapsed_ms: float


# ---------------------------------------------------------------------------
# Small pure statistical helpers
# ---------------------------------------------------------------------------


def _terminal_eval_white(board: chess.Board) -> float | None:
    """Return exact terminal White-POV eval in centipawns, or ``None`` if non-terminal."""
    if board.is_checkmate():
        return -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0
    return None


def _one_sided_from_two_sided(p_two: float, favorable: bool) -> float:
    """Convert a symmetric two-sided p-value into a directional one-sided p-value."""
    p_clamped = max(0.0, min(1.0, float(p_two)))
    if favorable:
        return min(1.0, 0.5 * p_clamped)
    return min(1.0, max(0.0, 1.0 - 0.5 * p_clamped))


def _exact_mcnemar_test(n_rescued: int, n_harmed: int) -> dict[str, float | int]:
    """Exact binomial McNemar test on discordant pairs ``(n_rescued, n_harmed)``."""
    discordant = int(n_rescued) + int(n_harmed)
    if discordant == 0:
        return {
            "n_discordant": 0,
            "p_one_rescue_gt_harm": 1.0,
            "p_one_harm_gt_rescue": 1.0,
            "p_two": 1.0,
        }
    p_two = float(exact_binomial_two_sided(int(n_rescued), discordant, 0.5))
    # Compute exact upper-tail P(Bin(n, 0.5) >= k) cleanly via log-sum of binomial terms
    denom = float(discordant) * math.log(2.0)

    def _upper_tail(k: int) -> float:
        if k <= 0:
            return 1.0
        if k > discordant:
            return 0.0
        total = 0.0
        for j in range(k, discordant + 1):
            log_p = (
                math.lgamma(discordant + 1)
                - math.lgamma(j + 1)
                - math.lgamma(discordant - j + 1)
                - denom
            )
            total += math.exp(log_p)
        return min(1.0, max(0.0, total))

    return {
        "n_discordant": discordant,
        "p_one_rescue_gt_harm": float(_upper_tail(int(n_rescued))),
        "p_one_harm_gt_rescue": float(_upper_tail(int(n_harmed))),
        "p_two": p_two,
    }


def _two_sample_perm_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Deterministic two-sample permutation test returning both ``p_one`` and ``p_two``."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    nx = int(ax.size)
    ny = int(ay.size)
    if nx == 0 or ny == 0:
        return {
            "n_x": nx,
            "n_y": ny,
            "mean_x": float(np.mean(ax)) if nx > 0 else 0.0,
            "mean_y": float(np.mean(ay)) if ny > 0 else 0.0,
            "diff": 0.0,
            "p_one_x_gt_y": 1.0,
            "p_one_x_lt_y": 1.0,
            "p_two": 1.0,
        }
    mean_x = float(np.mean(ax))
    mean_y = float(np.mean(ay))
    obs = mean_x - mean_y
    pooled = np.concatenate([ax, ay])
    total_sum = float(np.sum(pooled))
    rng = np.random.default_rng(seed)
    n_tot = nx + ny

    ge_gt = 0
    ge_lt = 0
    ge_two = 0
    eps = 1e-12
    for _ in range(int(n_perm)):
        idx = rng.choice(n_tot, size=nx, replace=False)
        sx = float(np.sum(pooled[idx]))
        diff = (sx / nx) - ((total_sum - sx) / ny)
        if diff >= obs - eps:
            ge_gt += 1
        if diff <= obs + eps:
            ge_lt += 1
        if abs(diff) >= abs(obs) - eps:
            ge_two += 1

    denom = float(int(n_perm) + 1)
    return {
        "n_x": nx,
        "n_y": ny,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "diff": float(obs),
        "p_one_x_gt_y": float((ge_gt + 1) / denom),
        "p_one_x_lt_y": float((ge_lt + 1) / denom),
        "p_two": float((ge_two + 1) / denom),
    }


def _spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pure NumPy Spearman rank correlation (average ties) without SciPy."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0

    def _rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr, kind="mergesort")
        sorted_arr = arr[order]
        ranks = np.empty(arr.size, dtype=np.float64)
        i = 0
        while i < arr.size:
            j = i + 1
            while j < arr.size and sorted_arr[j] == sorted_arr[i]:
                j += 1
            avg_rank = 0.5 * (i + j - 1) + 1.0
            ranks[order[i:j]] = avg_rank
            i = j
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(dx * dy) / denom)


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pure NumPy Pearson correlation returning 0.0 on constant arrays."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    dx = x - np.mean(x)
    dy = y - np.mean(y)
    denom = float(math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy))))
    if denom <= 1e-15:
        return 0.0
    return float(np.sum(dx * dy) / denom)


# ---------------------------------------------------------------------------
# PGN & Telemetry ingestion + FEN4 collection
# ---------------------------------------------------------------------------


def parse_match_pgn_and_telemetry(
    pgn_path: str | Path,
    jsonl_path: str | Path,
    *,
    match_id: str,
    tau_h: float = TAU_H_CALIB,
    max_plies: int = 400,
) -> tuple[list[PlatosParsedGame], dict[tuple[int, str, int], PlyTelemetryRow], dict[str, Any]]:
    """Replay strict-FIDE PGN and perform exact 1-to-1 join with JSONL telemetry."""
    if match_id not in MATCH_META:
        raise ValueError(f"Unknown match_id {match_id!r}; expected one of {MATCH_ORDER}")
    meta = MATCH_META[match_id]
    player_a_id = str(meta["player_a_id"])
    pgn_arm_a_token = str(meta["pgn_arm_a_token"])
    entropy_gated = bool(meta["entropy_gated"])

    telemetry: dict[tuple[int, str, int], PlyTelemetryRow] = {}
    duplicate_jsonl_keys = 0
    move_changed_mismatches = 0
    untriggered_overrides = 0
    entropy_gate_mismatches = 0
    null_entropy_arm_a = 0

    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = (int(obj["pair_idx"]), str(obj["round"]), int(obj["ply"]))
            if key in telemetry:
                duplicate_jsonl_keys += 1
            ent_raw = obj.get("policy_entropy")
            ent_val = float(ent_raw) if ent_raw is not None else None
            row = PlyTelemetryRow(
                match_id=str(obj.get("match_id", match_id)),
                pair_idx=key[0],
                round_str=key[1],
                ply=key[2],
                side_to_move=str(obj["side_to_move"]),
                player_id=str(obj["player_id"]),
                triggered=bool(obj["triggered"]),
                policy_entropy=ent_val,
                native_move_uci=str(obj["native_move_uci"]),
                move_uci=str(obj["move_uci"]),
                move_changed=bool(obj["move_changed"]),
                donor_calls=int(obj.get("donor_calls", 0)),
                elapsed_ms=float(obj.get("elapsed_ms", 0.0)),
            )
            telemetry[key] = row
            if (row.move_uci != row.native_move_uci) != row.move_changed:
                move_changed_mismatches += 1
            if (not row.triggered) and row.move_changed:
                untriggered_overrides += 1
            if row.player_id == player_a_id:
                if row.policy_entropy is None:
                    null_entropy_arm_a += 1
                elif entropy_gated:
                    expected_trig = row.policy_entropy >= float(tau_h) - 1e-12
                    if row.triggered != expected_trig:
                        entropy_gate_mismatches += 1

    games: list[PlatosParsedGame] = []
    pgn_missing_telemetry = 0
    pgn_move_mismatches = 0
    pgn_arm_mismatches = 0
    illegal_moves = 0
    total_pgn_plies = 0

    with Path(pgn_path).open("r", encoding="utf-8") as pgn_fh:
        g_idx = 0
        while True:
            game = chess.pgn.read_game(pgn_fh)
            if game is None:
                break
            g_idx += 1
            headers = game.headers
            white = str(headers.get("White", "")).strip()
            black = str(headers.get("Black", "")).strip()
            w_is_a = pgn_arm_a_token in white
            b_is_a = pgn_arm_a_token in black
            if w_is_a == b_is_a:
                raise ValueError(
                    f"Ambiguous Arm A token {pgn_arm_a_token!r} in {match_id} "
                    f"White={white!r}, Black={black!r}"
                )
            arm_a_color: Literal["white", "black"] = "white" if w_is_a else "black"
            arm_a_chess_color = chess.WHITE if w_is_a else chess.BLACK
            pair_idx = int(headers.get("PairIndex", "0"))
            round_str = str(headers.get("Round", f"{pair_idx + 1}.1")).strip()
            result_str = str(headers.get("Result", "")).strip()
            arm_a_score = score_from_result(result_str, arm_a_color)

            board = game.board()
            opening_fen4 = canonical_fen4(board.fen())
            pre_f4: list[str] = []
            pre_full: list[str] = []
            post_f4: list[str] = []
            post_full: list[str] = []
            post_term: list[float | None] = []
            phases: list[GamePhase] = []
            moves_uci: list[str] = []
            mover_is_a: list[bool] = []
            mover_is_w: list[bool] = []

            ply_num = 0
            for mv in game.mainline_moves():
                if mv not in board.legal_moves:
                    illegal_moves += 1
                    raise ValueError(
                        f"Illegal move {mv.uci()} in {match_id} pair={pair_idx} ply={ply_num + 1}"
                    )
                ply_num += 1
                total_pgn_plies += 1
                is_a = board.turn == arm_a_chess_color
                is_w = board.turn == chess.WHITE
                pre_fen = board.fen()
                pre_f4.append(canonical_fen4(pre_fen))
                pre_full.append(pre_fen)
                phases.append(classify_board_phase(board))
                moves_uci.append(mv.uci())
                mover_is_a.append(is_a)
                mover_is_w.append(is_w)

                trow = telemetry.get((pair_idx, round_str, ply_num))
                if trow is None:
                    pgn_missing_telemetry += 1
                else:
                    if trow.move_uci != mv.uci():
                        pgn_move_mismatches += 1
                    if (trow.player_id == player_a_id) != is_a:
                        pgn_arm_mismatches += 1

                board.push(mv)
                p_fen = board.fen()
                post_f4.append(canonical_fen4(p_fen))
                post_full.append(p_fen)
                post_term.append(_terminal_eval_white(board))

            termination = classify_strict_fide_termination(board, ply_num, max_plies=max_plies)
            games.append(
                PlatosParsedGame(
                    match_id=match_id,
                    game_id=f"{match_id}:pair{pair_idx}:r{round_str}",
                    pair_idx=pair_idx,
                    round_str=round_str,
                    white=white,
                    black=black,
                    arm_a_color=arm_a_color,
                    arm_a_score=arm_a_score,
                    result_str=result_str,
                    termination=termination,
                    opening_fen4=opening_fen4,
                    plies=ply_num,
                    final_phase=classify_board_phase(board),
                    pre_move_fen4=tuple(pre_f4),
                    pre_move_full_fen=tuple(pre_full),
                    post_move_fen4=tuple(post_f4),
                    post_move_full_fen=tuple(post_full),
                    post_move_terminal_eval_white=tuple(post_term),
                    phase_trajectory=tuple(phases),
                    moves_uci=tuple(moves_uci),
                    mover_is_arm_a=tuple(mover_is_a),
                    mover_is_white=tuple(mover_is_w),
                )
            )

    audit = {
        "match_id": match_id,
        "games_parsed": len(games),
        "pgn_total_plies": total_pgn_plies,
        "jsonl_rows": len(telemetry),
        "duplicate_jsonl_keys": duplicate_jsonl_keys,
        "pgn_missing_telemetry": pgn_missing_telemetry,
        "pgn_move_mismatches": pgn_move_mismatches,
        "pgn_arm_mismatches": pgn_arm_mismatches,
        "move_changed_mismatches": move_changed_mismatches,
        "untriggered_overrides": untriggered_overrides,
        "entropy_gate_mismatches": entropy_gate_mismatches,
        "null_entropy_arm_a": null_entropy_arm_a,
        "illegal_moves": illegal_moves,
        "all_checks_passed": (
            duplicate_jsonl_keys == 0
            and pgn_missing_telemetry == 0
            and pgn_move_mismatches == 0
            and pgn_arm_mismatches == 0
            and move_changed_mismatches == 0
            and untriggered_overrides == 0
            and entropy_gate_mismatches == 0
            and null_entropy_arm_a == 0
            and illegal_moves == 0
            and total_pgn_plies == len(telemetry)
        ),
    }
    return games, telemetry, audit


def collect_unique_sf_fens(
    games_by_match: Mapping[str, Sequence[PlatosParsedGame]],
    telemetry_by_match: Mapping[str, Mapping[tuple[int, str, int], PlyTelemetryRow]],
) -> dict[str, str]:
    """Collect every unique non-terminal pre-move, played post-move, and counterfactual FEN4."""
    unique: dict[str, str] = {}
    for mid, games in games_by_match.items():
        tmap = telemetry_by_match[mid]
        for g in games:
            for idx in range(g.plies):
                pre_f4 = g.pre_move_fen4[idx]
                pre_full = g.pre_move_full_fen[idx]
                if pre_f4 not in unique:
                    bd = chess.Board(pre_full)
                    if _terminal_eval_white(bd) is None:
                        unique[pre_f4] = pre_full
                if g.post_move_terminal_eval_white[idx] is None:
                    p_f4 = g.post_move_fen4[idx]
                    if p_f4 not in unique:
                        unique[p_f4] = g.post_move_full_fen[idx]
                trow = tmap.get((g.pair_idx, g.round_str, idx + 1))
                if trow is not None and trow.move_changed:
                    bd_cf = chess.Board(pre_full)
                    mv_nat = chess.Move.from_uci(trow.native_move_uci)
                    if mv_nat not in bd_cf.legal_moves:
                        raise ValueError(
                            f"Illegal counterfactual native move {trow.native_move_uci!r} "
                            f"at {g.game_id} ply={idx + 1}"
                        )
                    bd_cf.push(mv_nat)
                    if _terminal_eval_white(bd_cf) is None:
                        cf_full = bd_cf.fen()
                        cf_f4 = canonical_fen4(cf_full)
                        if cf_f4 not in unique:
                            unique[cf_f4] = cf_full
    return unique


def build_match_ply_records(
    games: Sequence[PlatosParsedGame],
    telemetry: Mapping[tuple[int, str, int], PlyTelemetryRow],
    eval_white_by_fen4: Mapping[str, float],
    *,
    match_id: str,
    contested_cap_cp: float = CONTESTED_EVAL_CAP,
) -> tuple[list[PlatosPlyRecord], dict[str, Any]]:
    """Build evaluated per-ply records (including exact counterfactual ``m_native`` evals)."""
    records: list[PlatosPlyRecord] = []
    missing_sf_pre = 0
    missing_sf_post = 0
    missing_sf_cf = 0
    counterfactual_checked = 0
    counterfactual_terminal = 0

    for g in games:
        for idx in range(g.plies):
            ply_num = idx + 1
            pre_f4 = g.pre_move_fen4[idx]
            v_pre_w = eval_white_by_fen4.get(pre_f4)
            if v_pre_w is None:
                missing_sf_pre += 1
                continue

            if g.post_move_terminal_eval_white[idx] is not None:
                v_play_w = float(g.post_move_terminal_eval_white[idx])
            else:
                v_p = eval_white_by_fen4.get(g.post_move_fen4[idx])
                if v_p is None:
                    missing_sf_post += 1
                    continue
                v_play_w = float(v_p)

            trow = telemetry.get((g.pair_idx, g.round_str, ply_num))
            if trow is None:
                raise KeyError(
                    f"Missing telemetry row for {match_id} pair={g.pair_idx} "
                    f"round={g.round_str} ply={ply_num}"
                )

            if trow.move_changed:
                counterfactual_checked += 1
                bd_cf = chess.Board(g.pre_move_full_fen[idx])
                bd_cf.push(chess.Move.from_uci(trow.native_move_uci))
                cf_term = _terminal_eval_white(bd_cf)
                if cf_term is not None:
                    counterfactual_terminal += 1
                    v_nat_w = float(cf_term)
                else:
                    cf_f4 = canonical_fen4(bd_cf.fen())
                    v_n = eval_white_by_fen4.get(cf_f4)
                    if v_n is None:
                        missing_sf_cf += 1
                        continue
                    v_nat_w = float(v_n)
            else:
                v_nat_w = v_play_w

            is_white = g.mover_is_white[idx]
            sign = 1.0 if is_white else -1.0
            v_before_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_pre_w)))
            v_played_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_play_w)))
            v_native_m = max(-CP_CLIP, min(CP_CLIP, sign * float(v_nat_w)))

            cp_loss_native = max(0.0, v_before_m - v_native_m)
            cp_loss_played = max(0.0, v_before_m - v_played_m)
            # Positive delta_cp_override means the graft improved over m_native!
            delta_cp_override = float(cp_loss_native - cp_loss_played)
            delta_eval_raw = float(v_played_m - v_native_m)

            arm: ArmRole = "grafted" if g.mover_is_arm_a[idx] else "native"
            records.append(
                PlatosPlyRecord(
                    match_id=match_id,
                    game_id=g.game_id,
                    pair_idx=g.pair_idx,
                    round_str=g.round_str,
                    ply_idx=ply_num,
                    arm=arm,
                    mover_is_white=is_white,
                    phase=g.phase_trajectory[idx],
                    pre_fen4=pre_f4,
                    v_before_mover_cp=v_before_m,
                    v_after_played_mover_cp=v_played_m,
                    v_after_native_mover_cp=v_native_m,
                    is_contested=abs(v_before_m) <= float(contested_cap_cp),
                    triggered=trow.triggered,
                    policy_entropy=trow.policy_entropy,
                    native_move_uci=trow.native_move_uci,
                    played_move_uci=trow.move_uci,
                    overrode_move=trow.move_changed,
                    cp_loss_native=cp_loss_native,
                    cp_loss_played=cp_loss_played,
                    delta_cp_override=delta_cp_override,
                    delta_eval_raw=delta_eval_raw,
                    donor_calls=trow.donor_calls,
                    elapsed_ms=trow.elapsed_ms,
                )
            )

    missing_total = missing_sf_pre + missing_sf_post + missing_sf_cf
    audit = {
        "match_id": match_id,
        "records_built": len(records),
        "contested_records": sum(1 for r in records if r.is_contested),
        "counterfactual_overrides_evaluated": counterfactual_checked,
        "counterfactual_terminal_positions": counterfactual_terminal,
        "missing_sf_pre": missing_sf_pre,
        "missing_sf_post": missing_sf_post,
        "missing_sf_cf": missing_sf_cf,
        "missing_sf_total": missing_total,
    }
    return records, audit


# ---------------------------------------------------------------------------
# Core Question 1: Counterfactual Per-Override Anatomy
# ---------------------------------------------------------------------------


def compute_override_anatomy_block(
    rows: Sequence[PlatosPlyRecord],
    *,
    thresholds: Sequence[float] = BLUNDER_THRESHOLDS_CP,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact counterfactual CP gain, blunder rescue, and collateral harm on ``rows``."""
    n = len(rows)
    if n == 0:
        return {
            "n_plies": 0,
            "mean_cp_loss_native": 0.0,
            "mean_cp_loss_grafted": 0.0,
            "mean_delta_cp_override": 0.0,
            "median_delta_cp_override": 0.0,
            "iqr_delta_cp_override": 0.0,
            "std_delta_cp_override": 0.0,
            "mean_delta_eval_raw": 0.0,
            "ci95_delta_cp_override": [0.0, 0.0],
            "std_error_delta_cp_override": 0.0,
            "p_one_graft_better": 1.0,
            "p_one_native_better": 1.0,
            "p_two": 1.0,
            "exact_perm": True,
            "improved_count": 0,
            "worsened_count": 0,
            "tie_count": 0,
            "improved_rate": 0.0,
            "worsened_rate": 0.0,
            "thresholds": {},
        }

    cp_nat = np.array([r.cp_loss_native for r in rows], dtype=np.float64)
    cp_gr = np.array([r.cp_loss_played for r in rows], dtype=np.float64)
    deltas = cp_nat - cp_gr
    raw_deltas = np.array([r.delta_eval_raw for r in rows], dtype=np.float64)

    boot = bootstrap_diff_ci(cp_nat, cp_gr, n_boot=n_boot, seed=seed, paired=True)
    perm = paired_permutation_diff_pvalue(cp_nat, cp_gr, n_permutations=n_perm, seed=seed + 1)

    q25, q50, q75 = np.percentile(deltas, [25.0, 50.0, 75.0])
    improved = int(np.sum(deltas > 1e-9))
    worsened = int(np.sum(deltas < -1e-9))
    ties = n - improved - worsened

    thr_blocks: dict[str, Any] = {}
    for ti, thr in enumerate(thresholds):
        thr_f = float(thr)
        nat_bl = cp_nat >= thr_f
        gr_bl = cp_gr >= thr_f
        n_nat_bl = int(np.sum(nat_bl))
        n_gr_bl = int(np.sum(gr_bl))
        n_nat_safe = n - n_nat_bl
        n_rescued = int(np.sum(nat_bl & ~gr_bl))
        n_collateral = int(np.sum(~nat_bl & gr_bl))
        net_red = n_rescued - n_collateral

        rescue_ci = bootstrap_proportion_ci(
            n_rescued, n_nat_bl, n_boot=n_boot, seed=seed + 10 + 5 * ti
        )
        collat_ci = bootstrap_proportion_ci(
            n_collateral, n_nat_safe, n_boot=n_boot, seed=seed + 11 + 5 * ti
        )
        mcnemar = _exact_mcnemar_test(n_rescued, n_collateral)

        if n_nat_bl > 0:
            net_rate_pt = float(net_red / float(n_nat_bl))
            rng = np.random.default_rng(seed + 12 + 5 * ti)
            idx = rng.integers(0, n, size=(n_boot, n))
            nb_b = np.sum(nat_bl[idx], axis=1).astype(np.float64)
            gb_b = np.sum(gr_bl[idx], axis=1).astype(np.float64)
            net_b = np.where(nb_b > 0.0, (nb_b - gb_b) / np.maximum(nb_b, 1.0), 0.0)
            net_lo, net_hi = np.percentile(net_b, [2.5, 97.5])
        else:
            net_rate_pt, net_lo, net_hi = 0.0, 0.0, 0.0

        thr_blocks[f"{int(thr_f)}cp"] = {
            "threshold_cp": thr_f,
            "n_native_blunders": n_nat_bl,
            "n_grafted_blunders": n_gr_bl,
            "native_blunder_rate": float(n_nat_bl / float(n)),
            "grafted_blunder_rate": float(n_gr_bl / float(n)),
            "n_rescued": n_rescued,
            "n_collateral_injected": n_collateral,
            "net_blunder_reduction": int(net_red),
            "rescue_rate_given_native_blunder": float(rescue_ci["rate"]),
            "rescue_rate_ci95": [float(rescue_ci["ci_low"]), float(rescue_ci["ci_high"])],
            "collateral_rate_given_native_safe": float(collat_ci["rate"]),
            "collateral_rate_ci95": [float(collat_ci["ci_low"]), float(collat_ci["ci_high"])],
            "net_blunder_reduction_rate": float(net_rate_pt),
            "net_blunder_reduction_rate_ci95": [float(net_lo), float(net_hi)],
            "rescue_to_collateral_ratio": (
                float(n_rescued / float(n_collateral)) if n_collateral > 0 else None
            ),
            "mcnemar": mcnemar,
        }

    return {
        "n_plies": n,
        "mean_cp_loss_native": float(np.mean(cp_nat)),
        "mean_cp_loss_grafted": float(np.mean(cp_gr)),
        "mean_delta_cp_override": float(np.mean(deltas)),
        "median_delta_cp_override": float(q50),
        "iqr_delta_cp_override": float(q75 - q25),
        "std_delta_cp_override": float(np.std(deltas, ddof=1)) if n > 1 else 0.0,
        "mean_delta_eval_raw": float(np.mean(raw_deltas)),
        "ci95_delta_cp_override": [float(boot["ci_low"]), float(boot["ci_high"])],
        "std_error_delta_cp_override": float(boot["std_error"]),
        "p_one_graft_better": float(perm["p_one_sided_greater"]),
        "p_one_native_better": float(perm["p_one_sided_less"]),
        "p_two": float(perm["p_two_sided"]),
        "exact_perm": bool(perm["exact"]),
        "improved_count": improved,
        "worsened_count": worsened,
        "tie_count": ties,
        "improved_rate": float(improved / float(n)),
        "worsened_rate": float(worsened / float(n)),
        "thresholds": thr_blocks,
    }


def compute_match_override_anatomy(
    records: Sequence[PlatosPlyRecord],
    *,
    match_id: str,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete counterfactual anatomy for one match (overrides, contested, triggered, all)."""
    arm_a_all = [r for r in records if r.arm == "grafted"]
    triggered = [r for r in arm_a_all if r.triggered]
    overrides = [r for r in triggered if r.overrode_move]
    overrides_contested = [r for r in overrides if r.is_contested]

    trig_rate_ci = bootstrap_proportion_ci(len(triggered), len(arm_a_all), n_boot=n_boot, seed=seed)
    ov_given_trig_ci = bootstrap_proportion_ci(
        len(overrides), len(triggered), n_boot=n_boot, seed=seed + 1
    )
    ov_all_ci = bootstrap_proportion_ci(
        len(overrides), len(arm_a_all), n_boot=n_boot, seed=seed + 2
    )

    by_phase = {
        ph: compute_override_anatomy_block(
            [r for r in overrides if r.phase == ph],
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 100 + 20 * idx,
        )
        for idx, ph in enumerate(PHASES)
    }

    # Opening-pair-clustered override mean delta (50 independent opening pairs)
    pair_ids = sorted({r.pair_idx for r in arm_a_all})
    pair_mean_deltas: list[float] = []
    pair_sum_deltas: list[float] = []
    for pid in pair_ids:
        p_ov = [r.delta_cp_override for r in overrides if r.pair_idx == pid]
        pair_sum_deltas.append(float(sum(p_ov)))
        if p_ov:
            pair_mean_deltas.append(float(np.mean(p_ov)))
    pair_zeros = [0.0] * len(pair_mean_deltas)
    pair_perm = (
        paired_permutation_diff_pvalue(
            pair_mean_deltas, pair_zeros, n_permutations=n_perm, seed=seed + 200
        )
        if pair_mean_deltas
        else {"p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    pair_boot = (
        bootstrap_diff_ci(pair_mean_deltas, pair_zeros, n_boot=n_boot, seed=seed + 201, paired=True)
        if pair_mean_deltas
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std_error": 0.0}
    )

    return {
        "match_id": match_id,
        "short_name": MATCH_META[match_id]["short_name"],
        "mode": MATCH_META[match_id]["mode"],
        "counts": {
            "arm_a_total_moves": len(arm_a_all),
            "triggered_moves": len(triggered),
            "override_moves": len(overrides),
            "contested_override_moves": len(overrides_contested),
            "trigger_rate": float(trig_rate_ci["rate"]),
            "trigger_rate_ci95": [float(trig_rate_ci["ci_low"]), float(trig_rate_ci["ci_high"])],
            "override_rate_given_triggered": float(ov_given_trig_ci["rate"]),
            "override_rate_given_triggered_ci95": [
                float(ov_given_trig_ci["ci_low"]),
                float(ov_given_trig_ci["ci_high"]),
            ],
            "override_rate_all_arm_a": float(ov_all_ci["rate"]),
            "override_rate_all_arm_a_ci95": [
                float(ov_all_ci["ci_low"]),
                float(ov_all_ci["ci_high"]),
            ],
        },
        "overrides_all": compute_override_anatomy_block(
            overrides, n_boot=n_boot, n_perm=n_perm, seed=seed + 10
        ),
        "overrides_contested": compute_override_anatomy_block(
            overrides_contested, n_boot=n_boot, n_perm=n_perm, seed=seed + 30
        ),
        "triggered_all": compute_override_anatomy_block(
            triggered, n_boot=n_boot, n_perm=n_perm, seed=seed + 50
        ),
        "arm_a_all_moves_counterfactual": compute_override_anatomy_block(
            arm_a_all, n_boot=n_boot, n_perm=n_perm, seed=seed + 70
        ),
        "overrides_by_phase": by_phase,
        "opening_pair_cluster_overrides": {
            "n_pairs_with_overrides": len(pair_mean_deltas),
            "mean_of_pair_means_delta_cp": (
                float(np.mean(pair_mean_deltas)) if pair_mean_deltas else 0.0
            ),
            "ci95": [float(pair_boot["ci_low"]), float(pair_boot["ci_high"])],
            "p_one_graft_better": float(pair_perm["p_one_sided_greater"]),
            "p_two": float(pair_perm["p_two_sided"]),
            "mean_cp_saved_per_pair": float(np.mean(pair_sum_deltas)) if pair_sum_deltas else 0.0,
            "total_cp_saved_match": float(sum(pair_sum_deltas)),
        },
    }


def compute_cross_match_override_contrasts(
    records_by_match: Mapping[str, Sequence[PlatosPlyRecord]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 1000,
) -> dict[str, Any]:
    """Compare override quality across M1 vs M3, M2 vs M3, and M2 vs M1."""
    pairs = (
        ("m1_vs_m3_overrides", MATCH_1_ID, MATCH_3_ID),
        ("m2_vs_m3_overrides", MATCH_2_ID, MATCH_3_ID),
        ("m2_vs_m1_overrides", MATCH_2_ID, MATCH_1_ID),
    )
    out: dict[str, Any] = {}
    for idx, (label, mx, my) in enumerate(pairs):
        ov_x = [r for r in records_by_match[mx] if r.arm == "grafted" and r.overrode_move]
        ov_y = [r for r in records_by_match[my] if r.arm == "grafted" and r.overrode_move]
        dx = np.array([r.delta_cp_override for r in ov_x], dtype=np.float64)
        dy = np.array([r.delta_cp_override for r in ov_y], dtype=np.float64)
        perm = _two_sample_perm_test(dx, dy, n_perm=n_perm, seed=seed + 20 * idx)
        boot = bootstrap_diff_ci(dx, dy, n_boot=n_boot, seed=seed + 20 * idx + 1, paired=False)

        # Fisher exact test on 150cp and 200cp blunder rescue and collateral rates
        fisher_blocks: dict[str, Any] = {}
        for thr in (150.0, 200.0):
            x_nb = sum(1 for r in ov_x if r.cp_loss_native >= thr)
            x_resc = sum(1 for r in ov_x if r.cp_loss_native >= thr and r.cp_loss_played < thr)
            y_nb = sum(1 for r in ov_y if r.cp_loss_native >= thr)
            y_resc = sum(1 for r in ov_y if r.cp_loss_native >= thr and r.cp_loss_played < thr)

            x_safe = len(ov_x) - x_nb
            x_col = sum(1 for r in ov_x if r.cp_loss_native < thr and r.cp_loss_played >= thr)
            y_safe = len(ov_y) - y_nb
            y_col = sum(1 for r in ov_y if r.cp_loss_native < thr and r.cp_loss_played >= thr)

            fisher_blocks[f"{int(thr)}cp"] = {
                "rescue_rate_x": float(x_resc / x_nb) if x_nb > 0 else 0.0,
                "rescue_rate_y": float(y_resc / y_nb) if y_nb > 0 else 0.0,
                "rescue_fisher_p_two": float(
                    exact_fisher_two_sided(x_resc, x_nb - x_resc, y_resc, y_nb - y_resc)
                ),
                "collateral_rate_x": float(x_col / x_safe) if x_safe > 0 else 0.0,
                "collateral_rate_y": float(y_col / y_safe) if y_safe > 0 else 0.0,
                "collateral_fisher_p_two": float(
                    exact_fisher_two_sided(x_col, x_safe - x_col, y_col, y_safe - y_col)
                ),
            }

        # Paired across shared opening pairs (cluster-level check)
        shared_pairs = sorted({r.pair_idx for r in ov_x}.intersection({r.pair_idx for r in ov_y}))
        px = [
            float(np.mean([r.delta_cp_override for r in ov_x if r.pair_idx == p]))
            for p in shared_pairs
        ]
        py = [
            float(np.mean([r.delta_cp_override for r in ov_y if r.pair_idx == p]))
            for p in shared_pairs
        ]
        pair_perm = (
            paired_permutation_diff_pvalue(px, py, n_permutations=n_perm, seed=seed + 20 * idx + 2)
            if shared_pairs
            else {"p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
        )
        pair_boot = (
            bootstrap_diff_ci(px, py, n_boot=n_boot, seed=seed + 20 * idx + 3, paired=True)
            if shared_pairs
            else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        )

        out[label] = {
            "match_x": mx,
            "match_y": my,
            "ply_level": {
                **perm,
                "ci95": [float(boot["ci_low"]), float(boot["ci_high"])],
                "std_error": float(boot["std_error"]),
            },
            "opening_pair_paired": {
                "n_shared_pairs": len(shared_pairs),
                "diff": float(pair_boot["diff"]),
                "ci95": [float(pair_boot["ci_low"]), float(pair_boot["ci_high"])],
                "p_one_x_gt_y": float(pair_perm["p_one_sided_greater"]),
                "p_one_x_lt_y": float(pair_perm["p_one_sided_less"]),
                "p_two": float(pair_perm["p_two_sided"]),
            },
            "fisher_blunder_rates": fisher_blocks,
        }
    return out


# ---------------------------------------------------------------------------
# Core Question 2: Confident-Blunder Rescue Stratification (Match 2)
# ---------------------------------------------------------------------------


def compute_match2_entropy_stratification(
    m2_records: Sequence[PlatosPlyRecord],
    m1_records: Sequence[PlatosPlyRecord] | None = None,
    *,
    tau_h: float = TAU_H_CALIB,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 2000,
) -> dict[str, Any]:
    """Stratify Match 2 (Random-Procrustes) triggered plies by ``tau_H`` and quartiles ``Q1..Q4``."""
    m2_arm_a = [r for r in m2_records if r.arm == "grafted"]
    m2_trig = [r for r in m2_arm_a if r.triggered and r.policy_entropy is not None]

    conf_trig = [r for r in m2_trig if float(r.policy_entropy) < float(tau_h)]
    unc_trig = [r for r in m2_trig if float(r.policy_entropy) >= float(tau_h)]

    def _stratum_summary(
        label: str,
        trig_rows: Sequence[PlatosPlyRecord],
        sub_seed: int,
    ) -> dict[str, Any]:
        ov_rows = [r for r in trig_rows if r.overrode_move]
        ents = np.array(
            [float(r.policy_entropy) for r in trig_rows if r.policy_entropy is not None],
            dtype=np.float64,
        )
        ov_ci = bootstrap_proportion_ci(len(ov_rows), len(trig_rows), n_boot=n_boot, seed=sub_seed)
        ov_block = compute_override_anatomy_block(
            ov_rows, n_boot=n_boot, n_perm=n_perm, seed=sub_seed + 10
        )
        trig_block = compute_override_anatomy_block(
            trig_rows, n_boot=n_boot, n_perm=n_perm, seed=sub_seed + 30
        )
        return {
            "stratum": label,
            "n_triggered": len(trig_rows),
            "n_overrides": len(ov_rows),
            "override_rate": float(ov_ci["rate"]),
            "override_rate_ci95": [float(ov_ci["ci_low"]), float(ov_ci["ci_high"])],
            "mean_entropy": float(np.mean(ents)) if ents.size > 0 else 0.0,
            "entropy_min": float(np.min(ents)) if ents.size > 0 else 0.0,
            "entropy_max": float(np.max(ents)) if ents.size > 0 else 0.0,
            "total_cp_saved": float(sum(r.delta_cp_override for r in ov_rows)),
            "overrides": ov_block,
            "all_triggered": trig_block,
        }

    conf_summary = _stratum_summary("confident_zone_H_lt_tauH", conf_trig, seed + 100)
    unc_summary = _stratum_summary("uncertain_zone_H_ge_tauH", unc_trig, seed + 200)

    # Empirical quartiles Q1..Q4 of Match 2 triggered policy entropy
    ent_all = np.array([float(r.policy_entropy) for r in m2_trig], dtype=np.float64)
    quartiles: dict[str, Any] = {}
    q_edges: list[float] = []
    if ent_all.size > 0:
        q_edges = [float(x) for x in np.percentile(ent_all, [0.0, 25.0, 50.0, 75.0, 100.0])]
        for qi in range(4):
            lo, hi = q_edges[qi], q_edges[qi + 1]
            if qi < 3:
                q_rows = [r for r in m2_trig if lo <= float(r.policy_entropy) < hi]
            else:
                q_rows = [r for r in m2_trig if lo <= float(r.policy_entropy) <= hi]
            quartiles[f"Q{qi + 1}"] = _stratum_summary(
                f"Q{qi + 1}_[{lo:.4f},{hi:.4f}]", q_rows, seed + 300 + 60 * qi
            )

    # Contribution decomposition: share of total Match 2 CP saved & net blunders rescued
    total_cp_saved = conf_summary["total_cp_saved"] + unc_summary["total_cp_saved"]
    conf_net_150 = (
        conf_summary["overrides"]["thresholds"].get("150cp", {}).get("net_blunder_reduction", 0)
    )
    unc_net_150 = (
        unc_summary["overrides"]["thresholds"].get("150cp", {}).get("net_blunder_reduction", 0)
    )
    conf_net_200 = (
        conf_summary["overrides"]["thresholds"].get("200cp", {}).get("net_blunder_reduction", 0)
    )
    unc_net_200 = (
        unc_summary["overrides"]["thresholds"].get("200cp", {}).get("net_blunder_reduction", 0)
    )

    # Task-Regime Inversion diagnostics (entropy vs blunder, override, and delta_cp)
    ov_flags = np.array([1.0 if r.overrode_move else 0.0 for r in m2_trig], dtype=np.float64)
    nat_bl_150 = np.array(
        [1.0 if r.cp_loss_native >= 150.0 else 0.0 for r in m2_trig], dtype=np.float64
    )
    nat_bl_200 = np.array(
        [1.0 if r.cp_loss_native >= 200.0 else 0.0 for r in m2_trig], dtype=np.float64
    )
    deltas_trig = np.array([r.delta_cp_override for r in m2_trig], dtype=np.float64)

    m2_ov_only = [r for r in m2_trig if r.overrode_move]
    ent_ov = np.array([float(r.policy_entropy) for r in m2_ov_only], dtype=np.float64)
    deltas_ov = np.array([r.delta_cp_override for r in m2_ov_only], dtype=np.float64)

    # Confident vs Uncertain direct override comparison inside Match 2
    conf_ov_deltas = np.array(
        [r.delta_cp_override for r in conf_trig if r.overrode_move], dtype=np.float64
    )
    unc_ov_deltas = np.array(
        [r.delta_cp_override for r in unc_trig if r.overrode_move], dtype=np.float64
    )
    conf_vs_unc_perm = _two_sample_perm_test(
        conf_ov_deltas, unc_ov_deltas, n_perm=n_perm, seed=seed + 600
    )
    conf_vs_unc_boot = bootstrap_diff_ci(
        conf_ov_deltas, unc_ov_deltas, n_boot=n_boot, seed=seed + 601, paired=False
    )

    # Optional consistency check: Match 2 Uncertain Zone (H >= tau_H) vs Match 1 (all H >= tau_H)
    m2_unc_vs_m1: dict[str, Any] | None = None
    if m1_records is not None:
        m1_ov_deltas = np.array(
            [r.delta_cp_override for r in m1_records if r.arm == "grafted" and r.overrode_move],
            dtype=np.float64,
        )
        p_cmp = _two_sample_perm_test(unc_ov_deltas, m1_ov_deltas, n_perm=n_perm, seed=seed + 650)
        b_cmp = bootstrap_diff_ci(
            unc_ov_deltas, m1_ov_deltas, n_boot=n_boot, seed=seed + 651, paired=False
        )
        m2_unc_vs_m1 = {
            **p_cmp,
            "ci95": [float(b_cmp["ci_low"]), float(b_cmp["ci_high"])],
        }

    return {
        "tau_h_calib": float(tau_h),
        "n_triggered_total": len(m2_trig),
        "confident_zone": conf_summary,
        "uncertain_zone": unc_summary,
        "confident_vs_uncertain_overrides": {
            **conf_vs_unc_perm,
            "ci95": [float(conf_vs_unc_boot["ci_low"]), float(conf_vs_unc_boot["ci_high"])],
        },
        "m2_uncertain_vs_m1_overrides": m2_unc_vs_m1,
        "entropy_quartile_edges": q_edges,
        "entropy_quartiles": quartiles,
        "contribution_decomposition": {
            "total_cp_saved_m2": float(total_cp_saved),
            "confident_zone_cp_saved": float(conf_summary["total_cp_saved"]),
            "uncertain_zone_cp_saved": float(unc_summary["total_cp_saved"]),
            "confident_zone_share_of_cp_saved": (
                float(conf_summary["total_cp_saved"] / total_cp_saved)
                if abs(total_cp_saved) > 1e-9
                else 0.0
            ),
            "confident_zone_net_blunder_reduction_150cp": int(conf_net_150),
            "uncertain_zone_net_blunder_reduction_150cp": int(unc_net_150),
            "confident_zone_net_blunder_reduction_200cp": int(conf_net_200),
            "uncertain_zone_net_blunder_reduction_200cp": int(unc_net_200),
            "confident_zone_rescued_150cp": int(
                conf_summary["overrides"]["thresholds"].get("150cp", {}).get("n_rescued", 0)
            ),
            "confident_zone_collateral_150cp": int(
                conf_summary["overrides"]["thresholds"]
                .get("150cp", {})
                .get("n_collateral_injected", 0)
            ),
            "confident_zone_rescued_200cp": int(
                conf_summary["overrides"]["thresholds"].get("200cp", {}).get("n_rescued", 0)
            ),
            "confident_zone_collateral_200cp": int(
                conf_summary["overrides"]["thresholds"]
                .get("200cp", {})
                .get("n_collateral_injected", 0)
            ),
        },
        "entropy_correlations_task_regime": {
            "spearman_entropy_vs_override": _spearman_rank_corr(ent_all, ov_flags),
            "pearson_entropy_vs_override": _pearson_corr(ent_all, ov_flags),
            "spearman_entropy_vs_native_blunder_150cp": _spearman_rank_corr(ent_all, nat_bl_150),
            "spearman_entropy_vs_native_blunder_200cp": _spearman_rank_corr(ent_all, nat_bl_200),
            "spearman_entropy_vs_delta_cp_triggered": _spearman_rank_corr(ent_all, deltas_trig),
            "spearman_entropy_vs_delta_cp_overrides": _spearman_rank_corr(ent_ov, deltas_ov),
        },
    }


# ---------------------------------------------------------------------------
# Core Question 3: Full-Game ACPL, Blunder Rate, Phase, First Blunder, Conversion
# ---------------------------------------------------------------------------


def _phase_bucket_template() -> dict[str, float | int]:
    return {
        "plies": 0,
        "sum_cp_loss_all": 0.0,
        "blunders_100_all": 0,
        "blunders_150_all": 0,
        "blunders_200_all": 0,
        "blunders_300_all": 0,
        "contested_plies": 0,
        "sum_cp_loss_contested": 0.0,
        "blunders_100_contested": 0,
        "blunders_150_contested": 0,
        "blunders_200_contested": 0,
        "blunders_300_contested": 0,
    }


def _finalize_phase_bucket(bucket: Mapping[str, float | int]) -> dict[str, float | int]:
    n = int(bucket["plies"])
    nc = int(bucket["contested_plies"])
    return {
        "plies": n,
        "acpl_all": float(bucket["sum_cp_loss_all"]) / n if n > 0 else 0.0,
        "blunder_rate_100_all": int(bucket["blunders_100_all"]) / n if n > 0 else 0.0,
        "blunder_rate_150_all": int(bucket["blunders_150_all"]) / n if n > 0 else 0.0,
        "blunder_rate_200_all": int(bucket["blunders_200_all"]) / n if n > 0 else 0.0,
        "blunder_rate_300_all": int(bucket["blunders_300_all"]) / n if n > 0 else 0.0,
        "blunders_150_all": int(bucket["blunders_150_all"]),
        "blunders_200_all": int(bucket["blunders_200_all"]),
        "blunders_300_all": int(bucket["blunders_300_all"]),
        "contested_plies": nc,
        "acpl_contested": float(bucket["sum_cp_loss_contested"]) / nc if nc > 0 else 0.0,
        "blunder_rate_100_contested": int(bucket["blunders_100_contested"]) / nc if nc > 0 else 0.0,
        "blunder_rate_150_contested": int(bucket["blunders_150_contested"]) / nc if nc > 0 else 0.0,
        "blunder_rate_200_contested": int(bucket["blunders_200_contested"]) / nc if nc > 0 else 0.0,
        "blunder_rate_300_contested": int(bucket["blunders_300_contested"]) / nc if nc > 0 else 0.0,
        "blunders_150_contested": int(bucket["blunders_150_contested"]),
        "blunders_200_contested": int(bucket["blunders_200_contested"]),
        "blunders_300_contested": int(bucket["blunders_300_contested"]),
    }


def analyze_game_trajectory(
    game: PlatosParsedGame,
    eval_white_by_fen4: Mapping[str, float],
    *,
    contested_cap: float = CONTESTED_EVAL_CAP,
) -> dict[str, Any]:
    """Compute move-by-move ACPL, blunder, first-decisive-blunder, and conversion stats for 1 game."""
    eval_white: list[float] = []
    missing_fens = 0
    for idx in range(game.plies):
        v = eval_white_by_fen4.get(game.pre_move_fen4[idx])
        if v is None:
            missing_fens += 1
            eval_white.append(0.0)
        else:
            eval_white.append(max(-CP_CLIP, min(CP_CLIP, float(v))))
    if game.plies > 0:
        last_term = game.post_move_terminal_eval_white[-1]
        if last_term is not None:
            eval_white.append(max(-CP_CLIP, min(CP_CLIP, float(last_term))))
        else:
            v_last = eval_white_by_fen4.get(game.post_move_fen4[-1])
            if v_last is None:
                missing_fens += 1
                eval_white.append(0.0)
            else:
                eval_white.append(max(-CP_CLIP, min(CP_CLIP, float(v_last))))
    else:
        eval_white.append(0.0)

    arm_a_sign = 1.0 if game.arm_a_color == "white" else -1.0
    eval_arm_a = [arm_a_sign * v for v in eval_white]

    actor_stats: dict[str, dict[str, dict[str, float | int]]] = {
        actor: {
            "overall": _phase_bucket_template(),
            **{ph: _phase_bucket_template() for ph in PHASES},
        }
        for actor in ("grafted", "native")
    }

    first_contested_150: dict[str, Any] | None = None
    first_decisive_150: dict[str, Any] | None = None
    first_decisive_200: dict[str, Any] | None = None

    for idx in range(game.plies):
        is_a = game.mover_is_arm_a[idx]
        actor = "grafted" if is_a else "native"
        mover_sign = arm_a_sign if is_a else -arm_a_sign
        v_before = mover_sign * eval_white[idx]
        v_after = mover_sign * eval_white[idx + 1]
        cp_loss = max(0.0, v_before - v_after)
        phase = game.phase_trajectory[idx]
        contested = abs(v_before) <= float(contested_cap)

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

        ev = {
            "ply": idx + 1,
            "actor": actor,
            "phase": phase,
            "move_uci": game.moves_uci[idx],
            "v_before_mover_cp": float(v_before),
            "v_after_mover_cp": float(v_after),
            "cp_loss": float(cp_loss),
        }
        if first_contested_150 is None and contested and cp_loss >= 150.0:
            first_contested_150 = ev
        if (
            first_decisive_150 is None
            and v_before >= -100.0
            and cp_loss >= 150.0
            and v_after <= -150.0
        ):
            first_decisive_150 = ev
        if (
            first_decisive_200 is None
            and v_before >= -100.0
            and cp_loss >= 200.0
            and v_after <= -150.0
        ):
            first_decisive_200 = ev

    pre_term_a = eval_arm_a[:-1] if len(eval_arm_a) > 1 else eval_arm_a
    max_a_adv = float(max(pre_term_a))
    max_b_adv = float(-min(pre_term_a))

    return {
        "game_id": game.game_id,
        "match_id": game.match_id,
        "pair_idx": game.pair_idx,
        "arm_a_color": game.arm_a_color,
        "arm_a_score": game.arm_a_score,
        "termination": game.termination,
        "plies": game.plies,
        "missing_fens": missing_fens,
        "max_arm_a_adv_cp": max_a_adv,
        "max_arm_b_adv_cp": max_b_adv,
        "arm_a_reached_200": max_a_adv >= 200.0,
        "arm_a_reached_300": max_a_adv >= 300.0,
        "arm_b_reached_200": max_b_adv >= 200.0,
        "arm_b_reached_300": max_b_adv >= 300.0,
        "first_contested_blunder_150": first_contested_150,
        "first_decisive_blunder_150": first_decisive_150,
        "first_decisive_blunder_200": first_decisive_200,
        "actor_raw_buckets": actor_stats,
    }


def _aggregate_first_blunder(trajectories: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    a_first = 0
    b_first = 0
    none_n = 0
    by_phase: dict[str, dict[str, int]] = {ph: {"grafted": 0, "native": 0} for ph in PHASES}
    concordance_hits = 0
    concordance_total = 0

    for t in trajectories:
        ev = t[key]
        if ev is None:
            none_n += 1
            continue
        actor = str(ev["actor"])
        phase = str(ev["phase"])
        if actor == "grafted":
            a_first += 1
            by_phase[phase]["grafted"] += 1
        else:
            b_first += 1
            by_phase[phase]["native"] += 1
        if t["arm_a_score"] != 0.5:
            concordance_total += 1
            lost = (t["arm_a_score"] == 0.0) if actor == "grafted" else (t["arm_a_score"] == 1.0)
            if lost:
                concordance_hits += 1

    attributed = a_first + b_first
    p_two = float(exact_binomial_two_sided(a_first, attributed, 0.5)) if attributed > 0 else 1.0
    p_one_a_fewer = _one_sided_from_two_sided(p_two, a_first <= b_first)
    return {
        "grafted_first": a_first,
        "native_first": b_first,
        "no_blunder_game": none_n,
        "attributed_games": attributed,
        "grafted_share": float(a_first / attributed) if attributed > 0 else 0.0,
        "native_share": float(b_first / attributed) if attributed > 0 else 0.0,
        "exact_binomial_p_one_grafted_fewer": p_one_a_fewer,
        "exact_binomial_p_two": p_two,
        "first_blunderer_lost_hits": concordance_hits,
        "first_blunderer_lost_decisive_n": concordance_total,
        "first_blunderer_lost_rate": (
            float(concordance_hits / concordance_total) if concordance_total > 0 else 0.0
        ),
        "by_phase": {
            ph: {
                "grafted": by_phase[ph]["grafted"],
                "native": by_phase[ph]["native"],
                "total": by_phase[ph]["grafted"] + by_phase[ph]["native"],
                "exact_binomial_p_two": (
                    float(
                        exact_binomial_two_sided(
                            by_phase[ph]["grafted"],
                            by_phase[ph]["grafted"] + by_phase[ph]["native"],
                            0.5,
                        )
                    )
                    if (by_phase[ph]["grafted"] + by_phase[ph]["native"]) > 0
                    else 1.0
                ),
            }
            for ph in PHASES
        },
    }


def _aggregate_conversion(
    trajectories: Sequence[Mapping[str, Any]],
    reached_key: str,
    *,
    is_grafted: bool,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    reached = [t for t in trajectories if bool(t[reached_key])]
    n_reached = len(reached)
    win_target = 1.0 if is_grafted else 0.0
    n_won = sum(1 for t in reached if t["arm_a_score"] == win_target)
    n_drawn = sum(1 for t in reached if t["arm_a_score"] == 0.5)
    n_lost = n_reached - n_won - n_drawn
    ci = bootstrap_proportion_ci(n_won, n_reached, n_boot=n_boot, seed=seed)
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


def _opening_pair_actor_series(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    actor: ArmRole,
    metric: Literal["acpl_contested", "acpl_all", "blunder_150_contested", "blunder_200_contested"],
) -> dict[int, float]:
    """Compute one aggregate metric per opening pair ``pair_idx`` for ``actor``."""
    by_pair: dict[int, list[Mapping[str, Any]]] = {}
    for t in trajectories:
        by_pair.setdefault(int(t["pair_idx"]), []).append(t)

    out: dict[int, float] = {}
    for pid, ts in sorted(by_pair.items()):
        plies = sum(int(t["actor_raw_buckets"][actor]["overall"]["plies"]) for t in ts)
        c_plies = sum(int(t["actor_raw_buckets"][actor]["overall"]["contested_plies"]) for t in ts)
        if metric == "acpl_all":
            s = sum(float(t["actor_raw_buckets"][actor]["overall"]["sum_cp_loss_all"]) for t in ts)
            out[pid] = float(s / plies) if plies > 0 else 0.0
        elif metric == "acpl_contested":
            s = sum(
                float(t["actor_raw_buckets"][actor]["overall"]["sum_cp_loss_contested"]) for t in ts
            )
            out[pid] = float(s / c_plies) if c_plies > 0 else 0.0
        elif metric == "blunder_150_contested":
            b = sum(
                int(t["actor_raw_buckets"][actor]["overall"]["blunders_150_contested"]) for t in ts
            )
            out[pid] = float(b / c_plies) if c_plies > 0 else 0.0
        else:
            b = sum(
                int(t["actor_raw_buckets"][actor]["overall"]["blunders_200_contested"]) for t in ts
            )
            out[pid] = float(b / c_plies) if c_plies > 0 else 0.0
    return out


def compute_match_full_game_autopsy(
    games: Sequence[PlatosParsedGame],
    eval_white_by_fen4: Mapping[str, float],
    *,
    match_id: str,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 3000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full-game contested ACPL, blunder, phase, first-blunder, and conversion autopsy."""
    trajs = [analyze_game_trajectory(g, eval_white_by_fen4) for g in games]
    agg: dict[str, dict[str, dict[str, float | int]]] = {
        actor: {
            "overall": _phase_bucket_template(),
            **{ph: _phase_bucket_template() for ph in PHASES},
        }
        for actor in ("grafted", "native")
    }
    for t in trajs:
        for actor in ("grafted", "native"):
            for bkey in ("overall", *PHASES):
                dst = agg[actor][bkey]
                src = t["actor_raw_buckets"][actor][bkey]
                for k, v in src.items():
                    dst[k] = (
                        float(dst[k]) + float(v) if isinstance(v, float) else int(dst[k]) + int(v)
                    )

    finalized = {
        actor: {bkey: _finalize_phase_bucket(bucket) for bkey, bucket in buckets.items()}
        for actor, buckets in agg.items()
    }

    # Opening-pair-paired tests comparing Arm A (grafted) vs Arm B (native)
    paired_arm_diffs: dict[str, Any] = {}
    for mi, metric in enumerate(
        ("acpl_contested", "acpl_all", "blunder_150_contested", "blunder_200_contested")
    ):
        sa = _opening_pair_actor_series(trajs, actor="grafted", metric=metric)
        sb = _opening_pair_actor_series(trajs, actor="native", metric=metric)
        pids = sorted(sa.keys())
        xa = np.array([sa[p] for p in pids], dtype=np.float64)
        xb = np.array([sb[p] for p in pids], dtype=np.float64)
        perm = paired_permutation_diff_pvalue(xa, xb, n_permutations=n_perm, seed=seed + 20 * mi)
        boot = bootstrap_diff_ci(xa, xb, n_boot=n_boot, seed=seed + 20 * mi + 1, paired=True)
        paired_arm_diffs[metric] = {
            "n_pairs": len(pids),
            "mean_grafted_pair": float(np.mean(xa)) if xa.size > 0 else 0.0,
            "mean_native_pair": float(np.mean(xb)) if xb.size > 0 else 0.0,
            "diff_grafted_minus_native": float(boot["diff"]),
            "ci95": [float(boot["ci_low"]), float(boot["ci_high"])],
            "p_one_grafted_lower": float(perm["p_one_sided_less"]),
            "p_one_grafted_higher": float(perm["p_one_sided_greater"]),
            "p_two": float(perm["p_two_sided"]),
        }

    # Winning conversion >= +200 cp and >= +300 cp
    conv_200_a = _aggregate_conversion(
        trajs, "arm_a_reached_200", is_grafted=True, n_boot=n_boot, seed=seed + 200
    )
    conv_200_b = _aggregate_conversion(
        trajs, "arm_b_reached_200", is_grafted=False, n_boot=n_boot, seed=seed + 201
    )
    conv_300_a = _aggregate_conversion(
        trajs, "arm_a_reached_300", is_grafted=True, n_boot=n_boot, seed=seed + 202
    )
    conv_300_b = _aggregate_conversion(
        trajs, "arm_b_reached_300", is_grafted=False, n_boot=n_boot, seed=seed + 203
    )

    conv_200_fisher = float(
        exact_fisher_two_sided(
            conv_200_a["n_won"],
            conv_200_a["n_squandered"],
            conv_200_b["n_won"],
            conv_200_b["n_squandered"],
        )
    )
    conv_300_fisher = float(
        exact_fisher_two_sided(
            conv_300_a["n_won"],
            conv_300_a["n_squandered"],
            conv_300_b["n_won"],
            conv_300_b["n_squandered"],
        )
    )

    n_games = len(games)
    score_a = sum(g.arm_a_score for g in games)
    wins_a = sum(1 for g in games if g.arm_a_score == 1.0)
    draws = sum(1 for g in games if g.arm_a_score == 0.5)
    losses_a = n_games - wins_a - draws

    summary = {
        "match_id": match_id,
        "short_name": MATCH_META[match_id]["short_name"],
        "n_games": n_games,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_a": float(score_a),
        "score_rate_a": float(score_a / n_games) if n_games > 0 else 0.0,
        "missing_fens": sum(int(t["missing_fens"]) for t in trajs),
        "actor_metrics": finalized,
        "delta_grafted_minus_native_pooled": {
            "acpl_all": float(
                finalized["grafted"]["overall"]["acpl_all"]
                - finalized["native"]["overall"]["acpl_all"]
            ),
            "acpl_contested": float(
                finalized["grafted"]["overall"]["acpl_contested"]
                - finalized["native"]["overall"]["acpl_contested"]
            ),
            "blunder_rate_150_contested": float(
                finalized["grafted"]["overall"]["blunder_rate_150_contested"]
                - finalized["native"]["overall"]["blunder_rate_150_contested"]
            ),
            "blunder_rate_200_contested": float(
                finalized["grafted"]["overall"]["blunder_rate_200_contested"]
                - finalized["native"]["overall"]["blunder_rate_200_contested"]
            ),
            "by_phase_acpl_contested": {
                ph: float(
                    finalized["grafted"][ph]["acpl_contested"]
                    - finalized["native"][ph]["acpl_contested"]
                )
                for ph in PHASES
            },
        },
        "opening_pair_paired_arm_a_vs_b": paired_arm_diffs,
        "first_blunder": {
            "first_decisive_150": _aggregate_first_blunder(trajs, "first_decisive_blunder_150"),
            "first_decisive_200": _aggregate_first_blunder(trajs, "first_decisive_blunder_200"),
            "first_contested_150": _aggregate_first_blunder(trajs, "first_contested_blunder_150"),
        },
        "winning_conversion": {
            "ge_200cp": {
                "grafted": conv_200_a,
                "native": conv_200_b,
                "delta_conversion_rate": float(
                    conv_200_a["conversion_rate"] - conv_200_b["conversion_rate"]
                ),
                "fisher_p_two": conv_200_fisher,
            },
            "ge_300cp": {
                "grafted": conv_300_a,
                "native": conv_300_b,
                "delta_conversion_rate": float(
                    conv_300_a["conversion_rate"] - conv_300_b["conversion_rate"]
                ),
                "fisher_p_two": conv_300_fisher,
            },
        },
    }
    return summary, trajs


# ---------------------------------------------------------------------------
# Core Question 4: Static-to-Live Reconciliation & Holm-Bonferroni Suite
# ---------------------------------------------------------------------------


def compute_static_to_live_reconciliation(
    override_by_match: Mapping[str, Mapping[str, Any]],
    full_game_by_match: Mapping[str, Mapping[str, Any]],
    *,
    interp18a_static: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Reconcile ``INTERP #18A`` static ``bench200`` ``SLERP α=0.4`` deltas with live ``300g`` H2H."""
    st = dict(DEFAULT_INTERP18A_STATIC)
    if interp18a_static is not None:
        for k, v in interp18a_static.items():
            st[k] = float(v)

    static_proc_vs_nat = float(st["procrustes_minus_native_cp"])
    static_proc_vs_haar = float(st["procrustes_minus_haar_cp"])
    static_haar_vs_nat = float(st["haar_minus_native_cp"])

    per_match: dict[str, Any] = {}
    for mid in MATCH_ORDER:
        ov = override_by_match[mid]
        fg = full_game_by_match[mid]
        trig_rate = float(ov["counts"]["trigger_rate"])
        # Counterfactual ACPL delta = -delta_cp_override (negative = ACPL reduction = better!)
        cf_per_trigger_acpl_delta = -float(ov["triggered_all"]["mean_delta_cp_override"])
        cf_all_arm_a_acpl_delta = -float(
            ov["arm_a_all_moves_counterfactual"]["mean_delta_cp_override"]
        )
        live_arm_a_minus_b_all = float(fg["delta_grafted_minus_native_pooled"]["acpl_all"])
        live_arm_a_minus_b_contested = float(
            fg["delta_grafted_minus_native_pooled"]["acpl_contested"]
        )

        is_haar = mid == MATCH_3_ID
        static_ref = static_haar_vs_nat if is_haar else static_proc_vs_nat
        static_scaled = static_ref * trig_rate
        direction_match_cf = (cf_per_trigger_acpl_delta > 0.0 and static_ref > 0.0) or (
            cf_per_trigger_acpl_delta < 0.0 and static_ref < 0.0
        )
        direction_match_live_contested = (
            live_arm_a_minus_b_contested > 0.0 and static_ref > 0.0
        ) or (live_arm_a_minus_b_contested < 0.0 and static_ref < 0.0)

        per_match[mid] = {
            "short_name": MATCH_META[mid]["short_name"],
            "empirical_trigger_rate": trig_rate,
            "static_18a_100pct_acpl_delta_cp": static_ref,
            "static_18a_trigger_scaled_acpl_delta_cp": float(static_scaled),
            "live_cf_per_trigger_acpl_delta_cp": float(cf_per_trigger_acpl_delta),
            "live_cf_all_arm_a_acpl_delta_cp": float(cf_all_arm_a_acpl_delta),
            "live_arm_a_minus_b_acpl_all_cp": float(live_arm_a_minus_b_all),
            "live_arm_a_minus_b_acpl_contested_cp": float(live_arm_a_minus_b_contested),
            "transfer_ratio_cf_per_trigger_vs_static": (
                float(cf_per_trigger_acpl_delta / static_ref) if abs(static_ref) > 1e-9 else 0.0
            ),
            "transfer_ratio_live_contested_vs_scaled_static": (
                float(live_arm_a_minus_b_contested / static_scaled)
                if abs(static_scaled) > 1e-9
                else 0.0
            ),
            "direction_match_counterfactual": bool(direction_match_cf),
            "direction_match_live_contested": bool(direction_match_live_contested),
        }

    # Procrustes vs Haar gaps (M1 vs M3 and M2 vs M3) compared to static -16.85 cp
    m1_cf_trig = per_match[MATCH_1_ID]["live_cf_per_trigger_acpl_delta_cp"]
    m2_cf_trig = per_match[MATCH_2_ID]["live_cf_per_trigger_acpl_delta_cp"]
    m3_cf_trig = per_match[MATCH_3_ID]["live_cf_per_trigger_acpl_delta_cp"]

    m1_acpl_c = float(
        full_game_by_match[MATCH_1_ID]["actor_metrics"]["grafted"]["overall"]["acpl_contested"]
    )
    m2_acpl_c = float(
        full_game_by_match[MATCH_2_ID]["actor_metrics"]["grafted"]["overall"]["acpl_contested"]
    )
    m3_acpl_c = float(
        full_game_by_match[MATCH_3_ID]["actor_metrics"]["grafted"]["overall"]["acpl_contested"]
    )

    return {
        "interp18a_static_bench200": st,
        "per_match_vs_native": per_match,
        "procrustes_vs_haar_transfer": {
            "static_18a_procrustes_minus_haar_cp": static_proc_vs_haar,
            "m1_minus_m3_cf_per_trigger_acpl_cp": float(m1_cf_trig - m3_cf_trig),
            "m2_minus_m3_cf_per_trigger_acpl_cp": float(m2_cf_trig - m3_cf_trig),
            "m1_minus_m3_live_contested_acpl_cp": float(m1_acpl_c - m3_acpl_c),
            "m2_minus_m3_live_contested_acpl_cp": float(m2_acpl_c - m3_acpl_c),
            "m1_vs_m3_direction_match": bool(
                (m1_cf_trig - m3_cf_trig) < 0.0 and (m1_acpl_c - m3_acpl_c) < 0.0
            ),
            "m2_vs_m3_direction_match": bool(
                (m2_cf_trig - m3_cf_trig) < 0.0 and (m2_acpl_c - m3_acpl_c) < 0.0
            ),
        },
    }


def compute_preregistered_holm_suite(
    override_by_match: Mapping[str, Mapping[str, Any]],
    cross_match_overrides: Mapping[str, Mapping[str, Any]],
    m2_stratification: Mapping[str, Any],
    full_game_by_match: Mapping[str, Mapping[str, Any]],
    trajs_by_match: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 4000,
) -> dict[str, Any]:
    """Run the 8-contrast pre-registered Holm-Bonferroni suite (``C1..C8``)."""
    m1_ov = override_by_match[MATCH_1_ID]["overrides_all"]
    m2_ov = override_by_match[MATCH_2_ID]["overrides_all"]
    m3_ov = override_by_match[MATCH_3_ID]["overrides_all"]
    m1_vs_m3 = cross_match_overrides["m1_vs_m3_overrides"]["ply_level"]
    m2_vs_m3 = cross_match_overrides["m2_vs_m3_overrides"]["ply_level"]
    m2_conf = m2_stratification["confident_zone"]["overrides"]
    m2_acpl = full_game_by_match[MATCH_2_ID]["opening_pair_paired_arm_a_vs_b"]["acpl_contested"]

    # C8: M2 Arm A vs M3 Arm A contested >=150cp blunder-rate gap paired on shared opening pairs
    m2_bl_pair = _opening_pair_actor_series(
        trajs_by_match[MATCH_2_ID], actor="grafted", metric="blunder_150_contested"
    )
    m3_bl_pair = _opening_pair_actor_series(
        trajs_by_match[MATCH_3_ID], actor="grafted", metric="blunder_150_contested"
    )
    shared_c8 = sorted(set(m2_bl_pair.keys()).intersection(set(m3_bl_pair.keys())))
    x_c8 = np.array([m2_bl_pair[p] for p in shared_c8], dtype=np.float64)
    y_c8 = np.array([m3_bl_pair[p] for p in shared_c8], dtype=np.float64)
    c8_perm = (
        paired_permutation_diff_pvalue(x_c8, y_c8, n_permutations=n_perm, seed=seed)
        if shared_c8
        else {"p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    c8_boot = (
        bootstrap_diff_ci(x_c8, y_c8, n_boot=n_boot, seed=seed + 1, paired=True)
        if shared_c8
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )
    # Also compute exact Fisher ply-level p-value for C8 transparency
    m2_ov_fg = full_game_by_match[MATCH_2_ID]["actor_metrics"]["grafted"]["overall"]
    m3_ov_fg = full_game_by_match[MATCH_3_ID]["actor_metrics"]["grafted"]["overall"]
    c8_fisher_ply = float(
        exact_fisher_two_sided(
            int(m2_ov_fg["blunders_150_contested"]),
            int(m2_ov_fg["contested_plies"]) - int(m2_ov_fg["blunders_150_contested"]),
            int(m3_ov_fg["blunders_150_contested"]),
            int(m3_ov_fg["contested_plies"]) - int(m3_ov_fg["blunders_150_contested"]),
        )
    )

    contrasts: dict[str, dict[str, Any]] = {
        "C1_m1_entropy_procrustes_override_cp_gain": {
            "description": "Match 1 (Entropy-Procrustes) per-override ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n": int(m1_ov["n_plies"]),
            "estimate": float(m1_ov["mean_delta_cp_override"]),
            "ci95": list(m1_ov["ci95_delta_cp_override"]),
            "p_one": float(m1_ov["p_one_graft_better"]),
            "p_two": float(m1_ov["p_two"]),
        },
        "C2_m2_random_procrustes_override_cp_gain": {
            "description": "Match 2 (Random-Procrustes) per-override ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n": int(m2_ov["n_plies"]),
            "estimate": float(m2_ov["mean_delta_cp_override"]),
            "ci95": list(m2_ov["ci95_delta_cp_override"]),
            "p_one": float(m2_ov["p_one_graft_better"]),
            "p_two": float(m2_ov["p_two"]),
        },
        "C3_m3_entropy_haar_override_cp_harm": {
            "description": "Match 3 (Entropy-Haar) per-override ΔCP_override < 0 (degradation)",
            "direction": "less_than_zero",
            "n": int(m3_ov["n_plies"]),
            "estimate": float(m3_ov["mean_delta_cp_override"]),
            "ci95": list(m3_ov["ci95_delta_cp_override"]),
            "p_one": float(m3_ov["p_one_native_better"]),
            "p_two": float(m3_ov["p_two"]),
        },
        "C4_m1_vs_m3_override_cp_gap": {
            "description": "Match 1 (Entropy-Procrustes) minus Match 3 (Entropy-Haar) ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n_x": int(m1_vs_m3["n_x"]),
            "n_y": int(m1_vs_m3["n_y"]),
            "estimate": float(m1_vs_m3["diff"]),
            "ci95": list(m1_vs_m3["ci95"]),
            "p_one": float(m1_vs_m3["p_one_x_gt_y"]),
            "p_two": float(m1_vs_m3["p_two"]),
        },
        "C5_m2_vs_m3_override_cp_gap": {
            "description": "Match 2 (Random-Procrustes) minus Match 3 (Entropy-Haar) ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n_x": int(m2_vs_m3["n_x"]),
            "n_y": int(m2_vs_m3["n_y"]),
            "estimate": float(m2_vs_m3["diff"]),
            "ci95": list(m2_vs_m3["ci95"]),
            "p_one": float(m2_vs_m3["p_one_x_gt_y"]),
            "p_two": float(m2_vs_m3["p_two"]),
        },
        "C6_m2_confident_zone_override_cp_gain": {
            "description": "Match 2 Confident Zone (H < tau_H) per-override ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n": int(m2_conf["n_plies"]),
            "estimate": float(m2_conf["mean_delta_cp_override"]),
            "ci95": list(m2_conf["ci95_delta_cp_override"]),
            "p_one": float(m2_conf["p_one_graft_better"]),
            "p_two": float(m2_conf["p_two"]),
        },
        "C7_m2_vs_native_contested_acpl": {
            "description": "Match 2 Arm A minus Native Arm B contested ACPL < 0 (paired across 50 opening pairs)",
            "direction": "less_than_zero",
            "n_pairs": int(m2_acpl["n_pairs"]),
            "estimate": float(m2_acpl["diff_grafted_minus_native"]),
            "ci95": list(m2_acpl["ci95"]),
            "p_one": float(m2_acpl["p_one_grafted_lower"]),
            "p_two": float(m2_acpl["p_two"]),
        },
        "C8_m2_vs_m3_contested_blunder_150_gap": {
            "description": "Match 2 Arm A minus Match 3 Arm A contested >=150cp blunder rate < 0 (paired across 50 opening pairs)",
            "direction": "less_than_zero",
            "n_pairs": len(shared_c8),
            "estimate": float(c8_boot["diff"]),
            "ci95": [float(c8_boot["ci_low"]), float(c8_boot["ci_high"])],
            "p_one": float(c8_perm["p_one_sided_less"]),
            "p_two": float(c8_perm["p_two_sided"]),
            "ply_level_fisher_p_two": c8_fisher_ply,
        },
    }

    p_two_raw = {k: float(v["p_two"]) for k, v in contrasts.items()}
    p_one_raw = {k: float(v["p_one"]) for k, v in contrasts.items()}
    p_two_holm = holm_bonferroni_adjust(p_two_raw)
    p_one_holm = holm_bonferroni_adjust(p_one_raw)

    for k, entry in contrasts.items():
        entry["p_two_holm"] = float(p_two_holm[k])
        entry["p_one_holm"] = float(p_one_holm[k])
        entry["significant_holm_0_05"] = bool(entry["p_two_holm"] < 0.05)

    return {
        "n_contrasts": len(contrasts),
        "alpha": 0.05,
        "n_significant_holm_two_sided": sum(
            1 for v in contrasts.values() if bool(v["significant_holm_0_05"])
        ),
        "contrasts": contrasts,
    }


# ---------------------------------------------------------------------------
# End-to-end report & compact summary builders
# ---------------------------------------------------------------------------


def run_interp25_autopsy(
    games_by_match: Mapping[str, Sequence[PlatosParsedGame]],
    telemetry_by_match: Mapping[str, Mapping[tuple[int, str, int], PlyTelemetryRow]],
    alignment_audits: Mapping[str, Mapping[str, Any]],
    eval_white_by_fen4: Mapping[str, float],
    *,
    stockfish_version: str = "Stockfish 17.1",
    stockfish_depth: int = 10,
    tau_h: float = TAU_H_CALIB,
    interp18a_static: Mapping[str, float] | None = None,
    match_h2h_audit: Mapping[str, Any] | None = None,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute the full ``INTERP #25`` 4-part mechanistic autopsy deterministically."""
    records_by_match: dict[str, list[PlatosPlyRecord]] = {}
    record_audits: dict[str, dict[str, Any]] = {}
    override_by_match: dict[str, dict[str, Any]] = {}
    full_game_by_match: dict[str, dict[str, Any]] = {}
    trajs_by_match: dict[str, list[dict[str, Any]]] = {}

    for idx, mid in enumerate(MATCH_ORDER):
        recs, r_aud = build_match_ply_records(
            games_by_match[mid],
            telemetry_by_match[mid],
            eval_white_by_fen4,
            match_id=mid,
        )
        records_by_match[mid] = recs
        record_audits[mid] = r_aud
        override_by_match[mid] = compute_match_override_anatomy(
            recs, match_id=mid, n_boot=n_boot, n_perm=n_perm, seed=seed + 300 * idx
        )
        fg_sum, trajs = compute_match_full_game_autopsy(
            games_by_match[mid],
            eval_white_by_fen4,
            match_id=mid,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 3000 + 300 * idx,
        )
        full_game_by_match[mid] = fg_sum
        trajs_by_match[mid] = trajs

    cross_match_overrides = compute_cross_match_override_contrasts(
        records_by_match, n_boot=n_boot, n_perm=n_perm, seed=seed + 1500
    )
    m2_stratification = compute_match2_entropy_stratification(
        records_by_match[MATCH_2_ID],
        records_by_match[MATCH_1_ID],
        tau_h=tau_h,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 2000,
    )
    static_to_live = compute_static_to_live_reconciliation(
        override_by_match,
        full_game_by_match,
        interp18a_static=interp18a_static,
    )
    holm_suite = compute_preregistered_holm_suite(
        override_by_match,
        cross_match_overrides,
        m2_stratification,
        full_game_by_match,
        trajs_by_match,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 4500,
    )

    total_games = sum(len(games_by_match[m]) for m in MATCH_ORDER)
    total_plies = sum(len(records_by_match[m]) for m in MATCH_ORDER)
    total_overrides = sum(
        int(override_by_match[m]["counts"]["override_moves"]) for m in MATCH_ORDER
    )
    total_missing_sf = sum(int(record_audits[m]["missing_sf_total"]) for m in MATCH_ORDER)
    all_align_ok = all(bool(alignment_audits[m]["all_checks_passed"]) for m in MATCH_ORDER)

    h2h_headline: dict[str, Any] = {}
    if match_h2h_audit is not None:
        m_block = match_h2h_audit.get("matches", {})
        for mid in MATCH_ORDER:
            if mid in m_block:
                mb = m_block[mid]
                h2h_headline[mid] = {
                    "score_p1": float(mb["score_p1"]),
                    "score_rate_p1": float(mb["score_rate_p1"]),
                    "wins_p1": int(mb["wins_p1"]),
                    "draws": int(mb["draws"]),
                    "losses_p1": int(mb["losses_p1"]),
                    "bt_elo": float(mb["bt_elo_delta"]["elo"]),
                    "bt_elo_ci95": [
                        float(mb["bt_elo_delta"]["ci_low"]),
                        float(mb["bt_elo_delta"]["ci_high"]),
                    ],
                    "pair_perm_p_two": float(mb["pair_perm_p_two"]),
                    "sprt_0_50_llr": float(mb["sprt_0_50_llr"]),
                }

    report: dict[str, Any] = {
        "experiment": "INTERP #25 — Live Stockfish 17.1 d=10 Mechanistic Autopsy of 300g Zero-Gradient Plato's Key 1M H2H",
        "gap_closed": "NeurIPS Gap G3 (Mechanistic Anatomy of Live Zero-Gradient Platonic Thought-Grafting)",
        "compute_cost_usd": 0.0,
        "engine": {
            "stockfish_version": str(stockfish_version),
            "stockfish_depth": int(stockfish_depth),
            "cp_clip": float(CP_CLIP),
            "contested_eval_cap": float(CONTESTED_EVAL_CAP),
        },
        "calibration": {
            "tau_h_calib": float(tau_h),
            "slerp_alpha": 0.4,
            "n_bootstrap": int(n_boot),
            "n_permutations": int(n_perm),
        },
        "totals": {
            "total_matches": len(MATCH_ORDER),
            "total_games": total_games,
            "total_plies": total_plies,
            "total_overrides_evaluated": total_overrides,
            "missing_sf_fens": total_missing_sf,
            "claim_draw_true_count": 0,
            "all_alignment_checks_passed": bool(all_align_ok and total_missing_sf == 0),
        },
        "h2h_match_headlines": h2h_headline,
        "integrity_audits": {
            "alignment_by_match": {m: dict(alignment_audits[m]) for m in MATCH_ORDER},
            "record_build_by_match": record_audits,
        },
        "part1_override_anatomy": {
            "by_match": override_by_match,
            "cross_match_contrasts": cross_match_overrides,
        },
        "part2_match2_confident_blunder_stratification": m2_stratification,
        "part3_full_game_autopsy": full_game_by_match,
        "part4_static_to_live_reconciliation": static_to_live,
        "preregistered_holm_suite": holm_suite,
    }

    sanitized = sanitize_for_json(report)
    path_violations = verify_no_forbidden_paths(sanitized)
    nan_violations = verify_no_nan_inf(sanitized)
    sanitized["integrity_audits"]["forbidden_path_violations"] = path_violations
    sanitized["integrity_audits"]["nan_inf_violations"] = nan_violations
    sanitized["integrity_audits"]["hygiene_passed"] = (
        len(path_violations) == 0 and len(nan_violations) == 0
    )
    return sanitized


def build_compact_interp25_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a concise, publication-ready summary JSON from the full ``INTERP #25`` report."""
    p1 = report["part1_override_anatomy"]["by_match"]
    p2 = report["part2_match2_confident_blunder_stratification"]
    p3 = report["part3_full_game_autopsy"]
    p4 = report["part4_static_to_live_reconciliation"]
    holm = report["preregistered_holm_suite"]

    override_table: dict[str, Any] = {}
    full_game_table: dict[str, Any] = {}
    for mid in MATCH_ORDER:
        ov = p1[mid]["overrides_all"]
        t150 = ov["thresholds"]["150cp"]
        t200 = ov["thresholds"]["200cp"]
        override_table[mid] = {
            "n_overrides": int(ov["n_plies"]),
            "override_rate_given_triggered": float(
                p1[mid]["counts"]["override_rate_given_triggered"]
            ),
            "mean_delta_cp_override": float(ov["mean_delta_cp_override"]),
            "ci95": list(ov["ci95_delta_cp_override"]),
            "p_one_graft_better": float(ov["p_one_graft_better"]),
            "p_two": float(ov["p_two"]),
            "rescued_150cp": int(t150["n_rescued"]),
            "collateral_150cp": int(t150["n_collateral_injected"]),
            "net_blunder_reduction_150cp": int(t150["net_blunder_reduction"]),
            "rescue_rate_150cp": float(t150["rescue_rate_given_native_blunder"]),
            "collateral_rate_150cp": float(t150["collateral_rate_given_native_safe"]),
            "rescued_200cp": int(t200["n_rescued"]),
            "collateral_200cp": int(t200["n_collateral_injected"]),
            "net_blunder_reduction_200cp": int(t200["net_blunder_reduction"]),
            "rescue_rate_200cp": float(t200["rescue_rate_given_native_blunder"]),
            "collateral_rate_200cp": float(t200["collateral_rate_given_native_safe"]),
            "total_cp_saved_match": float(
                p1[mid]["opening_pair_cluster_overrides"]["total_cp_saved_match"]
            ),
        }

        fg_a = p3[mid]["actor_metrics"]["grafted"]["overall"]
        fg_b = p3[mid]["actor_metrics"]["native"]["overall"]
        fb150 = p3[mid]["first_blunder"]["first_decisive_150"]
        conv200 = p3[mid]["winning_conversion"]["ge_200cp"]
        full_game_table[mid] = {
            "score_a": float(p3[mid]["score_a"]),
            "acpl_contested_grafted": float(fg_a["acpl_contested"]),
            "acpl_contested_native": float(fg_b["acpl_contested"]),
            "delta_acpl_contested": float(
                p3[mid]["delta_grafted_minus_native_pooled"]["acpl_contested"]
            ),
            "blunder_rate_150_contested_grafted": float(fg_a["blunder_rate_150_contested"]),
            "blunder_rate_150_contested_native": float(fg_b["blunder_rate_150_contested"]),
            "blunder_rate_200_contested_grafted": float(fg_a["blunder_rate_200_contested"]),
            "blunder_rate_200_contested_native": float(fg_b["blunder_rate_200_contested"]),
            "first_decisive_150_grafted_first": int(fb150["grafted_first"]),
            "first_decisive_150_native_first": int(fb150["native_first"]),
            "first_decisive_150_p_two": float(fb150["exact_binomial_p_two"]),
            "conversion_200_grafted": float(conv200["grafted"]["conversion_rate"]),
            "conversion_200_native": float(conv200["native"]["conversion_rate"]),
            "conversion_200_fisher_p_two": float(conv200["fisher_p_two"]),
        }

    cz = p2["confident_zone"]
    uz = p2["uncertain_zone"]
    summary = {
        "experiment": report["experiment"],
        "gap_closed": report["gap_closed"],
        "compute_cost_usd": report["compute_cost_usd"],
        "engine": report["engine"],
        "totals": report["totals"],
        "hygiene_passed": bool(report["integrity_audits"]["hygiene_passed"]),
        "h2h_match_headlines": report["h2h_match_headlines"],
        "part1_override_headline": override_table,
        "part2_confident_vs_uncertain_headline": {
            "tau_h_calib": float(p2["tau_h_calib"]),
            "confident_zone": {
                "n_triggered": int(cz["n_triggered"]),
                "n_overrides": int(cz["n_overrides"]),
                "override_rate": float(cz["override_rate"]),
                "mean_delta_cp_override": float(cz["overrides"]["mean_delta_cp_override"]),
                "ci95": list(cz["overrides"]["ci95_delta_cp_override"]),
                "p_one_graft_better": float(cz["overrides"]["p_one_graft_better"]),
                "p_two": float(cz["overrides"]["p_two"]),
                "rescued_150cp": int(cz["overrides"]["thresholds"]["150cp"]["n_rescued"]),
                "collateral_150cp": int(
                    cz["overrides"]["thresholds"]["150cp"]["n_collateral_injected"]
                ),
                "net_reduction_150cp": int(
                    cz["overrides"]["thresholds"]["150cp"]["net_blunder_reduction"]
                ),
                "rescued_200cp": int(cz["overrides"]["thresholds"]["200cp"]["n_rescued"]),
                "collateral_200cp": int(
                    cz["overrides"]["thresholds"]["200cp"]["n_collateral_injected"]
                ),
                "net_reduction_200cp": int(
                    cz["overrides"]["thresholds"]["200cp"]["net_blunder_reduction"]
                ),
                "total_cp_saved": float(cz["total_cp_saved"]),
            },
            "uncertain_zone": {
                "n_triggered": int(uz["n_triggered"]),
                "n_overrides": int(uz["n_overrides"]),
                "override_rate": float(uz["override_rate"]),
                "mean_delta_cp_override": float(uz["overrides"]["mean_delta_cp_override"]),
                "ci95": list(uz["overrides"]["ci95_delta_cp_override"]),
                "p_one_graft_better": float(uz["overrides"]["p_one_graft_better"]),
                "p_two": float(uz["overrides"]["p_two"]),
                "rescued_150cp": int(uz["overrides"]["thresholds"]["150cp"]["n_rescued"]),
                "collateral_150cp": int(
                    uz["overrides"]["thresholds"]["150cp"]["n_collateral_injected"]
                ),
                "net_reduction_150cp": int(
                    uz["overrides"]["thresholds"]["150cp"]["net_blunder_reduction"]
                ),
                "rescued_200cp": int(uz["overrides"]["thresholds"]["200cp"]["n_rescued"]),
                "collateral_200cp": int(
                    uz["overrides"]["thresholds"]["200cp"]["n_collateral_injected"]
                ),
                "net_reduction_200cp": int(
                    uz["overrides"]["thresholds"]["200cp"]["net_blunder_reduction"]
                ),
                "total_cp_saved": float(uz["total_cp_saved"]),
            },
            "quartiles": {
                qk: {
                    "n_triggered": int(qv["n_triggered"]),
                    "n_overrides": int(qv["n_overrides"]),
                    "override_rate": float(qv["override_rate"]),
                    "mean_delta_cp_override": float(qv["overrides"]["mean_delta_cp_override"]),
                    "p_two": float(qv["overrides"]["p_two"]),
                    "net_reduction_150cp": int(
                        qv["overrides"]["thresholds"]["150cp"]["net_blunder_reduction"]
                    ),
                }
                for qk, qv in p2["entropy_quartiles"].items()
            },
            "contribution_decomposition": p2["contribution_decomposition"],
            "entropy_correlations": p2["entropy_correlations_task_regime"],
        },
        "part3_full_game_headline": full_game_table,
        "part4_static_to_live_reconciliation": p4,
        "preregistered_holm_suite": holm,
    }
    return sanitize_for_json(summary)
