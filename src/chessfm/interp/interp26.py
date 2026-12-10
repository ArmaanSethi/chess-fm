"""INTERP #26: Live 200-Game Plato's Key 50M Stockfish-17.1 d=10 Autopsy & 84-Game H2H-256 #3 Closure.

Pure, deterministic, float64-based analysis library closing two Phase 20 milestones at ``$0.00``
local CPU compute:

1. **Live 200-Game Zero-Gradient Plato's Key 50M Mechanistic Autopsy (``15,166`` plies)**:
   - Full strict-FIDE PGN forensic replay + 1-to-1 JSONL telemetry join + ``fitted_transforms.npz``
     orthogonality verification across Match 1 (``ZG-1A Procrustes Linear α=0.6`` vs. Native
     ``LoopChess-50M R=8``, ``100g``) and Match 2 (``3-Seed Haar Linear α=0.6`` vs. Native
     ``LoopChess-50M R=8``, ``100g``).
   - Exact Stockfish 17.1 ``depth=10`` per-override counterfactual CP delta
     (``ΔCP_override = CP_loss(m_native) - CP_loss(m_grafted)``), blunder-prevention (rescue) vs.
     blunder-injection (collateral) rates at ``>= 150 / 200 / 300 cp``, stratified by
     ``LoopChess-50M`` native policy-entropy quartiles (``Q1..Q4``) and game phase
     (``opening`` / ``middlegame`` / ``endgame``), plus full-game contested ACPL, first-blunder
     attribution, winning conversion, and a 6-contrast Holm-Bonferroni family (``C1..C6``).
2. **1M vs. 50M Live Cross-Scale Comparison**:
   - Directly compares ``INTERP #25`` (1M live 300g Plato's Key) against ``INTERP #26`` (50M live
     200g Plato's Key) on BT Elo, Procrustes-minus-Haar specificity gap, override rate, per-override
     CP gain, blunder rescue/collateral rates, and contested ACPL delta.
3. **84-Game H2H-256 #3 Pooled Closure (``c1..c5``, ``LoopChess-50M R=8`` vs. ``Dense-scale_50m``)**:
   - Deduplicates opening pairs across chunks ``c1..c5`` by ``pair_idx``, verifies strict-FIDE PGN
     forensic replay on ``c5`` (20g) and all chunks, and computes pooled W/D/L, pentanomial counts,
     Bradley-Terry Elo + 95% CI, opening-pair permutation/bootstrap tests, and Pentanomial
     ``SPRT(0, 50)`` LLR & decision.

All functions are engine-free (accepting ``eval_white_by_fen4`` and ``native_policy_by_fen4`` maps)
and enforce zero devbox paths, zero NaN/Inf values, and ``"repo_root": "."``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import chess
import chess.pgn
import numpy as np

from chessfm.data_generation.phase_sampler import GamePhase
from chessfm.engine.match_eval import compute_pentanomial_llr, compute_sprt_bounds
from chessfm.eval.bradley_terry import OpponentMatchResult, estimate_bradley_terry_elo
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
from chessfm.interp.interp25 import (
    BLUNDER_THRESHOLDS_CP,
    ArmRole,
    PlatosParsedGame,
    PlatosPlyRecord,
    PlyTelemetryRow,
    _aggregate_conversion,
    _aggregate_first_blunder,
    _finalize_phase_bucket,
    _opening_pair_actor_series,
    _pearson_corr,
    _phase_bucket_template,
    _spearman_rank_corr,
    _terminal_eval_white,
    _two_sample_perm_test,
    analyze_game_trajectory,
    compute_override_anatomy_block,
)
from chessfm.interp.interp25 import (
    MATCH_1_ID as MATCH1M_1_ID,
)
from chessfm.interp.interp25 import (
    MATCH_2_ID as MATCH1M_2_ID,
)
from chessfm.interp.interp25 import (
    MATCH_3_ID as MATCH1M_3_ID,
)
from chessfm.interp.latent_safety import sanitize_for_json

MATCH50M_1_ID: str = "match1_zg1a_linear_a06_vs_native"
MATCH50M_2_ID: str = "match2_haar_linear_a06_vs_native"
MATCH50M_ORDER: tuple[str, str] = (MATCH50M_1_ID, MATCH50M_2_ID)

MATCH50M_META: dict[str, dict[str, Any]] = {
    MATCH50M_1_ID: {
        "short_name": "Match 1: ZG-1A Procrustes Linear a=0.6 vs Native Loop-50M R=8",
        "mode": "procrustes_linear",
        "player_a_id": "zg1a_linear_a06",
        "player_b_id": "native_loop50m_r8",
        "pgn_arm_a_token": "ZG1A-Linear-a06",
        "linear_alpha": 0.6,
    },
    MATCH50M_2_ID: {
        "short_name": "Match 2: 3-Seed Haar Linear a=0.6 vs Native Loop-50M R=8",
        "mode": "haar_linear_3seed",
        "player_a_id": "haar3_linear_a06",
        "player_b_id": "native_loop50m_r8",
        "pgn_arm_a_token": "Haar3Seed-Linear-a06",
        "linear_alpha": 0.6,
    },
}

H2H256_ARM_A_TOKEN: str = "loop_50m-R8-N256"
H2H256_ARM_B_TOKEN: str = "scale_50m-N256"


# ---------------------------------------------------------------------------
# Transform orthogonality & PGN forensic replay audits
# ---------------------------------------------------------------------------


def audit_fitted_transforms_npz(
    npz_path: str | Path,
    *,
    max_ortho_tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify orthogonality ``||R^T R - I||_F < tol`` and finiteness of ``fitted_transforms.npz``."""
    data = np.load(Path(npz_path))
    prefixes = ("platos", "haar_101", "haar_202", "haar_303")
    transforms: dict[str, Any] = {}
    all_passed = True

    for prefix in prefixes:
        rot_key = f"{prefix}_rotation"
        if rot_key not in data:
            continue
        rot = np.asarray(data[rot_key], dtype=np.float64)
        mu_d = np.asarray(data[f"{prefix}_mu_donor"], dtype=np.float64)
        mu_r = np.asarray(data[f"{prefix}_mu_recipient"], dtype=np.float64)
        scale_arr = np.asarray(data[f"{prefix}_scale"], dtype=np.float64)
        dim = int(rot.shape[0])
        ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(dim, dtype=np.float64), ord="fro"))
        det = float(np.linalg.det(rot))
        finite = bool(
            np.all(np.isfinite(rot))
            and np.all(np.isfinite(mu_d))
            and np.all(np.isfinite(mu_r))
            and np.all(np.isfinite(scale_arr))
        )
        passed = bool(finite and ortho_err <= float(max_ortho_tol) and rot.shape == (dim, dim))
        if not passed:
            all_passed = False
        transforms[prefix] = {
            "dim": dim,
            "scale": float(scale_arr.reshape(-1)[0]),
            "orthogonality_error_fro": ortho_err,
            "determinant": det,
            "means_finite": finite,
            "max_ortho_tol": float(max_ortho_tol),
            "passed": passed,
        }

    return {
        "n_transforms_checked": len(transforms),
        "transforms": transforms,
        "all_passed": bool(all_passed and len(transforms) > 0),
    }


def _check_result_matches_board(
    board: chess.Board,
    result_str: str,
    termination: str,
) -> bool:
    """Verify PGN ``Result`` header is consistent with strict-FIDE terminal board state."""
    if board.is_checkmate():
        expected = "0-1" if board.turn == chess.WHITE else "1-0"
        return result_str == expected
    if termination in {
        "stalemate",
        "insufficient_material",
        "threefold_repetition_actual",
        "fivefold_repetition",
        "fifty_move_rule",
        "seventyfive_move_rule",
        "max_plies_cap",
    }:
        return result_str == "1/2-1/2"
    return False


def parse_50m_match_pgn_and_telemetry(
    pgn_path: str | Path,
    jsonl_path: str | Path,
    *,
    match_id: str,
    max_plies: int = 400,
) -> tuple[list[PlatosParsedGame], dict[tuple[int, str, int], PlyTelemetryRow], dict[str, Any]]:
    """Replay strict-FIDE 50M Plato's Key PGN and perform exact 1-to-1 join with JSONL telemetry."""
    if match_id not in MATCH50M_META:
        raise ValueError(f"Unknown match_id {match_id!r}; expected one of {MATCH50M_ORDER}")
    meta = MATCH50M_META[match_id]
    player_a_id = str(meta["player_a_id"])
    pgn_arm_a_token = str(meta["pgn_arm_a_token"])

    telemetry: dict[tuple[int, str, int], PlyTelemetryRow] = {}
    duplicate_jsonl_keys = 0
    arm_a_untriggered = 0
    arm_b_triggered = 0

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
            move_uci = str(obj["move_uci"])
            native_uci = str(obj.get("native_move_uci", move_uci))
            move_changed = bool(obj.get("move_changed", native_uci != move_uci))
            row = PlyTelemetryRow(
                match_id=str(obj.get("match_id", match_id)),
                pair_idx=key[0],
                round_str=key[1],
                ply=key[2],
                side_to_move=str(obj["side_to_move"]),
                player_id=str(obj["player_id"]),
                triggered=bool(obj["triggered"]),
                policy_entropy=ent_val,
                native_move_uci=native_uci,
                move_uci=move_uci,
                move_changed=move_changed,
                donor_calls=int(obj.get("donor_calls", 0)),
                elapsed_ms=float(obj.get("elapsed_ms", 0.0)),
            )
            telemetry[key] = row
            if row.player_id == player_a_id and not row.triggered:
                arm_a_untriggered += 1
            if row.player_id != player_a_id and row.triggered:
                arm_b_triggered += 1

    games: list[PlatosParsedGame] = []
    pgn_missing_telemetry = 0
    pgn_move_mismatches = 0
    pgn_arm_mismatches = 0
    illegal_moves = 0
    result_mismatches = 0
    forced_draws = 0
    duplicate_slots = 0
    total_pgn_plies = 0
    arm_a_white = 0
    arm_a_black = 0
    seen_slots: set[tuple[int, str]] = set()
    termination_counts: dict[str, int] = {}

    with Path(pgn_path).open("r", encoding="utf-8") as pgn_fh:
        while True:
            game = chess.pgn.read_game(pgn_fh)
            if game is None:
                break
            headers = game.headers
            white = str(headers.get("White", "")).strip()
            black = str(headers.get("Black", "")).strip()
            w_is_a = pgn_arm_a_token in white
            b_is_a = pgn_arm_a_token in black
            if w_is_a == b_is_a:
                raise ValueError(
                    f"Ambiguous Arm A token {pgn_arm_a_token!r} in {match_id}: "
                    f"White={white!r}, Black={black!r}"
                )
            arm_a_color: Literal["white", "black"] = "white" if w_is_a else "black"
            if w_is_a:
                arm_a_white += 1
            else:
                arm_a_black += 1
            arm_a_chess_color = chess.WHITE if w_is_a else chess.BLACK
            pair_idx = int(headers.get("PairIndex", "0"))
            round_str = str(headers.get("Round", f"{pair_idx + 1}.1")).strip()
            slot = (pair_idx, arm_a_color)
            if slot in seen_slots:
                duplicate_slots += 1
            seen_slots.add(slot)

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
            termination_counts[termination] = termination_counts.get(termination, 0) + 1
            if termination in {"twofold_claim_draw", "non_terminal_other"}:
                forced_draws += 1
            if not _check_result_matches_board(board, result_str, termination):
                result_mismatches += 1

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
        "arm_a_white_games": arm_a_white,
        "arm_a_black_games": arm_a_black,
        "color_balanced": arm_a_white == arm_a_black,
        "pgn_total_plies": total_pgn_plies,
        "mean_plies": float(total_pgn_plies / len(games)) if games else 0.0,
        "jsonl_rows": len(telemetry),
        "duplicate_jsonl_keys": duplicate_jsonl_keys,
        "duplicate_slot_violations": duplicate_slots,
        "pgn_missing_telemetry": pgn_missing_telemetry,
        "pgn_move_mismatches": pgn_move_mismatches,
        "pgn_arm_mismatches": pgn_arm_mismatches,
        "arm_a_untriggered": arm_a_untriggered,
        "arm_b_triggered": arm_b_triggered,
        "illegal_moves": illegal_moves,
        "forced_draws": forced_draws,
        "result_mismatches": result_mismatches,
        "termination_counts": dict(sorted(termination_counts.items())),
        "all_checks_passed": (
            duplicate_jsonl_keys == 0
            and duplicate_slots == 0
            and pgn_missing_telemetry == 0
            and pgn_move_mismatches == 0
            and pgn_arm_mismatches == 0
            and arm_a_untriggered == 0
            and arm_b_triggered == 0
            and illegal_moves == 0
            and forced_draws == 0
            and result_mismatches == 0
            and arm_a_white == arm_a_black
            and total_pgn_plies == len(telemetry)
        ),
    }
    return games, telemetry, audit


def audit_h2h_pgn_forensic(
    pgn_path: str | Path,
    *,
    arm_a_token: str = H2H256_ARM_A_TOKEN,
    max_plies: int = 400,
) -> dict[str, Any]:
    """Forensic strict-FIDE replay audit for an H2H PGN file (0 illegal moves, 0 forced draws)."""
    games_replayed = 0
    arm_a_white = 0
    arm_a_black = 0
    unidentified = 0
    duplicate_slots = 0
    illegal_moves = 0
    forced_draws = 0
    result_mismatches = 0
    total_plies = 0
    wins_a = 0
    draws = 0
    losses_a = 0
    seen_slots: set[tuple[int, str]] = set()
    termination_counts: dict[str, int] = {}

    with Path(pgn_path).open("r", encoding="utf-8") as pgn_fh:
        while True:
            game = chess.pgn.read_game(pgn_fh)
            if game is None:
                break
            games_replayed += 1
            headers = game.headers
            white = str(headers.get("White", "")).strip()
            black = str(headers.get("Black", "")).strip()
            w_is_a = arm_a_token in white
            b_is_a = arm_a_token in black
            if w_is_a == b_is_a:
                unidentified += 1
                arm_a_color: Literal["white", "black"] = "white"
            elif w_is_a:
                arm_a_color = "white"
                arm_a_white += 1
            else:
                arm_a_color = "black"
                arm_a_black += 1

            pair_idx = int(headers.get("PairIndex", str(games_replayed)))
            slot = (pair_idx, arm_a_color)
            if slot in seen_slots:
                duplicate_slots += 1
            seen_slots.add(slot)

            result_str = str(headers.get("Result", "")).strip()
            sc = score_from_result(result_str, arm_a_color)
            if sc == 1.0:
                wins_a += 1
            elif sc == 0.5:
                draws += 1
            else:
                losses_a += 1

            board = game.board()
            ply_num = 0
            for mv in game.mainline_moves():
                if mv not in board.legal_moves:
                    illegal_moves += 1
                    break
                board.push(mv)
                ply_num += 1
            total_plies += ply_num
            term = classify_strict_fide_termination(board, ply_num, max_plies=max_plies)
            termination_counts[term] = termination_counts.get(term, 0) + 1
            if term in {"twofold_claim_draw", "non_terminal_other"}:
                forced_draws += 1
            if not _check_result_matches_board(board, result_str, term):
                result_mismatches += 1

    return {
        "games_replayed": games_replayed,
        "arm_a_white_games": arm_a_white,
        "arm_a_black_games": arm_a_black,
        "color_balanced": arm_a_white == arm_a_black,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "score_a": float(wins_a + 0.5 * draws),
        "total_plies": total_plies,
        "mean_plies": float(total_plies / games_replayed) if games_replayed > 0 else 0.0,
        "unidentified_games": unidentified,
        "duplicate_slot_violations": duplicate_slots,
        "illegal_moves": illegal_moves,
        "forced_draws": forced_draws,
        "result_mismatches": result_mismatches,
        "termination_counts": dict(sorted(termination_counts.items())),
        "passed": (
            games_replayed > 0
            and arm_a_white == arm_a_black
            and unidentified == 0
            and duplicate_slots == 0
            and illegal_moves == 0
            and forced_draws == 0
            and result_mismatches == 0
        ),
    }


# ---------------------------------------------------------------------------
# FEN4 collection & per-ply counterfactual record construction
# ---------------------------------------------------------------------------


def collect_unique_arm_a_pre_fens(
    games_by_match: Mapping[str, Sequence[PlatosParsedGame]],
) -> dict[str, str]:
    """Collect every unique Arm A pre-move ``(fen4 -> full_fen)`` across matches."""
    unique: dict[str, str] = {}
    for games in games_by_match.values():
        for g in games:
            for idx in range(g.plies):
                if g.mover_is_arm_a[idx]:
                    f4 = g.pre_move_fen4[idx]
                    if f4 not in unique:
                        unique[f4] = g.pre_move_full_fen[idx]
    return unique


def collect_unique_sf_fens_50m(
    games_by_match: Mapping[str, Sequence[PlatosParsedGame]],
    native_policy_by_fen4: Mapping[str, Mapping[str, Any]],
) -> dict[str, str]:
    """Collect every unique non-terminal pre-move, played post-move, and counterfactual FEN4."""
    unique: dict[str, str] = {}
    for games in games_by_match.values():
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
                if g.mover_is_arm_a[idx]:
                    nat = native_policy_by_fen4.get(pre_f4)
                    if nat is None:
                        continue
                    nat_uci = str(nat["native_move_uci"])
                    if nat_uci != g.moves_uci[idx]:
                        bd_cf = chess.Board(pre_full)
                        mv_nat = chess.Move.from_uci(nat_uci)
                        if mv_nat not in bd_cf.legal_moves:
                            raise ValueError(
                                f"Illegal counterfactual native move {nat_uci!r} "
                                f"at {g.game_id} ply={idx + 1}"
                            )
                        bd_cf.push(mv_nat)
                        if _terminal_eval_white(bd_cf) is None:
                            cf_full = bd_cf.fen()
                            cf_f4 = canonical_fen4(cf_full)
                            if cf_f4 not in unique:
                                unique[cf_f4] = cf_full
    return unique


def build_50m_ply_records(
    games: Sequence[PlatosParsedGame],
    telemetry: Mapping[tuple[int, str, int], PlyTelemetryRow],
    eval_white_by_fen4: Mapping[str, float],
    native_policy_by_fen4: Mapping[str, Mapping[str, Any]],
    *,
    match_id: str,
    contested_cap_cp: float = CONTESTED_EVAL_CAP,
) -> tuple[list[PlatosPlyRecord], dict[str, Any]]:
    """Build evaluated 50M per-ply records combining PGN, telemetry, native policy, and SF17.1."""
    records: list[PlatosPlyRecord] = []
    missing_sf_pre = 0
    missing_sf_post = 0
    missing_sf_cf = 0
    missing_native_policy = 0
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

            is_arm_a = g.mover_is_arm_a[idx]
            played_uci = g.moves_uci[idx]
            if is_arm_a:
                nat = native_policy_by_fen4.get(pre_f4)
                if nat is None:
                    missing_native_policy += 1
                    continue
                native_uci = str(nat["native_move_uci"])
                ent_val: float | None = float(nat["policy_entropy"])
                overrode = native_uci != played_uci
            else:
                native_uci = played_uci
                ent_val = None
                overrode = False

            if overrode:
                counterfactual_checked += 1
                bd_cf = chess.Board(g.pre_move_full_fen[idx])
                bd_cf.push(chess.Move.from_uci(native_uci))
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
            delta_cp_override = float(cp_loss_native - cp_loss_played)
            delta_eval_raw = float(v_played_m - v_native_m)

            arm: ArmRole = "grafted" if is_arm_a else "native"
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
                    policy_entropy=ent_val,
                    native_move_uci=native_uci,
                    played_move_uci=played_uci,
                    overrode_move=overrode,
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
        "missing_native_policy": missing_native_policy,
        "missing_sf_pre": missing_sf_pre,
        "missing_sf_post": missing_sf_post,
        "missing_sf_cf": missing_sf_cf,
        "missing_sf_total": missing_total,
    }
    return records, audit


# ---------------------------------------------------------------------------
# Part 1: 50M Per-Override Anatomy (Overall + Entropy Quartiles + Game Phase)
# ---------------------------------------------------------------------------


def compute_50m_match_override_anatomy(
    records: Sequence[PlatosPlyRecord],
    *,
    match_id: str,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute counterfactual override anatomy, phase breakdown, and entropy quartiles for 1 match."""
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
            thresholds=BLUNDER_THRESHOLDS_CP,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 100 + 20 * idx,
        )
        for idx, ph in enumerate(PHASES)
    }

    # Entropy quartiles Q1..Q4 over all triggered Arm A moves with policy entropy
    trig_with_ent = [r for r in triggered if r.policy_entropy is not None]
    ent_all = np.array([float(r.policy_entropy) for r in trig_with_ent], dtype=np.float64)
    q_edges: list[float] = []
    quartiles: dict[str, Any] = {}
    if ent_all.size > 0:
        q_edges = [float(x) for x in np.percentile(ent_all, [0.0, 25.0, 50.0, 75.0, 100.0])]
        for qi in range(4):
            lo, hi = q_edges[qi], q_edges[qi + 1]
            if qi < 3:
                q_trig = [r for r in trig_with_ent if lo <= float(r.policy_entropy) < hi]
            else:
                q_trig = [r for r in trig_with_ent if lo <= float(r.policy_entropy) <= hi]
            q_ov = [r for r in q_trig if r.overrode_move]
            q_ents = np.array([float(r.policy_entropy) for r in q_trig], dtype=np.float64)
            q_ov_ci = bootstrap_proportion_ci(
                len(q_ov), len(q_trig), n_boot=n_boot, seed=seed + 300 + 40 * qi
            )
            quartiles[f"Q{qi + 1}"] = {
                "stratum": f"Q{qi + 1}_[{lo:.4f},{hi:.4f}]",
                "n_triggered": len(q_trig),
                "n_overrides": len(q_ov),
                "override_rate": float(q_ov_ci["rate"]),
                "override_rate_ci95": [float(q_ov_ci["ci_low"]), float(q_ov_ci["ci_high"])],
                "mean_entropy": float(np.mean(q_ents)) if q_ents.size > 0 else 0.0,
                "entropy_min": float(np.min(q_ents)) if q_ents.size > 0 else 0.0,
                "entropy_max": float(np.max(q_ents)) if q_ents.size > 0 else 0.0,
                "total_cp_saved": float(sum(r.delta_cp_override for r in q_ov)),
                "overrides": compute_override_anatomy_block(
                    q_ov,
                    thresholds=BLUNDER_THRESHOLDS_CP,
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed + 310 + 40 * qi,
                ),
                "all_triggered": compute_override_anatomy_block(
                    q_trig,
                    thresholds=BLUNDER_THRESHOLDS_CP,
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed + 320 + 40 * qi,
                ),
            }

    ov_flags = np.array([1.0 if r.overrode_move else 0.0 for r in trig_with_ent], dtype=np.float64)
    nat_bl_150 = np.array(
        [1.0 if r.cp_loss_native >= 150.0 else 0.0 for r in trig_with_ent], dtype=np.float64
    )
    nat_bl_200 = np.array(
        [1.0 if r.cp_loss_native >= 200.0 else 0.0 for r in trig_with_ent], dtype=np.float64
    )
    deltas_trig = np.array([r.delta_cp_override for r in trig_with_ent], dtype=np.float64)
    ov_with_ent = [r for r in trig_with_ent if r.overrode_move]
    ent_ov = np.array([float(r.policy_entropy) for r in ov_with_ent], dtype=np.float64)
    deltas_ov = np.array([r.delta_cp_override for r in ov_with_ent], dtype=np.float64)

    # Opening-pair-clustered override mean delta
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
            pair_mean_deltas, pair_zeros, n_permutations=n_perm, seed=seed + 600
        )
        if pair_mean_deltas
        else {"p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    pair_boot = (
        bootstrap_diff_ci(pair_mean_deltas, pair_zeros, n_boot=n_boot, seed=seed + 601, paired=True)
        if pair_mean_deltas
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std_error": 0.0}
    )

    return {
        "match_id": match_id,
        "short_name": MATCH50M_META[match_id]["short_name"],
        "mode": MATCH50M_META[match_id]["mode"],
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
        "overrides_by_phase": by_phase,
        "entropy_quartile_edges": q_edges,
        "overrides_by_entropy_quartile": quartiles,
        "entropy_correlations": {
            "spearman_entropy_vs_override": _spearman_rank_corr(ent_all, ov_flags),
            "pearson_entropy_vs_override": _pearson_corr(ent_all, ov_flags),
            "spearman_entropy_vs_native_blunder_150cp": _spearman_rank_corr(ent_all, nat_bl_150),
            "spearman_entropy_vs_native_blunder_200cp": _spearman_rank_corr(ent_all, nat_bl_200),
            "spearman_entropy_vs_delta_cp_triggered": _spearman_rank_corr(ent_all, deltas_trig),
            "spearman_entropy_vs_delta_cp_overrides": _spearman_rank_corr(ent_ov, deltas_ov),
        },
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


def compute_50m_cross_match_contrast(
    records_by_match: Mapping[str, Sequence[PlatosPlyRecord]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 1000,
) -> dict[str, Any]:
    """Compare Match 1 (ZG-1A Procrustes) vs Match 2 (3-Seed Haar) overrides at 50M scale."""
    ov_x = [r for r in records_by_match[MATCH50M_1_ID] if r.arm == "grafted" and r.overrode_move]
    ov_y = [r for r in records_by_match[MATCH50M_2_ID] if r.arm == "grafted" and r.overrode_move]
    dx = np.array([r.delta_cp_override for r in ov_x], dtype=np.float64)
    dy = np.array([r.delta_cp_override for r in ov_y], dtype=np.float64)

    perm = _two_sample_perm_test(dx, dy, n_perm=n_perm, seed=seed)
    boot = bootstrap_diff_ci(dx, dy, n_boot=n_boot, seed=seed + 1, paired=False)

    fisher_blocks: dict[str, Any] = {}
    for thr in (150.0, 200.0, 300.0):
        x_nb = sum(1 for r in ov_x if r.cp_loss_native >= thr)
        x_resc = sum(1 for r in ov_x if r.cp_loss_native >= thr and r.cp_loss_played < thr)
        y_nb = sum(1 for r in ov_y if r.cp_loss_native >= thr)
        y_resc = sum(1 for r in ov_y if r.cp_loss_native >= thr and r.cp_loss_played < thr)

        x_safe = len(ov_x) - x_nb
        x_col = sum(1 for r in ov_x if r.cp_loss_native < thr and r.cp_loss_played >= thr)
        y_safe = len(ov_y) - y_nb
        y_col = sum(1 for r in ov_y if r.cp_loss_native < thr and r.cp_loss_played >= thr)

        fisher_blocks[f"{int(thr)}cp"] = {
            "rescue_rate_procrustes": float(x_resc / x_nb) if x_nb > 0 else 0.0,
            "rescue_rate_haar": float(y_resc / y_nb) if y_nb > 0 else 0.0,
            "rescue_fisher_p_two": float(
                exact_fisher_two_sided(x_resc, x_nb - x_resc, y_resc, y_nb - y_resc)
            ),
            "collateral_rate_procrustes": float(x_col / x_safe) if x_safe > 0 else 0.0,
            "collateral_rate_haar": float(y_col / y_safe) if y_safe > 0 else 0.0,
            "collateral_fisher_p_two": float(
                exact_fisher_two_sided(x_col, x_safe - x_col, y_col, y_safe - y_col)
            ),
        }

    shared_pairs = sorted({r.pair_idx for r in ov_x}.intersection({r.pair_idx for r in ov_y}))
    px = [
        float(np.mean([r.delta_cp_override for r in ov_x if r.pair_idx == p])) for p in shared_pairs
    ]
    py = [
        float(np.mean([r.delta_cp_override for r in ov_y if r.pair_idx == p])) for p in shared_pairs
    ]
    pair_perm = (
        paired_permutation_diff_pvalue(px, py, n_permutations=n_perm, seed=seed + 2)
        if shared_pairs
        else {"p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    pair_boot = (
        bootstrap_diff_ci(px, py, n_boot=n_boot, seed=seed + 3, paired=True)
        if shared_pairs
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )

    by_phase_gap: dict[str, Any] = {}
    for pi, ph in enumerate(PHASES):
        dpx = np.array([r.delta_cp_override for r in ov_x if r.phase == ph], dtype=np.float64)
        dpy = np.array([r.delta_cp_override for r in ov_y if r.phase == ph], dtype=np.float64)
        p_ph = _two_sample_perm_test(dpx, dpy, n_perm=n_perm, seed=seed + 50 + 10 * pi)
        b_ph = bootstrap_diff_ci(dpx, dpy, n_boot=n_boot, seed=seed + 51 + 10 * pi, paired=False)
        by_phase_gap[ph] = {
            **p_ph,
            "ci95": [float(b_ph["ci_low"]), float(b_ph["ci_high"])],
        }

    return {
        "match_x": MATCH50M_1_ID,
        "match_y": MATCH50M_2_ID,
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
        "by_phase_gap": by_phase_gap,
    }


# ---------------------------------------------------------------------------
# Part 2: Full-Game Trajectory Autopsy (50M)
# ---------------------------------------------------------------------------


def compute_50m_full_game_autopsy(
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
        "short_name": MATCH50M_META[match_id]["short_name"],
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


def compute_50m_preregistered_holm_suite(
    override_by_match: Mapping[str, Mapping[str, Any]],
    cross_match_contrast: Mapping[str, Any],
    full_game_by_match: Mapping[str, Mapping[str, Any]],
    trajs_by_match: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 4000,
) -> dict[str, Any]:
    """Run the 6-contrast pre-registered Holm-Bonferroni suite (``C1..C6``) for 50M Plato's Key."""
    m1_ov = override_by_match[MATCH50M_1_ID]["overrides_all"]
    m2_ov = override_by_match[MATCH50M_2_ID]["overrides_all"]
    m1_vs_m2 = cross_match_contrast["ply_level"]
    m1_acpl = full_game_by_match[MATCH50M_1_ID]["opening_pair_paired_arm_a_vs_b"]["acpl_contested"]
    m1_q4 = (
        override_by_match[MATCH50M_1_ID]["overrides_by_entropy_quartile"]
        .get("Q4", {})
        .get(
            "overrides",
            {
                "n_plies": 0,
                "mean_delta_cp_override": 0.0,
                "ci95_delta_cp_override": [0.0, 0.0],
                "p_one_graft_better": 1.0,
                "p_two": 1.0,
            },
        )
    )

    m1_bl_pair = _opening_pair_actor_series(
        trajs_by_match[MATCH50M_1_ID], actor="grafted", metric="blunder_150_contested"
    )
    m2_bl_pair = _opening_pair_actor_series(
        trajs_by_match[MATCH50M_2_ID], actor="grafted", metric="blunder_150_contested"
    )
    shared_c5 = sorted(set(m1_bl_pair.keys()).intersection(set(m2_bl_pair.keys())))
    x_c5 = np.array([m1_bl_pair[p] for p in shared_c5], dtype=np.float64)
    y_c5 = np.array([m2_bl_pair[p] for p in shared_c5], dtype=np.float64)
    c5_perm = (
        paired_permutation_diff_pvalue(x_c5, y_c5, n_permutations=n_perm, seed=seed)
        if shared_c5
        else {"p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    c5_boot = (
        bootstrap_diff_ci(x_c5, y_c5, n_boot=n_boot, seed=seed + 1, paired=True)
        if shared_c5
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )
    m1_ov_fg = full_game_by_match[MATCH50M_1_ID]["actor_metrics"]["grafted"]["overall"]
    m2_ov_fg = full_game_by_match[MATCH50M_2_ID]["actor_metrics"]["grafted"]["overall"]
    c5_fisher_ply = float(
        exact_fisher_two_sided(
            int(m1_ov_fg["blunders_150_contested"]),
            int(m1_ov_fg["contested_plies"]) - int(m1_ov_fg["blunders_150_contested"]),
            int(m2_ov_fg["blunders_150_contested"]),
            int(m2_ov_fg["contested_plies"]) - int(m2_ov_fg["blunders_150_contested"]),
        )
    )

    contrasts: dict[str, dict[str, Any]] = {
        "C1_m1_procrustes_override_cp_gain": {
            "description": "50M Match 1 (ZG-1A Procrustes Linear a=0.6) per-override ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n": int(m1_ov["n_plies"]),
            "estimate": float(m1_ov["mean_delta_cp_override"]),
            "ci95": list(m1_ov["ci95_delta_cp_override"]),
            "p_one": float(m1_ov["p_one_graft_better"]),
            "p_two": float(m1_ov["p_two"]),
        },
        "C2_m2_haar_override_cp_harm": {
            "description": "50M Match 2 (3-Seed Haar Linear a=0.6) per-override ΔCP_override < 0",
            "direction": "less_than_zero",
            "n": int(m2_ov["n_plies"]),
            "estimate": float(m2_ov["mean_delta_cp_override"]),
            "ci95": list(m2_ov["ci95_delta_cp_override"]),
            "p_one": float(m2_ov["p_one_native_better"]),
            "p_two": float(m2_ov["p_two"]),
        },
        "C3_m1_vs_m2_override_cp_gap": {
            "description": "50M Match 1 (Procrustes) minus Match 2 (Haar) ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n_x": int(m1_vs_m2["n_x"]),
            "n_y": int(m1_vs_m2["n_y"]),
            "estimate": float(m1_vs_m2["diff"]),
            "ci95": list(m1_vs_m2["ci95"]),
            "p_one": float(m1_vs_m2["p_one_x_gt_y"]),
            "p_two": float(m1_vs_m2["p_two"]),
        },
        "C4_m1_vs_native_contested_acpl": {
            "description": "50M Match 1 Arm A minus Native Arm B contested ACPL < 0 (paired across 50 opening pairs)",
            "direction": "less_than_zero",
            "n_pairs": int(m1_acpl["n_pairs"]),
            "estimate": float(m1_acpl["diff_grafted_minus_native"]),
            "ci95": list(m1_acpl["ci95"]),
            "p_one": float(m1_acpl["p_one_grafted_lower"]),
            "p_two": float(m1_acpl["p_two"]),
        },
        "C5_m1_vs_m2_contested_blunder_150_gap": {
            "description": "50M Match 1 Arm A minus Match 2 Arm A contested >=150cp blunder rate < 0 (paired across 50 opening pairs)",
            "direction": "less_than_zero",
            "n_pairs": len(shared_c5),
            "estimate": float(c5_boot["diff"]),
            "ci95": [float(c5_boot["ci_low"]), float(c5_boot["ci_high"])],
            "p_one": float(c5_perm["p_one_sided_less"]),
            "p_two": float(c5_perm["p_two_sided"]),
            "ply_level_fisher_p_two": c5_fisher_ply,
        },
        "C6_m1_q4_high_entropy_override_cp_gain": {
            "description": "50M Match 1 Q4 (top policy-entropy quartile) per-override ΔCP_override > 0",
            "direction": "greater_than_zero",
            "n": int(m1_q4["n_plies"]),
            "estimate": float(m1_q4["mean_delta_cp_override"]),
            "ci95": list(m1_q4["ci95_delta_cp_override"]),
            "p_one": float(m1_q4["p_one_graft_better"]),
            "p_two": float(m1_q4["p_two"]),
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
# Part 3: 1M vs 50M Live Plato's Key Cross-Scale Comparison
# ---------------------------------------------------------------------------


def compute_cross_scale_1m_vs_50m_comparison(
    interp25_summary: Mapping[str, Any] | None,
    h2h_50m_summary: Mapping[str, Any] | None,
    override_by_match_50m: Mapping[str, Mapping[str, Any]],
    full_game_by_match_50m: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare live Plato's Key 1M (INTERP #25) vs 50M (INTERP #26) across Elo, overrides, and CP."""
    m1_50m_ov = override_by_match_50m[MATCH50M_1_ID]
    m2_50m_ov = override_by_match_50m[MATCH50M_2_ID]
    m1_50m_fg = full_game_by_match_50m[MATCH50M_1_ID]
    m2_50m_fg = full_game_by_match_50m[MATCH50M_2_ID]

    def _elo_from_50m(mid: str) -> dict[str, Any]:
        if h2h_50m_summary is None:
            return {"bt_elo": 0.0, "bt_elo_ci95": [0.0, 0.0], "sprt_0_50_llr": 0.0}
        st = h2h_50m_summary["matches"][mid]["stats"]
        bt = st["bt_elo_delta"]
        return {
            "bt_elo": float(bt["elo"]),
            "bt_elo_ci95": [float(bt["ci_low"]), float(bt["ci_high"])],
            "sprt_0_50_llr": float(st["pentanomial_sprt_0_50"]["llr"]),
            "score_p1": float(st["score_p1"]),
            "wins_p1": int(st["wins_p1"]),
            "draws": int(st["draws"]),
            "losses_p1": int(st["losses_p1"]),
        }

    m1_50m_h2h = _elo_from_50m(MATCH50M_1_ID)
    m2_50m_h2h = _elo_from_50m(MATCH50M_2_ID)

    scale_50m = {
        "scale": "50M (Dense-58M L12 -> Loop-50M r4, Linear a=0.6, 100% trigger)",
        "procrustes": {
            "match_id": MATCH50M_1_ID,
            **m1_50m_h2h,
            "n_overrides": int(m1_50m_ov["counts"]["override_moves"]),
            "override_rate": float(m1_50m_ov["counts"]["override_rate_given_triggered"]),
            "mean_delta_cp_override": float(m1_50m_ov["overrides_all"]["mean_delta_cp_override"]),
            "ci95_delta_cp_override": list(m1_50m_ov["overrides_all"]["ci95_delta_cp_override"]),
            "rescue_rate_150cp": float(
                m1_50m_ov["overrides_all"]["thresholds"]["150cp"][
                    "rescue_rate_given_native_blunder"
                ]
            ),
            "collateral_rate_150cp": float(
                m1_50m_ov["overrides_all"]["thresholds"]["150cp"][
                    "collateral_rate_given_native_safe"
                ]
            ),
            "delta_acpl_contested": float(
                m1_50m_fg["delta_grafted_minus_native_pooled"]["acpl_contested"]
            ),
        },
        "haar_control": {
            "match_id": MATCH50M_2_ID,
            **m2_50m_h2h,
            "n_overrides": int(m2_50m_ov["counts"]["override_moves"]),
            "override_rate": float(m2_50m_ov["counts"]["override_rate_given_triggered"]),
            "mean_delta_cp_override": float(m2_50m_ov["overrides_all"]["mean_delta_cp_override"]),
            "ci95_delta_cp_override": list(m2_50m_ov["overrides_all"]["ci95_delta_cp_override"]),
            "rescue_rate_150cp": float(
                m2_50m_ov["overrides_all"]["thresholds"]["150cp"][
                    "rescue_rate_given_native_blunder"
                ]
            ),
            "collateral_rate_150cp": float(
                m2_50m_ov["overrides_all"]["thresholds"]["150cp"][
                    "collateral_rate_given_native_safe"
                ]
            ),
            "delta_acpl_contested": float(
                m2_50m_fg["delta_grafted_minus_native_pooled"]["acpl_contested"]
            ),
        },
        "specificity_gap_elo_procrustes_minus_haar": float(
            m1_50m_h2h["bt_elo"] - m2_50m_h2h["bt_elo"]
        ),
        "specificity_gap_delta_cp_override_procrustes_minus_haar": float(
            float(m1_50m_ov["overrides_all"]["mean_delta_cp_override"])
            - float(m2_50m_ov["overrides_all"]["mean_delta_cp_override"])
        ),
    }

    if interp25_summary is None:
        return {
            "scale_1m": None,
            "scale_50m": scale_50m,
            "cross_scale_deltas_50m_minus_1m": None,
        }

    h1 = interp25_summary["h2h_match_headlines"]
    o1 = interp25_summary["part1_override_headline"]
    f1 = interp25_summary["part3_full_game_headline"]

    def _pack_1m(mid: str) -> dict[str, Any]:
        return {
            "match_id": mid,
            "bt_elo": float(h1[mid]["bt_elo"]),
            "bt_elo_ci95": list(h1[mid]["bt_elo_ci95"]),
            "sprt_0_50_llr": float(h1[mid]["sprt_0_50_llr"]),
            "score_p1": float(h1[mid]["score_p1"]),
            "wins_p1": int(h1[mid]["wins_p1"]),
            "draws": int(h1[mid]["draws"]),
            "losses_p1": int(h1[mid]["losses_p1"]),
            "n_overrides": int(o1[mid]["n_overrides"]),
            "override_rate": float(o1[mid]["override_rate_given_triggered"]),
            "mean_delta_cp_override": float(o1[mid]["mean_delta_cp_override"]),
            "ci95_delta_cp_override": list(o1[mid]["ci95"]),
            "rescue_rate_150cp": float(o1[mid]["rescue_rate_150cp"]),
            "collateral_rate_150cp": float(o1[mid]["collateral_rate_150cp"]),
            "delta_acpl_contested": float(f1[mid]["delta_acpl_contested"]),
        }

    p1m_ent = _pack_1m(MATCH1M_1_ID)
    p1m_rnd = _pack_1m(MATCH1M_2_ID)
    p1m_haar = _pack_1m(MATCH1M_3_ID)

    scale_1m = {
        "scale": "1M (Dense-58M L12 -> Loop-1M r4, SLERP a=0.4, ~53% trigger)",
        "entropy_procrustes": p1m_ent,
        "random_procrustes": p1m_rnd,
        "entropy_haar_control": p1m_haar,
        "specificity_gap_elo_entropy_procrustes_minus_haar": float(
            p1m_ent["bt_elo"] - p1m_haar["bt_elo"]
        ),
        "specificity_gap_elo_random_procrustes_minus_haar": float(
            p1m_rnd["bt_elo"] - p1m_haar["bt_elo"]
        ),
        "specificity_gap_delta_cp_override_entropy_procrustes_minus_haar": float(
            p1m_ent["mean_delta_cp_override"] - p1m_haar["mean_delta_cp_override"]
        ),
        "specificity_gap_delta_cp_override_random_procrustes_minus_haar": float(
            p1m_rnd["mean_delta_cp_override"] - p1m_haar["mean_delta_cp_override"]
        ),
    }

    cross_deltas = {
        "procrustes_elo_50m_minus_1m_entropy": float(
            scale_50m["procrustes"]["bt_elo"] - p1m_ent["bt_elo"]
        ),
        "procrustes_elo_50m_minus_1m_random": float(
            scale_50m["procrustes"]["bt_elo"] - p1m_rnd["bt_elo"]
        ),
        "haar_elo_50m_minus_1m": float(scale_50m["haar_control"]["bt_elo"] - p1m_haar["bt_elo"]),
        "specificity_gap_elo_50m_minus_1m_entropy": float(
            scale_50m["specificity_gap_elo_procrustes_minus_haar"]
            - scale_1m["specificity_gap_elo_entropy_procrustes_minus_haar"]
        ),
        "specificity_gap_elo_50m_minus_1m_random": float(
            scale_50m["specificity_gap_elo_procrustes_minus_haar"]
            - scale_1m["specificity_gap_elo_random_procrustes_minus_haar"]
        ),
        "procrustes_override_cp_50m_minus_1m_entropy": float(
            scale_50m["procrustes"]["mean_delta_cp_override"] - p1m_ent["mean_delta_cp_override"]
        ),
        "procrustes_override_cp_50m_minus_1m_random": float(
            scale_50m["procrustes"]["mean_delta_cp_override"] - p1m_rnd["mean_delta_cp_override"]
        ),
        "specificity_gap_override_cp_50m_minus_1m_entropy": float(
            scale_50m["specificity_gap_delta_cp_override_procrustes_minus_haar"]
            - scale_1m["specificity_gap_delta_cp_override_entropy_procrustes_minus_haar"]
        ),
    }

    return {
        "scale_1m": scale_1m,
        "scale_50m": scale_50m,
        "cross_scale_deltas_50m_minus_1m": cross_deltas,
    }


# ---------------------------------------------------------------------------
# Part 4: Pooled H2H-256 #3 Closure (c1..c5, deduped by pair_idx)
# ---------------------------------------------------------------------------


def _bucket_from_pair_scores(score_w: float, score_b: float) -> str:
    total = round(float(score_w) + float(score_b), 2)
    if total == 0.0:
        return "LL"
    if total == 0.5:
        return "LD"
    if total == 1.0:
        return "WL_DD"
    if total == 1.5:
        return "WD"
    if total == 2.0:
        return "WW"
    raise ValueError(f"Invalid pair scores: white={score_w}, black={score_b}")


def pool_h2h256_chunks(
    chunk_summaries: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    elo0: float = 0.0,
    elo1: float = 50.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Pool H2H-256 #3 chunks (``c1..c5``) deduplicated by ``pair_idx`` with BT Elo & SPRT."""
    dedup_pairs: dict[int, dict[str, Any]] = {}
    duplicate_pair_indices: list[int] = []
    per_chunk: list[dict[str, Any]] = []

    for chunk_name, summary in chunk_summaries:
        prs = list(summary.get("pair_records", []))
        st = summary.get("stats", {})
        c_pids: list[int] = []
        for pr in prs:
            pid = int(pr["pair_idx"])
            c_pids.append(pid)
            if pid in dedup_pairs:
                duplicate_pair_indices.append(pid)
            else:
                dedup_pairs[pid] = {
                    "chunk": chunk_name,
                    "pair_idx": pid,
                    "opening_fen": str(pr.get("opening_fen", "")),
                    "score_p1_as_white": float(pr["score_p1_as_white"]),
                    "score_p1_as_black": float(pr["score_p1_as_black"]),
                    "bucket": _bucket_from_pair_scores(
                        float(pr["score_p1_as_white"]), float(pr["score_p1_as_black"])
                    ),
                    "plies_w": int(pr.get("plies_w", 0)),
                    "plies_b": int(pr.get("plies_b", 0)),
                }
        per_chunk.append(
            {
                "chunk": chunk_name,
                "n_pairs": len(prs),
                "n_games": int(st.get("total_games", len(prs) * 2)),
                "pair_indices": sorted(c_pids),
                "wins_p1": int(st.get("wins_p1", 0)),
                "draws": int(st.get("draws", 0)),
                "losses_p1": int(st.get("losses_p1", 0)),
                "score_p1": float(st.get("score_p1", 0.0)),
                "bt_elo": float(st.get("bt_elo_delta", {}).get("elo", 0.0)),
                "claim_draw_true_count": int(summary.get("claim_draw_true_count", 0)),
            }
        )

    ordered_pids = sorted(dedup_pairs.keys())
    ordered_pairs = [dedup_pairs[p] for p in ordered_pids]
    n_pairs = len(ordered_pairs)
    n_games = n_pairs * 2

    wins_p1 = 0
    draws = 0
    losses_p1 = 0
    white_score = 0.0
    black_score = 0.0
    pent = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    pair_diffs: list[float] = []
    pair_totals: list[float] = []
    game_outcomes: list[float] = []
    total_plies = 0

    for pr in ordered_pairs:
        sw = float(pr["score_p1_as_white"])
        sb = float(pr["score_p1_as_black"])
        white_score += sw
        black_score += sb
        pent[pr["bucket"]] += 1
        pair_totals.append(float(sw + sb))
        pair_diffs.append(float((sw + sb) - 1.0))
        total_plies += int(pr["plies_w"]) + int(pr["plies_b"])

        for sc in (sw, sb):
            game_outcomes.append(sc)
            if sc == 1.0:
                wins_p1 += 1
            elif sc == 0.5:
                draws += 1
            else:
                losses_p1 += 1

    total_score = float(wins_p1 + 0.5 * draws)
    score_rate = float(total_score / n_games) if n_games > 0 else 0.0

    # Opening-pair stats
    pair_advs = np.array([0.5 * d for d in pair_diffs], dtype=np.float64)
    zeros = np.zeros_like(pair_advs)
    pair_perm = (
        paired_permutation_diff_pvalue(pair_advs, zeros, n_permutations=n_perm, seed=seed)
        if n_pairs > 0
        else {"p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )
    pair_boot = (
        bootstrap_diff_ci(0.5 + pair_advs, zeros, n_boot=n_boot, seed=seed + 1, paired=True)
        if n_pairs > 0
        else {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std_error": 0.0}
    )
    pos_pairs = pent["WD"] + pent["WW"]
    neg_pairs = pent["LL"] + pent["LD"]
    non_tied_pairs = pos_pairs + neg_pairs
    pair_binom_p_two = (
        float(exact_binomial_two_sided(pos_pairs, non_tied_pairs, 0.5))
        if non_tied_pairs > 0
        else 1.0
    )
    game_non_tied = wins_p1 + losses_p1
    game_binom_p_two = (
        float(exact_binomial_two_sided(wins_p1, game_non_tied, 0.5)) if game_non_tied > 0 else 1.0
    )

    # Bradley-Terry Elo + 95% CI (opening-pair cluster bootstrap)
    if game_outcomes:
        opp_res = OpponentMatchResult(
            opponent="scale_50m_dense",
            anchor_elo=0.0,
            outcomes=tuple(game_outcomes),
            pair_outcomes=tuple(pair_totals),
        )
        bt_est = estimate_bradley_terry_elo(
            [opp_res],
            n_bootstrap=n_boot,
            ci_level=0.95,
            seed=seed + 2,
        )
        bt_block = {
            "elo": round(float(bt_est.elo), 2),
            "ci_low": round(float(bt_est.ci_low), 2),
            "ci_high": round(float(bt_est.ci_high), 2),
            "std_error": round(float(bt_est.std_error), 2),
            "n_bootstrap": int(n_boot),
            "total_games": int(bt_est.total_games),
            "total_score": float(bt_est.total_score),
            "score_rate": float(bt_est.score_rate),
            "bound_type": str(bt_est.bound_type),
        }
    else:
        bt_block = {
            "elo": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "std_error": 0.0,
            "n_bootstrap": int(n_boot),
            "total_games": 0,
            "total_score": 0.0,
            "score_rate": 0.0,
            "bound_type": "empty",
        }

    # Pentanomial SPRT(elo0, elo1)
    lbound, ubound = compute_sprt_bounds(alpha=alpha, beta=beta)
    llr = compute_pentanomial_llr(
        pent["LL"],
        pent["LD"],
        pent["WL_DD"],
        pent["WD"],
        pent["WW"],
        elo0=elo0,
        elo1=elo1,
    )
    if llr >= ubound:
        sprt_decision = "H1_accepted"
    elif llr <= lbound:
        sprt_decision = "H0_accepted"
    else:
        sprt_decision = "inconclusive"

    return {
        "matchup": "LoopChess-50M (R=8, MCTS-256) vs Dense-scale_50m (MCTS-256)",
        "chunks_included": [c["chunk"] for c in per_chunk],
        "per_chunk": per_chunk,
        "total_pairs": n_pairs,
        "total_games": n_games,
        "unique_pair_indices": ordered_pids,
        "duplicate_pair_indices_dropped": duplicate_pair_indices,
        "wins_p1": wins_p1,
        "draws": draws,
        "losses_p1": losses_p1,
        "score_p1": total_score,
        "score_rate_p1": score_rate,
        "white_score_p1": float(white_score),
        "black_score_p1": float(black_score),
        "total_plies": total_plies,
        "mean_plies": float(total_plies / n_games) if n_games > 0 else 0.0,
        "pentanomial": pent,
        "pair_diffs": pair_diffs,
        "game_binomial": {
            "wins_p1": wins_p1,
            "losses_p1": losses_p1,
            "draws": draws,
            "p_two_sided": game_binom_p_two,
        },
        "opening_pair_binomial": {
            "positive_pairs": pos_pairs,
            "negative_pairs": neg_pairs,
            "tied_pairs": pent["WL_DD"],
            "p_two_sided": pair_binom_p_two,
        },
        "opening_pair_permutation": {
            "n_pairs": n_pairs,
            "observed_mean_adv": float(np.mean(pair_advs)) if n_pairs > 0 else 0.0,
            "p_one_sided_greater": float(pair_perm["p_one_sided_greater"]),
            "p_one_sided_less": float(pair_perm["p_one_sided_less"]),
            "p_two_sided": float(pair_perm["p_two_sided"]),
        },
        "opening_pair_cluster_bootstrap": {
            "n_bootstrap": int(n_boot),
            "score_rate_p1_95ci": [float(pair_boot["ci_low"]), float(pair_boot["ci_high"])],
        },
        "bt_elo_delta": bt_block,
        "pentanomial_sprt_0_50": {
            "elo0": float(elo0),
            "elo1": float(elo1),
            "alpha": float(alpha),
            "beta": float(beta),
            "llr": round(float(llr), 6),
            "lower_bound": round(float(lbound), 6),
            "upper_bound": round(float(ubound), 6),
            "decision": sprt_decision,
        },
    }


# ---------------------------------------------------------------------------
# End-to-end report & compact summary builders
# ---------------------------------------------------------------------------


def run_interp26_analysis(
    games_by_match: Mapping[str, Sequence[PlatosParsedGame]],
    telemetry_by_match: Mapping[str, Mapping[tuple[int, str, int], PlyTelemetryRow]],
    alignment_audits: Mapping[str, Mapping[str, Any]],
    eval_white_by_fen4: Mapping[str, float],
    native_policy_by_fen4: Mapping[str, Mapping[str, Any]],
    *,
    h2h_50m_summary: Mapping[str, Any] | None = None,
    transforms_audit: Mapping[str, Any] | None = None,
    interp25_summary: Mapping[str, Any] | None = None,
    h2h256_chunks: Sequence[tuple[str, Mapping[str, Any]]] = (),
    h2h256_pgn_audits: Mapping[str, Mapping[str, Any]] | None = None,
    stockfish_version: str = "Stockfish 17.1",
    stockfish_depth: int = 10,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute the full ``INTERP #26`` 50M Plato's Key autopsy + 84g H2H-256 #3 pooled closure."""
    records_by_match: dict[str, list[PlatosPlyRecord]] = {}
    record_audits: dict[str, dict[str, Any]] = {}
    override_by_match: dict[str, dict[str, Any]] = {}
    full_game_by_match: dict[str, dict[str, Any]] = {}
    trajs_by_match: dict[str, list[dict[str, Any]]] = {}

    for idx, mid in enumerate(MATCH50M_ORDER):
        recs, r_aud = build_50m_ply_records(
            games_by_match[mid],
            telemetry_by_match[mid],
            eval_white_by_fen4,
            native_policy_by_fen4,
            match_id=mid,
        )
        records_by_match[mid] = recs
        record_audits[mid] = r_aud
        override_by_match[mid] = compute_50m_match_override_anatomy(
            recs, match_id=mid, n_boot=n_boot, n_perm=n_perm, seed=seed + 400 * idx
        )
        fg_sum, trajs = compute_50m_full_game_autopsy(
            games_by_match[mid],
            eval_white_by_fen4,
            match_id=mid,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 3000 + 400 * idx,
        )
        full_game_by_match[mid] = fg_sum
        trajs_by_match[mid] = trajs

    cross_match_contrast = compute_50m_cross_match_contrast(
        records_by_match, n_boot=n_boot, n_perm=n_perm, seed=seed + 1500
    )
    holm_suite = compute_50m_preregistered_holm_suite(
        override_by_match,
        cross_match_contrast,
        full_game_by_match,
        trajs_by_match,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 4500,
    )
    cross_scale = compute_cross_scale_1m_vs_50m_comparison(
        interp25_summary,
        h2h_50m_summary,
        override_by_match,
        full_game_by_match,
    )
    h2h256_pooled = (
        pool_h2h256_chunks(h2h256_chunks, n_boot=n_boot, n_perm=n_perm, seed=seed + 6000)
        if h2h256_chunks
        else None
    )

    total_games_50m = sum(len(games_by_match[m]) for m in MATCH50M_ORDER)
    total_plies_50m = sum(len(records_by_match[m]) for m in MATCH50M_ORDER)
    total_overrides_50m = sum(
        int(override_by_match[m]["counts"]["override_moves"]) for m in MATCH50M_ORDER
    )
    total_missing_sf = sum(int(record_audits[m]["missing_sf_total"]) for m in MATCH50M_ORDER)
    total_missing_nat = sum(int(record_audits[m]["missing_native_policy"]) for m in MATCH50M_ORDER)
    all_align_ok = all(bool(alignment_audits[m]["all_checks_passed"]) for m in MATCH50M_ORDER)
    all_h2h256_pgn_ok = (
        all(bool(v["passed"]) for v in h2h256_pgn_audits.values()) if h2h256_pgn_audits else True
    )
    transforms_ok = bool(transforms_audit["all_passed"]) if transforms_audit is not None else True

    h2h_50m_headlines: dict[str, Any] = {}
    if h2h_50m_summary is not None:
        for mid in MATCH50M_ORDER:
            if mid in h2h_50m_summary.get("matches", {}):
                st = h2h_50m_summary["matches"][mid]["stats"]
                bt = st["bt_elo_delta"]
                h2h_50m_headlines[mid] = {
                    "score_p1": float(st["score_p1"]),
                    "score_rate_p1": float(st["score_rate_p1"]),
                    "wins_p1": int(st["wins_p1"]),
                    "draws": int(st["draws"]),
                    "losses_p1": int(st["losses_p1"]),
                    "pentanomial": dict(st["pentanomial"]),
                    "bt_elo": float(bt["elo"]),
                    "bt_elo_ci95": [float(bt["ci_low"]), float(bt["ci_high"])],
                    "pair_perm_p_two": float(st["opening_pair_permutation"]["p_two_sided"]),
                    "sprt_0_50_llr": float(st["pentanomial_sprt_0_50"]["llr"]),
                    "sprt_0_50_decision": str(st["pentanomial_sprt_0_50"]["decision"]),
                }

    report: dict[str, Any] = {
        "experiment": "INTERP #26 — Live 200-Game Plato's Key 50M Stockfish-17.1 d=10 Autopsy + 84-Game H2H-256 #3 Pooled Closure",
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "engine": {
            "stockfish_version": str(stockfish_version),
            "stockfish_depth": int(stockfish_depth),
            "cp_clip": float(CP_CLIP),
            "contested_eval_cap": float(CONTESTED_EVAL_CAP),
        },
        "totals": {
            "platos_50m_matches": len(MATCH50M_ORDER),
            "platos_50m_games": total_games_50m,
            "platos_50m_plies": total_plies_50m,
            "platos_50m_overrides_evaluated": total_overrides_50m,
            "missing_sf_fens": total_missing_sf,
            "missing_native_policy_fens": total_missing_nat,
            "claim_draw_true_count": 0,
            "all_alignment_checks_passed": bool(
                all_align_ok
                and all_h2h256_pgn_ok
                and transforms_ok
                and total_missing_sf == 0
                and total_missing_nat == 0
            ),
            "h2h256_pooled_games": int(h2h256_pooled["total_games"]) if h2h256_pooled else 0,
        },
        "h2h_50m_headlines": h2h_50m_headlines,
        "integrity_audits": {
            "platos_50m_alignment_by_match": {m: dict(alignment_audits[m]) for m in MATCH50M_ORDER},
            "platos_50m_record_build_by_match": record_audits,
            "fitted_transforms_orthogonality": transforms_audit,
            "h2h256_pgn_forensic_by_chunk": dict(h2h256_pgn_audits) if h2h256_pgn_audits else {},
        },
        "part1_50m_override_anatomy": {
            "by_match": override_by_match,
            "procrustes_vs_haar_contrast": cross_match_contrast,
        },
        "part2_50m_full_game_autopsy": full_game_by_match,
        "part3_cross_scale_1m_vs_50m": cross_scale,
        "part4_h2h256_pooled_closure": h2h256_pooled,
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


def build_compact_interp26_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a concise, publication-ready summary JSON from the full ``INTERP #26`` report."""
    p1 = report["part1_50m_override_anatomy"]["by_match"]
    contrast = report["part1_50m_override_anatomy"]["procrustes_vs_haar_contrast"]
    p2 = report["part2_50m_full_game_autopsy"]
    p3 = report["part3_cross_scale_1m_vs_50m"]
    p4 = report["part4_h2h256_pooled_closure"]
    holm = report["preregistered_holm_suite"]

    override_table: dict[str, Any] = {}
    full_game_table: dict[str, Any] = {}
    for mid in MATCH50M_ORDER:
        ov = p1[mid]["overrides_all"]
        t150 = ov["thresholds"]["150cp"]
        t200 = ov["thresholds"]["200cp"]
        t300 = ov["thresholds"]["300cp"]
        override_table[mid] = {
            "n_arm_a_moves": int(p1[mid]["counts"]["arm_a_total_moves"]),
            "n_overrides": int(ov["n_plies"]),
            "override_rate": float(p1[mid]["counts"]["override_rate_given_triggered"]),
            "mean_delta_cp_override": float(ov["mean_delta_cp_override"]),
            "median_delta_cp_override": float(ov["median_delta_cp_override"]),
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
            "rescued_300cp": int(t300["n_rescued"]),
            "collateral_300cp": int(t300["n_collateral_injected"]),
            "net_blunder_reduction_300cp": int(t300["net_blunder_reduction"]),
            "total_cp_saved_match": float(
                p1[mid]["opening_pair_cluster_overrides"]["total_cp_saved_match"]
            ),
            "by_phase_mean_delta_cp": {
                ph: {
                    "n_overrides": int(p1[mid]["overrides_by_phase"][ph]["n_plies"]),
                    "mean_delta_cp_override": float(
                        p1[mid]["overrides_by_phase"][ph]["mean_delta_cp_override"]
                    ),
                    "p_two": float(p1[mid]["overrides_by_phase"][ph]["p_two"]),
                }
                for ph in PHASES
            },
            "by_entropy_quartile": {
                qk: {
                    "n_triggered": int(qv["n_triggered"]),
                    "n_overrides": int(qv["n_overrides"]),
                    "override_rate": float(qv["override_rate"]),
                    "mean_delta_cp_override": float(qv["overrides"]["mean_delta_cp_override"]),
                    "p_two": float(qv["overrides"]["p_two"]),
                    "net_reduction_150cp": int(
                        qv["overrides"]["thresholds"]
                        .get("150cp", {})
                        .get("net_blunder_reduction", 0)
                    ),
                }
                for qk, qv in p1[mid]["overrides_by_entropy_quartile"].items()
            },
            "entropy_correlations": p1[mid]["entropy_correlations"],
        }

        fg_a = p2[mid]["actor_metrics"]["grafted"]["overall"]
        fg_b = p2[mid]["actor_metrics"]["native"]["overall"]
        fb150 = p2[mid]["first_blunder"]["first_decisive_150"]
        conv200 = p2[mid]["winning_conversion"]["ge_200cp"]
        full_game_table[mid] = {
            "score_a": float(p2[mid]["score_a"]),
            "acpl_contested_grafted": float(fg_a["acpl_contested"]),
            "acpl_contested_native": float(fg_b["acpl_contested"]),
            "delta_acpl_contested": float(
                p2[mid]["delta_grafted_minus_native_pooled"]["acpl_contested"]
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

    h2h256_compact = None
    if p4 is not None:
        h2h256_compact = {
            "matchup": p4["matchup"],
            "chunks_included": p4["chunks_included"],
            "total_pairs": int(p4["total_pairs"]),
            "total_games": int(p4["total_games"]),
            "wins_p1": int(p4["wins_p1"]),
            "draws": int(p4["draws"]),
            "losses_p1": int(p4["losses_p1"]),
            "score_p1": float(p4["score_p1"]),
            "score_rate_p1": float(p4["score_rate_p1"]),
            "pentanomial": p4["pentanomial"],
            "bt_elo_delta": p4["bt_elo_delta"],
            "pentanomial_sprt_0_50": p4["pentanomial_sprt_0_50"],
            "opening_pair_permutation_p_two": float(p4["opening_pair_permutation"]["p_two_sided"]),
            "game_binomial_p_two": float(p4["game_binomial"]["p_two_sided"]),
        }

    summary = {
        "experiment": report["experiment"],
        "repo_root": ".",
        "compute_cost_usd": report["compute_cost_usd"],
        "engine": report["engine"],
        "totals": report["totals"],
        "hygiene_passed": bool(report["integrity_audits"]["hygiene_passed"]),
        "h2h_50m_headlines": report["h2h_50m_headlines"],
        "part1_50m_override_headline": override_table,
        "part1_50m_procrustes_vs_haar_override_contrast": {
            "ply_level_diff": float(contrast["ply_level"]["diff"]),
            "ply_level_ci95": list(contrast["ply_level"]["ci95"]),
            "ply_level_p_two": float(contrast["ply_level"]["p_two"]),
            "opening_pair_diff": float(contrast["opening_pair_paired"]["diff"]),
            "opening_pair_ci95": list(contrast["opening_pair_paired"]["ci95"]),
            "opening_pair_p_two": float(contrast["opening_pair_paired"]["p_two"]),
            "fisher_blunder_rates": contrast["fisher_blunder_rates"],
        },
        "part2_50m_full_game_headline": full_game_table,
        "part3_cross_scale_1m_vs_50m": p3,
        "part4_h2h256_pooled_closure": h2h256_compact,
        "preregistered_holm_suite": holm,
    }
    return sanitize_for_json(summary)
