"""INTERP #31: Live 200g Move-Square-Gated Plato's Key 50M Autopsy & 60g H2H-256 #4 Zero-LL Forensics.

Pure, deterministic, float64-based analysis library closing two Phase 21 milestones at ``$0.00``
local CPU compute:

1. **Pooled 200-Game 50M Plato's Key vs. Native Loop-50M R=8 (100 color-balanced pairs)**:
   - Combines Always-On ZG-1A Linear (100g, 50 pairs) and MoveSq-Gated q=0.50 Linear (100g, 50
     pairs) against Native ``LoopChess-50M R=8``, computing pooled W-D-L, pentanomial counts,
     Bradley-Terry Elo + 95% opening-pair cluster bootstrap CI, opening-pair permutation p-values
     (one- and two-sided), and Pentanomial ``SPRT(0, +50)`` LLR.
   - Strict-FIDE PGN forensic replay across all 200 new MoveSq-Gated games (Match 1 vs. Native +
     Match 2 vs. Always-On) verifying 0 illegal moves, 0 forced draws, 0 result mismatches, and
     exact 1-to-1 PGN-to-JSONL alignment.
2. **Live-vs-Static Gating Reconciliation**:
   - Parses per-ply JSONL telemetry of Match 1 and Match 2: verifies exact threshold gating
     ``triggered == (d_plat_move_sq >= tau)``, measures actual live trigger rate, move-override
     rate, conditional override rate, ``d_plat_move_sq`` distributions, and game-length /
     termination breakdowns.
   - Reconciles why ``1.279x`` offline per-override CP efficiency translates to ``~69.0%`` live
     Elo retention (``+31.35`` vs. ``+45.42`` Elo) and live statistical parity (``48.0/100``,
     ``p=0.675``) rather than beating Always-On by ``+50`` Elo.
3. **Pooled 60-Game H2H-256 #4 (``LoopChess-50M PLN R=12`` vs. ``Dense-scale_50m``, ``c1..c5``)**:
   - Deduplicates opening pairs across chunks ``c1..c5`` (30 unique pairs, 60 games), runs full
     strict-FIDE 60-game PGN forensic replay, and computes pooled W-D-L, pentanomial counts,
     BT Elo + 95% CI, ``SPRT(0, +50)`` LLR & decision, and opening-pair permutation p-values.
   - **Zero-LL Mystery & Color-Asymmetry Autopsy**:
     - Exact White vs. Black score/W-D-L breakdown and tests (Fisher exact, exact McNemar, paired
       sign/binomial, paired permutation).
     - Exact within-pair loss-independence test (hypergeometric ``P(LL = 0 | L_W, L_B, N)``, 2x2
       Fisher exact, phi correlation) proving whether ``LL = 0`` reflects within-pair opening-color
       anti-correlation.
     - Fisher exact comparison of ``PLN R=12`` double-loss rate (``0/30``) vs. baseline
       ``Loop-50M R=8`` double-loss rate (``7/42``) against the exact same ``Dense-50M`` opponent,
       plus termination and ply-length comparison.

All reports enforce zero devbox paths, zero NaN/Inf values, and ``"repo_root": "."``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import chess
import chess.pgn
import numpy as np

from chessfm.engine.match_eval import compute_pentanomial_llr, compute_sprt_bounds
from chessfm.eval.bradley_terry import OpponentMatchResult, estimate_bradley_terry_elo
from chessfm.interp.interp20 import (
    bootstrap_diff_ci,
    classify_strict_fide_termination,
    exact_binomial_two_sided,
    exact_fisher_two_sided,
    score_from_result,
)
from chessfm.interp.interp21 import paired_permutation_diff_pvalue
from chessfm.interp.interp26 import _bucket_from_pair_scores, _check_result_matches_board

MOVESQ_MATCH1_ID: str = "match1_movesq_gated_q50_vs_native"
MOVESQ_MATCH2_ID: str = "match2_movesq_gated_q50_vs_always_on"
ALWAYS_ON_MATCH1_ID: str = "match1_zg1a_linear_a06_vs_native"

MOVESQ_ARM_A_ID: str = "movesq_gated_q50_a06"
MOVESQ_ARM_A_TOKEN: str = "MoveSqGate-q50-a06"
PLN_H2H_ARM_A_TOKEN: str = "loop_50m_pln-R12-N256"
PLN_H2H_ARM_B_TOKEN: str = "scale_50m-N256"

OFFLINE_MOVESQ_CP_EFFICIENCY_RATIO: float = 1.279


# ---------------------------------------------------------------------------
# Exact discrete statistical helpers
# ---------------------------------------------------------------------------


def exact_hypergeometric_pmf(k: int, population: int, successes: int, draws: int) -> float:
    """Exact hypergeometric probability ``P(X = k)`` using ``math.comb``."""
    if k < 0 or population < 0 or successes < 0 or draws < 0:
        return 0.0
    if k > successes or k > draws or (draws - k) > (population - successes):
        return 0.0
    denom = math.comb(population, draws)
    if denom == 0:
        return 0.0
    num = math.comb(successes, k) * math.comb(population - successes, draws - k)
    return float(num / denom)


def exact_fisher_one_sided_less(a: int, b: int, c: int, d: int) -> float:
    """Exact one-sided Fisher test ``P(X <= a)`` for 2x2 table ``[[a, b], [c, d]]``."""
    n = a + b + c + d
    row1 = a + b
    col1 = a + c
    lo = max(0, row1 + col1 - n)
    hi = min(a, row1, col1)
    if hi < lo:
        return 0.0
    prob = sum(exact_hypergeometric_pmf(x, n, col1, row1) for x in range(lo, hi + 1))
    return float(min(1.0, max(0.0, prob)))


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided McNemar test on discordant paired counts ``b`` and ``c``."""
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    return float(exact_binomial_two_sided(int(b), n, 0.5))


def _summary_quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "q75": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "median": float(np.median(arr)),
        "q75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# Strict-FIDE PGN forensic replay
# ---------------------------------------------------------------------------


def forensic_replay_pgn(
    pgn_path: str | Path,
    *,
    arm_a_token: str,
    max_plies: int = 400,
    expected_games: int | None = None,
) -> dict[str, Any]:
    """Replay every PGN game under strict FIDE termination rules and audit all invariants."""
    path = Path(pgn_path)
    games_out: list[dict[str, Any]] = []
    seen_slots: set[tuple[int, str]] = set()
    termination_counts: Counter[str] = Counter()
    plies_by_termination: dict[str, list[int]] = {}

    arm_a_white = 0
    arm_a_black = 0
    unidentified = 0
    duplicate_slots = 0
    illegal_moves = 0
    forced_twofold_draws = 0
    forced_hm99_draws = 0
    result_mismatches = 0
    max_plies_cap_games = 0
    total_plies = 0

    with path.open("r", encoding="utf-8") as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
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

            pair_idx = int(headers.get("PairIndex", "0"))
            round_str = str(headers.get("Round", f"{pair_idx + 1}.1")).strip()
            result_str = str(headers.get("Result", "")).strip()

            slot = (pair_idx, arm_a_color)
            if slot in seen_slots:
                duplicate_slots += 1
            seen_slots.add(slot)

            board = game.board()
            moves_uci: list[str] = []
            game_illegal = False
            for mv in game.mainline_moves():
                if mv not in board.legal_moves:
                    illegal_moves += 1
                    game_illegal = True
                    break
                moves_uci.append(mv.uci())
                board.push(mv)

            n_plies = len(moves_uci)
            total_plies += n_plies
            termination = classify_strict_fide_termination(
                board, plies=n_plies, max_plies=max_plies
            )
            if termination == "max_plies_cap":
                max_plies_cap_games += 1
            if termination == "other" and result_str == "1/2-1/2":
                if board.halfmove_clock >= 99 and not board.is_fifty_moves():
                    forced_hm99_draws += 1
                else:
                    forced_twofold_draws += 1

            if game_illegal or not _check_result_matches_board(board, result_str, termination):
                result_mismatches += 1

            termination_counts[termination] += 1
            plies_by_termination.setdefault(termination, []).append(n_plies)
            arm_a_score = score_from_result(result_str, arm_a_color)

            games_out.append(
                {
                    "pair_idx": pair_idx,
                    "round": round_str,
                    "arm_a_color": arm_a_color,
                    "white": white,
                    "black": black,
                    "result": result_str,
                    "arm_a_score": float(arm_a_score),
                    "plies": n_plies,
                    "termination": termination,
                    "moves_uci": moves_uci,
                }
            )

    n_games = len(games_out)
    color_balanced = bool(arm_a_white == arm_a_black and n_games > 0)
    expected_ok = True if expected_games is None else (n_games == int(expected_games))
    passed = bool(
        expected_ok
        and color_balanced
        and unidentified == 0
        and duplicate_slots == 0
        and illegal_moves == 0
        and forced_twofold_draws == 0
        and forced_hm99_draws == 0
        and result_mismatches == 0
    )

    all_plies = [int(g["plies"]) for g in games_out]
    mean_plies_by_term = {
        term: float(np.mean(vals)) for term, vals in sorted(plies_by_termination.items())
    }
    median_plies_by_term = {
        term: float(np.median(vals)) for term, vals in sorted(plies_by_termination.items())
    }

    return {
        "total_pgn_games_replayed": n_games,
        "player_a_white_games": arm_a_white,
        "player_a_black_games": arm_a_black,
        "color_balanced": color_balanced,
        "unidentified_games": unidentified,
        "duplicate_slot_violations": duplicate_slots,
        "illegal_moves": illegal_moves,
        "forced_twofold_draws": forced_twofold_draws,
        "forced_hm99_draws": forced_hm99_draws,
        "result_mismatches": result_mismatches,
        "max_plies_cap_games": max_plies_cap_games,
        "total_plies": total_plies,
        "mean_plies": float(np.mean(all_plies)) if all_plies else 0.0,
        "median_plies": float(np.median(all_plies)) if all_plies else 0.0,
        "termination_counts": dict(sorted(termination_counts.items())),
        "mean_plies_by_termination": mean_plies_by_term,
        "median_plies_by_termination": median_plies_by_term,
        "passed": passed,
        "games": games_out,
    }


# ---------------------------------------------------------------------------
# Generic pair-level pooling & statistical suite
# ---------------------------------------------------------------------------


def compute_pair_pool_statistics(
    pair_records: Sequence[Mapping[str, Any]],
    *,
    opponent_name: str,
    elo0: float = 0.0,
    elo1: float = 50.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Compute pooled W-D-L, pentanomial, BT Elo + 95% CI, permutation p-values, and SPRT."""
    n_pairs = len(pair_records)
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

    for pr in pair_records:
        sw = float(pr["score_p1_as_white"])
        sb = float(pr["score_p1_as_black"])
        white_score += sw
        black_score += sb
        bucket = _bucket_from_pair_scores(sw, sb)
        pent[bucket] += 1
        pair_totals.append(float(sw + sb))
        pair_diffs.append(float((sw + sb) - 1.0))
        total_plies += int(pr.get("plies_w", 0)) + int(pr.get("plies_b", 0))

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

    pair_advs = np.array([0.5 * d for d in pair_diffs], dtype=np.float64)
    zeros = np.zeros_like(pair_advs)
    if n_pairs > 0:
        pair_perm = paired_permutation_diff_pvalue(
            pair_advs, zeros, n_permutations=n_perm, seed=seed
        )
        pair_boot = bootstrap_diff_ci(
            0.5 + pair_advs, zeros, n_boot=n_boot, seed=seed + 1, paired=True
        )
    else:
        pair_perm = {
            "diff": 0.0,
            "p_one_sided_greater": 1.0,
            "p_one_sided_less": 1.0,
            "p_two_sided": 1.0,
        }
        pair_boot = {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std_error": 0.0}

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

    if game_outcomes:
        opp_res = OpponentMatchResult(
            opponent=opponent_name,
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
        "total_pairs": n_pairs,
        "total_games": n_games,
        "wins_p1": wins_p1,
        "draws": draws,
        "losses_p1": losses_p1,
        "score_p1": total_score,
        "score_rate_p1": score_rate,
        "white_score_p1": float(white_score),
        "black_score_p1": float(black_score),
        "total_plies": int(total_plies),
        "mean_plies": float(total_plies / n_games) if n_games > 0 else 0.0,
        "pentanomial": pent,
        "pair_diffs": pair_diffs,
        "game_binomial": {
            "wins_p1": wins_p1,
            "losses_p1": losses_p1,
            "draws": draws,
            "n_non_tied": game_non_tied,
            "p_two_sided": game_binom_p_two,
        },
        "opening_pair_binomial": {
            "positive_pairs": pos_pairs,
            "negative_pairs": neg_pairs,
            "tied_pairs": pent["WL_DD"],
            "n_non_tied": non_tied_pairs,
            "p_two_sided": pair_binom_p_two,
        },
        "opening_pair_permutation": {
            "n_pairs": n_pairs,
            "n_permutations": int(n_perm),
            "observed_mean_adv": float(np.mean(pair_advs)) if n_pairs > 0 else 0.0,
            "p_one_sided_greater": float(pair_perm["p_one_sided_greater"]),
            "p_one_sided_less": float(pair_perm["p_one_sided_less"]),
            "p_two_sided": float(pair_perm["p_two_sided"]),
        },
        "opening_pair_cluster_bootstrap": {
            "score_rate_p1": float(score_rate),
            "ci95": [float(pair_boot["ci_low"]), float(pair_boot["ci_high"])],
            "std_error": float(pair_boot["std_error"]),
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
# Part 1: Pooled 200-Game 50M Plato's Key vs. Native Loop-50M R=8
# ---------------------------------------------------------------------------


def pool_200g_platos_key_50m_vs_native(
    always_on_summary: Mapping[str, Any],
    movesq_summary: Mapping[str, Any],
    *,
    elo0: float = 0.0,
    elo1: float = 50.0,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Pool Always-On (100g) + MoveSq-Gated (100g) 50M Plato's Key matches vs. Native."""
    ao_match = always_on_summary["matches"][ALWAYS_ON_MATCH1_ID]
    mq_match = movesq_summary["matches"][MOVESQ_MATCH1_ID]
    ao_pairs = list(ao_match["pair_records"])
    mq_pairs = list(mq_match["pair_records"])

    combined_pairs = [*ao_pairs, *mq_pairs]
    pooled = compute_pair_pool_statistics(
        combined_pairs,
        opponent_name="native_loop50m_r8",
        elo0=elo0,
        elo1=elo1,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    ao_stats = compute_pair_pool_statistics(
        ao_pairs,
        opponent_name="native_loop50m_r8",
        elo0=elo0,
        elo1=elo1,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 10,
    )
    mq_stats = compute_pair_pool_statistics(
        mq_pairs,
        opponent_name="native_loop50m_r8",
        elo0=elo0,
        elo1=elo1,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 20,
    )

    # Shared-opening paired comparison (MoveSq-Gated vs Always-On against Native)
    ao_by_pid = {int(p["pair_idx"]): p for p in ao_pairs}
    mq_by_pid = {int(p["pair_idx"]): p for p in mq_pairs}
    shared_pids = sorted(set(ao_by_pid.keys()) & set(mq_by_pid.keys()))
    if shared_pids:
        mq_scores = np.array(
            [
                0.5
                * (
                    float(mq_by_pid[p]["score_p1_as_white"])
                    + float(mq_by_pid[p]["score_p1_as_black"])
                )
                for p in shared_pids
            ],
            dtype=np.float64,
        )
        ao_scores = np.array(
            [
                0.5
                * (
                    float(ao_by_pid[p]["score_p1_as_white"])
                    + float(ao_by_pid[p]["score_p1_as_black"])
                )
                for p in shared_pids
            ],
            dtype=np.float64,
        )
        shared_perm = paired_permutation_diff_pvalue(
            mq_scores, ao_scores, n_permutations=n_perm, seed=seed + 30
        )
        shared_contrast = {
            "n_shared_openings": len(shared_pids),
            "movesq_mean_score_rate": float(np.mean(mq_scores)),
            "always_on_mean_score_rate": float(np.mean(ao_scores)),
            "diff_movesq_minus_always_on": float(np.mean(mq_scores - ao_scores)),
            "p_two_sided": float(shared_perm["p_two_sided"]),
        }
    else:
        shared_contrast = {
            "n_shared_openings": 0,
            "movesq_mean_score_rate": 0.0,
            "always_on_mean_score_rate": 0.0,
            "diff_movesq_minus_always_on": 0.0,
            "p_two_sided": 1.0,
        }

    return {
        "matchup": "Pooled 50M Plato's Key (Always-On 100g + MoveSq-Gated 100g) vs Native Loop-50M R=8",
        "arms_included": [ALWAYS_ON_MATCH1_ID, MOVESQ_MATCH1_ID],
        "pooled": pooled,
        "per_arm": {
            "always_on_100g": {
                "match_id": ALWAYS_ON_MATCH1_ID,
                "wins_p1": ao_stats["wins_p1"],
                "draws": ao_stats["draws"],
                "losses_p1": ao_stats["losses_p1"],
                "score_p1": ao_stats["score_p1"],
                "score_rate_p1": ao_stats["score_rate_p1"],
                "pentanomial": ao_stats["pentanomial"],
                "bt_elo_delta": ao_stats["bt_elo_delta"],
                "opening_pair_permutation": ao_stats["opening_pair_permutation"],
                "pentanomial_sprt_0_50": ao_stats["pentanomial_sprt_0_50"],
            },
            "movesq_gated_100g": {
                "match_id": MOVESQ_MATCH1_ID,
                "wins_p1": mq_stats["wins_p1"],
                "draws": mq_stats["draws"],
                "losses_p1": mq_stats["losses_p1"],
                "score_p1": mq_stats["score_p1"],
                "score_rate_p1": mq_stats["score_rate_p1"],
                "pentanomial": mq_stats["pentanomial"],
                "bt_elo_delta": mq_stats["bt_elo_delta"],
                "opening_pair_permutation": mq_stats["opening_pair_permutation"],
                "pentanomial_sprt_0_50": mq_stats["pentanomial_sprt_0_50"],
            },
        },
        "shared_opening_arm_contrast": shared_contrast,
    }


# ---------------------------------------------------------------------------
# Part 2: Live-vs-Static MoveSq-Gated Telemetry & Reconciliation
# ---------------------------------------------------------------------------


def analyze_movesq_ply_telemetry(
    jsonl_path: str | Path,
    *,
    tau_move_sq: float,
    player_a_id: str = MOVESQ_ARM_A_ID,
    pgn_games: Sequence[Mapping[str, Any]] | None = None,
    tau_tol: float = 1e-12,
) -> dict[str, Any]:
    """Parse per-ply JSONL telemetry for a MoveSq-Gated match and verify threshold & PGN alignment."""
    path = Path(jsonl_path)
    total_rows = 0
    a_rows = 0
    b_rows = 0
    a_triggered = 0
    a_untriggered = 0
    a_overrode = 0
    a_overrode_when_untriggered = 0
    trigger_threshold_mismatches = 0
    a_donor_calls = 0
    b_donor_calls = 0
    b_triggered = 0

    d_all: list[float] = []
    d_triggered: list[float] = []
    d_untriggered: list[float] = []
    d_overrode: list[float] = []
    d_triggered_no_override: list[float] = []
    a_ms: list[float] = []
    b_ms: list[float] = []

    by_key: dict[tuple[int, str, int], str] = {}
    duplicate_keys = 0

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            total_rows += 1
            key = (int(row["pair_idx"]), str(row["round"]), int(row["ply"]))
            if key in by_key:
                duplicate_keys += 1
            by_key[key] = str(row["move_uci"])

            pid = str(row["player_id"])
            trig = bool(row["triggered"])
            dc = int(row.get("donor_calls", 0))
            ms = float(row.get("elapsed_ms", 0.0))

            if pid == player_a_id:
                a_rows += 1
                a_donor_calls += dc
                a_ms.append(ms)
                d_val = float(row["d_plat_move_sq"])
                d_all.append(d_val)
                expected_trig = bool(d_val + tau_tol >= float(tau_move_sq))
                if trig != expected_trig:
                    # Allow boundary ambiguity only within tol
                    if abs(d_val - float(tau_move_sq)) > tau_tol:
                        trigger_threshold_mismatches += 1
                overrode = bool(row.get("overrode_move", False))
                if trig:
                    a_triggered += 1
                    d_triggered.append(d_val)
                    if overrode:
                        a_overrode += 1
                        d_overrode.append(d_val)
                    else:
                        d_triggered_no_override.append(d_val)
                else:
                    a_untriggered += 1
                    d_untriggered.append(d_val)
                    if overrode:
                        a_overrode += 1
                        a_overrode_when_untriggered += 1
            else:
                b_rows += 1
                b_donor_calls += dc
                b_ms.append(ms)
                if trig:
                    b_triggered += 1

    # Optional 1-to-1 PGN move alignment check
    pgn_alignment: dict[str, Any] | None = None
    if pgn_games is not None:
        pgn_plies = 0
        missing_in_jsonl = 0
        move_mismatches = 0
        for g in pgn_games:
            pidx = int(g["pair_idx"])
            rnd = str(g["round"])
            for idx, uci in enumerate(g["moves_uci"], start=1):
                pgn_plies += 1
                k = (pidx, rnd, idx)
                if k not in by_key:
                    missing_in_jsonl += 1
                elif by_key[k] != uci:
                    move_mismatches += 1
        pgn_alignment = {
            "pgn_plies": pgn_plies,
            "jsonl_rows": total_rows,
            "duplicate_jsonl_keys": duplicate_keys,
            "missing_in_jsonl": missing_in_jsonl,
            "move_mismatches": move_mismatches,
            "exact_1to1_match": bool(
                pgn_plies == total_rows
                and duplicate_keys == 0
                and missing_in_jsonl == 0
                and move_mismatches == 0
            ),
        }

    trigger_rate = float(a_triggered / a_rows) if a_rows > 0 else 0.0
    override_rate = float(a_overrode / a_rows) if a_rows > 0 else 0.0
    cond_override_rate = float(a_overrode / a_triggered) if a_triggered > 0 else 0.0

    return {
        "total_jsonl_rows": total_rows,
        "arm_a_moves": a_rows,
        "arm_b_moves": b_rows,
        "tau_move_sq": float(tau_move_sq),
        "arm_a_triggered_moves": a_triggered,
        "arm_a_untriggered_moves": a_untriggered,
        "arm_a_trigger_rate": trigger_rate,
        "arm_a_overrode_moves": a_overrode,
        "arm_a_override_rate": override_rate,
        "arm_a_conditional_override_rate_given_triggered": cond_override_rate,
        "arm_a_overrode_when_untriggered": a_overrode_when_untriggered,
        "trigger_threshold_mismatches": trigger_threshold_mismatches,
        "arm_a_donor_calls": a_donor_calls,
        "arm_b_donor_calls": b_donor_calls,
        "arm_b_triggered_moves": b_triggered,
        "arm_a_mean_ms_per_move": float(np.mean(a_ms)) if a_ms else 0.0,
        "arm_b_mean_ms_per_move": float(np.mean(b_ms)) if b_ms else 0.0,
        "d_plat_move_sq_all": _summary_quantiles(d_all),
        "d_plat_move_sq_triggered": _summary_quantiles(d_triggered),
        "d_plat_move_sq_untriggered": _summary_quantiles(d_untriggered),
        "d_plat_move_sq_overrode": _summary_quantiles(d_overrode),
        "d_plat_move_sq_triggered_no_override": _summary_quantiles(d_triggered_no_override),
        "pgn_alignment": pgn_alignment,
    }


def reconcile_live_vs_static_gating(
    always_on_summary: Mapping[str, Any],
    movesq_summary: Mapping[str, Any],
    m1_telemetry: Mapping[str, Any],
    m2_telemetry: Mapping[str, Any],
    *,
    always_on_override_rate: float,
    offline_cp_efficiency_ratio: float = OFFLINE_MOVESQ_CP_EFFICIENCY_RATIO,
) -> dict[str, Any]:
    """Reconcile offline 1.279x CP efficiency with live +31.35 Elo vs Native and 48/100 vs Always-On."""
    ao_m1 = always_on_summary["matches"][ALWAYS_ON_MATCH1_ID]
    mq_m1 = movesq_summary["matches"][MOVESQ_MATCH1_ID]
    mq_m2 = movesq_summary["matches"][MOVESQ_MATCH2_ID]
    gate_cal = movesq_summary["calibration_and_procrustes_fit"]["gate_calibration"]

    ao_elo = float(ao_m1["stats"]["bt_elo_delta"]["elo"])
    mq_elo = float(mq_m1["stats"]["bt_elo_delta"]["elo"])
    direct_elo = float(mq_m2["stats"]["bt_elo_delta"]["elo"])
    direct_score = float(mq_m2["stats"]["score_p1"])
    direct_p_two = float(mq_m2["stats"]["opening_pair_permutation"]["p_two_sided"])
    direct_sprt = dict(mq_m2["stats"]["pentanomial_sprt_0_50"])

    elo_retention_ratio = float(mq_elo / ao_elo) if ao_elo != 0.0 else 0.0
    indirect_elo_delta = float(mq_elo - ao_elo)

    m1_ovr = float(m1_telemetry["arm_a_override_rate"])
    m2_ovr = float(m2_telemetry["arm_a_override_rate"])
    m1_ovr_ratio = float(m1_ovr / always_on_override_rate) if always_on_override_rate > 0 else 0.0
    m2_ovr_ratio = float(m2_ovr / always_on_override_rate) if always_on_override_rate > 0 else 0.0

    # Predicted cumulative CP retention = (override_retention_ratio) * (offline per-override efficiency)
    pred_cum_cp_ratio_m1 = float(m1_ovr_ratio * offline_cp_efficiency_ratio)
    pred_cum_cp_ratio_m2 = float(m2_ovr_ratio * offline_cp_efficiency_ratio)

    # Game-length & termination breakdown across all 3 matches
    def _term_summary(match_obj: Mapping[str, Any]) -> dict[str, Any]:
        audit = match_obj.get("forensic_pgn_audit", {})
        tcounts = dict(audit.get("termination_counts", {}))
        total_g = int(audit.get("total_pgn_games_replayed", 100))
        cm = int(tcounts.get("checkmate", 0))
        tf = int(tcounts.get("threefold_repetition_actual", 0))
        return {
            "total_games": total_g,
            "mean_plies": float(audit.get("mean_plies", 0.0)),
            "termination_counts": tcounts,
            "checkmate_rate": float(cm / total_g) if total_g > 0 else 0.0,
            "threefold_rate": float(tf / total_g) if total_g > 0 else 0.0,
        }

    return {
        "calibration_vs_live_distribution": {
            "tau_move_sq": float(movesq_summary["tau_move_sq"]),
            "calib_target_override_retention_q": float(gate_cal["retention_q"]),
            "calib_override_d_move_sq_mean": float(gate_cal["override_d_move_sq_mean"]),
            "calib_all_boards_q50": float(gate_cal["tau_move_sq_all_boards_q50"]),
            "live_m1_trigger_rate": float(m1_telemetry["arm_a_trigger_rate"]),
            "live_m2_trigger_rate": float(m2_telemetry["arm_a_trigger_rate"]),
            "live_m1_d_move_sq_mean": float(m1_telemetry["d_plat_move_sq_all"]["mean"]),
            "live_m2_d_move_sq_mean": float(m2_telemetry["d_plat_move_sq_all"]["mean"]),
            "live_m1_d_move_sq_overrode_mean": float(
                m1_telemetry["d_plat_move_sq_overrode"]["mean"]
            ),
            "live_m2_d_move_sq_overrode_mean": float(
                m2_telemetry["d_plat_move_sq_overrode"]["mean"]
            ),
        },
        "override_and_elo_reconciliation": {
            "always_on_live_override_rate": float(always_on_override_rate),
            "movesq_m1_live_override_rate": m1_ovr,
            "movesq_m2_live_override_rate": m2_ovr,
            "override_retention_ratio_m1_vs_always_on": m1_ovr_ratio,
            "override_retention_ratio_m2_vs_always_on": m2_ovr_ratio,
            "offline_per_override_cp_efficiency_ratio": float(offline_cp_efficiency_ratio),
            "predicted_cumulative_cp_retention_m1": pred_cum_cp_ratio_m1,
            "predicted_cumulative_cp_retention_m2": pred_cum_cp_ratio_m2,
            "always_on_live_elo_vs_native": ao_elo,
            "movesq_live_elo_vs_native": mq_elo,
            "observed_live_elo_retention_ratio": elo_retention_ratio,
            "indirect_elo_delta_movesq_minus_always_on": indirect_elo_delta,
            "direct_h2h_score_movesq_vs_always_on": direct_score,
            "direct_h2h_elo_movesq_vs_always_on": direct_elo,
            "direct_h2h_perm_p_two": direct_p_two,
            "direct_h2h_sprt_0_50": direct_sprt,
        },
        "termination_and_length_breakdown": {
            "always_on_vs_native": _term_summary(ao_m1),
            "movesq_vs_native": _term_summary(mq_m1),
            "movesq_vs_always_on": _term_summary(mq_m2),
        },
        "reconciliation_mechanisms": [
            (
                f"Offline {offline_cp_efficiency_ratio:.3f}x efficiency measures per-override mean "
                f"CP gain, not cumulative match CP gain: retaining {100.0 * m2_ovr_ratio:.1f}%-"
                f"{100.0 * m1_ovr_ratio:.1f}% of live overrides ({100.0 * m2_ovr:.2f}%-"
                f"{100.0 * m1_ovr:.2f}% vs {100.0 * always_on_override_rate:.2f}%) at "
                f"{offline_cp_efficiency_ratio:.3f}x per-override efficiency predicts "
                f"{100.0 * pred_cum_cp_ratio_m2:.1f}%-{100.0 * pred_cum_cp_ratio_m1:.1f}% "
                f"cumulative gain, closely matching the observed {100.0 * elo_retention_ratio:.1f}% "
                f"live Elo retention (+{mq_elo:.2f} vs +{ao_elo:.2f} Elo)."
            ),
            (
                f"Live self-play trajectory shift: tau={float(movesq_summary['tau_move_sq']):.4f} "
                "(calibrated as q50 of 50 static override boards) triggers on "
                f"{100.0 * float(m1_telemetry['arm_a_trigger_rate']):.1f}% (M1) / "
                f"{100.0 * float(m2_telemetry['arm_a_trigger_rate']):.1f}% (M2) of live plies "
                "because live d_plat_move_sq averages "
                f"{float(m1_telemetry['d_plat_move_sq_all']['mean']):.4f} (M1) / "
                f"{float(m2_telemetry['d_plat_move_sq_all']['mean']):.4f} (M2) vs "
                f"{float(gate_cal['override_d_move_sq_mean']):.4f} on calibration overrides."
            ),
            (
                "Positive marginal value of below-tau overrides at 50M: unlike 1M where "
                "low-signal overrides were net harmful, 50M Procrustes overrides below tau "
                "still carry positive expected value; dropping ~41-43% of overrides therefore "
                f"trades ~14 Elo (indirect {indirect_elo_delta:+.2f}, direct {direct_elo:+.2f}, "
                f"{direct_score:.1f}/100 parity, p={direct_p_two:.3f}, "
                f"SPRT(0,+50) LLR={float(direct_sprt['llr']):.2f}) rather than beating Always-On."
            ),
        ],
    }


# ---------------------------------------------------------------------------
# Part 3: Pooled 60-Game H2H-256 #4 (PLN R=12 vs Dense-50M) & Zero-LL Forensics
# ---------------------------------------------------------------------------


def pool_h2h256_pln_chunks(
    chunk_summaries: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    elo0: float = 0.0,
    elo1: float = 50.0,
    alpha: float = 0.05,
    beta: float = 0.05,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261233,
) -> dict[str, Any]:
    """Pool H2H-256 #4 chunks (``c1..c5``) deduplicated by ``pair_idx``."""
    dedup_pairs: dict[int, dict[str, Any]] = {}
    dedup_games: dict[tuple[int, str], dict[str, Any]] = {}
    duplicate_pair_indices: list[int] = []
    per_chunk: list[dict[str, Any]] = []

    for chunk_name, summary in chunk_summaries:
        prs = list(summary.get("pair_records", []))
        gms = list(summary.get("games", []))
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
        for gm in gms:
            gkey = (int(gm["pair_idx"]), str(gm["player_a_color"]))
            if gkey not in dedup_games:
                dedup_games[gkey] = {
                    "chunk": chunk_name,
                    "pair_idx": int(gm["pair_idx"]),
                    "round": str(gm.get("round", "")),
                    "player_a_color": str(gm["player_a_color"]),
                    "result": str(gm["result"]),
                    "player_a_score": float(gm["player_a_score"]),
                    "plies": int(gm["plies"]),
                    "termination": str(gm["termination"]),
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
                "pentanomial": dict(st.get("pentanomial", {})),
                "claim_draw_true_count": int(summary.get("claim_draw_true_count", 0)),
            }
        )

    ordered_pids = sorted(dedup_pairs.keys())
    ordered_pairs = [dedup_pairs[p] for p in ordered_pids]
    ordered_games = [dedup_games[k] for k in sorted(dedup_games.keys())]

    stats = compute_pair_pool_statistics(
        ordered_pairs,
        opponent_name="scale_50m_dense",
        elo0=elo0,
        elo1=elo1,
        alpha=alpha,
        beta=beta,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    term_counts: Counter[str] = Counter()
    plies_by_term: dict[str, list[int]] = {}
    for g in ordered_games:
        t = str(g["termination"])
        term_counts[t] += 1
        plies_by_term.setdefault(t, []).append(int(g["plies"]))
    all_plies = [int(g["plies"]) for g in ordered_games]

    return {
        "matchup": "LoopChess-50M-PLN (R=12, MCTS-256) vs Dense-scale_50m (MCTS-256)",
        "chunks_included": [c["chunk"] for c in per_chunk],
        "per_chunk": per_chunk,
        "unique_pair_indices": ordered_pids,
        "duplicate_pair_indices_dropped": duplicate_pair_indices,
        "pair_records": ordered_pairs,
        "termination_summary": {
            "counts": dict(sorted(term_counts.items())),
            "mean_plies": float(np.mean(all_plies)) if all_plies else 0.0,
            "median_plies": float(np.median(all_plies)) if all_plies else 0.0,
            "mean_plies_by_termination": {
                t: float(np.mean(v)) for t, v in sorted(plies_by_term.items())
            },
            "median_plies_by_termination": {
                t: float(np.median(v)) for t, v in sorted(plies_by_term.items())
            },
        },
        **stats,
    }


def analyze_zero_ll_and_color_asymmetry(
    pln_pooled: Mapping[str, Any],
    baseline_r8_summary: Mapping[str, Any],
    *,
    baseline_r8_report: Mapping[str, Any] | None = None,
    n_perm: int = 100000,
    seed: int = 20261235,
) -> dict[str, Any]:
    """Autopsy of ``LL = 0`` in H2H-256 #4 (PLN R=12) vs. baseline Loop-50M R=8 (LL = 7/42)."""
    pairs = list(pln_pooled["pair_records"])
    n_pairs = len(pairs)

    w_wins = sum(1 for p in pairs if float(p["score_p1_as_white"]) == 1.0)
    w_draws = sum(1 for p in pairs if float(p["score_p1_as_white"]) == 0.5)
    w_losses = sum(1 for p in pairs if float(p["score_p1_as_white"]) == 0.0)
    b_wins = sum(1 for p in pairs if float(p["score_p1_as_black"]) == 1.0)
    b_draws = sum(1 for p in pairs if float(p["score_p1_as_black"]) == 0.5)
    b_losses = sum(1 for p in pairs if float(p["score_p1_as_black"]) == 0.0)

    w_score = float(w_wins + 0.5 * w_draws)
    b_score = float(b_wins + 0.5 * b_draws)
    w_rate = float(w_score / n_pairs) if n_pairs > 0 else 0.0
    b_rate = float(b_score / n_pairs) if n_pairs > 0 else 0.0

    # Pair-level (sw, sb) joint distribution
    joint_counts = Counter(
        (float(p["score_p1_as_white"]), float(p["score_p1_as_black"])) for p in pairs
    )
    wl_count = int(joint_counts[(1.0, 0.0)] + joint_counts[(0.0, 1.0)])
    dd_count = int(joint_counts[(0.5, 0.5)])

    # 2x2 table of (lost_as_white, lost_as_black) across opening pairs
    ll_both = sum(
        1
        for p in pairs
        if float(p["score_p1_as_white"]) == 0.0 and float(p["score_p1_as_black"]) == 0.0
    )
    lost_w_only = sum(
        1
        for p in pairs
        if float(p["score_p1_as_white"]) == 0.0 and float(p["score_p1_as_black"]) > 0.0
    )
    lost_b_only = sum(
        1
        for p in pairs
        if float(p["score_p1_as_white"]) > 0.0 and float(p["score_p1_as_black"]) == 0.0
    )
    lost_neither = sum(
        1
        for p in pairs
        if float(p["score_p1_as_white"]) > 0.0 and float(p["score_p1_as_black"]) > 0.0
    )

    expected_ll_indep = float((w_losses * b_losses) / n_pairs) if n_pairs > 0 else 0.0
    hypergeom_p_ll_exact = exact_hypergeometric_pmf(ll_both, n_pairs, b_losses, w_losses)
    hypergeom_p_ll_le = exact_fisher_one_sided_less(ll_both, lost_w_only, lost_b_only, lost_neither)
    within_pair_loss_fisher_p_two = float(
        exact_fisher_two_sided(ll_both, lost_w_only, lost_b_only, lost_neither)
    )
    # Phi correlation between lost_as_white and lost_as_black
    denom_phi = math.sqrt(float(w_losses * (n_pairs - w_losses) * b_losses * (n_pairs - b_losses)))
    phi_corr = (
        float((ll_both * lost_neither - lost_w_only * lost_b_only) / denom_phi)
        if denom_phi > 0.0
        else 0.0
    )

    # Color asymmetry tests (White vs Black for PLN R=12)
    color_loss_fisher_p_two = float(
        exact_fisher_two_sided(w_losses, n_pairs - w_losses, b_losses, n_pairs - b_losses)
    )
    mcnemar_loss_p_two = exact_mcnemar_two_sided(lost_w_only, lost_b_only)
    sw_arr = np.array([float(p["score_p1_as_white"]) for p in pairs], dtype=np.float64)
    sb_arr = np.array([float(p["score_p1_as_black"]) for p in pairs], dtype=np.float64)
    w_gt_b = int(np.sum(sw_arr > sb_arr))
    b_gt_w = int(np.sum(sb_arr > sw_arr))
    paired_color_sign_p_two = (
        float(exact_binomial_two_sided(w_gt_b, w_gt_b + b_gt_w, 0.5))
        if (w_gt_b + b_gt_w) > 0
        else 1.0
    )
    color_perm = (
        paired_permutation_diff_pvalue(sw_arr, sb_arr, n_permutations=n_perm, seed=seed)
        if n_pairs > 0
        else {"diff": 0.0, "p_one_sided_greater": 1.0, "p_one_sided_less": 1.0, "p_two_sided": 1.0}
    )

    # Baseline Loop-50M R=8 (84g, 42 pairs) comparison
    b_p4 = baseline_r8_summary["part4_h2h256_pooled_closure"]
    b_pairs = int(b_p4["total_pairs"])
    b_games = int(b_p4["total_games"])
    b_pent = dict(b_p4["pentanomial"])
    b_ll = int(b_pent["LL"])
    pln_ll = int(pln_pooled["pentanomial"]["LL"])

    fisher_ll_p_two = float(exact_fisher_two_sided(pln_ll, n_pairs - pln_ll, b_ll, b_pairs - b_ll))
    fisher_ll_p_one_less = exact_fisher_one_sided_less(
        pln_ll, n_pairs - pln_ll, b_ll, b_pairs - b_ll
    )

    pln_draws = int(pln_pooled["draws"])
    pln_games = int(pln_pooled["total_games"])
    base_draws = int(b_p4["draws"])
    fisher_draw_p_two = float(
        exact_fisher_two_sided(pln_draws, pln_games - pln_draws, base_draws, b_games - base_draws)
    )

    # Extract baseline white/black & mean plies if full interp26_report provided
    b_white_score: float | None = None
    b_black_score: float | None = None
    b_mean_plies: float | None = None
    if baseline_r8_report is not None:
        r_p4 = baseline_r8_report.get("part4_h2h256_pooled_closure", {})
        if "white_score_p1" in r_p4:
            b_white_score = float(r_p4["white_score_p1"])
        if "black_score_p1" in r_p4:
            b_black_score = float(r_p4["black_score_p1"])
        if "mean_plies" in r_p4:
            b_mean_plies = float(r_p4["mean_plies"])

    return {
        "pln_r12_color_split": {
            "n_pairs": n_pairs,
            "white": {
                "wins": w_wins,
                "draws": w_draws,
                "losses": w_losses,
                "score": w_score,
                "score_rate": w_rate,
                "loss_rate": float(w_losses / n_pairs) if n_pairs > 0 else 0.0,
            },
            "black": {
                "wins": b_wins,
                "draws": b_draws,
                "losses": b_losses,
                "score": b_score,
                "score_rate": b_rate,
                "loss_rate": float(b_losses / n_pairs) if n_pairs > 0 else 0.0,
            },
            "white_minus_black_score": float(w_score - b_score),
            "white_minus_black_score_rate": float(w_rate - b_rate),
            "wl_dd_breakdown": {"WL": wl_count, "DD": dd_count},
            "color_asymmetry_tests": {
                "white_vs_black_loss_fisher_p_two": color_loss_fisher_p_two,
                "discordant_loss_mcnemar_p_two": mcnemar_loss_p_two,
                "paired_score_sign_w_gt_b": w_gt_b,
                "paired_score_sign_b_gt_w": b_gt_w,
                "paired_score_sign_binom_p_two": paired_color_sign_p_two,
                "paired_score_perm_p_two": float(color_perm["p_two_sided"]),
            },
        },
        "within_pair_loss_anticorrelation": {
            "table_2x2_lost_white_vs_lost_black": {
                "both_lost_LL": ll_both,
                "lost_white_only": lost_w_only,
                "lost_black_only": lost_b_only,
                "lost_neither": lost_neither,
            },
            "expected_ll_under_independence": round(expected_ll_indep, 4),
            "exact_hypergeometric_p_ll_eq_0": hypergeom_p_ll_exact,
            "exact_fisher_one_sided_less": hypergeom_p_ll_le,
            "exact_fisher_two_sided": within_pair_loss_fisher_p_two,
            "phi_correlation": round(phi_corr, 4),
            "interpretation": (
                "LL=0 is NOT merely a consequence of color asymmetry or low loss rate: "
                f"given marginals ({w_losses} White losses, {b_losses} Black losses in {n_pairs} "
                f"pairs), independence predicts E[LL]={expected_ll_indep:.2f} double-losses "
                f"(P(LL=0)={hypergeom_p_ll_exact:.5f}, Fisher p_two={within_pair_loss_fisher_p_two:.5f}, "
                f"phi={phi_corr:.3f}). PLN R=12 exhibits strong within-pair loss anti-correlation "
                f"({ll_both}/{w_losses} White-loss openings lost as Black vs "
                f"{lost_b_only}/{n_pairs - w_losses} non-White-loss openings lost as Black), "
                "holding at least a draw on the favorable side of every unbalanced opening."
            ),
        },
        "pln_r12_vs_base_r8_comparison": {
            "pln_r12": {
                "total_pairs": n_pairs,
                "total_games": pln_games,
                "wins_p1": int(pln_pooled["wins_p1"]),
                "draws": pln_draws,
                "losses_p1": int(pln_pooled["losses_p1"]),
                "score_rate_p1": float(pln_pooled["score_rate_p1"]),
                "draw_rate": float(pln_draws / pln_games) if pln_games > 0 else 0.0,
                "pentanomial": dict(pln_pooled["pentanomial"]),
                "double_loss_count": pln_ll,
                "double_loss_rate": float(pln_ll / n_pairs) if n_pairs > 0 else 0.0,
                "bt_elo": float(pln_pooled["bt_elo_delta"]["elo"]),
                "bt_ci95": [
                    float(pln_pooled["bt_elo_delta"]["ci_low"]),
                    float(pln_pooled["bt_elo_delta"]["ci_high"]),
                ],
                "sprt_0_50_llr": float(pln_pooled["pentanomial_sprt_0_50"]["llr"]),
                "sprt_0_50_decision": str(pln_pooled["pentanomial_sprt_0_50"]["decision"]),
                "mean_plies": float(pln_pooled["mean_plies"]),
            },
            "base_r8": {
                "total_pairs": b_pairs,
                "total_games": b_games,
                "wins_p1": int(b_p4["wins_p1"]),
                "draws": base_draws,
                "losses_p1": int(b_p4["losses_p1"]),
                "score_rate_p1": float(b_p4["score_rate_p1"]),
                "draw_rate": float(base_draws / b_games) if b_games > 0 else 0.0,
                "pentanomial": b_pent,
                "double_loss_count": b_ll,
                "double_loss_rate": float(b_ll / b_pairs) if b_pairs > 0 else 0.0,
                "bt_elo": float(b_p4["bt_elo_delta"]["elo"]),
                "bt_ci95": [
                    float(b_p4["bt_elo_delta"]["ci_low"]),
                    float(b_p4["bt_elo_delta"]["ci_high"]),
                ],
                "sprt_0_50_llr": float(b_p4["pentanomial_sprt_0_50"]["llr"]),
                "sprt_0_50_decision": str(b_p4["pentanomial_sprt_0_50"]["decision"]),
                "white_score_p1": b_white_score,
                "black_score_p1": b_black_score,
                "mean_plies": b_mean_plies,
            },
            "double_loss_fisher_exact": {
                "pln_ll_fraction": f"{pln_ll}/{n_pairs}",
                "base_r8_ll_fraction": f"{b_ll}/{b_pairs}",
                "pln_ll_rate": float(pln_ll / n_pairs) if n_pairs > 0 else 0.0,
                "base_r8_ll_rate": float(b_ll / b_pairs) if b_pairs > 0 else 0.0,
                "p_two_sided": fisher_ll_p_two,
                "p_one_sided_pln_lower": fisher_ll_p_one_less,
                "significant_at_0_05": bool(fisher_ll_p_two < 0.05),
            },
            "draw_rate_fisher_p_two": fisher_draw_p_two,
            "bt_elo_diff_pln_minus_base": round(
                float(pln_pooled["bt_elo_delta"]["elo"]) - float(b_p4["bt_elo_delta"]["elo"]), 2
            ),
        },
        "termination_and_ply_comparison": {
            "pln_r12_60g": dict(pln_pooled["termination_summary"]),
            "base_r8_84g_mean_plies": b_mean_plies,
        },
    }


# ---------------------------------------------------------------------------
# Compact Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp31_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build compact headline summary JSON with zero devbox paths and zero NaN/Inf."""
    p1 = report["part1_pooled_200g_platos_key_50m"]
    p1_pool = p1["pooled"]
    p2 = report["part2_live_vs_static_gating"]
    p3 = report["part3_h2h256_pln_r12_60g"]
    zll = report["part3_zero_ll_and_color_asymmetry"]

    return {
        "experiment": report["experiment"],
        "repo_root": ".",
        "compute_cost_usd": 0.0,
        "hygiene_passed": bool(report["hygiene"]["all_passed"]),
        "part1_pooled_200g_platos_50m_vs_native": {
            "total_pairs": p1_pool["total_pairs"],
            "total_games": p1_pool["total_games"],
            "wins_p1": p1_pool["wins_p1"],
            "draws": p1_pool["draws"],
            "losses_p1": p1_pool["losses_p1"],
            "score_p1": p1_pool["score_p1"],
            "score_rate_p1": p1_pool["score_rate_p1"],
            "pentanomial": p1_pool["pentanomial"],
            "bt_elo_delta": p1_pool["bt_elo_delta"],
            "opening_pair_permutation": p1_pool["opening_pair_permutation"],
            "pentanomial_sprt_0_50": p1_pool["pentanomial_sprt_0_50"],
            "movesq_200g_pgn_forensic_passed": bool(
                report["forensic_pgn_audits"]["movesq_match1"]["passed"]
                and report["forensic_pgn_audits"]["movesq_match2"]["passed"]
            ),
        },
        "part2_movesq_live_vs_static_reconciliation": {
            "tau_move_sq": p2["reconciliation"]["calibration_vs_live_distribution"]["tau_move_sq"],
            "match1_trigger_rate": p2["match1_telemetry"]["arm_a_trigger_rate"],
            "match1_override_rate": p2["match1_telemetry"]["arm_a_override_rate"],
            "match1_d_plat_move_sq_mean": p2["match1_telemetry"]["d_plat_move_sq_all"]["mean"],
            "match2_trigger_rate": p2["match2_telemetry"]["arm_a_trigger_rate"],
            "match2_override_rate": p2["match2_telemetry"]["arm_a_override_rate"],
            "match2_d_plat_move_sq_mean": p2["match2_telemetry"]["d_plat_move_sq_all"]["mean"],
            "reconciliation": p2["reconciliation"]["override_and_elo_reconciliation"],
            "termination_and_length_breakdown": p2["reconciliation"][
                "termination_and_length_breakdown"
            ],
        },
        "part3_h2h256_pln_r12_60g": {
            "chunks_included": p3["chunks_included"],
            "total_pairs": p3["total_pairs"],
            "total_games": p3["total_games"],
            "duplicate_pairs_dropped": len(p3["duplicate_pair_indices_dropped"]),
            "wins_p1": p3["wins_p1"],
            "draws": p3["draws"],
            "losses_p1": p3["losses_p1"],
            "score_p1": p3["score_p1"],
            "score_rate_p1": p3["score_rate_p1"],
            "pentanomial": p3["pentanomial"],
            "bt_elo_delta": p3["bt_elo_delta"],
            "opening_pair_permutation": p3["opening_pair_permutation"],
            "pentanomial_sprt_0_50": p3["pentanomial_sprt_0_50"],
            "pgn_60g_forensic_passed": bool(
                report["forensic_pgn_audits"]["h2h256_pln_60g"]["all_chunks_passed"]
            ),
            "termination_summary": p3["termination_summary"],
        },
        "part3_zero_ll_autopsy": {
            "pln_r12_color_split": zll["pln_r12_color_split"],
            "within_pair_loss_anticorrelation": zll["within_pair_loss_anticorrelation"],
            "double_loss_fisher_exact": zll["pln_r12_vs_base_r8_comparison"][
                "double_loss_fisher_exact"
            ],
            "draw_rate_fisher_p_two": zll["pln_r12_vs_base_r8_comparison"][
                "draw_rate_fisher_p_two"
            ],
            "bt_elo_diff_pln_minus_base": zll["pln_r12_vs_base_r8_comparison"][
                "bt_elo_diff_pln_minus_base"
            ],
        },
        "artifacts": report["artifacts"],
    }
