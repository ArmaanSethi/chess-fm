"""INTERP #32: Mechanistic Cause of Neural Chess Non-Transitivity.

Investigates why both ``Loop-50M R=8`` and ``Loop-50M PLN R=12`` outperform
``Dense-50M`` (``scale_50m``) against Stockfish anchors yet lose ~90 Elo to
``Dense-50M`` in direct MCTS-256 head-to-head matches (144 games total:
60g ``PLN R=12 vs Dense-50M`` + 84g ``Base R=8 vs Dense-50M``), and why
``PLN R=12`` eliminates ``LL`` double-losses (``0/30`` vs ``Base R=8`` ``7/42``).

Two pure-Python/NumPy analytical pillars:
1. **Stockfish-17.1 ``d=10`` Move-Quality, Phase & First-Blunder Autopsy**
   across all 144 direct MCTS-256 games (overall, contested ``|eval|<=300cp``,
   and phase-stratified ``opening``/``middlegame``/``endgame``).
2. **Value-Head Calibration & 1-Node Policy Quality Probe** on ``N=300``
   phase-stratified contested live MCTS-256 positions, comparing ``Dense-58M``,
   ``Loop-50M R=8``, and ``Loop-50M PLN R=12`` on WDL & HL-Gauss Brier score,
   MAE, critical-position (``|sf_cp|>=100cp``) sign-flip/overconfidence error,
   and raw 1-node policy top-1 SF CP loss with paired bootstrap 95% CIs and
   two-sided paired sign-flip permutation p-values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np

CP_CLIP: float = 1000.0
CONTESTED_THRESHOLD_CP: float = 300.0
CRITICAL_THRESHOLD_CP: float = 100.0
FIRST_BLUNDER_THRESHOLD_CP: float = 150.0
FIRST_BLUNDER_LIVE_LIMIT_CP: float = 500.0
BLUNDER_THRESHOLDS_CP: tuple[int, ...] = (100, 150, 300)
PHASES: tuple[str, ...] = ("opening", "middlegame", "endgame")


def canonical_fen4(fen: str) -> str:
    """Return the canonical 4-field FEN (board, turn, castling, ep)."""
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"FEN must have at least 4 fields, got: {fen!r}")
    return " ".join(parts[:4])


def classify_board_phase(board: chess.Board) -> str:
    """Classify a position into ``opening``, ``middlegame``, or ``endgame``.

    Uses non-pawn, non-king piece count (consistent with INTERP #30):
    ``>= 12`` -> ``opening``, ``>= 6`` -> ``middlegame``, ``< 6`` -> ``endgame``.
    """
    non_pawn_pieces = sum(
        1
        for sq in chess.SQUARES
        if (piece := board.piece_at(sq)) is not None
        and piece.piece_type not in (chess.PAWN, chess.KING)
    )
    if non_pawn_pieces >= 12:
        return "opening"
    if non_pawn_pieces >= 6:
        return "middlegame"
    return "endgame"


def sf_cp_to_win_prob(cp: float | np.ndarray, scale: float = 400.0) -> float | np.ndarray:
    """Map Stockfish centipawns (side-to-move POV) to expected score in ``[0, 1]``.

    Uses the standard Elo logistic curve ``1 / (1 + 10^(-cp / 400))``.
    """
    arr = np.asarray(cp, dtype=np.float64)
    # Clip exponent for numerical stability
    exponent = np.clip(-arr / float(scale), -30.0, 30.0)
    prob = 1.0 / (1.0 + np.power(10.0, exponent))
    if np.ndim(cp) == 0:
        return float(prob)
    return prob


def _softmax_last(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def wdl_logits_to_expected_score(wdl_logits: np.ndarray) -> np.ndarray:
    """Convert ``(..., 3)`` WDL logits ``[W, D, L]`` to expected score ``P_W + 0.5 * P_D``."""
    probs = _softmax_last(wdl_logits)
    return np.asarray(probs[..., 0] + 0.5 * probs[..., 1], dtype=np.float64)


def hl_gauss_logits_to_expected_score(hl_logits: np.ndarray) -> np.ndarray:
    """Convert ``(..., B)`` HL-Gauss value logits to expected score in ``[0, 1]``."""
    probs = _softmax_last(hl_logits)
    num_bins = probs.shape[-1]
    centers = np.linspace(0.5 / num_bins, 1.0 - 0.5 / num_bins, num_bins, dtype=np.float64)
    return np.asarray(np.sum(probs * centers, axis=-1), dtype=np.float64)


def score_to_elo_diff(score: float) -> float:
    """Convert match score in ``(0, 1)`` to Elo difference (clamped at +/- 800)."""
    eps = 1e-6
    s = max(eps, min(1.0 - eps, float(score)))
    if s <= eps:
        return -800.0
    if s >= 1.0 - eps:
        return 800.0
    return float(-400.0 * math.log10(1.0 / s - 1.0))


def paired_bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 32,
) -> dict[str, float | int]:
    """Compute mean and percentile 95% bootstrap CI for a 1D array of values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_val = float(np.mean(arr))
    if n == 1:
        return {"n": 1, "mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": mean_val,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def paired_permutation_p(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_perm: int = 4000,
    seed: int = 32,
) -> float:
    """Two-sided paired sign-flip permutation p-value testing ``mean(diffs) == 0``."""
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(int(n_perm), n))
    perm_means = np.abs(np.mean(signs * arr[None, :], axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-15))
    return float((exceed + 1) / (int(n_perm) + 1))


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return r if math.isfinite(r) else 0.0


def _rankdata_average(a: np.ndarray) -> np.ndarray:
    """Compute average ranks (1-indexed) without requiring scipy."""
    n = a.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    return _pearson_r(_rankdata_average(x), _rankdata_average(y))


def parse_h2h_pgns(
    pgn_paths: Sequence[Path | str],
    *,
    arm_a_token: str,
    arm_b_token: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Parse ordered H2H PGN files into structured games + unique ``fen4 -> full_fen`` map.

    Parameters
    ----------
    pgn_paths:
        Ordered list of PGN files (e.g., chunks ``c1..c5``).
    arm_a_token:
        Substring identifying Arm A in the PGN ``White``/``Black`` header
        (e.g. ``"loop_50m_pln"`` or ``"loop_50m-R8"``).
    arm_b_token:
        Substring identifying Arm B (e.g. ``"scale_50m"``).
    """
    games: list[dict[str, Any]] = []
    unique_fens: dict[str, str] = {}
    global_idx = 0

    for chunk_idx, raw_path in enumerate(pgn_paths, start=1):
        path = Path(raw_path)
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            while True:
                pgn_game = chess.pgn.read_game(fh)
                if pgn_game is None:
                    break
                white = str(pgn_game.headers.get("White", ""))
                black = str(pgn_game.headers.get("Black", ""))
                result_str = str(pgn_game.headers.get("Result", "*")).strip()

                if arm_a_token in white and arm_b_token in black:
                    arm_a_is_white = True
                elif arm_b_token in white and arm_a_token in black:
                    arm_a_is_white = False
                else:
                    raise ValueError(
                        f"Game {global_idx} in {path.name} does not match tokens "
                        f"({arm_a_token!r}, {arm_b_token!r}): White={white!r}, Black={black!r}"
                    )

                if result_str == "1-0":
                    arm_a_score = 1.0 if arm_a_is_white else 0.0
                elif result_str == "0-1":
                    arm_a_score = 0.0 if arm_a_is_white else 1.0
                elif result_str == "1/2-1/2":
                    arm_a_score = 0.5
                else:
                    raise ValueError(f"Unexpected PGN Result {result_str!r} in game {global_idx}")

                arm_a_outcome = "W" if arm_a_score == 1.0 else ("L" if arm_a_score == 0.0 else "D")

                board = pgn_game.board()
                start_full = board.fen()
                start_f4 = canonical_fen4(start_full)
                if start_f4 not in unique_fens:
                    unique_fens[start_f4] = start_full

                plies: list[dict[str, Any]] = []
                for ply_num, move in enumerate(pgn_game.mainline_moves(), start=1):
                    mover_is_white = board.turn == chess.WHITE
                    mover = "arm_a" if (mover_is_white == arm_a_is_white) else "arm_b"
                    phase = classify_board_phase(board)
                    full_before = board.fen()
                    f4_before = canonical_fen4(full_before)
                    if f4_before not in unique_fens:
                        unique_fens[f4_before] = full_before

                    board.push(move)
                    full_after = board.fen()
                    f4_after = canonical_fen4(full_after)
                    if f4_after not in unique_fens:
                        unique_fens[f4_after] = full_after

                    plies.append(
                        {
                            "ply": ply_num,
                            "mover": mover,
                            "mover_is_white": mover_is_white,
                            "phase": phase,
                            "fen4_before": f4_before,
                            "full_fen_before": full_before,
                            "fen4_after": f4_after,
                            "move_uci": move.uci(),
                        }
                    )

                games.append(
                    {
                        "game_idx": global_idx,
                        "chunk_idx": chunk_idx,
                        "white": white,
                        "black": black,
                        "arm_a_is_white": arm_a_is_white,
                        "result": result_str,
                        "arm_a_score": arm_a_score,
                        "arm_a_outcome": arm_a_outcome,
                        "n_plies": len(plies),
                        "plies": plies,
                    }
                )
                global_idx += 1

    return games, unique_fens


def _summarize_cp_losses(cp_losses: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(cp_losses, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n_plies": 0,
            "acpl": 0.0,
            "median_cpl": 0.0,
            "blunder_100_count": 0,
            "blunder_100_rate": 0.0,
            "blunder_150_count": 0,
            "blunder_150_rate": 0.0,
            "blunder_300_count": 0,
            "blunder_300_rate": 0.0,
        }
    b100 = int(np.sum(arr >= 100.0))
    b150 = int(np.sum(arr >= 150.0))
    b300 = int(np.sum(arr >= 300.0))
    return {
        "n_plies": n,
        "acpl": float(np.mean(arr)),
        "median_cpl": float(np.median(arr)),
        "blunder_100_count": b100,
        "blunder_100_rate": float(b100 / n),
        "blunder_150_count": b150,
        "blunder_150_rate": float(b150 / n),
        "blunder_300_count": b300,
        "blunder_300_rate": float(b300 / n),
    }


def _compute_pentanomial(games: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Compute color-paired pentanomial counts (WW, WD, WL_or_DD, LD, LL) from Arm A's POV.

    Consecutive pairs ``(2k, 2k+1)`` are color-swapped openings in H2H-256 matches.
    """
    counts = {"WW": 0, "WD": 0, "WL": 0, "DD": 0, "LD": 0, "LL": 0, "n_pairs": 0}
    n_pairs = len(games) // 2
    counts["n_pairs"] = n_pairs
    for k in range(n_pairs):
        s1 = float(games[2 * k]["arm_a_score"])
        s2 = float(games[2 * k + 1]["arm_a_score"])
        pair_sum = s1 + s2
        if pair_sum == 2.0:
            counts["WW"] += 1
        elif pair_sum == 1.5:
            counts["WD"] += 1
        elif pair_sum == 1.0:
            if s1 == 0.5 and s2 == 0.5:
                counts["DD"] += 1
            else:
                counts["WL"] += 1
        elif pair_sum == 0.5:
            counts["LD"] += 1
        elif pair_sum == 0.0:
            counts["LL"] += 1
    return counts


def analyze_match_autopsy(
    parsed_games: Sequence[Mapping[str, Any]],
    sf_eval_map: Mapping[str, float],
    *,
    arm_a_name: str,
    arm_b_name: str,
    contested_cp: float = CONTESTED_THRESHOLD_CP,
    first_blunder_cp: float = FIRST_BLUNDER_THRESHOLD_CP,
    first_blunder_live_cp: float = FIRST_BLUNDER_LIVE_LIMIT_CP,
    n_boot: int = 2000,
    seed: int = 32,
) -> dict[str, Any]:
    """Run Stockfish-17.1 ``d=10`` move-quality, phase, and first-blunder autopsy.

    Parameters
    ----------
    parsed_games:
        Output of :func:`parse_h2h_pgns`.
    sf_eval_map:
        Mapping ``fen4 -> White-POV centipawns`` (clipped to ``[-CP_CLIP, CP_CLIP]``).
    """
    n_games = len(parsed_games)
    wins = sum(1 for g in parsed_games if g["arm_a_outcome"] == "W")
    draws = sum(1 for g in parsed_games if g["arm_a_outcome"] == "D")
    losses = sum(1 for g in parsed_games if g["arm_a_outcome"] == "L")
    score_pts = float(wins + 0.5 * draws)
    score_rate = score_pts / max(1, n_games)
    elo_diff = score_to_elo_diff(score_rate)
    pentanomial = _compute_pentanomial(parsed_games)

    # Buckets: overall, contested, and by phase (both overall & contested)
    side_losses: dict[str, dict[str, list[float]]] = {
        side: {
            "overall": [],
            "contested": [],
            **{f"phase_{ph}": [] for ph in PHASES},
            **{f"contested_phase_{ph}": [] for ph in PHASES},
        }
        for side in ("arm_a", "arm_b")
    }

    # Per-game paired ACPL differences (arm_a - arm_b) for statistical inference
    per_game_diffs: dict[str, list[float]] = {
        "overall": [],
        "contested": [],
        **{f"phase_{ph}": [] for ph in PHASES},
        **{f"contested_phase_{ph}": [] for ph in PHASES},
    }

    # First-blunder attribution in decisive games
    decisive_records: list[dict[str, Any]] = []

    total_plies = 0
    for game in parsed_games:
        g_losses: dict[str, dict[str, list[float]]] = {
            side: {
                "overall": [],
                "contested": [],
                **{f"phase_{ph}": [] for ph in PHASES},
                **{f"contested_phase_{ph}": [] for ph in PHASES},
            }
            for side in ("arm_a", "arm_b")
        }

        enriched_plies: list[dict[str, Any]] = []
        for ply in game["plies"]:
            total_plies += 1
            f4_b = str(ply["fen4_before"])
            f4_a = str(ply["fen4_after"])
            v_before_w = float(sf_eval_map[f4_b])
            v_after_w = float(sf_eval_map[f4_a])
            sign = 1.0 if bool(ply["mover_is_white"]) else -1.0
            v_before_m = max(-CP_CLIP, min(CP_CLIP, sign * v_before_w))
            v_after_m = max(-CP_CLIP, min(CP_CLIP, sign * v_after_w))
            cp_loss = max(0.0, v_before_m - v_after_m)

            side = str(ply["mover"])
            phase = str(ply["phase"])
            is_contested = abs(v_before_m) <= float(contested_cp)

            side_losses[side]["overall"].append(cp_loss)
            side_losses[side][f"phase_{phase}"].append(cp_loss)
            g_losses[side]["overall"].append(cp_loss)
            g_losses[side][f"phase_{phase}"].append(cp_loss)

            if is_contested:
                side_losses[side]["contested"].append(cp_loss)
                side_losses[side][f"contested_phase_{phase}"].append(cp_loss)
                g_losses[side]["contested"].append(cp_loss)
                g_losses[side][f"contested_phase_{phase}"].append(cp_loss)

            enriched_plies.append(
                {
                    "ply": int(ply["ply"]),
                    "mover": side,
                    "phase": phase,
                    "v_before_m": v_before_m,
                    "cp_loss": cp_loss,
                }
            )

        for key in per_game_diffs:
            la = g_losses["arm_a"][key]
            lb = g_losses["arm_b"][key]
            if la and lb:
                per_game_diffs[key].append(float(np.mean(la) - np.mean(lb)))

        outcome = str(game["arm_a_outcome"])
        if outcome in ("W", "L"):
            winner_side = "arm_a" if outcome == "W" else "arm_b"
            loser_side = "arm_b" if outcome == "W" else "arm_a"

            first_live = next(
                (
                    p
                    for p in enriched_plies
                    if p["cp_loss"] >= float(first_blunder_cp)
                    and abs(p["v_before_m"]) <= float(first_blunder_live_cp)
                ),
                None,
            )
            if first_live is None:
                first_live = next(
                    (p for p in enriched_plies if p["cp_loss"] >= float(first_blunder_cp)),
                    None,
                )

            if first_live is None:
                attr = "none"
                fb_ply = None
                fb_phase = "none"
                fb_cp_loss = 0.0
            else:
                attr = "loser" if first_live["mover"] == loser_side else "winner"
                fb_ply = int(first_live["ply"])
                fb_phase = str(first_live["phase"])
                fb_cp_loss = float(first_live["cp_loss"])

            decisive_records.append(
                {
                    "game_idx": int(game["game_idx"]),
                    "arm_a_outcome": outcome,
                    "winner": winner_side,
                    "loser": loser_side,
                    "first_blunder_by": attr,
                    "first_blunder_ply": fb_ply,
                    "first_blunder_phase": fb_phase,
                    "first_blunder_cp_loss": fb_cp_loss,
                }
            )

    def _summarize_side(side: str) -> dict[str, Any]:
        return {
            "overall": _summarize_cp_losses(side_losses[side]["overall"]),
            "contested": _summarize_cp_losses(side_losses[side]["contested"]),
            "by_phase": {
                ph: _summarize_cp_losses(side_losses[side][f"phase_{ph}"]) for ph in PHASES
            },
            "contested_by_phase": {
                ph: _summarize_cp_losses(side_losses[side][f"contested_phase_{ph}"])
                for ph in PHASES
            },
        }

    def _summarize_decisive(subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n_dec = len(subset)
        by_loser = sum(1 for r in subset if r["first_blunder_by"] == "loser")
        by_winner = sum(1 for r in subset if r["first_blunder_by"] == "winner")
        by_none = sum(1 for r in subset if r["first_blunder_by"] == "none")
        plies_list = [
            int(r["first_blunder_ply"]) for r in subset if r["first_blunder_ply"] is not None
        ]
        phase_counts = {ph: 0 for ph in PHASES}
        for r in subset:
            ph = str(r["first_blunder_phase"])
            if ph in phase_counts:
                phase_counts[ph] += 1
        return {
            "n_decisive_games": n_dec,
            "first_blunder_by_loser": by_loser,
            "first_blunder_by_winner": by_winner,
            "no_blunder_ge_threshold": by_none,
            "loser_first_blunder_rate": float(by_loser / n_dec) if n_dec > 0 else 0.0,
            "mean_first_blunder_ply": float(np.mean(plies_list)) if plies_list else 0.0,
            "median_first_blunder_ply": float(np.median(plies_list)) if plies_list else 0.0,
            "phase_counts": phase_counts,
            "phase_rates": {
                ph: float(phase_counts[ph] / len(plies_list)) if plies_list else 0.0
                for ph in PHASES
            },
        }

    paired_acpl_stats: dict[str, Any] = {}
    for i, (key, vals) in enumerate(per_game_diffs.items()):
        ci = paired_bootstrap_ci(vals, n_boot=n_boot, seed=seed + i)
        ci["p_value"] = paired_permutation_p(vals, n_perm=max(2000, n_boot), seed=seed + 100 + i)
        paired_acpl_stats[key] = ci

    return {
        "arm_a_name": arm_a_name,
        "arm_b_name": arm_b_name,
        "match_record": {
            "n_games": n_games,
            "total_plies": total_plies,
            "arm_a_wins": wins,
            "draws": draws,
            "arm_a_losses": losses,
            "arm_a_score": score_pts,
            "arm_a_score_rate": float(score_rate),
            "arm_a_elo_diff": float(elo_diff),
            "pentanomial": pentanomial,
        },
        "arm_a": _summarize_side("arm_a"),
        "arm_b": _summarize_side("arm_b"),
        "paired_game_acpl_diff_arm_a_minus_arm_b": paired_acpl_stats,
        "first_blunder_attribution": {
            "threshold_cp": float(first_blunder_cp),
            "live_eval_limit_cp": float(first_blunder_live_cp),
            "all_decisive": _summarize_decisive(decisive_records),
            "arm_a_wins": _summarize_decisive(
                [r for r in decisive_records if r["arm_a_outcome"] == "W"]
            ),
            "arm_a_losses": _summarize_decisive(
                [r for r in decisive_records if r["arm_a_outcome"] == "L"]
            ),
        },
    }


def compare_pln_vs_base_autopsies(
    pln_autopsy: Mapping[str, Any],
    base_autopsy: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare ``PLN R=12 vs Dense-50M`` against ``Base R=8 vs Dense-50M``.

    Directly tests why ``PLN R=12`` eliminates ``LL`` double-losses (``0/30``
    vs ``Base R=8`` ``7/42``) while still losing ~90 Elo overall.
    """
    pln_a = pln_autopsy["arm_a"]
    pln_b = pln_autopsy["arm_b"]
    base_a = base_autopsy["arm_a"]
    base_b = base_autopsy["arm_b"]

    pln_pen = pln_autopsy["match_record"]["pentanomial"]
    base_pen = base_autopsy["match_record"]["pentanomial"]

    def _gap(side_a: Mapping[str, Any], side_b: Mapping[str, Any], metric: str) -> float:
        return float(side_a[metric]) - float(side_b[metric])

    phase_comparison: dict[str, Any] = {}
    for ph in PHASES:
        phase_comparison[ph] = {
            "pln_acpl": float(pln_a["by_phase"][ph]["acpl"]),
            "base_acpl": float(base_a["by_phase"][ph]["acpl"]),
            "pln_minus_base_acpl": float(pln_a["by_phase"][ph]["acpl"])
            - float(base_a["by_phase"][ph]["acpl"]),
            "pln_vs_dense_acpl_gap": _gap(pln_a["by_phase"][ph], pln_b["by_phase"][ph], "acpl"),
            "base_vs_dense_acpl_gap": _gap(base_a["by_phase"][ph], base_b["by_phase"][ph], "acpl"),
            "pln_contested_acpl": float(pln_a["contested_by_phase"][ph]["acpl"]),
            "base_contested_acpl": float(base_a["contested_by_phase"][ph]["acpl"]),
            "pln_vs_dense_contested_gap": _gap(
                pln_a["contested_by_phase"][ph], pln_b["contested_by_phase"][ph], "acpl"
            ),
            "base_vs_dense_contested_gap": _gap(
                base_a["contested_by_phase"][ph], base_b["contested_by_phase"][ph], "acpl"
            ),
            "pln_blunder_300_rate": float(pln_a["by_phase"][ph]["blunder_300_rate"]),
            "base_blunder_300_rate": float(base_a["by_phase"][ph]["blunder_300_rate"]),
        }

    return {
        "ll_rate_pln": float(pln_pen["LL"] / max(1, pln_pen["n_pairs"])),
        "ll_rate_base": float(base_pen["LL"] / max(1, base_pen["n_pairs"])),
        "ll_counts": {
            "pln": f"{pln_pen['LL']}/{pln_pen['n_pairs']}",
            "base": f"{base_pen['LL']}/{base_pen['n_pairs']}",
        },
        "overall_acpl": {
            "pln": float(pln_a["overall"]["acpl"]),
            "base": float(base_a["overall"]["acpl"]),
            "pln_minus_base": float(pln_a["overall"]["acpl"]) - float(base_a["overall"]["acpl"]),
            "pln_vs_dense_gap": _gap(pln_a["overall"], pln_b["overall"], "acpl"),
            "base_vs_dense_gap": _gap(base_a["overall"], base_b["overall"], "acpl"),
        },
        "contested_acpl": {
            "pln": float(pln_a["contested"]["acpl"]),
            "base": float(base_a["contested"]["acpl"]),
            "pln_minus_base": float(pln_a["contested"]["acpl"])
            - float(base_a["contested"]["acpl"]),
            "pln_vs_dense_gap": _gap(pln_a["contested"], pln_b["contested"], "acpl"),
            "base_vs_dense_gap": _gap(base_a["contested"], base_b["contested"], "acpl"),
        },
        "catastrophic_blunder_300_rate": {
            "pln": float(pln_a["overall"]["blunder_300_rate"]),
            "base": float(base_a["overall"]["blunder_300_rate"]),
            "pln_minus_base": float(pln_a["overall"]["blunder_300_rate"])
            - float(base_a["overall"]["blunder_300_rate"]),
            "pln_contested": float(pln_a["contested"]["blunder_300_rate"]),
            "base_contested": float(base_a["contested"]["blunder_300_rate"]),
            "dense_in_pln_match": float(pln_b["overall"]["blunder_300_rate"]),
            "dense_in_base_match": float(base_b["overall"]["blunder_300_rate"]),
        },
        "blunder_150_rate": {
            "pln": float(pln_a["overall"]["blunder_150_rate"]),
            "base": float(base_a["overall"]["blunder_150_rate"]),
            "pln_contested": float(pln_a["contested"]["blunder_150_rate"]),
            "base_contested": float(base_a["contested"]["blunder_150_rate"]),
            "dense_in_pln_match": float(pln_b["overall"]["blunder_150_rate"]),
            "dense_in_base_match": float(base_b["overall"]["blunder_150_rate"]),
        },
        "by_phase": phase_comparison,
    }


def sample_phase_stratified_contested_positions(
    parsed_games: Sequence[Mapping[str, Any]],
    sf_eval_map: Mapping[str, float],
    *,
    n_total: int = 300,
    contested_cp: float = CONTESTED_THRESHOLD_CP,
    seed: int = 32,
) -> list[dict[str, Any]]:
    """Deterministically sample ``n_total`` phase-stratified contested live positions.

    Deduplicates by canonical 4-field FEN, requires ``>= 2`` legal moves and
    ``|sf_eval_white| <= contested_cp``, and allocates equal quotas across
    ``opening``, ``middlegame``, and ``endgame``.
    """
    by_phase: dict[str, list[dict[str, Any]]] = {ph: [] for ph in PHASES}
    seen: set[str] = set()

    for game in parsed_games:
        for ply in game["plies"]:
            f4 = str(ply["fen4_before"])
            if f4 in seen or f4 not in sf_eval_map:
                continue
            sf_w = float(sf_eval_map[f4])
            if abs(sf_w) > float(contested_cp):
                continue
            full_fen = str(ply["full_fen_before"])
            board = chess.Board(full_fen)
            if board.is_game_over() or board.legal_moves.count() < 2:
                continue
            seen.add(f4)
            turn_is_white = board.turn == chess.WHITE
            sf_mover = sf_w if turn_is_white else -sf_w
            ph = str(ply["phase"])
            by_phase[ph].append(
                {
                    "fen4": f4,
                    "full_fen": full_fen,
                    "phase": ph,
                    "turn_is_white": turn_is_white,
                    "sf_cp_white": sf_w,
                    "sf_cp_mover": sf_mover,
                    "sf_win_prob_mover": float(sf_cp_to_win_prob(sf_mover)),
                }
            )

    rng = np.random.default_rng(int(seed))
    for ph in PHASES:
        by_phase[ph].sort(key=lambda d: d["fen4"])
        order = rng.permutation(len(by_phase[ph]))
        by_phase[ph] = [by_phase[ph][int(i)] for i in order]

    base_quota = int(n_total) // len(PHASES)
    rem = int(n_total) - base_quota * len(PHASES)
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []

    for idx, ph in enumerate(PHASES):
        quota = base_quota + (1 if idx < rem else 0)
        pool = by_phase[ph]
        take = min(quota, len(pool))
        selected.extend(pool[:take])
        leftovers.extend(pool[take:])

    if len(selected) < int(n_total) and leftovers:
        need = int(n_total) - len(selected)
        order = rng.permutation(len(leftovers))
        selected.extend([leftovers[int(i)] for i in order[:need]])

    return selected


def _evaluate_value_head_metrics(
    pred: np.ndarray,
    target_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    phases: Sequence[str],
    *,
    critical_cp: float = CRITICAL_THRESHOLD_CP,
) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target_prob, dtype=np.float64)
    cp_m = np.asarray(sf_cp_mover, dtype=np.float64)
    err = pred - target
    sq_err = err * err
    abs_err = np.abs(err)

    def _slice_stats(mask: np.ndarray) -> dict[str, float | int]:
        n = int(np.sum(mask))
        if n == 0:
            return {
                "n": 0,
                "brier": 0.0,
                "mae": 0.0,
                "mean_bias": 0.0,
                "pearson_r": 0.0,
                "spearman_r": 0.0,
            }
        return {
            "n": n,
            "brier": float(np.mean(sq_err[mask])),
            "mae": float(np.mean(abs_err[mask])),
            "mean_bias": float(np.mean(err[mask])),
            "pearson_r": _pearson_r(pred[mask], target[mask]),
            "spearman_r": _spearman_r(pred[mask], target[mask]),
        }

    all_mask = np.ones(pred.size, dtype=bool)
    by_phase = {ph: _slice_stats(np.array([p == ph for p in phases], dtype=bool)) for ph in PHASES}

    crit_mask = np.abs(cp_m) >= float(critical_cp)
    n_crit = int(np.sum(crit_mask))
    if n_crit > 0:
        sign_flipped = ((pred[crit_mask] - 0.5) * (target[crit_mask] - 0.5)) < 0.0
        sign_flip_count = int(np.sum(sign_flipped))
        extreme_err_count = int(np.sum(abs_err[crit_mask] >= 0.25))
        wrong_conf = (
            float(np.mean(np.abs(pred[crit_mask][sign_flipped] - 0.5)))
            if sign_flip_count > 0
            else 0.0
        )
        # Overconfidence: model pushes further from 0.5 than SF target
        overconf = np.maximum(0.0, np.abs(pred[crit_mask] - 0.5) - np.abs(target[crit_mask] - 0.5))
        critical_stats: dict[str, float | int] = {
            "n_critical": n_crit,
            "threshold_cp": float(critical_cp),
            "brier": float(np.mean(sq_err[crit_mask])),
            "mae": float(np.mean(abs_err[crit_mask])),
            "sign_flip_count": sign_flip_count,
            "sign_flip_rate": float(sign_flip_count / n_crit),
            "mean_wrong_sign_confidence": wrong_conf,
            "mean_overconfidence": float(np.mean(overconf)),
            "extreme_error_ge_025_rate": float(extreme_err_count / n_crit),
        }
    else:
        critical_stats = {
            "n_critical": 0,
            "threshold_cp": float(critical_cp),
            "brier": 0.0,
            "mae": 0.0,
            "sign_flip_count": 0,
            "sign_flip_rate": 0.0,
            "mean_wrong_sign_confidence": 0.0,
            "mean_overconfidence": 0.0,
            "extreme_error_ge_025_rate": 0.0,
        }

    return {
        "overall": _slice_stats(all_mask),
        "by_phase": by_phase,
        "critical_positions": critical_stats,
    }


def evaluate_value_and_policy_probe(
    positions: Sequence[Mapping[str, Any]],
    model_predictions: Mapping[str, Mapping[str, Any]],
    *,
    critical_cp: float = CRITICAL_THRESHOLD_CP,
    n_boot: int = 2000,
    seed: int = 32,
) -> dict[str, Any]:
    """Evaluate value-head calibration & 1-node policy top-1 quality across models.

    Parameters
    ----------
    positions:
        List of ``N`` position dicts from :func:`sample_phase_stratified_contested_positions`.
    model_predictions:
        Mapping ``model_key -> dict`` containing:
        - ``wdl_expected``: ``(N,)`` array of expected scores from ``wdl_logits``
        - ``hl_expected``: ``(N,)`` array of expected scores from ``hl_gauss_logits``
        - ``top1_cp_loss``: ``(N,)`` array of SF CP losses for raw 1-node top-1 moves
    """
    n_pos = len(positions)
    phases = [str(p["phase"]) for p in positions]
    phase_counts = {ph: sum(1 for p in phases if p == ph) for ph in PHASES}
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)
    sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in positions], dtype=np.float64)
    crit_mask = np.abs(sf_cp_mover) >= float(critical_cp)

    per_model: dict[str, Any] = {}
    per_pos_arrays: dict[str, dict[str, np.ndarray]] = {}

    for mkey, preds in model_predictions.items():
        wdl_p = np.asarray(preds["wdl_expected"], dtype=np.float64)
        hl_p = np.asarray(preds["hl_expected"], dtype=np.float64)
        pol_cp = np.asarray(preds["top1_cp_loss"], dtype=np.float64)
        if not (wdl_p.size == hl_p.size == pol_cp.size == n_pos):
            raise ValueError(
                f"Prediction length mismatch for {mkey}: "
                f"wdl={wdl_p.size}, hl={hl_p.size}, pol={pol_cp.size}, n_pos={n_pos}"
            )

        wdl_metrics = _evaluate_value_head_metrics(
            wdl_p, target_prob, sf_cp_mover, phases, critical_cp=critical_cp
        )
        hl_metrics = _evaluate_value_head_metrics(
            hl_p, target_prob, sf_cp_mover, phases, critical_cp=critical_cp
        )

        pol_by_phase = {
            ph: _summarize_cp_losses([float(pol_cp[i]) for i in range(n_pos) if phases[i] == ph])
            for ph in PHASES
        }

        per_model[mkey] = {
            "wdl_value": wdl_metrics,
            "hl_gauss_value": hl_metrics,
            "policy_1node": {
                "overall": _summarize_cp_losses(pol_cp.tolist()),
                "by_phase": pol_by_phase,
            },
        }
        per_pos_arrays[mkey] = {
            "wdl_sq_err": (wdl_p - target_prob) ** 2,
            "wdl_abs_err": np.abs(wdl_p - target_prob),
            "hl_sq_err": (hl_p - target_prob) ** 2,
            "hl_abs_err": np.abs(hl_p - target_prob),
            "wdl_crit_flip": (
                ((wdl_p[crit_mask] - 0.5) * (target_prob[crit_mask] - 0.5)) < 0.0
            ).astype(np.float64),
            "hl_crit_flip": (
                ((hl_p[crit_mask] - 0.5) * (target_prob[crit_mask] - 0.5)) < 0.0
            ).astype(np.float64),
            "pol_cp_loss": pol_cp,
        }

    # Paired comparisons: (A - B) where negative = A has lower error / better
    pair_specs = [
        ("dense_vs_pln_r12", "dense_58m", "loop_50m_pln_r12"),
        ("dense_vs_base_r8", "dense_58m", "loop_50m_base_r8"),
        ("pln_r12_vs_base_r8", "loop_50m_pln_r12", "loop_50m_base_r8"),
    ]
    paired_comparisons: dict[str, Any] = {}
    for p_idx, (label, a_key, b_key) in enumerate(pair_specs):
        if a_key not in per_pos_arrays or b_key not in per_pos_arrays:
            continue
        arr_a = per_pos_arrays[a_key]
        arr_b = per_pos_arrays[b_key]

        def _stat(diff: np.ndarray, offset: int) -> dict[str, float | int]:
            out = paired_bootstrap_ci(diff, n_boot=n_boot, seed=seed + offset)
            out["p_value"] = paired_permutation_p(
                diff, n_perm=max(2000, n_boot), seed=seed + 1000 + offset
            )
            return out

        base_off = p_idx * 50
        by_phase_cmp: dict[str, Any] = {}
        for ph_i, ph in enumerate(PHASES):
            pmask = np.array([p == ph for p in phases], dtype=bool)
            by_phase_cmp[ph] = {
                "wdl_brier_diff": _stat(
                    arr_a["wdl_sq_err"][pmask] - arr_b["wdl_sq_err"][pmask],
                    base_off + 20 + ph_i * 3,
                ),
                "hl_brier_diff": _stat(
                    arr_a["hl_sq_err"][pmask] - arr_b["hl_sq_err"][pmask],
                    base_off + 21 + ph_i * 3,
                ),
                "policy_top1_acpl_diff": _stat(
                    arr_a["pol_cp_loss"][pmask] - arr_b["pol_cp_loss"][pmask],
                    base_off + 22 + ph_i * 3,
                ),
            }

        paired_comparisons[label] = {
            "model_a": a_key,
            "model_b": b_key,
            "convention": "model_a - model_b (negative means model_a has lower error / better)",
            "wdl_brier_diff": _stat(arr_a["wdl_sq_err"] - arr_b["wdl_sq_err"], base_off + 1),
            "wdl_mae_diff": _stat(arr_a["wdl_abs_err"] - arr_b["wdl_abs_err"], base_off + 2),
            "hl_brier_diff": _stat(arr_a["hl_sq_err"] - arr_b["hl_sq_err"], base_off + 3),
            "hl_mae_diff": _stat(arr_a["hl_abs_err"] - arr_b["hl_abs_err"], base_off + 4),
            "wdl_critical_sign_flip_diff": _stat(
                arr_a["wdl_crit_flip"] - arr_b["wdl_crit_flip"], base_off + 5
            ),
            "hl_critical_sign_flip_diff": _stat(
                arr_a["hl_crit_flip"] - arr_b["hl_crit_flip"], base_off + 6
            ),
            "policy_top1_acpl_diff": _stat(
                arr_a["pol_cp_loss"] - arr_b["pol_cp_loss"], base_off + 7
            ),
            "by_phase": by_phase_cmp,
        }

    return {
        "n_positions": n_pos,
        "phase_counts": phase_counts,
        "n_critical_ge_100cp": int(np.sum(crit_mask)),
        "models": per_model,
        "paired_comparisons": paired_comparisons,
    }


def build_compact_interp32_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a compact machine-readable summary from the full INTERP #32 report."""
    pln = report["pln_60g_autopsy"]
    base = report["base_84g_autopsy"]
    cmp_pb = report["pln_vs_base_comparison"]
    probe = report["value_and_policy_probe_300"]

    def _compact_autopsy(aut: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "match_record": aut["match_record"],
            "arm_a_overall_acpl": aut["arm_a"]["overall"]["acpl"],
            "arm_b_overall_acpl": aut["arm_b"]["overall"]["acpl"],
            "arm_a_contested_acpl": aut["arm_a"]["contested"]["acpl"],
            "arm_b_contested_acpl": aut["arm_b"]["contested"]["acpl"],
            "arm_a_blunder_150_rate": aut["arm_a"]["overall"]["blunder_150_rate"],
            "arm_b_blunder_150_rate": aut["arm_b"]["overall"]["blunder_150_rate"],
            "arm_a_blunder_300_rate": aut["arm_a"]["overall"]["blunder_300_rate"],
            "arm_b_blunder_300_rate": aut["arm_b"]["overall"]["blunder_300_rate"],
            "phase_acpl": {
                ph: {
                    "arm_a": aut["arm_a"]["by_phase"][ph]["acpl"],
                    "arm_b": aut["arm_b"]["by_phase"][ph]["acpl"],
                    "arm_a_contested": aut["arm_a"]["contested_by_phase"][ph]["acpl"],
                    "arm_b_contested": aut["arm_b"]["contested_by_phase"][ph]["acpl"],
                }
                for ph in PHASES
            },
            "paired_acpl_diff": {
                k: aut["paired_game_acpl_diff_arm_a_minus_arm_b"][k]
                for k in (
                    "overall",
                    "contested",
                    "phase_opening",
                    "phase_middlegame",
                    "phase_endgame",
                )
                if k in aut["paired_game_acpl_diff_arm_a_minus_arm_b"]
            },
            "first_blunder_all_decisive": aut["first_blunder_attribution"]["all_decisive"],
            "first_blunder_arm_a_losses": aut["first_blunder_attribution"]["arm_a_losses"],
        }

    compact_probe_models: dict[str, Any] = {}
    for mkey, mdata in probe["models"].items():
        compact_probe_models[mkey] = {
            "wdl_brier": mdata["wdl_value"]["overall"]["brier"],
            "wdl_mae": mdata["wdl_value"]["overall"]["mae"],
            "wdl_pearson_r": mdata["wdl_value"]["overall"]["pearson_r"],
            "wdl_crit_sign_flip_rate": mdata["wdl_value"]["critical_positions"]["sign_flip_rate"],
            "wdl_phase_brier": {ph: mdata["wdl_value"]["by_phase"][ph]["brier"] for ph in PHASES},
            "hl_brier": mdata["hl_gauss_value"]["overall"]["brier"],
            "hl_mae": mdata["hl_gauss_value"]["overall"]["mae"],
            "hl_crit_sign_flip_rate": mdata["hl_gauss_value"]["critical_positions"][
                "sign_flip_rate"
            ],
            "policy_1node_acpl": mdata["policy_1node"]["overall"]["acpl"],
            "policy_1node_blunder_150_rate": mdata["policy_1node"]["overall"]["blunder_150_rate"],
            "policy_1node_phase_acpl": {
                ph: mdata["policy_1node"]["by_phase"][ph]["acpl"] for ph in PHASES
            },
        }

    return {
        "schema_version": report.get("schema_version", "interp32_v1"),
        "repo_root": ".",
        "stockfish": report.get("stockfish", {}),
        "pln_60g_sf": _compact_autopsy(pln),
        "base_84g_sf": _compact_autopsy(base),
        "pln_vs_base_ll_and_phase": cmp_pb,
        "value_probe_300": {
            "n_positions": probe["n_positions"],
            "phase_counts": probe["phase_counts"],
            "n_critical_ge_100cp": probe["n_critical_ge_100cp"],
            "models": compact_probe_models,
            "paired_comparisons": {
                k: {
                    "wdl_brier_diff": v["wdl_brier_diff"],
                    "wdl_mae_diff": v["wdl_mae_diff"],
                    "hl_brier_diff": v["hl_brier_diff"],
                    "wdl_critical_sign_flip_diff": v["wdl_critical_sign_flip_diff"],
                    "policy_top1_acpl_diff": v["policy_top1_acpl_diff"],
                }
                for k, v in probe["paired_comparisons"].items()
            },
        },
    }
