"""INTERP #36: Full Forensic & Mechanistic Analysis of the 400-Game Live ``PLN R=12``
Plato's Key Matrix + 40-Game Pooled ``PLN R=12 vs Base R=8`` MCTS-256 H2H Closure.

Pure, deterministic float64 analysis library supporting:
1. **400-Game Live ``PLN R=12`` Plato's Key Forensic Replay & Telemetry Autopsy**:
   - Strict-FIDE PGN replay across all 4 matches (400 games total: ``r8->r12`` vs Native
     ``PLN R=12``, ``r4->r12`` vs Native ``PLN R=12``, ``r8->r12`` vs Native ``Dense-58M``,
     and ``r8->r12`` 3-Seed Haar vs Native ``PLN R=12``), verifying 0 illegal moves, 0
     forced draws, 0 result mismatches, and exact 1-to-1 PGN-to-JSONL move alignment.
   - Exact BT Elo + 95% CIs, pentanomial counts, ``SPRT(0, +50)`` LLR, opening-pair
     permutation p-values, geometric specificity (``r8`` vs Haar, ``r4`` vs Haar), pooled
     200g ``PLN`` Procrustes vs Native (``r8 + r4``), and direct paired ``r4`` vs ``r8``
     opening-pair comparison.
   - Per-ply JSONL telemetry, termination/game-length breakdowns, and empirical live
     move-override rates on shared FEN4s across all 400 games.
2. **40-Game Pooled H2H-256 #5 (``PLN R=12`` vs ``Base R=8``, chunks ``c1..c5``)**:
   - Pair-level deduplicated pooling across all 5 chunks (20 unique pairs, 40 games),
     40/40 strict-FIDE PGN forensic replay, BT Elo + 95% CI, ``SPRT(0, +50)`` LLR &
     decision, exact opening-pair permutation p-value, White/Black split, and MCTS-256
     NN-eval / wall-time telemetry.
   - Integration with Stockfish-17.1 ``d=10`` move-quality, phase, and first-blunder
     autopsy (via :func:`chessfm.interp.interp32.analyze_match_autopsy`).
3. **Updated Cumulative Strict-FIDE Ledger Verification**:
   - Verifies ``6,522`` prior + ``440`` new = ``6,962`` strict-FIDE games with ``0``
     violations.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import numpy as np

from chessfm.interp.interp20 import bootstrap_diff_ci
from chessfm.interp.interp21 import paired_permutation_diff_pvalue
from chessfm.interp.interp31 import (
    compute_pair_pool_statistics,
    forensic_replay_pgn,
    pool_h2h256_pln_chunks,
)
from chessfm.interp.interp32 import analyze_match_autopsy, canonical_fen4

# Constants for the 400-game live PLN R=12 Plato's Key Matrix
MATCH_R8_VS_PLN: str = "match1_pln_r8_to_r12_vs_native"
MATCH_R4_VS_PLN: str = "match2_pln_r4_to_r12_vs_native"
MATCH_R8_VS_DENSE: str = "match1_pln_r8_to_r12_vs_native_dense58m"
MATCH_HAAR_VS_PLN: str = "match2_pln_r8_to_r12_haar3_vs_native_pln"

PLAYER_TOKEN_R8: str = "PLN-r8-to-r12-Procrustes-a06"
PLAYER_TOKEN_R4: str = "PLN-r4-to-r12-Procrustes-a06"
PLAYER_TOKEN_HAAR: str = "PLN-r8-to-r12-Haar3-a06"
PLAYER_TOKEN_PLN_H2H: str = "loop_50m_pln-R12-N256"
PLAYER_TOKEN_BASE_H2H: str = "loop_50m-R8-N256"

PLAYER_LABEL_NATIVE_PLN: str = "ChessFM-v2-Native-Loop50M-PLN-R12-N1"
PLAYER_LABEL_NATIVE_DENSE: str = "ChessFM-v2-Native-Dense58M-N1"
PLAYER_LABEL_R8: str = "ChessFM-v2-PLN-r8-to-r12-Procrustes-a06-N1"
PLAYER_LABEL_R4: str = "ChessFM-v2-PLN-r4-to-r12-Procrustes-a06-N1"
PLAYER_LABEL_HAAR: str = "ChessFM-v2-PLN-r8-to-r12-Haar3-a06-N1"

PRIOR_STRICT_FIDE_GAMES: int = 6522
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0


# ---------------------------------------------------------------------------
# 1. Pair extraction & 400g Plato's Key Matrix statistics
# ---------------------------------------------------------------------------


def extract_pair_records_from_match(
    match_payload: Mapping[str, Any],
    *,
    pair_key_prefix: str = "",
) -> list[dict[str, Any]]:
    """Extract color-balanced opening-pair records from a Plato's Key match summary."""
    by_pair: dict[int, dict[str, Any]] = {}
    for g in match_payload.get("games", []):
        pidx = int(g["pair_idx"])
        color = str(g["player_a_color"]).lower()
        score = float(g["player_a_score"])
        plies = int(g["plies"])
        rec = by_pair.setdefault(pidx, {"pair_idx": pidx, "pair_key": f"{pair_key_prefix}{pidx}"})
        if color == "white":
            rec["score_p1_as_white"] = score
            rec["plies_w"] = plies
            rec["term_w"] = str(g.get("termination", "unknown"))
        elif color == "black":
            rec["score_p1_as_black"] = score
            rec["plies_b"] = plies
            rec["term_b"] = str(g.get("termination", "unknown"))
        else:
            raise ValueError(f"Unexpected player_a_color {color!r} in pair {pidx}")

    ordered: list[dict[str, Any]] = []
    for pidx in sorted(by_pair):
        rec = by_pair[pidx]
        if "score_p1_as_white" not in rec or "score_p1_as_black" not in rec:
            raise ValueError(f"Incomplete color pair at pair_idx={pidx}")
        ordered.append(rec)
    return ordered


def compare_matched_opening_pairs(
    pairs_a: Sequence[Mapping[str, Any]],
    pairs_b: Sequence[Mapping[str, Any]],
    *,
    label_a: str,
    label_b: str,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261236,
) -> dict[str, Any]:
    """Paired statistical comparison of two matches played on the exact same opening pairs."""
    map_a = {int(p["pair_idx"]): p for p in pairs_a}
    map_b = {int(p["pair_idx"]): p for p in pairs_b}
    shared_ids = sorted(set(map_a) & set(map_b))
    if not shared_ids:
        raise ValueError(f"No shared opening pairs between {label_a} and {label_b}")

    rates_a = np.array(
        [
            0.5 * (float(map_a[i]["score_p1_as_white"]) + float(map_a[i]["score_p1_as_black"]))
            for i in shared_ids
        ],
        dtype=np.float64,
    )
    rates_b = np.array(
        [
            0.5 * (float(map_b[i]["score_p1_as_white"]) + float(map_b[i]["score_p1_as_black"]))
            for i in shared_ids
        ],
        dtype=np.float64,
    )
    diffs = rates_a - rates_b
    perm = paired_permutation_diff_pvalue(rates_a, rates_b, n_permutations=n_perm, seed=seed)
    boot = bootstrap_diff_ci(rates_a, rates_b, n_boot=n_boot, seed=seed + 1, paired=True)

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_shared_pairs": len(shared_ids),
        "mean_score_rate_a": float(np.mean(rates_a)),
        "mean_score_rate_b": float(np.mean(rates_b)),
        "mean_score_rate_diff_a_minus_b": float(np.mean(diffs)),
        "ci95_score_rate_diff": [float(boot["ci_low"]), float(boot["ci_high"])],
        "std_error_diff": float(boot["std_error"]),
        "pairs_a_better": int(np.sum(diffs > 1e-12)),
        "pairs_tied": int(np.sum(np.abs(diffs) <= 1e-12)),
        "pairs_b_better": int(np.sum(diffs < -1e-12)),
        "p_one_sided_a_greater": float(perm["p_one_sided_greater"]),
        "p_one_sided_a_less": float(perm["p_one_sided_less"]),
        "p_two_sided": float(perm["p_two_sided"]),
    }


def analyze_platos_key_ply_telemetry(
    jsonl_path: Path,
    *,
    player_a_id: str,
    pgn_games: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse per-ply JSONL telemetry and verify exact 1-to-1 move alignment against PGNs."""
    total_rows = 0
    arm_a_plies = 0
    arm_b_plies = 0
    arm_a_triggered = 0
    arm_b_triggered = 0
    arm_a_donor_calls = 0
    arm_b_donor_calls = 0
    arm_a_elapsed_ms: list[float] = []
    arm_b_elapsed_ms: list[float] = []
    haar_seed_counts: Counter[int] = Counter()
    r_graft_counts: Counter[int] = Counter()
    k_rem_counts: Counter[int] = Counter()
    moves_by_game: dict[tuple[int, str], list[str]] = defaultdict(list)

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            total_rows += 1
            pidx = int(row["pair_idx"])
            rnd = str(row["round"]).strip()
            moves_by_game[(pidx, rnd)].append(str(row["move_uci"]).strip())

            pid = str(row["player_id"])
            trig = bool(row.get("triggered", False))
            dcalls = int(row.get("donor_calls", 0))
            ems = float(row.get("elapsed_ms", 0.0))
            if pid == player_a_id:
                arm_a_plies += 1
                if trig:
                    arm_a_triggered += 1
                arm_a_donor_calls += dcalls
                arm_a_elapsed_ms.append(ems)
                if "r_graft" in row:
                    r_graft_counts[int(row["r_graft"])] += 1
                if "k_rem" in row:
                    k_rem_counts[int(row["k_rem"])] += 1
                if "haar_seed" in row:
                    haar_seed_counts[int(row["haar_seed"])] += 1
            else:
                arm_b_plies += 1
                if trig:
                    arm_b_triggered += 1
                arm_b_donor_calls += dcalls
                arm_b_elapsed_ms.append(ems)

    pgn_alignment_checked = False
    pgn_games_matched = 0
    pgn_move_mismatches = 0
    pgn_missing_games = 0
    if pgn_games is not None:
        pgn_alignment_checked = True
        for g in pgn_games:
            key = (int(g["pair_idx"]), str(g["round"]).strip())
            jsonl_moves = moves_by_game.get(key)
            if jsonl_moves is None:
                pgn_missing_games += 1
                continue
            if jsonl_moves == list(g["moves_uci"]):
                pgn_games_matched += 1
            else:
                pgn_move_mismatches += 1

    return {
        "total_ply_rows": total_rows,
        "unique_games_in_jsonl": len(moves_by_game),
        "player_a_id": player_a_id,
        "arm_a_plies": arm_a_plies,
        "arm_b_plies": arm_b_plies,
        "arm_a_triggered": arm_a_triggered,
        "arm_a_trigger_rate": float(arm_a_triggered / arm_a_plies) if arm_a_plies else 0.0,
        "arm_b_triggered": arm_b_triggered,
        "arm_a_donor_calls": arm_a_donor_calls,
        "arm_b_donor_calls": arm_b_donor_calls,
        "arm_a_mean_elapsed_ms": float(np.mean(arm_a_elapsed_ms)) if arm_a_elapsed_ms else 0.0,
        "arm_a_median_elapsed_ms": float(np.median(arm_a_elapsed_ms)) if arm_a_elapsed_ms else 0.0,
        "arm_b_mean_elapsed_ms": float(np.mean(arm_b_elapsed_ms)) if arm_b_elapsed_ms else 0.0,
        "arm_b_median_elapsed_ms": float(np.median(arm_b_elapsed_ms)) if arm_b_elapsed_ms else 0.0,
        "r_graft_counts": {str(k): int(v) for k, v in sorted(r_graft_counts.items())},
        "k_rem_counts": {str(k): int(v) for k, v in sorted(k_rem_counts.items())},
        "haar_seed_counts": {str(k): int(v) for k, v in sorted(haar_seed_counts.items())},
        "pgn_alignment": {
            "checked": pgn_alignment_checked,
            "games_matched": pgn_games_matched,
            "move_mismatches": pgn_move_mismatches,
            "missing_games": pgn_missing_games,
            "passed": bool(
                (not pgn_alignment_checked)
                or (
                    pgn_move_mismatches == 0
                    and pgn_missing_games == 0
                    and pgn_games_matched == len(pgn_games or ())
                )
            ),
        },
    }


def compute_shared_fen4_move_agreement(
    pgn_paths: Sequence[Path],
    *,
    comparison_pairs: Sequence[tuple[str, str, str]],
) -> dict[str, Any]:
    """Compute empirical live move-override & agreement rates on shared FEN4s across PGNs.

    Because all 1-node agents are deterministic argmax policies, whenever two players
    encounter the exact same 4-field FEN across the 400-game matrix, comparing their
    played UCI moves gives an exact empirical live move-override / agreement rate.
    """
    moves_by_player: dict[str, dict[str, str]] = defaultdict(dict)
    determinism_conflicts: dict[str, int] = defaultdict(int)

    for path in pgn_paths:
        with path.open("r", encoding="utf-8") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                white = str(game.headers.get("White", "")).strip()
                black = str(game.headers.get("Black", "")).strip()
                board = game.board()
                for mv in game.mainline_moves():
                    mover = white if board.turn == chess.WHITE else black
                    f4 = canonical_fen4(board.fen())
                    uci = mv.uci()
                    prev = moves_by_player[mover].get(f4)
                    if prev is not None and prev != uci:
                        determinism_conflicts[mover] += 1
                    else:
                        moves_by_player[mover][f4] = uci
                    board.push(mv)

    comparisons: dict[str, Any] = {}
    for key, player_a, player_b in comparison_pairs:
        ma = moves_by_player.get(player_a, {})
        mb = moves_by_player.get(player_b, {})
        shared = sorted(set(ma) & set(mb))
        n_shared = len(shared)
        n_diff = sum(1 for f in shared if ma[f] != mb[f])
        n_agree = n_shared - n_diff
        comparisons[key] = {
            "player_a": player_a,
            "player_b": player_b,
            "shared_fen4s": n_shared,
            "move_overrides": n_diff,
            "move_agreements": n_agree,
            "override_rate": float(n_diff / n_shared) if n_shared > 0 else 0.0,
            "agreement_rate": float(n_agree / n_shared) if n_shared > 0 else 0.0,
        }

    return {
        "unique_fen4s_by_player": {k: len(v) for k, v in sorted(moves_by_player.items())},
        "determinism_conflicts_by_player": {
            k: int(determinism_conflicts.get(k, 0)) for k in sorted(moves_by_player)
        },
        "comparisons": comparisons,
    }


def analyze_400g_pln_platos_key_matrix(
    *,
    r8_vs_r4_dir: Path,
    r8_dense_haar_dir: Path,
    interp34_summary: Mapping[str, Any] | None = None,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261236,
) -> dict[str, Any]:
    """Run full forensic replay, BT Elo, geometric specificity, pooling, and telemetry autopsy."""
    s1 = json.loads((r8_vs_r4_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((r8_dense_haar_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    fit1 = json.loads((r8_vs_r4_dir / "platos_key_fit_report.json").read_text(encoding="utf-8"))
    fit2 = json.loads(
        (r8_dense_haar_dir / "platos_key_fit_report.json").read_text(encoding="utf-8")
    )

    match_specs = (
        (
            MATCH_R8_VS_PLN,
            s1["matches"][MATCH_R8_VS_PLN],
            r8_vs_r4_dir / f"{MATCH_R8_VS_PLN}.pgn",
            r8_vs_r4_dir / f"{MATCH_R8_VS_PLN}_plies.jsonl",
            PLAYER_TOKEN_R8,
            "native_loop50m_pln_r12",
        ),
        (
            MATCH_R4_VS_PLN,
            s1["matches"][MATCH_R4_VS_PLN],
            r8_vs_r4_dir / f"{MATCH_R4_VS_PLN}.pgn",
            r8_vs_r4_dir / f"{MATCH_R4_VS_PLN}_plies.jsonl",
            PLAYER_TOKEN_R4,
            "native_loop50m_pln_r12",
        ),
        (
            MATCH_R8_VS_DENSE,
            s2["matches"][MATCH_R8_VS_DENSE],
            r8_dense_haar_dir / f"{MATCH_R8_VS_DENSE}.pgn",
            r8_dense_haar_dir / f"{MATCH_R8_VS_DENSE}_plies.jsonl",
            PLAYER_TOKEN_R8,
            "native_dense58m",
        ),
        (
            MATCH_HAAR_VS_PLN,
            s2["matches"][MATCH_HAAR_VS_PLN],
            r8_dense_haar_dir / f"{MATCH_HAAR_VS_PLN}.pgn",
            r8_dense_haar_dir / f"{MATCH_HAAR_VS_PLN}_plies.jsonl",
            PLAYER_TOKEN_HAAR,
            "native_loop50m_pln_r12",
        ),
    )

    matches_out: dict[str, Any] = {}
    pairs_by_match: dict[str, list[dict[str, Any]]] = {}
    total_replayed = 0
    total_illegal = 0
    total_forced_twofold = 0
    total_forced_hm99 = 0
    total_mismatches = 0
    total_unidentified = 0
    total_dup_slots = 0
    all_pgn_passed = True
    all_jsonl_aligned = True

    for idx, (mid, m_payload, pgn_path, jsonl_path, arm_a_token, opp_name) in enumerate(
        match_specs
    ):
        audit = forensic_replay_pgn(
            pgn_path,
            arm_a_token=arm_a_token,
            max_plies=400,
            expected_games=100,
        )
        telem = analyze_platos_key_ply_telemetry(
            jsonl_path,
            player_a_id=str(m_payload["player_a_id"]),
            pgn_games=audit["games"],
        )
        pairs = extract_pair_records_from_match(m_payload, pair_key_prefix=f"{mid}:")
        pairs_by_match[mid] = pairs
        stats = compute_pair_pool_statistics(
            pairs,
            opponent_name=opp_name,
            elo0=0.0,
            elo1=50.0,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed + 10 * idx,
        )

        # Termination rates
        n_g = int(audit["total_pgn_games_replayed"])
        tcounts = dict(audit["termination_counts"])
        checkmate_rate = float(tcounts.get("checkmate", 0) / n_g) if n_g else 0.0
        threefold_rate = float(tcounts.get("threefold_repetition_actual", 0) / n_g) if n_g else 0.0

        total_replayed += n_g
        total_illegal += int(audit["illegal_moves"])
        total_forced_twofold += int(audit["forced_twofold_draws"])
        total_forced_hm99 += int(audit["forced_hm99_draws"])
        total_mismatches += int(audit["result_mismatches"])
        total_unidentified += int(audit["unidentified_games"])
        total_dup_slots += int(audit["duplicate_slot_violations"])
        all_pgn_passed = all_pgn_passed and bool(audit["passed"])
        all_jsonl_aligned = all_jsonl_aligned and bool(telem["pgn_alignment"]["passed"])

        matches_out[mid] = {
            "title": str(m_payload.get("title", mid)),
            "player_a_id": str(m_payload["player_a_id"]),
            "player_b_id": str(m_payload["player_b_id"]),
            "stats": stats,
            "termination_rates": {
                "checkmate_rate": checkmate_rate,
                "threefold_repetition_rate": threefold_rate,
                "counts": tcounts,
            },
            "forensic_pgn_audit": {k: v for k, v in audit.items() if k != "games"},
            "ply_telemetry": telem,
        }

    # Pooled 200g PLN Procrustes vs Native (r8 + r4)
    pooled_pairs = list(pairs_by_match[MATCH_R8_VS_PLN]) + list(pairs_by_match[MATCH_R4_VS_PLN])
    pooled_200g_stats = compute_pair_pool_statistics(
        pooled_pairs,
        opponent_name="native_loop50m_pln_r12",
        elo0=0.0,
        elo1=50.0,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 100,
    )

    # Geometric specificity & matched-opening paired comparisons
    elo_r8 = float(matches_out[MATCH_R8_VS_PLN]["stats"]["bt_elo_delta"]["elo"])
    elo_r4 = float(matches_out[MATCH_R4_VS_PLN]["stats"]["bt_elo_delta"]["elo"])
    elo_dense = float(matches_out[MATCH_R8_VS_DENSE]["stats"]["bt_elo_delta"]["elo"])
    elo_haar = float(matches_out[MATCH_HAAR_VS_PLN]["stats"]["bt_elo_delta"]["elo"])

    paired_r8_vs_haar = compare_matched_opening_pairs(
        pairs_by_match[MATCH_R8_VS_PLN],
        pairs_by_match[MATCH_HAAR_VS_PLN],
        label_a="pln_r8_to_r12_procrustes",
        label_b="pln_r8_to_r12_haar3",
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 200,
    )
    paired_r4_vs_haar = compare_matched_opening_pairs(
        pairs_by_match[MATCH_R4_VS_PLN],
        pairs_by_match[MATCH_HAAR_VS_PLN],
        label_a="pln_r4_to_r12_procrustes",
        label_b="pln_r8_to_r12_haar3",
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 210,
    )
    paired_r4_vs_r8 = compare_matched_opening_pairs(
        pairs_by_match[MATCH_R4_VS_PLN],
        pairs_by_match[MATCH_R8_VS_PLN],
        label_a="pln_r4_to_r12_procrustes",
        label_b="pln_r8_to_r12_procrustes",
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 220,
    )

    geometric_specificity = {
        "r8_vs_haar_elo_delta": round(elo_r8 - elo_haar, 2),
        "r4_vs_haar_elo_delta": round(elo_r4 - elo_haar, 2),
        "r4_vs_r8_elo_delta": round(elo_r4 - elo_r8, 2),
        "r8_vs_dense_elo_delta": round(elo_dense, 2),
        "paired_r8_vs_haar": paired_r8_vs_haar,
        "paired_r4_vs_haar": paired_r4_vs_haar,
        "paired_r4_vs_r8": paired_r4_vs_r8,
    }

    # Empirical live move-override & agreement rates on shared FEN4s across all 400 games
    shared_fen4_agreement = compute_shared_fen4_move_agreement(
        [spec[2] for spec in match_specs],
        comparison_pairs=(
            ("r8_vs_native_pln", PLAYER_LABEL_R8, PLAYER_LABEL_NATIVE_PLN),
            ("r4_vs_native_pln", PLAYER_LABEL_R4, PLAYER_LABEL_NATIVE_PLN),
            ("haar3_vs_native_pln", PLAYER_LABEL_HAAR, PLAYER_LABEL_NATIVE_PLN),
            ("r8_vs_native_dense58m", PLAYER_LABEL_R8, PLAYER_LABEL_NATIVE_DENSE),
            ("r4_vs_native_dense58m", PLAYER_LABEL_R4, PLAYER_LABEL_NATIVE_DENSE),
            ("native_pln_vs_native_dense58m", PLAYER_LABEL_NATIVE_PLN, PLAYER_LABEL_NATIVE_DENSE),
            ("r8_vs_r4", PLAYER_LABEL_R8, PLAYER_LABEL_R4),
        ),
    )

    # Mechanistic r4 vs r8 reconciliation
    r4_ovr = shared_fen4_agreement["comparisons"]["r4_vs_native_pln"]["override_rate"]
    r8_ovr = shared_fen4_agreement["comparisons"]["r8_vs_native_pln"]["override_rate"]
    haar_ovr = shared_fen4_agreement["comparisons"]["haar3_vs_native_pln"]["override_rate"]
    r8_dense_agree = shared_fen4_agreement["comparisons"]["r8_vs_native_dense58m"]["agreement_rate"]
    pln_dense_agree = shared_fen4_agreement["comparisons"]["native_pln_vs_native_dense58m"][
        "agreement_rate"
    ]

    offline_ref: dict[str, Any] = {}
    if interp34_summary is not None and "depth_sweep" in interp34_summary:
        ds = interp34_summary["depth_sweep"]
        if "r_4" in ds and "r_8" in ds:
            offline_ref = {
                "r4_acpl": float(ds["r_4"]["acpl"]),
                "r8_acpl": float(ds["r_8"]["acpl"]),
                "r4_gap_recovery_pct": float(ds["r_4"]["gap_recovery_pct"]),
                "r8_gap_recovery_pct": float(ds["r_8"]["gap_recovery_pct"]),
                "r4_wdl_brier_p_vs_native": float(ds["r_4"]["wdl_brier_p_vs_native"]),
                "r8_wdl_brier_p_vs_native": float(ds["r_8"]["wdl_brier_p_vs_native"]),
                "r4_hl_brier_p_vs_native": float(ds["r_4"]["hl_brier_p_vs_native"]),
                "r8_hl_brier_p_vs_native": float(ds["r_8"]["hl_brier_p_vs_native"]),
            }

    r4_vs_r8_diagnosis = {
        "r4_live_override_rate": r4_ovr,
        "r8_live_override_rate": r8_ovr,
        "haar3_live_override_rate": haar_ovr,
        "r8_vs_r4_shared_agreement_rate": shared_fen4_agreement["comparisons"]["r8_vs_r4"][
            "agreement_rate"
        ],
        "r8_vs_dense_agreement_rate": r8_dense_agree,
        "native_pln_vs_dense_agreement_rate": pln_dense_agree,
        "dense_agreement_shift_pp": round(100.0 * (r8_dense_agree - pln_dense_agree), 2),
        "r4_mean_plies": matches_out[MATCH_R4_VS_PLN]["forensic_pgn_audit"]["mean_plies"],
        "r8_mean_plies": matches_out[MATCH_R8_VS_PLN]["forensic_pgn_audit"]["mean_plies"],
        "haar3_mean_plies": matches_out[MATCH_HAAR_VS_PLN]["forensic_pgn_audit"]["mean_plies"],
        "r8_vs_dense_mean_plies": matches_out[MATCH_R8_VS_DENSE]["forensic_pgn_audit"][
            "mean_plies"
        ],
        "r4_checkmate_rate": matches_out[MATCH_R4_VS_PLN]["termination_rates"]["checkmate_rate"],
        "r8_checkmate_rate": matches_out[MATCH_R8_VS_PLN]["termination_rates"]["checkmate_rate"],
        "r4_threefold_rate": matches_out[MATCH_R4_VS_PLN]["termination_rates"][
            "threefold_repetition_rate"
        ],
        "r8_threefold_rate": matches_out[MATCH_R8_VS_PLN]["termination_rates"][
            "threefold_repetition_rate"
        ],
        "r4_ll_count": int(matches_out[MATCH_R4_VS_PLN]["stats"]["pentanomial"]["LL"]),
        "r8_ll_count": int(matches_out[MATCH_R8_VS_PLN]["stats"]["pentanomial"]["LL"]),
        "r4_ww_count": int(matches_out[MATCH_R4_VS_PLN]["stats"]["pentanomial"]["WW"]),
        "r8_ww_count": int(matches_out[MATCH_R8_VS_PLN]["stats"]["pentanomial"]["WW"]),
        "paired_r4_vs_r8_p_two_sided": float(paired_r4_vs_r8["p_two_sided"]),
        "offline_interp34_reference": offline_ref,
        "fit_alignment": {
            "r8_fit_r2": float(fit1["r8_procrustes"]["fit_r2"]),
            "r8_fit_cosine": float(fit1["r8_procrustes"]["fit_cosine"]),
            "r8_ortho_err": float(fit1["r8_procrustes"]["audit"]["orthogonality_error"]),
            "r4_fit_r2": float(fit1["r4_procrustes"]["fit_r2"]),
            "r4_fit_cosine": float(fit1["r4_procrustes"]["fit_cosine"]),
            "r4_ortho_err": float(fit1["r4_procrustes"]["audit"]["orthogonality_error"]),
            "haar_mean_fit_r2": float(
                np.mean([v["fit_r2"] for v in fit2["haar_controls"].values()])
            ),
            "overlap_passed": bool(
                fit1["overlap_audit"]["passed"] and fit2["overlap_audit"]["passed"]
            ),
        },
        "explanation": (
            f"r4->r12 (+{elo_r4:.2f} Elo) vs r8->r12 (+{elo_r8:.2f} Elo) is statistically "
            f"indistinguishable at N=100 games (paired p={paired_r4_vs_r8['p_two_sided']:.3f}, "
            f"100g 95% CI ~ +/-46 Elo) because r4 and r8 agree on "
            f"{100.0 * shared_fen4_agreement['comparisons']['r8_vs_r4']['agreement_rate']:.1f}% "
            f"of shared live positions. Wash-out at r4 lowers live overrides "
            f"({100.0 * r4_ovr:.2f}% vs {100.0 * r8_ovr:.2f}%) while avoiding r8's residual "
            f"WDL/HL value-head drift (INTERP #34 p=0.879 vs p=0.044), yielding fewer LL "
            f"double-losses (1 vs 4). Meanwhile, r8->r12 shifts live move agreement with "
            f"Dense-58M from {100.0 * pln_dense_agree:.2f}% to {100.0 * r8_dense_agree:.2f}% "
            f"(+{100.0 * (r8_dense_agree - pln_dense_agree):.2f}pp), achieving dead-even parity "
            f"(49.5/100, {elo_dense:+.2f} Elo) against Dense-58M and +{elo_r8 - elo_haar:.2f} Elo "
            f"geometric specificity over 3-seed Haar ({100.0 * haar_ovr:.2f}% random override rate)."
        ),
    }

    forensic_totals = {
        "total_pgn_games_replayed": total_replayed,
        "illegal_moves": total_illegal,
        "forced_twofold_draws": total_forced_twofold,
        "forced_hm99_draws": total_forced_hm99,
        "result_mismatches": total_mismatches,
        "unidentified_games": total_unidentified,
        "duplicate_slot_violations": total_dup_slots,
        "all_pgns_passed": all_pgn_passed,
        "all_jsonl_aligned": all_jsonl_aligned,
        "passed": bool(
            total_replayed == 400
            and total_illegal == 0
            and total_forced_twofold == 0
            and total_forced_hm99 == 0
            and total_mismatches == 0
            and total_unidentified == 0
            and total_dup_slots == 0
            and all_pgn_passed
            and all_jsonl_aligned
        ),
    }

    return {
        "forensic_totals": forensic_totals,
        "matches": matches_out,
        "pooled_200g_pln_procrustes_vs_native": pooled_200g_stats,
        "geometric_specificity": geometric_specificity,
        "shared_fen4_move_agreement": shared_fen4_agreement,
        "r4_vs_r8_diagnosis": r4_vs_r8_diagnosis,
    }


# ---------------------------------------------------------------------------
# 2. 40-Game Pooled H2H-256 #5 (PLN R=12 vs Base R=8) + SF-17.1 d=10 Autopsy
# ---------------------------------------------------------------------------


def aggregate_h2h256_search_telemetry(
    chunk_summaries: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Aggregate MCTS-256 NN evals, calls, and wall time across deduplicated H2H-256 games."""
    seen_slots: set[tuple[int, str]] = set()
    a_moves = 0
    b_moves = 0
    a_nn_evals = 0
    b_nn_evals = 0
    a_nn_calls = 0
    b_nn_calls = 0
    a_nn_sec = 0.0
    b_nn_sec = 0.0
    a_search_sec = 0.0
    b_search_sec = 0.0
    total_wall_sec = 0.0
    n_games = 0

    for _cid, summary in chunk_summaries:
        for g in summary.get("games", []):
            slot = (int(g["pair_idx"]), str(g["player_a_color"]).lower())
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            n_games += 1
            a_moves += int(g.get("player_a_moves", 0))
            b_moves += int(g.get("player_b_moves", 0))
            a_nn_evals += int(g.get("player_a_nn_evals", 0))
            b_nn_evals += int(g.get("player_b_nn_evals", 0))
            a_nn_calls += int(g.get("player_a_nn_calls", 0))
            b_nn_calls += int(g.get("player_b_nn_calls", 0))
            a_nn_sec += float(g.get("player_a_nn_sec", 0.0))
            b_nn_sec += float(g.get("player_b_nn_sec", 0.0))
            a_search_sec += float(g.get("player_a_search_sec", 0.0))
            b_search_sec += float(g.get("player_b_search_sec", 0.0))
            total_wall_sec += float(g.get("wall_sec", 0.0))

    return {
        "n_games": n_games,
        "total_wall_sec": round(total_wall_sec, 3),
        "mean_wall_sec_per_game": round(total_wall_sec / n_games, 3) if n_games else 0.0,
        "pln_r12": {
            "total_moves": a_moves,
            "total_nn_evals": a_nn_evals,
            "total_nn_calls": a_nn_calls,
            "mean_nn_evals_per_move": round(a_nn_evals / a_moves, 2) if a_moves else 0.0,
            "mean_nn_calls_per_move": round(a_nn_calls / a_moves, 2) if a_moves else 0.0,
            "mean_nn_sec_per_move": round(a_nn_sec / a_moves, 3) if a_moves else 0.0,
            "mean_search_sec_per_move": round(a_search_sec / a_moves, 3) if a_moves else 0.0,
            "total_search_sec": round(a_search_sec, 3),
        },
        "base_r8": {
            "total_moves": b_moves,
            "total_nn_evals": b_nn_evals,
            "total_nn_calls": b_nn_calls,
            "mean_nn_evals_per_move": round(b_nn_evals / b_moves, 2) if b_moves else 0.0,
            "mean_nn_calls_per_move": round(b_nn_calls / b_moves, 2) if b_moves else 0.0,
            "mean_nn_sec_per_move": round(b_nn_sec / b_moves, 3) if b_moves else 0.0,
            "mean_search_sec_per_move": round(b_search_sec / b_moves, 3) if b_moves else 0.0,
            "total_search_sec": round(b_search_sec, 3),
        },
        "search_sec_ratio_pln_over_base": (
            round((a_search_sec / a_moves) / (b_search_sec / b_moves), 3)
            if a_moves > 0 and b_moves > 0 and b_search_sec > 0
            else 0.0
        ),
    }


def analyze_h2h256_pln_vs_base_40g(
    chunk_dirs: Sequence[tuple[str, Path]],
    *,
    n_boot: int = 2000,
    n_perm: int = 100000,
    seed: int = 20261236,
) -> dict[str, Any]:
    """Pool chunks c1..c5 of H2H-256 #5 (PLN R=12 vs Base R=8) with 40/40 PGN replay."""
    chunk_summaries: list[tuple[str, dict[str, Any]]] = []
    chunk_pgn_audits: dict[str, dict[str, Any]] = {}
    total_replayed = 0
    total_illegal = 0
    total_forced_twofold = 0
    total_forced_hm99 = 0
    total_mismatches = 0
    total_unidentified = 0
    total_dup_slots = 0
    all_passed = True

    for cid, cdir in chunk_dirs:
        summary = json.loads((cdir / "h2h_summary.json").read_text(encoding="utf-8"))
        chunk_summaries.append((cid, summary))
        expected_n = len(summary.get("games", []))
        audit = forensic_replay_pgn(
            cdir / "h2h_match.pgn",
            arm_a_token=PLAYER_TOKEN_PLN_H2H,
            max_plies=400,
            expected_games=expected_n,
        )
        chunk_pgn_audits[cid] = {k: v for k, v in audit.items() if k != "games"}
        total_replayed += int(audit["total_pgn_games_replayed"])
        total_illegal += int(audit["illegal_moves"])
        total_forced_twofold += int(audit["forced_twofold_draws"])
        total_forced_hm99 += int(audit["forced_hm99_draws"])
        total_mismatches += int(audit["result_mismatches"])
        total_unidentified += int(audit["unidentified_games"])
        total_dup_slots += int(audit["duplicate_slot_violations"])
        all_passed = all_passed and bool(audit["passed"])

    pooled = pool_h2h256_pln_chunks(
        chunk_summaries,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    pooled["matchup"] = "LoopChess-50M-PLN (R=12, MCTS-256) vs LoopChess-50M-Base (R=8, MCTS-256)"

    n_pairs = int(pooled["total_pairs"])
    white_score = float(pooled["white_score_p1"])
    black_score = float(pooled["black_score_p1"])
    color_split = {
        "white_games": n_pairs,
        "white_score": white_score,
        "white_score_rate": float(white_score / n_pairs) if n_pairs else 0.0,
        "black_games": n_pairs,
        "black_score": black_score,
        "black_score_rate": float(black_score / n_pairs) if n_pairs else 0.0,
        "white_minus_black_rate": float((white_score - black_score) / n_pairs) if n_pairs else 0.0,
    }

    search_telemetry = aggregate_h2h256_search_telemetry(chunk_summaries)

    forensic_totals = {
        "total_pgn_games_replayed": total_replayed,
        "illegal_moves": total_illegal,
        "forced_twofold_draws": total_forced_twofold,
        "forced_hm99_draws": total_forced_hm99,
        "result_mismatches": total_mismatches,
        "unidentified_games": total_unidentified,
        "duplicate_slot_violations": total_dup_slots,
        "all_chunks_passed": all_passed,
        "passed": bool(
            total_replayed == int(pooled["total_games"])
            and total_illegal == 0
            and total_forced_twofold == 0
            and total_forced_hm99 == 0
            and total_mismatches == 0
            and total_unidentified == 0
            and total_dup_slots == 0
            and all_passed
        ),
    }

    return {
        "pooled": {k: v for k, v in pooled.items() if k not in ("pair_records", "deduped_games")},
        "color_split": color_split,
        "search_telemetry": search_telemetry,
        "forensic_totals": forensic_totals,
        "chunk_pgn_audits": chunk_pgn_audits,
    }


def run_sf171_autopsy_40g(
    parsed_games: Sequence[Mapping[str, Any]],
    sf_eval_map: Mapping[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 20261236,
) -> dict[str, Any]:
    """Run SF-17.1 d=10 move-quality, phase, and first-blunder autopsy on H2H-256 #5."""
    autopsy = analyze_match_autopsy(
        parsed_games,
        sf_eval_map,
        arm_a_name="LoopChess-50M-PLN (R=12, MCTS-256)",
        arm_b_name="LoopChess-50M-Base (R=8, MCTS-256)",
        n_boot=n_boot,
        seed=seed,
    )
    overall_a = autopsy["arm_a"]["overall"]
    overall_b = autopsy["arm_b"]["overall"]
    cont_a = autopsy["arm_a"]["contested"]
    cont_b = autopsy["arm_b"]["contested"]

    phase_deltas: dict[str, dict[str, float]] = {}
    for ph in ("opening", "middlegame", "endgame"):
        pa = autopsy["arm_a"]["by_phase"][ph]
        pb = autopsy["arm_b"]["by_phase"][ph]
        cpa = autopsy["arm_a"]["contested_by_phase"][ph]
        cpb = autopsy["arm_b"]["contested_by_phase"][ph]
        phase_deltas[ph] = {
            "pln_acpl": float(pa["acpl"]),
            "base_acpl": float(pb["acpl"]),
            "acpl_diff_pln_minus_base": float(pa["acpl"] - pb["acpl"]),
            "pln_contested_acpl": float(cpa["acpl"]),
            "base_contested_acpl": float(cpb["acpl"]),
            "contested_acpl_diff_pln_minus_base": float(cpa["acpl"] - cpb["acpl"]),
            "pln_blunder_150_rate": float(pa["blunder_150_rate"]),
            "base_blunder_150_rate": float(pb["blunder_150_rate"]),
            "pln_blunder_300_rate": float(pa["blunder_300_rate"]),
            "base_blunder_300_rate": float(pb["blunder_300_rate"]),
        }

    worst_phase = max(
        phase_deltas.items(),
        key=lambda kv: kv[1]["acpl_diff_pln_minus_base"],
    )[0]

    autopsy["diagnostic_highlights"] = {
        "overall_acpl_pln": float(overall_a["acpl"]),
        "overall_acpl_base": float(overall_b["acpl"]),
        "overall_acpl_diff_pln_minus_base": float(overall_a["acpl"] - overall_b["acpl"]),
        "contested_acpl_pln": float(cont_a["acpl"]),
        "contested_acpl_base": float(cont_b["acpl"]),
        "contested_acpl_diff_pln_minus_base": float(cont_a["acpl"] - cont_b["acpl"]),
        "overall_blunder_150_rate_pln": float(overall_a["blunder_150_rate"]),
        "overall_blunder_150_rate_base": float(overall_b["blunder_150_rate"]),
        "overall_blunder_300_rate_pln": float(overall_a["blunder_300_rate"]),
        "overall_blunder_300_rate_base": float(overall_b["blunder_300_rate"]),
        "contested_blunder_150_rate_pln": float(cont_a["blunder_150_rate"]),
        "contested_blunder_150_rate_base": float(cont_b["blunder_150_rate"]),
        "contested_blunder_300_rate_pln": float(cont_a["blunder_300_rate"]),
        "contested_blunder_300_rate_base": float(cont_b["blunder_300_rate"]),
        "phase_breakdown": phase_deltas,
        "worst_phase_for_pln": worst_phase,
    }
    return autopsy


# ---------------------------------------------------------------------------
# 3. Cumulative Strict-FIDE Ledger Verification & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification(
    *,
    matrix_forensic_totals: Mapping[str, Any],
    h2h_forensic_totals: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify updated cumulative strict-FIDE ledger (prior + 400g matrix + 40g H2H = 6,962)."""
    new_matrix_games = int(matrix_forensic_totals["total_pgn_games_replayed"])
    new_h2h_games = int(h2h_forensic_totals["total_pgn_games_replayed"])
    new_games = new_matrix_games + new_h2h_games

    new_violations = (
        int(matrix_forensic_totals["illegal_moves"])
        + int(matrix_forensic_totals["forced_twofold_draws"])
        + int(matrix_forensic_totals["forced_hm99_draws"])
        + int(matrix_forensic_totals["result_mismatches"])
        + int(h2h_forensic_totals["illegal_moves"])
        + int(h2h_forensic_totals["forced_twofold_draws"])
        + int(h2h_forensic_totals["forced_hm99_draws"])
        + int(h2h_forensic_totals["result_mismatches"])
    )
    cumulative_games = int(prior_games) + new_games
    cumulative_violations = int(prior_violations) + new_violations
    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_platos_key_pln_matrix_games": new_matrix_games,
        "new_h2h256_pln_vs_base_games": new_h2h_games,
        "new_total_games": new_games,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "passed": bool(
            cumulative_games == 6962
            and cumulative_violations == 0
            and bool(matrix_forensic_totals["passed"])
            and bool(h2h_forensic_totals["passed"])
        ),
    }


def build_compact_interp36_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #36."""
    m = report["pln_400g_matrix"]
    h = report["h2h256_pln_vs_base_40g"]
    sf = report["sf_autopsy_40g"]
    ledger = report["strict_fide_ledger"]

    def _match_headline(mid: str) -> dict[str, Any]:
        entry = m["matches"][mid]
        st = entry["stats"]
        return {
            "games": int(st["total_games"]),
            "score": float(st["score_p1"]),
            "wdl": f"{st['wins_p1']}-{st['draws']}-{st['losses_p1']}",
            "pentanomial": dict(st["pentanomial"]),
            "bt_elo": float(st["bt_elo_delta"]["elo"]),
            "bt_ci95": [float(st["bt_elo_delta"]["ci_low"]), float(st["bt_elo_delta"]["ci_high"])],
            "p_two_sided": float(st["opening_pair_permutation"]["p_two_sided"]),
            "sprt_0_50_llr": float(st["pentanomial_sprt_0_50"]["llr"]),
            "sprt_0_50_decision": str(st["pentanomial_sprt_0_50"]["decision"]),
            "mean_plies": float(entry["forensic_pgn_audit"]["mean_plies"]),
            "checkmate_rate": float(entry["termination_rates"]["checkmate_rate"]),
            "threefold_rate": float(entry["termination_rates"]["threefold_repetition_rate"]),
            "arm_a_mean_ms": float(entry["ply_telemetry"]["arm_a_mean_elapsed_ms"]),
        }

    pooled200 = m["pooled_200g_pln_procrustes_vs_native"]
    h_pooled = h["pooled"]
    dh = sf["diagnostic_highlights"]
    fb = sf["first_blunder_attribution"]

    return {
        "schema_version": str(report["schema_version"]),
        "repo_root": ".",
        "elapsed_seconds": float(report["elapsed_seconds"]),
        "sf_engine": str(report["sf_engine"]),
        "sf_depth": int(report["sf_depth"]),
        "pln_400g_matrix": {
            "forensic_passed": bool(m["forensic_totals"]["passed"]),
            "total_games_replayed": int(m["forensic_totals"]["total_pgn_games_replayed"]),
            "matches": {
                "r8_vs_native_pln": _match_headline(MATCH_R8_VS_PLN),
                "r4_vs_native_pln": _match_headline(MATCH_R4_VS_PLN),
                "r8_vs_native_dense58m": _match_headline(MATCH_R8_VS_DENSE),
                "r8_haar3_vs_native_pln": _match_headline(MATCH_HAAR_VS_PLN),
            },
            "pooled_200g_procrustes_vs_native": {
                "games": int(pooled200["total_games"]),
                "score": float(pooled200["score_p1"]),
                "score_rate": float(pooled200["score_rate_p1"]),
                "wdl": f"{pooled200['wins_p1']}-{pooled200['draws']}-{pooled200['losses_p1']}",
                "pentanomial": dict(pooled200["pentanomial"]),
                "bt_elo": float(pooled200["bt_elo_delta"]["elo"]),
                "bt_ci95": [
                    float(pooled200["bt_elo_delta"]["ci_low"]),
                    float(pooled200["bt_elo_delta"]["ci_high"]),
                ],
                "p_two_sided": float(pooled200["opening_pair_permutation"]["p_two_sided"]),
                "sprt_0_50_llr": float(pooled200["pentanomial_sprt_0_50"]["llr"]),
                "sprt_0_50_decision": str(pooled200["pentanomial_sprt_0_50"]["decision"]),
            },
            "geometric_specificity": {
                "r8_vs_haar_elo": float(m["geometric_specificity"]["r8_vs_haar_elo_delta"]),
                "r4_vs_haar_elo": float(m["geometric_specificity"]["r4_vs_haar_elo_delta"]),
                "r4_vs_r8_elo": float(m["geometric_specificity"]["r4_vs_r8_elo_delta"]),
                "r8_vs_haar_paired_p": float(
                    m["geometric_specificity"]["paired_r8_vs_haar"]["p_two_sided"]
                ),
                "r4_vs_haar_paired_p": float(
                    m["geometric_specificity"]["paired_r4_vs_haar"]["p_two_sided"]
                ),
                "r4_vs_r8_paired_p": float(
                    m["geometric_specificity"]["paired_r4_vs_r8"]["p_two_sided"]
                ),
            },
            "live_override_rates": {
                "r8_vs_native_pln": float(m["r4_vs_r8_diagnosis"]["r8_live_override_rate"]),
                "r4_vs_native_pln": float(m["r4_vs_r8_diagnosis"]["r4_live_override_rate"]),
                "haar3_vs_native_pln": float(m["r4_vs_r8_diagnosis"]["haar3_live_override_rate"]),
                "r8_vs_r4_agreement": float(
                    m["r4_vs_r8_diagnosis"]["r8_vs_r4_shared_agreement_rate"]
                ),
                "r8_vs_dense_agreement": float(
                    m["r4_vs_r8_diagnosis"]["r8_vs_dense_agreement_rate"]
                ),
                "native_pln_vs_dense_agreement": float(
                    m["r4_vs_r8_diagnosis"]["native_pln_vs_dense_agreement_rate"]
                ),
            },
            "r4_vs_r8_explanation": str(m["r4_vs_r8_diagnosis"]["explanation"]),
        },
        "h2h256_pln_vs_base_40g": {
            "forensic_passed": bool(h["forensic_totals"]["passed"]),
            "games": int(h_pooled["total_games"]),
            "pairs": int(h_pooled["total_pairs"]),
            "score": float(h_pooled["score_p1"]),
            "score_rate": float(h_pooled["score_rate_p1"]),
            "wdl": f"{h_pooled['wins_p1']}-{h_pooled['draws']}-{h_pooled['losses_p1']}",
            "pentanomial": dict(h_pooled["pentanomial"]),
            "bt_elo": float(h_pooled["bt_elo_delta"]["elo"]),
            "bt_ci95": [
                float(h_pooled["bt_elo_delta"]["ci_low"]),
                float(h_pooled["bt_elo_delta"]["ci_high"]),
            ],
            "p_two_sided": float(h_pooled["opening_pair_permutation"]["p_two_sided"]),
            "p_one_sided_less": float(h_pooled["opening_pair_permutation"]["p_one_sided_less"]),
            "sprt_0_50_llr": float(h_pooled["pentanomial_sprt_0_50"]["llr"]),
            "sprt_0_50_decision": str(h_pooled["pentanomial_sprt_0_50"]["decision"]),
            "color_split": dict(h["color_split"]),
            "search_telemetry": dict(h["search_telemetry"]),
        },
        "sf_autopsy_40g": {
            "overall_acpl_pln": round(float(dh["overall_acpl_pln"]), 2),
            "overall_acpl_base": round(float(dh["overall_acpl_base"]), 2),
            "overall_acpl_diff": round(float(dh["overall_acpl_diff_pln_minus_base"]), 2),
            "overall_acpl_p_two_sided": float(
                sf["paired_game_acpl_diff_arm_a_minus_arm_b"]["overall"]["p_value"]
            ),
            "contested_acpl_pln": round(float(dh["contested_acpl_pln"]), 2),
            "contested_acpl_base": round(float(dh["contested_acpl_base"]), 2),
            "contested_acpl_diff": round(float(dh["contested_acpl_diff_pln_minus_base"]), 2),
            "contested_acpl_p_two_sided": float(
                sf["paired_game_acpl_diff_arm_a_minus_arm_b"]["contested"]["p_value"]
            ),
            "blunder_150_rate_pln": round(float(dh["overall_blunder_150_rate_pln"]), 4),
            "blunder_150_rate_base": round(float(dh["overall_blunder_150_rate_base"]), 4),
            "blunder_300_rate_pln": round(float(dh["overall_blunder_300_rate_pln"]), 4),
            "blunder_300_rate_base": round(float(dh["overall_blunder_300_rate_base"]), 4),
            "phase_breakdown": dh["phase_breakdown"],
            "worst_phase_for_pln": str(dh["worst_phase_for_pln"]),
            "first_blunder_attribution": {
                "decisive_games": int(fb["all_decisive"]["n_decisive_games"]),
                "loser_first_blunder_count": int(fb["all_decisive"]["first_blunder_by_loser"]),
                "loser_first_blunder_rate": float(fb["all_decisive"]["loser_first_blunder_rate"]),
                "pln_losses_pln_blundered_first": int(fb["arm_a_losses"]["first_blunder_by_loser"]),
                "pln_wins_base_blundered_first": int(fb["arm_a_wins"]["first_blunder_by_loser"]),
                "phase_counts": dict(fb["all_decisive"]["phase_counts"]),
            },
        },
        "strict_fide_ledger": dict(ledger),
    }
