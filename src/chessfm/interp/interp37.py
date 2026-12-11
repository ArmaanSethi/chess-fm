"""INTERP #37: Forensic & Mechanistic Closure of the 600-Game Phase 24 Frontier Suite.

Pure, deterministic float64 analysis library supporting:
1. **600/600 Strict-FIDE PGN Forensic Replay & Cumulative 7,562-Game Ledger**:
   - Replays every PGN game across all 6 Phase 24 matches (Live Platonic Safety CB 200g,
     Reverse Plato's Key 200g, Sustained Platonic Drip 200g), verifying 0 illegal moves,
     0 forced twofold draws, 0 forced hm99 draws, 0 result mismatches, and exact 1-to-1
     PGN-to-JSONL move alignment.
   - Verifies cumulative strict-FIDE ledger: ``6,962`` prior + ``600`` new = ``7,562``
     strict-FIDE games with ``0`` violations.
2. **Live Platonic Safety CB MCTS-32 Telemetry, Efficiency & SF Tactical-Danger Audit**:
   - Exact trigger rates, mean MCTS nodes/move (``Platonic-CB`` vs ``Entropy-CB`` vs
     ``Uniform-MCTS8``), BT Elo + 95% CIs, opening-pair permutation p-values, SPRT LLRs,
     and Elo-per-Node efficiency / Pareto dominance verification.
   - Stratified Stockfish ``d=10`` MultiPV=2 tactical-danger audit verifying whether
     ``Platonic-CB`` triggers MCTS-32 on sharper / higher-danger positions than
     non-triggered plies and than ``Entropy-CB``.
3. **Bidirectional Asymmetry Analysis (Forward ``+333.5 Elo`` vs Reverse ``-3.5 Elo``)**:
   - Exact contrast of Forward (``Dense-58M L12 -> Loop-50M r=4``) vs Reverse
     (``Loop-50M r=4 -> Dense-58M L12``), shared-FEN4 live move-override rates, Procrustes
     fit geometry, and checkmate / threefold termination breakdowns.
4. **Sustained Platonic Drip (``r=2,4,6,8``, ``alpha=0.20``) vs Single-Shot Analysis**:
   - Exact telemetry, shared-FEN4 override rates, and per-loop ``k_rem`` fit diagnostics
     explaining the ``+45.42 -> +3.47 Elo`` drop via ``k_rem=0`` readout perturbation at
     ``r=8``.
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
from chessfm.interp.interp31 import (
    compute_pair_pool_statistics,
    forensic_replay_pgn,
)
from chessfm.interp.interp36 import (
    compare_matched_opening_pairs,
    compute_shared_fen4_move_agreement,
    extract_pair_records_from_match,
)

# Prior strict-FIDE ledger baseline (from INTERP #36)
PRIOR_STRICT_FIDE_GAMES: int = 6962
PRIOR_STRICT_FIDE_VIOLATIONS: int = 0
EXPECTED_NEW_PHASE24_GAMES: int = 600
EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES: int = 7562

# Match IDs
SAFETY_CB_MATCH_1: str = "match1_platonic_cb_vs_entropy_cb"
SAFETY_CB_MATCH_2: str = "match2_platonic_cb_vs_uniform_mcts8"

REV_MATCH_1: str = "match1_rev_procrustes_loop_to_dense_vs_native"
REV_MATCH_2: str = "match2_rev_haar3_loop_to_dense_vs_native"

FWD_MATCH_1: str = "match1_zg1a_linear_a06_vs_native"
FWD_MATCH_2: str = "match2_haar_linear_a06_vs_native"

DRIP_MATCH_1: str = "match1_sustained_drip_vs_native_loop50m"
DRIP_MATCH_2: str = "match2_sustained_drip_vs_singleshot_zg1a"

# PGN Player labels
LABEL_PLATONIC_CB: str = "ChessFM-v2-Platonic-CB-MCTS32-Loop1M-R8"
LABEL_ENTROPY_CB: str = "ChessFM-v2-Entropy-CB-MCTS32-Loop1M-R8"
LABEL_UNIFORM_MCTS8: str = "ChessFM-v2-Uniform-MCTS8-Loop1M-R8"

LABEL_REV_PROC: str = "ChessFM-v2-RevProc-Loop50M-to-Dense58M-L12-a04-N1"
LABEL_REV_HAAR3: str = "ChessFM-v2-RevHaar3-Loop50M-to-Dense58M-L12-a04-N1"
LABEL_NATIVE_DENSE: str = "ChessFM-v2-Native-Dense58M-N1"

LABEL_FWD_PROC: str = "ChessFM-v2-ZG1A-Linear-a06-N1"
LABEL_FWD_HAAR3: str = "ChessFM-v2-Haar3Seed-Linear-a06-N1"
LABEL_NATIVE_LOOP: str = "ChessFM-v2-Native-Loop50M-R8-N1"

LABEL_DRIP: str = "ChessFM-v2-SustainedDrip-r2468-a020-Loop50M-R8-N1"
LABEL_SINGLESHOT: str = "ChessFM-v2-SingleShot-ZG1A-r4-a060-Loop50M-R8-N1"

TACTICAL_GAP_FORCING_150_CP: float = 150.0
TACTICAL_GAP_FORCING_300_CP: float = 300.0
BLUNDER_150_CP: float = 150.0


# ---------------------------------------------------------------------------
# 1. Generic PGN + JSONL Forensic & Telemetry Helpers
# ---------------------------------------------------------------------------


def _safe_quantiles(values: Sequence[float]) -> dict[str, float]:
    """Compute deterministic summary quantiles for a numeric sequence."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _extract_pgn_games_metadata(pgn_path: Path) -> list[dict[str, Any]]:
    """Parse PGN games for move alignment, termination, and ply-length stats."""
    games: list[dict[str, Any]] = []
    with pgn_path.open("r", encoding="utf-8") as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            rnd = str(game.headers.get("Round", "")).strip()
            pair_idx = int(rnd.split(".")[0]) - 1 if "." in rnd else len(games) // 2
            moves_uci = [mv.uci() for mv in game.mainline_moves()]
            games.append(
                {
                    "pair_idx": pair_idx,
                    "round": rnd,
                    "white": str(game.headers.get("White", "")).strip(),
                    "black": str(game.headers.get("Black", "")).strip(),
                    "result": str(game.headers.get("Result", "")).strip(),
                    "termination": str(game.headers.get("Termination", "unknown")).strip(),
                    "plies": len(moves_uci),
                    "moves_uci": moves_uci,
                }
            )
    return games


def analyze_ply_jsonl_telemetry(
    jsonl_path: Path,
    *,
    player_a_id: str,
    pgn_games: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Parse per-ply JSONL telemetry (including MCTS nodes & CB signals) and verify PGN alignment."""
    total_rows = 0
    arm_a_plies = 0
    arm_b_plies = 0
    arm_a_triggered = 0
    arm_b_triggered = 0
    arm_a_donor_calls = 0
    arm_b_donor_calls = 0
    arm_a_nodes: list[float] = []
    arm_b_nodes: list[float] = []
    arm_a_elapsed_ms: list[float] = []
    arm_b_elapsed_ms: list[float] = []
    arm_a_sig_trig: list[float] = []
    arm_a_sig_nontrig: list[float] = []
    arm_b_sig_trig: list[float] = []
    arm_b_sig_nontrig: list[float] = []
    mode_counts_a: Counter[str] = Counter()
    mode_counts_b: Counter[str] = Counter()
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
            nodes = row.get("nodes_used")
            sig = row.get("signal_value")
            mode = str(row.get("mode", ""))

            if pid == player_a_id:
                arm_a_plies += 1
                if trig:
                    arm_a_triggered += 1
                arm_a_donor_calls += dcalls
                arm_a_elapsed_ms.append(ems)
                if nodes is not None:
                    arm_a_nodes.append(float(nodes))
                if sig is not None:
                    (arm_a_sig_trig if trig else arm_a_sig_nontrig).append(float(sig))
                if mode:
                    mode_counts_a[mode] += 1
            else:
                arm_b_plies += 1
                if trig:
                    arm_b_triggered += 1
                arm_b_donor_calls += dcalls
                arm_b_elapsed_ms.append(ems)
                if nodes is not None:
                    arm_b_nodes.append(float(nodes))
                if sig is not None:
                    (arm_b_sig_trig if trig else arm_b_sig_nontrig).append(float(sig))
                if mode:
                    mode_counts_b[mode] += 1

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
        "arm_b_trigger_rate": float(arm_b_triggered / arm_b_plies) if arm_b_plies else 0.0,
        "arm_a_donor_calls": arm_a_donor_calls,
        "arm_b_donor_calls": arm_b_donor_calls,
        "arm_a_total_nodes": int(round(sum(arm_a_nodes))) if arm_a_nodes else arm_a_plies,
        "arm_b_total_nodes": int(round(sum(arm_b_nodes))) if arm_b_nodes else arm_b_plies,
        "arm_a_mean_nodes_per_move": float(np.mean(arm_a_nodes)) if arm_a_nodes else 1.0,
        "arm_b_mean_nodes_per_move": float(np.mean(arm_b_nodes)) if arm_b_nodes else 1.0,
        "arm_a_mean_elapsed_ms": float(np.mean(arm_a_elapsed_ms)) if arm_a_elapsed_ms else 0.0,
        "arm_a_median_elapsed_ms": float(np.median(arm_a_elapsed_ms)) if arm_a_elapsed_ms else 0.0,
        "arm_b_mean_elapsed_ms": float(np.mean(arm_b_elapsed_ms)) if arm_b_elapsed_ms else 0.0,
        "arm_b_median_elapsed_ms": float(np.median(arm_b_elapsed_ms)) if arm_b_elapsed_ms else 0.0,
        "arm_a_signal_triggered": _safe_quantiles(arm_a_sig_trig),
        "arm_a_signal_nontriggered": _safe_quantiles(arm_a_sig_nontrig),
        "arm_b_signal_triggered": _safe_quantiles(arm_b_sig_trig),
        "arm_b_signal_nontriggered": _safe_quantiles(arm_b_sig_nontrig),
        "arm_a_modes": dict(sorted(mode_counts_a.items())),
        "arm_b_modes": dict(sorted(mode_counts_b.items())),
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


def analyze_single_phase24_match(
    match_payload: Mapping[str, Any],
    *,
    pgn_path: Path,
    jsonl_path: Path,
    expected_games: int = 100,
    seed: int = 20261237,
) -> dict[str, Any]:
    """Run full forensic PGN replay, JSONL alignment, termination & pair-pool stats for one match."""
    arm_a_label = str(match_payload.get("player_a_label", ""))
    forensic_full = forensic_replay_pgn(
        pgn_path,
        arm_a_token=arm_a_label,
        expected_games=expected_games,
    )
    forensic = {k: v for k, v in forensic_full.items() if k != "games"}
    pgn_games = _extract_pgn_games_metadata(pgn_path)
    player_a_id = str(match_payload["player_a_id"])
    player_b_id = str(match_payload.get("player_b_id", "opponent"))
    ply_telemetry = analyze_ply_jsonl_telemetry(
        jsonl_path,
        player_a_id=player_a_id,
        pgn_games=pgn_games,
    )

    pair_records = extract_pair_records_from_match(
        match_payload,
        pair_key_prefix=f"{match_payload['match_id']}_",
    )
    recomputed_stats = compute_pair_pool_statistics(
        pair_records,
        opponent_name=player_b_id,
        n_boot=2000,
        n_perm=100000,
        seed=seed,
    )

    term_counts: Counter[str] = Counter()
    plies_list: list[int] = []
    decisive_plies: list[int] = []
    draw_plies: list[int] = []
    for g in match_payload.get("games", []):
        term = str(g.get("termination", "unknown"))
        term_counts[term] += 1
        pl = int(g.get("plies", 0))
        plies_list.append(pl)
        if float(g.get("player_a_score", 0.5)) == 0.5:
            draw_plies.append(pl)
        else:
            decisive_plies.append(pl)

    reported_stats = match_payload.get("stats", {})
    reported_elo = float(reported_stats.get("bt_elo_delta", {}).get("elo", 0.0))
    recomputed_elo = float(recomputed_stats["bt_elo_delta"]["elo"])
    elo_parity_abs_diff = abs(reported_elo - recomputed_elo)

    return {
        "match_id": str(match_payload["match_id"]),
        "title": str(match_payload.get("title", "")),
        "player_a_id": player_a_id,
        "player_a_label": arm_a_label,
        "player_b_id": player_b_id,
        "player_b_label": str(match_payload.get("player_b_label", "")),
        "wall_sec": float(match_payload.get("wall_sec", 0.0)),
        "forensic_replay": forensic,
        "reported_stats": reported_stats,
        "recomputed_stats": recomputed_stats,
        "elo_parity_abs_diff": float(elo_parity_abs_diff),
        "reported_telemetry": dict(match_payload.get("telemetry", {})),
        "ply_telemetry": ply_telemetry,
        "terminations": dict(sorted(term_counts.items())),
        "game_lengths": {
            "all": _safe_quantiles(plies_list),
            "decisive": _safe_quantiles(decisive_plies),
            "draws": _safe_quantiles(draw_plies),
        },
        "pair_records": pair_records,
    }


def _aggregate_forensic_totals(match_entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate forensic PGN replay counts across a list of match analyses."""
    total_games = sum(int(m["forensic_replay"]["total_pgn_games_replayed"]) for m in match_entries)
    illegal = sum(int(m["forensic_replay"]["illegal_moves"]) for m in match_entries)
    twofold = sum(int(m["forensic_replay"]["forced_twofold_draws"]) for m in match_entries)
    hm99 = sum(int(m["forensic_replay"]["forced_hm99_draws"]) for m in match_entries)
    mismatches = sum(int(m["forensic_replay"]["result_mismatches"]) for m in match_entries)
    jsonl_aligned_all = all(
        bool(m["ply_telemetry"]["pgn_alignment"]["passed"]) for m in match_entries
    )
    forensic_passed_all = all(bool(m["forensic_replay"]["passed"]) for m in match_entries)
    return {
        "n_matches": len(match_entries),
        "total_pgn_games_replayed": total_games,
        "illegal_moves": illegal,
        "forced_twofold_draws": twofold,
        "forced_hm99_draws": hm99,
        "result_mismatches": mismatches,
        "all_pgn_jsonl_aligned": jsonl_aligned_all,
        "passed": bool(
            forensic_passed_all
            and jsonl_aligned_all
            and illegal == 0
            and twofold == 0
            and hm99 == 0
            and mismatches == 0
        ),
    }


# ---------------------------------------------------------------------------
# 2. Live Platonic Safety CB MCTS-32 Telemetry & Efficiency Audit (200g)
# ---------------------------------------------------------------------------


def _compute_node_efficiency(
    *,
    elo: float,
    ci_low: float,
    ci_high: float,
    a_mean_nodes: float,
    b_mean_nodes: float,
    a_total_nodes: int,
    b_total_nodes: int,
    a_trigger_rate: float,
    b_trigger_rate: float,
) -> dict[str, Any]:
    """Compute Elo-per-node and Pareto node-budget dominance metrics."""
    node_delta = float(a_mean_nodes - b_mean_nodes)
    node_savings_pct = (
        float((b_mean_nodes - a_mean_nodes) / b_mean_nodes * 100.0) if b_mean_nodes > 0 else 0.0
    )
    elo_per_node = float(elo / a_mean_nodes) if a_mean_nodes > 0 else 0.0
    pareto_dominant = bool(elo > 0.0 and node_delta < 0.0)
    marginal_elo_per_extra_node: float | None = (
        float(elo / node_delta) if node_delta > 1e-9 else None
    )
    return {
        "elo": float(elo),
        "elo_ci95": [float(ci_low), float(ci_high)],
        "a_mean_nodes_per_move": float(a_mean_nodes),
        "b_mean_nodes_per_move": float(b_mean_nodes),
        "node_delta_a_minus_b": node_delta,
        "node_savings_pct_vs_b": node_savings_pct,
        "a_total_nodes": int(a_total_nodes),
        "b_total_nodes": int(b_total_nodes),
        "total_node_delta_a_minus_b": int(a_total_nodes - b_total_nodes),
        "a_trigger_rate": float(a_trigger_rate),
        "b_trigger_rate": float(b_trigger_rate),
        "elo_per_node_used": elo_per_node,
        "marginal_elo_per_extra_node": marginal_elo_per_extra_node,
        "pareto_dominant_fewer_nodes_higher_elo": pareto_dominant,
    }


def analyze_safety_cb_200g(safety_cb_dir: Path, *, seed: int = 20261237) -> dict[str, Any]:
    """Analyze the 200-game Live Platonic Safety CB MCTS-32 suite."""
    summary = json.loads((safety_cb_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    matches_in = summary["matches"]

    m1 = analyze_single_phase24_match(
        matches_in[SAFETY_CB_MATCH_1],
        pgn_path=safety_cb_dir / f"{SAFETY_CB_MATCH_1}.pgn",
        jsonl_path=safety_cb_dir / f"{SAFETY_CB_MATCH_1}_plies.jsonl",
        expected_games=100,
        seed=seed,
    )
    m2 = analyze_single_phase24_match(
        matches_in[SAFETY_CB_MATCH_2],
        pgn_path=safety_cb_dir / f"{SAFETY_CB_MATCH_2}.pgn",
        jsonl_path=safety_cb_dir / f"{SAFETY_CB_MATCH_2}_plies.jsonl",
        expected_games=100,
        seed=seed + 1,
    )

    m1_bt = m1["reported_stats"]["bt_elo_delta"]
    m1_pt = m1["ply_telemetry"]
    eff_m1 = _compute_node_efficiency(
        elo=float(m1_bt["elo"]),
        ci_low=float(m1_bt["ci_low"]),
        ci_high=float(m1_bt["ci_high"]),
        a_mean_nodes=float(m1_pt["arm_a_mean_nodes_per_move"]),
        b_mean_nodes=float(m1_pt["arm_b_mean_nodes_per_move"]),
        a_total_nodes=int(m1_pt["arm_a_total_nodes"]),
        b_total_nodes=int(m1_pt["arm_b_total_nodes"]),
        a_trigger_rate=float(m1_pt["arm_a_trigger_rate"]),
        b_trigger_rate=float(m1_pt["arm_b_trigger_rate"]),
    )

    m2_bt = m2["reported_stats"]["bt_elo_delta"]
    m2_pt = m2["ply_telemetry"]
    eff_m2 = _compute_node_efficiency(
        elo=float(m2_bt["elo"]),
        ci_low=float(m2_bt["ci_low"]),
        ci_high=float(m2_bt["ci_high"]),
        a_mean_nodes=float(m2_pt["arm_a_mean_nodes_per_move"]),
        b_mean_nodes=float(m2_pt["arm_b_mean_nodes_per_move"]),
        a_total_nodes=int(m2_pt["arm_a_total_nodes"]),
        b_total_nodes=int(m2_pt["arm_b_total_nodes"]),
        a_trigger_rate=float(m2_pt["arm_a_trigger_rate"]),
        b_trigger_rate=float(m2_pt["arm_b_trigger_rate"]),
    )

    forensic_totals = _aggregate_forensic_totals([m1, m2])

    return {
        "kernel_id": str(summary.get("kernel_id", "")),
        "site": str(summary.get("site", "")),
        "modal_spend_usd": float(summary.get("modal_spend_usd", 0.0)),
        "calibration_and_procrustes_fit": summary.get("calibration_and_procrustes_fit", {}),
        "forensic_totals": forensic_totals,
        "matches": {
            SAFETY_CB_MATCH_1: {k: v for k, v in m1.items() if k != "pair_records"},
            SAFETY_CB_MATCH_2: {k: v for k, v in m2.items() if k != "pair_records"},
        },
        "efficiency_audit": {
            "platonic_cb_vs_entropy_cb": eff_m1,
            "platonic_cb_vs_uniform_mcts8": eff_m2,
            "platonic_uses_fewer_nodes_than_uniform_mcts8": bool(
                eff_m2["pareto_dominant_fewer_nodes_higher_elo"]
            ),
        },
    }


# ---------------------------------------------------------------------------
# 2b. Stratified Stockfish d=10 Tactical-Danger Audit for Safety CB
# ---------------------------------------------------------------------------


def extract_stratified_cb_plies(
    pgn_path: Path,
    jsonl_path: Path,
    *,
    player_id: str,
    n_triggered: int = 80,
    n_untriggered: int = 80,
    seed: int = 20261237,
) -> list[dict[str, Any]]:
    """Reconstruct exact pre-move FENs from PGN+JSONL and sample triggered vs non-triggered plies."""
    # Index JSONL rows by (pair_idx, round, ply)
    rows_by_key: dict[tuple[int, str, int], dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            key = (int(row["pair_idx"]), str(row["round"]).strip(), int(row["ply"]))
            rows_by_key[key] = row

    trig_pool: list[dict[str, Any]] = []
    nontrig_pool: list[dict[str, Any]] = []

    with pgn_path.open("r", encoding="utf-8") as fh:
        game_idx = 0
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            rnd = str(game.headers.get("Round", "")).strip()
            pair_idx = int(rnd.split(".")[0]) - 1 if "." in rnd else game_idx // 2
            result = str(game.headers.get("Result", "")).strip()
            is_decisive = result in ("1-0", "0-1")
            board = game.board()
            for ply_1idx, mv in enumerate(game.mainline_moves(), start=1):
                key = (pair_idx, rnd, ply_1idx)
                row = rows_by_key.get(key)
                if row is not None and str(row["player_id"]) == player_id:
                    uci = mv.uci()
                    if str(row["move_uci"]).strip() != uci:
                        raise ValueError(
                            f"PGN/JSONL mismatch at {key}: pgn={uci} jsonl={row['move_uci']}"
                        )
                    entry = {
                        "pair_idx": pair_idx,
                        "round": rnd,
                        "ply": ply_1idx,
                        "player_id": player_id,
                        "fen_before": board.fen(),
                        "move_uci": uci,
                        "triggered": bool(row.get("triggered", False)),
                        "signal_value": (
                            float(row["signal_value"])
                            if row.get("signal_value") is not None
                            else None
                        ),
                        "nodes_used": int(row.get("nodes_used", 1)),
                        "in_check": bool(board.is_check()),
                        "is_decisive_game": is_decisive,
                        "result": result,
                    }
                    (trig_pool if entry["triggered"] else nontrig_pool).append(entry)
                board.push(mv)
            game_idx += 1

    rng = np.random.default_rng(seed)
    k_trig = min(int(n_triggered), len(trig_pool))
    k_nontrig = min(int(n_untriggered), len(nontrig_pool))
    idx_t = (
        sorted(rng.choice(len(trig_pool), size=k_trig, replace=False).tolist())
        if k_trig > 0
        else []
    )
    idx_nt = (
        sorted(rng.choice(len(nontrig_pool), size=k_nontrig, replace=False).tolist())
        if k_nontrig > 0
        else []
    )
    return [trig_pool[i] for i in idx_t] + [nontrig_pool[i] for i in idx_nt]


def _two_sample_permutation_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_perm: int = 10000,
    seed: int = 20261237,
) -> dict[str, float]:
    """Two-sample Monte Carlo permutation test for difference in means (a - b)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size == 0 or arr_b.size == 0:
        return {
            "mean_a": float(np.mean(arr_a)) if arr_a.size else 0.0,
            "mean_b": float(np.mean(arr_b)) if arr_b.size else 0.0,
            "diff_a_minus_b": 0.0,
            "p_one_sided_a_greater": 1.0,
            "p_two_sided": 1.0,
        }
    obs = float(np.mean(arr_a) - np.mean(arr_b))
    combined = np.concatenate([arr_a, arr_b])
    n_a = arr_a.size
    rng = np.random.default_rng(seed)
    ge_count = 0
    abs_ge_count = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        d = float(np.mean(perm[:n_a]) - np.mean(perm[n_a:]))
        if d >= obs - 1e-12:
            ge_count += 1
        if abs(d) >= abs(obs) - 1e-12:
            abs_ge_count += 1
    return {
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "diff_a_minus_b": obs,
        "p_one_sided_a_greater": float((ge_count + 1) / (n_perm + 1)),
        "p_two_sided": float((abs_ge_count + 1) / (n_perm + 1)),
    }


def _summarize_evaluated_bucket(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize Stockfish tactical-danger and move-quality metrics for a ply bucket."""
    if not rows:
        return {
            "n_plies": 0,
            "tactical_gap_cp": _safe_quantiles([]),
            "abs_eval_cp": _safe_quantiles([]),
            "cpl": _safe_quantiles([]),
            "forcing_only_move_rate_150cp": 0.0,
            "forcing_only_move_rate_300cp": 0.0,
            "in_check_rate": 0.0,
            "blunder_150_rate": 0.0,
            "best_move_match_rate": 0.0,
            "mean_ply": 0.0,
            "mean_signal_value": 0.0,
        }
    gaps = [float(r["tactical_gap_cp"]) for r in rows]
    abs_evals = [abs(float(r["pv1_cp"])) for r in rows]
    cpls = [float(r["cpl"]) for r in rows]
    sigs = [float(r["signal_value"]) for r in rows if r.get("signal_value") is not None]
    n = len(rows)
    return {
        "n_plies": n,
        "tactical_gap_cp": _safe_quantiles(gaps),
        "abs_eval_cp": _safe_quantiles(abs_evals),
        "cpl": _safe_quantiles(cpls),
        "forcing_only_move_rate_150cp": float(
            sum(1 for g in gaps if g >= TACTICAL_GAP_FORCING_150_CP) / n
        ),
        "forcing_only_move_rate_300cp": float(
            sum(1 for g in gaps if g >= TACTICAL_GAP_FORCING_300_CP) / n
        ),
        "in_check_rate": float(sum(1 for r in rows if bool(r.get("in_check", False))) / n),
        "blunder_150_rate": float(sum(1 for c in cpls if c >= BLUNDER_150_CP) / n),
        "best_move_match_rate": float(
            sum(1 for r in rows if bool(r.get("played_best", False))) / n
        ),
        "mean_ply": float(np.mean([float(r["ply"]) for r in rows])),
        "mean_signal_value": float(np.mean(sigs)) if sigs else 0.0,
    }


def summarize_sf_cb_trigger_audit(
    cohorts: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    engine_name: str = "Stockfish",
    depth: int = 10,
    seed: int = 20261237,
) -> dict[str, Any]:
    """Aggregate Stockfish tactical-danger metrics comparing triggered vs non-triggered CB plies."""
    cohort_summaries: dict[str, Any] = {}
    for idx, (cohort_name, rows) in enumerate(cohorts.items()):
        trig = [r for r in rows if bool(r["triggered"])]
        nontrig = [r for r in rows if not bool(r["triggered"])]
        s_trig = _summarize_evaluated_bucket(trig)
        s_nontrig = _summarize_evaluated_bucket(nontrig)

        gap_perm = _two_sample_permutation_diff(
            [float(r["tactical_gap_cp"]) for r in trig],
            [float(r["tactical_gap_cp"]) for r in nontrig],
            n_perm=10000,
            seed=seed + idx * 17,
        )
        abs_eval_perm = _two_sample_permutation_diff(
            [abs(float(r["pv1_cp"])) for r in trig],
            [abs(float(r["pv1_cp"])) for r in nontrig],
            n_perm=10000,
            seed=seed + idx * 17 + 1,
        )
        cpl_perm = _two_sample_permutation_diff(
            [float(r["cpl"]) for r in trig],
            [float(r["cpl"]) for r in nontrig],
            n_perm=10000,
            seed=seed + idx * 17 + 2,
        )

        cohort_summaries[cohort_name] = {
            "n_total": len(rows),
            "triggered": s_trig,
            "nontriggered": s_nontrig,
            "selectivity_triggered_minus_nontriggered": {
                "tactical_gap_cp": gap_perm,
                "abs_eval_cp": abs_eval_perm,
                "cpl": cpl_perm,
                "forcing_only_move_150cp_diff": float(
                    s_trig["forcing_only_move_rate_150cp"]
                    - s_nontrig["forcing_only_move_rate_150cp"]
                ),
                "forcing_only_move_300cp_diff": float(
                    s_trig["forcing_only_move_rate_300cp"]
                    - s_nontrig["forcing_only_move_rate_300cp"]
                ),
                "in_check_rate_diff": float(s_trig["in_check_rate"] - s_nontrig["in_check_rate"]),
            },
        }

    # Direct head-to-head trigger selectivity: Platonic-CB triggered vs Entropy-CB triggered
    platonic_vs_entropy_triggered: dict[str, Any] = {}
    if "match1_platonic_cb" in cohorts and "match1_entropy_cb" in cohorts:
        p_trig = [r for r in cohorts["match1_platonic_cb"] if bool(r["triggered"])]
        e_trig = [r for r in cohorts["match1_entropy_cb"] if bool(r["triggered"])]
        platonic_vs_entropy_triggered = {
            "n_platonic_triggered": len(p_trig),
            "n_entropy_triggered": len(e_trig),
            "tactical_gap_cp": _two_sample_permutation_diff(
                [float(r["tactical_gap_cp"]) for r in p_trig],
                [float(r["tactical_gap_cp"]) for r in e_trig],
                n_perm=10000,
                seed=seed + 501,
            ),
            "abs_eval_cp": _two_sample_permutation_diff(
                [abs(float(r["pv1_cp"])) for r in p_trig],
                [abs(float(r["pv1_cp"])) for r in e_trig],
                n_perm=10000,
                seed=seed + 502,
            ),
            "cpl": _two_sample_permutation_diff(
                [float(r["cpl"]) for r in p_trig],
                [float(r["cpl"]) for r in e_trig],
                n_perm=10000,
                seed=seed + 503,
            ),
            "forcing_only_move_150cp_diff_platonic_minus_entropy": float(
                cohort_summaries["match1_platonic_cb"]["triggered"]["forcing_only_move_rate_150cp"]
                - cohort_summaries["match1_entropy_cb"]["triggered"]["forcing_only_move_rate_150cp"]
            ),
            "in_check_rate_diff_platonic_minus_entropy": float(
                cohort_summaries["match1_platonic_cb"]["triggered"]["in_check_rate"]
                - cohort_summaries["match1_entropy_cb"]["triggered"]["in_check_rate"]
            ),
        }

    return {
        "engine_name": engine_name,
        "depth": int(depth),
        "multipv": 2,
        "cohorts": cohort_summaries,
        "platonic_vs_entropy_triggered_comparison": platonic_vs_entropy_triggered,
    }


# ---------------------------------------------------------------------------
# 3. Bidirectional Asymmetry Analysis (Forward vs Reverse Plato's Key)
# ---------------------------------------------------------------------------


def analyze_bidirectional_asymmetry_200g(
    reverse_dir: Path,
    forward_dir: Path,
    *,
    seed: int = 20261237,
) -> dict[str, Any]:
    """Analyze Reverse Plato's Key (200g) and contrast with Forward Plato's Key (200g)."""
    rev_summary = json.loads((reverse_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    fwd_summary = json.loads((forward_dir / "h2h_summary.json").read_text(encoding="utf-8"))

    rev_m1 = analyze_single_phase24_match(
        rev_summary["matches"][REV_MATCH_1],
        pgn_path=reverse_dir / f"{REV_MATCH_1}.pgn",
        jsonl_path=reverse_dir / f"{REV_MATCH_1}_plies.jsonl",
        expected_games=100,
        seed=seed + 10,
    )
    rev_m2 = analyze_single_phase24_match(
        rev_summary["matches"][REV_MATCH_2],
        pgn_path=reverse_dir / f"{REV_MATCH_2}.pgn",
        jsonl_path=reverse_dir / f"{REV_MATCH_2}_plies.jsonl",
        expected_games=100,
        seed=seed + 11,
    )

    fwd_m1 = analyze_single_phase24_match(
        fwd_summary["matches"][FWD_MATCH_1],
        pgn_path=forward_dir / f"{FWD_MATCH_1}.pgn",
        jsonl_path=forward_dir / f"{FWD_MATCH_1}_plies.jsonl",
        expected_games=100,
        seed=seed + 12,
    )
    fwd_m2 = analyze_single_phase24_match(
        fwd_summary["matches"][FWD_MATCH_2],
        pgn_path=forward_dir / f"{FWD_MATCH_2}.pgn",
        jsonl_path=forward_dir / f"{FWD_MATCH_2}_plies.jsonl",
        expected_games=100,
        seed=seed + 13,
    )

    rev_paired_proc_vs_haar = compare_matched_opening_pairs(
        rev_m1["pair_records"],
        rev_m2["pair_records"],
        label_a="rev_procrustes_loop50m_to_dense58m",
        label_b="rev_haar3_loop50m_to_dense58m",
        seed=seed + 14,
    )
    fwd_paired_proc_vs_haar = compare_matched_opening_pairs(
        fwd_m1["pair_records"],
        fwd_m2["pair_records"],
        label_a="fwd_procrustes_dense58m_to_loop50m",
        label_b="fwd_haar3_dense58m_to_loop50m",
        seed=seed + 15,
    )

    fwd_proc_elo = float(fwd_m1["reported_stats"]["bt_elo_delta"]["elo"])
    fwd_haar_elo = float(fwd_m2["reported_stats"]["bt_elo_delta"]["elo"])
    fwd_spec_elo = float(fwd_proc_elo - fwd_haar_elo)

    rev_proc_elo = float(rev_m1["reported_stats"]["bt_elo_delta"]["elo"])
    rev_haar_elo = float(rev_m2["reported_stats"]["bt_elo_delta"]["elo"])
    rev_spec_elo = float(rev_proc_elo - rev_haar_elo)

    asymmetry_gap_elo = float(fwd_spec_elo - rev_spec_elo)

    # Bootstrap CI on the difference in specificity (Forward specificity - Reverse specificity)
    fwd_pair_diffs = np.asarray(
        [
            (
                0.5 * (p1["score_p1_as_white"] + p1["score_p1_as_black"])
                - 0.5 * (p2["score_p1_as_white"] + p2["score_p1_as_black"])
            )
            for p1, p2 in zip(fwd_m1["pair_records"], fwd_m2["pair_records"], strict=True)
        ],
        dtype=np.float64,
    )
    rev_pair_diffs = np.asarray(
        [
            (
                0.5 * (p1["score_p1_as_white"] + p1["score_p1_as_black"])
                - 0.5 * (p2["score_p1_as_white"] + p2["score_p1_as_black"])
            )
            for p1, p2 in zip(rev_m1["pair_records"], rev_m2["pair_records"], strict=True)
        ],
        dtype=np.float64,
    )
    asym_score_boot = bootstrap_diff_ci(
        fwd_pair_diffs,
        rev_pair_diffs,
        n_boot=2000,
        seed=seed + 16,
    )

    # Shared-FEN4 live move-override rates
    rev_override = compute_shared_fen4_move_agreement(
        [
            reverse_dir / f"{REV_MATCH_1}.pgn",
            reverse_dir / f"{REV_MATCH_2}.pgn",
        ],
        comparison_pairs=[
            ("rev_procrustes_vs_native_dense58m", LABEL_REV_PROC, LABEL_NATIVE_DENSE),
            ("rev_haar3_vs_native_dense58m", LABEL_REV_HAAR3, LABEL_NATIVE_DENSE),
            ("rev_procrustes_vs_rev_haar3", LABEL_REV_PROC, LABEL_REV_HAAR3),
        ],
    )
    fwd_override = compute_shared_fen4_move_agreement(
        [
            forward_dir / f"{FWD_MATCH_1}.pgn",
            forward_dir / f"{FWD_MATCH_2}.pgn",
        ],
        comparison_pairs=[
            ("fwd_procrustes_vs_native_loop50m", LABEL_FWD_PROC, LABEL_NATIVE_LOOP),
            ("fwd_haar3_vs_native_loop50m", LABEL_FWD_HAAR3, LABEL_NATIVE_LOOP),
            ("fwd_procrustes_vs_fwd_haar3", LABEL_FWD_PROC, LABEL_FWD_HAAR3),
        ],
    )

    return {
        "kernel_id": str(rev_summary.get("kernel_id", "")),
        "site": str(rev_summary.get("site", "")),
        "modal_spend_usd": float(rev_summary.get("modal_spend_usd", 0.0)),
        "reverse_fit": rev_summary.get("calibration_and_procrustes_fit", {}),
        "forward_fit": fwd_summary.get("calibration_and_procrustes_fit", {}),
        "forensic_totals_reverse_200g": _aggregate_forensic_totals([rev_m1, rev_m2]),
        "reverse_matches": {
            REV_MATCH_1: {k: v for k, v in rev_m1.items() if k != "pair_records"},
            REV_MATCH_2: {k: v for k, v in rev_m2.items() if k != "pair_records"},
        },
        "forward_reference_matches": {
            FWD_MATCH_1: {k: v for k, v in fwd_m1.items() if k != "pair_records"},
            FWD_MATCH_2: {k: v for k, v in fwd_m2.items() if k != "pair_records"},
        },
        "asymmetry_contrast": {
            "forward_procrustes_elo": fwd_proc_elo,
            "forward_haar3_elo": fwd_haar_elo,
            "forward_specificity_elo": fwd_spec_elo,
            "reverse_procrustes_elo": rev_proc_elo,
            "reverse_haar3_elo": rev_haar_elo,
            "reverse_specificity_elo": rev_spec_elo,
            "bidirectional_asymmetry_gap_elo": asymmetry_gap_elo,
            "forward_paired_proc_vs_haar": fwd_paired_proc_vs_haar,
            "reverse_paired_proc_vs_haar": rev_paired_proc_vs_haar,
            "specificity_score_rate_asymmetry_boot": asym_score_boot,
        },
        "shared_fen4_override_rates": {
            "reverse": rev_override,
            "forward": fwd_override,
        },
    }


# ---------------------------------------------------------------------------
# 4. Sustained Platonic Drip (r=2,4,6,8, a=0.20) vs Single-Shot Analysis
# ---------------------------------------------------------------------------


def analyze_sustained_drip_200g(
    drip_dir: Path,
    forward_dir: Path,
    *,
    seed: int = 20261237,
) -> dict[str, Any]:
    """Analyze the 200-game Sustained Platonic Drip suite and contrast with Single-Shot ZG-1A."""
    drip_summary = json.loads((drip_dir / "h2h_summary.json").read_text(encoding="utf-8"))
    fwd_summary = json.loads((forward_dir / "h2h_summary.json").read_text(encoding="utf-8"))

    m1 = analyze_single_phase24_match(
        drip_summary["matches"][DRIP_MATCH_1],
        pgn_path=drip_dir / f"{DRIP_MATCH_1}.pgn",
        jsonl_path=drip_dir / f"{DRIP_MATCH_1}_plies.jsonl",
        expected_games=100,
        seed=seed + 20,
    )
    m2 = analyze_single_phase24_match(
        drip_summary["matches"][DRIP_MATCH_2],
        pgn_path=drip_dir / f"{DRIP_MATCH_2}.pgn",
        jsonl_path=drip_dir / f"{DRIP_MATCH_2}_plies.jsonl",
        expected_games=100,
        seed=seed + 21,
    )
    fwd_ss = analyze_single_phase24_match(
        fwd_summary["matches"][FWD_MATCH_1],
        pgn_path=forward_dir / f"{FWD_MATCH_1}.pgn",
        jsonl_path=forward_dir / f"{FWD_MATCH_1}_plies.jsonl",
        expected_games=100,
        seed=seed + 22,
    )

    drip_vs_native_elo = float(m1["reported_stats"]["bt_elo_delta"]["elo"])
    drip_vs_ss_elo = float(m2["reported_stats"]["bt_elo_delta"]["elo"])
    ss_vs_native_elo = float(fwd_ss["reported_stats"]["bt_elo_delta"]["elo"])
    drop_vs_singleshot_elo = float(drip_vs_native_elo - ss_vs_native_elo)

    paired_drip_vs_fwd_ss_against_native = compare_matched_opening_pairs(
        m1["pair_records"],
        fwd_ss["pair_records"],
        label_a="sustained_drip_vs_native_loop50m",
        label_b="singleshot_zg1a_vs_native_loop50m",
        seed=seed + 23,
    )

    # Extract per-loop Procrustes fit trajectory (r=2,4,6,8 -> k_rem=6,4,2,0)
    fit_maps = drip_summary.get("calibration_and_procrustes_fit", {}).get("procrustes_maps", {})
    loop_trajectory: list[dict[str, Any]] = []
    for key in ("r2", "r4", "r6", "r8"):
        if key in fit_maps:
            entry = fit_maps[key]
            loop_trajectory.append(
                {
                    "loop_key": key,
                    "r_graft": int(entry["r_graft"]),
                    "k_rem": int(entry["k_rem"]),
                    "scale": float(entry["scale"]),
                    "fit_r2": float(entry["fit_r2"]),
                    "fit_cosine": float(entry["fit_cosine"]),
                    "orthogonality_error": float(entry["audit"]["orthogonality_error"]),
                }
            )

    override = compute_shared_fen4_move_agreement(
        [
            drip_dir / f"{DRIP_MATCH_1}.pgn",
            drip_dir / f"{DRIP_MATCH_2}.pgn",
        ],
        comparison_pairs=[
            ("sustained_drip_vs_native_loop50m", LABEL_DRIP, LABEL_NATIVE_LOOP),
            ("singleshot_zg1a_vs_native_loop50m", LABEL_SINGLESHOT, LABEL_NATIVE_LOOP),
            ("sustained_drip_vs_singleshot_zg1a", LABEL_DRIP, LABEL_SINGLESHOT),
        ],
    )

    return {
        "kernel_id": str(drip_summary.get("kernel_id", "")),
        "site": str(drip_summary.get("site", "")),
        "modal_spend_usd": float(drip_summary.get("modal_spend_usd", 0.0)),
        "drip_loops": list(drip_summary.get("drip_loops", [])),
        "drip_alpha": float(drip_summary.get("drip_alpha", 0.0)),
        "singleshot_r": int(drip_summary.get("singleshot_r", 4)),
        "singleshot_alpha": float(drip_summary.get("singleshot_alpha", 0.6)),
        "forensic_totals_drip_200g": _aggregate_forensic_totals([m1, m2]),
        "matches": {
            DRIP_MATCH_1: {k: v for k, v in m1.items() if k != "pair_records"},
            DRIP_MATCH_2: {k: v for k, v in m2.items() if k != "pair_records"},
        },
        "drip_vs_singleshot_contrast": {
            "drip_vs_native_elo": drip_vs_native_elo,
            "drip_vs_singleshot_direct_elo": drip_vs_ss_elo,
            "forward_singleshot_vs_native_elo": ss_vs_native_elo,
            "elo_drop_drip_minus_singleshot_vs_native": drop_vs_singleshot_elo,
            "paired_vs_native_comparison": paired_drip_vs_fwd_ss_against_native,
            "k_rem_loop_trajectory": loop_trajectory,
            "r8_has_k_rem_zero": bool(
                any(x["r_graft"] == 8 and x["k_rem"] == 0 for x in loop_trajectory)
            ),
        },
        "shared_fen4_override_rates": override,
    }


# ---------------------------------------------------------------------------
# 5. Cumulative Strict-FIDE Ledger Verification & Compact Summary
# ---------------------------------------------------------------------------


def build_strict_fide_ledger_verification_interp37(
    *,
    safety_cb_forensic: Mapping[str, Any],
    reverse_forensic: Mapping[str, Any],
    drip_forensic: Mapping[str, Any],
    prior_games: int = PRIOR_STRICT_FIDE_GAMES,
    prior_violations: int = PRIOR_STRICT_FIDE_VIOLATIONS,
) -> dict[str, Any]:
    """Verify cumulative strict-FIDE ledger: 6,962 prior + 600 Phase 24 = 7,562 games, 0 violations."""
    suites = [safety_cb_forensic, reverse_forensic, drip_forensic]
    new_safety = int(safety_cb_forensic["total_pgn_games_replayed"])
    new_reverse = int(reverse_forensic["total_pgn_games_replayed"])
    new_drip = int(drip_forensic["total_pgn_games_replayed"])
    new_total = new_safety + new_reverse + new_drip

    new_violations = sum(
        int(s["illegal_moves"])
        + int(s["forced_twofold_draws"])
        + int(s["forced_hm99_draws"])
        + int(s["result_mismatches"])
        for s in suites
    )
    cumulative_games = int(prior_games) + new_total
    cumulative_violations = int(prior_violations) + new_violations
    all_passed = all(bool(s["passed"]) for s in suites)

    return {
        "prior_verified_games": int(prior_games),
        "prior_violations": int(prior_violations),
        "new_safety_cb_games": new_safety,
        "new_reverse_platos_key_games": new_reverse,
        "new_sustained_drip_games": new_drip,
        "new_phase24_total_games": new_total,
        "new_violations": new_violations,
        "cumulative_strict_fide_games": cumulative_games,
        "cumulative_violations": cumulative_violations,
        "all_suites_forensic_passed": all_passed,
        "passed": bool(
            cumulative_games == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES
            and new_total == EXPECTED_NEW_PHASE24_GAMES
            and cumulative_violations == 0
            and all_passed
        ),
    }


def _match_headline(match_entry: Mapping[str, Any]) -> dict[str, Any]:
    """Compact headline metrics for a single match."""
    st = match_entry["reported_stats"]
    bt = st["bt_elo_delta"]
    perm = st["opening_pair_permutation"]
    sprt = st["pentanomial_sprt_0_50"]
    pt = match_entry["ply_telemetry"]
    return {
        "games": int(st["total_games"]),
        "score": float(st["score_p1"]),
        "wdl": f"{st['wins_p1']}-{st['draws']}-{st['losses_p1']}",
        "pentanomial": dict(st["pentanomial"]),
        "elo": float(bt["elo"]),
        "elo_ci95": [float(bt["ci_low"]), float(bt["ci_high"])],
        "p_one_sided_perm": float(perm["p_one_sided"]),
        "p_two_sided_perm": float(perm["p_two_sided"]),
        "sprt_llr_0_50": float(sprt["llr"]),
        "sprt_decision": str(sprt["decision"]),
        "a_mean_nodes_per_move": float(pt["arm_a_mean_nodes_per_move"]),
        "b_mean_nodes_per_move": float(pt["arm_b_mean_nodes_per_move"]),
        "a_trigger_rate": float(pt["arm_a_trigger_rate"]),
        "b_trigger_rate": float(pt["arm_b_trigger_rate"]),
        "terminations": dict(match_entry["terminations"]),
        "forensic_passed": bool(match_entry["forensic_replay"]["passed"]),
        "pgn_jsonl_aligned": bool(pt["pgn_alignment"]["passed"]),
    }


def build_compact_interp37_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, self-contained summary JSON for INTERP #37."""
    scb = report["safety_cb_200g"]
    rev = report["reverse_asymmetry_200g"]
    drip = report["sustained_drip_200g"]
    sf = report["sf_cb_trigger_audit"]
    ledger = report["strict_fide_ledger"]

    return {
        "analysis": "INTERP #37",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "strict_fide_ledger": dict(ledger),
        "safety_cb_200g": {
            "match1_platonic_cb_vs_entropy_cb": _match_headline(scb["matches"][SAFETY_CB_MATCH_1]),
            "match2_platonic_cb_vs_uniform_mcts8": _match_headline(
                scb["matches"][SAFETY_CB_MATCH_2]
            ),
            "efficiency_audit": scb["efficiency_audit"],
            "sf_trigger_audit_headline": {
                "engine_name": sf["engine_name"],
                "depth": sf["depth"],
                "cohorts": {
                    cname: {
                        "triggered_mean_gap_cp": cdata["triggered"]["tactical_gap_cp"]["mean"],
                        "nontriggered_mean_gap_cp": cdata["nontriggered"]["tactical_gap_cp"][
                            "mean"
                        ],
                        "gap_diff_cp": cdata["selectivity_triggered_minus_nontriggered"][
                            "tactical_gap_cp"
                        ]["diff_a_minus_b"],
                        "gap_p_two_sided": cdata["selectivity_triggered_minus_nontriggered"][
                            "tactical_gap_cp"
                        ]["p_two_sided"],
                        "triggered_forcing_150_rate": cdata["triggered"][
                            "forcing_only_move_rate_150cp"
                        ],
                        "nontriggered_forcing_150_rate": cdata["nontriggered"][
                            "forcing_only_move_rate_150cp"
                        ],
                        "triggered_mean_cpl": cdata["triggered"]["cpl"]["mean"],
                        "nontriggered_mean_cpl": cdata["nontriggered"]["cpl"]["mean"],
                    }
                    for cname, cdata in sf["cohorts"].items()
                },
                "platonic_vs_entropy_triggered": sf["platonic_vs_entropy_triggered_comparison"],
            },
        },
        "reverse_asymmetry_200g": {
            "match1_rev_procrustes_vs_native": _match_headline(rev["reverse_matches"][REV_MATCH_1]),
            "match2_rev_haar3_vs_native": _match_headline(rev["reverse_matches"][REV_MATCH_2]),
            "asymmetry_contrast": {
                "forward_procrustes_elo": rev["asymmetry_contrast"]["forward_procrustes_elo"],
                "forward_haar3_elo": rev["asymmetry_contrast"]["forward_haar3_elo"],
                "forward_specificity_elo": rev["asymmetry_contrast"]["forward_specificity_elo"],
                "reverse_procrustes_elo": rev["asymmetry_contrast"]["reverse_procrustes_elo"],
                "reverse_haar3_elo": rev["asymmetry_contrast"]["reverse_haar3_elo"],
                "reverse_specificity_elo": rev["asymmetry_contrast"]["reverse_specificity_elo"],
                "bidirectional_asymmetry_gap_elo": rev["asymmetry_contrast"][
                    "bidirectional_asymmetry_gap_elo"
                ],
                "reverse_paired_p_two_sided": rev["asymmetry_contrast"][
                    "reverse_paired_proc_vs_haar"
                ]["p_two_sided"],
            },
            "shared_fen4_override_rates": {
                "reverse": rev["shared_fen4_override_rates"]["reverse"]["comparisons"],
                "forward": rev["shared_fen4_override_rates"]["forward"]["comparisons"],
            },
        },
        "sustained_drip_200g": {
            "match1_drip_vs_native": _match_headline(drip["matches"][DRIP_MATCH_1]),
            "match2_drip_vs_singleshot": _match_headline(drip["matches"][DRIP_MATCH_2]),
            "drip_vs_singleshot_contrast": {
                "drip_vs_native_elo": drip["drip_vs_singleshot_contrast"]["drip_vs_native_elo"],
                "drip_vs_singleshot_direct_elo": drip["drip_vs_singleshot_contrast"][
                    "drip_vs_singleshot_direct_elo"
                ],
                "forward_singleshot_vs_native_elo": drip["drip_vs_singleshot_contrast"][
                    "forward_singleshot_vs_native_elo"
                ],
                "elo_drop_drip_minus_singleshot_vs_native": drip["drip_vs_singleshot_contrast"][
                    "elo_drop_drip_minus_singleshot_vs_native"
                ],
                "r8_has_k_rem_zero": drip["drip_vs_singleshot_contrast"]["r8_has_k_rem_zero"],
                "k_rem_loop_trajectory": drip["drip_vs_singleshot_contrast"][
                    "k_rem_loop_trajectory"
                ],
            },
            "shared_fen4_override_rates": drip["shared_fen4_override_rates"]["comparisons"],
        },
    }
