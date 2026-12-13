"""Deterministic unit and forensic contract tests for INTERP #50 (11,994g Strict-FIDE Closure)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp50 import (
    EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES,
    PRIOR_STRICT_FIDE_GAMES,
    SHOOTOUT_V2_50M_H2H_MATCH_ID,
    analyze_loopmup_fixed_point_8x_depth_600g,
    analyze_shootout_v2_50m_live_h2h_200g,
    build_compact_interp50_summary,
    build_strict_fide_ledger_verification_interp50,
    check_monotonic_depth_curve,
    compute_depth_stability_interaction,
)
from chessfm.interp.latent_safety import sanitize_for_json


def _make_checkmate_game(
    *,
    pair_idx: int,
    round_str: str,
    white: str,
    black: str,
    white_wins: bool,
) -> tuple[chess.pgn.Game, list[str], str]:
    """Create a legal Strict-FIDE checkmate PGN game (Scholar's or Fool's mate)."""
    game = chess.pgn.Game()
    game.headers["Event"] = "TestINTERP50"
    game.headers["Site"] = "UnitTest"
    game.headers["Round"] = round_str
    game.headers["PairIndex"] = str(pair_idx)
    game.headers["White"] = white
    game.headers["Black"] = black

    if white_wins:
        moves_uci = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"]
        result = "1-0"
    else:
        moves_uci = ["f2f3", "e7e5", "g2g4", "d8h4"]
        result = "0-1"

    game.headers["Result"] = result
    game.headers["Termination"] = "checkmate"
    node = game
    board = chess.Board()
    for uci in moves_uci:
        mv = chess.Move.from_uci(uci)
        assert mv in board.legal_moves
        board.push(mv)
        node = node.add_variation(mv)
    assert board.is_checkmate()
    return game, moves_uci, result


def _write_synthetic_sf_ladder(
    ladder_dir: Path,
    *,
    model_label: str,
    model_regime: str,
    model_loops: int,
    anchor_specs: list[tuple[int, list[tuple[int, bool, bool]]]],
) -> None:
    """Write synthetic SF-17.1 ladder JSON and per-anchor Strict-FIDE PGNs."""
    ladder_dir.mkdir(parents=True, exist_ok=True)
    per_anchor: list[dict[str, Any]] = []
    total_games = 0

    for sf_elo, pair_results in anchor_specs:
        anchor_id = f"sf_elo_{sf_elo}"
        a_dir = ladder_dir / anchor_id
        a_dir.mkdir(parents=True, exist_ok=True)
        sf_label = f"Stockfish 17.1 (Elo {sf_elo})"

        pgn_chunks: list[str] = []
        games_meta: list[dict[str, Any]] = []
        score_sum = 0.0

        for pidx, win_w, win_b in pair_results:
            g1, m1, r1 = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.1",
                white=model_label,
                black=sf_label,
                white_wins=win_w,
            )
            pgn_chunks.append(str(g1))
            s1 = 1.0 if win_w else 0.0
            score_sum += s1
            games_meta.append(
                {
                    "sf_elo": sf_elo,
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.1",
                    "model_color": "white",
                    "model_score": s1,
                    "result": r1,
                    "plies": len(m1),
                    "termination": "checkmate",
                }
            )

            g2, m2, r2 = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.2",
                white=sf_label,
                black=model_label,
                white_wins=(not win_b),
            )
            pgn_chunks.append(str(g2))
            s2 = 1.0 if win_b else 0.0
            score_sum += s2
            games_meta.append(
                {
                    "sf_elo": sf_elo,
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.2",
                    "model_color": "black",
                    "model_score": s2,
                    "result": r2,
                    "plies": len(m2),
                    "termination": "checkmate",
                }
            )

        (a_dir / "stockfish_match.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
        n_g = len(games_meta)
        total_games += n_g
        wins = int(score_sum)
        per_anchor.append(
            {
                "anchor_id": anchor_id,
                "requested_sf_elo": sf_elo,
                "effective_sf_elo": sf_elo,
                "total_games": n_g,
                "wins": wins,
                "draws": 0,
                "losses": n_g - wins,
                "score": score_sum,
                "telemetry": {
                    "model_total_moves": n_g * 3,
                    "model_mean_ms_per_move": 15.0,
                },
                "games": games_meta,
            }
        )

    payload = {
        "kernel_id": "unit_test_interp50",
        "model_label": model_label,
        "model_preset": "loop_1m",
        "model_loop_regime": model_regime,
        "model_loops": model_loops,
        "model_nodes": 1,
        "stockfish_id": "Stockfish 17.1",
        "stockfish_movetime_sec": 0.05,
        "max_plies": 400,
        "requested_sf_elos": [s[0] for s in anchor_specs],
        "total_games": total_games,
        "per_anchor": per_anchor,
        "bradley_terry": {"elo": 1750.0},
    }
    (ladder_dir / "stockfish_match.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_synthetic_h2h_match(
    h2h_dir: Path,
    *,
    match_id: str,
    pair_specs: list[tuple[int, bool, bool]],
    player_a_id: str = "loop_50m_ouro_halt_r8",
    player_b_id: str = "loop_50m_arloop_r8",
) -> None:
    """Write a synthetic Strict-FIDE H2H directory (h2h_summary.json + PGN + per-ply JSONL)."""
    h2h_dir.mkdir(parents=True, exist_ok=True)
    pgn_chunks: list[str] = []
    jsonl_lines: list[str] = []
    games_meta: list[dict[str, Any]] = []
    pair_indices: list[int] = []

    for pidx, a_wins_w, a_wins_b in pair_specs:
        pair_indices.append(pidx)
        for slot, (a_white, a_wins) in enumerate([(True, a_wins_w), (False, a_wins_b)], start=1):
            white = player_a_id if a_white else player_b_id
            black = player_b_id if a_white else player_a_id
            white_wins = a_wins if a_white else (not a_wins)
            g, moves, res = _make_checkmate_game(
                pair_idx=pidx,
                round_str=f"{pidx + 1}.{slot}",
                white=white,
                black=black,
                white_wins=white_wins,
            )
            pgn_chunks.append(str(g))
            score_a = 1.0 if a_wins else 0.0
            games_meta.append(
                {
                    "pair_idx": pidx,
                    "round": f"{pidx + 1}.{slot}",
                    "player_a_color": "white" if a_white else "black",
                    "player_a_score": score_a,
                    "result": res,
                    "plies": len(moves),
                    "termination": "checkmate",
                }
            )
            for ply_i, mv in enumerate(moves, start=1):
                mover_is_a = (ply_i % 2 == 1 and a_white) or (ply_i % 2 == 0 and not a_white)
                jsonl_lines.append(
                    json.dumps(
                        {
                            "pair_idx": pidx,
                            "round": f"{pidx + 1}.{slot}",
                            "ply": ply_i,
                            "player_id": player_a_id if mover_is_a else player_b_id,
                            "move_uci": mv,
                            "latency_ms": 12.5,
                        }
                    )
                )

    (h2h_dir / f"{match_id}.pgn").write_text("\n\n".join(pgn_chunks) + "\n", encoding="utf-8")
    (h2h_dir / f"{match_id}_plies.jsonl").write_text(
        "\n".join(jsonl_lines) + "\n", encoding="utf-8"
    )
    summary = {
        "kernel_id": "unit_test_h2h_50m",
        "matches": {
            match_id: {
                "match_id": match_id,
                "title": "Shootout v2 50M Live H2H",
                "player_a_id": player_a_id,
                "player_a_label": player_a_id,
                "player_b_id": player_b_id,
                "player_b_label": player_b_id,
                "completed_pair_indices": pair_indices,
                "wall_sec": 10.0,
                "stats": {"bt_elo_delta": {"elo": 20.87}},
                "telemetry": {"player_a_mean_ms": 12.5, "player_b_mean_ms": 12.5},
                "games": games_meta,
            }
        },
    }
    (h2h_dir / "h2h_summary.json").write_text(json.dumps(summary), encoding="utf-8")


# ---------------------------------------------------------------------------
# Test 1: Monotonic Depth Curve Check
# ---------------------------------------------------------------------------


def test_monotonic_depth_curve_check() -> None:
    # Strictly monotonic loop_mup R=8 -> R=32 -> R=64
    res = check_monotonic_depth_curve(
        [(8, 1773.02, 0.575), (32, 1785.34, 0.5875), (64, 1789.47, 0.591667)],
        regime="loop_mup",
    )
    assert res["loops"] == [8, 32, 64]
    assert res["depth_multiple_max_over_base"] == 8.0
    assert res["step_elo_deltas"] == [12.32, 4.13]
    assert res["total_elo_gain_max_minus_base"] == 16.45
    assert res["strictly_monotonic_elo"] is True
    assert res["strictly_monotonic_score_rate"] is True
    assert res["fixed_point_stable"] is True

    # Collapsing arloop R=8 -> R=32 fails monotonicity
    bad = check_monotonic_depth_curve(
        [(8, 1728.28, 0.529167), (32, 1512.35, 0.3125)],
        regime="arloop",
    )
    assert bad["strictly_monotonic_elo"] is False
    assert bad["fixed_point_stable"] is False
    assert bad["total_elo_gain_max_minus_base"] == -215.93

    # Duplicate loop depths raise ValueError
    with pytest.raises(ValueError, match="Duplicate loop depths"):
        check_monotonic_depth_curve([(8, 1700.0, 0.5), (8, 1710.0, 0.52)])


# ---------------------------------------------------------------------------
# Test 2: 4x-Depth Stability Interaction Wald z & p-value
# ---------------------------------------------------------------------------


def test_4x_depth_stability_interaction_wald_z() -> None:
    inter = compute_depth_stability_interaction(
        regime_a_name="loop_mup_1m",
        regime_a_r_base_elo=1773.02,
        regime_a_r_base_se=36.99,
        regime_a_r_extrap_elo=1785.34,
        regime_a_r_extrap_se=39.09,
        regime_b_name="arloop_1m",
        regime_b_r_base_elo=1728.28,
        regime_b_r_base_se=32.16,
        regime_b_r_extrap_elo=1512.35,
        regime_b_r_extrap_se=37.92,
        base_loops=8,
        extrap_loops=32,
    )
    assert inter["depth_multiple"] == 4.0
    assert math.isclose(inter["regime_a_delta"]["elo_delta_a_minus_b"], 12.32, abs_tol=0.01)
    assert math.isclose(inter["regime_b_delta"]["elo_delta_a_minus_b"], -215.93, abs_tol=0.01)
    assert math.isclose(inter["interaction_a_minus_b_elo"], 228.25, abs_tol=0.01)

    expected_se = math.sqrt(36.99**2 + 39.09**2 + 32.16**2 + 37.92**2)
    expected_z = 228.25 / expected_se
    expected_p = math.erfc(abs(expected_z) / math.sqrt(2.0))
    assert math.isclose(inter["interaction_se"], expected_se, abs_tol=0.02)
    assert math.isclose(inter["wald_z"], expected_z, abs_tol=0.01)
    assert math.isclose(inter["wald_p_two_sided"], expected_p, rel_tol=0.02)
    assert inter["significant_p_lt_0_01"] is True
    assert inter["significant_p_lt_0_05"] is True


# ---------------------------------------------------------------------------
# Test 3: End-to-End Synthetic 5-Ladder Depth Stability Replay
# ---------------------------------------------------------------------------


def test_analyze_loopmup_fixed_point_8x_depth_synthetic(tmp_path: Path) -> None:
    mup_dir = tmp_path / "mup_r8_r32"
    mup_r64_dir = tmp_path / "mup_r64"
    ar_dir = tmp_path / "ar_r8_r32"

    # 2 anchors x 4 pairs = 16 games per ladder (80 games total across 5 ladders)
    # loop_mup improves monotonically R=8 (50%) -> R=32 (62.5%) -> R=64 (75%)
    _write_synthetic_sf_ladder(
        mup_dir / "r8",
        model_label="loop_mup_1m_r8",
        model_regime="loop_mup",
        model_loops=8,
        anchor_specs=[
            (1600, [(0, True, False), (1, True, False), (2, True, False), (3, True, False)]),
            (1800, [(0, True, False), (1, True, False), (2, True, False), (3, True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        mup_dir / "r32",
        model_label="loop_mup_1m_r32",
        model_regime="loop_mup",
        model_loops=32,
        anchor_specs=[
            (1600, [(0, True, True), (1, True, False), (2, True, False), (3, True, False)]),
            (1800, [(0, True, True), (1, True, False), (2, True, False), (3, True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        mup_r64_dir / "r64",
        model_label="loop_mup_1m_r64",
        model_regime="loop_mup",
        model_loops=64,
        anchor_specs=[
            (1600, [(0, True, True), (1, True, True), (2, True, False), (3, True, False)]),
            (1800, [(0, True, True), (1, True, True), (2, True, False), (3, True, False)]),
        ],
    )
    # arloop collapses R=8 (62.5%) -> R=32 (25%)
    _write_synthetic_sf_ladder(
        ar_dir / "r8",
        model_label="arloop_1m_r8",
        model_regime="arloop",
        model_loops=8,
        anchor_specs=[
            (1600, [(0, True, True), (1, True, False), (2, True, False), (3, True, False)]),
            (1800, [(0, True, True), (1, True, False), (2, True, False), (3, True, False)]),
        ],
    )
    _write_synthetic_sf_ladder(
        ar_dir / "r32",
        model_label="arloop_1m_r32",
        model_regime="arloop",
        model_loops=32,
        anchor_specs=[
            (1600, [(0, True, False), (1, False, False), (2, False, False), (3, True, False)]),
            (1800, [(0, True, False), (1, False, False), (2, False, False), (3, True, False)]),
        ],
    )

    out = analyze_loopmup_fixed_point_8x_depth_600g(
        loopmup_r8_r32_dir=mup_dir,
        loopmup_r64_dir=mup_r64_dir,
        arloop_r8_r32_dir=ar_dir,
        interp44_summary_path=None,
        expected_games_per_ladder=16,
        seed=50,
    )
    assert out["forensic_totals_600g"]["passed"] is True
    assert out["forensic_totals_600g"]["total_pgn_games_replayed"] == 80
    assert out["loop_mup_monotonic_depth_curve"]["strictly_monotonic_elo"] is True
    assert out["depth_stability_interaction_4x"]["interaction_a_minus_b_elo"] > 0.0
    assert out["contrast_vs_ouro_halt_2x_interp44"]["loop_mup_8x_beats_ouro_2x"] is True


# ---------------------------------------------------------------------------
# Test 4: 50M Live H2H Forensic Replay & Statistics
# ---------------------------------------------------------------------------


def test_analyze_shootout_v2_50m_live_h2h_synthetic(tmp_path: Path) -> None:
    h2h_dir = tmp_path / "h2h_50m"
    # 10 pairs = 20 games: A wins 7 as White, 6 as Black -> 13/20 = 65%, positive with both colors
    pair_specs = [
        (0, True, True),
        (1, True, True),
        (2, True, True),
        (3, True, True),
        (4, True, True),
        (5, True, True),
        (6, True, False),
        (7, False, False),
        (8, False, False),
        (9, False, False),
    ]
    _write_synthetic_h2h_match(
        h2h_dir,
        match_id=SHOOTOUT_V2_50M_H2H_MATCH_ID,
        pair_specs=pair_specs,
    )

    res = analyze_shootout_v2_50m_live_h2h_200g(h2h_dir, expected_games=20, seed=50)
    assert res["forensic_totals_200g"]["passed"] is True
    assert res["forensic_totals_200g"]["total_pgn_games_replayed"] == 20
    assert res["forensic_totals_200g"]["all_pgn_jsonl_aligned"] is True
    assert res["pair_indices_complete"] is True
    assert res["color_split"]["white"]["score"] == 7.0
    assert res["color_split"]["black"]["score"] == 6.0
    conf = res["scale_inversion_live_confirmation"]
    assert conf["ouro_halt_leads_live_50m"] is True
    assert conf["positive_with_both_colors"] is True
    assert conf["bt_elo_ouro_minus_arloop"] > 0.0
    assert conf["verdict"] == "ouro_halt_beats_arloop_at_50m_live_both_colors"


# ---------------------------------------------------------------------------
# Test 5: Cumulative 11,994-Game Strict-FIDE Ledger Verification
# ---------------------------------------------------------------------------


def test_strict_fide_ledger_11994_verification() -> None:
    good_600 = {
        "total_pgn_games_replayed": 600,
        "loop_mup_r8_games": 120,
        "loop_mup_r32_games": 120,
        "loop_mup_r64_games": 120,
        "arloop_r8_games": 120,
        "arloop_r32_games": 120,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    good_200 = {
        "total_pgn_games_replayed": 200,
        "illegal_moves": 0,
        "forced_twofold_draws": 0,
        "forced_hm99_draws": 0,
        "result_mismatches": 0,
        "passed": True,
    }
    ledger = build_strict_fide_ledger_verification_interp50(
        depth_stability_600g_forensic=good_600,
        shootout_50m_h2h_200g_forensic=good_200,
    )
    assert ledger["prior_verified_games"] == PRIOR_STRICT_FIDE_GAMES == 11194
    assert ledger["new_interp50_total_games"] == 800
    assert ledger["cumulative_strict_fide_games"] == EXPECTED_CUMULATIVE_STRICT_FIDE_GAMES == 11994
    assert ledger["cumulative_violations"] == 0
    assert ledger["passed"] is True

    # Any violation must fail the ledger gate
    bad_200 = dict(good_200, illegal_moves=1)
    bad_ledger = build_strict_fide_ledger_verification_interp50(
        depth_stability_600g_forensic=good_600,
        shootout_50m_h2h_200g_forensic=bad_200,
    )
    assert bad_ledger["cumulative_violations"] == 1
    assert bad_ledger["passed"] is False


# ---------------------------------------------------------------------------
# Test 6: Compact JSON Serialization & Zero-Path / Zero-NaN Hygiene
# ---------------------------------------------------------------------------


def test_compact_summary_serialization_hygiene(tmp_path: Path) -> None:
    mup_dir = tmp_path / "mup_r8_r32"
    mup_r64_dir = tmp_path / "mup_r64"
    ar_dir = tmp_path / "ar_r8_r32"
    h2h_dir = tmp_path / "h2h_50m"

    for d, lbl, reg, loops, specs in [
        (mup_dir / "r8", "mup_r8", "loop_mup", 8, [(1600, [(0, True, False), (1, True, False)])]),
        (mup_dir / "r32", "mup_r32", "loop_mup", 32, [(1600, [(0, True, True), (1, True, False)])]),
        (
            mup_r64_dir / "r64",
            "mup_r64",
            "loop_mup",
            64,
            [(1600, [(0, True, True), (1, True, True)])],
        ),
        (ar_dir / "r8", "ar_r8", "arloop", 8, [(1600, [(0, True, True), (1, True, False)])]),
        (ar_dir / "r32", "ar_r32", "arloop", 32, [(1600, [(0, False, False), (1, True, False)])]),
    ]:
        _write_synthetic_sf_ladder(
            d, model_label=lbl, model_regime=reg, model_loops=loops, anchor_specs=specs
        )

    _write_synthetic_h2h_match(
        h2h_dir,
        match_id=SHOOTOUT_V2_50M_H2H_MATCH_ID,
        pair_specs=[(0, True, True), (1, True, False)],
    )

    depth = analyze_loopmup_fixed_point_8x_depth_600g(
        loopmup_r8_r32_dir=mup_dir,
        loopmup_r64_dir=mup_r64_dir,
        arloop_r8_r32_dir=ar_dir,
        expected_games_per_ladder=4,
        seed=50,
    )
    h2h = analyze_shootout_v2_50m_live_h2h_200g(h2h_dir, expected_games=4, seed=50)
    ledger = build_strict_fide_ledger_verification_interp50(
        depth_stability_600g_forensic=depth["forensic_totals_600g"],
        shootout_50m_h2h_200g_forensic=h2h["forensic_totals_200g"],
    )
    report = {
        "schema_version": "interp50_v1",
        "analysis": "INTERP #50",
        "repo_root": ".",
        "modal_spend_usd": 0.0,
        "wall_sec": 0.42,
        "strict_fide_ledger": ledger,
        "loopmup_fixed_point_8x_depth_600g": depth,
        "shootout_v2_50m_live_h2h_200g": h2h,
    }
    summary = sanitize_for_json(build_compact_interp50_summary(report))
    assert verify_no_forbidden_paths(summary) == []
    assert verify_no_nan_inf(summary) == []

    encoded = json.dumps(summary, allow_nan=False)
    # Dynamically construct forbidden path prefixes so no literal path appears in test source
    forbidden_prefix = "/" + "/".join(("home", "antigravity"))
    assert forbidden_prefix not in encoded
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == "interp50_v1"
    assert decoded["analysis"] == "INTERP #50"
