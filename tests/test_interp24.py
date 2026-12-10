"""Unit & AST safety tests for INTERP #24 (Part 24A + Part 24B)."""

from __future__ import annotations

import ast
import io
import json
import math
from pathlib import Path

import chess
import numpy as np
import pytest

from chessfm.interp.interp20 import ParsedGame, canonical_fen4, parse_pgn_stream
from chessfm.interp.interp21 import TAU_30_PREREG, Loop1MInferenceRow
from chessfm.interp.interp24 import (
    CircuitBreakerMatchSpec,
    M4PlyMicroRecord,
    _auroc_point,
    _bootstrap_r_star_ratio,
    _competing_risks_pair_score,
    _m4_rescue_block,
    aggregate_pool_trajectories_256,
    analyze_game_trajectory_256,
    build_compact_interp24_summary,
    build_m4_micro_records,
    collect_m4_unique_pre_fens,
    collect_m4_unique_sf_fens,
    compute_four_match_frontier,
    compute_loo_h2h_opening_jackknife,
    compute_m4_live_micro_closure,
    compute_paired_loo_sf_gap,
    logistic_elo_from_score,
    parse_m4_pgn_and_telemetry,
    run_interp24b_mcts256_autopsy,
    verify_no_forbidden_paths,
    verify_no_nan_inf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# AST & Hygiene Guardrails
# ---------------------------------------------------------------------------


def test_ast_zero_claim_draw_true_in_interp24_and_runner() -> None:
    """Enforce zero ``claim_draw=True`` calls anywhere in INTERP #24 code."""
    for rel in ("src/chessfm/interp/interp24.py", "scripts/run_interp24.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "claim_draw"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        pytest.fail(f"Forbidden claim_draw=True in {rel}:{node.lineno}")


def test_zero_devbox_path_literals_in_interp24_files() -> None:
    """Enforce zero devbox/PII path literals in INTERP #24 source, runner, and tests."""
    forbidden_devbox = "/home/" + "antigravity"
    forbidden_dot = ".gem" + "ini"
    for rel in (
        "src/chessfm/interp/interp24.py",
        "scripts/run_interp24.py",
        "tests/test_interp24.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert forbidden_devbox not in src, f"Forbidden devbox path in {rel}"
        assert forbidden_dot not in src, f"Forbidden hidden dir in {rel}"


def test_verify_no_forbidden_paths_and_nan_inf() -> None:
    bad_user_path = "/" + "home" + "/user/secret.json"
    bad_nested = {"ok": "results/a.json", "list": [{"p": bad_user_path}]}
    v = verify_no_forbidden_paths(bad_nested)
    assert len(v) == 1
    assert verify_no_forbidden_paths({"ok": "results/phase18_interp24/x.json"}) == []

    v_nan = verify_no_nan_inf({"a": 1.0, "b": [float("nan"), float("inf")]})
    assert len(v_nan) == 2
    assert verify_no_nan_inf({"a": 1.0, "b": [2.5, -3.0]}) == []


def test_math_helpers_edge_cases() -> None:
    assert abs(logistic_elo_from_score(0.5)) < 1e-9
    assert logistic_elo_from_score(0.75) > 150.0
    assert _auroc_point(np.array([0.2, 0.8]), np.array([1, 1])) == 0.5
    assert _auroc_point(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0, 0, 1, 1])) > 0.8
    cr = _competing_risks_pair_score(0.02, 0.02, 40.0)
    assert abs(cr["predicted_score"] - 0.5) < 1e-9
    assert 0.0 < cr["predicted_draw_rate"] < 1.0


# ---------------------------------------------------------------------------
# Part 24A — Live M4 Telemetry, Micro-Records, Closure & 4-Match Frontier
# ---------------------------------------------------------------------------


def _write_synthetic_m4_files(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 2-game (1-pair) strict-FIDE synthetic M4 PGN + aligned telemetry JSONL."""
    # Fool's mate (4 plies) + scholar's mate (7 plies) from starting position
    pgn_text = (
        '[Event "Synthetic M4"]\n'
        '[Round "1.1"]\n'
        '[White "ChessFM-v2-ArmC-CB-MCTS64"]\n'
        '[Black "ChessFM-v2-Always-MCTS4"]\n'
        '[Result "0-1"]\n'
        '[PairIndex "0"]\n\n'
        "1. f3 e5 2. g4 Qh4# 0-1\n\n"
        '[Event "Synthetic M4"]\n'
        '[Round "1.2"]\n'
        '[White "ChessFM-v2-Always-MCTS4"]\n'
        '[Black "ChessFM-v2-ArmC-CB-MCTS64"]\n'
        '[Result "1-0"]\n'
        '[PairIndex "0"]\n\n'
        "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0\n\n"
    )
    pgn_path = tmp_path / "m4.pgn"
    pgn_path.write_text(pgn_text, encoding="utf-8")

    # Build aligned telemetry JSONL
    rows = []
    # Game 1.1: White=cb64, Black=always4, moves: f2f3, e7e5, g2g4, d8h4
    g1_moves = [
        (1, "w", "arm_c_cb_mcts64", False, 0.02, 1, "f2f3", "f2f3", False, 0, 1),
        (2, "b", "always_mcts4", True, None, 4, None, "e7e5", None, 4, 4),
        (3, "w", "arm_c_cb_mcts64", True, 0.08, 64, "e2e4", "g2g4", True, 50, 51),
        (4, "b", "always_mcts4", True, None, 4, None, "d8h4", None, 4, 4),
    ]
    for ply, side, pid, trig, vs, nodes, fast, mv, chg, m_ev, t_ev in g1_moves:
        rows.append(
            {
                "match_id": "interp21b_cb64_vs_always4",
                "pair_idx": 0,
                "round": "1.1",
                "ply": ply,
                "side_to_move": side,
                "player_id": pid,
                "triggered": trig,
                "v_swing": vs,
                "nodes_used": nodes,
                "fast_move_uci": fast,
                "move_uci": mv,
                "move_changed": chg,
                "mcts_nn_evals": m_ev,
                "total_nn_evals": t_ev,
                "elapsed_ms": 100.0,
            }
        )

    # Game 1.2: White=always4, Black=cb64
    g2_moves = [
        (1, "w", "always_mcts4", True, None, 4, None, "e2e4", None, 4, 4),
        (2, "b", "arm_c_cb_mcts64", False, 0.01, 1, "e7e5", "e7e5", False, 0, 1),
        (3, "w", "always_mcts4", True, None, 4, None, "d1h5", None, 4, 4),
        (4, "b", "arm_c_cb_mcts64", True, 0.07, 64, "b8c6", "b8c6", False, 48, 49),
        (5, "w", "always_mcts4", True, None, 4, None, "f1c4", None, 4, 4),
        (6, "b", "arm_c_cb_mcts64", False, 0.03, 1, "g8f6", "g8f6", False, 0, 1),
        (7, "w", "always_mcts4", True, None, 4, None, "h5f7", None, 4, 4),
    ]
    for ply, side, pid, trig, vs, nodes, fast, mv, chg, m_ev, t_ev in g2_moves:
        rows.append(
            {
                "match_id": "interp21b_cb64_vs_always4",
                "pair_idx": 0,
                "round": "1.2",
                "ply": ply,
                "side_to_move": side,
                "player_id": pid,
                "triggered": trig,
                "v_swing": vs,
                "nodes_used": nodes,
                "fast_move_uci": fast,
                "move_uci": mv,
                "move_changed": chg,
                "mcts_nn_evals": m_ev,
                "total_nn_evals": t_ev,
                "elapsed_ms": 120.0,
            }
        )

    tel_path = tmp_path / "tel.jsonl"
    tel_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return pgn_path, tel_path


def test_parse_m4_pgn_telemetry_and_build_micro_records(tmp_path: Path) -> None:
    pgn_path, tel_path = _write_synthetic_m4_files(tmp_path)
    games, aligned, audit = parse_m4_pgn_and_telemetry(pgn_path, tel_path, tau_30=TAU_30_PREREG)

    assert len(games) == 2
    assert len(aligned) == 11
    assert audit["join_mismatches"] == 0
    assert audit["trigger_threshold_mismatches"] == 0
    assert audit["illegal_moves"] == 0
    assert audit["cb64_total_moves"] == 5
    assert audit["cb64_triggered_moves"] == 2
    assert audit["always4_total_moves"] == 6

    pre_fens = collect_m4_unique_pre_fens(games)
    assert len(pre_fens) >= 9

    # Build synthetic Loop1M map using first legal move (or actual move)
    loop1m_map: dict[str, Loop1MInferenceRow] = {}
    for f4, full_f in pre_fens.items():
        bd = chess.Board(full_f)
        mv = next(iter(bd.legal_moves))
        bd.push(mv)
        term_ev = None
        if bd.is_checkmate():
            term_ev = -1000.0 if bd.turn == chess.WHITE else 1000.0
        loop1m_map[f4] = Loop1MInferenceRow(
            wdl_swing=0.06,
            entropy_r8=1.1,
            m_raw_uci=mv.uci(),
            post_raw_fen4=canonical_fen4(bd.fen()),
            post_raw_terminal_eval_white=term_ev,
        )

    sf_fens = collect_m4_unique_sf_fens(games, loop1m_map)
    sf_eval = {f4: 15.0 for f4 in sf_fens}

    recs, fid = build_m4_micro_records(games, aligned, loop1m_map, sf_eval)
    assert len(recs) == 11
    assert fid["missing_loop1m_fens"] == 0
    assert fid["missing_sf_fens"] == 0
    assert fid["cb64_checked_plies"] == 5


def test_compute_m4_live_micro_closure_and_edge_cases() -> None:
    # Empty blocks handled cleanly
    empty_blk = _m4_rescue_block([], threshold_cp=150.0, n_boot=50, n_perm=50, seed=1)
    assert empty_blk["n_plies"] == 0
    assert empty_blk["q_gross"]["rate"] == 0.0

    # Synthetic 40-ply dataset with clear monitor lift, q_64 > q_4, and nonzero drift
    recs: list[M4PlyMicroRecord] = []
    for i in range(40):
        arm = "cb64" if i < 20 else "always4"
        trig = (i % 3) == 0
        # Raw blunders enriched on triggered plies
        is_raw_bl = (trig and (i % 2 == 0)) or ((not trig) and (i % 10 == 1))
        cp_raw = (350.0 if i % 4 == 0 else 250.0) if is_raw_bl else 20.0
        # CB-64 rescues 75% of triggered blunders; Always-4 rescues 50% of all blunders
        if arm == "cb64" and trig and is_raw_bl:
            cp_play = 30.0 if (i % 4 != 0) else 240.0
        elif arm == "always4" and is_raw_bl:
            cp_play = 40.0 if (i % 2 == 0) else 230.0
        elif arm == "always4" and not is_raw_bl:
            cp_play = 180.0 if i == 25 else 25.0  # 1 introduced blunder
        else:
            cp_play = cp_raw
        recs.append(
            M4PlyMicroRecord(
                game_id=f"g{i // 4}",
                pair_idx=i // 8,
                ply_idx=(i % 4) + 1,
                arm=arm,
                mover_is_white=(i % 2 == 0),
                phase="middlegame",
                pre_fen4=f"fen_{i}",
                v_before_mover_cp=10.0,
                is_contested=True,
                wdl_swing=0.09 if trig else 0.01,
                entropy_r8=1.5 if trig else 0.5,
                cb_triggered=trig,
                live_triggered=trig,
                live_v_swing=0.09 if trig else 0.01,
                m_raw_uci="e2e4",
                m_played_uci="d2d4" if cp_play != cp_raw else "e2e4",
                move_overridden=(cp_play != cp_raw),
                cp_loss_raw=cp_raw,
                cp_loss_played=cp_play,
                cp_saved=cp_raw - cp_play,
                total_nn_evals=50 if (arm == "cb64" and trig) else 4,
                elapsed_ms=100.0,
            )
        )

    cf_q4 = {
        "cp_150": {"q_4_net": 0.30, "q_4_gross": 0.50, "r_star_net": 0.89},
        "cp_200": {"q_4_net": 0.287, "q_4_gross": 0.566, "r_star_net": 0.66},
        "cp_300": {"q_4_net": 0.257, "q_4_gross": 0.55, "r_star_net": 0.463},
    }
    res = compute_m4_live_micro_closure(
        recs,
        interp21_counterfactual_q4=cf_q4,
        n_boot=100,
        n_perm=200,
        seed=42,
    )
    assert res["n_total_plies"] == 40
    assert "cp_150" in res["by_threshold"]
    assert "cp_200" in res["by_threshold"]
    assert "cp_300" in res["by_threshold"]
    c150 = res["by_threshold"]["cp_150"]
    assert c150["r_live"]["rate"] > 0.5
    assert c150["vs_interp21_counterfactual"] is not None
    assert "A1_live_monitor_enrichment_150cp" in res["preregistered_contrasts_holm"]
    for block in res["preregistered_contrasts_holm"].values():
        assert block["p_two_holm"] >= block["p_two"] - 1e-12
    assert verify_no_nan_inf(res) == []

    # Empty r_star ratio guard
    r_empty = _bootstrap_r_star_ratio([], [], threshold_cp=150.0, n_boot=20, seed=1)
    assert r_empty["r_star_net"]["point"] == 0.0

    with pytest.raises(ValueError, match="non-empty"):
        compute_m4_live_micro_closure([])


def test_compute_four_match_frontier() -> None:
    specs = [
        CircuitBreakerMatchSpec(
            match_id="M1_CB64_vs_Rand64",
            label="M1",
            arm1_name="cb64",
            arm2_name="rand64",
            n_games=400,
            n_pairs=200,
            wins_p1=151,
            draws=130,
            losses_p1=119,
            score_p1=216.0,
            score_rate_p1=0.54,
            elo_delta=27.85,
            elo_ci_low=0.0,
            elo_ci_high=55.18,
            elo_se=14.13,
            pair_perm_p_one=0.03,
            pair_perm_p_two=0.058,
            arm1_gflops_per_move=11.0,
            arm2_gflops_per_move=10.67,
            arm1_nn_evals_per_move=18.08,
            arm2_nn_evals_per_move=17.57,
            mean_plies_per_player=42.07,
        ),
        CircuitBreakerMatchSpec(
            match_id="M2_CB16_vs_Rand16",
            label="M2",
            arm1_name="cb16",
            arm2_name="rand16",
            n_games=400,
            n_pairs=200,
            wins_p1=133,
            draws=139,
            losses_p1=128,
            score_p1=202.5,
            score_rate_p1=0.50625,
            elo_delta=4.34,
            elo_ci_low=-23.49,
            elo_ci_high=32.23,
            elo_se=14.3,
            pair_perm_p_one=0.40,
            pair_perm_p_two=0.80,
            arm1_gflops_per_move=3.29,
            arm2_gflops_per_move=3.27,
            arm1_nn_evals_per_move=5.38,
            arm2_nn_evals_per_move=5.38,
            mean_plies_per_player=42.18,
        ),
        CircuitBreakerMatchSpec(
            match_id="M3_CB64_vs_Always16",
            label="M3",
            arm1_name="cb64",
            arm2_name="always16",
            n_games=400,
            n_pairs=200,
            wins_p1=129,
            draws=118,
            losses_p1=153,
            score_p1=188.0,
            score_rate_p1=0.47,
            elo_delta=-20.87,
            elo_ci_low=-50.74,
            elo_ci_high=8.69,
            elo_se=15.09,
            pair_perm_p_one=0.92,
            pair_perm_p_two=0.19,
            arm1_gflops_per_move=11.18,
            arm2_gflops_per_move=9.03,
            arm1_nn_evals_per_move=18.38,
            arm2_nn_evals_per_move=14.86,
            mean_plies_per_player=44.50,
        ),
        CircuitBreakerMatchSpec(
            match_id="M4_CB64_vs_Always4",
            label="M4",
            arm1_name="cb64",
            arm2_name="always4",
            n_games=200,
            n_pairs=100,
            wins_p1=75,
            draws=57,
            losses_p1=68,
            score_p1=103.5,
            score_rate_p1=0.5175,
            elo_delta=12.17,
            elo_ci_low=-27.85,
            elo_ci_high=52.51,
            elo_se=20.44,
            pair_perm_p_one=0.304,
            pair_perm_p_two=0.611,
            arm1_gflops_per_move=10.70,
            arm2_gflops_per_move=2.35,
            arm1_nn_evals_per_move=17.58,
            arm2_nn_evals_per_move=3.86,
            mean_plies_per_player=45.83,
        ),
    ]
    zero_fit = {
        "cp_300_q_net_vs_full_200op": {
            "phase5_triad_predictions": {
                "M1_CB64_vs_Rand64": {"predicted_score": 0.505, "predicted_elo": 3.72},
                "M2_CB16_vs_Rand16": {"predicted_score": 0.506, "predicted_elo": 4.18},
                "M3_CB64_vs_Always16": {"predicted_score": 0.434, "predicted_elo": -46.12},
            },
            "prospective_m4_cb64_vs_always4": {
                "predicted_score": 0.506,
                "predicted_elo": 4.18,
            },
        }
    }
    out = compute_four_match_frontier(specs, zero_fit)
    assert out["total_games"] == 1400
    assert out["total_opening_pairs"] == 700
    m4_row = out["frontier_matches"][3]
    assert math.isclose(m4_row["gflops_ratio_arm1_over_arm2"], 10.70 / 2.35, rel_tol=1e-4)
    z300 = out["zero_fit_4match_validation"]["cp_300_q_net_vs_full_200op"]
    assert z300["aggregate_4match_metrics"]["sign_agreement_count"] == 4
    assert z300["aggregate_4match_metrics"]["within_95ci_count"] == 4
    assert abs(z300["per_match"]["M4_CB64_vs_Always4"]["live_minus_pred_elo"] - 7.99) < 1e-6

    with pytest.raises(ValueError, match="Expected 4"):
        compute_four_match_frontier(specs[:2], zero_fit)


# ---------------------------------------------------------------------------
# Part 24B — 206g Super-GM MCTS-256 Autopsy & LOO Opening Jackknife (Gap G5)
# ---------------------------------------------------------------------------


def _make_synthetic_256_pools() -> tuple[dict[str, list[ParsedGame]], dict[str, float]]:
    """Build synthetic H2H + 2 matched SF ladders across 3 openings & 2 anchors."""
    openings = [
        (
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "1... e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6",
        ),
        (
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
            "1... d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7",
        ),
        (
            "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
            "1... e5 2. Nc3 Nf6 3. g3 d5 4. cxd5 Nxd5",
        ),
    ]
    h2h_pgns = []
    sfl_pgns = []
    sfd_pgns = []

    for op_idx, (fen, line) in enumerate(openings):
        # H2H: pair of games (Loop vs Dense)
        res_w = "1-0" if op_idx == 0 else "0-1"
        res_b = "1-0" if op_idx != 1 else "1/2-1/2"
        h2h_pgns.append(
            f'[Event "H2H"]\n[Round "{op_idx + 1}.1"]\n[PairIndex "{op_idx}"]\n'
            f'[White "ChessFM-v2-loop_50m-R8-N256"]\n[Black "ChessFM-v2-scale_50m-N256"]\n'
            f'[Result "{res_w}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {res_w}\n\n'
        )
        h2h_pgns.append(
            f'[Event "H2H"]\n[Round "{op_idx + 1}.2"]\n[PairIndex "{op_idx}"]\n'
            f'[White "ChessFM-v2-scale_50m-N256"]\n[Black "ChessFM-v2-loop_50m-R8-N256"]\n'
            f'[Result "{res_b}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {res_b}\n\n'
        )

        # SF ladders across 2 anchors (2600, 3000) on openings 0 and 1 (so op 2 is disjoint in H2H!)
        if op_idx < 2:
            for anc in (2600, 3000):
                rl1 = "1-0" if anc == 2600 else "1/2-1/2"
                rl2 = "0-1" if anc == 2600 else "1-0"
                rd1 = "1-0" if anc == 2600 else "0-1"
                rd2 = "1/2-1/2" if anc == 2600 else "1-0"
                sfl_pgns.append(
                    f'[Event "SF"]\n[Round "{op_idx + 1}.1"]\n[PairIndex "{op_idx}"]\n'
                    f'[White "ChessFM-v2-loop_50m-R8-N256"]\n[Black "Stockfish 17.1 (Elo {anc})"]\n'
                    f'[Result "{rl1}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {rl1}\n\n'
                )
                sfl_pgns.append(
                    f'[Event "SF"]\n[Round "{op_idx + 1}.2"]\n[PairIndex "{op_idx}"]\n'
                    f'[White "Stockfish 17.1 (Elo {anc})"]\n[Black "ChessFM-v2-loop_50m-R8-N256"]\n'
                    f'[Result "{rl2}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {rl2}\n\n'
                )
                sfd_pgns.append(
                    f'[Event "SF"]\n[Round "{op_idx + 1}.1"]\n[PairIndex "{op_idx}"]\n'
                    f'[White "ChessFM-v2-scale_50m-N256"]\n[Black "Stockfish 17.1 (Elo {anc})"]\n'
                    f'[Result "{rd1}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {rd1}\n\n'
                )
                sfd_pgns.append(
                    f'[Event "SF"]\n[Round "{op_idx + 1}.2"]\n[PairIndex "{op_idx}"]\n'
                    f'[White "Stockfish 17.1 (Elo {anc})"]\n[Black "ChessFM-v2-scale_50m-N256"]\n'
                    f'[Result "{rd2}"]\n[FEN "{fen}"]\n[SetUp "1"]\n\n{line} {rd2}\n\n'
                )

    pools = {
        "h2h256_loop_vs_dense": parse_pgn_stream(
            io.StringIO("".join(h2h_pgns)),
            pool_id="h2h256_loop_vs_dense",
            focus_player_matcher="loop_50m",
        ),
        "sf256_loop_r8": parse_pgn_stream(
            io.StringIO("".join(sfl_pgns)),
            pool_id="sf256_loop_r8",
            focus_player_matcher="loop_50m",
        ),
        "sf256_dense_58m": parse_pgn_stream(
            io.StringIO("".join(sfd_pgns)),
            pool_id="sf256_dense_58m",
            focus_player_matcher="scale_50m",
        ),
    }

    # Assign varied evaluations creating >=150, >=200, >=300 cp blunders and >=+200cp swings
    eval_map: dict[str, float] = {}
    for games in pools.values():
        for g in games:
            for idx, f4 in enumerate(g.fen4_trajectory):
                if f4 not in eval_map:
                    # Oscillate smoothly with a sharp drop at ply 3 to trigger 150/200/300cp logic
                    eval_map[f4] = [0.0, 20.0, 240.0, -260.0, -240.0, 10.0, 220.0, -250.0][idx % 8]
    return pools, eval_map


def test_part24b_trajectory_loo_and_full_autopsy() -> None:
    pools, eval_map = _make_synthetic_256_pools()

    # Single trajectory check
    t0 = analyze_game_trajectory_256(pools["h2h256_loop_vs_dense"][0], eval_map)
    assert t0["missing_fens"] == 0
    assert "blunder_200_rate_contested" in t0["actor_metrics"]["focus"]["overall"]

    # Pool aggregation check
    agg = aggregate_pool_trajectories_256(pools["sf256_loop_r8"], eval_map, seed=7)
    assert agg["overall"]["missing_fens"] == 0
    assert "2600" in agg["per_anchor"]
    assert "3000" in agg["per_anchor"]

    # LOO opening jackknives
    loo_h2h = compute_loo_h2h_opening_jackknife(
        pools["h2h256_loop_vs_dense"], bootstrap_se_elo=45.0
    )
    assert loo_h2h["n_openings"] == 3
    assert loo_h2h["jackknife_se_elo"] >= 0.0
    assert loo_h2h["variance_inflation_factor_vs_bootstrap"] is not None

    loo_sf = compute_paired_loo_sf_gap(
        pools["sf256_loop_r8"],
        pools["sf256_dense_58m"],
        label_a="loop50m_r8",
        label_b="dense58m",
        bootstrap_se_a=33.0,
        bootstrap_se_b=31.0,
    )
    gap_blk = loo_sf["paired_gap_loop50m_r8_minus_dense58m"]
    assert gap_blk["n_shared_openings"] == 2
    assert gap_blk["paired_jackknife_se_elo"] >= 0.0

    # End-to-end Part 24B orchestrator
    autopsy = run_interp24b_mcts256_autopsy(pools, eval_map, seed=42)
    assert autopsy["total_mcts256_games"] == 22
    assert autopsy["total_missing_fens"] == 0
    assert autopsy["opening_overlap_matrix"]["h2h256_loop_vs_dense"]["sf256_loop_r8"] == 2
    assert "sf_2600" in autopsy["sf_anchor_blunder_profile"]
    assert "sf_3000" in autopsy["sf_anchor_blunder_profile"]
    assert "paired_opening_jackknife_se" in autopsy["transitivity_wald_tests"]
    assert len(autopsy["preregistered_contrasts_holm"]) == 10
    for c in autopsy["preregistered_contrasts_holm"].values():
        assert c["p_two_holm"] >= c["p_two"] - 1e-12
    assert verify_no_nan_inf(autopsy) == []
    assert verify_no_forbidden_paths(autopsy) == []

    # Compact summary assembly
    summary = build_compact_interp24_summary(
        part24a_frontier={"total_games": 1400},
        part24a_telemetry_audit={"join_mismatches": 0, "trigger_threshold_mismatches": 0},
        part24a_fidelity={"missing_loop1m_fens": 0, "missing_sf_fens": 0},
        part24a_micro_closure={"n_total_plies": 100},
        part24b_autopsy=autopsy,
        sf_version="Stockfish 17.1",
        depth=10,
        unique_fens_24a_loop1m=100,
        unique_fens_24a_sf=150,
        unique_fens_24b_sf=200,
        wall_time_sec=12.34,
        source_manifest={"part24a": {}, "part24b": {}},
    )
    assert summary["verification"]["zero_missing_fens"] is True
    assert (
        "per_game"
        not in summary["part24b_mcts256_non_transitivity_and_loo_jackknife"]["trajectory_autopsy"][
            "h2h256_loop_vs_dense"
        ]
    )

    # Error branches
    with pytest.raises(ValueError, match="empty"):
        aggregate_pool_trajectories_256([], eval_map)
    with pytest.raises(ValueError, match="at least 2"):
        compute_loo_h2h_opening_jackknife(pools["h2h256_loop_vs_dense"][:2])
    with pytest.raises(ValueError, match="Missing required"):
        run_interp24b_mcts256_autopsy({"h2h256_loop_vs_dense": []}, eval_map)
