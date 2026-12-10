"""Unit tests for INTERP #21 Move-Level Circuit-Breaker PGN Micro-Audit."""

from __future__ import annotations

import io
import math
from pathlib import Path

import chess
import pytest

from chessfm.interp.interp20 import canonical_fen4
from chessfm.interp.interp21 import (
    PHASE5_MATCH_SPECS,
    TAU_30_PREREG,
    CounterfactualMCTSRow,
    DepthSensitivityRow,
    Loop1MInferenceRow,
    PlyMicroRecord,
    build_ply_micro_records,
    collect_unique_pre_move_fens,
    collect_unique_sf_fens,
    compute_counterfactual_mcts_rescue,
    compute_depth_sensitivity_agreement,
    compute_monitor_micro_stats,
    compute_rescue_micro_stats,
    parse_phase5_cb_pgn_stream,
    predict_zero_fit_competing_risks,
    run_interp21_microaudit,
    summarize_match_macro,
    verify_subset_macro_representativeness,
)


def _sample_pgn_text(
    *,
    p1: str,
    p2: str,
    round_str: str = "1.1",
    result: str = "1-0",
    moves: str = "1. f3 e5 2. g4 Qh4# 0-1",
) -> str:
    return (
        f'[Event "Test"]\n'
        f'[Site "Local"]\n'
        f'[Date "2026.12.10"]\n'
        f'[Round "{round_str}"]\n'
        f'[White "{p1}"]\n'
        f'[Black "{p2}"]\n'
        f'[Result "{result}"]\n\n'
        f"{moves}\n\n"
    )


def _build_synthetic_games_and_maps() -> tuple[
    dict,
    dict,
    dict[str, Loop1MInferenceRow],
    dict[str, float],
]:
    """Construct minimal deterministic multi-match PGN corpus with exact SF/Loop1M maps."""
    m1_spec = PHASE5_MATCH_SPECS["M1_CB64_vs_Rand64"]
    m2_spec = PHASE5_MATCH_SPECS["M2_CB16_vs_Rand16"]
    m3_spec = PHASE5_MATCH_SPECS["M3_CB64_vs_Always16"]

    # Fool's mate (4 plies, ends in checkmate) & simple draw/non-terminal sequences
    g_m1_1 = _sample_pgn_text(
        p1=m1_spec.p1_label,
        p2=m1_spec.p2_label,
        round_str="1.1",
        result="0-1",
        moves="1. f3 e5 2. g4 Qh4# 0-1",
    )
    g_m1_2 = _sample_pgn_text(
        p1=m1_spec.p2_label,
        p2=m1_spec.p1_label,
        round_str="1.2",
        result="0-1",
        moves="1. f3 e5 2. g4 Qh4# 0-1",
    )
    g_m1_3 = _sample_pgn_text(
        p1=m1_spec.p1_label,
        p2=m1_spec.p2_label,
        round_str="2.1",
        result="1/2-1/2",
        moves="1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8 1/2-1/2",
    )
    g_m1_4 = _sample_pgn_text(
        p1=m1_spec.p2_label,
        p2=m1_spec.p1_label,
        round_str="2.2",
        result="1-0",
        moves="1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0",
    )

    g_m2_1 = _sample_pgn_text(
        p1=m2_spec.p1_label,
        p2=m2_spec.p2_label,
        round_str="1.1",
        result="1-0",
        moves="1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0",
    )
    g_m2_2 = _sample_pgn_text(
        p1=m2_spec.p2_label,
        p2=m2_spec.p1_label,
        round_str="1.2",
        result="0-1",
        moves="1. f3 e5 2. g4 Qh4# 0-1",
    )

    g_m3_1 = _sample_pgn_text(
        p1=m3_spec.p1_label,
        p2=m3_spec.p2_label,
        round_str="1.1",
        result="0-1",
        moves="1. f3 e5 2. g4 Qh4# 0-1",
    )
    g_m3_2 = _sample_pgn_text(
        p1=m3_spec.p2_label,
        p2=m3_spec.p1_label,
        round_str="1.2",
        result="1-0",
        moves="1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0",
    )

    all_games = {
        "M1_CB64_vs_Rand64": parse_phase5_cb_pgn_stream(
            io.StringIO(g_m1_1 + g_m1_2 + g_m1_3 + g_m1_4), spec=m1_spec
        ),
        "M2_CB16_vs_Rand16": parse_phase5_cb_pgn_stream(io.StringIO(g_m2_1 + g_m2_2), spec=m2_spec),
        "M3_CB64_vs_Always16": parse_phase5_cb_pgn_stream(
            io.StringIO(g_m3_1 + g_m3_2), spec=m3_spec
        ),
    }
    sub_games = {
        "M1_CB64_vs_Rand64": parse_phase5_cb_pgn_stream(
            io.StringIO(g_m1_1 + g_m1_2 + g_m1_3 + g_m1_4), spec=m1_spec, max_openings=1
        ),
        "M2_CB16_vs_Rand16": all_games["M2_CB16_vs_Rand16"],
        "M3_CB64_vs_Always16": all_games["M3_CB64_vs_Always16"],
    }

    # Build exact Loop1M map where every pre_fen4 is deterministic
    pre_fens = collect_unique_pre_move_fens(all_games)
    loop1m_map: dict[str, Loop1MInferenceRow] = {}
    for i, (f4, full_fen) in enumerate(sorted(pre_fens.items())):
        bd = chess.Board(full_fen)
        legal = list(bd.legal_moves)
        mv = legal[0]
        bd2 = bd.copy()
        bd2.push(mv)
        term = (
            (-1000.0 if bd2.turn == chess.WHITE else 1000.0)
            if bd2.is_checkmate()
            else (0.0 if bd2.is_stalemate() else None)
        )
        # Trigger everything so non-triggered fidelity has 0 mismatches on arbitrary move choices
        loop1m_map[f4] = Loop1MInferenceRow(
            wdl_swing=TAU_30_PREREG + 0.02 if i % 2 == 0 else TAU_30_PREREG + 0.05,
            entropy_r8=1.2 + 0.1 * (i % 5),
            m_raw_uci=mv.uci(),
            post_raw_fen4=canonical_fen4(bd2.fen()),
            post_raw_terminal_eval_white=term,
        )

    sf_fens = collect_unique_sf_fens(all_games, loop1m_map)
    eval_map = {f4: float(((idx % 7) - 3) * 40.0) for idx, f4 in enumerate(sorted(sf_fens))}
    return all_games, sub_games, loop1m_map, eval_map


def _make_record(
    *,
    arm: str = "m1_cb64",
    cb_triggered: bool = True,
    cp_loss_raw: float = 200.0,
    cp_loss_played: float = 20.0,
    eval_pre_stm: float = 0.0,
    wdl_swing: float = 0.09,
    entropy_r8: float = 1.8,
    pre_fen4: str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
    phase: str = "middlegame",
    ply_index: int = 10,
) -> PlyMicroRecord:
    mode_map = {
        "m1_cb64": ("cb", 64, "M1_CB64_vs_Rand64"),
        "m1_rand64": ("random", 64, "M1_CB64_vs_Rand64"),
        "m2_cb16": ("cb", 16, "M2_CB16_vs_Rand16"),
        "m2_rand16": ("random", 16, "M2_CB16_vs_Rand16"),
        "m3_cb64": ("cb", 64, "M3_CB64_vs_Always16"),
        "m3_always16": ("always", 16, "M3_CB64_vs_Always16"),
    }
    arm_mode, nodes, mid = mode_map[arm]
    return PlyMicroRecord(
        match_id=mid,  # type: ignore[arg-type]
        game_id=f"{mid}:g0",
        pair_index=0,
        ply_index=ply_index,
        arm=arm,  # type: ignore[arg-type]
        arm_mode=arm_mode,  # type: ignore[arg-type]
        search_nodes=nodes,
        mover_color="white",
        phase=phase,  # type: ignore[arg-type]
        pre_fen4=pre_fen4,
        m_played_uci="e2e4" if cp_loss_played != cp_loss_raw else "d2d4",
        m_raw_uci="d2d4",
        is_override=(cp_loss_played != cp_loss_raw),
        wdl_swing=wdl_swing,
        entropy_r8=entropy_r8,
        cb_triggered=cb_triggered,
        eval_pre_stm=eval_pre_stm,
        eval_after_played_stm=eval_pre_stm - cp_loss_played,
        eval_after_raw_stm=eval_pre_stm - cp_loss_raw,
        cp_loss_played=cp_loss_played,
        cp_loss_raw=cp_loss_raw,
        is_contested=(abs(eval_pre_stm) <= 300.0),
    )


def test_parse_pgn_and_subset_representativeness() -> None:
    all_games, sub_games, loop1m_map, eval_map = _build_synthetic_games_and_maps()
    assert len(all_games["M1_CB64_vs_Rand64"]) == 4
    assert len(sub_games["M1_CB64_vs_Rand64"]) == 2
    assert all_games["M1_CB64_vs_Rand64"][0].termination == "checkmate"
    assert all_games["M1_CB64_vs_Rand64"][2].termination == "threefold_repetition_actual"
    assert all_games["M1_CB64_vs_Rand64"][2].terminal_eval_white == 0.0

    macro = summarize_match_macro(all_games["M1_CB64_vs_Rand64"])
    assert macro["n_games"] == 4
    assert macro["n_openings"] == 2
    assert math.isclose(macro["score_p1"], 1.5)

    rep = verify_subset_macro_representativeness(all_games, sub_games)
    assert math.isclose(rep["M1_CB64_vs_Rand64"]["coverage_fraction"], 0.5)
    assert 0.0 <= rep["M1_CB64_vs_Rand64"]["finite_pop_p_two"] <= 1.0

    records, fid = build_ply_micro_records(sub_games, loop1m_map, eval_map)
    assert len(records) > 0
    assert fid["missing_loop1m_fens"] == 0
    assert fid["missing_sf_fens"] == 0
    assert fid["exact_reproduction_passed"] is True


def test_parse_pgn_rejects_unknown_players() -> None:
    spec = PHASE5_MATCH_SPECS["M1_CB64_vs_Rand64"]
    bad = _sample_pgn_text(p1="WrongWhite", p2="WrongBlack", result="0-1")
    with pytest.raises(ValueError, match="Unexpected player labels"):
        parse_phase5_cb_pgn_stream(io.StringIO(bad), spec=spec)


def test_monitor_micro_stats_and_selection_confounding() -> None:
    """Verify exact b_raw, r_emp, lift, AUROC, and selection-confounding detection."""
    recs: list[PlyMicroRecord] = []
    # 100 triggered plies: 40 raw blunders -> MCTS rescues 20, leaving 20 played blunders (20%)
    for i in range(100):
        is_bl = i < 40
        cp_raw = 220.0 if is_bl else 20.0
        cp_play = 30.0 if (is_bl and i < 20) else cp_raw
        recs.append(
            _make_record(
                arm="m1_cb64",
                cb_triggered=True,
                cp_loss_raw=cp_raw,
                cp_loss_played=cp_play,
                wdl_swing=0.10 + 0.001 * (40 - i if is_bl else 0),
                entropy_r8=2.2 if is_bl else 1.2,
                pre_fen4=f"fen_tr_{i} w - -",
            )
        )
    # 200 non-triggered plies: 20 raw blunders -> no search, so 20 played blunders (10%)
    # Notice selection confounding: played blunder rate is 20% on triggered > 10% on non-triggered,
    # even though MCTS-64 genuinely cut triggered blunders in HALF (40% -> 20%)!
    for i in range(200):
        is_bl = i < 20
        cp_raw = 220.0 if is_bl else 15.0
        recs.append(
            _make_record(
                arm="m1_cb64",
                cb_triggered=False,
                cp_loss_raw=cp_raw,
                cp_loss_played=cp_raw,
                wdl_swing=0.02,
                entropy_r8=1.0,
                pre_fen4=f"fen_nt_{i} w - -",
            )
        )

    mon = compute_monitor_micro_stats(recs, blunder_threshold_cp=150.0, n_boot=500, seed=42)
    assert mon["n_contested_plies"] == 300
    assert math.isclose(mon["b_raw_contested"]["rate"], 60.0 / 300.0)
    assert math.isclose(mon["r_emp"]["rate"], 40.0 / 60.0)
    assert math.isclose(mon["lift_trig_over_nontrig"]["ratio"], 4.0)
    assert mon["fisher_p_two"] < 1e-6
    assert mon["auroc_wdl_swing"]["point"] > 0.70

    sc = mon["selection_confounding_diagnostic"]["cb64_pooled"]
    assert math.isclose(sc["triggered_raw_blunder_rate"], 0.40)
    assert math.isclose(sc["triggered_played_blunder_rate"], 0.20)
    assert math.isclose(sc["nontriggered_played_blunder_rate"], 0.10)
    assert sc["selection_confounding_present"] is True


def test_rescue_micro_stats_unbiased_rand_and_net_rescue() -> None:
    """Verify exact gross rescue, blunder introduction, net rescue, and 1/p_rand estimator."""
    recs: list[PlyMicroRecord] = []
    # CB-64 triggered: 50 raw blunders (35 rescued -> q_gross=0.70), 150 safe (5 introduced -> q_net=0.60)
    for i in range(50):
        recs.append(
            _make_record(
                arm="m1_cb64",
                cb_triggered=True,
                cp_loss_raw=250.0,
                cp_loss_played=20.0 if i < 35 else 250.0,
            )
        )
    for i in range(150):
        recs.append(
            _make_record(
                arm="m1_cb64",
                cb_triggered=True,
                cp_loss_raw=10.0,
                cp_loss_played=200.0 if i < 5 else 10.0,
            )
        )

    # Always-16: 40 triggered blunders (20 rescued -> 0.50), 60 non-triggered blunders (45 rescued -> 0.75)
    # Plus 100 non-triggered non-blunders with +15 cp positional improvement
    for i in range(40):
        recs.append(
            _make_record(
                arm="m3_always16",
                cb_triggered=True,
                cp_loss_raw=220.0,
                cp_loss_played=20.0 if i < 20 else 220.0,
            )
        )
    for i in range(60):
        recs.append(
            _make_record(
                arm="m3_always16",
                cb_triggered=False,
                cp_loss_raw=220.0,
                cp_loss_played=20.0 if i < 45 else 220.0,
            )
        )
    for _ in range(100):
        recs.append(
            _make_record(
                arm="m3_always16",
                cb_triggered=False,
                cp_loss_raw=30.0,
                cp_loss_played=15.0,
            )
        )

    # Rand-64 with p_rand=0.5: 100 raw blunders, 35 rescued unconditionally -> 0.35 / 0.50 = 0.70!
    for i in range(100):
        recs.append(
            _make_record(
                arm="m1_rand64",
                cb_triggered=(i < 50),
                cp_loss_raw=250.0,
                cp_loss_played=20.0 if i < 35 else 250.0,
            )
        )

    # CB-16 triggered: 40 raw blunders, 20 rescued -> q_gross=0.50
    for i in range(40):
        recs.append(
            _make_record(
                arm="m2_cb16",
                cb_triggered=True,
                cp_loss_raw=220.0,
                cp_loss_played=20.0 if i < 20 else 220.0,
            )
        )

    resc = compute_rescue_micro_stats(
        recs,
        blunder_threshold_cp=150.0,
        p_rand_m1=0.50,
        p_rand_m2=0.50,
        n_boot=400,
        n_perm=500,
        seed=42,
    )
    cb64 = resc["arms"]["cb64_triggered_pooled"]
    assert math.isclose(cb64["q_gross"]["rate"], 0.70)
    assert math.isclose(cb64["h_intro"]["rate"], 5.0 / 150.0)
    assert math.isclose(cb64["q_net"]["rate"], (50.0 - 20.0) / 50.0)

    rand64 = resc["arms"]["rand64_unbiased_all"]
    assert math.isclose(rand64["q_gross"]["rate"], 0.70, rel_tol=1e-9)

    asym = resc["asymmetry_tests"]["always16_triggered_vs_nontriggered"]
    assert math.isclose(asym["q_gross_a"], 0.50)
    assert math.isclose(asym["q_gross_b"], 0.75)
    assert asym["fisher_p_two"] < 0.02

    drift = resc["always16_nontriggered_positional_drift"]
    assert math.isclose(drift["mean_cp_saved_per_ply"], 15.0)
    assert drift["p_one"] < 0.01

    assert math.isclose(
        resc["r_star_micro"]["r_star_gross_cb16_over_cb64_matched_trig"],
        0.50 / 0.70,
        rel_tol=1e-9,
    )


def test_zero_fit_competing_risks_exact_crossover_identity() -> None:
    """Verify exact analytical crossover identity E[score]=0.5 iff r = q_low / q_64_trig."""
    obs = {
        "M1_CB64_vs_Rand64": {"score_rate_p1": 0.54, "elo_delta_p1": 27.85, "draw_rate": 0.325},
        "M2_CB16_vs_Rand16": {"score_rate_p1": 0.50625, "elo_delta_p1": 4.34, "draw_rate": 0.3475},
        "M3_CB64_vs_Always16": {"score_rate_p1": 0.47, "elo_delta_p1": -20.87, "draw_rate": 0.295},
    }
    q64 = 0.60
    q4 = 0.30
    r_exact_tie = q4 / q64  # 0.50
    pred = predict_zero_fit_competing_risks(
        b_per_ply=0.02,
        r_emp=r_exact_tie,
        q_16_all=0.48,
        q_16_trig=0.48,
        q_64_all=q64,
        q_64_trig=q64,
        p_rand_m1=0.305,
        p_rand_m2=0.314,
        plies_m1=42.0,
        plies_m2=42.0,
        plies_m3=44.5,
        observed_macro=obs,
        q_4_all=q4,
        use_heterogeneous_rescue=True,
    )
    assert pred["n_fitted_macro_parameters"] == 0
    assert pred["aggregate_fit_metrics"]["sign_agreement_count"] == 3
    m4 = pred["prospective_m4_cb64_vs_always4"]
    assert m4 is not None
    assert math.isclose(m4["r_star_mcts4"], 0.50)
    assert math.isclose(m4["predicted_score"], 0.50, abs_tol=1e-12)
    assert math.isclose(m4["predicted_elo"], 0.0, abs_tol=1e-9)
    assert len(pred["r_star_curve"]) == 21


def test_counterfactual_mcts4_and_depth_sensitivity_and_end_to_end() -> None:
    mcts4_rows = [
        CounterfactualMCTSRow(
            pre_fen4=f"f_{i} w - -",
            cb_triggered=(i % 2 == 0),
            eval_pre_stm=0.0,
            cp_loss_raw=200.0 if i < 20 else 20.0,
            cp_loss_mcts=30.0 if i < 10 else (200.0 if i < 20 else 20.0),
            m_raw_uci="d2d4",
            m_mcts_uci="e2e4" if i < 10 else "d2d4",
        )
        for i in range(40)
    ]
    res_m4 = compute_counterfactual_mcts_rescue(
        mcts4_rows, blunder_threshold_cp=150.0, n_boot=200, n_perm=400, seed=42
    )
    assert math.isclose(res_m4["overall"]["q_gross"]["rate"], 0.50)
    assert math.isclose(res_m4["overall"]["h_intro"]["rate"], 0.0)
    assert math.isclose(res_m4["overall"]["q_net"]["rate"], 0.50)

    d12_rows = [
        DepthSensitivityRow(
            pre_fen4=f"d_{i} w - -",
            arm="m1_cb64",
            cb_triggered=True,
            cp_loss_raw_d10=210.0 if i < 10 else 25.0,
            cp_loss_played_d10=30.0 if i < 6 else (210.0 if i < 10 else 25.0),
            cp_loss_raw_d12=200.0 if i < 9 else 30.0,
            cp_loss_played_d12=35.0 if i < 6 else (200.0 if i < 9 else 30.0),
        )
        for i in range(20)
    ]
    d_agree = compute_depth_sensitivity_agreement(d12_rows, blunder_threshold_cp=150.0)
    assert math.isclose(d_agree["blunder_label_agreement"], 19.0 / 20.0)
    assert d_agree["blunder_cohens_kappa"] > 0.85
    assert math.isclose(d_agree["rescue_label_agreement_on_shared_blunders"], 1.0)
    assert d_agree["spearman_r_cp_loss_raw"] > 0.70

    # End-to-end orchestrator smoke test
    all_games, sub_games, loop1m_map, eval_map = _build_synthetic_games_and_maps()
    report = run_interp21_microaudit(
        all_games,
        sub_games,
        loop1m_map,
        eval_map,
        mcts4_rows=mcts4_rows,
        depth12_rows=d12_rows,
        n_boot=200,
        n_perm=300,
        seed=42,
    )
    assert report["experiment"] == "INTERP_21_cb_pgn_microaudit"
    assert "C1_monitor_blunder_enrichment_150cp" in report["preregistered_contrasts_holm"]
    assert "C9_q64_cb_vs_q4_counterfactual_150cp" in report["preregistered_contrasts_holm"]
    for c_val in report["preregistered_contrasts_holm"].values():
        assert c_val["p_two_holm"] >= c_val["p_two"] - 1e-12
        assert 0.0 <= c_val["p_two_holm"] <= 1.0


def test_case_control_prevalence_weighted_q_net_identity() -> None:
    """Verify exact case-control identity q_net_pop == q_gross - h_intro * (1-b)/b."""
    rows: list[CounterfactualMCTSRow] = []
    # 100 blunders (60 rescued -> q_gross = 0.60), 100 safe (2 introduced -> h_intro = 0.02)
    for i in range(100):
        rows.append(
            CounterfactualMCTSRow(
                pre_fen4=f"bl_{i} w - -",
                cb_triggered=(i < 50),
                eval_pre_stm=0.0,
                cp_loss_raw=200.0,
                cp_loss_mcts=20.0 if i < 60 else 200.0,
                m_raw_uci="d2d4",
                m_mcts_uci="e2e4" if i < 60 else "d2d4",
            )
        )
    for i in range(100):
        rows.append(
            CounterfactualMCTSRow(
                pre_fen4=f"nb_{i} w - -",
                cb_triggered=(i < 50),
                eval_pre_stm=0.0,
                cp_loss_raw=10.0,
                cp_loss_mcts=200.0 if i < 2 else 10.0,
                m_raw_uci="d2d4",
                m_mcts_uci="e2e4" if i < 2 else "d2d4",
            )
        )
    b_pop = 0.10  # odds = 9.0 -> q_net_pop = 0.60 - 0.02 * 9.0 = 0.42
    res = compute_counterfactual_mcts_rescue(
        rows,
        blunder_threshold_cp=150.0,
        population_blunder_rate=b_pop,
        n_boot=500,
        n_perm=400,
        seed=42,
    )
    ov = res["overall"]
    assert math.isclose(ov["q_gross"]["rate"], 0.60)
    assert math.isclose(ov["h_intro"]["rate"], 0.02)
    assert math.isclose(ov["q_net_prevalence_weighted"]["rate"], 0.42, abs_tol=1e-12)
    assert (
        ov["q_net_prevalence_weighted"]["ci_low"]
        <= 0.42
        <= ov["q_net_prevalence_weighted"]["ci_high"]
    )


def test_edge_case_guards_and_file_parser(tmp_path: Path) -> None:
    """Exercise file-based PGN parsing and empty/error edge cases."""
    from chessfm.interp.interp21 import parse_phase5_cb_pgn_file

    spec = PHASE5_MATCH_SPECS["M1_CB64_vs_Rand64"]
    pgn_file = tmp_path / "mini.pgn"
    pgn_file.write_text(
        _sample_pgn_text(
            p1=spec.p1_label,
            p2=spec.p2_label,
            round_str="1.1",
            result="0-1",
            moves="1. f3 e5 2. g4 Qh4# 0-1",
        ),
        encoding="utf-8",
    )
    loaded = parse_phase5_cb_pgn_file(pgn_file, spec=spec)
    assert len(loaded) == 1

    with pytest.raises(ValueError, match="empty game list"):
        summarize_match_macro([])
    with pytest.raises(ValueError, match="empty records"):
        compute_monitor_micro_stats([])
    with pytest.raises(ValueError, match="No contested records"):
        compute_monitor_micro_stats([_make_record(eval_pre_stm=500.0)])

    assert compute_counterfactual_mcts_rescue([])["n_total_positions"] == 0
    assert compute_depth_sensitivity_agreement([])["n_positions"] == 0

    # Missing Loop1M / SF entries are counted transparently
    recs_empty, fid = build_ply_micro_records(
        {"M1_CB64_vs_Rand64": loaded},
        {},
        {},
    )
    assert recs_empty == []
    assert fid["missing_loop1m_fens"] == 4
    assert fid["exact_reproduction_passed"] is False


def test_zero_claim_draw_in_interp21_source() -> None:
    """Enforce Strict 5-Pillar Rule: zero claim_draw=True in executable code."""
    src_path = Path(__file__).resolve().parents[1] / "src" / "chessfm" / "interp" / "interp21.py"
    code_lines = [
        line
        for line in src_path.read_text(encoding="utf-8").splitlines()
        if not line.strip().startswith(("#", '"', "'"))
    ]
    executable_text = "\n".join(code_lines)
    assert "claim_draw=True" not in executable_text
    assert "claim_draw = True" not in executable_text
