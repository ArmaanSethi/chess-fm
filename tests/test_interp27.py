"""Unit tests for INTERP #27: Platonic latent disagreement oracle, motif autopsy & gating Pareto."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    MATCH_1_ID as MATCH1M_1_ID,
)
from chessfm.interp.interp25 import (
    MATCH_2_ID as MATCH1M_2_ID,
)
from chessfm.interp.interp25 import (
    MATCH_3_ID as MATCH1M_3_ID,
)
from chessfm.interp.interp25 import (
    PlatosPlyRecord,
)
from chessfm.interp.interp26 import MATCH50M_1_ID, MATCH50M_2_ID
from chessfm.interp.interp27 import (
    TACTICAL_MOTIFS,
    apply_procrustes_map,
    build_compact_interp27_summary,
    classify_override_tactical_motif,
    compare_procrustes_vs_haar_motifs,
    compute_auprc,
    compute_auroc,
    compute_gating_pareto_frontier,
    compute_latent_disagreement_batch,
    compute_motif_autopsy,
    evaluate_blunder_oracle,
    paired_delta_auroc_bootstrap,
    run_interp27_analysis,
    select_stratified_unique_arm_a_records,
)


def _make_record(
    *,
    pre_fen4: str,
    native_move_uci: str,
    played_move_uci: str,
    cp_loss_native: float,
    cp_loss_played: float,
    policy_entropy: float | None = 1.2,
    phase: str = "middlegame",
    arm: str = "grafted",
    v_before_mover_cp: float = 10.0,
    ply_idx: int = 1,
    match_id: str = MATCH50M_1_ID,
) -> PlatosPlyRecord:
    overrode = native_move_uci != played_move_uci
    return PlatosPlyRecord(
        match_id=match_id,
        game_id="g1",
        pair_idx=0,
        round_str="1.1",
        ply_idx=ply_idx,
        arm=arm,  # type: ignore[arg-type]
        mover_is_white=True,
        phase=phase,  # type: ignore[arg-type]
        pre_fen4=pre_fen4,
        v_before_mover_cp=v_before_mover_cp,
        v_after_played_mover_cp=v_before_mover_cp - cp_loss_played,
        v_after_native_mover_cp=v_before_mover_cp - cp_loss_native,
        is_contested=abs(v_before_mover_cp) <= 300.0,
        triggered=(arm == "grafted"),
        policy_entropy=policy_entropy,
        native_move_uci=native_move_uci,
        played_move_uci=played_move_uci,
        overrode_move=overrode,
        cp_loss_native=cp_loss_native,
        cp_loss_played=cp_loss_played,
        delta_cp_override=cp_loss_native - cp_loss_played,
        delta_eval_raw=cp_loss_native - cp_loss_played,
        donor_calls=1 if arm == "grafted" else 0,
        elapsed_ms=50.0,
    )


def test_procrustes_and_latent_disagreement_exact_and_rectangular() -> None:
    rng = np.random.default_rng(7)
    h_d = rng.normal(size=(4, 64, 16))
    # Rectangular semi-orthogonal projection 16 -> 8
    q, _ = np.linalg.qr(rng.normal(size=(16, 8)))
    mu_d = rng.normal(size=(16,))
    mu_r = rng.normal(size=(8,))
    scale = 2.5

    h_r = apply_procrustes_map(h_d, mu_donor=mu_d, mu_recipient=mu_r, rotation=q, scale=scale)
    assert h_r.shape == (4, 64, 8)

    d_rel, cos_sim = compute_latent_disagreement_batch(
        h_d, h_r, mu_donor=mu_d, mu_recipient=mu_r, rotation=q, scale=scale
    )
    assert np.allclose(d_rel, 0.0, atol=1e-10)
    assert np.allclose(cos_sim, 1.0, atol=1e-10)

    # Anti-parallel recipient -> cos = -1.0, d_rel = 2.0
    d_anti, cos_anti = compute_latent_disagreement_batch(
        h_d, -h_r, mu_donor=mu_d, mu_recipient=mu_r, rotation=q, scale=scale
    )
    assert np.allclose(cos_anti, -1.0, atol=1e-8)
    assert np.allclose(d_anti, 2.0, atol=1e-6)

    with pytest.raises(ValueError):
        compute_latent_disagreement_batch(
            h_d[:, :, :4], h_r, mu_donor=mu_d, mu_recipient=mu_r, rotation=q, scale=scale
        )


def test_auroc_and_auprc_exact_and_edge_cases() -> None:
    y = np.array([1, 1, 0, 0, 0])
    assert compute_auroc(y, np.array([0.9, 0.8, 0.3, 0.2, 0.1])) == pytest.approx(1.0)
    assert compute_auprc(y, np.array([0.9, 0.8, 0.3, 0.2, 0.1])) == pytest.approx(1.0)
    assert compute_auroc(y, np.array([0.1, 0.2, 0.7, 0.8, 0.9])) == pytest.approx(0.0)

    # All ties -> AUROC = 0.5, AUPRC = base_rate = 0.4
    assert compute_auroc(y, np.ones(5)) == pytest.approx(0.5)
    assert compute_auprc(y, np.ones(5)) == pytest.approx(0.4)

    # Single-class edge cases
    assert compute_auroc(np.zeros(4), np.arange(4.0)) == pytest.approx(0.5)
    assert compute_auprc(np.zeros(4), np.arange(4.0)) == pytest.approx(0.0)


def test_paired_delta_auroc_bootstrap_detects_signal() -> None:
    rng = np.random.default_rng(123)
    y = np.array([1] * 40 + [0] * 160, dtype=np.int64)
    strong = y * 2.0 + rng.normal(0.0, 0.5, size=200)
    noise = rng.normal(0.0, 1.0, size=200)

    res = paired_delta_auroc_bootstrap(y, strong, noise, n_boot=300, seed=27)
    assert res["delta_auroc"] > 0.3
    assert res["ci95_lo"] > 0.2
    assert res["p_two_sided"] < 0.05

    same = paired_delta_auroc_bootstrap(y, strong, strong, n_boot=100, seed=27)
    assert same["delta_auroc"] == pytest.approx(0.0)


def test_classify_override_tactical_motif_all_five_categories() -> None:
    # 1. mate_or_forcing_check (giving check)
    b_check = chess.Board("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1")
    assert (
        classify_override_tactical_motif(b_check, "e2e3", "e2e8", v_before_mover_cp=50.0)
        == "mate_or_forcing_check"
    )
    # Also forced mate region by eval
    b_quiet = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    assert (
        classify_override_tactical_motif(b_quiet, "e7e5", "c7c5", v_before_mover_cp=950.0)
        == "mate_or_forcing_check"
    )

    # 2. hanging_or_winning_capture (undefended black knight on e5 captured by white pawn)
    b_hang = chess.Board("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1")
    assert (
        classify_override_tactical_motif(b_hang, "d4d5", "d4e5", v_before_mover_cp=0.0)
        == "hanging_or_winning_capture"
    )
    # Non-checking promotion counts as hanging_or_winning_capture
    b_promo = chess.Board("8/P7/7k/8/8/8/8/4K3 w - - 0 1")
    assert (
        classify_override_tactical_motif(b_promo, "e1d2", "a7a8q", v_before_mover_cp=200.0)
        == "hanging_or_winning_capture"
    )

    # 3. tactical_capture (defended equal pawn capture, non-check)
    b_tac = chess.Board("r1bqkbnr/ppp2ppp/2np4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4")
    assert (
        classify_override_tactical_motif(b_tac, "f1b5", "d4e5", v_before_mover_cp=20.0)
        == "tactical_capture"
    )

    # 4. endgame_conversion (K+P endgame quiet move)
    b_end = chess.Board("8/5k2/8/8/4P3/8/5K2/8 w - - 0 1")
    assert (
        classify_override_tactical_motif(b_end, "f2e3", "f2f3", v_before_mover_cp=100.0)
        == "endgame_conversion"
    )

    # 5. quiet_positional (opening/middlegame quiet move)
    assert (
        classify_override_tactical_motif(b_quiet, "e7e5", "c7c5", v_before_mover_cp=15.0)
        == "quiet_positional"
    )


def test_select_stratified_unique_arm_a_records() -> None:
    recs = [
        _make_record(
            pre_fen4=f"fen_op_{i}",
            native_move_uci="e2e4",
            played_move_uci="e2e4",
            cp_loss_native=5.0,
            cp_loss_played=5.0,
            phase="opening",
            ply_idx=i,
        )
        for i in range(10)
    ] + [
        _make_record(
            pre_fen4=f"fen_mg_{i}",
            native_move_uci="e2e4",
            played_move_uci="e2e4",
            cp_loss_native=5.0,
            cp_loss_played=5.0,
            phase="middlegame",
            ply_idx=20 + i,
        )
        for i in range(20)
    ]
    # Add duplicate fen4 and native arm row (should be ignored)
    recs.append(recs[0])
    recs.append(
        _make_record(
            pre_fen4="fen_native_only",
            native_move_uci="e2e4",
            played_move_uci="e2e4",
            cp_loss_native=0.0,
            cp_loss_played=0.0,
            arm="native",
        )
    )
    sel = select_stratified_unique_arm_a_records(recs, max_samples=15, seed=27)
    assert len(sel) == 15
    assert len({r.pre_fen4 for r in sel}) == 15
    assert sum(1 for r in sel if r.phase == "opening") == 5
    assert sum(1 for r in sel if r.phase == "middlegame") == 10


def test_motif_autopsy_pareto_and_full_pipeline_hygiene() -> None:
    fens_moves = [
        ("4k3/8/8/8/8/8/4R3/4K3 w - -", "e2e3", "e2e8", 220.0, 10.0, "endgame"),
        ("4k3/8/8/4n3/3P4/8/8/4K3 w - -", "d4d5", "d4e5", 180.0, 0.0, "middlegame"),
        (
            "r1bqkbnr/ppp2ppp/2np4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R w KQkq -",
            "f1b5",
            "d4e5",
            40.0,
            10.0,
            "opening",
        ),
        ("8/5k2/8/8/4P3/8/5K2/8 w - -", "f2e3", "f2f3", 20.0, 5.0, "endgame"),
        (
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
            "e7e5",
            "c7c5",
            10.0,
            160.0,
            "opening",
        ),
    ]
    recs_proc = []
    recs_haar = []
    latent_map = {}
    for idx, (f4, nat, play, cp_nat, cp_play, ph) in enumerate(fens_moves):
        recs_proc.append(
            _make_record(
                pre_fen4=f4,
                native_move_uci=nat,
                played_move_uci=play,
                cp_loss_native=cp_nat,
                cp_loss_played=cp_play,
                policy_entropy=0.5 + 0.3 * idx,
                phase=ph,
                ply_idx=idx + 1,
            )
        )
        recs_haar.append(
            _make_record(
                pre_fen4=f4,
                native_move_uci=nat,
                played_move_uci=play,
                cp_loss_native=cp_nat,
                cp_loss_played=cp_nat + 50.0,
                policy_entropy=0.5 + 0.3 * idx,
                phase=ph,
                ply_idx=idx + 1,
                match_id=MATCH50M_2_ID,
            )
        )
        # Higher d_plat for blunders so oracle signal is positive
        d_p = 0.9 if cp_nat >= 150.0 else 0.3
        latent_map[f4] = {
            "d_plat": d_p,
            "cos_plat": 1.0 - 0.5 * d_p,
            "one_minus_cos_plat": 0.5 * d_p,
            "d_haar": 1.1 + 0.05 * idx,
            "cos_haar": 0.2,
            "one_minus_cos_haar": 0.8,
        }

    aut_p = compute_motif_autopsy(recs_proc, label="proc", n_boot=50, seed=27)
    aut_h = compute_motif_autopsy(recs_haar, label="haar", n_boot=50, seed=27)
    assert aut_p["n_overrides"] == 5
    assert sum(aut_p["motifs"][m]["n"] for m in TACTICAL_MOTIFS) == 5
    contrast = compare_procrustes_vs_haar_motifs(aut_p, aut_h)
    assert contrast["mate_or_forcing_check"]["delta_mean_cp_procrustes_minus_haar"] > 0.0

    oracle = evaluate_blunder_oracle(recs_proc, latent_map, label="test", n_boot=50, seed=27)
    assert oracle["thresholds"]["blunder_ge_150cp"]["predictors"]["d_plat"][
        "auroc"
    ] == pytest.approx(1.0)

    pareto = compute_gating_pareto_frontier(
        recs_proc, latent_map, budgets=(0.2, 0.4, 1.0), n_random_trials=20, seed=27
    )
    assert pareto["policies"]["d_plat"][-1]["fraction_of_full_gain"] == pytest.approx(1.0)
    assert (
        pareto["policies"]["d_plat"][1]["total_delta_cp"]
        > pareto["policies"]["random"][1]["total_delta_cp"]
    )

    report = run_interp27_analysis(
        records_50m_by_match={MATCH50M_1_ID: recs_proc, MATCH50M_2_ID: recs_haar},
        records_1m_by_match={
            MATCH1M_1_ID: recs_proc,
            MATCH1M_2_ID: recs_proc,
            MATCH1M_3_ID: recs_haar,
        },
        sampled_50m_records=recs_proc,
        sampled_1m_records=recs_proc,
        latent_50m_by_fen4=latent_map,
        latent_1m_by_fen4=latent_map,
        n_boot=50,
        seed=27,
    )
    summary = build_compact_interp27_summary(report)
    assert report["repo_root"] == "."
    assert report["hygiene_passed"] is True
    assert summary["repo_root"] == "."
    assert not verify_no_forbidden_paths(report)
    assert not verify_no_nan_inf(report)
    assert not verify_no_forbidden_paths(summary)
    assert not verify_no_nan_inf(summary)
