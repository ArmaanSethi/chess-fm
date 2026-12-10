"""Unit tests for INTERP #29: Full-Population OOS CV & Mechanistic Decomposition."""

from __future__ import annotations

import math

import numpy as np
import pytest

from chessfm.interp.interp25 import PlatosPlyRecord
from chessfm.interp.interp29 import (
    CV_RETENTION_FRACTIONS,
    CV_SIGNAL_NAMES,
    assign_opening_pair_folds,
    build_compact_interp29_summary,
    compute_mechanistic_quartile_decomposition,
    evaluate_opening_pair_cv,
    evaluate_override_population_baseline,
    run_interp29_analysis,
    spearman_with_permutation_p,
    two_sample_permutation_test_mean_diff,
)


def _make_override_record(
    idx: int,
    pair_idx: int,
    *,
    cp_loss_native: float,
    cp_loss_played: float,
    policy_entropy: float = 1.5,
) -> PlatosPlyRecord:
    return PlatosPlyRecord(
        match_id="test_match",
        game_id=f"test_match:pair{pair_idx}:r1.1",
        pair_idx=pair_idx,
        round_str="1.1",
        ply_idx=idx,
        arm="grafted",
        mover_is_white=(idx % 2 == 0),
        phase="middlegame",
        pre_fen4=f"fen4_{idx}",
        v_before_mover_cp=0.0,
        v_after_played_mover_cp=-cp_loss_played,
        v_after_native_mover_cp=-cp_loss_native,
        is_contested=True,
        triggered=True,
        policy_entropy=policy_entropy,
        native_move_uci="e2e4",
        played_move_uci="d2d4",
        overrode_move=True,
        cp_loss_native=cp_loss_native,
        cp_loss_played=cp_loss_played,
        delta_cp_override=cp_loss_native - cp_loss_played,
        delta_eval_raw=cp_loss_native - cp_loss_played,
        donor_calls=1,
        elapsed_ms=10.0,
    )


def _build_synthetic_cohort(
    n_pairs: int = 25, per_pair: int = 4, *, signal_slope: float = 1.0, seed: int = 7
) -> tuple[list[PlatosPlyRecord], dict[str, dict[str, float]]]:
    rng = np.random.default_rng(seed)
    recs: list[PlatosPlyRecord] = []
    sigs: dict[str, dict[str, float]] = {}
    idx = 0
    for p in range(n_pairs):
        for _ in range(per_pair):
            s_move = float(rng.uniform(0.1, 1.0))
            # Higher s_move -> higher rescue (positive delta_cp), lower s_move -> collateral
            if signal_slope * s_move > 0.65:
                cp_nat, cp_play = 220.0, 20.0  # rescue (+200 cp)
            elif signal_slope * s_move < 0.35:
                cp_nat, cp_play = 20.0, 180.0  # collateral (-160 cp)
            else:
                cp_nat, cp_play = 40.0, 30.0  # mild gain (+10 cp)
            rec = _make_override_record(
                idx,
                p,
                cp_loss_native=cp_nat,
                cp_loss_played=cp_play,
                policy_entropy=float(rng.uniform(0.5, 2.5)),
            )
            recs.append(rec)
            sigs[rec.pre_fen4] = {
                "d_plat_move_sq": s_move,
                "d_plat_global": float(rng.uniform(0.1, 1.0)),
                "d_plat_max": float(rng.uniform(0.2, 1.2)),
                "d_haar_move_sq": float(rng.uniform(0.5, 1.5)),
            }
            idx += 1
    return recs, sigs


def test_assign_opening_pair_folds_balanced_and_deterministic() -> None:
    pairs = list(range(50))
    f1 = assign_opening_pair_folds(pairs, n_folds=5, seed=29)
    f2 = assign_opening_pair_folds(pairs, n_folds=5, seed=29)
    assert f1 == f2
    assert len(f1) == 50
    counts = [sum(1 for v in f1.values() if v == k) for k in range(5)]
    assert counts == [10, 10, 10, 10, 10]

    with pytest.raises(ValueError):
        assign_opening_pair_folds([0, 1], n_folds=5)


def test_two_sample_permutation_and_spearman() -> None:
    a = np.array([100.0, 110.0, 120.0, 130.0, 140.0])
    b = np.array([-50.0, -40.0, -30.0, -20.0, -10.0])
    res = two_sample_permutation_test_mean_diff(a, b, n_perm=500, seed=29)
    assert math.isclose(res["obs_diff"], 150.0, rel_tol=1e-9)
    assert res["p_two_sided"] < 0.02
    assert res["p_one_sided_gt"] < 0.01

    x = np.arange(20, dtype=np.float64)
    y = 2.0 * x + 1.0
    sp = spearman_with_permutation_p(x, y, n_perm=500, seed=29)
    assert math.isclose(sp["rho"], 1.0, abs_tol=1e-12)
    assert sp["p_two_sided"] < 0.01

    # Constant array edge case
    sp_const = spearman_with_permutation_p(np.ones(10), y[:10], n_perm=100, seed=29)
    assert sp_const["rho"] == 0.0
    assert sp_const["p_two_sided"] == 1.0


def test_opening_pair_cv_zero_leakage_and_signal_recovery() -> None:
    recs, sigs = _build_synthetic_cohort(n_pairs=25, per_pair=4, signal_slope=1.0, seed=11)
    base = evaluate_override_population_baseline(recs, label="synth")
    assert base["n_overrides"] == 100
    assert base["n_opening_pairs"] == 25

    cv = evaluate_opening_pair_cv(
        recs,
        sigs,
        label="synth",
        retention_fractions=CV_RETENTION_FRACTIONS,
        signal_names=CV_SIGNAL_NAMES,
        n_folds=5,
        n_perm=300,
        seed=29,
    )
    assert cv["zero_pair_leakage_verified"] is True
    assert cv["fold_opening_pair_counts"] == [5, 5, 5, 5, 5]
    assert sum(cv["fold_override_counts"]) == 100

    # At q=1.0, every signal must match always-on total_delta_cp exactly
    for sig_name in CV_SIGNAL_NAMES:
        row_100 = cv["signals"][sig_name][-1]
        assert row_100["target_q"] == 1.0
        assert row_100["n_accepted"] == 100
        assert math.isclose(row_100["total_delta_cp"], base["total_delta_cp"], abs_tol=1e-9)

    # On synthetic data where d_plat_move_sq drives rescues, sub-100% d_plat_move_sq must beat always-on
    best_ms = cv["best_d_plat_move_sq_sub100"]
    assert best_ms["total_delta_cp"] > base["total_delta_cp"]
    assert best_ms["accepted_minus_rejected_diff_cp"] > 100.0
    assert best_ms["accepted_minus_rejected_perm_p_two_sided"] < 0.01
    assert best_ms["collateral_rate_150cp"] == 0.0


def test_mechanistic_quartile_decomposition_and_full_orchestrator() -> None:
    recs_50m, sigs_50m = _build_synthetic_cohort(n_pairs=25, per_pair=4, signal_slope=1.0, seed=1)
    recs_1m_m2, sigs_1m_m2 = _build_synthetic_cohort(
        n_pairs=25, per_pair=4, signal_slope=1.0, seed=2
    )
    recs_1m_m1, sigs_1m_m1 = _build_synthetic_cohort(
        n_pairs=25, per_pair=4, signal_slope=0.0, seed=3
    )
    # Prefix FEN4s for 1M M1 to avoid collision with 1M M2
    recs_1m_m1_pref = []
    sigs_1m: dict[str, dict[str, float]] = dict(sigs_1m_m2)
    for r in recs_1m_m1:
        new_fen = f"m1_{r.pre_fen4}"
        sigs_1m[new_fen] = sigs_1m_m1[r.pre_fen4]
        recs_1m_m1_pref.append(
            _make_override_record(
                r.ply_idx + 1000,
                r.pair_idx,
                cp_loss_native=r.cp_loss_native,
                cp_loss_played=r.cp_loss_played,
                policy_entropy=float(r.policy_entropy or 1.5),
            ).__class__(**{**r.__dict__, "pre_fen4": new_fen})
        )

    mech = compute_mechanistic_quartile_decomposition(
        recs_50m, sigs_50m, primary_signal="d_plat_move_sq", n_perm=300, seed=29
    )
    assert len(mech["quartiles"]) == 4
    assert sum(q["n_overrides"] for q in mech["quartiles"]) == 100
    assert mech["quartiles"][3]["mean_delta_cp"] > mech["quartiles"][0]["mean_delta_cp"]
    assert mech["q4_vs_q1_contrast"]["q4_minus_q1_collateral_rate_150cp"] < 0.0
    assert mech["spearman_vs_delta_cp"]["d_plat_move_sq"]["rho"] > 0.7

    report = run_interp29_analysis(
        overrides_50m_m1=recs_50m,
        signals_50m_by_fen4=sigs_50m,
        overrides_1m_m2=recs_1m_m2,
        overrides_1m_m1=recs_1m_m1_pref,
        signals_1m_by_fen4=sigs_1m,
        n_folds=5,
        n_perm=200,
        seed=29,
    )
    assert report["repo_root"] == "."
    assert report["hygiene_passed"] is True
    assert report["scale_invariance_comparison"]["law_status"] == "scale_invariant_positive"

    summary = build_compact_interp29_summary(report)
    assert summary["repo_root"] == "."
    assert summary["hygiene_passed"] is True
    assert "cohort_50m_m1" in summary
    assert "cohort_1m_m2" in summary
    assert "cohort_1m_m1" in summary
