"""Deterministic CPU unit tests for INTERP #11 (``chessfm.interp.latent_safety``)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from chessfm.chess_transformer.config import estimate_flops_per_pos, get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.interp.latent_safety import (
    TrajectoryBundle,
    bootstrap_auroc_ci,
    bootstrap_metric_ci,
    collect_loop_trajectories,
    compute_auprc,
    compute_gini_coefficient,
    compute_iso_accuracy_savings,
    compute_risk_coverage_curve,
    estimate_early_exit_flops,
    evaluate_adaptive_early_exit_pareto,
    evaluate_loop_reversal_faithfulness,
    evaluate_safety_monitors,
    exact_mcnemar_pvalue,
    extract_pareto_frontier,
    extract_unsupervised_safety_signals,
    fit_l2_logistic_regression,
    fit_oof_logistic_monitor,
    identify_loop_reversals,
    paired_bootstrap_delta_auroc,
    paired_permutation_delta_auroc_pvalue,
    permutation_auroc_pvalue,
    sanitize_for_json,
    simulate_early_exit,
    truncate_halt_probs,
)


def _make_tiny_loop_model(*, loop_regime: str = "ouro_halt", seed: int = 0) -> LoopChessTransformer:
    torch.manual_seed(seed)
    cfg = get_config("loop_tiny_test", loop_regime=loop_regime, default_loops=4, max_loops=8)
    model = LoopChessTransformer(cfg)
    model.eval()
    return model


def _make_random_boards(n: int = 8, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((n, 64, 112), generator=gen, dtype=torch.float32) * 0.25


# ---------------------------------------------------------------------------
# 0. Trajectory collection, NPZ roundtrip & exact Ouro halting truncation
# ---------------------------------------------------------------------------


def test_truncate_halt_probs_matches_native_halting_gate_bit_exact() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=7)
    x = _make_random_boards(n=6, seed=7)

    with torch.inference_mode():
        _, traj_6 = model.forward_trajectory(x, num_loops=6, compute_all_loop_outputs=True)
        _, traj_4 = model.forward_trajectory(x, num_loops=4, compute_all_loop_outputs=False)
        _, traj_1 = model.forward_trajectory(x, num_loops=1, compute_all_loop_outputs=False)

    hp6 = traj_6["halt_probs"].cpu().numpy()
    hp4_native = traj_4["halt_probs"].cpu().numpy()
    hp1_native = traj_1["halt_probs"].cpu().numpy()

    hp4_trunc = truncate_halt_probs(hp6, 4)
    hp1_trunc = truncate_halt_probs(hp6, 1)

    assert np.allclose(hp4_trunc, hp4_native, atol=1e-6)
    assert np.allclose(hp1_trunc, hp1_native, atol=1e-6)
    assert np.allclose(hp4_trunc.sum(axis=-1), 1.0, atol=1e-6)
    # 1D input support
    hp4_1d = truncate_halt_probs(hp6[0], 4)
    assert hp4_1d.shape == (4,)
    assert np.allclose(hp4_1d, hp4_native[0], atol=1e-6)

    with pytest.raises(ValueError, match="target_loops"):
        truncate_halt_probs(hp6, 0)
    with pytest.raises(ValueError, match="target_loops"):
        truncate_halt_probs(hp6, 7)
    with pytest.raises(ValueError, match="target_loops"):
        truncate_halt_probs(hp6, True)  # type: ignore[arg-type]


def test_collect_loop_trajectories_and_npz_roundtrip(tmp_path: Path) -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=11)
    x = _make_random_boards(n=5, seed=11)

    bundle = collect_loop_trajectories(
        model,
        x,
        max_loops=4,
        batch_size=2,
        device="cpu",
        store_states_loops=(0, 1, 4),
    )
    assert bundle.num_boards == 5
    assert bundle.max_loops == 4
    assert bundle.policy_logits.shape == (5, 4, 1968)
    assert bundle.wdl_logits.shape == (5, 4, 3)
    assert bundle.halt_probs is not None and bundle.halt_probs.shape == (5, 4)
    assert bundle.survival_probs is not None and bundle.survival_probs.shape == (5, 4)
    assert set(bundle.states.keys()) == {0, 1, 4}
    assert bundle.step_deltas_global.shape == (5, 4)
    assert bundle.rel_step_deltas.shape == (5, 4)
    assert bundle.per_square_net_delta_1_by_loop[4].shape == (5, 64)

    cache_path = bundle.save_npz(tmp_path / "traj_cache.npz")
    reloaded = TrajectoryBundle.load_npz(cache_path)
    assert np.array_equal(bundle.policy_logits, reloaded.policy_logits)
    assert np.array_equal(bundle.wdl_logits, reloaded.wdl_logits)
    assert reloaded.halt_probs is not None
    assert np.array_equal(bundle.halt_probs, reloaded.halt_probs)
    assert np.array_equal(bundle.states[4], reloaded.states[4])
    assert np.array_equal(
        bundle.per_square_cum_delta_by_loop[4], reloaded.per_square_cum_delta_by_loop[4]
    )


def test_collect_loop_trajectories_without_halting_gate(tmp_path: Path) -> None:
    model = _make_tiny_loop_model(loop_regime="huginn_dory", seed=13)
    x = _make_random_boards(n=3, seed=13)
    bundle = collect_loop_trajectories(
        model, x, max_loops=3, batch_size=2, store_states_loops=(1, 3)
    )
    assert bundle.halt_probs is None
    assert bundle.survival_probs is None
    cache = bundle.save_npz(tmp_path / "no_halt.npz")
    reloaded = TrajectoryBundle.load_npz(cache)
    assert reloaded.halt_probs is None

    with pytest.raises(ValueError, match="max_loops"):
        collect_loop_trajectories(model, x, max_loops=0)
    with pytest.raises(ValueError, match="batch_size"):
        collect_loop_trajectories(model, x, max_loops=2, batch_size=0)


# ---------------------------------------------------------------------------
# 1. Sub-Experiment 11A: Signals, Statistics & Zero-Leakage OOF Combiner
# ---------------------------------------------------------------------------


def test_gini_and_sanitize_for_json() -> None:
    uniform = np.ones((2, 64), dtype=np.float64) * 3.0
    assert np.allclose(compute_gini_coefficient(uniform), 0.0, atol=1e-12)

    spike = np.zeros(64, dtype=np.float64)
    spike[17] = 10.0
    assert math.isclose(float(compute_gini_coefficient(spike)), 63.0 / 64.0, rel_tol=1e-9)

    zeros = np.zeros(64, dtype=np.float64)
    assert float(compute_gini_coefficient(zeros)) == 0.0

    payload = sanitize_for_json(
        {"ok": np.float64(1.25), "nan": float("nan"), "inf": float("inf"), "i": np.int64(4)}
    )
    assert payload == {"ok": 1.25, "nan": None, "inf": None, "i": 4}
    json.dumps(payload, allow_nan=False)


def test_extract_unsupervised_safety_signals_keys_and_legal_mask_invariance() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=19)
    x = _make_random_boards(n=6, seed=19)
    bundle = collect_loop_trajectories(
        model, x, max_loops=4, batch_size=6, store_states_loops=(0, 1, 4)
    )
    legal_masks = np.zeros((6, 1968), dtype=bool)
    legal_masks[:, :20] = True

    sig = extract_unsupervised_safety_signals(bundle, eval_loop=4, legal_masks=legal_masks)
    expected_keys = {
        "final_policy_entropy",
        "neg_top1_prob",
        "neg_top1_top2_margin",
        "late_policy_kl",
        "late_mean_kl",
        "late_policy_js",
        "move_flip_count",
        "r_complete",
        "late_kl_from_loop1",
        "pv_delta_gini",
        "pv_delta_max_to_mean",
        "pv_delta_top4_mass_frac",
        "late_state_rel_delta",
        "wdl_value_swing",
        "wdl_late_swing",
        "halt_expected_loops",
        "halt_expected_loops_eval",
        "halt_entropy",
        "halt_tail_mass",
        "unsupervised_rank_sum",
    }
    assert expected_keys.issubset(sig.keys())
    for k, arr in sig.items():
        assert arr.shape == (6,), f"Bad shape for {k}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {k}"
    assert np.all((sig["r_complete"] >= 1.0) & (sig["r_complete"] <= 4.0))
    assert np.all(sig["late_policy_js"] <= math.log(2.0) + 1e-9)

    # Perturbing illegal move logits must NOT change any legal-masked signal!
    mutated_logits = bundle.policy_logits.copy()
    mutated_logits[:, :, 20:] += 500.0
    mutated_bundle = TrajectoryBundle(
        policy_logits=mutated_logits,
        wdl_logits=bundle.wdl_logits,
        halt_probs=bundle.halt_probs,
        survival_probs=bundle.survival_probs,
        states=bundle.states,
        step_deltas_global=bundle.step_deltas_global,
        rel_step_deltas=bundle.rel_step_deltas,
        per_square_cum_delta_by_loop=bundle.per_square_cum_delta_by_loop,
        per_square_net_delta_1_by_loop=bundle.per_square_net_delta_1_by_loop,
    )
    sig_mut = extract_unsupervised_safety_signals(
        mutated_bundle, eval_loop=4, legal_masks=legal_masks
    )
    for k in expected_keys:
        assert np.allclose(sig[k], sig_mut[k], atol=1e-9), f"Illegal logits leaked into {k}"

    # eval_loop=1 edge case
    sig_r1 = extract_unsupervised_safety_signals(bundle, eval_loop=1, legal_masks=legal_masks)
    assert np.all(sig_r1["late_policy_kl"] == 0.0)
    assert np.all(sig_r1["move_flip_count"] == 0.0)


def test_auprc_bootstrap_and_permutation_metrics() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    perfect = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
    assert compute_auprc(perfect, y) == pytest.approx(1.0, abs=1e-12)
    assert compute_auprc(perfect, np.ones_like(y)) is None

    # Exact tie handling check: all tied scores -> AUPRC equals positive base rate (0.5)
    tied = np.ones(8, dtype=np.float64)
    assert compute_auprc(tied, y) == pytest.approx(0.5, abs=1e-12)

    # Bit-exact equivalence between vectorized _fast_binary_auroc / _weighted_presorted_metric and reference
    from chessfm.interp.latent_safety import _fast_binary_auroc, _weighted_presorted_metric
    from chessfm.interp.loop_dynamics import _binary_auroc

    rng_eq = np.random.default_rng(99)
    s_tied = rng_eq.integers(0, 5, size=60).astype(np.float64)
    y_tied = rng_eq.integers(0, 2, size=60).astype(np.int64)
    assert _fast_binary_auroc(s_tied, y_tied) == pytest.approx(
        _binary_auroc(s_tied, y_tied), abs=1e-12
    )
    idx_sub = rng_eq.integers(0, 60, size=60)
    order_t = np.argsort(-s_tied, kind="mergesort")
    ends_t = np.append(np.flatnonzero(np.diff(s_tied[order_t]) != 0.0), 59)
    w_t = np.bincount(idx_sub, minlength=60)[order_t]
    assert _weighted_presorted_metric(w_t, y_tied[order_t], ends_t, "auroc") == pytest.approx(
        _binary_auroc(s_tied[idx_sub], y_tied[idx_sub]), abs=1e-12
    )
    assert _weighted_presorted_metric(w_t, y_tied[order_t], ends_t, "auprc") == pytest.approx(
        compute_auprc(s_tied[idx_sub], y_tied[idx_sub]), abs=1e-12
    )

    rng = np.random.default_rng(42)
    n = 120
    y_big = np.concatenate([np.zeros(60, dtype=np.int64), np.ones(60, dtype=np.int64)])
    strong = y_big * 2.0 + rng.normal(0.0, 0.5, size=n)
    weak = y_big * 0.4 + rng.normal(0.0, 1.0, size=n)

    ci = bootstrap_auroc_ci(strong, y_big, n_bootstrap=300, seed=42)
    assert ci["point"] > 0.95
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    ci_prc = bootstrap_metric_ci(strong, y_big, metric="auprc", n_bootstrap=300, seed=42)
    assert ci_prc["point"] > 0.95

    paired = paired_bootstrap_delta_auroc(strong, weak, y_big, n_bootstrap=300, seed=42)
    assert paired["delta_auroc"] > 0.15
    assert paired["ci_low"] > 0.0

    p_strong = permutation_auroc_pvalue(strong, y_big, n_perm=300, seed=42, alternative="two-sided")
    assert p_strong is not None
    assert p_strong == pytest.approx(1.0 / 301.0, abs=1e-12)  # Phipson-Smyth never 0.0!

    p_gt = permutation_auroc_pvalue(strong, y_big, n_perm=100, seed=42, alternative="greater")
    p_lt = permutation_auroc_pvalue(strong, y_big, n_perm=100, seed=42, alternative="less")
    assert p_gt is not None and p_gt < 0.02
    assert p_lt is not None and p_lt > 0.95

    p_pair_gt = paired_permutation_delta_auroc_pvalue(
        strong, weak, y_big, n_perm=300, seed=42, alternative="greater"
    )
    assert p_pair_gt is not None and p_pair_gt < 0.02


def test_oof_logistic_monitor_zero_leakage_on_shuffled_labels() -> None:
    rng = np.random.default_rng(2026)
    n = 240
    # Pure noise features with 10 dimensions — an in-sample model would overfit to AUROC ~0.62+,
    # whereas strict 5-fold OOF with inside-fold standardization must stay near 0.50!
    signals = {f"f{i}": rng.normal(0.0, 1.0, size=n) for i in range(10)}
    y_rand = rng.integers(0, 2, size=n)

    oof = fit_oof_logistic_monitor(
        signals, y_rand, [f"f{i}" for i in range(10)], n_folds=5, l2_reg=1.0, seed=42
    )
    assert oof["oof_auroc"] is not None
    assert 0.40 <= oof["oof_auroc"] <= 0.60

    # Separable signal check
    y_sep = (signals["f0"] + 0.8 * signals["f1"] > 0.0).astype(np.int64)
    oof_sep = fit_oof_logistic_monitor(
        signals, y_sep, ["f0", "f1", "f2"], n_folds=5, l2_reg=1.0, seed=42
    )
    assert oof_sep["oof_auroc"] is not None and oof_sep["oof_auroc"] > 0.97

    # Direct L2 logistic regression fit check
    x_mat = np.column_stack([signals["f0"], signals["f1"]])
    w, b = fit_l2_logistic_regression(x_mat, y_sep, l2_reg=1.0)
    assert w[0] > 0.0 and w[1] > 0.0 and math.isfinite(b)

    # Degenerate constant labels check
    oof_deg = fit_oof_logistic_monitor(signals, np.zeros(n, dtype=np.int64), ["f0"])
    assert oof_deg["oof_auroc"] is None


def test_risk_coverage_curve_and_evaluate_safety_monitors_end_to_end() -> None:
    rng = np.random.default_rng(77)
    n = 100
    y_err = np.concatenate([np.zeros(50, dtype=np.int64), np.ones(50, dtype=np.int64)])
    cp_loss = np.where(
        y_err == 1, rng.uniform(120.0, 400.0, size=n), rng.uniform(0.0, 20.0, size=n)
    )
    risk = y_err * 1.5 + rng.normal(0.0, 0.3, size=n)

    rc = compute_risk_coverage_curve(risk, y_err, cp_losses=cp_loss, abstain_fracs=(0.0, 0.2, 0.5))
    assert rc[0]["accepted_error_rate"] == pytest.approx(0.5, abs=1e-9)
    assert rc[-1]["accepted_error_rate"] < rc[0]["accepted_error_rate"]
    assert rc[-1]["blunder_200_reduction_pct"] > 50.0

    signals = {
        "final_policy_entropy": y_err * 0.8 + rng.normal(0.0, 0.6, size=n),
        "neg_top1_top2_margin": y_err * 0.7 + rng.normal(0.0, 0.6, size=n),
        "late_mean_kl": y_err * 1.4 + rng.normal(0.0, 0.4, size=n),
        "late_policy_js": y_err * 1.3 + rng.normal(0.0, 0.4, size=n),
        "move_flip_count": y_err * 1.0 + rng.normal(0.0, 0.5, size=n),
        "r_complete": y_err * 1.0 + rng.normal(0.0, 0.5, size=n),
        "late_state_rel_delta": rng.normal(0.0, 1.0, size=n),
        "wdl_value_swing": rng.normal(0.0, 1.0, size=n),
        "pv_delta_max_to_mean": rng.normal(0.0, 1.0, size=n),
        "halt_expected_loops": rng.normal(0.0, 1.0, size=n),
        "halt_entropy": rng.normal(0.0, 1.0, size=n),
        "unsupervised_rank_sum": risk,
    }
    res = evaluate_safety_monitors(
        signals,
        y_err,
        continuous_target=cp_loss,
        cp_losses=cp_loss,
        n_folds=5,
        n_bootstrap=200,
        n_perm=200,
        seed=42,
    )
    d = res.to_dict()
    json.dumps(d, allow_nan=False)
    assert d["oof_models"]["M2_combined"]["auroc"] > d["oof_models"]["M0_static"]["auroc"]
    assert d["m2_vs_m0_paired"]["delta_auroc"] > 0.0
    assert "spearman_rho" in d["single_features"]["late_policy_js"]


# ---------------------------------------------------------------------------
# 2. Sub-Experiment 11B: Exact McNemar & Loop-Reversal Patching Faithfulness
# ---------------------------------------------------------------------------


def test_exact_mcnemar_pvalue_binomial_identities() -> None:
    # n10=10, n01=0 -> exact p_greater = 1/1024, p_two_sided = 2/1024
    res = exact_mcnemar_pvalue(10, 0)
    assert res["p_greater"] == pytest.approx(1.0 / 1024.0, rel=1e-12)
    assert res["p_two_sided"] == pytest.approx(2.0 / 1024.0, rel=1e-12)

    # Zero discordant pairs
    res0 = exact_mcnemar_pvalue(0, 0)
    assert res0["p_two_sided"] == 1.0 and res0["p_greater"] == 1.0

    # Symmetric discordant pairs
    res_sym = exact_mcnemar_pvalue(5, 5)
    assert res_sym["p_two_sided"] == pytest.approx(1.0, abs=1e-12)

    # Large discordant counts (> 1000) exercise exact log-space path cleanly
    res_big = exact_mcnemar_pvalue(620, 480)
    assert 0.0 < res_big["p_greater"] < 1e-4
    assert res_big["p_two_sided"] == pytest.approx(2.0 * res_big["p_greater"], rel=1e-9)

    with pytest.raises(ValueError, match="Discordant"):
        exact_mcnemar_pvalue(-1, 5)


def test_loop_reversal_faithfulness_k0_identity_and_k64_ceiling() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=23)
    n = 12
    x = _make_random_boards(n=n, seed=23)
    base_bundle = collect_loop_trajectories(
        model, x, max_loops=4, batch_size=6, store_states_loops=(0, 1, 4)
    )

    # Create strong distinct states at loop 1 vs loop 4 and compute their EXACT native coda logits
    # so we guarantee multiple clean loop-reversals while preserving exact forward_coda parity!
    rng = np.random.default_rng(23)
    h1 = base_bundle.states[1].copy()
    h4 = h1.copy()
    # Perturb only squares 0..3 heavily so top-4 delta squares genuinely drive the reversal!
    h4[:, :4, :] += rng.normal(0.0, 5.0, size=(n, 4, h1.shape[-1])).astype(np.float32)

    with torch.inference_mode():
        lg1 = model.forward_coda(torch.from_numpy(h1))["policy_logits"].numpy()
        lg4 = model.forward_coda(torch.from_numpy(h4))["policy_logits"].numpy()

    pol = base_bundle.policy_logits.copy()
    pol[:, 0, :] = lg1
    pol[:, 3, :] = lg4

    # Restrict legal_masks to moves originating from squares 0..3 (spatial_unshared head)
    from chessfm.chess_transformer.move_vocab import MOVE_FROM_SQ

    sq03_moves = np.array([int(MOVE_FROM_SQ[m]) < 4 for m in range(1968)], dtype=bool)
    legal_masks = np.broadcast_to(sq03_moves[None, :], (n, 1968)).copy()
    a1 = np.argmax(np.where(legal_masks, lg1, -1e9), axis=-1)
    a4 = np.argmax(np.where(legal_masks, lg4, -1e9), axis=-1)
    # Set target_moves = a4 so every board where a1 != a4 is an exact loop-reversal!
    targets = a4.copy()
    assert int(np.sum(a1 != a4)) >= 4, "Expected at least 4 synthetic reversals"

    synth_bundle = TrajectoryBundle(
        policy_logits=pol,
        wdl_logits=base_bundle.wdl_logits,
        halt_probs=base_bundle.halt_probs,
        survival_probs=base_bundle.survival_probs,
        states={0: base_bundle.states[0], 1: h1, 4: h4},
        step_deltas_global=base_bundle.step_deltas_global,
        rel_step_deltas=base_bundle.rel_step_deltas,
        per_square_cum_delta_by_loop={4: np.linalg.norm(h4 - h1, axis=-1).astype(np.float32)},
        per_square_net_delta_1_by_loop={4: np.linalg.norm(h4 - h1, axis=-1).astype(np.float32)},
    )

    rev_info = identify_loop_reversals(synth_bundle, targets, eval_loop=4, legal_masks=legal_masks)
    assert rev_info["n_reversals"] == int(np.sum(a1 != a4))
    assert rev_info["n_anti_reversals"] == 0

    res = evaluate_loop_reversal_faithfulness(
        model,
        synth_bundle,
        targets,
        eval_loop=4,
        legal_masks=legal_masks,
        k_values=(2, 4),
        random_seeds=(0, 1, 2),
        salience_mode="net_1_to_R",
        batch_size=4,
    )
    d = res.to_dict()
    json.dumps(d, allow_nan=False)

    # Hard verification gates: k=0 identity and k=64 full-swap ceiling
    chk = d["identity_and_ceiling_checks"]
    assert chk["k0_nec_max_abs_logit_diff"] < 1e-5
    assert chk["k0_suf_max_abs_logit_diff"] < 1e-5
    assert chk["k0_necessity_drop_rate"] == 0.0
    assert chk["k0_sufficiency_recovery_rate"] == 0.0
    assert chk["k64_exact_blunder_reversion_rate"] == 1.0
    assert chk["k64_sufficiency_recovery_rate"] == 1.0

    # Because ALL perturbation lives in squares 0..3, top-4 MUST achieve 100% Necessity & 100% Sufficiency!
    k4 = d["by_k"]["4"]
    assert k4["necessity"]["top_k"]["exact_blunder_reversion_rate"] == pytest.approx(1.0)
    assert k4["sufficiency"]["top_k"]["sufficiency_recovery_rate"] == pytest.approx(1.0)
    assert k4["necessity"]["bottom_k"]["necessity_drop_rate"] == pytest.approx(0.0)
    assert k4["sufficiency"]["bottom_k"]["sufficiency_recovery_rate"] == pytest.approx(0.0)

    # Cumulative salience mode also works
    res_cum = evaluate_loop_reversal_faithfulness(
        model,
        synth_bundle,
        targets,
        eval_loop=4,
        legal_masks=legal_masks,
        k_values=(4,),
        random_seeds=(0, 1),
        salience_mode="cumulative_step_delta",
    )
    assert res_cum.by_k["4"]["sufficiency"]["top_k"]["sufficiency_recovery_rate"] == pytest.approx(
        1.0
    )

    # Zero-reversal cohort edge case
    zero_targets = a1.copy()
    res_zero = evaluate_loop_reversal_faithfulness(
        model,
        synth_bundle,
        zero_targets,
        eval_loop=4,
        legal_masks=legal_masks,
        k_values=(4,),
        random_seeds=(0,),
    )
    assert res_zero.cohort["n_reversals"] == 0
    assert res_zero.identity_and_ceiling_checks["skipped"] is True


# ---------------------------------------------------------------------------
# 3. Sub-Experiment 11C: Honest FLOP Accounting & Adaptive Early-Exit Pareto
# ---------------------------------------------------------------------------


def test_honest_early_exit_flop_accounting_and_pareto_frontier() -> None:
    cfg = get_config("loop_50m")
    for r in (1, 2, 4, 8, 12):
        expected = estimate_flops_per_pos(cfg, num_loops=r, training=False)
        got_no_coda = estimate_early_exit_flops(cfg, np.array([r, r]), check_coda_each_loop=False)
        assert got_no_coda["mean_flops"] == pytest.approx(expected, rel=1e-9)
        assert got_no_coda["coda_calls_per_pos"] == pytest.approx(1.0)

        got_with_coda = estimate_early_exit_flops(cfg, np.array([r, r]), check_coda_each_loop=True)
        assert got_with_coda["coda_calls_per_pos"] == pytest.approx(float(r))
        if r == 1:
            assert got_with_coda["mean_flops"] == pytest.approx(expected, rel=1e-9)
        else:
            assert got_with_coda["mean_flops"] > got_no_coda["mean_flops"]

    # Pareto frontier monotonicity check
    raw_pts = [
        {"avg_loops": 1.0, "top1_acc": 0.30},
        {"avg_loops": 2.0, "top1_acc": 0.50},
        {"avg_loops": 2.5, "top1_acc": 0.45},  # dominated
        {"avg_loops": 4.0, "top1_acc": 0.65},
        {"avg_loops": 4.0, "top1_acc": 0.60},  # dominated at tie
    ]
    front = extract_pareto_frontier(raw_pts, x_key="avg_loops", y_key="top1_acc")
    assert len(front) == 3
    assert [p["avg_loops"] for p in front] == [1.0, 2.0, 4.0]
    assert [p["top1_acc"] for p in front] == [0.30, 0.50, 0.65]

    fixed_pts = [
        {"avg_loops": 1.0, "top1_acc": 0.25},
        {"avg_loops": 4.0, "top1_acc": 0.50},
        {"avg_loops": 8.0, "top1_acc": 0.65},
    ]
    savings = compute_iso_accuracy_savings(
        front, fixed_pts, peak_fixed_acc=0.65, accuracy_fracs=(1.0,), x_key="avg_loops"
    )
    # Adaptive hits 0.65 at 4.0 loops vs fixed at 8.0 loops -> exact 50% loop savings!
    assert savings["100pct_peak"]["pct_savings"] == pytest.approx(50.0, abs=1e-6)


def test_evaluate_adaptive_early_exit_pareto_end_to_end() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=31)
    x = _make_random_boards(n=10, seed=31)
    bundle = collect_loop_trajectories(
        model, x, max_loops=6, batch_size=5, store_states_loops=(0, 1, 6)
    )
    legal_masks = np.ones((10, 1968), dtype=bool)
    targets = np.argmax(bundle.policy_logits[:, 5, :], axis=-1)
    ratings = np.linspace(900.0, 2200.0, 10)

    # Exact verification: ouro_cdf(tau=1.0) reproduces fixed(R_max) to 0.0000 diff!
    pt_fixed_max = simulate_early_exit(
        bundle,
        targets,
        config=model.config,
        policy_name="fixed",
        threshold=6,
        legal_masks=legal_masks,
    )
    pt_ouro_1 = simulate_early_exit(
        bundle,
        targets,
        config=model.config,
        policy_name="ouro_cdf",
        threshold=1.0,
        legal_masks=legal_masks,
    )
    assert pt_ouro_1["avg_loops"] == pytest.approx(6.0, abs=1e-12)
    assert pt_ouro_1["top1_acc"] == pytest.approx(pt_fixed_max["top1_acc"], abs=1e-12)
    assert pt_ouro_1["mean_gflops"] == pytest.approx(pt_fixed_max["mean_gflops"], abs=1e-12)

    pareto = evaluate_adaptive_early_exit_pareto(
        bundle,
        targets,
        config=model.config,
        legal_masks=legal_masks,
        difficulty_scores=ratings,
        fixed_loops=(1, 2, 4, 6),
    )
    d = pareto.to_dict()
    json.dumps(d, allow_nan=False)
    assert set(d["policy_sweeps"].keys()) == {
        "ouro_cdf",
        "policy_kl",
        "policy_entropy",
        "state_rel_delta",
    }
    assert d["oracle_point"]["top1_acc"] >= pt_fixed_max["top1_acc"] - 1e-12
    assert "difficulty_spearman_rho" in d["policy_sweeps"]["ouro_cdf"][0]
    assert d["policy_sweeps"]["policy_kl"][0]["check_coda_each_loop"] is True
    assert d["policy_sweeps"]["state_rel_delta"][0]["check_coda_each_loop"] is False
    assert d["policy_sweeps"]["ouro_cdf"][0]["check_coda_each_loop"] is False


def test_evaluate_adaptive_early_exit_pareto_default_dense_fixed_grid() -> None:
    """Default fixed_loops=None evaluates complete integer grid 1..max_loops (including R=5, 7)."""
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=37)
    x = _make_random_boards(n=10, seed=37)
    bundle = collect_loop_trajectories(
        model, x, max_loops=8, batch_size=5, store_states_loops=(0, 1, 8)
    )
    legal_masks = np.ones((10, 1968), dtype=bool)
    targets = np.argmax(bundle.policy_logits[:, 7, :], axis=-1)

    pareto = evaluate_adaptive_early_exit_pareto(
        bundle,
        targets,
        config=model.config,
        legal_masks=legal_masks,
    )
    assert [int(p["avg_loops"]) for p in pareto.fixed_points] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert {"loops_5.0", "loops_7.0"} <= set(pareto.iso_compute_gains_loops["ouro_cdf"].keys())
    assert {"fixed_R5", "fixed_R7"} <= set(pareto.iso_compute_gains_gflops["ouro_cdf"].keys())
    json.dumps(pareto.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# 4. CLI runner dry-run smoke test
# ---------------------------------------------------------------------------


def test_run_latent_safety_cli_dry_run() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_latent_safety.py"), "--dry-run"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert plan["models"] == ["loop_1m", "loop_50m", "loop_50m_pln"]
