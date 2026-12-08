"""Deterministic CPU unit tests for ``chessfm.interp.circuit_breaker``."""

from __future__ import annotations

import json

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import estimate_flops_per_pos, get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.mcts import MCTSConfig, UniformHeuristicBackend
from chessfm.interp.circuit_breaker import (
    DEFAULT_ESCALATION_BUDGETS,
    CalibrationRiskScorer,
    CircuitBreakerPolicy,
    CountingBackend,
    compute_oof_risk_scores,
    continue_loop_states_from_loop,
    decode_indices_to_ucis,
    decode_legal_top1_indices,
    estimate_mode_a_gflops,
    estimate_mode_b_gflops,
    evaluate_circuit_breaker_sweep,
    evaluate_online_calibrated_threshold_cv,
    extract_fast_pass_risk_signals,
    extract_top_caught_blunder_examples,
    paired_bootstrap_mean_diff_ci,
    resolve_coda_calls_for_signal,
    run_mode_a_live_circuit_breaker,
    run_mode_b_live_circuit_breaker,
    run_mode_b_mcts_for_boards,
    sample_random_budget_masks,
    select_topk_risk_mask,
    subset_permutation_pvalue,
)
from chessfm.interp.latent_safety import TrajectoryBundle, collect_loop_trajectories

SAMPLE_FENS: tuple[str, ...] = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P1b1/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 6 8",
    "3r2k1/pp3ppp/2p5/4P3/3P4/2P2N2/PP3PPP/R5K1 b - - 0 18",
)


def _make_tiny_loop_model(*, loop_regime: str = "ouro_halt", seed: int = 0) -> LoopChessTransformer:
    torch.manual_seed(seed)
    cfg = get_config("loop_tiny_test", loop_regime=loop_regime, default_loops=4, max_loops=12)
    model = LoopChessTransformer(cfg)
    model.eval()
    return model


def _encode_sample_boards(
    fens: tuple[str, ...] = SAMPLE_FENS,
) -> tuple[list[chess.Board], np.ndarray, np.ndarray]:
    boards = [chess.Board(f) for f in fens]
    planes = np.stack([encode_fen_mode0(f, flip_if_black=True) for f in fens], axis=0)
    masks = np.stack([legal_move_mask(b, flipped=(b.turn == chess.BLACK)) for b in boards], axis=0)
    return boards, planes, masks


# ---------------------------------------------------------------------------
# 1. Zero target leakage & strictly fast-pass signal extraction
# ---------------------------------------------------------------------------


def test_extract_fast_pass_risk_signals_zero_future_loop_leakage() -> None:
    """Mutating loops > fast_loop MUST leave every fast-pass risk signal bit-identical."""
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=11)
    _, planes, legal_masks = _encode_sample_boards()

    bundle_a = collect_loop_trajectories(
        model,
        planes,
        max_loops=8,
        batch_size=4,
        store_states_loops=(0, 1, 4, 8),
    )

    # Create a corrupted clone where EVERYTHING at r > 4 is wildly altered
    pol_b = bundle_a.policy_logits.copy()
    pol_b[:, 4:, :] = 999.0
    wdl_b = bundle_a.wdl_logits.copy()
    wdl_b[:, 4:, :] = -777.0
    halt_b = bundle_a.halt_probs.copy() if bundle_a.halt_probs is not None else None
    if halt_b is not None:
        # Redistribute probability mass strictly among loops > 4 while keeping loops 1..3 & sum(>=4) fixed
        tail = np.sum(halt_b[:, 3:], axis=-1)
        halt_b[:, 3:] = 0.0
        halt_b[:, 7] = tail
    rel_b = bundle_a.rel_step_deltas.copy()
    rel_b[:, 4:] = 12345.0
    states_b = dict(bundle_a.states)
    states_b[8] = np.full_like(states_b[8], 42.0)

    bundle_b = TrajectoryBundle(
        policy_logits=pol_b,
        wdl_logits=wdl_b,
        halt_probs=halt_b,
        survival_probs=bundle_a.survival_probs,
        states=states_b,
        step_deltas_global=bundle_a.step_deltas_global.copy(),
        rel_step_deltas=rel_b,
        per_square_cum_delta_by_loop=dict(bundle_a.per_square_cum_delta_by_loop),
        per_square_net_delta_1_by_loop=dict(bundle_a.per_square_net_delta_1_by_loop),
    )

    sig_a = extract_fast_pass_risk_signals(bundle_a, fast_loop=4, legal_masks=legal_masks)
    sig_b = extract_fast_pass_risk_signals(bundle_b, fast_loop=4, legal_masks=legal_masks)

    expected_keys = {
        "final_policy_entropy",
        "neg_top1_top2_margin",
        "late_policy_kl",
        "move_flip_count",
        "pv_delta_max_to_mean",
        "cb_static_rank_sum",
        "cb_zero_coda_composite",
        "cb_late2_composite",
        "cb_full_rank_sum",
        "halt_entropy",
    }
    assert expected_keys.issubset(sig_a.keys())
    assert set(sig_a.keys()) == set(sig_b.keys())
    for k in sig_a:
        assert np.allclose(sig_a[k], sig_b[k], atol=1e-12), f"Future-loop leak detected in {k}"

    with pytest.raises(ValueError, match="fast_loop"):
        extract_fast_pass_risk_signals(bundle_a, fast_loop=0)
    with pytest.raises(ValueError, match="fast_loop"):
        extract_fast_pass_risk_signals(bundle_a, fast_loop=9)


def test_resolve_coda_calls_for_signal() -> None:
    assert resolve_coda_calls_for_signal("final_policy_entropy", 8) == 1
    assert resolve_coda_calls_for_signal("cb_zero_coda_composite", 8) == 1
    assert resolve_coda_calls_for_signal("late_policy_kl", 8) == 2
    assert resolve_coda_calls_for_signal("late_policy_kl", 1) == 1
    assert resolve_coda_calls_for_signal("move_flip_count", 8) == 8
    assert resolve_coda_calls_for_signal("cb_full_rank_sum", 8) == 8
    with pytest.raises(ValueError, match="fast_loop"):
        resolve_coda_calls_for_signal("final_policy_entropy", 0)


def test_calibration_risk_scorer_and_oof_zero_test_peeking() -> None:
    rng = np.random.default_rng(7)
    n_cal, n_test = 80, 40
    y_cal = (rng.random(n_cal) < 0.35).astype(np.int64)
    y_test = (rng.random(n_test) < 0.35).astype(np.int64)

    cal_sig = {
        "final_policy_entropy": y_cal * 1.5 + rng.normal(0.0, 0.4, size=n_cal),
        "late_policy_kl": y_cal * 0.8 + rng.normal(0.0, 0.3, size=n_cal),
    }
    test_sig = {
        "final_policy_entropy": y_test * 1.5 + rng.normal(0.0, 0.4, size=n_test),
        "late_policy_kl": y_test * 0.8 + rng.normal(0.0, 0.3, size=n_test),
    }

    scorer = CalibrationRiskScorer(["final_policy_entropy", "late_policy_kl"], l2_reg=1.0)
    with pytest.raises(RuntimeError, match="fit"):
        scorer.score(test_sig)

    scorer.fit(cal_sig, y_cal)
    p1 = scorer.score(test_sig)
    # Test predictions depend strictly on test_sig, NEVER on y_test
    assert p1.shape == (n_test,)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    assert float(np.mean(p1[y_test == 1])) > float(np.mean(p1[y_test == 0]))

    # OOF risk scores match length and separate classes
    oof = compute_oof_risk_scores(
        cal_sig, y_cal, ["final_policy_entropy", "late_policy_kl"], n_folds=5, seed=42
    )
    assert oof["oof_probs"].shape == (n_cal,)
    assert oof["oof_auroc"] is not None and oof["oof_auroc"] > 0.85

    with pytest.raises(ValueError, match="non-empty"):
        CalibrationRiskScorer([])
    with pytest.raises(ValueError, match="None of"):
        CalibrationRiskScorer(["missing_feat"]).fit(cal_sig, y_cal)
    with pytest.raises(ValueError, match="length mismatch"):
        CalibrationRiskScorer(["final_policy_entropy"]).fit(cal_sig, y_cal[:-1])


# ---------------------------------------------------------------------------
# 2. CircuitBreakerPolicy budget monotonicity & online threshold mode
# ---------------------------------------------------------------------------


def test_select_topk_risk_mask_monotonicity_and_boundaries() -> None:
    scores = np.array([0.1, 0.9, 0.4, 0.9, 0.2, 0.7, 0.5, 0.8, 0.3, 0.6], dtype=np.float64)

    m0 = select_topk_risk_mask(scores, 0.0)
    m1 = select_topk_risk_mask(scores, 1.0)
    assert int(np.sum(m0)) == 0
    assert int(np.sum(m1)) == scores.size

    prev = m0
    for p in DEFAULT_ESCALATION_BUDGETS:
        cur = select_topk_risk_mask(scores, p)
        assert int(np.sum(cur)) == int(round(p * scores.size))
        # Strict nestedness: every board escalated at smaller budget stays escalated
        assert np.all(cur[prev]), f"Monotonicity violated at budget p={p}"
        prev = cur

    with pytest.raises(ValueError, match="non-empty"):
        select_topk_risk_mask([], 0.2)
    with pytest.raises(ValueError, match="budget_frac"):
        select_topk_risk_mask(scores, 1.5)


def test_circuit_breaker_policy_online_calibrated_threshold() -> None:
    calib = np.linspace(0.0, 1.0, 101)
    pol = CircuitBreakerPolicy(risk_name="final_policy_entropy", budget_frac=0.20)
    with pytest.raises(RuntimeError, match="threshold"):
        pol.should_escalate_single(0.5)

    tau = pol.fit_threshold_from_calibration(calib, budget_frac=0.20)
    assert 0.75 <= tau <= 0.85
    assert pol.should_escalate_single(0.95) is True
    assert pol.should_escalate_single(0.10) is False

    mask_online = pol.select_mask(calib)
    assert mask_online.dtype == bool
    assert 18 <= int(np.sum(mask_online)) <= 23

    # Boundary calibration budgets
    tau0 = pol.fit_threshold_from_calibration(calib, budget_frac=0.0)
    assert int(np.sum(pol.select_mask(calib))) == 0 and tau0 > 1.0
    tau1 = pol.fit_threshold_from_calibration(calib, budget_frac=1.0)
    assert int(np.sum(pol.select_mask(calib))) == calib.size and tau1 < 0.0

    with pytest.raises(ValueError, match="Specify at least one"):
        CircuitBreakerPolicy(budget_frac=None, threshold=None)
    with pytest.raises(ValueError, match="budget_frac"):
        CircuitBreakerPolicy(budget_frac=-0.1)


# ---------------------------------------------------------------------------
# 3. CountingBackend & exact FLOP accounting (Mode A + Mode B)
# ---------------------------------------------------------------------------


def test_counting_backend_exact_eval_tracking() -> None:
    base = UniformHeuristicBackend()
    cb = CountingBackend(base)
    boards, _, _ = _encode_sample_boards()

    p1, w1, m1 = cb.evaluate_batch(boards[:2])
    assert p1.shape == (2, 1968) and w1.shape == (2, 3) and m1.shape == (2,)
    assert cb.batch_calls == 1
    assert cb.positions_evaluated == 2

    cb.evaluate_batch(boards[2:5])
    assert cb.snapshot() == {"batch_calls": 2, "positions_evaluated": 5}
    assert cb.per_call_batch_sizes == [2, 3]

    cb.reset()
    assert cb.snapshot() == {"batch_calls": 0, "positions_evaluated": 0}
    assert cb.per_call_batch_sizes == []


def test_mode_a_and_mode_b_exact_flop_accounting() -> None:
    cfg_50m = get_config("loop_50m")
    mask = np.array([True, False, False, False, True, False, False, False, False, False])

    # Mode A: R=8 -> R=16 with 1-coda fast pass and state continuation
    fl_a = estimate_mode_a_gflops(
        cfg_50m,
        mask,
        fast_loop=8,
        escalated_loop=16,
        coda_calls_fast=1,
        resume_from_fast_state=True,
    )
    f_r8 = estimate_flops_per_pos(cfg_50m, num_loops=8, training=False) / 1e9
    assert np.isclose(fl_a["fast_gflops_per_pos"], f_r8, rtol=1e-9)
    # 50M has n_prelude=2, n_core=6, n_coda=2 -> R=8 is 52 layers, continuation adds 8*6 + 2 = 50 layers
    expected_ratio = 50.0 / 52.0
    assert np.isclose(fl_a["extra_gflops_if_escalated"] / f_r8, expected_ratio, rtol=1e-9)
    assert np.isclose(
        fl_a["mean_gflops"], f_r8 + 0.20 * fl_a["extra_gflops_if_escalated"], rtol=1e-9
    )

    # Fresh rerun costs strictly more than resuming from h_8
    fl_a_fresh = estimate_mode_a_gflops(
        cfg_50m,
        mask,
        fast_loop=8,
        escalated_loop=16,
        coda_calls_fast=1,
        resume_from_fast_state=False,
    )
    assert fl_a_fresh["extra_gflops_if_escalated"] > fl_a["extra_gflops_if_escalated"]

    # Mode A with fast_loop == escalated_loop has zero extra FLOPs
    fl_a_same = estimate_mode_a_gflops(cfg_50m, mask, fast_loop=8, escalated_loop=8)
    assert fl_a_same["mean_extra_gflops"] == 0.0

    # Mode B: exact CountingBackend neural evaluation accounting
    cfg_1m = get_config("loop_1m")
    f_1m_r8 = estimate_flops_per_pos(cfg_1m, num_loops=8, training=False) / 1e9
    nn_evals = np.array([16, 16, 16, 16, 12, 16, 16, 16, 16, 16], dtype=np.int64)

    fl_b_no_reuse = estimate_mode_b_gflops(
        cfg_1m, mask, nn_evals, fast_loop=8, coda_calls_fast=1, reuse_root_eval=False
    )
    # Escalated indices 0 (16 evals) and 4 (12 evals) -> mean extra evals = 28/10 = 2.8
    assert np.isclose(fl_b_no_reuse["mean_extra_nn_evals"], 2.8, rtol=1e-9)
    assert np.isclose(fl_b_no_reuse["mean_total_nn_evals"], 3.8, rtol=1e-9)
    assert np.isclose(fl_b_no_reuse["mean_gflops"], 3.8 * f_1m_r8, rtol=1e-9)

    fl_b_reuse = estimate_mode_b_gflops(
        cfg_1m, mask, nn_evals, fast_loop=8, coda_calls_fast=1, reuse_root_eval=True
    )
    # Reusing root saves 1 eval on each of the 2 escalated positions -> mean extra = 26/10 = 2.6
    assert np.isclose(fl_b_reuse["mean_extra_nn_evals"], 2.6, rtol=1e-9)

    with pytest.raises(ValueError, match="Require 1 <= fast_loop"):
        estimate_mode_a_gflops(cfg_50m, mask, fast_loop=8, escalated_loop=6)
    with pytest.raises(ValueError, match="coda_calls_fast"):
        estimate_mode_a_gflops(cfg_50m, mask, fast_loop=4, escalated_loop=8, coda_calls_fast=5)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_mode_b_gflops(cfg_1m, mask, -nn_evals)


# ---------------------------------------------------------------------------
# 4. Bit-exact loop continuation & synthetic end-to-end Mode A + Mode B
# ---------------------------------------------------------------------------


def test_continue_loop_states_from_loop_matches_full_trajectory_bit_exact() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=3)
    _, planes, _ = _encode_sample_boards()

    full_12 = collect_loop_trajectories(
        model,
        planes,
        max_loops=12,
        batch_size=3,
        store_states_loops=(0, 4, 8, 12),
    )

    cont = continue_loop_states_from_loop(
        model,
        full_12.states[4],
        full_12.states[0],
        start_loop=4,
        target_loops=(4, 8, 12),
        batch_size=2,
        device="cpu",
    )

    for r in (4, 8, 12):
        assert np.allclose(cont[r]["policy_logits"], full_12.policy_logits[:, r - 1, :], atol=1e-5)
        assert np.allclose(cont[r]["wdl_logits"], full_12.wdl_logits[:, r - 1, :], atol=1e-5)
        assert np.allclose(cont[r]["states"], full_12.states[r], atol=1e-5)

    # Non-Markovian regime raises cleanly
    gs_model = _make_tiny_loop_model(loop_regime="gram_schmidt", seed=5)
    with pytest.raises(ValueError, match="non-Markovian"):
        continue_loop_states_from_loop(
            gs_model, full_12.states[4], full_12.states[0], start_loop=4, target_loops=(8,)
        )


def test_mode_a_live_circuit_breaker_matches_sweep_bit_exact() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=17)
    _, planes, legal_masks = _encode_sample_boards()

    policy = CircuitBreakerPolicy(risk_name="cb_zero_coda_composite", budget_frac=0.33)
    live = run_mode_a_live_circuit_breaker(
        model,
        planes,
        policy=policy,
        legal_masks=legal_masks,
        fast_loop=4,
        escalated_loop=8,
        batch_size=3,
        device="cpu",
    )
    assert int(np.sum(live["escalated_mask"])) == 2

    # Compare against offline full-trajectory sweep
    full_8 = collect_loop_trajectories(
        model, planes, max_loops=8, batch_size=3, store_states_loops=(0, 1, 4, 8)
    )
    sig = extract_fast_pass_risk_signals(full_8, fast_loop=4, legal_masks=legal_masks)
    expected_mask = select_topk_risk_mask(sig["cb_zero_coda_composite"], 0.33)
    fast_moves = decode_legal_top1_indices(full_8.policy_logits[:, 3, :], legal_masks)
    esc_moves = decode_legal_top1_indices(full_8.policy_logits[:, 7, :], legal_masks)
    expected_final = np.where(expected_mask, esc_moves, fast_moves)

    assert np.array_equal(live["escalated_mask"], expected_mask)
    assert np.array_equal(live["fast_moves"], fast_moves)
    assert np.array_equal(live["final_moves"], expected_final)


def test_mode_b_live_circuit_breaker_only_searches_flagged_boards() -> None:
    model = _make_tiny_loop_model(loop_regime="ouro_halt", seed=23)
    boards, planes, legal_masks = _encode_sample_boards()

    policy = CircuitBreakerPolicy(risk_name="final_policy_entropy", budget_frac=0.33)
    mcts_cfg = MCTSConfig(nodes=8, batch_size=4, gumbel_noise=False, seed=42)

    live = run_mode_b_live_circuit_breaker(
        model,
        boards,
        planes,
        legal_masks,
        policy=policy,
        mcts_config=mcts_cfg,
        fast_loop=4,
        batch_size=3,
        device="cpu",
        backend=UniformHeuristicBackend(),
    )

    mask = live["escalated_mask"]
    assert int(np.sum(mask)) == 2
    # Strictly ZERO MCTS neural evals on unflagged boards!
    assert np.all(live["mcts_nn_evals"][~mask] == 0)
    assert np.all(live["mcts_nn_evals"][mask] >= 1)
    assert int(np.sum(live["mcts_nn_evals"])) == live["total_mcts_nn_evals"]

    # Every returned move is legal on its board
    for board, mv_uci in zip(boards, live["final_moves_uci"], strict=True):
        assert chess.Move.from_uci(mv_uci) in board.legal_moves
    # Unflagged boards keep exact fast-pass move
    for i in range(len(boards)):
        if not mask[i]:
            assert live["final_moves_uci"][i] == live["fast_moves_uci"][i]

    # Direct run_mode_b_mcts_for_boards matches live moves when given same mask
    direct = run_mode_b_mcts_for_boards(
        boards, UniformHeuristicBackend(), mcts_config=mcts_cfg, mask=mask
    )
    for i in np.flatnonzero(mask):
        assert direct["moves_uci"][int(i)] == live["final_moves_uci"][int(i)]
        assert direct["nn_evals"][int(i)] == live["mcts_nn_evals"][int(i)]


# ---------------------------------------------------------------------------
# 5. Fair Baselines, 20-Seed Random Seeding, Oracle Ceilings & Statistical Rigor
# ---------------------------------------------------------------------------


def test_random_budget_masks_deterministic_and_exact_k() -> None:
    m1 = sample_random_budget_masks(50, 10, n_seeds=20, base_seed=777)
    m2 = sample_random_budget_masks(50, 10, n_seeds=20, base_seed=777)
    assert len(m1) == 20
    for a, b in zip(m1, m2, strict=True):
        assert np.array_equal(a, b)
        assert int(np.sum(a)) == 10
    # Different seeds produce distinct subsets
    assert not np.array_equal(m1[0], m1[1])


def test_circuit_breaker_sweep_statistical_rigor_and_oracle_bounds() -> None:
    """Construct a synthetic benchmark where high risk correlates strongly with true blunders."""
    rng = np.random.default_rng(123)
    n = 100
    # 25 true catastrophic blunders (250 cp fast -> 10 cp escalated), 75 clean (5 cp -> 5 cp)
    is_blunder = np.zeros(n, dtype=bool)
    is_blunder[:25] = True

    fast_cp = np.where(is_blunder, 250.0, 5.0)
    esc_cp = np.where(is_blunder, 10.0, 5.0)
    fast_corr = ~is_blunder
    esc_corr = np.ones(n, dtype=bool)

    # Strong unsupervised risk signal (higher on blunders)
    risk_strong = np.where(is_blunder, 2.0, 0.2) + rng.normal(0.0, 0.25, size=n)
    fast_gf = np.full(n, 0.05, dtype=np.float64)
    extra_gf = np.full(n, 0.75, dtype=np.float64)

    res = evaluate_circuit_breaker_sweep(
        risk_strong,
        risk_name="synthetic_risk",
        fast_correct=fast_corr,
        esc_correct=esc_corr,
        fast_gflops=fast_gf,
        extra_gflops_if_escalated=extra_gf,
        fast_cp_losses=fast_cp,
        esc_cp_losses=esc_cp,
        fast_sf_match=fast_corr,
        esc_sf_match=esc_corr,
        budgets=(0.0, 0.20, 0.30, 1.0),
        n_random_seeds=20,
        n_bootstrap=500,
        n_perm=1000,
        seed=42,
    )
    payload = res.to_dict()
    # Must serialize strictly without NaN/Inf
    json.dumps(payload, allow_nan=False)

    assert payload["always_fast"]["blunder_200_count"] == 25
    assert payload["always_escalated"]["blunder_200_count"] == 0

    row_20 = [r for r in payload["by_budget"] if abs(r["budget_frac"] - 0.20) < 1e-9][0]
    cb20 = row_20["circuit_breaker"]
    rand20 = row_20["random_equal_budget"]
    ora_gain = row_20["oracle_best_gain"]

    # Circuit breaker dramatically beats equal-budget random escalation at p=20%
    assert cb20["mean_cp_loss"] < rand20["mean_cp_loss_mean"]
    assert cb20["blunder_200_rate"] < rand20["blunder_200_rate_mean"]
    assert (
        cb20["blunder_200_red_pp_per_extra_gflop"]
        > rand20["blunder_200_red_pp_per_extra_gflop_mean"]
    )
    # Strict permutation p-value detects true superiority vs random
    assert row_20["stats"]["cb_vs_random_mean_cp_loss_perm_p"] < 0.01
    assert row_20["stats"]["cb_vs_random_blunder_200_perm_p"] < 0.01
    # Paired bootstrap 95% CI for CB - Random mean CP loss is strictly negative
    assert row_20["stats"]["cb_vs_random_mean_cp_loss"]["ci_high"] < 0.0
    # Oracle best-gain strictly bounds Circuit Breaker (<= mean_cp_loss, >= top1_acc)
    assert ora_gain["mean_cp_loss"] <= cb20["mean_cp_loss"] + 1e-12
    assert ora_gain["top1_acc"] >= cb20["top1_acc"] - 1e-12

    # Online k-fold calibrated threshold check achieves strong blunder reduction near 20% budget
    online = evaluate_online_calibrated_threshold_cv(
        risk_strong,
        fast_correct=fast_corr,
        esc_correct=esc_corr,
        fast_gflops=fast_gf,
        extra_gflops_if_escalated=extra_gf,
        fast_cp_losses=fast_cp,
        esc_cp_losses=esc_cp,
        target_budget=0.20,
        n_folds=5,
        seed=42,
    )
    assert 0.10 <= online["achieved_escalation_rate"] <= 0.30
    assert online["metrics"]["mean_cp_loss"] < payload["always_fast"]["mean_cp_loss"]


def test_subset_permutation_pvalue_and_bootstrap_edge_cases() -> None:
    fast = np.array([100.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    esc = np.zeros_like(fast)
    best_mask = np.array([True, True, False, False, False, False, False, False])
    p_sig = subset_permutation_pvalue(
        fast, esc, best_mask, lower_is_better=True, n_perm=500, seed=7
    )
    assert p_sig < 0.08

    # All-false or all-true mask returns p = 1.0
    assert subset_permutation_pvalue(fast, esc, np.zeros_like(best_mask), n_perm=100) == 1.0
    assert subset_permutation_pvalue(fast, esc, np.ones_like(best_mask), n_perm=100) == 1.0
    # Identical fast/esc returns p = 1.0
    assert subset_permutation_pvalue(esc, esc, best_mask, n_perm=100) == 1.0

    ci0 = paired_bootstrap_mean_diff_ci(esc, fast, n_bootstrap=0)
    assert ci0["ci_low"] is None and ci0["delta"] < 0.0


def test_extract_top_caught_blunder_examples_and_decode_ucis() -> None:
    boards, _, _ = _encode_sample_boards()
    fens = [b.fen() for b in boards]
    fast_moves = [next(iter(b.legal_moves)).uci() for b in boards]
    esc_moves = [list(b.legal_moves)[-1].uci() for b in boards]
    fast_cp = np.array([10.0, 320.0, 5.0, 480.0, 150.0, 20.0])
    esc_cp = np.array([10.0, 15.0, 5.0, 0.0, 20.0, 20.0])
    risks = np.array([0.1, 0.92, 0.2, 0.98, 0.85, 0.3])

    examples = extract_top_caught_blunder_examples(
        fens,
        fast_moves,
        esc_moves,
        fast_cp,
        esc_cp,
        risks,
        budget_frac=0.50,
        top_k=2,
        min_fast_cp_loss=100.0,
        phases=["opening"] * len(fens),
        sf_best_ucis=esc_moves,
        sf_root_cps=[50.0] * len(fens),
        signals={"final_policy_entropy": risks},
        per_square_deltas=np.ones((len(fens), 64), dtype=np.float32),
        per_loop_ucis=[[m] * 4 for m in fast_moves],
    )
    assert len(examples) == 2
    assert examples[0]["index"] == 3 and examples[0]["cp_saved"] == pytest.approx(480.0)
    assert examples[1]["index"] == 1 and examples[1]["cp_saved"] == pytest.approx(305.0)
    assert len(examples[0]["per_square_delta_64"]) == 64
    assert "final_policy_entropy" in examples[0]["telemetry"]
    json.dumps(examples, allow_nan=False)

    # Verify decode_indices_to_ucis length guard
    with pytest.raises(ValueError, match="length mismatch"):
        decode_indices_to_ucis([0, 1], [False])


def test_puzzle_mode_sweep_without_cp_losses() -> None:
    rng = np.random.default_rng(99)
    n = 60
    fast_corr = np.ones(n, dtype=bool)
    fast_corr[:15] = False
    esc_corr = np.ones(n, dtype=bool)
    risk = np.where(~fast_corr, 3.0, 0.5) + rng.normal(0.0, 0.2, size=n)

    res = evaluate_circuit_breaker_sweep(
        risk,
        risk_name="cb_wdl_entropy_rank_sum",
        fast_correct=fast_corr,
        esc_correct=esc_corr,
        fast_gflops=np.full(n, 0.1),
        extra_gflops_if_escalated=np.full(n, 0.1),
        budgets=(0.0, 0.25, 1.0),
        n_random_seeds=20,
        n_bootstrap=300,
        n_perm=500,
        seed=12,
    )
    d = res.to_dict()
    row_25 = d["by_budget"][1]
    assert row_25["circuit_breaker"]["top1_acc"] > row_25["random_equal_budget"]["top1_acc_mean"]
    assert row_25["stats"]["cb_vs_random_top1_acc_perm_p"] < 0.01
    assert row_25["oracle_best_gain"]["top1_acc"] >= row_25["circuit_breaker"]["top1_acc"] - 1e-12
    assert "mean_cp_loss" not in row_25["circuit_breaker"]
