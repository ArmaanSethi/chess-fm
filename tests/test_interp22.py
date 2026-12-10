"""Comprehensive unit tests for INTERP #22 (Gap G6 & Gap G1 audit primitives)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import numpy as np
import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.data_generation.phase_sampler import normalize_board_fen
from chessfm.interp.interp22 import (
    K4_CANONICAL_REGIMES,
    ORTHO_TOL_STRICT,
    CheckpointSpec,
    analyze_regime_trajectory_geometry,
    bootstrap_mean_ci,
    classify_trajectory_geometry_regime,
    compute_cp_loss_deltas,
    compute_jacobian_spectrum_and_horizon,
    decode_legal_top1_uci,
    default_checkpoint_specs,
    discover_local_checkpoints,
    encode_fens_and_masks,
    evaluate_pairwise_regime_alignment,
    extract_model_trajectory_states,
    load_checkpoint_from_spec,
    make_disjoint_fen_split,
    paired_permutation_mean_diff_test,
    run_loop_order_perturbation_suite,
    run_loop_skip_ablation,
    stratify_quiet_vs_sharp_positions,
    two_sample_permutation_diff_test,
)

SAMPLE_FENS: list[str] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "r1bqkbnr/1ppp1ppp/p1n5/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 1 4",
]


class _AnalyticLinearLoopedModel(nn.Module):
    """Exact linear looped model ``h_{r+1} = h_r @ A^T`` for Jacobian verification.

    Because the same matrix ``A`` acts on each square independently across ``(S, D)``,
    the full ``(S*D) x (S*D)`` Jacobian is block-diagonal ``I_S kron A``:
    - Exact spectral norm: ``sigma_1(A)``
    - Exact Frobenius norm: ``sqrt(S) * ||A||_F``
    - Exact lag-k Frobenius norm: ``sqrt(S) * ||A^k||_F``
    """

    def __init__(self, mat_a: torch.Tensor, *, seq_len: int = 4) -> None:
        super().__init__()
        self.register_buffer("mat_a", mat_a.float())
        d = int(mat_a.shape[0])
        self.seq_len = int(seq_len)
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.in_proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.in_proj.weight)

    def forward_prelude(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(x)

    def forward_core_step(
        self, h: torch.Tensor, e: torch.Tensor, loop_idx: int = 0
    ) -> torch.Tensor:
        del e, loop_idx
        return torch.matmul(h, self.mat_a.T)

    def forward_coda(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"policy_logits": h.mean(dim=1)}


# ---------------------------------------------------------------------------
# 1. Analytic Jacobian Spectrum & Transport Horizon Exactness
# ---------------------------------------------------------------------------


def test_jacobian_spectrum_matches_analytic_singular_values() -> None:
    torch.manual_seed(7)
    d = 8
    seq_len = 4
    # Construct A = U diag(sigmas) V^T with well-separated top singular value
    q1, _ = torch.linalg.qr(torch.randn(d, d))
    q2, _ = torch.linalg.qr(torch.randn(d, d))
    sigmas = torch.tensor([3.75, 1.50, 1.00, 0.80, 0.60, 0.40, 0.25, 0.10], dtype=torch.float32)
    mat_a = q1 @ torch.diag(sigmas) @ q2.T

    model = _AnalyticLinearLoopedModel(mat_a, seq_len=seq_len).eval()
    x = torch.randn(6, seq_len, d)
    is_sharp = np.array([False, False, False, True, True, True], dtype=bool)

    res = compute_jacobian_spectrum_and_horizon(
        model,
        x,
        num_loops=4,
        is_sharp=is_sharp,
        num_power_iters=14,
        num_hutchinson_probes=24,
        compute_full_transport_matrix=True,
        batch_size=3,
        n_bootstrap=100,
        n_permutations=200,
        seed=123,
    )

    true_sigma1 = float(sigmas[0].item())
    true_frob = math.sqrt(seq_len) * float(torch.linalg.norm(mat_a, ord="fro").item())
    true_lyap = math.log(true_sigma1)
    true_stable_rank = (true_frob**2) / (true_sigma1**2)

    est_sigma1 = res["overall_summary"]["mean_spectral_norm"]["mean"]
    est_lyap = res["overall_summary"]["lyapunov_exponent"]["mean"]
    est_frob = res["per_loop_frob_norm_mean"][0]["mean"]
    est_sr = res["overall_summary"]["mean_stable_rank"]["mean"]

    assert abs(est_sigma1 - true_sigma1) / true_sigma1 < 1e-3
    assert abs(est_lyap - true_lyap) < 1e-3
    assert abs(est_frob - true_frob) / true_frob < 0.12
    assert abs(est_sr - true_stable_rank) / true_stable_rank < 0.25
    assert res["power_iter_max_rel_residual"] < 1e-3

    # Verify directional gain matches exact ||(I kron A) d_hat||_2 to < 1e-5
    with torch.no_grad():
        h0 = model.forward_prelude(x)
        h1 = model.forward_core_step(h0, h0, loop_idx=0)
        d0 = h1 - h0
        d0_unit = d0 / d0.flatten(1).norm(dim=-1).view(-1, 1, 1)
        exact_dir_gain = float(torch.matmul(d0_unit, mat_a.T).flatten(1).norm(dim=-1).mean().item())
    assert abs(res["per_loop_directional_gain_mean"][0] - exact_dir_gain) < 1e-5

    # Verify quiet_vs_sharp hypothesis tests & Holm-Bonferroni properties
    qvs = res["quiet_vs_sharp"]
    assert qvs["num_quiet"] == 3 and qvs["num_sharp"] == 3
    for metric_name, test_dict in qvs["tests"].items():
        p_raw = test_dict["perm_p_two_sided"]
        p_adj = qvs["holm_adjusted_perm_p_two_sided"][metric_name]
        assert 0.0 <= p_raw <= p_adj <= 1.0

    # Also test fast non-full-matrix branch (lag from r=0 only)
    res_fast = compute_jacobian_spectrum_and_horizon(
        model,
        x[:2],
        num_loops=3,
        num_power_iters=4,
        num_hutchinson_probes=4,
        compute_full_transport_matrix=False,
        batch_size=2,
        n_bootstrap=20,
        n_permutations=50,
        seed=99,
    )
    assert res_fast["compute_full_transport_matrix"] is False
    assert res_fast["overall_summary"]["effective_transport_horizon"]["mean"] > 0.0


def test_jacobian_validation_errors() -> None:
    dense = ChessTransformer(get_config("tiny_test")).eval()
    x = torch.randn(2, 64, 112)
    with pytest.raises(ValueError, match="looped model"):
        compute_jacobian_spectrum_and_horizon(dense, x, num_loops=2)

    looped = LoopChessTransformer(get_config("loop_tiny_test")).eval()
    with pytest.raises(ValueError, match="num_loops"):
        compute_jacobian_spectrum_and_horizon(looped, x, num_loops=1)
    with pytest.raises(ValueError, match="num_power_iters"):
        compute_jacobian_spectrum_and_horizon(looped, x, num_loops=2, num_power_iters=0)
    with pytest.raises(ValueError, match="num_hutchinson_probes"):
        compute_jacobian_spectrum_and_horizon(looped, x, num_loops=2, num_hutchinson_probes=0)


# ---------------------------------------------------------------------------
# 2. Part 22A: Exact Loop-Skip (Delta h_r = 0) & Loop-Order Perturbations
# ---------------------------------------------------------------------------


def test_loop_skip_ablation_autonomous_and_absorbing_zero_clamp() -> None:
    torch.manual_seed(42)
    model = LoopChessTransformer(get_config("loop_tiny_test")).eval()
    fens = SAMPLE_FENS[:4]
    x, masks = encode_fens_and_masks(fens)
    is_sharp = np.array([False, False, True, True], dtype=bool)

    res = run_loop_skip_ablation(
        model,
        x,
        masks,
        fens,
        num_loops=4,
        is_sharp=is_sharp,
        batch_size=2,
        n_bootstrap=40,
        seed=42,
    )

    # Autonomous weight-tied ouro_halt core: skipping any single loop gives identical h_{R-1}
    assert res["summary_curves"]["is_autonomous_skip_invariant"] is True
    assert res["summary_curves"]["propagated_skip_kl_range_across_loops"] < 1e-4

    # Bias-free ouro_halt core: clamping h=0 is an exact absorbing fixed point
    zc = res["absorbing_zero_clamp_comparison"]
    assert zc["is_absorbing_fixed_point"] is True
    assert zc["single_final_state_norm"] < 1e-5
    assert zc["single_vs_sustained_kl_gap"] < 1e-5

    # Every decoded UCI move under every condition is strictly legal on its chess board
    for uci, fen in zip(res["baseline_decoded_ucis"], fens, strict=True):
        assert chess.Move.from_uci(uci) in chess.Board(fen).legal_moves
    for r in range(1, 5):
        entry = res["propagated_skip_by_loop"][f"loop_{r}"]
        assert 0.0 <= entry["top1_flip_rate"] <= 1.0
        assert entry["kl_skip_to_full"]["mean"] >= 0.0
        assert "quiet_vs_sharp" in entry
        for uci, fen in zip(entry["decoded_ucis"], fens, strict=True):
            assert chess.Move.from_uci(uci) in chess.Board(fen).legal_moves


def test_loop_skip_ablation_non_autonomous_uploop_varies_across_loops() -> None:
    torch.manual_seed(11)
    cfg = get_config("loop_tiny_test", loop_regime="uploop_loopres")
    model = LoopChessTransformer(cfg).eval()
    # Set distinct per-loop residual scales so skipping loop 1 != skipping loop 3
    with torch.no_grad():
        assert model.loop_res_scales is not None
        assert model.loop_embed is not None
        model.loop_res_scales[0].fill_(0.2)
        model.loop_res_scales[1].fill_(1.0)
        model.loop_res_scales[2].fill_(2.5)
        model.loop_embed.weight.normal_(std=0.5)

    fens = SAMPLE_FENS[:2]
    x, masks = encode_fens_and_masks(fens)
    res = run_loop_skip_ablation(
        model, x, masks, fens, num_loops=3, batch_size=2, n_bootstrap=20, seed=11
    )
    assert res["summary_curves"]["propagated_skip_kl_range_across_loops"] > 1e-4
    assert res["summary_curves"]["is_autonomous_skip_invariant"] is False


def test_loop_order_perturbation_suite_and_additive_commutativity() -> None:
    torch.manual_seed(19)
    model = LoopChessTransformer(get_config("loop_tiny_test")).eval()
    fens = SAMPLE_FENS[:4]
    x, masks = encode_fens_and_masks(fens)
    is_sharp = np.array([False, False, True, True], dtype=bool)

    res = run_loop_order_perturbation_suite(
        model,
        x,
        masks,
        fens,
        num_loops=4,
        is_sharp=is_sharp,
        batch_size=2,
        n_bootstrap=40,
        n_permutations=100,
        seed=19,
    )

    assert res["additive_commutativity_max_l2_err"] < 1e-4
    assert len(res["double_delta_by_loop"]) == 4
    assert len(res["half_delta_by_loop"]) == 4
    assert "swap_loop1_loop4" in res["early_late_swaps"]
    assert "swap_loop2_loop3" in res["early_late_swaps"]

    holm = res["phase_ordering_tests"]["holm_adjusted_p_values"]
    assert set(holm.keys()) == {
        "double_early_vs_late_kl",
        "half_early_vs_late_kl",
        "double_vs_half_kl",
    }
    for p in holm.values():
        assert 0.0 <= p <= 1.0

    # Validation checks on dense model / bad num_loops
    dense = ChessTransformer(get_config("tiny_test")).eval()
    with pytest.raises(ValueError, match="looped model"):
        run_loop_skip_ablation(dense, x, masks, fens, num_loops=2)
    with pytest.raises(ValueError, match="looped model"):
        run_loop_order_perturbation_suite(dense, x, masks, fens, num_loops=2)
    with pytest.raises(ValueError, match="num_loops"):
        run_loop_skip_ablation(model, x, masks, fens, num_loops=1)
    with pytest.raises(ValueError, match="num_loops"):
        run_loop_order_perturbation_suite(model, x, masks, fens, num_loops=1)


# ---------------------------------------------------------------------------
# 3. Part 22B: 6-Regime Geometry & Disjoint-FEN CKA / Procrustes Alignment
# ---------------------------------------------------------------------------


def test_classify_trajectory_geometry_regime_all_branches() -> None:
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=2.0,
            mean_consecutive_delta_cosine=0.5,
            period2_energy_ratio=0.05,
            final_relative_delta=0.2,
            is_looped=False,
        )
        == "dense_feedforward"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.0,
            mean_consecutive_delta_cosine=0.1,
            period2_energy_ratio=0.05,
            final_relative_delta=0.2,
            is_looped=True,
        )
        == "hyperspherical_bounded"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.0,
            mean_consecutive_delta_cosine=-0.5,
            period2_energy_ratio=0.40,
            final_relative_delta=0.2,
            is_looped=True,
        )
        == "hyperspherical_oscillatory"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.5,
            mean_consecutive_delta_cosine=-0.3,
            period2_energy_ratio=0.35,
            final_relative_delta=0.2,
            is_looped=True,
        )
        == "sylvester_oscillatory"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.8,
            mean_consecutive_delta_cosine=0.65,
            period2_energy_ratio=0.05,
            final_relative_delta=0.2,
            is_looped=True,
        )
        == "ballistic_drift"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.2,
            mean_consecutive_delta_cosine=0.05,
            period2_energy_ratio=0.05,
            final_relative_delta=0.01,
            is_looped=True,
        )
        == "contractive_fixed_point"
    )
    assert (
        classify_trajectory_geometry_regime(
            norm_growth_ratio=1.1,
            mean_consecutive_delta_cosine=0.1,
            period2_energy_ratio=0.1,
            final_relative_delta=0.2,
            is_looped=True,
        )
        == "bounded_non_ballistic"
    )


def test_extract_trajectory_and_geometry_across_all_6_regimes_plus_dense() -> None:
    torch.manual_seed(5)
    fens = SAMPLE_FENS[:4]
    x, _ = encode_fens_and_masks(fens)

    configs = [
        ("ouro_halt", "concat", True),
        ("huginn_dory", "concat", True),
        ("huginn_dory", "ortho_inj", True),
        ("huginn_dory", "dory_ngpt", True),
        ("uploop_loopres", "concat", True),
        ("mor_expert_choice", "concat", True),
        ("none", "concat", False),
    ]
    for regime, inj, looped in configs:
        if looped:
            cfg = get_config("loop_tiny_test", loop_regime=regime, injection_type=inj)
            m: nn.Module = LoopChessTransformer(cfg).eval()
            expected_t = 4  # R=3 -> R+1=4
        else:
            cfg = get_config("tiny_test")
            m = ChessTransformer(cfg).eval()
            expected_t = cfg.n_layers + 1

        traj = extract_model_trajectory_states(m, x, num_loops=3, batch_size=2)
        assert traj.shape == (expected_t, 4, 64, cfg.d_model)
        geom = analyze_regime_trajectory_geometry(
            traj,
            model_id=f"test_{regime}_{inj}",
            loop_regime=regime,
            injection_type=inj,
            is_looped=looped,
            n_bootstrap=30,
            seed=5,
        )
        assert math.isfinite(geom["norm_growth_ratio"]["mean"])
        assert -1.0 <= geom["mean_consecutive_delta_cosine"]["mean"] <= 1.0
        assert 0.0 <= geom["period2_energy_ratio"] <= 1.0


def test_disjoint_fen_split_prevents_leakage() -> None:
    # Duplicate board position with different move counters must stay in the same split
    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 4 12",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    ]
    fit_idx, eval_idx = make_disjoint_fen_split(fens, fit_fraction=0.5, seed=7)
    fit_keys = {normalize_board_fen(fens[i]) for i in fit_idx}
    eval_keys = {normalize_board_fen(fens[i]) for i in eval_idx}
    assert fit_keys.isdisjoint(eval_keys)
    assert len(fit_idx) + len(eval_idx) == len(fens)
    # Indices 0 and 1 share normalized board FEN -> must lie on the same side
    assert (0 in fit_idx) == (1 in fit_idx)


def test_pairwise_regime_alignment_procrustes_exact_isometry_and_cross_dim() -> None:
    rng = np.random.default_rng(42)
    n_boards = 8
    fens = SAMPLE_FENS[:n_boards]
    d1, d2 = 16, 24

    x_base = rng.normal(size=(n_boards, 64, d1))
    # Model B is an exact orthogonal rotation + global scale + shift of Model A
    q_rot, _ = np.linalg.qr(rng.normal(size=(d1, d1)))
    x_rot = 2.3 * (x_base @ q_rot) + rng.normal(size=(1, 1, d1))
    # Model C embeds Model A isometrically into a larger dimension d2 > d1
    q_embed, _ = np.linalg.qr(rng.normal(size=(d2, d1)))  # (d2, d1) orthonormal cols
    x_wide = 1.5 * (x_base @ q_embed.T) + rng.normal(size=(1, 1, d2))

    report = evaluate_pairwise_regime_alignment(
        {"model_a": x_base, "model_b": x_rot, "model_c_wide": x_wide},
        fens,
        fit_fraction=0.5,
        ortho_tol=ORTHO_TOL_STRICT,
        n_bootstrap=60,
        n_permutations=200,
        seed=42,
    )

    assert report["num_models"] == 3
    assert report["num_pairs"] == 3
    assert report["disjoint_fen_verified"] is True
    assert report["all_orthogonality_pass"] is True
    assert report["max_orthogonality_error"] < ORTHO_TOL_STRICT

    # Exact isometry pair (model_a vs model_b) must have ~1.0 CKA and ~1.0 held-out Procrustes
    ab = report["pairs"]["model_a__vs__model_b"]
    assert ab["eval_board_linear_cka"] > 0.9999
    assert ab["eval_pooled_linear_cka"] > 0.9999
    assert ab["symmetric_eval_procrustes_cosine"] > 0.9999
    assert ab["symmetric_eval_procrustes_r2"] > 0.9999
    assert ab["a_to_b"]["orthogonality_error"] < ORTHO_TOL_STRICT
    assert ab["b_to_a"]["orthogonality_error"] < ORTHO_TOL_STRICT

    # Cross-dimensional pair (d1=16 vs d2=24) must also pass < 1e-12 semi-orthogonality
    ac = report["pairs"]["model_a__vs__model_c_wide"]
    assert ac["a_to_b"]["orthogonality_error"] < ORTHO_TOL_STRICT
    assert ac["b_to_a"]["orthogonality_error"] < ORTHO_TOL_STRICT
    assert ac["symmetric_eval_procrustes_cosine"] > 0.9999

    # Matrices are 3x3 symmetric with 1.0 diagonal
    cka_m = np.asarray(report["matrices"]["board_linear_cka"])
    assert cka_m.shape == (3, 3)
    assert np.allclose(cka_m, cka_m.T)
    assert np.allclose(np.diag(cka_m), 1.0)


# ---------------------------------------------------------------------------
# 4. Stratification, Stats, CP Loss, Discovery & Checkpoint Loader
# ---------------------------------------------------------------------------


def test_stratify_quiet_vs_sharp_positions_and_errors() -> None:
    rows = []
    gaps = [5, 2, 120, 300, 10, 450, 0, 250]
    for i, gap in enumerate(gaps):
        rows.append(
            {
                "fen": SAMPLE_FENS[i],
                "phase": "middlegame",
                "best_move": "e2e4",
                "top_moves": [
                    {"move": "e2e4", "eval_cp": 50 + gap},
                    {"move": "d2d4", "eval_cp": 50},
                ],
            }
        )
    split = stratify_quiet_vs_sharp_positions(rows, n_per_group=3)
    assert len(split.fens) == 6
    assert len(split.quiet_indices) == 3 and len(split.sharp_indices) == 3
    assert set(split.quiet_indices).isdisjoint(set(split.sharp_indices))
    assert split.quiet_gap_summary["max"] <= split.sharp_gap_summary["min"]
    assert split.gaps_cp[:3].tolist() == [0.0, 2.0, 5.0]
    assert split.gaps_cp[3:].tolist() == [250.0, 300.0, 450.0]

    with pytest.raises(ValueError, match="n_per_group"):
        stratify_quiet_vs_sharp_positions(rows, n_per_group=0)
    with pytest.raises(ValueError, match="Need at least"):
        stratify_quiet_vs_sharp_positions(rows[:2], n_per_group=2)


def test_stats_primitives_and_cp_loss_deltas() -> None:
    b_ci = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=500, seed=7)
    assert b_ci["ci_low"] <= b_ci["mean"] <= b_ci["ci_high"]
    b_single = bootstrap_mean_ci([3.5], n_resamples=100)
    assert b_single["mean"] == 3.5 and b_single["ci_low"] == 3.5

    # Clearly separated samples -> tiny p-value
    a = np.array([10.0, 11.0, 12.0, 10.5, 11.5, 12.5])
    b = np.array([1.0, 1.5, 2.0, 0.5, 1.2, 1.8])
    ts = two_sample_permutation_diff_test(a, b, n_permutations=1000, n_bootstrap=500, seed=7)
    assert ts["diff"] > 8.0
    assert ts["perm_p_two_sided"] < 0.01
    assert ts["mann_whitney_p_two_sided"] < 0.01

    ps = paired_permutation_mean_diff_test(a, b, n_permutations=1000, n_bootstrap=500, seed=7)
    assert ps["mean_diff"] > 8.0
    assert ps["p_two_sided"] < 0.05

    # CP loss deltas: unchanged = 0, top_moves fallback, lookup override, and unscored
    fens = SAMPLE_FENS[:4]
    top_cp = [
        {"e2e4": 50.0, "d2d4": 20.0},
        {"e7e5": 10.0, "c7c5": -40.0},
        {"g1f3": 80.0},
        {"a2a3": 0.0},
    ]
    cp_res = compute_cp_loss_deltas(
        baseline_ucis=["e2e4", "e7e5", "g1f3", "a2a3"],
        perturbed_ucis=["e2e4", "c7c5", "b1c3", "h2h3"],
        fens=fens,
        top_moves_cp=top_cp,
        move_cp_lookup={(fens[2], "b1c3"): 55.0},
    )
    # Board 0: 0.0 (unchanged); Board 1: +50.0 (from top_cp); Board 2: +25.0 (from lookup); Board 3: unscored
    assert cp_res["scored_count"] == 3
    assert cp_res["total_count"] == 4
    assert cp_res["per_board_cp_loss_delta"][0] == pytest.approx(0.0)
    assert cp_res["per_board_cp_loss_delta"][1] == pytest.approx(50.0)
    assert cp_res["per_board_cp_loss_delta"][2] == pytest.approx(25.0)
    assert cp_res["per_board_cp_loss_delta"][3] is None
    assert cp_res["mean_cp_loss_delta"] == pytest.approx(25.0)


def test_decode_legal_top1_uci_handles_black_and_white_turns() -> None:
    fens = SAMPLE_FENS[:4]  # alternates white/black
    _, masks = encode_fens_and_masks(fens)
    rng = np.random.default_rng(9)
    logits = rng.normal(size=masks.shape)
    idxs, ucis = decode_legal_top1_uci(logits, masks, fens)
    assert idxs.shape == (4,)
    for uci, fen in zip(ucis, fens, strict=True):
        board = chess.Board(fen)
        assert chess.Move.from_uci(uci) in board.legal_moves


def test_discover_and_load_checkpoint_from_spec(tmp_path: Path) -> None:
    # Build synthetic safetensors + .pt (with _orig_mod prefix) + stage A json report
    cfg_dory = get_config("loop_tiny_test", loop_regime="huginn_dory", injection_type="dory_ngpt")
    m_dory = LoopChessTransformer(cfg_dory).eval()
    st_rel = "checkpoints/tmp_dory/model.safetensors"
    st_path = tmp_path / st_rel
    st_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu() for k, v in m_dory.state_dict().items()}, str(st_path))

    rep_rel = "results/stage_a_sweeps/k4_dory.json"
    rep_path = tmp_path / rep_rel
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(
            {"total_steps": 800, "param_count": 123, "final_val_loss": 6.5, "final_val_top1": 0.14}
        ),
        encoding="utf-8",
    )

    cfg_dense = get_config("tiny_test")
    m_dense = ChessTransformer(cfg_dense).eval()
    pt_rel = "checkpoints/tmp_dense/model.pt"
    pt_path = tmp_path / pt_rel
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": {
                f"_orig_mod.{k}": v.detach().cpu() for k, v in m_dense.state_dict().items()
            }
        },
        pt_path,
    )

    specs = [
        CheckpointSpec(
            model_id="k4_dory_ngpt",
            label="Dory Tiny",
            group="stage_a_k4",
            preset="loop_tiny_test",
            loop_regime="huginn_dory",
            injection_type="dory_ngpt",
            relative_path=st_rel,
            stage_a_report_relpath=rep_rel,
        ),
        CheckpointSpec(
            model_id="prod_dense",
            label="Dense Tiny",
            group="prod",
            preset="tiny_test",
            loop_regime="none",
            injection_type="concat",
            relative_path=pt_rel,
        ),
        CheckpointSpec(
            model_id="k4_missing",
            label="Missing",
            group="stage_a_k4",
            preset="loop_tiny_test",
            loop_regime="ouro_halt",
            injection_type="concat",
            relative_path="checkpoints/missing.safetensors",
        ),
    ]

    disc = discover_local_checkpoints(tmp_path, specs=specs)
    assert disc["num_available"] == 2
    assert disc["available_model_ids"] == ["k4_dory_ngpt", "prod_dense"]
    assert disc["missing_model_ids"] == ["k4_missing"]
    assert disc["k4_coverage"]["present_k4_regimes"] == ["dory_ngpt"]
    assert disc["k4_coverage"]["per_regime"]["dory_ngpt"]["stage_a_val_top1"] == 0.14

    loaded_dory = load_checkpoint_from_spec(specs[0], tmp_path, device="cpu")
    loaded_dense = load_checkpoint_from_spec(specs[1], tmp_path, device="cpu")
    assert loaded_dory.config.injection_type == "dory_ngpt"
    assert loaded_dense.config.is_looped is False

    with pytest.raises(FileNotFoundError):
        load_checkpoint_from_spec(specs[2], tmp_path, device="cpu")

    # Canonical spec list includes all 6 K4 regimes
    canon = default_checkpoint_specs()
    k4_specs = [s for s in canon if s.group == "stage_a_k4"]
    assert len(k4_specs) == len(K4_CANONICAL_REGIMES) == 6


def test_procrustes_qr_fallback_exact_orthogonality(monkeypatch: pytest.MonkeyPatch) -> None:
    import chessfm.interp.interp22 as interp22_mod

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise np.linalg.LinAlgError("simulated dgesdd non-convergence")

    monkeypatch.setattr(interp22_mod, "fit_platos_key", _boom)

    rng = np.random.default_rng(1234)
    # Case 1: severely rank-deficient (N=16 < d=32) with huge dynamic range
    x_d_low = rng.normal(size=(16, 32)) * np.logspace(-5, 4, 32)
    q_rot, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    x_r_low = 2.0 * (x_d_low @ q_rot) + 0.5
    k_low = interp22_mod._fit_orthogonal_procrustes_safe(x_d_low, x_r_low)
    assert k_low.orthogonality_error < ORTHO_TOL_STRICT
    assert k_low.fit_cosine > 0.9999

    # Case 2: full-rank rectangular (N=64 >= d1=12, d2=20)
    x_d_rect = rng.normal(size=(64, 12))
    q_rect, _ = np.linalg.qr(rng.normal(size=(20, 12)))
    x_r_rect = 1.7 * (x_d_rect @ q_rect.T) - 0.3
    k_rect = interp22_mod._fit_orthogonal_procrustes_safe(x_d_rect, x_r_rect)
    assert k_rect.orthogonality_error < ORTHO_TOL_STRICT
    assert k_rect.fit_cosine > 0.9999
