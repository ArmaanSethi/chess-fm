"""Unit tests for looped interpretability diagnostics (loop_dynamics, jacobian_lens, __all__)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import chessfm.interp as interp_pkg
from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.interp import (
    analyze_sylvester_oscillation,
    classify_transport_regime,
    compare_quiet_vs_sharp_settling,
    compute_mor_tactical_alignment,
    compute_step_deltas,
    compute_virtual_unrolling_jacobians,
    detect_cyclic_fixed_points,
    loop_logit_lens,
    mann_whitney_u,
    spearman_rank_correlation,
    sustained_multi_loop_intervention,
)


def _tiny_loop_model(loop_regime: str = "huginn_dory", seed: int = 0) -> LoopChessTransformer:
    torch.manual_seed(seed)
    cfg = ChessTransformerConfig(
        name="interp_tiny_loop",
        n_layers=3,
        d_model=16,
        n_heads=2,
        d_ff=32,
        input_channels=16,
        smolgen_c_h=4,
        smolgen_d_g=8,
        smolgen_d_p=8,
        num_policy_moves=32,
        hl_gauss_bins=8,
        pv_horizon=2,
        loop_regime=loop_regime,
        injection_type="concat",
        n_prelude=1,
        n_core=1,
        n_coda=1,
        default_loops=4,
        max_loops=8,
        bptt_k=2,
        mor_schedule=(64, 32, 16, 8),
    )
    return LoopChessTransformer(cfg).eval()


# ---------------------------------------------------------------------------
# Public API exports verification
# ---------------------------------------------------------------------------


def test_interp_public_exports_all_116():
    expected_loop_platos_zg_13_14_15_and_16 = {
        "BlendedPolicyValueBackend",
        "CachedInferenceBackend",
        "CachedRawModelBackend",
        "CanonicalPuzzlePlies",
        "DEFAULT_RIDGE_LAMBDA_GRID",
        "LeafRecordingMCTSEngine",
        "PlatosKeyTransform",
        "PyTorchRawLogitBackend",
        "RawLogitBackend",
        "RidgeLinearTransform",
        "SwappedPolicyValueBackend",
        "TemperatureScaledBackend",
        "adjust_pairwise_contrasts_holm",
        "analytical_monitor_recall_curve",
        "analyze_sylvester_oscillation",
        "apply_uncertainty_gated_blend",
        "blend_square_states",
        "build_balanced_leaf_pool",
        "build_canonical_puzzle_plies",
        "build_oracle_pv_topk_masks",
        "calibrate_analytical_recall_model",
        "canonical_fen4",
        "canonical_fen5",
        "classify_mcts_leaf",
        "classify_move_motif",
        "classify_transport_regime",
        "collect_depth1_children_for_roots",
        "compare_conditions_on_subset",
        "compare_models_paired_13b",
        "compare_quiet_vs_sharp_settling",
        "compose_platos_key_chain",
        "compose_platos_keys",
        "compose_ridge_maps",
        "compute_aitken_acceleration",
        "compute_cross_scale_disagreement_monitor",
        "compute_dark_tactics_contingency",
        "compute_gap_recovery_pct",
        "compute_leaf_wdl_metrics",
        "compute_mor_tactical_alignment",
        "compute_move_agreement_summary",
        "compute_move_cp_loss_metrics",
        "compute_oof_rank_composite",
        "compute_orthogonality_error",
        "compute_pearson_correlation",
        "compute_per_square_loop_delta",
        "compute_platonic_disagreement_scores",
        "compute_policy_breadth_and_sharpness",
        "compute_rank_shift_summary",
        "compute_reconstruction_metrics",
        "compute_sf_best_move_ranks",
        "compute_step_deltas",
        "compute_subspace_alignment",
        "compute_trajectory_curvature_signals",
        "compute_uncertainty_gate_signals",
        "compute_virtual_unrolling_jacobians",
        "compute_wdl_calibration_metrics",
        "detect_cyclic_fixed_points",
        "evaluate_alpha_phase_transition",
        "evaluate_coda_readout_metrics",
        "evaluate_coda_swap_matrix",
        "evaluate_dark_tactics_recovery",
        "evaluate_interp13a_monitors",
        "evaluate_interp14a_leaf_calibration",
        "evaluate_interp14b_search_comparison",
        "evaluate_interp15a_2x2_swap",
        "evaluate_interp15b_temperature_sweep",
        "evaluate_interp16a_weight_vs_depth",
        "evaluate_interp16b_move_ranking_audit",
        "evaluate_interp16b_policy_blend",
        "evaluate_localized_surgery",
        "evaluate_transitive_composition",
        "evaluate_transplantation",
        "extract_layer_states",
        "extract_native_outputs",
        "extrapolate_loop_velocity",
        "fit_calibration_gate_thresholds",
        "fit_platos_key",
        "fit_pure_uncentered_procrustes",
        "fit_random_orthogonal_key",
        "fit_ridge_map",
        "fit_unrotated_identity_key",
        "forward_from_graft",
        "holm_bonferroni_adjust",
        "linear_interpolate_states",
        "loop_logit_lens",
        "make_cv_folds",
        "mann_whitney_u",
        "paired_permutation_diff_pvalue",
        "policy_probs_from_raw_logits",
        "sample_random_square_masks",
        "score_puzzle_predictions_exact",
        "select_phase_stratified_indices",
        "select_phase_stratified_superset_indices",
        "select_topk_squares",
        "slerp_preserve_norm",
        "spearman_rank_correlation",
        "summarize_min_k_steering",
        "sustained_multi_loop_intervention",
        "tune_ridge_lambda_cv",
        "wilson_proportion_ci",
    }
    expected_interp18 = {
        "CANONICAL_INTERP18A_CONDITIONS",
        "CANONICAL_INTERP18B_MODELS",
        "RootOverrideMCTSBackend",
        "blend_platonic_states",
        "compute_legal_policy_entropy",
        "evaluate_interp18a_nodes1",
        "evaluate_interp18b_mcts64_n64",
        "select_entropy_gate_mask",
        "verify_procrustes_map_integrity",
        "verify_zero_fen4_overlap",
    }
    expected_interp19 = {
        "CHESS_SEMANTIC_ROUTING_METRICS",
        "VALID_INTERVENTION_MODES",
        "build_chess_semantic_masks",
        "compute_gini_coefficient",
        "compute_head_attention_routing_scores",
        "decode_legal_top1_and_wdl",
        "enumerate_core_heads",
        "evaluate_interp19_head_localization",
        "extract_core_head_outputs",
        "format_head_id",
        "get_head_output",
        "parse_head_id",
        "patch_heads_between_models",
        "run_with_head_intervention",
        "select_top_k_heads",
    }
    expected_interp20 = {
        "CONTESTED_EVAL_CAP",
        "CP_CLIP",
        "MATERIAL_PLY_CHECKPOINTS",
        "PHASES",
        "ParsedGame",
        "aggregate_pool_trajectories",
        "analyze_game_trajectory",
        "board_piece_counts",
        "bootstrap_diff_ci",
        "bootstrap_proportion_ci",
        "bradley_terry_anchor_elo",
        "classify_board_phase",
        "classify_strict_fide_termination",
        "collect_unique_nonterminal_fens",
        "compute_anchor_level_comparison",
        "compute_bimodal_sweep_dissection",
        "compute_h2h_opening_subset_comparison",
        "compute_loo_sf_ladder_sensitivity",
        "compute_pentanomial",
        "compute_structural_anatomy",
        "exact_binomial_two_sided",
        "exact_fisher_two_sided",
        "material_balance_cp",
        "parse_anchor_elo",
        "parse_pair_index",
        "parse_pgn_files",
        "parse_pgn_stream",
        "permutation_diff_pvalue",
        "run_interp20_forensic_analysis",
        "score_from_result",
        "verify_no_forbidden_paths",
        "wald_discrepancy_test",
    }
    expected_interp21 = {
        "CBMatchSpec",
        "CONTESTED_EVAL_CAP_CP",
        "CounterfactualMCTSRow",
        "DepthSensitivityRow",
        "Loop1MInferenceRow",
        "PHASE5_LOGGED_CB_ESC_M1",
        "PHASE5_LOGGED_CB_ESC_M2",
        "PHASE5_LOGGED_CB_ESC_M3",
        "PHASE5_LOGGED_P_RAND_M1",
        "PHASE5_LOGGED_P_RAND_M2",
        "PHASE5_MATCH_SPECS",
        "PRIMARY_BLUNDER_THRESHOLDS_CP",
        "ParsedCBGame",
        "PlyMicroRecord",
        "TAU_30_PREREG",
        "build_ply_micro_records",
        "collect_unique_pre_move_fens",
        "collect_unique_sf_fens",
        "compute_counterfactual_mcts_rescue",
        "compute_depth_sensitivity_agreement",
        "compute_monitor_micro_stats",
        "compute_rescue_micro_stats",
        "parse_phase5_cb_pgn_file",
        "parse_phase5_cb_pgn_stream",
        "predict_zero_fit_competing_risks",
        "run_interp21_microaudit",
        "summarize_match_macro",
        "verify_subset_macro_representativeness",
    }
    expected_interp22 = {
        "CheckpointSpec",
        "K4_CANONICAL_REGIMES",
        "ORTHO_TOL_STRICT",
        "StratifiedBoardSplit",
        "analyze_regime_trajectory_geometry",
        "bootstrap_mean_ci",
        "classify_trajectory_geometry_regime",
        "compute_cp_loss_deltas",
        "compute_jacobian_spectrum_and_horizon",
        "decode_legal_top1_uci",
        "default_checkpoint_specs",
        "discover_local_checkpoints",
        "encode_fens_and_masks",
        "evaluate_pairwise_regime_alignment",
        "extract_model_trajectory_states",
        "load_checkpoint_from_spec",
        "make_disjoint_fen_split",
        "paired_permutation_mean_diff_test",
        "run_loop_order_perturbation_suite",
        "run_loop_skip_ablation",
        "stratify_quiet_vs_sharp_positions",
        "two_sample_permutation_diff_test",
    }
    expected_interp23 = {
        "TRACKED_LOCALIZATION_FIELDS",
        "TRACKED_METRIC_FIELDS",
        "VALID_SOURCE_TYPES",
        "VALID_TRACKS",
        "build_interp23_summary",
        "build_track_comparison_row",
        "compute_efficiency_ratios",
        "compute_mar50_from_cp_losses",
        "compute_pln_r12_bench200_cp_losses",
        "extract_harmonized_rows_from_repo",
        "make_derived_ref",
        "make_doc_ref",
        "make_raw_ref",
        "make_unmeasured_ref",
        "parse_benchmarks_md_section32",
        "parse_nominal_param_string",
        "render_markdown_comparison_table",
        "resolve_json_key_path",
        "validate_traceability_manifest",
    }
    expected_interp24 = {
        "BLUNDER_THRESHOLDS_CP",
        "CircuitBreakerMatchSpec",
        "FORBIDDEN_PATH_TOKENS",
        "M4ArmId",
        "M4ParsedGame",
        "M4PlyMicroRecord",
        "M4TelemetryRow",
        "aggregate_pool_trajectories_256",
        "analyze_game_trajectory_256",
        "build_compact_interp24_summary",
        "build_m4_micro_records",
        "collect_m4_unique_pre_fens",
        "collect_m4_unique_sf_fens",
        "compute_four_match_frontier",
        "compute_loo_h2h_opening_jackknife",
        "compute_m4_live_micro_closure",
        "compute_paired_loo_sf_gap",
        "logistic_elo_from_score",
        "parse_m4_pgn_and_telemetry",
        "run_interp24b_mcts256_autopsy",
        "verify_no_nan_inf",
    }
    expected_interp25 = {
        "ArmRole",
        "DEFAULT_INTERP18A_STATIC",
        "MATCH_1_ID",
        "MATCH_2_ID",
        "MATCH_3_ID",
        "MATCH_META",
        "MATCH_ORDER",
        "PlatosParsedGame",
        "PlatosPlyRecord",
        "PlyTelemetryRow",
        "TAU_H_CALIB",
        "build_compact_interp25_summary",
        "build_match_ply_records",
        "compute_cross_match_override_contrasts",
        "compute_match2_entropy_stratification",
        "compute_match_full_game_autopsy",
        "compute_match_override_anatomy",
        "compute_override_anatomy_block",
        "compute_preregistered_holm_suite",
        "compute_static_to_live_reconciliation",
        "parse_match_pgn_and_telemetry",
        "run_interp25_autopsy",
    }
    exports = interp_pkg.__all__
    assert len(exports) == 568
    assert len(set(exports)) == 568
    assert exports == sorted(exports)
    assert expected_loop_platos_zg_13_14_15_and_16.issubset(set(exports))
    assert expected_interp18.issubset(set(exports))
    assert expected_interp19.issubset(set(exports))
    assert expected_interp20.issubset(set(exports))
    assert expected_interp21.issubset(set(exports))
    assert expected_interp22.issubset(set(exports))
    assert expected_interp23.issubset(set(exports))
    assert expected_interp24.issubset(set(exports))
    assert expected_interp25.issubset(set(exports))
    for name in exports:
        obj = getattr(interp_pkg, name, None)
        assert obj is not None, f"Missing export {name!r} on chessfm.interp"


# ---------------------------------------------------------------------------
# Pure statistical primitives: spearman_rank_correlation & mann_whitney_u
# ---------------------------------------------------------------------------


def test_spearman_rank_correlation_exact_and_edge_cases():
    # Perfect positive and negative monotonic correlation
    rho_pos, p_pos = spearman_rank_correlation([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert pytest.approx(rho_pos, abs=1e-9) == 1.0
    assert p_pos == 0.0

    rho_neg, p_neg = spearman_rank_correlation(
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]), torch.tensor([50.0, 40.0, 30.0, 20.0, 10.0])
    )
    assert pytest.approx(rho_neg, abs=1e-9) == -1.0
    assert p_neg == 0.0

    # Ties and non-perfect correlation
    rho_mid, p_mid = spearman_rank_correlation(
        [1.0, 2.0, 2.0, 4.0, 5.0, 6.0], [1.0, 3.0, 2.0, 5.0, 4.0, 6.0]
    )
    assert 0.5 < rho_mid < 1.0
    assert 0.0 <= p_mid <= 1.0

    # Constant array and n < 3 return (0.0, 1.0)
    assert spearman_rank_correlation([3.0, 3.0, 3.0, 3.0], [1.0, 2.0, 3.0, 4.0]) == (0.0, 1.0)
    assert spearman_rank_correlation([1.0, 2.0], [2.0, 1.0]) == (0.0, 1.0)

    # Length mismatch raises ValueError
    with pytest.raises(ValueError, match="identical lengths"):
        spearman_rank_correlation([1.0, 2.0, 3.0], [1.0, 2.0])


def test_mann_whitney_u_exact_and_edge_cases():
    sharp = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    quiet = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    u_gt, p_gt = mann_whitney_u(sharp, quiet, alternative="greater")
    u_two, p_two = mann_whitney_u(sharp, quiet, alternative="two-sided")
    u_lt, p_lt = mann_whitney_u(sharp, quiet, alternative="less")

    assert pytest.approx(u_gt, abs=1e-9) == 36.0
    assert pytest.approx(u_two, abs=1e-9) == 36.0
    assert pytest.approx(u_lt, abs=1e-9) == 36.0
    assert p_gt < 0.01
    assert p_two < 0.02
    assert p_lt > 0.99

    # Reversed ordering with torch.Tensor inputs
    u_rev, p_rev = mann_whitney_u(torch.tensor(quiet), torch.tensor(sharp), alternative="less")
    assert pytest.approx(u_rev, abs=1e-9) == 0.0
    assert p_rev < 0.01

    # All-tied samples => zero variance => p = 1.0
    u_tie, p_tie = mann_whitney_u([5.0, 5.0, 5.0], [5.0, 5.0, 5.0])
    assert pytest.approx(u_tie, abs=1e-9) == 4.5
    assert p_tie == 1.0

    # Error handling
    with pytest.raises(ValueError, match="Unsupported alternative"):
        mann_whitney_u(sharp, quiet, alternative="invalid")
    with pytest.raises(ValueError, match="non-empty"):
        mann_whitney_u([], quiet)


# ---------------------------------------------------------------------------
# INTERP #5-v2: compute_step_deltas, detect_cyclic_fixed_points, settling
# ---------------------------------------------------------------------------


def test_compute_step_deltas_shapes_and_values():
    # Geometric contraction: h_r = (0.5 ** r) * e_0
    base = torch.zeros((2, 4, 8))
    base[:, :, 0] = 1.0  # per-square norm = 1.0, global norm = sqrt(4) = 2.0
    states = [base * (0.5**r) for r in range(5)]

    res = compute_step_deltas(states)
    assert res["global_deltas"].shape == (2, 4)
    assert res["per_square_deltas"].shape == (2, 4, 4)
    assert res["relative_deltas"].shape == (2, 4)
    assert res["state_norms"].shape == (2, 5)
    assert res["norm_growth_ratio"].shape == (2,)

    # ||h_1 - h_0|| = 0.5 * 2.0 = 1.0, ||h_2 - h_1|| = 0.5, etc.
    expected_global = torch.tensor([[1.0, 0.5, 0.25, 0.125]] * 2)
    assert torch.allclose(res["global_deltas"], expected_global, atol=1e-5)
    assert torch.allclose(res["relative_deltas"], torch.full((2, 4), 0.5), atol=1e-5)

    # 2D (T, D) and 3D (T, S, D) stacked tensors are accepted
    res_2d = compute_step_deltas(torch.arange(10, dtype=torch.float32).view(5, 2))
    assert res_2d["global_deltas"].shape == (1, 4)
    res_3d = compute_step_deltas(torch.zeros((4, 6, 8)))
    assert res_3d["per_square_deltas"].shape == (1, 3, 6)

    # Validation errors
    with pytest.raises(ValueError, match="at least 2 states"):
        compute_step_deltas([base])
    with pytest.raises(ValueError, match="at least 2 states"):
        compute_step_deltas(torch.zeros((1, 2, 4, 8)))
    with pytest.raises(ValueError, match="2D, 3D, or 4D"):
        compute_step_deltas(torch.zeros((3, 1, 2, 4, 8)))


def test_detect_cyclic_fixed_points_period1_period2_and_diverging():
    # 1. Period-1 fixed point: exponential decay toward constant vector
    fixed = torch.ones((2, 4, 8))
    delta = torch.randn((2, 4, 8))
    p1_states = [fixed + (0.1**r) * delta for r in range(7)]
    res_p1 = detect_cyclic_fixed_points(p1_states, periods=(1, 2, 4), tol=1e-2)
    assert res_p1["best_period"] == 1
    assert res_p1["is_converged"] is True
    assert res_p1["best_final_error"] < 1e-2
    assert (res_p1["settling_loops"][1] < 6).all()

    # 2. Period-2 limit cycle: alternating a, b, a, b, a, b, a
    a = torch.zeros((2, 4, 8))
    b = torch.ones((2, 4, 8))
    p2_states = [a if r % 2 == 0 else b for r in range(7)]
    res_p2 = detect_cyclic_fixed_points(p2_states, periods=(1, 2, 4), tol=1e-2)
    assert res_p2["best_period"] == 2
    assert res_p2["is_converged"] is True
    assert res_p2["final_errors"][2] == 0.0
    assert res_p2["final_errors"][1] > 1.0

    # 3. Non-converging trajectory: linear drift h_r = r * ones
    div_states = [torch.full((2, 4, 8), float(r)) for r in range(6)]
    res_div = detect_cyclic_fixed_points(div_states, periods=(1, 2), tol=1e-2)
    assert res_div["is_converged"] is False
    assert torch.equal(res_div["settling_loops"][1], torch.tensor([5, 5]))

    # Invalid periods for short trajectory
    with pytest.raises(ValueError, match="No valid periods"):
        detect_cyclic_fixed_points(div_states[:2], periods=(2, 4))


def test_compare_quiet_vs_sharp_settling():
    # Quiet positions settle at loop 1-2; sharp positions settle at loop 6-8
    quiet_deltas = np.array(
        [
            [0.005, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
            [0.050, 0.004, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001],
            [0.008, 0.003, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
            [0.040, 0.005, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001],
            [0.009, 0.004, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
            [0.020, 0.003, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001],
        ]
    )
    sharp_deltas = np.array(
        [
            [0.5, 0.4, 0.3, 0.2, 0.1, 0.005, 0.002, 0.001],
            [0.6, 0.5, 0.4, 0.3, 0.2, 0.100, 0.004, 0.001],
            [0.5, 0.4, 0.3, 0.2, 0.1, 0.050, 0.020, 0.005],
            [0.7, 0.5, 0.4, 0.3, 0.2, 0.100, 0.050, 0.020],
            [0.5, 0.4, 0.3, 0.2, 0.1, 0.006, 0.002, 0.001],
            [0.6, 0.5, 0.4, 0.3, 0.2, 0.050, 0.003, 0.001],
        ]
    )
    res = compare_quiet_vs_sharp_settling(
        torch.tensor(quiet_deltas), torch.tensor(sharp_deltas), tol=1e-2
    )
    assert res["quiet_mean_settling"] < 2.0
    assert res["sharp_mean_settling"] > 6.0
    assert res["settling_gap"] > 4.0
    assert res["p_value"] < 0.01
    assert res["p_value_two_sided"] < 0.02
    assert res["spearman_rho"] > 0.7

    # 1D delta input works, 3D raises ValueError
    res_1d = compare_quiet_vs_sharp_settling(quiet_deltas[0], sharp_deltas[0], tol=1e-2)
    assert res_1d["settling_gap"] > 0.0
    with pytest.raises(ValueError, match="1D or 2D"):
        compare_quiet_vs_sharp_settling(np.zeros((2, 2, 2)), sharp_deltas)


# ---------------------------------------------------------------------------
# INTERP #7a-v2: analyze_sylvester_oscillation
# ---------------------------------------------------------------------------


def test_analyze_sylvester_oscillation_oscillatory_vs_monotonic():
    v = torch.ones((2, 4, 8))

    # 1. Pure alternating period-2 oscillation: h_r = (-1)^r * v
    osc_states = [((-1.0) ** r) * v for r in range(9)]  # 8 steps
    res_osc = analyze_sylvester_oscillation(osc_states, tol=1e-2)
    assert res_osc["oscillation_ratio"] > 0.99
    assert res_osc["period2_energy_ratio"] > 0.99
    assert pytest.approx(res_osc["mean_consecutive_delta_cosine"], abs=1e-5) == -1.0
    assert res_osc["batch_size"] == 2

    # 2. Pure monotonic trajectory: h_r = r * v => constant deltas (pure DC)
    mono_states = [float(r) * v for r in range(9)]
    res_mono = analyze_sylvester_oscillation(mono_states, tol=1e-2)
    assert pytest.approx(res_mono["oscillation_ratio"], abs=1e-5) == 0.0
    assert pytest.approx(res_mono["mean_consecutive_delta_cosine"], abs=1e-5) == 1.0

    # 3. With loop_outputs locked at loop 1 while raw state oscillates => positive gap
    locked_logits = torch.tensor([[5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0]])
    loop_outputs = [{"policy_logits": locked_logits} for _ in range(8)]
    res_with_out = analyze_sylvester_oscillation(osc_states, loop_outputs=loop_outputs, tol=1e-2)
    assert res_with_out["quotient_completion_loop"] == 1.0
    assert res_with_out["raw_settling_loop"] == 8.0
    assert res_with_out["raw_minus_quotient_gap"] == 7.0

    # 4. Single-step trajectory (T=2, n_steps=1) handles edge branch cleanly
    res_short = analyze_sylvester_oscillation([v, 2.0 * v], tol=1e-2)
    assert res_short["oscillation_ratio"] == 0.0
    assert res_short["mean_consecutive_delta_cosine"] == 0.0


# ---------------------------------------------------------------------------
# INTERP #7b-v2: loop_logit_lens
# ---------------------------------------------------------------------------


def test_loop_logit_lens_stabilization_accuracy_and_wdl():
    # Batch size 2, R=4 loops, V=4 moves
    # Board 0: top1 = [0, 2, 2, 2] -> r_complete=2, reversed from loop 1
    # Board 1: top1 = [1, 1, 3, 1] -> r_complete=4, final matches loop 1 (not reversed)
    def _mk_logits(m0: int, m1: int, sharp: float = 4.0) -> torch.Tensor:
        lg = torch.zeros((2, 4))
        lg[0, m0] = sharp
        lg[1, m1] = sharp
        return lg

    loop_outputs = [
        {
            "policy_logits": _mk_logits(0, 1, 2.0),
            "wdl_logits": torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        },
        {
            "policy_logits": _mk_logits(2, 1, 3.0),
            "wdl_logits": torch.tensor([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        },
        {
            "policy_logits": _mk_logits(2, 3, 4.0),
            "wdl_logits": torch.tensor([[4.0, 0.0, 0.0], [0.0, 0.0, 3.0]]),
        },
        {
            "policy_logits": _mk_logits(2, 1, 5.0),
            "wdl_logits": torch.tensor([[5.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
        },
    ]
    res = loop_logit_lens(loop_outputs, target_move_idx=[2, 0])

    assert torch.equal(res["top1_moves"], torch.tensor([[0, 2, 2, 2], [1, 1, 3, 1]]))
    assert torch.equal(res["r_complete"], torch.tensor([2, 4]))
    assert pytest.approx(res["mean_r_complete"], abs=1e-6) == 3.0
    assert pytest.approx(res["tactical_reversal_rate"], abs=1e-6) == 0.5
    assert torch.allclose(res["kl_to_final"][:, -1], torch.zeros(2), atol=1e-6)
    assert (res["entropies"] >= 0.0).all()
    assert res["mean_entropies"][0] > res["mean_entropies"][-1]

    # Target accuracy: board 0 target=2 (correct at loops 2,3,4 => r_lock_correct=2);
    # board 1 target=0 (never correct => r_lock_correct=5 == R+1)
    assert res["per_loop_accuracy"] == [0.0, 0.5, 0.5, 0.5]
    assert torch.equal(res["r_lock_correct"], torch.tensor([2, 5]))
    assert res["wdl_expected_values"].shape == (2, 4)
    assert res["wdl_expected_values"][0, -1] > 0.95

    # Unbatched 1D policy_logits & wdl_logits
    unbatched = [
        {
            "policy_logits": torch.tensor([3.0, 0.0, 0.0]),
            "wdl_logits": torch.tensor([0.0, 10.0, 0.0]),
        },
        {
            "policy_logits": torch.tensor([3.0, 0.0, 0.0]),
            "wdl_logits": torch.tensor([0.0, 10.0, 0.0]),
        },
    ]
    res_1d = loop_logit_lens(unbatched, target_move_idx=torch.tensor([0]))
    assert res_1d["top1_moves"].shape == (1, 2)
    assert pytest.approx(float(res_1d["wdl_expected_values"][0, 0]), abs=1e-3) == 0.5

    # Error handling
    with pytest.raises(ValueError, match="non-empty"):
        loop_logit_lens([])
    with pytest.raises(ValueError, match="batch size"):
        loop_logit_lens(loop_outputs, target_move_idx=[0, 1, 2])


# ---------------------------------------------------------------------------
# INTERP #7c-v2: compute_mor_tactical_alignment
# ---------------------------------------------------------------------------


def test_compute_mor_tactical_alignment_perfect_anti_tied_and_edge_cases():
    mask = np.zeros((2, 64), dtype=np.float32)
    mask[0, :8] = 1.0
    mask[1, 16:24] = 1.0

    # 1. Perfect alignment -> AUROC == 1.0, IoU == 1.0
    counts_perfect = np.where(mask > 0.5, 8.0, 1.0)
    res_perf = compute_mor_tactical_alignment(counts_perfect, mask)
    assert pytest.approx(res_perf["pooled_auroc"], abs=1e-9) == 1.0
    assert pytest.approx(res_perf["macro_auroc"], abs=1e-9) == 1.0
    assert pytest.approx(res_perf["mean_iou"], abs=1e-9) == 1.0

    # 2. Anti-aligned -> AUROC == 0.0, IoU == 0.0
    counts_anti = np.where(mask > 0.5, 1.0, 8.0)
    res_anti = compute_mor_tactical_alignment(counts_anti, mask)
    assert pytest.approx(res_anti["pooled_auroc"], abs=1e-9) == 0.0
    assert pytest.approx(res_anti["macro_auroc"], abs=1e-9) == 0.0
    assert pytest.approx(res_anti["mean_iou"], abs=1e-9) == 0.0

    # 3. Constant scores (all ties) -> AUROC == 0.5
    counts_const = np.full((2, 64), 4.0)
    res_const = compute_mor_tactical_alignment(counts_const, mask)
    assert pytest.approx(res_const["pooled_auroc"], abs=1e-9) == 0.5
    assert pytest.approx(res_const["macro_auroc"], abs=1e-9) == 0.5

    # 4. 1D tensor inputs & explicit top_k
    res_1d = compute_mor_tactical_alignment(
        torch.tensor(counts_perfect[0]), torch.tensor(mask[0]), top_k=4
    )
    assert pytest.approx(res_1d["pooled_auroc"], abs=1e-9) == 1.0
    assert pytest.approx(res_1d["mean_iou"], abs=1e-9) == 0.5  # 4 / 8

    # 5. Degenerate all-zero mask -> NaN AUROC and per_board_auroc == [None]
    res_deg = compute_mor_tactical_alignment(np.arange(64, dtype=np.float32), np.zeros(64))
    assert math.isnan(res_deg["pooled_auroc"])
    assert math.isnan(res_deg["macro_auroc"])
    assert res_deg["per_board_auroc"] == [None]
    assert res_deg["mean_iou"] == 0.0

    # 6. Mismatched shapes raise ValueError
    with pytest.raises(ValueError, match="matching 2D shape"):
        compute_mor_tactical_alignment(np.zeros((2, 64)), np.zeros((3, 64)))


# ---------------------------------------------------------------------------
# INTERP #6-v2: Jacobian Lens & Sustained Multi-Loop Interventions
# ---------------------------------------------------------------------------


def test_virtual_unrolling_jacobians_autograd_and_finite_diff_agreement():
    model = _tiny_loop_model(loop_regime="huginn_dory", seed=101)
    model.train()  # verify training mode is restored after call
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((2, 64, 16), generator=gen)

    res_auto = compute_virtual_unrolling_jacobians(
        model, x, num_loops=4, method="autograd", num_probes=32, seed=42
    )
    assert model.training is True  # restored

    res_fd = compute_virtual_unrolling_jacobians(
        model, x, num_loops=4, method="finite_diff", num_probes=32, eps=1e-3, seed=42
    )
    assert model.training is True  # restored

    j_auto = res_auto["jacobian_matrix"]
    j_fd = res_fd["jacobian_matrix"]
    assert j_auto.shape == (4, 4)
    assert j_fd.shape == (4, 4)
    assert res_auto["method"] == "autograd"
    assert res_fd["method"] == "finite_diff"
    assert len(res_auto["diagonal_profile"]) == 3
    assert res_auto["effective_transport_horizon"] > 0.0

    # Strictly upper-triangular: diagonal & lower triangle are exact 0.0
    tril_mask = torch.tril(torch.ones((4, 4), dtype=torch.bool))
    assert torch.all(j_auto[tril_mask] == 0.0)
    assert torch.all(j_fd[tril_mask] == 0.0)

    # Upper-triangular entries are strictly positive and autograd agrees with finite_diff
    triu_mask = torch.triu(torch.ones((4, 4), dtype=torch.bool), diagonal=1)
    assert torch.all(j_auto[triu_mask] > 0.0)
    assert torch.all(j_fd[triu_mask] > 0.0)
    rel_err = (j_auto[triu_mask] - j_fd[triu_mask]).abs() / j_auto[triu_mask].clamp(min=1e-6)
    assert float(rel_err.max().item()) < 0.25

    # Input validation
    with pytest.raises(ValueError, match="num_loops"):
        compute_virtual_unrolling_jacobians(model, x, num_loops=1)
    with pytest.raises(ValueError, match="method"):
        compute_virtual_unrolling_jacobians(model, x, num_loops=3, method="exact")
    with pytest.raises(ValueError, match="num_probes"):
        compute_virtual_unrolling_jacobians(model, x, num_loops=3, num_probes=0)


def test_classify_transport_regime_huginn_vs_ouro_and_edges():
    # Synthetic Huginn sliding-window / persistent transport matrix (slow lag decay)
    huginn_mat = np.array(
        [
            [0.0, 10.0, 8.0, 6.0],
            [0.0, 0.0, 10.0, 8.0],
            [0.0, 0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    res_h = classify_transport_regime(huginn_mat, threshold=0.25)
    assert res_h["regime"] == "huginn_sliding_transport"
    assert pytest.approx(res_h["decay_ratio"], abs=1e-6) == 0.8
    assert res_h["diagonal_bandwidth"] == 3
    assert pytest.approx(res_h["huginn_transport_score"], abs=1e-6) == 0.8
    assert pytest.approx(res_h["ouro_reconstruction_score"], abs=1e-6) == 0.2

    # Synthetic Ouro workspace reconstruction matrix (sharp lag-2 decay)
    ouro_mat = torch.tensor(
        [
            [0.0, 10.0, 0.5, 0.1],
            [0.0, 0.0, 10.0, 0.5],
            [0.0, 0.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    res_o = classify_transport_regime(ouro_mat, threshold=0.25)
    assert res_o["regime"] == "ouro_workspace_reconstruction"
    assert pytest.approx(res_o["decay_ratio"], abs=1e-5) == 0.05
    assert res_o["diagonal_bandwidth"] == 1
    assert res_o["ouro_reconstruction_score"] > 0.9

    # Zero matrix edge case
    res_zero = classify_transport_regime(np.zeros((3, 3)))
    assert res_zero["decay_ratio"] == 0.0
    assert res_zero["diagonal_bandwidth"] == 0
    assert res_zero["effective_bandwidth"] == 0.0

    # Validation error
    with pytest.raises(ValueError, match="square"):
        classify_transport_regime(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="square"):
        classify_transport_regime(np.zeros((1, 1)))


def test_sustained_multi_loop_intervention():
    model = _tiny_loop_model(loop_regime="huginn_dory", seed=202)
    model.train()  # ensure training mode is preserved
    gen = torch.Generator().manual_seed(22)
    x = torch.randn((2, 64, 16), generator=gen)

    # 1. Identity intervention yields exact zero effect
    res_id = sustained_multi_loop_intervention(
        model, x, intervention_fn=lambda h, _idx: h, start_loop=0, end_loop=2, num_loops=4
    )
    assert model.training is True
    assert pytest.approx(res_id["single_policy_kl"], abs=1e-6) == 0.0
    assert pytest.approx(res_id["sustained_policy_kl"], abs=1e-6) == 0.0
    assert pytest.approx(res_id["single_policy_l2"], abs=1e-6) == 0.0
    assert pytest.approx(res_id["sustained_policy_l2"], abs=1e-6) == 0.0
    assert res_id["single_top1_flip_rate"] == 0.0
    assert res_id["sustained_top1_flip_rate"] == 0.0
    assert pytest.approx(res_id["single_wdl_shift"], abs=1e-6) == 0.0
    assert pytest.approx(res_id["sustained_wdl_shift"], abs=1e-6) == 0.0

    # 2. Strong ablation intervention produces non-zero shift, and sustained differs from single
    res_ablate = sustained_multi_loop_intervention(
        model,
        x,
        intervention_fn=lambda h, _idx: torch.zeros_like(h),
        start_loop=0,
        end_loop=2,
        num_loops=4,
    )
    assert res_ablate["single_policy_kl"] > 0.0
    assert res_ablate["sustained_policy_kl"] > 0.0
    assert res_ablate["sustained_policy_l2"] > 0.0
    assert res_ablate["sustained_wdl_shift"] >= 0.0
    assert (
        pytest.approx(res_ablate["causal_persistence_gap"], abs=1e-6)
        == res_ablate["sustained_policy_kl"] - res_ablate["single_policy_kl"]
    )

    # 3. Single-loop window (start_loop == end_loop) => single == sustained exactly
    res_eq = sustained_multi_loop_intervention(
        model,
        x,
        intervention_fn=lambda h, _idx: h + 1.5,
        start_loop=1,
        end_loop=1,
        num_loops=4,
    )
    assert pytest.approx(res_eq["causal_persistence_gap"], abs=1e-6) == 0.0
    assert pytest.approx(res_eq["single_policy_l2"], abs=1e-6) == res_eq["sustained_policy_l2"]

    # 4. Invalid loop bounds raise ValueError
    with pytest.raises(ValueError, match="0 <= start_loop"):
        sustained_multi_loop_intervention(model, x, lambda h, _: h, -1, 1, 4)
    with pytest.raises(ValueError, match="0 <= start_loop"):
        sustained_multi_loop_intervention(model, x, lambda h, _: h, 2, 1, 4)
    with pytest.raises(ValueError, match="0 <= start_loop"):
        sustained_multi_loop_intervention(model, x, lambda h, _: h, 0, 4, 4)


def test_real_loop_model_trajectory_interp_ouro_and_mor():
    gen = torch.Generator().manual_seed(77)
    x = torch.randn((3, 64, 16), generator=gen)
    pv_mask = np.zeros((3, 64), dtype=np.float32)
    pv_mask[:, :6] = 1.0

    # 1. Ouro regime: square_recursion_counts is None -> per-square cumulative delta heatmap works
    ouro_model = _tiny_loop_model(loop_regime="ouro_halt", seed=7)
    with torch.inference_mode():
        _, traj_ouro = ouro_model.forward_trajectory(x, num_loops=4, compute_all_loop_outputs=True)
    assert traj_ouro["square_recursion_counts"] is None
    deltas_ouro = compute_step_deltas(traj_ouro["states"])
    delta_heatmap = deltas_ouro["per_square_deltas"].sum(dim=1)
    assert delta_heatmap.shape == (3, 64)
    align_ouro = compute_mor_tactical_alignment(delta_heatmap, pv_mask)
    assert 0.0 <= align_ouro["pooled_auroc"] <= 1.0
    assert 0.0 <= align_ouro["mean_iou"] <= 1.0

    fp_ouro = detect_cyclic_fixed_points(traj_ouro["states"], periods=(1, 2, 4))
    assert fp_ouro["best_period"] in (1, 2, 4)
    sylv_ouro = analyze_sylvester_oscillation(
        traj_ouro["states"], loop_outputs=traj_ouro["loop_outputs"]
    )
    assert sylv_ouro["batch_size"] == 3
    ll_ouro = loop_logit_lens(traj_ouro["loop_outputs"], target_move_idx=[0, 1, 2])
    assert len(ll_ouro["per_loop_accuracy"]) == 4

    # 2. MoR regime: square_recursion_counts is populated (B, 64) and aligns with PV mask API
    mor_model = _tiny_loop_model(loop_regime="mor_expert_choice", seed=8)
    with torch.inference_mode():
        _, traj_mor = mor_model.forward_trajectory(x, num_loops=4, compute_all_loop_outputs=True)
    counts = traj_mor["square_recursion_counts"]
    assert counts is not None
    assert counts.shape == (3, 64)
    align_mor = compute_mor_tactical_alignment(counts, pv_mask)
    assert 0.0 <= align_mor["pooled_auroc"] <= 1.0
    assert 0.0 <= align_mor["mean_iou"] <= 1.0
