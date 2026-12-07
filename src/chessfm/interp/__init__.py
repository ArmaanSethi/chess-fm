"""Mechanistic interpretability tools for ChessFM models.

Provides scientifically controlled interpretability analyses:
1. Linear board-state probes and causal activation steering (``probes.py``).
2. Exact LoRA weight-diff SVD geometry and activation steering helpers (``lora_svd.py``).
3. Token-position logit lens, CoT sabotage, and piece-tracker heads (``circuits.py``).
4. Looped transformer dynamics, Jacobian lens, and MoR alignment (``loop_dynamics.py``, ``jacobian_lens.py``).
5. Closed-form Plato's Key representation transplantation (``platos_key.py``).
"""

from chessfm.interp.circuits import (
    build_corrupted_think_prefill,
    find_square_token_indices,
    rank_piece_tracker_heads,
    sample_layer_matched_random_heads,
    sample_think_checkpoints,
    score_attention_heads,
    summarize_logit_lens,
)
from chessfm.interp.jacobian_lens import (
    classify_transport_regime,
    compute_virtual_unrolling_jacobians,
    sustained_multi_loop_intervention,
)
from chessfm.interp.loop_dynamics import (
    analyze_sylvester_oscillation,
    compare_quiet_vs_sharp_settling,
    compute_mor_tactical_alignment,
    compute_step_deltas,
    detect_cyclic_fixed_points,
    loop_logit_lens,
    mann_whitney_u,
    spearman_rank_correlation,
)
from chessfm.interp.lora_svd import (
    analyze_lora_adapter,
    compare_lora_profiles,
    compute_exact_lora_svd,
    parse_lora_module_key,
)
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    RidgeLinearTransform,
    blend_square_states,
    compose_platos_key_chain,
    compose_platos_keys,
    compose_ridge_maps,
    compute_orthogonality_error,
    compute_per_square_loop_delta,
    compute_reconstruction_metrics,
    compute_subspace_alignment,
    evaluate_localized_surgery,
    evaluate_transitive_composition,
    evaluate_transplantation,
    extract_layer_states,
    extract_native_outputs,
    fit_platos_key,
    fit_random_orthogonal_key,
    fit_ridge_map,
    forward_from_graft,
    sample_random_square_masks,
    select_topk_squares,
)
from chessfm.interp.probes import (
    PIECE_TO_CLASS,
    build_random_control_vector,
    build_square_steering_vector,
    fen_to_board_targets,
    train_board_linear_probe,
)

__all__ = [
    "PIECE_TO_CLASS",
    "PlatosKeyTransform",
    "RidgeLinearTransform",
    "analyze_lora_adapter",
    "analyze_sylvester_oscillation",
    "blend_square_states",
    "build_corrupted_think_prefill",
    "build_random_control_vector",
    "build_square_steering_vector",
    "classify_transport_regime",
    "compare_lora_profiles",
    "compare_quiet_vs_sharp_settling",
    "compose_platos_key_chain",
    "compose_platos_keys",
    "compose_ridge_maps",
    "compute_exact_lora_svd",
    "compute_mor_tactical_alignment",
    "compute_orthogonality_error",
    "compute_per_square_loop_delta",
    "compute_reconstruction_metrics",
    "compute_step_deltas",
    "compute_subspace_alignment",
    "compute_virtual_unrolling_jacobians",
    "detect_cyclic_fixed_points",
    "evaluate_localized_surgery",
    "evaluate_transitive_composition",
    "evaluate_transplantation",
    "extract_layer_states",
    "extract_native_outputs",
    "fen_to_board_targets",
    "find_square_token_indices",
    "fit_platos_key",
    "fit_random_orthogonal_key",
    "fit_ridge_map",
    "forward_from_graft",
    "loop_logit_lens",
    "mann_whitney_u",
    "parse_lora_module_key",
    "rank_piece_tracker_heads",
    "sample_layer_matched_random_heads",
    "sample_random_square_masks",
    "sample_think_checkpoints",
    "score_attention_heads",
    "select_topk_squares",
    "spearman_rank_correlation",
    "summarize_logit_lens",
    "sustained_multi_loop_intervention",
    "train_board_linear_probe",
]
