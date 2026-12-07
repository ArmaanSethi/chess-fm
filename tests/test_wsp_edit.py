"""Deterministic unit tests for INTERP #10-v2 zero-gradient WSP weight-space editing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.interp.wsp_edit import (
    apply_core_norm_damping,
    apply_drift_projection_edit,
    apply_sparse_channel_drift_surgery,
    assert_disjoint_splits,
    collect_halt_gate_logits,
    compute_drift_subspace,
    compute_weight_edit_budget,
    edit_halt_gate_surgery,
    evaluate_loop_sweep_tensors,
    expected_halt_depth,
    halt_probs_from_logits,
    snapshot_state_dict,
)


def _tiny_loop_model(seed: int = 42, *, loop_regime: str = "ouro_halt") -> LoopChessTransformer:
    torch.manual_seed(seed)
    cfg = ChessTransformerConfig(
        name="tiny_wsp_test",
        d_model=32,
        n_heads=4,
        d_ff=64,
        n_layers=2,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        default_loops=4,
        max_loops=16,
        loop_regime=loop_regime,
        bias_type="gab",
        policy_head_type="lc0_attn",
        policy_head_dim=16,
        value_trunk_dim=32,
        value_compress_dim=4,
    )
    model = LoopChessTransformer(cfg)
    model.eval()
    return model


def _tiny_planes(n_boards: int = 8, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    planes = torch.randn((n_boards, 64, 112), generator=g)
    targets = torch.randint(0, 1968, (n_boards,), generator=g)
    return planes, targets


def test_zero_gradient_guarantee_across_all_operators() -> None:
    """None of the WSP operators may trigger autograd or populate .grad tensors."""
    model = _tiny_loop_model()
    planes, _ = _tiny_planes(6)

    for p in model.parameters():
        p.grad = None

    drift = compute_drift_subspace(
        model, planes, rank_k=2, mode="svd", early_range=(0, 3), late_range=(3, 6), batch_size=3
    )
    edited_h, _ = edit_halt_gate_surgery(
        model, planes, temp_scale=0.5, target_mean_depth=4.2, max_loops=6
    )
    edited_s, _ = apply_sparse_channel_drift_surgery(
        model,
        drift,
        num_channels=4,
        damping_lambda=0.5,
        max_edit_pct=5.0,
    )
    edited_p, _ = apply_drift_projection_edit(
        model, drift.basis, damping_lambda=0.4, target_blocks=[-1], target_sublayers=("ffn",)
    )
    edited_n, _ = apply_core_norm_damping(
        model, damping_lambda=0.1, drift_basis=drift.basis, target_norms=("norm2",)
    )

    for m in (model, edited_h, edited_s, edited_p, edited_n):
        assert all(p.grad is None for p in m.parameters())


def test_bit_exact_identity_noop_when_lambda_zero() -> None:
    """Setting lambda=0 / temp_scale=1,bias=0 must leave every single weight bit-identical."""
    model = _tiny_loop_model()
    base_state = snapshot_state_dict(model)
    planes, _ = _tiny_planes(4)
    drift = compute_drift_subspace(
        model, planes, rank_k=2, mode="svd", early_range=(0, 2), late_range=(2, 4)
    )

    m_halt, info_h = edit_halt_gate_surgery(model, temp_scale=1.0, bias_shift=0.0)
    assert info_h["budget"]["edited_params"] == 0
    assert compute_weight_edit_budget(base_state, m_halt).max_abs_delta == 0.0

    m_sparse, info_s = apply_sparse_channel_drift_surgery(
        model, drift, num_channels=4, damping_lambda=0.0, max_edit_pct=10.0
    )
    assert info_s["budget"]["edited_params"] == 0
    assert compute_weight_edit_budget(base_state, m_sparse).max_abs_delta == 0.0

    m_proj, info_p = apply_drift_projection_edit(model, drift.basis, damping_lambda=0.0)
    assert info_p["budget"]["edited_params"] == 0
    assert info_p["budget"]["edited_rank_dof"] == 0

    m_norm, info_n = apply_core_norm_damping(model, damping_lambda=0.0, drift_basis=drift.basis)
    assert info_n["budget"]["edited_params"] == 0


def test_halt_gate_surgery_unsaturates_and_matches_target_depth() -> None:
    """Closed-form bisection must hit target E[R] and un-saturate late-loop halt_probs."""
    model = _tiny_loop_model()
    planes, _ = _tiny_planes(8)

    # Create a saturated baseline halt gate (cliff around r=3..4 so r=5..8 ~ 0)
    with torch.no_grad():
        logits = torch.tensor(
            [[-8.0, -6.0, -0.5, 2.5, 4.0, 5.0, 5.5, 6.0]] * 8,
            dtype=torch.float32,
        )
    hp_before = halt_probs_from_logits(logits)
    assert float(hp_before[:, 5:].sum(dim=-1).mean().item()) < 0.01

    edited, info = edit_halt_gate_surgery(
        model,
        calib_logits=logits,
        temp_scale=0.35,
        target_mean_depth=5.2,
        max_loops=8,
    )
    assert info["budget"]["edited_params"] == 32 + 1  # d_model + bias
    assert abs(info["calib_after"]["mean_halt_depth"] - 5.2) < 1e-3

    # Verify late-loop mass increased after cooling temperature + shifting bias
    hp_after = halt_probs_from_logits(logits * info["temp_scale"] + info["bias_shift"])
    assert float(hp_after[:, 4:].sum(dim=-1).mean().item()) > float(
        hp_before[:, 4:].sum(dim=-1).mean().item()
    )
    assert abs(float(expected_halt_depth(hp_after).mean().item()) - 5.2) < 1e-3

    # Verify actual model halting_gate logits match affine transform
    orig_logits = collect_halt_gate_logits(model, planes, max_loops=4)
    new_logits = collect_halt_gate_logits(edited, planes, max_loops=4)
    expected_new = orig_logits * info["temp_scale"] + info["bias_shift"]
    assert torch.allclose(new_logits, expected_new, atol=1e-4)


def test_drift_subspace_orthonormality_both_modes() -> None:
    """Both 'svd' and 'contrast' drift bases must be orthonormal (V^T V = I_k)."""
    model = _tiny_loop_model()
    planes, _ = _tiny_planes(6)

    for mode in ("svd", "contrast"):
        res = compute_drift_subspace(
            model,
            planes,
            rank_k=4,
            mode=mode,
            early_range=(0, 3),
            late_range=(3, 6),
            batch_size=4,
        )
        assert res.basis.shape == (32, 4)
        gram = res.basis.T @ res.basis
        assert torch.allclose(gram, torch.eye(4), atol=1e-5)
        summary = res.summary_dict()
        assert summary["mode"] == mode
        assert summary["rank_k"] == 4
        assert 0.0 <= summary["late_variance_explained"] <= 1.0001
        assert 0.0 <= summary["early_variance_explained"] <= 1.0001


def test_sparse_channel_exact_modified_weight_count_and_budget_guard() -> None:
    """Sparse-channel surgery must modify <= m * d_model scalar weights and enforce max_edit_pct."""
    model = _tiny_loop_model()
    base_state = snapshot_state_dict(model)
    planes, _ = _tiny_planes(6)
    drift = compute_drift_subspace(
        model, planes, rank_k=2, mode="svd", early_range=(0, 2), late_range=(2, 4)
    )

    m_cols = 3
    edited, info = apply_sparse_channel_drift_surgery(
        model,
        drift,
        num_channels=m_cols,
        damping_lambda=0.8,
        ranking_mode="selectivity",
        edit_mode="project",
        max_edit_pct=1.0,
    )
    budget = compute_weight_edit_budget(base_state, edited)
    assert budget.edited_params == m_cols * model.config.d_model
    assert budget.edited_params == info["budget"]["edited_params"]
    assert budget.edited_pct < 1.0

    # Test scale mode
    edited_scale, info_scale = apply_sparse_channel_drift_surgery(
        model,
        drift,
        num_channels=2,
        damping_lambda=0.5,
        ranking_mode="late_contrib",
        edit_mode="scale",
        max_edit_pct=1.0,
    )
    assert info_scale["budget"]["edited_params"] == 2 * model.config.d_model
    assert compute_weight_edit_budget(base_state, edited_scale).edited_params == 64

    # Budget guard must raise if exceeded
    with pytest.raises(ValueError, match="exceeded max_edit_pct"):
        apply_sparse_channel_drift_surgery(
            model, drift, num_channels=10, damping_lambda=1.0, max_edit_pct=0.05
        )


def test_low_rank_projection_and_norm_damping_accounting() -> None:
    """Verify exact scalar counts and low-rank DOF reporting for projection and norm edits."""
    model = _tiny_loop_model()
    base_state = snapshot_state_dict(model)
    planes, _ = _tiny_planes(4)
    drift = compute_drift_subspace(
        model, planes, rank_k=3, mode="svd", early_range=(0, 2), late_range=(2, 4)
    )

    edited_p, info_p = apply_drift_projection_edit(
        model,
        drift.basis,
        damping_lambda=0.5,
        rank_k=2,
        target_blocks=[-1],
        target_sublayers=("ffn",),
    )
    budget_p = compute_weight_edit_budget(base_state, edited_p, edited_rank_dof=2 * 32)
    assert budget_p.edited_params == 32 * 64  # core_blocks[-1].ffn.w_down
    assert budget_p.edited_rank_dof == 64
    assert info_p["budget"]["edited_rank_dof"] == 64

    # Norm damping (both uniform and drift-weighted)
    edited_nu, info_nu = apply_core_norm_damping(
        model, damping_lambda=0.1, drift_basis=None, target_norms=("norm2",)
    )
    assert info_nu["budget"]["edited_params"] == 2 * 32  # 2 core blocks * d_model
    assert info_nu["drift_weighted"] is False
    assert compute_weight_edit_budget(base_state, edited_nu).edited_params == 64

    edited_nd, info_nd = apply_core_norm_damping(
        model, damping_lambda=0.15, drift_basis=drift.basis[:, :1], target_norms=("norm1", "norm2")
    )
    assert 0 < info_nd["budget"]["edited_params"] <= 4 * 32
    assert info_nd["drift_weighted"] is True
    assert (
        compute_weight_edit_budget(base_state, edited_nd).edited_params
        == info_nd["budget"]["edited_params"]
    )


def test_assert_disjoint_splits_passes_and_rejects_overlap() -> None:
    """Disjoint-split verifier must accept 0-overlap splits and reject index or FEN leaks."""
    ok = assert_disjoint_splits(
        (50000, 50256),
        (0, 2048),
        calib_fens=["8/8/8/8/8/8/4K3/4k3 w - - 0 1"],
        eval_fens=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"],
    )
    assert ok["disjoint_verified"] is True
    assert ok["index_overlap"] == 0
    assert ok["fen_overlap"] == 0

    with pytest.raises(ValueError, match="overlaps evaluation range"):
        assert_disjoint_splits((0, 256), (200, 500))

    with pytest.raises(ValueError, match="FEN sets overlap"):
        assert_disjoint_splits(
            (50000, 50256),
            (0, 2048),
            calib_fens=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"],
            eval_fens=["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 5 10"],
        )


def test_evaluate_loop_sweep_tensors_parity_and_fields() -> None:
    """Single-pass multi-loop eval must match direct model(x, num_loops=R) logits and metrics."""
    model = _tiny_loop_model()
    planes, targets = _tiny_planes(6)

    out = evaluate_loop_sweep_tensors(
        model,
        planes,
        targets,
        loops=(1, 2, 4, 8),
        batch_size=4,
        halt_horizon=8,
        dynamics_horizon=8,
    )
    assert out["num_positions"] == 6
    assert out["evaluated_loops"] == [1, 2, 4, 8]
    assert out["halting"] is not None
    assert abs(sum(out["halting"]["mean_halt_probs"]) - 1.0) < 1e-3
    assert out["dynamics"]["norm_growth_ratio"] > 0.0
    assert len(out["dynamics"]["mean_step_deltas"]) == 8

    # Parity check vs direct forward at R=4
    with torch.no_grad():
        direct = model(planes, num_loops=4)
        direct_acc = float((direct["policy_logits"].argmax(dim=-1) == targets).float().mean())
    assert abs(out["results_by_loop"]["4"]["top1_acc"] - direct_acc) < 1e-5


def test_validation_error_paths() -> None:
    """Check error validation for invalid configs and missing halting gate."""
    model_no_halt = _tiny_loop_model(loop_regime="none")
    planes, _ = _tiny_planes(4)
    with pytest.raises(ValueError, match="halting_gate"):
        edit_halt_gate_surgery(model_no_halt, planes)
    with pytest.raises(ValueError, match="halting_gate"):
        collect_halt_gate_logits(model_no_halt, planes)

    model = _tiny_loop_model()
    with pytest.raises(ValueError, match="temp_scale"):
        edit_halt_gate_surgery(model, temp_scale=-0.1, bias_shift=0.0)
    with pytest.raises(ValueError, match="Unsupported drift subspace mode"):
        compute_drift_subspace(model, planes, mode="invalid")
    with pytest.raises(ValueError, match="damping_lambda"):
        apply_drift_projection_edit(model, torch.eye(32)[:, :2], damping_lambda=1.5)
    with pytest.raises(ValueError, match="damping_lambda"):
        apply_core_norm_damping(model, damping_lambda=1.0)


def test_run_wsp_edit_cli_helpers(tmp_path: Path) -> None:
    """Verify run_wsp_edit.py helper functions work end-to-end on synthetic tiny checkpoints."""
    from scripts.run_wsp_edit import (
        build_three_way_table,
        parse_loop_list,
        select_best_wsp_on_calibration,
    )

    assert parse_loop_list("1, 2, 4, 8, 8") == [1, 2, 4, 8]

    model = _tiny_loop_model()
    planes, targets = _tiny_planes(4)
    drift_svd = compute_drift_subspace(
        model, planes, rank_k=2, mode="svd", early_range=(0, 2), late_range=(2, 4)
    )
    drift_con = compute_drift_subspace(
        model, planes, rank_k=2, mode="contrast", early_range=(0, 2), late_range=(2, 4)
    )

    selected = select_best_wsp_on_calibration(
        model,
        planes,
        targets,
        drift_svd=drift_svd,
        drift_contrast=drift_con,
        calib_loops=(2, 4),
        halt_horizon=4,
        max_sparse_channels=2,
        max_edit_pct=1.0,
        batch_size=4,
    )
    assert "best_sparse_candidate" in selected
    assert "all_candidates" in selected
    assert selected["best_sparse_candidate"]["budget"]["edited_pct"] < 1.0

    # Verify table builder serialization
    eval_dummy = evaluate_loop_sweep_tensors(
        model, planes, targets, loops=(2, 4), batch_size=4, halt_horizon=4, dynamics_horizon=4
    )
    table = build_three_way_table(eval_dummy, eval_dummy, eval_dummy, loops=[2, 4])
    assert len(table) == 2
    assert table[0]["R"] == 2
    assert table[0]["wsp_minus_base_top1_pp"] == 0.0

    out_path = tmp_path / "summary.json"
    out_path.write_text(json.dumps(table), encoding="utf-8")
    assert json.loads(out_path.read_text(encoding="utf-8"))[0]["R"] == 2


def test_evaluate_loop_sweep_legal_masks_and_chunk_budget_resume(tmp_path: Path) -> None:
    """Verify legal_masks, halt_horizon >= 12 mass fields, and chunk_budget pause/resume."""
    from scripts.run_wsp_edit import (
        _eval_dataset_chunked,
        select_best_wsp_on_calibration,
    )

    model = _tiny_loop_model()
    planes, targets = _tiny_planes(4)
    legal_masks = torch.zeros((4, 1968), dtype=torch.bool)
    for i in range(4):
        legal_masks[i, targets[i]] = True
        legal_masks[i, (int(targets[i]) + 1) % 1968] = True

    sweep = evaluate_loop_sweep_tensors(
        model,
        planes,
        targets,
        loops=(1, 4, 12),
        batch_size=2,
        halt_horizon=12,
        dynamics_horizon=12,
        legal_masks=legal_masks,
    )
    assert sweep["halting"] is not None
    assert sweep["halting"]["halt_horizon"] == 12
    assert 0.0 <= sweep["halting"]["mass_9_16"] <= 1.0
    assert 0.0 <= sweep["halting"]["mass_12_16"] <= 1.0

    # Lazy calibration materialization must return builders without instantiating extra models
    drift_svd = compute_drift_subspace(
        model, planes, rank_k=2, mode="svd", early_range=(0, 2), late_range=(2, 4)
    )
    drift_con = compute_drift_subspace(
        model, planes, rank_k=2, mode="contrast", early_range=(0, 2), late_range=(2, 4)
    )
    lazy_sel = select_best_wsp_on_calibration(
        model,
        planes,
        targets,
        drift_svd=drift_svd,
        drift_contrast=drift_con,
        calib_loops=(2, 4),
        halt_horizon=4,
        max_sparse_channels=2,
        max_edit_pct=1.0,
        batch_size=4,
        cache_path=tmp_path / "calib_lazy.json",
        materialize_models=False,
    )
    assert lazy_sel["best_sparse_model"] is None
    assert lazy_sel["best_lowrank_model"] is None
    assert lazy_sel["best_sparse_candidate"]["name"] in lazy_sel["builders_by_name"]

    # Chunk budget pauses cleanly after 1 chunk and finishes bit-identically on resume
    paused = _eval_dataset_chunked(
        "test",
        "tiny",
        model,
        planes,
        targets,
        tmp_path,
        eval_loops=[1, 4, 8, 32],
        batch_size=2,
        chunk_size=2,
        legal_masks=legal_masks,
        chunk_budget=[1],
    )
    assert paused is None
    assert (tmp_path / "chunks" / "tiny_0000_0002.json").is_file()
    assert not (tmp_path / "chunks" / "tiny_0002_0004.json").is_file()

    resumed = _eval_dataset_chunked(
        "test",
        "tiny",
        model,
        planes,
        targets,
        tmp_path,
        eval_loops=[1, 4, 8, 32],
        batch_size=2,
        chunk_size=2,
        legal_masks=legal_masks,
        chunk_budget=[2],
    )
    assert resumed is not None
    assert resumed["num_positions"] == 4
    assert (tmp_path / "chunks" / "tiny_0002_0004.json").is_file()
