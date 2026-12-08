"""Unit and integration tests for INTERP #9-v2: Chess "Plato's Key"."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci, legal_move_mask
from chessfm.eval.puzzles import (
    PuzzleRecord,
    evaluate_puzzles_batched,
    make_torch_puzzle_predictor,
)
from chessfm.interp import (
    CanonicalPuzzlePlies,
    PlatosKeyTransform,
    RidgeLinearTransform,
    blend_square_states,
    build_canonical_puzzle_plies,
    build_oracle_pv_topk_masks,
    compare_conditions_on_subset,
    compose_platos_key_chain,
    compose_platos_keys,
    compose_ridge_maps,
    compute_dark_tactics_contingency,
    compute_orthogonality_error,
    compute_per_square_loop_delta,
    compute_reconstruction_metrics,
    compute_step_deltas,
    compute_subspace_alignment,
    evaluate_dark_tactics_recovery,
    evaluate_localized_surgery,
    evaluate_transitive_composition,
    evaluate_transplantation,
    extract_layer_states,
    extract_native_outputs,
    fit_platos_key,
    fit_random_orthogonal_key,
    fit_ridge_map,
    fit_unrotated_identity_key,
    forward_from_graft,
    holm_bonferroni_adjust,
    sample_random_square_masks,
    score_puzzle_predictions_exact,
    select_topk_squares,
    wilson_proportion_ci,
)
from chessfm.interp.platos_key import format_tap_key, parse_tap_index

_RUN_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_platos_key.py"
_DARK_TACTICS_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_dark_tactics_recovery.py"
)


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_platos_key_mod", _RUN_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_dark_tactics_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_dark_tactics_recovery_mod", _DARK_TACTICS_SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_fens_and_moves() -> list[tuple[str, str]]:
    """Return diverse legal chess positions (White & Black to move, castling, EP, promo)."""
    return [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", "c7c5"),
        ("rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "d7d6"),
        ("r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3", "a7a6"),
        ("rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3", "c7c5"),
        ("rnbqkbnr/ppp2ppp/4p3/2pPp3/8/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 4", "d5c6"),
        ("r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "e1g1"),
        ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 6 7", "e8g8"),
        ("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 6 7", "e1c1"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
        ("4k3/8/8/8/8/8/p7/4K3 b - - 0 1", "a2a1q"),
        ("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7", "c1g5"),
        ("r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQ - 4 8", "c4b3"),
        ("2kr3r/ppp2ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/2KR3R b - - 6 9", "h8e8"),
        ("8/5pk1/6p1/8/3R4/8/5PPP/6K1 w - - 0 30", "d4d7"),
        ("8/5pk1/6p1/8/3R4/8/5PPP/6K1 b - - 0 30", "g7f6"),
    ]


def _encode_sample_batch(
    n: int = 8,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    pairs = _sample_fens_and_moves()[:n]
    planes = np.stack([encode_fen_mode0(fen, flip_if_black=True) for fen, _ in pairs], axis=0)
    masks = np.stack(
        [legal_move_mask(chess.Board(fen), flipped=True) for fen, _ in pairs],
        axis=0,
    )
    recs = np.concatenate(
        [
            encode_position_to_chesspos64(fen, uci, cp_eval=30 * (i % 3 - 1))
            for i, (fen, uci) in enumerate(pairs)
        ]
    )
    best_moves = recs["target_move"].astype(np.int64)
    wdl = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (len(pairs), 1))
    return torch.from_numpy(planes), masks, best_moves, wdl


# ---------------------------------------------------------------------------
# 1. Synthetic Ground-Truth Procrustes Recovery, Semi-Orthogonality & Ridge
# ---------------------------------------------------------------------------


def test_fit_platos_key_exact_synthetic_orthogonal_recovery():
    rng = np.random.default_rng(123)
    n, d = 512, 32
    x_donor = rng.normal(loc=1.5, scale=2.0, size=(n, d))

    # Construct true orthogonal rotation R_true via QR decomposition
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    r_true = q
    alpha_true = 2.75
    mu_d_true = x_donor.mean(axis=0)
    mu_r_true = rng.normal(loc=-0.7, scale=1.2, size=(d,))
    x_recip = mu_r_true + alpha_true * ((x_donor - mu_d_true) @ r_true)

    pk = fit_platos_key(x_donor, x_recip)
    assert isinstance(pk, PlatosKeyTransform)
    assert pk.d_donor == d and pk.d_recipient == d
    assert pk.orthogonality_error < 1e-6
    assert compute_orthogonality_error(pk.rotation) < 1e-6
    assert np.max(np.abs(pk.rotation.T @ pk.rotation - np.eye(d))) < 1e-6
    assert np.max(np.abs(pk.rotation - r_true)) < 1e-5
    assert abs(pk.scale - alpha_true) < 1e-5
    assert pk.fit_r2 > 0.999999
    assert pk.fit_cosine > 0.999999

    # Verify transform on both numpy (float64 & float32) and torch.Tensor (3D)
    pred_np = pk.transform(x_donor)
    assert isinstance(pred_np, np.ndarray)
    assert pred_np.dtype == np.float64
    assert np.max(np.abs(pred_np - x_recip)) < 1e-5

    x_3d_t = torch.from_numpy(x_donor.reshape(8, 64, d).astype(np.float32))
    pred_t = pk.transform(x_3d_t)
    assert isinstance(pred_t, torch.Tensor)
    assert pred_t.shape == (8, 64, d)
    assert pred_t.dtype == torch.float32
    assert (
        float((pred_t - torch.from_numpy(x_recip.reshape(8, 64, d).astype(np.float32))).abs().max())
        < 1e-4
    )

    # 3D direct fitting matches 2D fitting identically
    pk_3d = fit_platos_key(x_donor.reshape(8, 64, d), x_recip.reshape(8, 64, d))
    assert abs(pk_3d.scale - pk.scale) < 1e-12
    assert np.max(np.abs(pk_3d.rotation - pk.rotation)) < 1e-12

    summary = pk.to_dict()
    assert summary["method"] == "platos_key_procrustes_svd"
    assert summary["is_cross_scale"] is False
    assert summary["orthogonality_error"] < 1e-6


def test_fit_platos_key_rectangular_semi_orthogonal_both_directions():
    rng = np.random.default_rng(777)

    # Case A: Down-projection d_d=64 -> d_r=32 (exact isotropic recovery)
    n = 1024
    # Orthonormalize columns of X_d so X_d^T X_d = c * I_64 for exact recovery check
    u_x, _ = np.linalg.qr(rng.normal(size=(n, 64)))
    x_donor = u_x * 10.0
    x_donor = x_donor - x_donor.mean(axis=0)
    # Re-orthogonalize after centering
    u_xc, _ = np.linalg.qr(x_donor)
    x_donor = u_xc * 10.0

    q_tall, _ = np.linalg.qr(rng.normal(size=(64, 32)))  # (64, 32), Q^T Q = I_32
    alpha_true = 1.85
    mu_r = rng.normal(size=(32,))
    x_recip_small = mu_r + alpha_true * (x_donor @ q_tall)

    pk_down = fit_platos_key(x_donor, x_recip_small)
    assert pk_down.rotation.shape == (64, 32)
    assert pk_down.orthogonality_error < 1e-6
    assert np.linalg.norm(pk_down.rotation.T @ pk_down.rotation - np.eye(32), ord="fro") < 1e-6
    assert np.max(np.abs(pk_down.rotation - q_tall)) < 1e-5
    assert abs(pk_down.scale - alpha_true) < 1e-5
    assert pk_down.fit_r2 > 0.999999
    assert pk_down.to_dict()["is_cross_scale"] is True

    # Case B: Up-projection d_d=32 -> d_r=64
    x_small = rng.normal(size=(512, 32))
    q_wide = q_tall.T  # (32, 64), Q Q^T = I_32
    x_recip_wide = rng.normal(size=(64,)) + 0.65 * (x_small @ q_wide)

    pk_up = fit_platos_key(x_small, x_recip_wide)
    assert pk_up.rotation.shape == (32, 64)
    assert pk_up.orthogonality_error < 1e-6
    assert np.linalg.norm(pk_up.rotation @ pk_up.rotation.T - np.eye(32), ord="fro") < 1e-6
    assert pk_up.scale > 0.0
    assert pk_up.fit_r2 > 0.99
    mapped_up = pk_up.transform(x_small)
    assert mapped_up.shape == (512, 64)


def test_fit_ridge_map_control_baseline_and_anisotropic_contrast():
    rng = np.random.default_rng(99)
    n, d_d, d_r = 400, 24, 16
    x_d = rng.normal(size=(n, d_d))
    # Strongly anisotropic non-orthogonal linear map
    w_true = rng.normal(size=(d_d, d_r)) * np.linspace(0.1, 5.0, d_r)[None, :]
    mu_r = rng.normal(size=(d_r,))
    x_r = mu_r + (x_d - x_d.mean(axis=0)) @ w_true

    pk = fit_platos_key(x_d, x_r)
    ridge_exact = fit_ridge_map(x_d, x_r, ridge_lambda=0.0)
    ridge_reg = fit_ridge_map(x_d, x_r, ridge_lambda=1e-2)

    assert isinstance(ridge_reg, RidgeLinearTransform)
    assert ridge_exact.d_donor == d_d and ridge_exact.d_recipient == d_r
    assert np.max(np.abs(ridge_exact.weight - w_true)) < 1e-5
    assert ridge_exact.fit_r2 > 0.999999
    # Unconstrained Ridge achieves strictly higher fit R^2 than rigid Procrustes on anisotropic target
    assert ridge_reg.fit_r2 > pk.fit_r2
    assert ridge_reg.to_dict()["method"] == "unconstrained_ridge_control"

    # Torch tensor transform matches numpy transform
    x_t = torch.from_numpy(x_d.astype(np.float32))
    pred_t = ridge_reg.transform(x_t)
    pred_np = ridge_reg.transform(x_d.astype(np.float32))
    assert np.allclose(pred_t.numpy(), pred_np, atol=1e-5)


def test_platos_key_validation_and_degenerate_edge_cases():
    # Constant donor activations (zero variance) -> scale falls back cleanly to 1.0
    x_const = np.ones((16, 8), dtype=np.float64) * 3.0
    y_const = np.ones((16, 8), dtype=np.float64) * -2.0
    pk = fit_platos_key(x_const, y_const)
    assert pk.scale == 1.0
    assert pk.fit_r2 == 1.0
    assert np.allclose(pk.transform(x_const), y_const)

    # Metrics helper checks
    m = compute_reconstruction_metrics(y_const, y_const)
    assert m["r2"] == 1.0 and m["mse"] == 0.0
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_reconstruction_metrics(np.ones((4, 8)), np.ones((4, 6)))

    with pytest.raises(ValueError, match="Sample count mismatch"):
        fit_platos_key(np.ones((10, 8)), np.ones((12, 8)))
    with pytest.raises(ValueError, match="non-finite"):
        fit_platos_key(np.array([[np.nan, 1.0]]), np.ones((1, 2)))
    with pytest.raises(ValueError, match="2D"):
        fit_platos_key(np.ones((8,)), np.ones((8,)))
    with pytest.raises(ValueError, match="non-empty"):
        fit_platos_key(np.zeros((0, 4)), np.zeros((0, 4)))
    with pytest.raises(ValueError, match="ridge_lambda"):
        fit_ridge_map(np.ones((4, 4)), np.ones((4, 4)), ridge_lambda=-1.0)
    with pytest.raises(ValueError, match="Sample count mismatch"):
        fit_ridge_map(np.ones((4, 4)), np.ones((5, 4)))
    with pytest.raises(ValueError, match="trailing dim"):
        pk.transform(np.ones((4, 5)))
    with pytest.raises(ValueError, match="trailing dim"):
        pk.transform(torch.ones((4, 5)))
    with pytest.raises(ValueError, match="2D"):
        compute_orthogonality_error(np.ones((4,)))

    # Tap key parsing & formatting edge cases
    assert parse_tap_index(4) == 4
    assert parse_tap_index("L12") == 12
    assert parse_tap_index("r6") == 6
    assert format_tap_key("12", looped=False) == "L12"
    assert format_tap_key(4, looped=True) == "r4"
    for bad in ("", "abc", -1, True, 3.5):
        with pytest.raises(ValueError):
            parse_tap_index(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Identity Graft Bit-Exactness (Dense & Looped across ALL tap points/regimes)
# ---------------------------------------------------------------------------


def test_identity_graft_exactness_dense_tiny_test_all_layers():
    torch.manual_seed(0)
    model = ChessTransformer(get_config("tiny_test"))
    model.train()  # Verify training mode is preserved after extraction & grafting

    x_planes, _, _, _ = _encode_sample_batch(n=6)
    native = extract_native_outputs(model, x_planes, device="cpu", batch_size=3)
    assert model.training is True

    all_taps = [0, 1, 2]
    states = extract_layer_states(model, x_planes, tap_points=all_taps, device="cpu", batch_size=3)
    assert model.training is True
    assert set(states.keys()) == {"L0", "L1", "L2"}
    # Ensure forward hooks were cleanly removed
    assert len(model.embedder._forward_hooks) == 0
    for block in model.blocks:
        assert len(block._forward_hooks) == 0

    for layer in all_taps:
        key = f"L{layer}"
        assert states[key].shape == (6, 64, model.config.d_model)
        graft_out = forward_from_graft(
            model,
            x_planes,
            states[key],
            inject_at=layer,
            device="cpu",
            batch_size=3,
        )
        assert model.training is True
        pol_diff = float((graft_out["policy_logits"] - native["policy_logits"]).abs().max().item())
        wdl_diff = float((graft_out["wdl_logits"] - native["wdl_logits"]).abs().max().item())
        mlh_diff = float((graft_out["mlh"] - native["mlh"]).abs().max().item())
        assert pol_diff < 1e-5, f"Dense identity graft drift at {key}: {pol_diff}"
        assert wdl_diff < 1e-5, f"Dense WDL drift at {key}: {wdl_diff}"
        assert mlh_diff < 1e-5, f"Dense MLH drift at {key}: {mlh_diff}"

    # String tap key & unbatched 2D input also work
    out_str = forward_from_graft(
        model, x_planes[0], states["L1"][0], inject_at="L1", device="cpu", batch_size=2
    )
    assert out_str["policy_logits"].shape == (1, model.config.num_policy_moves)
    assert (
        float((out_str["policy_logits"][0] - native["policy_logits"][0]).abs().max().item()) < 1e-5
    )


@pytest.mark.parametrize(
    "regime",
    ["ouro_halt", "huginn_dory", "mor_expert_choice", "uploop_loopres"],
)
def test_identity_graft_exactness_looped_tiny_test_all_regimes_and_loops(regime: str):
    torch.manual_seed(11)
    cfg = get_config("loop_tiny_test", loop_regime=regime)
    model = LoopChessTransformer(cfg)
    model.train()

    x_planes, _, _, _ = _encode_sample_batch(n=5)
    total_r = cfg.default_loops  # 4
    native = extract_native_outputs(model, x_planes, num_loops=total_r, device="cpu", batch_size=2)
    assert model.training is True

    taps = list(range(0, total_r + 1))  # 0, 1, 2, 3, 4
    states = extract_layer_states(model, x_planes, tap_points=taps, device="cpu", batch_size=2)
    assert model.training is True
    assert list(states.keys()) == [f"r{r}" for r in taps]

    for r in taps:
        key = f"r{r}"
        assert states[key].shape == (5, 64, cfg.d_model)
        graft_out = forward_from_graft(
            model,
            x_planes,
            states[key],
            inject_at=key,
            total_loops=total_r,
            device="cpu",
            batch_size=2,
        )
        assert model.training is True
        pol_diff = float((graft_out["policy_logits"] - native["policy_logits"]).abs().max().item())
        wdl_diff = float((graft_out["wdl_logits"] - native["wdl_logits"]).abs().max().item())
        assert pol_diff < 1e-5, f"Looped ({regime}) identity graft drift at {key}: {pol_diff}"
        assert wdl_diff < 1e-5, f"Looped ({regime}) WDL drift at {key}: {wdl_diff}"


def test_extract_and_graft_validation_errors():
    dense = ChessTransformer(get_config("tiny_test")).eval()
    looped = LoopChessTransformer(get_config("loop_tiny_test")).eval()
    x_planes, _, _, _ = _encode_sample_batch(n=2)
    fake_state = np.zeros((2, 64, dense.config.d_model), dtype=np.float32)

    with pytest.raises(ValueError, match="non-empty"):
        extract_layer_states(dense, x_planes, tap_points=[])
    with pytest.raises(ValueError, match="out of valid range"):
        extract_layer_states(dense, x_planes, tap_points=[99])
    with pytest.raises(ValueError, match="out of valid range"):
        extract_layer_states(looped, x_planes, tap_points=[999])
    with pytest.raises(ValueError, match="amp_dtype"):
        extract_layer_states(dense, x_planes, tap_points=[1], amp_dtype="int8")
    with pytest.raises(ValueError, match="batch_size"):
        extract_layer_states(dense, x_planes, tap_points=[1], batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        extract_native_outputs(dense, x_planes, batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        forward_from_graft(dense, x_planes, fake_state, inject_at=1, batch_size=0)
    with pytest.raises(ValueError, match="Batch size mismatch"):
        forward_from_graft(dense, x_planes, fake_state[:1], inject_at=1)
    with pytest.raises(ValueError, match="grafted_state must have shape"):
        forward_from_graft(dense, x_planes, np.zeros((2, 64, 8), dtype=np.float32), inject_at=1)
    with pytest.raises(ValueError, match="Dense inject_at"):
        forward_from_graft(dense, x_planes, fake_state, inject_at=5)
    with pytest.raises(ValueError, match="Looped inject_at"):
        forward_from_graft(looped, x_planes, fake_state, inject_at=5, total_loops=4)
    with pytest.raises(ValueError, match="total_loops"):
        forward_from_graft(looped, x_planes, fake_state, inject_at=1, total_loops=0)


# ---------------------------------------------------------------------------
# 3. Functional Transplantation Evaluation Suite (Self, Dense<->Looped, Cross-Scale)
# ---------------------------------------------------------------------------


def test_evaluate_transplantation_self_identity_perfect_causal_transport():
    torch.manual_seed(3)
    model = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()
    x_all, masks_all, best_all, wdl_all = _encode_sample_batch(n=12)
    x_fit, x_test = x_all[:6], x_all[6:]
    masks_test, best_test, wdl_test = masks_all[6:], best_all[6:], wdl_all[6:]

    fit_states = extract_layer_states(model, x_fit, tap_points=[2], device="cpu")["r2"]
    test_states = extract_layer_states(model, x_test, tap_points=[2], device="cpu")["r2"]
    native_test = extract_native_outputs(model, x_test, num_loops=4, device="cpu")

    pk = fit_platos_key(fit_states, fit_states)
    assert pk.orthogonality_error < 1e-6
    assert abs(pk.scale - 1.0) < 1e-5

    res = evaluate_transplantation(
        model,
        x_test,
        test_states,
        test_states,
        pk,
        inject_at=2,
        best_move_idx=best_test,
        donor_native_outputs=native_test,
        recipient_native_outputs=native_test,
        legal_masks=masks_test,
        wdl_targets=wdl_test,
        total_loops=4,
        device="cpu",
        batch_size=3,
    )

    fb = res["platos_key"]["full_board"]
    cf = res["platos_key"]["counterfactual_swap"]
    ceil = res["self_swap_ceiling"]

    assert fb["test_r2"] > 0.99999
    assert fb["test_cosine"] > 0.99999
    assert fb["donor_graft_top1_agreement"] == 1.0
    assert fb["recipient_graft_top1_agreement"] == 1.0
    assert fb["kl_donor_to_graft"] < 1e-6
    assert abs(fb["delta_top1_acc"]) < 1e-12

    # In ouro_halt, injecting state(B) at r=2 completely determines coda output => 100% causal transport
    assert ceil["legal_on_B_matches_recipient_B"] == 1.0
    assert cf["legal_on_B_matches_donor_B"] == 1.0
    assert cf["causal_transport_fraction_donor_B"] == pytest.approx(1.0, abs=1e-6)
    assert res["is_cross_scale"] is False


def test_evaluate_transplantation_dense_to_looped_and_ridge_control():
    torch.manual_seed(17)
    dense = ChessTransformer(get_config("tiny_test")).eval()
    torch.manual_seed(29)
    looped = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()

    x_all, masks_all, best_all, wdl_all = _encode_sample_batch(n=14)
    x_fit, x_test = x_all[:8], x_all[8:]
    masks_test, best_test, wdl_test = masks_all[8:], best_all[8:], wdl_all[8:]

    d_fit = extract_layer_states(dense, x_fit, tap_points=[2], device="cpu")["L2"]
    d_test = extract_layer_states(dense, x_test, tap_points=[2], device="cpu")["L2"]
    r_fit = extract_layer_states(looped, x_fit, tap_points=[2], device="cpu")["r2"]
    r_test = extract_layer_states(looped, x_test, tap_points=[2], device="cpu")["r2"]

    d_native = extract_native_outputs(dense, x_test, device="cpu")
    r_native = extract_native_outputs(looped, x_test, num_loops=4, device="cpu")

    pk = fit_platos_key(d_fit, r_fit)
    ridge = fit_ridge_map(d_fit, r_fit, ridge_lambda=1e-2)

    res = evaluate_transplantation(
        looped,
        x_test,
        d_test,
        r_test,
        pk,
        inject_at="r2",
        best_move_idx=best_test,
        donor_native_outputs=d_native,
        recipient_native_outputs=r_native,
        legal_masks=masks_test,
        wdl_targets=wdl_test,
        ridge_control=ridge,
        total_loops=4,
        device="cpu",
        batch_size=3,
    )

    assert res["num_test_boards"] == 6
    assert res["inject_at"] == "r2"
    assert res["recipient_is_looped"] is True
    assert "ridge_control" in res
    assert "platos_vs_ridge_delta" in res
    assert 0.0 <= res["platos_key"]["full_board"]["grafted_top1_acc"] <= 1.0
    assert 0.0 <= res["platos_key"]["full_board"]["donor_graft_top1_agreement"] <= 1.0
    assert res["platos_key"]["full_board"]["kl_donor_to_graft"] >= 0.0
    assert res["platos_key"]["full_board"]["grafted_wdl_acc"] is not None
    assert 0.0 <= res["platos_key"]["counterfactual_swap"]["legal_on_B_matches_donor_B"] <= 1.0
    assert res["self_swap_ceiling"]["legal_on_B_matches_recipient_B"] == 1.0


def test_evaluate_transplantation_cross_scale_64_to_32_and_single_board_edge():
    torch.manual_seed(41)
    donor_64 = ChessTransformer(get_config("tiny_test")).eval()  # d_model = 64
    torch.manual_seed(53)
    recip_cfg_32 = replace(
        get_config("loop_tiny_test", loop_regime="huginn_dory"),
        d_model=32,
        n_heads=4,
        d_ff=64,
    )
    recip_32 = LoopChessTransformer(recip_cfg_32).eval()  # d_model = 32

    x_all, masks_all, best_all, _ = _encode_sample_batch(n=12)
    x_fit, x_test = x_all[:6], x_all[6:]
    masks_test, best_test = masks_all[6:], best_all[6:]

    d_fit = extract_layer_states(donor_64, x_fit, tap_points=[2], device="cpu")["L2"]
    d_test = extract_layer_states(donor_64, x_test, tap_points=[2], device="cpu")["L2"]
    r_fit = extract_layer_states(recip_32, x_fit, tap_points=[2], device="cpu")["r2"]
    r_test = extract_layer_states(recip_32, x_test, tap_points=[2], device="cpu")["r2"]

    d_native = extract_native_outputs(donor_64, x_test, device="cpu")
    r_native = extract_native_outputs(recip_32, x_test, num_loops=4, device="cpu")

    pk = fit_platos_key(d_fit, r_fit)
    assert pk.rotation.shape == (64, 32)
    assert pk.orthogonality_error < 1e-6

    res = evaluate_transplantation(
        recip_32,
        x_test,
        d_test,
        r_test,
        pk,
        inject_at=2,
        best_move_idx=best_test,
        donor_native_outputs=d_native,
        recipient_native_outputs=r_native,
        legal_masks=masks_test,
        total_loops=4,
        device="cpu",
    )

    assert res["is_cross_scale"] is True
    assert res["d_donor"] == 64
    assert res["d_recipient"] == 32
    fb = res["platos_key"]["full_board"]
    expected_delta = fb["grafted_top1_acc"] - res["native_baselines"]["recipient_top1_acc"]
    assert fb["delta_top1_acc"] == pytest.approx(expected_delta, abs=1e-12)
    assert fb["grafted_wdl_acc"] is None

    # Single-board edge case with legal_masks=None skips counterfactual cleanly
    res_single = evaluate_transplantation(
        recip_32,
        x_test[:1],
        d_test[:1],
        r_test[:1],
        pk,
        inject_at=2,
        best_move_idx=best_test[:1],
        donor_native_outputs={k: v[:1] for k, v in d_native.items()},
        recipient_native_outputs={k: v[:1] for k, v in r_native.items()},
        legal_masks=None,
        total_loops=4,
        device="cpu",
    )
    assert res_single["self_swap_ceiling"]["skipped"] is True
    assert res_single["platos_key"]["counterfactual_swap"]["skipped"] is True
    assert res_single["platos_key"]["full_board"]["grafted_legal_argmax_rate"] == 1.0


# ---------------------------------------------------------------------------
# 4. CLI Script & ChessPos64 End-to-End Integration
# ---------------------------------------------------------------------------


def test_cli_canonical_legal_mask_exact_parity():
    cli = _load_cli_module()
    pairs = _sample_fens_and_moves()
    recs = np.concatenate([encode_position_to_chesspos64(fen, uci) for fen, uci in pairs])
    reconstructed = cli.reconstruct_canonical_legal_masks(recs)

    for i, (fen, _uci) in enumerate(pairs):
        expected = legal_move_mask(chess.Board(fen), flipped=True)
        assert np.array_equal(reconstructed[i], expected), f"Legal mask mismatch for FEN {fen}"

    # Verify _record_board_key masks meta_flags & 0x1F (ignoring repetition and has_soft bits)
    fen0, uci0 = pairs[0]
    rec_plain = encode_position_to_chesspos64(fen0, uci0, repetition=0)
    rec_rep_soft = encode_position_to_chesspos64(
        fen0, uci0, repetition=2, soft_top2=("d2d4",), soft_probs=(200, 55, 0)
    )
    assert int(rec_plain["meta_flags"][0]) != int(rec_rep_soft["meta_flags"][0])
    assert cli._record_board_key(rec_plain[0]) == cli._record_board_key(rec_rep_soft[0])


def test_cli_run_platos_key_end_to_end_bidirectional_with_ridge(tmp_path: Path):
    cli = _load_cli_module()
    pairs = _sample_fens_and_moves()
    # Add duplicate first record to verify board-key deduplication guarantees zero fit/test leakage
    records = np.concatenate(
        [encode_position_to_chesspos64(fen, uci) for fen, uci in pairs]
        + [encode_position_to_chesspos64(pairs[0][0], pairs[0][1])]
    )
    shard_path = tmp_path / "val_shard.bin"
    write_shard_atomic(records, shard_path)

    torch.manual_seed(5)
    dense = ChessTransformer(get_config("tiny_test")).eval()
    torch.manual_seed(9)
    looped = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()

    donor_ckpt = tmp_path / "donor_dense.safetensors"
    recip_ckpt = tmp_path / "recip_looped.safetensors"
    save_file(dense.state_dict(), str(donor_ckpt))
    save_file(looped.state_dict(), str(recip_ckpt))

    out_json = tmp_path / "platos_key_report.json"
    cli.main(
        [
            "--donor-ckpt",
            str(donor_ckpt),
            "--donor-preset",
            "tiny_test",
            "--donor-taps",
            "1,2",
            "--recipient-ckpt",
            str(recip_ckpt),
            "--recipient-preset",
            "loop_tiny_test",
            "--recipient-looped",
            "--recipient-taps",
            "1,2,4",
            "--val-shard",
            str(shard_path),
            "--n-fit",
            "8",
            "--n-test",
            "6",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--include-ridge-control",
            "--bidirectional",
            "--output",
            str(out_json),
        ]
    )

    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["experiment"] == "interp_9_v2_platos_key"
    assert report["bidirectional"] is True
    assert report["include_ridge_control"] is True
    assert report["dataset"]["n_fit"] == 8
    assert report["dataset"]["n_test"] == 6

    # Identity graft exactness verified for both models
    for tap_diff in report["identity_graft_verification"]["recipient_max_abs_diff_by_tap"].values():
        assert tap_diff < 1e-5
    for tap_diff in report["identity_graft_verification"]["donor_max_abs_diff_by_tap"].values():
        assert tap_diff < 1e-5

    # Forward (2x3 = 6 pairs) and Reverse (3x2 = 6 pairs) grids populated cleanly
    assert report["forward"]["num_pairs"] == 6
    assert report["reverse"]["num_pairs"] == 6
    assert "L2_to_r4" in report["forward"]["pairs"]
    assert "r4_to_L2" in report["reverse"]["pairs"]
    assert "ridge_control" in report["forward"]["pairs"]["L2_to_r4"]
    assert report["forward"]["summary"]["best_pair_by_top1_acc"] is not None
    assert report["reverse"]["summary"]["best_pair_by_top1_acc"] is not None


# ---------------------------------------------------------------------------
# 5. INTERP #9b-v2: 3-Model Transitive Composition Tests
# ---------------------------------------------------------------------------


def _assert_all_finite_json(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_json(v, f"{path}[{idx}]")
    elif isinstance(obj, float):
        assert np.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_compose_platos_keys_exact_equivalence_and_semi_orthogonality():
    rng = np.random.default_rng(2026)
    n_fit, n_test = 256, 64
    d_a, d_b, d_c = 32, 32, 16

    # Orthonormalize centered x_a_fit so X_a^T X_a = c * I (exact rectangular Procrustes recovery)
    raw_fit = rng.normal(size=(n_fit, d_a))
    raw_fit = raw_fit - raw_fit.mean(axis=0)
    u_fit, _ = np.linalg.qr(raw_fit)
    mu_a_true = rng.normal(loc=0.7, scale=1.0, size=(d_a,))
    x_a_fit = mu_a_true + u_fit * 10.0
    x_a_test = mu_a_true + rng.normal(scale=1.5, size=(n_test, d_a))
    x_a_all = np.concatenate([x_a_fit, x_a_test], axis=0)

    q1, _ = np.linalg.qr(rng.normal(size=(d_a, d_b)))
    q2, _ = np.linalg.qr(rng.normal(size=(d_b, d_c)))  # (32, 16), Q2^T Q2 = I_16
    alpha1, alpha2 = 1.7, 0.8
    mu_b_true = rng.normal(loc=-0.4, scale=1.0, size=(d_b,))
    mu_c_true = rng.normal(loc=1.1, scale=0.9, size=(d_c,))

    x_b_all = mu_b_true + alpha1 * ((x_a_all - mu_a_true) @ q1)
    x_c_all = mu_c_true + alpha2 * ((x_b_all - mu_b_true) @ q2)

    x_b_fit = x_b_all[:n_fit]
    x_c_fit = x_c_all[:n_fit]

    # Case 1: Same fit set (mu_B1 == mu_B2)
    k1 = fit_platos_key(x_a_fit, x_b_fit)
    k2 = fit_platos_key(x_b_fit, x_c_fit)
    composed = compose_platos_keys(k1, k2)

    assert composed.rotation.shape == (d_a, d_c)
    assert np.allclose(composed.rotation, k1.rotation @ k2.rotation, atol=1e-12)
    assert composed.orthogonality_error < 1e-12
    assert np.linalg.norm(composed.rotation.T @ composed.rotation - np.eye(d_c), ord="fro") < 1e-12

    # Exact algebraic equivalence: T_chain(x) == T_2(T_1(x)) in float64 & 3D Torch
    seq_np = k2.transform(k1.transform(x_a_test))
    chain_np = composed.transform(x_a_test)
    assert np.max(np.abs(chain_np - seq_np)) < 1e-12

    x_3d_t = torch.from_numpy(x_a_test.reshape(1, 64, d_a).astype(np.float32))
    seq_t = k2.transform(k1.transform(x_3d_t))
    chain_t = composed.transform(x_3d_t)
    assert float((chain_t - seq_t).abs().max().item()) < 1e-5

    # JSON serialization safety when fit arrays are omitted (None, never NaN)
    d_no_fit = composed.to_dict()
    assert d_no_fit["fit_r2"] is None
    assert d_no_fit["fit_cosine"] is None
    json_str = json.dumps(d_no_fit, allow_nan=False)
    assert "NaN" not in json_str

    # With fit arrays provided, fit_r2 > 0.999999 and matches compose_platos_key_chain bit-for-bit
    composed_with_fit = compose_platos_keys(k1, k2, X_donor=x_a_fit, X_recipient=x_c_fit)
    assert composed_with_fit.fit_r2 > 0.999999
    assert composed_with_fit.fit_cosine > 0.999999
    chained = compose_platos_key_chain([k1, k2], X_donor=x_a_fit, X_recipient=x_c_fit)
    assert np.array_equal(chained.rotation, composed_with_fit.rotation)
    assert np.array_equal(chained.mu_recipient, composed_with_fit.mu_recipient)
    assert chained.scale == composed_with_fit.scale

    # Case 2: Strictly disjoint fit splits (mu_B1 != mu_B2) -> exact mean-offset handling
    k1_disj = fit_platos_key(x_a_fit[:128], x_b_fit[:128])
    k2_disj = fit_platos_key(x_b_fit[128:], x_c_fit[128:])
    assert np.linalg.norm(k1_disj.mu_recipient - k2_disj.mu_donor) > 1e-3
    composed_disj = compose_platos_keys(k1_disj, k2_disj)
    assert composed_disj.orthogonality_error < 1e-12
    assert (
        np.max(
            np.abs(
                composed_disj.transform(x_a_test) - k2_disj.transform(k1_disj.transform(x_a_test))
            )
        )
        < 1e-12
    )

    # Case 3: Monotonic expansion (16 -> 32 -> 32) preserves R R^T = I_16
    k_up_1 = fit_platos_key(x_c_fit, x_b_fit)
    k_up_2 = fit_platos_key(x_b_fit, x_a_fit)
    comp_up = compose_platos_keys(k_up_1, k_up_2)
    assert comp_up.rotation.shape == (16, 32)
    assert comp_up.orthogonality_error < 1e-12
    assert np.linalg.norm(comp_up.rotation @ comp_up.rotation.T - np.eye(16), ord="fro") < 1e-12

    # Case 4: Non-monotonic bottleneck (32 -> 16 -> 32)
    comp_bn_exact = compose_platos_keys(
        k2, k_up_1, reorthogonalize=False
    )  # 32 -> 16 -> 32? Wait: k2 is 32->16, k_up_1 is 16->32
    assert comp_bn_exact.rotation.shape == (32, 32)
    assert comp_bn_exact.orthogonality_error > 1.0  # rank 16 cannot be full 32x32 orthogonal
    assert (
        np.max(
            np.abs(
                comp_bn_exact.transform(x_b_fit[:16]) - k_up_1.transform(k2.transform(x_b_fit[:16]))
            )
        )
        < 1e-12
    )
    comp_bn_reorth = compose_platos_keys(k2, k_up_1, reorthogonalize=True)
    assert comp_bn_reorth.orthogonality_error < 1e-12

    # 3-hop chain check
    k_c_to_b = fit_platos_key(x_c_fit, x_b_fit)
    chain3 = compose_platos_key_chain([k1, k2, k_c_to_b])
    assert chain3.rotation.shape == (d_a, d_b)
    assert (
        np.max(
            np.abs(
                chain3.transform(x_a_test)
                - k_c_to_b.transform(k2.transform(k1.transform(x_a_test)))
            )
        )
        < 1e-12
    )

    # Validation errors
    with pytest.raises(ValueError, match="Incompatible key dimensions"):
        compose_platos_keys(k2, k1)  # (32->16) followed by (32->32)
    with pytest.raises(ValueError, match="both be provided"):
        compose_platos_keys(k1, k2, X_donor=x_a_fit)
    with pytest.raises(ValueError, match="Sample count mismatch"):
        compose_platos_keys(k1, k2, X_donor=x_a_fit[:10], X_recipient=x_c_fit[:12])
    with pytest.raises(ValueError, match="Feature dim mismatch"):
        compose_platos_keys(k1, k2, X_donor=x_a_fit[:, :10], X_recipient=x_c_fit)
    with pytest.raises(ValueError, match="at least 2"):
        compose_platos_key_chain([k1])
    with pytest.raises(ValueError, match="both be provided"):
        compose_platos_key_chain([k1, k2], X_recipient=x_c_fit)


def test_compose_ridge_maps_random_orthogonal_and_subspace_alignment():
    rng = np.random.default_rng(314)
    x_a = rng.normal(size=(200, 24))
    x_b = rng.normal(loc=0.5, size=(200, 20))
    x_c = rng.normal(loc=-0.3, size=(200, 12))

    # Disjoint-fit Ridge composition matches sequential transform bit-exact
    r1 = fit_ridge_map(x_a[:100], x_b[:100], ridge_lambda=1e-2)
    r2 = fit_ridge_map(x_b[100:], x_c[100:], ridge_lambda=5e-2)
    r_chain = compose_ridge_maps(r1, r2)
    assert r_chain.ridge_lambda == pytest.approx(5e-2)
    assert r_chain.to_dict()["fit_r2"] is None
    assert np.max(np.abs(r_chain.transform(x_a) - r2.transform(r1.transform(x_a)))) < 1e-12

    r_chain_fit = compose_ridge_maps(r1, r2, X_donor=x_a, X_recipient=x_c)
    assert np.isfinite(r_chain_fit.fit_r2) and np.isfinite(r_chain_fit.fit_cosine)

    with pytest.raises(ValueError, match="Incompatible Ridge"):
        compose_ridge_maps(r2, r1)
    with pytest.raises(ValueError, match="both be provided"):
        compose_ridge_maps(r1, r2, X_donor=x_a)
    with pytest.raises(ValueError, match="Sample count mismatch"):
        compose_ridge_maps(r1, r2, X_donor=x_a[:10], X_recipient=x_c[:12])
    with pytest.raises(ValueError, match="Feature dim mismatch"):
        compose_ridge_maps(r1, r2, X_donor=x_a[:, :8], X_recipient=x_c)

    # Haar-uniform random orthogonal key: square, down-proj, up-proj, determinism, norm-matching
    rk_down_a = fit_random_orthogonal_key(x_a, x_c, seed=7)
    rk_down_b = fit_random_orthogonal_key(x_a, x_c, seed=7)
    rk_down_c = fit_random_orthogonal_key(x_a, x_c, seed=8)
    assert rk_down_a.rotation.shape == (24, 12)
    assert rk_down_a.orthogonality_error < 1e-12
    assert rk_down_a.scale > 0.0 and np.isfinite(rk_down_a.scale)
    assert np.array_equal(rk_down_a.rotation, rk_down_b.rotation)
    assert not np.allclose(rk_down_a.rotation, rk_down_c.rotation)

    # Verify match_norm=True matches RMS Frobenius norm of centered recipient states
    x_ac = x_a - x_a.mean(axis=0)
    x_cc = x_c - x_c.mean(axis=0)
    mapped_centered = rk_down_a.scale * (x_ac @ rk_down_a.rotation)
    assert np.linalg.norm(mapped_centered) == pytest.approx(np.linalg.norm(x_cc), rel=1e-10)

    # Up-projection (12 -> 24) and match_norm=False branch
    rk_up = fit_random_orthogonal_key(x_c, x_a, seed=11, match_norm=False)
    assert rk_up.rotation.shape == (12, 24)
    assert rk_up.orthogonality_error < 1e-12
    assert rk_up.scale > 0.0
    # Zero-variance donor edge case
    rk_const = fit_random_orthogonal_key(np.ones((10, 8)), np.ones((10, 8)), seed=0)
    assert rk_const.scale == 1.0
    with pytest.raises(ValueError, match="Sample count mismatch"):
        fit_random_orthogonal_key(x_a[:10], x_c[:12])

    # Subspace alignment: identity, orthogonal complement, rectangular wide, validation errors
    q_full, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    q_left = q_full[:, :8]
    q_right = q_full[:, 8:]

    align_same = compute_subspace_alignment(q_left, q_left)
    assert align_same["mean_principal_cosine"] == pytest.approx(1.0, abs=1e-12)
    assert align_same["min_principal_cosine"] == pytest.approx(1.0, abs=1e-12)
    assert align_same["frobenius_similarity"] == pytest.approx(1.0, abs=1e-12)
    assert align_same["relative_matrix_diff"] == pytest.approx(0.0, abs=1e-12)

    align_orth = compute_subspace_alignment(q_left, q_right)
    assert align_orth["mean_principal_cosine"] == pytest.approx(0.0, abs=1e-12)
    assert align_orth["frobenius_similarity"] == pytest.approx(0.0, abs=1e-12)

    align_wide = compute_subspace_alignment(q_left.T, q_left.T)
    assert align_wide["mean_principal_cosine"] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="2D"):
        compute_subspace_alignment(np.ones((4,)), np.ones((4,)))
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_subspace_alignment(q_left, q_left.T)
    with pytest.raises(ValueError, match="non-empty"):
        compute_subspace_alignment(np.zeros((0, 4)), np.zeros((0, 4)))


def test_evaluate_transitive_composition_end_to_end_tiny_models():
    torch.manual_seed(101)
    model_a = ChessTransformer(get_config("tiny_test")).eval()  # d=64
    torch.manual_seed(102)
    model_b = LoopChessTransformer(
        get_config("loop_tiny_test", loop_regime="ouro_halt")
    ).eval()  # d=64
    torch.manual_seed(103)
    cfg_c = replace(
        get_config("loop_tiny_test", loop_regime="ouro_halt"),
        d_model=32,
        n_heads=4,
        d_ff=64,
    )
    model_c = LoopChessTransformer(cfg_c).eval()  # d=32

    x_all, masks_all, best_all, wdl_all = _encode_sample_batch(n=14)
    x_fit, x_test = x_all[:8], x_all[8:]
    masks_test, best_test, wdl_test = masks_all[8:], best_all[8:], wdl_all[8:]

    a_fit = extract_layer_states(model_a, x_fit, tap_points=[2], device="cpu")["L2"]
    a_test = extract_layer_states(model_a, x_test, tap_points=[2], device="cpu")["L2"]
    b_fit = extract_layer_states(model_b, x_fit, tap_points=[2], device="cpu")["r2"]
    c_fit = extract_layer_states(model_c, x_fit, tap_points=[2], device="cpu")["r2"]
    c_test = extract_layer_states(model_c, x_test, tap_points=[2], device="cpu")["r2"]

    a_native = extract_native_outputs(model_a, x_test, device="cpu")
    c_native = extract_native_outputs(model_c, x_test, num_loops=4, device="cpu")

    k1 = fit_platos_key(a_fit, b_fit)
    k2 = fit_platos_key(b_fit, c_fit)
    k_chain = compose_platos_keys(k1, k2, X_donor=a_fit, X_recipient=c_fit)
    k_direct = fit_platos_key(a_fit, c_fit)
    r_chain = compose_ridge_maps(fit_ridge_map(a_fit, b_fit), fit_ridge_map(b_fit, c_fit))
    r_direct = fit_ridge_map(a_fit, c_fit)
    k_rand = fit_random_orthogonal_key(a_fit, c_fit, seed=42)

    res = evaluate_transitive_composition(
        model_c,
        x_test,
        a_test,
        c_test,
        k_chain,
        k_direct,
        inject_at="r2",
        best_move_idx=best_test,
        donor_native_outputs=a_native,
        recipient_native_outputs=c_native,
        legal_masks=masks_test,
        wdl_targets=wdl_test,
        composed_ridge=r_chain,
        direct_ridge=r_direct,
        random_key=k_rand,
        total_loops=4,
        device="cpu",
        batch_size=3,
    )

    _assert_all_finite_json(res)
    assert res["num_test_boards"] == 6
    assert res["is_cross_scale"] is True
    assert res["d_donor"] == 64 and res["d_recipient"] == 32
    comp = res["comparison"]
    assert 0.0 <= comp["chain_vs_direct_top1_agreement"] <= 1.0
    assert comp["kl_direct_to_chain"] >= 0.0
    assert "mean_principal_cosine" in comp["subspace_alignment"]
    assert "composed_ridge" in res and "direct_ridge" in res
    assert "random_orthogonal_control" in res
    assert "composed_vs_random_top1_diff" in comp
    assert "composed_platos_vs_composed_ridge_top1_diff" in comp
    assert res["composed"]["transform"]["orthogonality_error"] < 1e-12

    # Single-board edge case skips counterfactual cleanly
    res_1 = evaluate_transitive_composition(
        model_c,
        x_test[:1],
        a_test[:1],
        c_test[:1],
        k_chain,
        k_direct,
        inject_at=2,
        best_move_idx=best_test[:1],
        donor_native_outputs={k: v[:1] for k, v in a_native.items()},
        recipient_native_outputs={k: v[:1] for k, v in c_native.items()},
        legal_masks=None,
        total_loops=4,
        device="cpu",
    )
    assert res_1["self_swap_ceiling"]["skipped"] is True
    assert res_1["comparison"]["cf_b_retention_pct"] is None

    # Shape mismatch validation error
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_transitive_composition(
            model_c,
            x_test,
            a_test,
            c_test,
            k1,
            k_direct,
            inject_at=2,
            best_move_idx=best_test,
            donor_native_outputs=a_native,
            recipient_native_outputs=c_native,
        )


# ---------------------------------------------------------------------------
# 6. INTERP #9c-v2: Localized Square-Selective PV-Square Surgery Tests
# ---------------------------------------------------------------------------


def test_localized_surgery_helpers_determinism_and_masks():
    rng = np.random.default_rng(55)
    t_steps, batch_n, num_sq, d_dim = 5, 4, 64, 16
    states_np = rng.normal(size=(t_steps, batch_n, num_sq, d_dim)).astype(np.float32)
    states_list = [torch.from_numpy(states_np[t]) for t in range(t_steps)]

    # Exact parity with INTERP #7c-v2 compute_step_deltas(states)["per_square_deltas"].sum(dim=1)
    cum = compute_per_square_loop_delta(states_list, mode="cumulative_step_delta")
    expected_cum = compute_step_deltas(states_list)["per_square_deltas"].sum(dim=1).numpy()
    assert cum.shape == (batch_n, num_sq)
    assert cum.dtype == np.float64
    assert np.allclose(cum, expected_cum, atol=1e-5)

    # Also verify pre-stacked numpy array, unbatched (T, S, D), net_displacement, and last_step
    cum_arr = compute_per_square_loop_delta(states_np, mode="cumulative_step_delta")
    assert np.allclose(cum_arr, cum, atol=1e-12)
    cum_unbatched = compute_per_square_loop_delta(states_np[:, 0], mode="cumulative_step_delta")
    assert cum_unbatched.shape == (1, num_sq)
    assert np.allclose(cum_unbatched[0], cum[0], atol=1e-12)

    net = compute_per_square_loop_delta(states_np, mode="net_displacement")
    expected_net = np.linalg.norm(
        states_np[-1].astype(np.float64) - states_np[0].astype(np.float64), axis=-1
    )
    assert np.allclose(net, expected_net, atol=1e-6)

    last = compute_per_square_loop_delta(states_np, mode="last_step")
    expected_last = np.linalg.norm(
        states_np[-1].astype(np.float64) - states_np[-2].astype(np.float64), axis=-1
    )
    assert np.allclose(last, expected_last, atol=1e-6)

    with pytest.raises(ValueError, match="mode must be one of"):
        compute_per_square_loop_delta(states_np, mode="invalid_mode")
    with pytest.raises(ValueError, match="at least 2"):
        compute_per_square_loop_delta([states_list[0]])
    with pytest.raises(ValueError, match="non-finite"):
        bad_states = states_np.copy()
        bad_states[0, 0, 0, 0] = np.nan
        compute_per_square_loop_delta(bad_states)

    # select_topk_squares: largest=True, largest=False, deterministic tie-breaking, validation
    scores = np.array(
        [
            [1.0, 5.0, 5.0, 2.0, 0.5, 3.0],
            [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    top_idx, top_mask = select_topk_squares(scores, k=3, largest=True)
    assert top_idx.tolist() == [[1, 2, 5], [0, 1, 2]]
    assert top_mask.sum(axis=-1).tolist() == [3, 3]
    assert top_mask[0, [1, 2, 5]].all()

    bot_idx, bot_mask = select_topk_squares(torch.from_numpy(scores), k=2, largest=False)
    assert bot_idx.tolist() == [[4, 0], [0, 1]]
    assert bot_mask.sum(axis=-1).tolist() == [2, 2]

    with pytest.raises(ValueError, match="2D"):
        select_topk_squares(np.ones((6,)), k=2)
    with pytest.raises(ValueError, match="in \\[1, 6\\]"):
        select_topk_squares(scores, k=0)
    with pytest.raises(ValueError, match="in \\[1, 6\\]"):
        select_topk_squares(scores, k=7)
    with pytest.raises(ValueError, match="non-finite"):
        select_topk_squares(np.array([[1.0, np.inf]]), k=1)

    # sample_random_square_masks: exact k, reproducibility, seed variation
    rm1 = sample_random_square_masks(10, k=8, num_squares=64, seed=123)
    rm2 = sample_random_square_masks(10, k=8, num_squares=64, seed=123)
    rm3 = sample_random_square_masks(10, k=8, num_squares=64, seed=456)
    assert rm1.shape == (10, 64) and rm1.dtype == bool
    assert np.all(rm1.sum(axis=-1) == 8)
    assert np.array_equal(rm1, rm2)
    assert not np.array_equal(rm1, rm3)

    with pytest.raises(ValueError, match="batch_size"):
        sample_random_square_masks(0, k=8)
    with pytest.raises(ValueError, match="in \\[1, 64\\]"):
        sample_random_square_masks(4, k=65)

    # blend_square_states: all-False, all-True, partial splice, validation
    base = rng.normal(size=(3, 64, 16)).astype(np.float32)
    donor = rng.normal(size=(3, 64, 16)).astype(np.float32)
    all_false = np.zeros((3, 64), dtype=bool)
    all_true = np.ones((3, 64), dtype=bool)
    assert np.array_equal(blend_square_states(base, donor, all_false), base)
    assert np.array_equal(blend_square_states(base, donor, all_true), donor)

    partial = sample_random_square_masks(3, k=8, num_squares=64, seed=9)
    blended = blend_square_states(base, donor, partial)
    assert blended.dtype == np.float32
    for b in range(3):
        assert np.array_equal(blended[b, partial[b]], donor[b, partial[b]])
        assert np.array_equal(blended[b, ~partial[b]], base[b, ~partial[b]])

    with pytest.raises(ValueError, match="State shape mismatch"):
        blend_square_states(base, donor[:, :, :8], partial)
    with pytest.raises(ValueError, match="square_mask must have shape"):
        blend_square_states(base, donor, partial[:, :32])


def test_evaluate_localized_surgery_end_to_end_same_and_cross_scale():
    torch.manual_seed(201)
    loop_64 = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()
    torch.manual_seed(202)
    dense_64 = ChessTransformer(get_config("tiny_test")).eval()
    torch.manual_seed(203)
    cfg_32 = replace(
        get_config("loop_tiny_test", loop_regime="ouro_halt"),
        d_model=32,
        n_heads=4,
        d_ff=64,
    )
    loop_32 = LoopChessTransformer(cfg_32).eval()

    x_all, masks_all, best_all, wdl_all = _encode_sample_batch(n=14)
    x_fit, x_test = x_all[:8], x_all[8:]
    masks_test, best_test, wdl_test = masks_all[8:], best_all[8:], wdl_all[8:]

    # Extract full r0..r4 trajectory from loop_64 for exact cumulative loop-delta heatmap
    loop64_fit_r4 = extract_layer_states(loop_64, x_fit, tap_points=[4], device="cpu")["r4"]
    loop64_test_traj = extract_layer_states(
        loop_64, x_test, tap_points=[0, 1, 2, 3, 4], device="cpu"
    )
    loop64_scores = compute_per_square_loop_delta(
        [loop64_test_traj[f"r{r}"] for r in range(5)],
        mode="cumulative_step_delta",
    )
    loop64_native = extract_native_outputs(loop_64, x_test, num_loops=4, device="cpu")

    # (A) Same-scale reverse: loop_tiny_test (64) -> tiny_test (64)
    dense_fit_l1 = extract_layer_states(dense_64, x_fit, tap_points=[1], device="cpu")["L1"]
    dense_test_l1 = extract_layer_states(dense_64, x_test, tap_points=[1], device="cpu")["L1"]
    dense_native = extract_native_outputs(dense_64, x_test, device="cpu")

    pk_rev = fit_platos_key(loop64_fit_r4, dense_fit_l1)
    ref_full = evaluate_transplantation(
        dense_64,
        x_test,
        loop64_test_traj["r4"],
        dense_test_l1,
        pk_rev,
        inject_at="L1",
        best_move_idx=best_test,
        donor_native_outputs=loop64_native,
        recipient_native_outputs=dense_native,
        legal_masks=masks_test,
        wdl_targets=wdl_test,
        device="cpu",
        batch_size=3,
    )

    loc_rev = evaluate_localized_surgery(
        dense_64,
        x_test,
        loop64_test_traj["r4"],
        dense_test_l1,
        pk_rev,
        loop64_scores,
        inject_at="L1",
        best_move_idx=best_test,
        donor_native_outputs=loop64_native,
        recipient_native_outputs=dense_native,
        k_squares=8,
        random_seeds=(0, 1, 2),
        include_bottom_k=True,
        include_same_board=True,
        legal_masks=masks_test,
        wdl_targets=wdl_test,
        device="cpu",
        batch_size=3,
    )

    _assert_all_finite_json(loc_rev)
    cf_rev = loc_rev["counterfactual"]
    ref_cf = ref_full["platos_key"]["counterfactual_swap"]

    # Verify all_64 matches evaluate_transplantation identically (atol=1e-6)
    for key in (
        "legal_on_B_matches_donor_B",
        "legal_on_B_matches_stockfish_B",
        "legal_on_A_flipped_from_recipient_A",
        "unconstrained_matches_donor_B",
        "kl_donor_B_to_swap",
    ):
        assert cf_rev["all_64"][key] == pytest.approx(ref_cf[key], abs=1e-6)

    # Verify random_k 3-seed aggregation, bottom_k, self_swap_top_k, same_board, MWU p-values
    assert cf_rev["random_k"]["seeds"] == [0, 1, 2]
    assert len(cf_rev["random_k"]["per_seed"]) == 3
    assert "bottom_k" in cf_rev
    assert "self_swap_top_k" in cf_rev
    assert "same_board" in loc_rev
    assert "pv_from_to_coverage" in cf_rev["top_k_pv"]
    stats = cf_rev["localization_summary"]["statistical_tests"]
    assert 0.0 <= stats["top_k_vs_random_k_delta_prob_mwu"]["p_value"] <= 1.0
    assert 0.0 <= stats["top_k_vs_random_k_kl_reduction_mwu"]["p_value"] <= 1.0
    assert 0.0 <= stats["top_k_vs_bottom_k_delta_prob_mwu"]["p_value"] <= 1.0
    assert np.isfinite(cf_rev["top_k_pv"]["delta_prob_donor_B_top1_on_B"])
    assert np.isfinite(cf_rev["top_k_pv"]["kl_reduction_vs_recipient_A"])

    # Verify k=64 top_k_pv matches all_64 identically!
    loc_k64 = evaluate_localized_surgery(
        dense_64,
        x_test,
        loop64_test_traj["r4"],
        dense_test_l1,
        pk_rev,
        loop64_scores,
        inject_at="L1",
        best_move_idx=best_test,
        donor_native_outputs=loop64_native,
        recipient_native_outputs=dense_native,
        k_squares=64,
        random_seeds=(0,),
        include_bottom_k=False,
        include_same_board=False,
        legal_masks=masks_test,
        device="cpu",
        batch_size=3,
    )
    for key in (
        "legal_on_B_matches_donor_B",
        "legal_on_A_flipped_from_recipient_A",
        "delta_prob_donor_B_top1_on_B",
        "kl_reduction_vs_recipient_A",
    ):
        assert loc_k64["counterfactual"]["top_k_pv"][key] == pytest.approx(
            loc_k64["counterfactual"]["all_64"][key], abs=1e-12
        )

    # (B) Cross-scale: loop_tiny_test (64) -> loop_tiny_test (32)
    l32_fit_r2 = extract_layer_states(loop_32, x_fit, tap_points=[2], device="cpu")["r2"]
    l32_test_r2 = extract_layer_states(loop_32, x_test, tap_points=[2], device="cpu")["r2"]
    l32_native = extract_native_outputs(loop_32, x_test, num_loops=4, device="cpu")
    pk_cross = fit_platos_key(loop64_fit_r4, l32_fit_r2)

    loc_cross = evaluate_localized_surgery(
        loop_32,
        x_test,
        loop64_test_traj["r4"],
        l32_test_r2,
        pk_cross,
        loop64_scores,
        inject_at="r2",
        best_move_idx=best_test,
        donor_native_outputs=loop64_native,
        recipient_native_outputs=l32_native,
        k_squares=8,
        random_seeds=(0, 1, 2),
        same_board_random_seeds=(0, 1),
        include_bottom_k=True,
        include_same_board=True,
        legal_masks=masks_test,
        total_loops=4,
        device="cpu",
        batch_size=3,
    )
    _assert_all_finite_json(loc_cross)
    assert loc_cross["is_cross_scale"] is True
    assert loc_cross["d_donor"] == 64 and loc_cross["d_recipient"] == 32
    assert loc_cross["same_board"]["random_k"]["seeds"] == [0, 1]

    # Single-board edge case skips counterfactual cleanly
    loc_single = evaluate_localized_surgery(
        loop_32,
        x_test[:1],
        loop64_test_traj["r4"][:1],
        l32_test_r2[:1],
        pk_cross,
        loop64_scores[:1],
        inject_at="r2",
        best_move_idx=best_test[:1],
        donor_native_outputs={k: v[:1] for k, v in loop64_native.items()},
        recipient_native_outputs={k: v[:1] for k, v in l32_native.items()},
        k_squares=8,
        random_seeds=(0,),
        include_same_board=True,
        legal_masks=None,
        total_loops=4,
        device="cpu",
    )
    assert loc_single["counterfactual"]["skipped"] is True
    assert "same_board" in loc_single

    # Validation errors
    with pytest.raises(ValueError, match="random_seeds"):
        evaluate_localized_surgery(
            loop_32,
            x_test,
            loop64_test_traj["r4"],
            l32_test_r2,
            pk_cross,
            loop64_scores,
            inject_at="r2",
            best_move_idx=best_test,
            donor_native_outputs=loop64_native,
            recipient_native_outputs=l32_native,
            random_seeds=(),
        )
    with pytest.raises(ValueError, match="donor_square_scores must have shape"):
        evaluate_localized_surgery(
            loop_32,
            x_test,
            loop64_test_traj["r4"],
            l32_test_r2,
            pk_cross,
            loop64_scores[:, :32],
            inject_at="r2",
            best_move_idx=best_test,
            donor_native_outputs=loop64_native,
            recipient_native_outputs=l32_native,
        )


# ---------------------------------------------------------------------------
# INTERP #12: Dark Tactics Recovery via Plato's Key Unit & Integration Tests
# ---------------------------------------------------------------------------


def _sample_dark_tactics_puzzles() -> list[PuzzleRecord]:
    """Return 6 deterministic synthetic puzzles spanning all 6 tactical categories & Black flip."""
    return [
        # 1. mate_in_1 with MULTIPLE immediate checkmates (b4b8#, b4f8#, a1a8#)
        PuzzleRecord(
            puzzle_id="puz_mate1_alt",
            rating=1050,
            fen="6k1/8/6K1/8/1Q6/8/8/R7 b - - 0 1",
            moves=("g8h8", "b4b8"),
        ),
        # 2. mate_in_2plus AND Black-to-move (vertical board flip!)
        PuzzleRecord(
            puzzle_id="puz_mate2_black",
            rating=1450,
            fen="6k1/8/8/8/8/1q6/r7/5RK1 w - - 0 1",
            moves=("g1h1", "b3h3", "h1g1", "h3g2"),
        ),
        # 3. promotion (White to move, 1 player ply)
        PuzzleRecord(
            puzzle_id="puz_promo",
            rating=1750,
            fen="7k/P7/8/8/8/8/8/6K1 b - - 0 1",
            moves=("h8g7", "a7a8q"),
        ),
        # 4. first_move_check_non_mate (2 player plies)
        PuzzleRecord(
            puzzle_id="puz_check2",
            rating=2150,
            fen="4k3/8/8/8/8/8/3R4/4K3 b - - 0 1",
            moves=("e8f7", "d2f2", "f7e6", "f2e2"),
        ),
        # 5. first_move_capture_non_check (1 player ply)
        PuzzleRecord(
            puzzle_id="puz_capture",
            rating=1300,
            fen="6k1/8/8/3p4/4P3/8/8/6K1 b - - 0 1",
            moves=("g8f7", "e4d5"),
        ),
        # 6. quiet_tactic (1 player ply, 2400+ rating band)
        PuzzleRecord(
            puzzle_id="puz_quiet",
            rating=2550,
            fen="6k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1",
            moves=("g8f8", "e1e3"),
        ),
    ]


def test_wilson_proportion_ci_and_holm_bonferroni_and_unrotated_identity():
    # Wilson CI edge cases: 0/0, 0/10, 10/10, 5/10
    empty = wilson_proportion_ci(0, 0)
    assert empty == {"successes": 0, "total": 0, "rate": None, "ci_low": None, "ci_high": None}

    zero = wilson_proportion_ci(0, 10)
    assert zero["rate"] == 0.0 and zero["ci_low"] == 0.0 and 0.0 < float(zero["ci_high"]) < 0.35

    full = wilson_proportion_ci(10, 10)
    assert full["rate"] == 1.0 and 0.65 < float(full["ci_low"]) < 1.0 and full["ci_high"] == 1.0

    half = wilson_proportion_ci(5, 10)
    assert half["rate"] == pytest.approx(0.5)
    assert float(half["ci_low"]) < 0.5 < float(half["ci_high"])
    assert float(half["ci_low"]) == pytest.approx(1.0 - float(half["ci_high"]), abs=1e-12)

    with pytest.raises(ValueError, match="total must be >= 0"):
        wilson_proportion_ci(0, -1)
    with pytest.raises(ValueError, match="successes must be in"):
        wilson_proportion_ci(11, 10)
    with pytest.raises(ValueError, match="z must be positive"):
        wilson_proportion_ci(1, 2, z=0.0)

    # Holm-Bonferroni step-down monotonicity & exact values
    assert holm_bonferroni_adjust({}) == {}
    raw_p = {"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20}
    adj = holm_bonferroni_adjust(raw_p)
    assert list(adj.keys()) == ["a", "b", "c", "d"]
    assert adj["a"] == pytest.approx(0.04)  # 4 * 0.01
    assert adj["c"] == pytest.approx(0.09)  # max(0.04, 3 * 0.03)
    assert adj["b"] == pytest.approx(0.09)  # max(0.09, 2 * 0.04 = 0.08) -> step-down monotone!
    assert adj["d"] == pytest.approx(0.20)  # max(0.09, 1 * 0.20)
    with pytest.raises(ValueError, match="finite in"):
        holm_bonferroni_adjust({"bad": 1.5})

    # Unrotated identity key exact orthogonality for square, down-proj, up-proj
    rng = np.random.default_rng(123)
    for d_d, d_r in ((32, 32), (64, 32), (32, 64)):
        x_d = rng.normal(size=(80, d_d))
        x_r = rng.normal(size=(80, d_r))
        key_norm = fit_unrotated_identity_key(x_d, x_r, match_norm=True)
        key_opt = fit_unrotated_identity_key(x_d, x_r, match_norm=False)
        assert isinstance(key_norm, PlatosKeyTransform)
        assert key_norm.orthogonality_error == 0.0
        assert key_opt.orthogonality_error == 0.0
        assert key_norm.rotation.shape == (d_d, d_r)
        assert key_norm.scale > 0.0
        min_d = min(d_d, d_r)
        assert np.array_equal(key_norm.rotation[:min_d, :min_d], np.eye(min_d))
        out = key_norm.transform(x_d)
        assert out.shape == (80, d_r)

    with pytest.raises(ValueError, match="Sample count mismatch"):
        fit_unrotated_identity_key(np.zeros((5, 8)), np.zeros((6, 8)))


def test_build_canonical_puzzle_plies_and_exact_parity_with_evaluate_puzzles_batched():
    puzzles = _sample_dark_tactics_puzzles()
    bundle = build_canonical_puzzle_plies(puzzles)
    assert isinstance(bundle, CanonicalPuzzlePlies)
    assert bundle.num_puzzles == 6
    assert bundle.num_plies == 8  # 1 + 2 + 1 + 2 + 1 + 1
    assert bundle.tactical_categories == (
        "mate_in_1",
        "mate_in_2plus",
        "promotion",
        "first_move_check_non_mate",
        "first_move_capture_non_check",
        "quiet_tactic",
    )
    assert len(bundle.board_keys_34b) == 8
    assert len(bundle.all_premove_keys_34b) >= 8

    # Part A: Verify bit-exact parity against evaluate_puzzles_batched on real neural model logits
    torch.manual_seed(77)
    model = ChessTransformer(get_config("tiny_test")).eval()
    native_out = extract_native_outputs(model, bundle.board_planes, device="cpu", batch_size=4)
    fast_scores = score_puzzle_predictions_exact(native_out["policy_logits"], bundle)

    ref_pred_fn = make_torch_puzzle_predictor(model, device="cpu", batch_size=4)
    ref_eval = evaluate_puzzles_batched(puzzles, ref_pred_fn, batch_size=4, save_per_puzzle=True)
    ref_solved = np.array([ref_eval["per_puzzle_solved"][p.puzzle_id] for p in puzzles], dtype=bool)
    assert np.array_equal(fast_scores["solved_full"], ref_solved)
    assert float(np.mean(fast_scores["solved_first_move"])) == pytest.approx(
        ref_eval["first_move_accuracy"], abs=1e-6
    )

    # Part B: Verify crafted logits covering alternative immediate checkmate, Black flip,
    # promotion, multi-ply ply-2 failure, and ply-1 failure match evaluate_puzzles_batched 100%!
    vocab_size = bundle.legal_masks.shape[1]
    crafted_logits = np.full((bundle.num_plies, vocab_size), -10.0, dtype=np.float32)

    # Puzzle 0 (mate_in_1): predict ALTERNATIVE immediate checkmate a1a8 instead of b2g7!
    crafted_logits[0, MOVE_TO_IDX["a1a8"]] = 10.0
    # Puzzle 1 (mate_in_2plus, Black): predict exact ply 1 (b3h3) and exact ply 2 (h3g2)
    crafted_logits[1, MOVE_TO_IDX[flip_move_uci("b3h3")]] = 10.0
    crafted_logits[2, MOVE_TO_IDX[flip_move_uci("h3g2")]] = 10.0
    # Puzzle 2 (promotion): predict exact a7a8q
    crafted_logits[3, MOVE_TO_IDX["a7a8q"]] = 10.0
    # Puzzle 3 (2-ply check): ply 1 exact (d2f2), ply 2 WRONG (f2f1 instead of f2e2) -> ply1 OK, full FAIL
    crafted_logits[4, MOVE_TO_IDX["d2f2"]] = 10.0
    crafted_logits[5, MOVE_TO_IDX["f2f1"]] = 10.0
    # Puzzle 4 (capture): wrong ply 1 (e4e5 instead of e4d5) -> FAIL
    crafted_logits[6, MOVE_TO_IDX["e4e5"]] = 10.0
    # Puzzle 5 (quiet): exact e1e3 -> SOLVED
    crafted_logits[7, MOVE_TO_IDX["e1e3"]] = 10.0

    scored = score_puzzle_predictions_exact(crafted_logits, bundle)
    assert scored["solved_full"].tolist() == [True, True, True, False, False, True]
    assert scored["solved_first_move"].tolist() == [True, True, True, True, False, True]

    # Run evaluate_puzzles_batched with identical scripted moves and verify bit-exact parity
    move_map: dict[str, str] = {}
    for row_idx in range(bundle.num_plies):
        pred_idx = int(scored["pred_move_idx"][row_idx])
        is_black = bool(bundle.ply_is_black[row_idx])
        uci = (
            flip_move_uci(list(MOVE_TO_IDX.keys())[pred_idx])
            if is_black
            else list(MOVE_TO_IDX.keys())[pred_idx]
        )
        # Map canonical FEN piece placement + turn to predicted move
        # Reconstruct exact board for this ply
        p_idx = int(np.searchsorted(bundle.puzzle_ply_offsets, row_idx, side="right") - 1)
        step = row_idx - int(bundle.puzzle_ply_offsets[p_idx])
        b = chess.Board(puzzles[p_idx].fen)
        for p_mv in puzzles[p_idx].moves[: 2 * step + 1]:
            b.push_uci(p_mv)
        move_map[b.fen()] = uci

    def _scripted_predict(boards: list[chess.Board]) -> list[chess.Move]:
        return [chess.Move.from_uci(move_map[b.fen()]) for b in boards]

    ref_crafted = evaluate_puzzles_batched(
        puzzles, _scripted_predict, batch_size=3, save_per_puzzle=True
    )
    ref_crafted_solved = np.array(
        [ref_crafted["per_puzzle_solved"][p.puzzle_id] for p in puzzles], dtype=bool
    )
    assert np.array_equal(scored["solved_full"], ref_crafted_solved)
    assert float(np.mean(scored["solved_first_move"])) == pytest.approx(
        ref_crafted["first_move_accuracy"], abs=1e-6
    )

    # Test build_oracle_pv_topk_masks cardinality guarantee (pad <k, exact ==k, truncate >k)
    rng = np.random.default_rng(7)
    fb_scores = rng.uniform(size=(bundle.num_plies, 64))
    for k_val in (2, 8, 64):
        omask = build_oracle_pv_topk_masks(bundle.oracle_pv_square_masks, fb_scores, k=k_val)
        assert omask.shape == (bundle.num_plies, 64)
        assert np.all(omask.sum(axis=-1) == k_val)
        if k_val == 8:
            # Whenever n_pv <= 8, ALL oracle PV squares must be included
            for r in range(bundle.num_plies):
                if int(bundle.oracle_pv_square_masks[r].sum()) <= 8:
                    assert np.all(omask[r, bundle.oracle_pv_square_masks[r]])

    with pytest.raises(ValueError, match="puzzles must be non-empty"):
        build_canonical_puzzle_plies([])


def test_compute_dark_tactics_contingency_and_paired_comparisons():
    # 10 puzzles:
    # native: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] -> 5 fail, 5 pass
    # donor:  [1, 1, 1, 0, 0, 1, 1, 1, 0, 0] -> 6 pass
    # graftA: [1, 1, 1, 1, 0, 1, 1, 1, 1, 0] -> recovered 4/5 (3/3 donor-known, 1/2 neither), regressed 1/5
    # graftB: [1, 0, 0, 0, 0, 1, 1, 0, 0, 0] -> recovered 1/5, regressed 3/5
    native = np.array([False, False, False, False, False, True, True, True, True, True])
    donor = np.array([True, True, True, False, False, True, True, True, False, False])
    graft_a = np.array([True, True, True, True, False, True, True, True, True, False])
    graft_b = np.array([True, False, False, False, False, True, True, False, False, False])

    ct = compute_dark_tactics_contingency(native, graft_a, donor_solved=donor)
    assert ct["n_total"] == 10
    assert ct["n_native_fail"] == 5 and ct["n_native_pass"] == 5
    assert ct["n_recovered"] == 4 and ct["n_regressed"] == 1
    assert ct["n_both_pass"] == 4 and ct["n_both_fail"] == 1
    assert ct["recovery_rate"] == pytest.approx(0.8)
    assert ct["collateral_damage_rate"] == pytest.approx(0.2)
    assert ct["net_gain_count"] == 3
    assert ct["net_delta_acc"] == pytest.approx(0.3)
    assert ct["donor_conditioned"]["donor_known_recovery"]["successes"] == 3
    assert ct["donor_conditioned"]["donor_known_recovery"]["total"] == 3
    assert ct["donor_conditioned"]["neither_solved_recovery"]["successes"] == 1
    assert ct["donor_conditioned"]["neither_solved_recovery"]["total"] == 2
    assert ct["donor_conditioned"]["both_known_retention"]["rate"] == pytest.approx(1.0)
    assert ct["donor_conditioned"]["native_only_retention"]["rate"] == pytest.approx(0.5)
    # Exact binomial McNemar for n01=4, n10=1: n_disc=5
    # p_one_sided = (C(5,4) + C(5,5)) / 32 = 6/32 = 0.1875; p_two_sided = 2 * 6/32 = 0.375
    assert ct["mcnemar_net"]["p_one_sided"] == pytest.approx(6.0 / 32.0)
    assert ct["mcnemar_net"]["p_two_sided"] == pytest.approx(12.0 / 32.0)

    # Paired comparison on native failures: graft_a beats graft_b (n_a_only=3, n_b_only=0)
    cmp_fail = compare_conditions_on_subset(graft_a, graft_b, ~native, direction="a_greater_than_b")
    assert cmp_fail["n_subset"] == 5
    assert cmp_fail["n_a_only"] == 3 and cmp_fail["n_b_only"] == 0
    assert cmp_fail["p_one_sided"] == pytest.approx(1.0 / 8.0)
    assert cmp_fail["p_two_sided"] == pytest.approx(2.0 / 8.0)

    # Reverse direction & discordant=0 edge case
    cmp_tie = compare_conditions_on_subset(graft_a, graft_a, native, direction="b_greater_than_a")
    assert cmp_tie["n_discordant"] == 0
    assert cmp_tie["p_two_sided"] == 1.0 and cmp_tie["p_one_sided"] == 1.0

    # Large discordant count (>900) exercises exact log-space path cleanly
    big_n = 1000
    big_a = np.ones(big_n, dtype=bool)
    big_b = np.zeros(big_n, dtype=bool)
    cmp_big = compare_conditions_on_subset(big_a, big_b, np.ones(big_n, dtype=bool))
    assert cmp_big["n_discordant"] == 1000
    assert 0.0 <= cmp_big["p_two_sided"] < 1e-100


def test_evaluate_dark_tactics_recovery_same_scale_and_cross_scale_end_to_end():
    torch.manual_seed(301)
    dense_64 = ChessTransformer(get_config("tiny_test")).eval()
    torch.manual_seed(302)
    loop_64 = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()
    torch.manual_seed(303)
    cfg_32 = replace(
        get_config("loop_tiny_test", loop_regime="ouro_halt"),
        d_model=32,
        n_heads=4,
        d_ff=64,
    )
    loop_32 = LoopChessTransformer(cfg_32).eval()

    x_fit, _, _, _ = _encode_sample_batch(n=10)
    puzzles = _sample_dark_tactics_puzzles()
    bundle = build_canonical_puzzle_plies(puzzles)

    # Extract calibration & puzzle states
    d64_fit = extract_layer_states(dense_64, x_fit, tap_points=["L1"], device="cpu")["L1"]
    l64_fit = extract_layer_states(loop_64, x_fit, tap_points=["r2"], device="cpu")["r2"]
    l32_fit = extract_layer_states(loop_32, x_fit, tap_points=["r2"], device="cpu")["r2"]

    d64_puz = extract_layer_states(dense_64, bundle.board_planes, tap_points=["L1"], device="cpu")[
        "L1"
    ]
    d64_nat = extract_native_outputs(dense_64, bundle.board_planes, device="cpu")

    l64_traj = extract_layer_states(
        loop_64, bundle.board_planes, tap_points=[0, 1, 2, 3, 4], device="cpu"
    )
    l64_scores = compute_per_square_loop_delta([l64_traj[f"r{r}"] for r in range(5)])
    l64_nat = extract_native_outputs(loop_64, bundle.board_planes, num_loops=4, device="cpu")

    l32_puz = extract_layer_states(loop_32, bundle.board_planes, tap_points=["r2"], device="cpu")[
        "r2"
    ]
    l32_nat = extract_native_outputs(loop_32, bundle.board_planes, num_loops=4, device="cpu")

    # (A) Same-scale: dense_64 (L1) -> loop_64 (r2)
    pk_same = fit_platos_key(d64_fit, l64_fit)
    haar_same = fit_random_orthogonal_key(d64_fit, l64_fit, seed=42, match_norm=True)
    unrot_same = fit_unrotated_identity_key(d64_fit, l64_fit, match_norm=True)
    ridge_same = fit_ridge_map(d64_fit, l64_fit, ridge_lambda=1e-2)

    res_same = evaluate_dark_tactics_recovery(
        loop_64,
        bundle,
        d64_puz,
        l64_traj["r2"],
        pk_same,
        l64_scores,
        donor_native_outputs=d64_nat,
        recipient_native_outputs=l64_nat,
        inject_at="r2",
        haar_random_key=haar_same,
        unrotated_key=unrot_same,
        ridge_control=ridge_same,
        k_squares=8,
        random_seeds=(0, 1, 2),
        total_loops=4,
        device="cpu",
        batch_size=3,
    )
    _assert_all_finite_json(res_same)
    assert res_same["self_graft_max_abs_diff"] < 1e-5
    for mode_key in ("full_multi_ply", "first_move_ply1"):
        sec = res_same[mode_key]
        conds = sec["conditions"]
        # All 10 conditions present
        expected_conds = {
            "platos_key_all64",
            "platos_key_top8_unsupervised_pv",
            "platos_key_random8",
            "platos_key_bottom8",
            "haar_random_all64",
            "haar_random_top8_unsupervised_pv",
            "unrotated_identity_all64",
            "self_graft_ceiling",
            "platos_key_top8_oracle_pv",
            "haar_random_top8_oracle_pv",
            "ridge_all64",
        }
        assert expected_conds.issubset(set(conds.keys()))
        assert conds["self_graft_ceiling"]["n_recovered"] == 0
        assert conds["self_graft_ceiling"]["n_regressed"] == 0
        assert conds["self_graft_ceiling"]["parity_verified"] is True
        assert (
            conds["platos_key_top8_oracle_pv"]["diagnostic_label"]
            == "secondary_oracle_pv_diagnostic_not_primary"
        )
        # Every statistical test carries p_two_sided, p_one_sided, and p_two_sided_holm
        for test_entry in sec["statistical_comparisons"].values():
            assert 0.0 <= test_entry["p_two_sided"] <= 1.0
            assert 0.0 <= test_entry["p_one_sided"] <= 1.0
            assert 0.0 <= test_entry["p_two_sided_holm"] <= 1.0
            assert test_entry["p_two_sided_holm"] >= test_entry["p_two_sided"] - 1e-12
        # Rating, category, and ply breakdowns all partition N exactly
        bds = sec["breakdowns"]
        assert sum(v["total"] for v in bds["by_rating_band"].values()) == bundle.num_puzzles
        assert sum(v["total"] for v in bds["by_tactical_category"].values()) == bundle.num_puzzles
        assert sum(v["total"] for v in bds["by_ply_depth"].values()) == bundle.num_puzzles

    # Verify k=64 top8 matches all64 identically!
    res_k64 = evaluate_dark_tactics_recovery(
        loop_64,
        bundle,
        d64_puz,
        l64_traj["r2"],
        pk_same,
        l64_scores,
        donor_native_outputs=d64_nat,
        recipient_native_outputs=l64_nat,
        inject_at="r2",
        k_squares=64,
        random_seeds=(0,),
        include_oracle_pv_diagnostic=False,
        include_bottom_k=False,
        include_self_graft=False,
        total_loops=4,
        device="cpu",
    )
    c64 = res_k64["full_multi_ply"]["conditions"]
    assert (
        c64["platos_key_top8_unsupervised_pv"]["n_recovered"]
        == c64["platos_key_all64"]["n_recovered"]
    )
    assert (
        c64["platos_key_top8_unsupervised_pv"]["n_regressed"]
        == c64["platos_key_all64"]["n_regressed"]
    )

    # (B) Cross-scale: loop_64 (64) -> loop_32 (32), plus full_board_only mode check
    pk_cross = fit_platos_key(l64_fit, l32_fit)
    haar_cross = fit_random_orthogonal_key(l64_fit, l32_fit, seed=42, match_norm=True)
    unrot_cross = fit_unrotated_identity_key(l64_fit, l32_fit, match_norm=True)
    res_cross = evaluate_dark_tactics_recovery(
        loop_32,
        bundle,
        l64_traj["r2"],
        l32_puz,
        pk_cross,
        l64_scores,
        donor_native_outputs=l64_nat,
        recipient_native_outputs=l32_nat,
        inject_at="r2",
        haar_random_key=haar_cross,
        unrotated_key=unrot_cross,
        conditions_mode="full_board_only",
        total_loops=4,
        device="cpu",
    )
    _assert_all_finite_json(res_cross)
    assert res_cross["is_cross_scale"] is True
    assert res_cross["d_donor"] == 64 and res_cross["d_recipient"] == 32
    assert res_cross["self_graft_max_abs_diff"] < 1e-5
    assert "platos_key_top8_unsupervised_pv" not in res_cross["full_multi_ply"]["conditions"]

    # Verify recovered_examples formatting (Black-to-move unflipping, algebraic squares, priority sort)
    from chessfm.interp.platos_key import _collect_recovered_examples

    _, top8_m = select_topk_squares(l64_scores, k=8, largest=True)
    fake_all64 = np.array([True, True, False, False, False, False], dtype=bool)
    fake_top8 = np.array([False, True, False, False, False, False], dtype=bool)
    fake_runs = {
        "platos_key_all64": {
            "solved_full": fake_all64,
            "pred_move_idx": bundle.expected_move_idx.copy(),
        },
        "platos_key_top8_unsupervised_pv": {
            "solved_full": fake_top8,
            "pred_move_idx": bundle.expected_move_idx.copy(),
        },
        "haar_random_all64": {
            "solved_full": np.zeros(bundle.num_puzzles, dtype=bool),
            "pred_move_idx": np.full(bundle.num_plies, -1, dtype=np.int64),
        },
    }
    examples = _collect_recovered_examples(
        bundle,
        mode_key="solved_full",
        native_solved=np.zeros(bundle.num_puzzles, dtype=bool),
        donor_solved=np.ones(bundle.num_puzzles, dtype=bool),
        native_ply1_pred=bundle.expected_move_idx[bundle.puzzle_ply_offsets[:-1]],
        donor_ply1_pred=bundle.expected_move_idx[bundle.puzzle_ply_offsets[:-1]],
        cond_runs=fake_runs,
        top8_unsupervised_mask=top8_m,
        top_k=5,
    )
    assert len(examples) == 2
    # Puzzle 1 (recovered by BOTH all64 & top8, Black-to-move) must rank first and unflip UCI!
    assert examples[0]["puzzle_id"] == "puz_mate2_black"
    assert examples[0]["graft_all64_uci"] == "b3h3"
    assert examples[0]["haar_rand_uci"] is None
    assert len(examples[0]["top8_squares_alg"]) == 8
    assert examples[1]["puzzle_id"] == "puz_mate1_alt"


def test_cli_run_dark_tactics_recovery_end_to_end(tmp_path: Path):
    cli_mod = _load_dark_tactics_cli_module()

    # 1. Create tiny synthetic checkpoints (dense 64, loop 64)
    torch.manual_seed(401)
    dense_m = ChessTransformer(get_config("tiny_test")).eval()
    torch.manual_seed(402)
    loop_m = LoopChessTransformer(get_config("loop_tiny_test", loop_regime="ouro_halt")).eval()

    dense_ckpt = tmp_path / "dense_tiny.safetensors"
    loop_ckpt = tmp_path / "loop_tiny.safetensors"
    save_file(dense_m.state_dict(), str(dense_ckpt))
    save_file(loop_m.state_dict(), str(loop_ckpt))

    # 2. Write synthetic disjoint ChessPos64 calibration shard (12 boards from _sample_fens_and_moves)
    recs = [encode_position_to_chesspos64(fen, uci) for fen, uci in _sample_fens_and_moves()[:12]]
    shard_path = tmp_path / "val_shard.bin"
    write_shard_atomic(np.concatenate(recs, axis=0), shard_path)

    # 3. Write 7-puzzle CSV (1 flagged as train-overlap, 6 strictly disjoint)
    puzzles = _sample_dark_tactics_puzzles()
    puzzles_csv = tmp_path / "puzzles.csv"
    lines = ["PuzzleId,Rating,PGN,Solution,FEN,Moves"]
    lines.append(
        "puz_overlap_drop,1500,1. e4,e5,rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1,e2e4 e7e5"
    )
    for rec in puzzles:
        lines.append(f"{rec.puzzle_id},{rec.rating},,,{rec.fen},{' '.join(rec.moves)}")
    puzzles_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    overlap_json = tmp_path / "overlap.json"
    overlap_json.write_text(
        json.dumps({"overlapping_puzzle_ids": ["puz_overlap_drop"]}), encoding="utf-8"
    )

    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "work_cache"

    summary = cli_mod.run_dark_tactics_experiment(
        puzzles_csv=puzzles_csv,
        overlap_json=overlap_json,
        val_shard=shard_path,
        calib_cache_dirs=[],
        work_cache_dir=cache_dir,
        output_dir=out_dir,
        model_specs={
            "scale_50m": {
                "checkpoint": str(dense_ckpt),
                "preset": "tiny_test",
                "total_loops": None,
            },
            "loop_50m": {
                "checkpoint": str(loop_ckpt),
                "preset": "loop_tiny_test",
                "total_loops": 4,
            },
        },
        pair_specs={
            "dense50m_to_loop50m": {
                "donor_tag": "scale_50m",
                "recipient_tag": "loop_50m",
                "selector_source": "recipient",
                "filename": "pair_dense50m_to_loop50m.json",
                "taps": [("L1", "r2", "full")],
            }
        },
        selected_pairs=["dense50m_to_loop50m"],
        n_fit=8,
        n_puzzles=6,
        seed=2026,
        calib_seed=42,
        k_squares=8,
        random_seeds_50m=(0, 1),
        random_seeds_1m=(0, 1),
        batch_size=4,
        threads=1,
        device="cpu",
    )

    _assert_all_finite_json(summary)
    assert summary["experiment"] == "interp_12_dark_tactics_recovery"
    assert summary["disjointness_audit"]["n_train_overlap_excluded"] == 1
    assert summary["disjointness_audit"]["eval_vs_train_overlap_ids"] == 0
    assert summary["disjointness_audit"]["calib_vs_eval_key34_overlap"] == 0

    pair_json_path = out_dir / "pair_dense50m_to_loop50m.json"
    summary_json_path = out_dir / "dark_tactics_recovery_summary.json"
    assert pair_json_path.is_file() and summary_json_path.is_file()

    # Verify strict JSON loading (rejecting NaN/Infinity) and schema keys
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Illegal JSON constant: {tok}")

    pair_loaded = json.loads(
        pair_json_path.read_text(encoding="utf-8"), parse_constant=_reject_const
    )
    assert pair_loaded["transform_verification"]["platos_key_ortho_err"] < 1e-12
    assert pair_loaded["transform_verification"]["haar_random_ortho_err"] < 1e-12
    assert pair_loaded["transform_verification"]["unrotated_ortho_err"] == 0.0
    assert pair_loaded["transform_verification"]["self_graft_max_abs_diff"] < 1e-5
    assert "L1_to_r2" in pair_loaded["taps"]

    # Re-run to verify puzzle cache reuse works identically
    summary_cached = cli_mod.run_dark_tactics_experiment(
        puzzles_csv=puzzles_csv,
        overlap_json=overlap_json,
        val_shard=shard_path,
        calib_cache_dirs=[],
        work_cache_dir=cache_dir,
        output_dir=out_dir,
        model_specs={
            "scale_50m": {
                "checkpoint": str(dense_ckpt),
                "preset": "tiny_test",
                "total_loops": None,
            },
            "loop_50m": {
                "checkpoint": str(loop_ckpt),
                "preset": "loop_tiny_test",
                "total_loops": 4,
            },
        },
        pair_specs={
            "dense50m_to_loop50m": {
                "donor_tag": "scale_50m",
                "recipient_tag": "loop_50m",
                "selector_source": "recipient",
                "filename": "pair_dense50m_to_loop50m.json",
                "taps": [("L1", "r2", "full")],
            }
        },
        selected_pairs=["dense50m_to_loop50m"],
        n_fit=8,
        n_puzzles=6,
        seed=2026,
        calib_seed=42,
        k_squares=8,
        random_seeds_50m=(0, 1),
        random_seeds_1m=(0, 1),
        batch_size=4,
        threads=1,
        device="cpu",
    )
    assert summary_cached["extraction_timings"]["scale_50m"]["reused"] is True
    assert summary_cached["extraction_timings"]["loop_50m"]["reused"] is True
