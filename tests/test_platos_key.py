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
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.interp import (
    PlatosKeyTransform,
    RidgeLinearTransform,
    compute_orthogonality_error,
    compute_reconstruction_metrics,
    evaluate_transplantation,
    extract_layer_states,
    extract_native_outputs,
    fit_platos_key,
    fit_ridge_map,
    forward_from_graft,
)
from chessfm.interp.platos_key import format_tap_key, parse_tap_index

_RUN_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_platos_key.py"


def _load_cli_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_platos_key_mod", _RUN_SCRIPT_PATH)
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
