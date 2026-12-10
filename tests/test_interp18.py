"""Unit tests for INTERP #18 (Zero-Gradient Platonic Transfer Beyond Puzzles)."""

from __future__ import annotations

from dataclasses import replace

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, VOCAB_SIZE
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig
from chessfm.interp import (
    CANONICAL_INTERP18A_CONDITIONS,
    CANONICAL_INTERP18B_MODELS,
    RootOverrideMCTSBackend,
    blend_platonic_states,
    compute_legal_policy_entropy,
    evaluate_interp18a_nodes1,
    evaluate_interp18b_mcts64_n64,
    fit_platos_key,
    select_entropy_gate_mask,
    verify_procrustes_map_integrity,
    verify_zero_fen4_overlap,
)
from chessfm.interp.interp15 import canonical_fen5
from chessfm.interp.interp18 import _gap_closed_pct, _paired_contrast_entry


class _DummyBackend:
    """Deterministic stub BatchInferenceBackend for RootOverrideMCTSBackend tests."""

    def __init__(self, vocab_size: int = 8) -> None:
        self.vocab_size = vocab_size
        self.calls: list[list[str]] = []

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.calls.append([canonical_fen5(b.fen()) for b in boards])
        n = len(boards)
        pol = np.full((n, self.vocab_size), 1.0 / self.vocab_size, dtype=np.float32)
        wdl = np.tile(np.array([0.4, 0.2, 0.4], dtype=np.float32), (n, 1))
        mlh = np.full((n,), 20.0, dtype=np.float32)
        return pol, wdl, mlh


def test_canonical_constants_and_exports() -> None:
    assert "loop50m_base_r8" in CANONICAL_INTERP18A_CONDITIONS
    assert "platonic_1m_gated_top20_a04" in CANONICAL_INTERP18A_CONDITIONS
    assert "feat_pln_to_base_a10" in CANONICAL_INTERP18A_CONDITIONS
    assert "platonic_root_mcts64_a09" in CANONICAL_INTERP18B_MODELS
    assert len(CANONICAL_INTERP18A_CONDITIONS) == 17
    assert len(CANONICAL_INTERP18B_MODELS) == 8


def test_verify_zero_fen4_overlap() -> None:
    b1 = chess.Board()
    b2 = chess.Board()
    b2.push_uci("e2e4")
    b3 = chess.Board()
    b3.push_uci("d2d4")

    rep = verify_zero_fen4_overlap([b1.fen()], [b2.fen(), b3.fen()])
    assert rep["passed"] is True
    assert rep["n_overlap_fen4"] == 0

    # Same board with different halfmove/fullmove counters MUST collide on fen4
    b1_other_clock = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 5 12"
    rep_no_raise = verify_zero_fen4_overlap([b1.fen()], [b1_other_clock], raise_on_overlap=False)
    assert rep_no_raise["passed"] is False
    assert rep_no_raise["n_overlap_fen4"] == 1

    with pytest.raises(ValueError, match="overlapping canonical 4-field FENs"):
        verify_zero_fen4_overlap([b1.fen()], [b1_other_clock], raise_on_overlap=True)

    with pytest.raises(ValueError, match="non-empty"):
        verify_zero_fen4_overlap([], [b2.fen()])


def test_verify_procrustes_map_integrity_same_and_cross_scale() -> None:
    rng = np.random.default_rng(7)
    x_don = rng.normal(size=(128, 32))
    x_rec_same = rng.normal(size=(128, 32))
    x_rec_small = rng.normal(size=(128, 12))

    pk_same = fit_platos_key(x_don, x_rec_same)
    aud_same = verify_procrustes_map_integrity(pk_same, label="same_scale")
    assert aud_same["passed"] is True
    assert aud_same["orthogonality_error"] <= 1e-12

    pk_small = fit_platos_key(x_don, x_rec_small)
    aud_small = verify_procrustes_map_integrity(pk_small, label="cross_scale")
    assert aud_small["passed"] is True
    assert aud_small["donor_dim"] == 32
    assert aud_small["recipient_dim"] == 12

    # Corrupt orthogonality and verify strict failure
    bad_ortho = replace(pk_same, rotation=pk_same.rotation * 2.0)
    with pytest.raises(ValueError, match="Procrustes integrity failed"):
        verify_procrustes_map_integrity(bad_ortho, label="corrupted")

    # Non-positive scale (zero or negative) must fail
    with pytest.raises(ValueError, match="Procrustes integrity failed"):
        verify_procrustes_map_integrity(replace(pk_same, scale=0.0), label="zero_scale")
    with pytest.raises(ValueError, match="Procrustes integrity failed"):
        verify_procrustes_map_integrity(replace(pk_same, scale=-0.5), label="neg_scale")
    with pytest.raises(ValueError, match="Procrustes integrity failed"):
        verify_procrustes_map_integrity(replace(pk_same, scale=float("nan")), label="nan_scale")

    # Non-finite means must fail
    bad_mu = pk_same.mu_donor.copy()
    bad_mu[0] = np.nan
    with pytest.raises(ValueError, match="Procrustes integrity failed"):
        verify_procrustes_map_integrity(replace(pk_same, mu_donor=bad_mu), label="nan_mu")

    # Non-2D rotation and inconsistent mean dimensions must fail
    with pytest.raises(ValueError, match="rotation must be 2D"):
        verify_procrustes_map_integrity(replace(pk_same, rotation=np.ones((4,))), label="rot_1d")
    with pytest.raises(ValueError, match="inconsistent with rotation shape"):
        verify_procrustes_map_integrity(
            replace(pk_same, mu_donor=np.zeros((16,))), label="bad_mu_don"
        )
    with pytest.raises(ValueError, match="inconsistent with rotation shape"):
        verify_procrustes_map_integrity(
            replace(pk_same, mu_recipient=np.zeros((16,))), label="bad_mu_rec"
        )


def test_entropy_gating_and_platonic_blending() -> None:
    logits = np.array(
        [
            [10.0, 0.0, 0.0, 0.0],  # sharp -> low entropy
            [0.0, 0.0, 0.0, 0.0],  # uniform -> max entropy
            [1.0, 0.8, 0.0, -5.0],  # medium
            [0.1, 0.0, -0.1, 0.0],  # high entropy
        ],
        dtype=np.float32,
    )
    masks = np.array(
        [
            [True, True, True, False],
            [True, True, True, True],
            [True, True, True, False],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    ent = compute_legal_policy_entropy(logits, masks)
    assert ent[1] > ent[0]
    assert np.isclose(ent[1], np.log(4.0), atol=1e-6)

    # Torch tensor inputs match numpy output
    ent_t = compute_legal_policy_entropy(torch.from_numpy(logits), torch.from_numpy(masks))
    np.testing.assert_allclose(ent_t, ent, atol=1e-12)

    # Terminal board (all-False legal mask) must return exactly 0.0 (not fallback over illegal logits)
    term_masks = masks.copy()
    term_masks[1] = False
    ent_term = compute_legal_policy_entropy(logits, term_masks)
    assert ent_term[1] == 0.0

    # Empty (0, V) batch returns empty 1D entropy vector
    ent_empty = compute_legal_policy_entropy(
        np.empty((0, 4), dtype=np.float32), np.empty((0, 4), dtype=bool)
    )
    assert ent_empty.shape == (0,)

    # Invalid shapes and non-finite legal logits must raise ValueError
    with pytest.raises(ValueError, match="matching 2D"):
        compute_legal_policy_entropy(logits[0], masks[0])
    with pytest.raises(ValueError, match="matching 2D"):
        compute_legal_policy_entropy(logits, masks[:, :2])
    bad_logits = logits.copy()
    bad_logits[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite legal policy logits"):
        compute_legal_policy_entropy(bad_logits, masks)

    mask_top, thr, _ = select_entropy_gate_mask(logits, masks, trigger_fraction=0.5)
    assert mask_top[1] and mask_top[3]
    assert not mask_top[0]
    assert np.isfinite(thr)

    mask_thr, thr2, _ = select_entropy_gate_mask(logits, masks, threshold=1.2)
    assert thr2 == 1.2
    assert mask_thr[1] and mask_thr[3] and not mask_thr[0]

    mask_zero, _, _ = select_entropy_gate_mask(logits, masks, trigger_fraction=0.0)
    assert not np.any(mask_zero)
    mask_all, _, _ = select_entropy_gate_mask(logits, masks, trigger_fraction=1.0)
    assert np.all(mask_all)

    with pytest.raises(ValueError, match="empty batch"):
        select_entropy_gate_mask(
            np.empty((0, 4), dtype=np.float32), np.empty((0, 4), dtype=bool), trigger_fraction=0.25
        )
    with pytest.raises(ValueError):
        select_entropy_gate_mask(logits, masks, trigger_fraction=1.5)
    with pytest.raises(ValueError):
        select_entropy_gate_mask(logits, masks, trigger_fraction=-0.1)
    with pytest.raises(ValueError):
        select_entropy_gate_mask(logits, masks, trigger_fraction=None, threshold=None)
    with pytest.raises(ValueError):
        select_entropy_gate_mask(logits, masks, threshold=float("nan"))
    with pytest.raises(ValueError):
        select_entropy_gate_mask(logits, masks, threshold=float("inf"))

    # Blend linear and SLERP with and without gate_mask
    rng = np.random.default_rng(11)
    h_don = rng.normal(size=(4, 64, 16)).astype(np.float32)
    h_rec = rng.normal(size=(4, 64, 8)).astype(np.float32)
    pk = fit_platos_key(h_don, h_rec)

    out_lin, st_lin = blend_platonic_states(h_rec, h_don, pk, alpha=0.5, mode="linear")
    assert out_lin.shape == h_rec.shape
    assert st_lin["trigger_rate"] == 1.0

    # Torch inputs + alpha=0.0 bit-exact identity
    out_zero, _ = blend_platonic_states(
        torch.from_numpy(h_rec), torch.from_numpy(h_don), pk, alpha=0.0, mode="linear"
    )
    np.testing.assert_array_equal(out_zero, h_rec)

    out_slerp, st_slerp = blend_platonic_states(
        h_rec, h_don, pk, alpha=0.4, mode="slerp", gate_mask=mask_top
    )
    assert np.isclose(st_slerp["trigger_rate"], 0.5)
    # Ungated positions MUST be bit-exact
    np.testing.assert_array_equal(out_slerp[~mask_top], h_rec[~mask_top])
    # Gated positions preserve recipient norm under SLERP
    rec_norms = np.linalg.norm(h_rec[mask_top], axis=-1)
    out_norms = np.linalg.norm(out_slerp[mask_top], axis=-1)
    np.testing.assert_allclose(out_norms, rec_norms, rtol=1e-4, atol=1e-4)

    with pytest.raises(ValueError):
        blend_platonic_states(h_rec, h_don, pk, alpha=1.2)
    with pytest.raises(ValueError):
        blend_platonic_states(h_rec, h_don, pk, alpha=0.5, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Expected 3D"):
        blend_platonic_states(h_rec[0], h_don[0], pk, alpha=0.5)
    with pytest.raises(ValueError, match="empty state batch"):
        blend_platonic_states(
            np.empty((0, 64, 8), dtype=np.float32),
            np.empty((0, 64, 16), dtype=np.float32),
            pk,
            alpha=0.5,
        )
    with pytest.raises(ValueError, match="Mapped donor shape"):
        blend_platonic_states(np.zeros((4, 64, 10), dtype=np.float32), h_don, pk, alpha=0.5)
    with pytest.raises(ValueError, match="gate_mask must be 1D"):
        blend_platonic_states(h_rec, h_don, pk, alpha=0.5, gate_mask=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="gate_mask must be 1D"):
        blend_platonic_states(h_rec, h_don, pk, alpha=0.5, gate_mask=[True, False])


def test_root_override_mcts_backend() -> None:
    b_root = chess.Board()
    b_child = chess.Board()
    b_child.push_uci("e2e4")

    ov_pol = np.array([0.7, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ov_wdl = np.array([0.8, 0.1, 0.1], dtype=np.float32)
    ov_mlh = 12.5

    # Pass full 6-field FEN (must normalize to canonical_fen5) AND verify caller mutation safety
    base = _DummyBackend(vocab_size=8)
    wrapped = RootOverrideMCTSBackend(base, {b_root.fen(): (ov_pol, ov_wdl, ov_mlh)})
    ov_pol[0] = 0.0
    ov_wdl[0] = 0.0

    # Empty batch
    ep, ew, em = wrapped.evaluate_batch([])
    assert ep.shape == (0, 0) and ew.shape == (0, 3) and em.shape == (0,)

    # Mixed root + interior batch
    pol, wdl, mlh = wrapped.evaluate_batch([b_root, b_child])
    assert pol[0, 0] == pytest.approx(0.7)
    assert wdl[0, 0] == pytest.approx(0.8)
    assert mlh[0] == pytest.approx(ov_mlh)
    np.testing.assert_allclose(pol[1], np.full(8, 0.125, dtype=np.float32))
    assert mlh[1] == pytest.approx(20.0)

    # Pure-miss batch delegates cleanly without hits
    pol_miss, _, mlh_miss = wrapped.evaluate_batch([b_child])
    np.testing.assert_allclose(pol_miss[0], np.full(8, 0.125, dtype=np.float32))
    assert mlh_miss[0] == pytest.approx(20.0)

    # Pure override batch does NOT hit base_backend
    n_calls_before = len(base.calls)
    pol2, _, _ = wrapped.evaluate_batch([b_root])
    assert len(base.calls) == n_calls_before
    assert pol2[0, 0] == pytest.approx(0.7)

    tel = wrapped.telemetry()
    assert tel["n_registered_roots"] == 1
    assert tel["root_override_hits"] == 2
    assert tel["interior_delegations"] == 2

    # Vocab size mismatch between override and base backend raises ValueError
    bad_vocab_wrapped = RootOverrideMCTSBackend(
        _DummyBackend(vocab_size=16),
        {b_root.fen(): (np.zeros(8, dtype=np.float32), np.array([0.4, 0.2, 0.4]), 10.0)},
    )
    with pytest.raises(ValueError, match="Override policy size"):
        bad_vocab_wrapped.evaluate_batch([b_root, b_child])

    with pytest.raises(ValueError, match="WDL override"):
        RootOverrideMCTSBackend(base, {canonical_fen5(b_root.fen()): (ov_pol, np.zeros(2), 1.0)})


def test_root_override_mcts_backend_end_to_end_batched_mcts() -> None:
    """End-to-end BatchedMCTSEngine test verifying root-only override & hm-clock isolation."""
    root_board = chess.Board()
    ov_pol = np.full(VOCAB_SIZE, 1e-6, dtype=np.float32)
    ov_pol[MOVE_TO_IDX["e2e4"]] = 0.99
    ov_wdl = np.array([0.65, 0.25, 0.10], dtype=np.float32)

    base = _DummyBackend(vocab_size=VOCAB_SIZE)
    wrapped = RootOverrideMCTSBackend(base, {root_board.fen(): (ov_pol, ov_wdl, 32.0)})
    engine = BatchedMCTSEngine(
        wrapped,
        config=MCTSConfig(
            nodes=8,
            search_mode="gumbel",
            gumbel_noise=False,
            batch_size=4,
            seed=2026,
        ),
    )

    res = engine.search(root_board)
    assert res.best_move == chess.Move.from_uci("e2e4")
    tel = wrapped.telemetry()
    assert tel["root_override_hits"] == 1
    assert tel["interior_delegations"] > 0

    # Returning to the same piece placement after Nf3 Nf6 Ng1 Ng8 has halfmove_clock=4 != 0;
    # canonical_fen5 MUST NOT falsely trigger the hm=0 root override.
    rep_board = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
        rep_board.push_uci(uci)
    assert rep_board.halfmove_clock == 4
    hits_before = wrapped.telemetry()["root_override_hits"]
    deleg_before = wrapped.telemetry()["interior_delegations"]
    wrapped.evaluate_batch([rep_board])
    assert wrapped.telemetry()["root_override_hits"] == hits_before
    assert wrapped.telemetry()["interior_delegations"] == deleg_before + 1


def test_evaluate_interp18a_and_18b_summaries_and_guards() -> None:
    # Helper guards
    with pytest.raises(ValueError, match="equal non-empty 1D"):
        _paired_contrast_entry(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="equal non-empty 1D"):
        _paired_contrast_entry(np.array([]), np.array([]))
    assert _gap_closed_pct(10.0, 20.0, 20.0) is None

    n = 12
    sf_wdl = np.tile(np.array([0.6, 0.2, 0.2]), (n, 1))
    cp_base = np.array([30, 0, 120, 10, 0, 50, 0, 15, 25, 0, 40, 0], dtype=np.float64)
    cp_dense = np.array([5, 0, 10, 0, 0, 10, 0, 0, 5, 0, 5, 0], dtype=np.float64)
    cp_plat = np.array([10, 0, 15, 5, 0, 15, 0, 5, 10, 0, 10, 0], dtype=np.float64)
    cp_haar = np.array([80, 20, 180, 40, 10, 90, 30, 50, 60, 20, 70, 15], dtype=np.float64)
    cp_1m = np.array([90, 30, 200, 60, 20, 110, 40, 60, 70, 30, 80, 25], dtype=np.float64)
    cp_1m_g = np.array([60, 30, 120, 60, 20, 80, 40, 60, 50, 30, 60, 25], dtype=np.float64)

    cond_cps = {
        "loop50m_base_r8": cp_base,
        "dense_58m": cp_dense,
        "platonic_50m_lin_a05": cp_plat,
        "haar_50m_ctrl_a05": cp_haar,
        "loop1m_base_r8": cp_1m,
        "platonic_1m_gated_top20_a04": cp_1m_g,
        "haar_1m_ctrl_a04": cp_1m + 20.0,
    }
    cond_top1 = {
        "loop50m_base_r8": cp_base == 0,
        "dense_58m": cp_dense == 0,
        "platonic_50m_lin_a05": cp_plat == 0,
        "haar_50m_ctrl_a05": cp_haar == 0,
        "loop1m_base_r8": cp_1m == 0,
        "platonic_1m_gated_top20_a04": cp_1m_g == 0,
        "haar_1m_ctrl_a04": np.zeros(n, dtype=bool),
    }
    cond_wdl = {k: np.tile(np.array([0.55, 0.25, 0.20]), (n, 1)) for k in cond_cps}
    cond_ent = {k: np.full(n, 1.1) for k in cond_cps}

    res18a = evaluate_interp18a_nodes1(
        condition_cp_losses=cond_cps,
        condition_sf_top1=cond_top1,
        condition_wdl_probs=cond_wdl,
        sf_wdl_probs=sf_wdl,
        condition_entropies=cond_ent,
        condition_trigger_rates={"platonic_1m_gated_top20_a04": 0.2},
        n_bootstrap=200,
        n_permutations=500,
        seed=42,
    )
    assert res18a["n_positions"] == n
    assert res18a["conditions"]["platonic_50m_lin_a05"]["gap_closed_pct_50m_to_dense"] > 50.0
    assert res18a["conditions"]["platonic_1m_gated_top20_a04"]["trigger_rate"] == pytest.approx(0.2)
    assert "platonic_50m_lin_a05_vs_haar_50m_ctrl_a05" in res18a["paired_contrasts"]

    # Explicit empty contrasts list succeeds
    res18a_empty_c = evaluate_interp18a_nodes1(
        condition_cp_losses=cond_cps,
        condition_sf_top1=cond_top1,
        condition_wdl_probs=cond_wdl,
        sf_wdl_probs=sf_wdl,
        condition_entropies=cond_ent,
        contrasts=[],
        n_bootstrap=50,
        n_permutations=100,
        seed=42,
    )
    assert res18a_empty_c["paired_contrasts"] == {}

    # Part 18A defensive guards
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp18a_nodes1(
            condition_cp_losses={},
            condition_sf_top1={},
            condition_wdl_probs={},
            sf_wdl_probs=sf_wdl,
            condition_entropies={},
        )
    with pytest.raises(ValueError, match="shape \\(N, 3\\)"):
        evaluate_interp18a_nodes1(
            condition_cp_losses=cond_cps,
            condition_sf_top1=cond_top1,
            condition_wdl_probs=cond_wdl,
            sf_wdl_probs=np.ones((n, 2)),
            condition_entropies=cond_ent,
        )
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp18a_nodes1(
            condition_cp_losses={"a": np.array([])},
            condition_sf_top1={"a": np.array([], dtype=bool)},
            condition_wdl_probs={"a": np.empty((0, 3))},
            sf_wdl_probs=np.empty((0, 3)),
            condition_entropies={"a": np.array([])},
        )
    bad_ent = dict(cond_ent)
    bad_ent["loop50m_base_r8"] = np.full(n - 1, 1.1)
    with pytest.raises(ValueError, match="do not match N="):
        evaluate_interp18a_nodes1(
            condition_cp_losses=cond_cps,
            condition_sf_top1=cond_top1,
            condition_wdl_probs=cond_wdl,
            sf_wdl_probs=sf_wdl,
            condition_entropies=bad_ent,
        )
    with pytest.raises(KeyError, match="Unknown contrast"):
        evaluate_interp18a_nodes1(
            condition_cp_losses=cond_cps,
            condition_sf_top1=cond_top1,
            condition_wdl_probs=cond_wdl,
            sf_wdl_probs=sf_wdl,
            condition_entropies=cond_ent,
            contrasts=[("nonexistent", "loop50m_base_r8")],
        )
    with pytest.raises(ValueError, match="Duplicate contrast"):
        evaluate_interp18a_nodes1(
            condition_cp_losses=cond_cps,
            condition_sf_top1=cond_top1,
            condition_wdl_probs=cond_wdl,
            sf_wdl_probs=sf_wdl,
            condition_entropies=cond_ent,
            contrasts=[
                ("dense_58m", "loop50m_base_r8"),
                ("dense_58m", "loop50m_base_r8"),
            ],
            n_bootstrap=50,
            n_permutations=100,
        )

    def _mk_recs(vals: np.ndarray, prefix: str) -> list[dict[str, object]]:
        return [
            {
                "selected_move": f"{prefix}{i}",
                "cp_loss": float(v),
                "sf_best_match": bool(v == 0.0),
            }
            for i, v in enumerate(vals)
        ]

    model_recs = {
        "loop50m_base_r8": _mk_recs(cp_base, "b"),
        "dense_58m": _mk_recs(cp_dense, "d"),
        "platonic_root_mcts64_a05": _mk_recs(cp_plat, "p"),
        "platonic_root_haar_ctrl_a05": _mk_recs(cp_haar, "h"),
    }
    nested = np.array([True] * 6 + [False] * 6)
    res18b = evaluate_interp18b_mcts64_n64(
        model_records=model_recs,
        nested_n32_mask=nested,
        n_bootstrap=200,
        n_permutations=500,
        seed=42,
    )
    assert res18b["ranked_by_mean_cp_loss"][0] == "dense_58m"
    assert res18b["nested_stability"]["n_nested"] == 6
    assert res18b["nested_stability"]["n_new"] == 6
    assert "platonic_root_mcts64_a05_vs_loop50m_base_r8" in res18b["paired_contrasts"]

    # All-True (no new_n32) and all-False (no nested_n32) masks + empty contrasts
    res18b_all_nested = evaluate_interp18b_mcts64_n64(
        model_records=model_recs,
        nested_n32_mask=np.ones(n, dtype=bool),
        contrasts=[],
        n_bootstrap=50,
        n_permutations=100,
    )
    assert "nested_n32" in res18b_all_nested["nested_stability"]
    assert "new_n32" not in res18b_all_nested["nested_stability"]

    res18b_all_new = evaluate_interp18b_mcts64_n64(
        model_records=model_recs,
        nested_n32_mask=np.zeros(n, dtype=bool),
        contrasts=[("dense_58m", "loop50m_base_r8")],
        n_bootstrap=50,
        n_permutations=100,
    )
    assert "nested_n32" not in res18b_all_new["nested_stability"]
    assert "new_n32" in res18b_all_new["nested_stability"]

    # Part 18B defensive guards
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp18b_mcts64_n64(model_records={}, nested_n32_mask=[])
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_interp18b_mcts64_n64(model_records={"a": []}, nested_n32_mask=[])
    with pytest.raises(ValueError, match="expected"):
        evaluate_interp18b_mcts64_n64(
            model_records={"a": _mk_recs(cp_base, "a"), "b": _mk_recs(cp_base[:3], "b")},
            nested_n32_mask=nested,
        )
    with pytest.raises(ValueError, match="nested_n32_mask must be 1D"):
        evaluate_interp18b_mcts64_n64(
            model_records=model_recs,
            nested_n32_mask=np.ones((3, 4), dtype=bool),
        )
    with pytest.raises(KeyError, match="Unknown contrast"):
        evaluate_interp18b_mcts64_n64(
            model_records=model_recs,
            nested_n32_mask=nested,
            contrasts=[("missing", "dense_58m")],
        )
    with pytest.raises(ValueError, match="Duplicate contrast"):
        evaluate_interp18b_mcts64_n64(
            model_records=model_recs,
            nested_n32_mask=nested,
            contrasts=[("dense_58m", "loop50m_base_r8"), ("dense_58m", "loop50m_base_r8")],
            n_bootstrap=50,
            n_permutations=100,
        )
