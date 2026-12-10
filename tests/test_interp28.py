"""Unit tests for INTERP #28: Localized Square-Level Platonic Disagreement & Policy-Head KL Oracle."""

from __future__ import annotations

import math

import chess
import numpy as np
import pytest

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, VOCAB_SIZE, flip_move_uci
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import PlatosPlyRecord
from chessfm.interp.interp27 import (
    compute_auprc,
    compute_auroc,
    compute_latent_disagreement_batch,
)
from chessfm.interp.interp28 import (
    SIGNAL_NAMES,
    _fast_auprc,
    _fast_auroc_from_pos_neg,
    build_compact_interp28_summary,
    canonical_move_squares,
    compute_localized_disagreement_batch,
    compute_localized_gating_pareto,
    compute_policy_divergence_metrics,
    evaluate_localized_blunder_oracle,
    run_interp28_analysis,
)


def _make_record(
    idx: int,
    *,
    cp_loss_native: float,
    cp_loss_played: float,
    policy_entropy: float,
    overrode: bool = True,
    phase: str = "middlegame",
) -> PlatosPlyRecord:
    return PlatosPlyRecord(
        match_id="match1_zg1a_linear_a06_vs_native",
        game_id=f"g{idx}",
        pair_idx=idx,
        round_str=f"{idx + 1}.1",
        ply_idx=10 + idx,
        arm="grafted",
        mover_is_white=True,
        phase=phase,  # type: ignore[arg-type]
        pre_fen4=f"8/8/8/8/8/8/4P3/4K2k w - - #{idx}",
        v_before_mover_cp=0.0,
        v_after_played_mover_cp=-cp_loss_played,
        v_after_native_mover_cp=-cp_loss_native,
        is_contested=True,
        triggered=True,
        policy_entropy=policy_entropy,
        native_move_uci="e2e3",
        played_move_uci="e2e4" if overrode else "e2e3",
        overrode_move=overrode,
        cp_loss_native=cp_loss_native,
        cp_loss_played=cp_loss_played,
        delta_cp_override=cp_loss_native - cp_loss_played,
        delta_eval_raw=cp_loss_native - cp_loss_played,
        donor_calls=1,
        elapsed_ms=50.0,
    )


class TestCanonicalMoveSquares:
    """Verify board-flip square indexing matches ``encode_fen_mode0(..., flip_if_black=True)``."""

    def test_white_to_move_unflipped_matches_encode_fen_mode0(self) -> None:
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        planes = encode_fen_mode0(fen, flip_if_black=True)
        from_sq, to_sq = canonical_move_squares(fen, "e2e4", flip_if_black=True)
        assert from_sq == chess.E2
        assert to_sq == chess.E4
        # White pawn (own piece plane 0) sits on E2 (from_sq), E4 is empty
        assert planes[from_sq, 0] == 1.0
        assert float(np.sum(planes[to_sq, :12])) == 0.0

    def test_black_to_move_flipped_matches_encode_fen_mode0(self) -> None:
        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        planes = encode_fen_mode0(fen, flip_if_black=True)
        from_sq, to_sq = canonical_move_squares(fen, "e7e5", flip_if_black=True)
        # Black e7 -> vertically flipped to e2 (12), e5 -> e4 (28)
        assert from_sq == chess.E2
        assert to_sq == chess.E4
        # In Black POV, Black pawn (own piece plane 0) sits on flipped e7 == E2!
        assert planes[from_sq, 0] == 1.0
        assert float(np.sum(planes[to_sq, :12])) == 0.0

    def test_black_knight_move_flipped_matches_encode_fen_mode0(self) -> None:
        fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        planes = encode_fen_mode0(fen, flip_if_black=True)
        from_sq, to_sq = canonical_move_squares(fen, "g8f6", flip_if_black=True)
        assert from_sq == (chess.G8 ^ 56) == chess.G1
        assert to_sq == (chess.F6 ^ 56) == chess.F3
        # Black knight (own piece plane 1) sits on flipped g8 == G1
        assert planes[from_sq, 1] == 1.0


class TestLocalizedDisagreement:
    """Verify global parity with INTERP #27 and exact localized per-square aggregation."""

    def test_global_matches_interp27_and_localized_detects_single_square_spike(self) -> None:
        rng = np.random.default_rng(42)
        h_r = rng.normal(size=(4, 64, 16)).astype(np.float64)
        # Make h_d identical to h_r everywhere EXCEPT square 12 on sample 0
        h_d = h_r.copy()
        spike = np.ones(16, dtype=np.float64) * 10.0
        h_d[0, 12] += spike
        # Add smaller spikes on squares 1, 2, 3 of sample 0
        h_d[0, 1] += np.ones(16, dtype=np.float64) * 2.0
        h_d[0, 2] += np.ones(16, dtype=np.float64) * 2.0
        h_d[0, 3] += np.ones(16, dtype=np.float64) * 2.0

        eye = np.eye(16, dtype=np.float64)
        zeros = np.zeros(16, dtype=np.float64)

        d_global_ref, _ = compute_latent_disagreement_batch(
            h_d, h_r, mu_donor=zeros, mu_recipient=zeros, rotation=eye, scale=1.0
        )
        loc = compute_localized_disagreement_batch(
            h_d,
            h_r,
            mu_donor=zeros,
            mu_recipient=zeros,
            rotation=eye,
            scale=1.0,
            move_squares=[(12, 28), (0, 1), (4, 5), (6, 7)],
            top_k=4,
        )

        np.testing.assert_allclose(loc["d_global"], d_global_ref, rtol=1e-12, atol=1e-12)
        # Sample 0 has huge spike on sq 12 -> d_max >> d_global
        assert loc["d_max"][0] > loc["d_top4"][0] > loc["d_global"][0]
        # Sample 0 move squares (12, 28): d_sq[12] = d_max[0], d_sq[28] = 0 -> mean = 0.5 * d_max[0]
        assert math.isclose(loc["d_move_sq"][0], 0.5 * loc["d_max"][0], rel_tol=1e-12)
        # Samples 1..3 have zero disagreement everywhere
        np.testing.assert_allclose(loc["d_max"][1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(loc["d_top4"][1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(loc["d_move_sq"][1:], 0.0, atol=1e-12)


class TestPolicyDivergenceMetrics:
    """Verify KL, JS, graft_reject_prob, and entropy over legal moves."""

    def test_identical_policies_give_zero_kl_and_js(self) -> None:
        board = chess.Board()
        logits = np.zeros(VOCAB_SIZE, dtype=np.float64)
        logits[MOVE_TO_IDX["e2e4"]] = 2.0
        res = compute_policy_divergence_metrics(logits, logits, board, "e2e4", flipped=True)
        assert res["kl_graft_native"] == pytest.approx(0.0, abs=1e-12)
        assert res["js_graft_native"] == pytest.approx(0.0, abs=1e-12)
        assert 0.0 < res["graft_reject_prob"] < 1.0
        assert res["policy_entropy_recomputed"] > 0.0

    def test_disagreeing_policies_black_to_move_flip_and_bounds(self) -> None:
        board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
        z_nat = np.zeros(VOCAB_SIZE, dtype=np.float64)
        z_gr = np.zeros(VOCAB_SIZE, dtype=np.float64)
        # Native prefers e7e5 (canonical e2e4), grafted strongly prefers c7c5 (canonical c2c4)
        z_nat[MOVE_TO_IDX[flip_move_uci("e7e5")]] = 5.0
        z_gr[MOVE_TO_IDX[flip_move_uci("c7c5")]] = 5.0

        res = compute_policy_divergence_metrics(z_nat, z_gr, board, "e7e5", flipped=True)
        assert res["kl_graft_native"] > 2.0
        assert 0.0 < res["js_graft_native"] <= math.log(2.0)
        assert res["graft_reject_prob"] > 0.90


class TestOracleAndParetoPipeline:
    """End-to-end tests for oracle evaluation, Pareto frontier, and report hygiene."""

    def test_oracle_and_pareto_rank_informative_kl_above_noise(self) -> None:
        rng = np.random.default_rng(123)
        n = 60
        recs: list[PlatosPlyRecord] = []
        sigs: dict[str, dict[str, float]] = {}

        for i in range(n):
            is_blunder = i < 20
            cp_nat = 220.0 if is_blunder else 15.0
            cp_play = 10.0 if is_blunder else 15.0
            ent = float(1.5 + rng.normal(0.0, 0.3))
            rec = _make_record(
                i,
                cp_loss_native=cp_nat,
                cp_loss_played=cp_play,
                policy_entropy=ent,
                overrode=is_blunder,
            )
            recs.append(rec)
            # Informative kl_graft_native & graft_reject_prob, uninformative haar/global
            sigs[rec.pre_fen4] = {
                "d_plat_global": float(rng.uniform(0.3, 0.5)),
                "d_plat_max": float((1.2 if is_blunder else 0.7) + rng.normal(0.0, 0.1)),
                "d_plat_top4": float((1.0 if is_blunder else 0.6) + rng.normal(0.0, 0.1)),
                "d_plat_move_sq": float((1.1 if is_blunder else 0.65) + rng.normal(0.0, 0.1)),
                "kl_graft_native": float((2.5 if is_blunder else 0.2) + rng.uniform(0.0, 0.1)),
                "js_graft_native": float((0.5 if is_blunder else 0.05) + rng.uniform(0.0, 0.02)),
                "graft_reject_prob": float((0.95 if is_blunder else 0.1) + rng.uniform(0.0, 0.02)),
                "kl_haar_native": float(rng.uniform(0.1, 0.5)),
            }

        oracle = evaluate_localized_blunder_oracle(recs, sigs, label="unit", n_boot=100, seed=28)
        thr150 = oracle["thresholds"]["blunder_ge_150cp"]
        assert set(thr150["predictors"].keys()) == set(SIGNAL_NAMES)
        assert thr150["predictors"]["kl_graft_native"]["auroc"] > 0.99
        assert thr150["predictors"]["kl_haar_native"]["auroc"] < 0.75
        assert (
            thr150["paired_vs_kl_haar_native"]["kl_graft_native_vs_kl_haar_native"]["p_two_sided"]
            < 0.05
        )

        pareto = compute_localized_gating_pareto(recs, sigs, n_random_trials=20, seed=28)
        b30 = pareto["best_by_budget"]["budget_30pct"]
        assert b30["kl_beats_entropy"] is True
        assert b30["kl_beats_d_plat_global"] is True

        report = run_interp28_analysis(
            sampled_50m_records=recs,
            sampled_1m_records=recs,
            signals_50m_by_fen4=sigs,
            signals_1m_by_fen4=sigs,
            n_boot=50,
            seed=28,
        )
        summary = build_compact_interp28_summary(report)
        assert report["repo_root"] == "."
        assert summary["repo_root"] == "."
        assert report["hygiene_passed"] is True
        assert not verify_no_forbidden_paths(report)
        assert not verify_no_nan_inf(report)
        assert not verify_no_forbidden_paths(summary)
        assert not verify_no_nan_inf(summary)

    def test_fast_auroc_and_auprc_match_interp27_with_ties(self) -> None:
        y = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 1], dtype=np.int64)
        # Deliberately include ties across positive and negative labels
        scores = np.array([0.8, 0.8, 0.5, 0.5, 0.5, 0.2, 0.2, 0.9, 0.1, 0.2], dtype=np.float64)
        ref_auroc = compute_auroc(y, scores)
        fast_auroc = _fast_auroc_from_pos_neg(scores[y == 1], scores[y == 0])
        assert fast_auroc == pytest.approx(ref_auroc, abs=1e-12)

        ref_auprc = compute_auprc(y, scores)
        fast_auprc = _fast_auprc(y, scores)
        assert fast_auprc == pytest.approx(ref_auprc, abs=1e-12)
