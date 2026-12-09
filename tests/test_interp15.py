"""Deterministic CPU unit tests for INTERP #15 causal swap & temperature primitives."""

from __future__ import annotations

import hashlib
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.config import ChessTransformerConfig
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.engine.mcts import (
    VOCAB_SIZE,
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
)
from chessfm.interp.interp14 import select_phase_stratified_indices
from chessfm.interp.interp15 import (
    CachedRawModelBackend,
    PyTorchRawLogitBackend,
    RawLogitBackend,
    SwappedPolicyValueBackend,
    TemperatureScaledBackend,
    canonical_fen5,
    compute_move_agreement_summary,
    evaluate_interp15a_2x2_swap,
    evaluate_interp15b_temperature_sweep,
    policy_probs_from_raw_logits,
    select_phase_stratified_superset_indices,
)


class _DeterministicSyntheticRawBackend:
    """Lightweight deterministic RawLogitBackend sensitive to exact FEN5 (no weights)."""

    def __init__(self, salt: str, *, wdl_bias: float = 0.0, mlh_base: float = 40.0) -> None:
        self.salt = salt
        self.wdl_bias = float(wdl_bias)
        self.mlh_base = float(mlh_base)
        self.eval_calls: int = 0
        self.total_boards: int = 0

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.eval_calls += 1
        self.total_boards += len(boards)
        b = len(boards)
        logits = np.empty((b, VOCAB_SIZE), dtype=np.float32)
        wdl = np.empty((b, 3), dtype=np.float32)
        mlh = np.empty((b,), dtype=np.float32)

        for i, board in enumerate(boards):
            key = f"{self.salt}|{canonical_fen5(board.fen())}".encode()
            seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
            rng = np.random.default_rng(seed)
            logits[i] = rng.standard_normal(VOCAB_SIZE).astype(np.float32) * 2.5
            w_raw = np.array(
                [self.wdl_bias + float(rng.normal(0.0, 0.5)), 0.1, -self.wdl_bias],
                dtype=np.float64,
            )
            w_raw -= np.max(w_raw)
            w_exp = np.exp(w_raw)
            wdl[i] = (w_exp / np.sum(w_exp)).astype(np.float32)
            mlh[i] = float(max(1.0, self.mlh_base + rng.uniform(-5.0, 5.0)))
        return logits, wdl, mlh


def _tiny_loop_model_full_vocab(seed: int = 7) -> LoopChessTransformer:
    torch.manual_seed(seed)
    cfg = ChessTransformerConfig(
        name="interp15_tiny_loop",
        n_layers=3,
        d_model=16,
        n_heads=2,
        d_ff=32,
        input_channels=112,
        smolgen_c_h=4,
        smolgen_d_g=8,
        smolgen_d_p=8,
        num_policy_moves=VOCAB_SIZE,
        hl_gauss_bins=8,
        pv_horizon=2,
        loop_regime="ouro_halt",
        injection_type="concat",
        n_prelude=1,
        n_core=1,
        n_coda=1,
        default_loops=2,
        max_loops=4,
        bptt_k=2,
    )
    return LoopChessTransformer(cfg).eval()


def _gumbel_cfg(nodes: int) -> MCTSConfig:
    return MCTSConfig(
        nodes=nodes,
        search_mode="auto",
        batch_size=16,
        c_puct_init=1.5,
        gumbel_m=16,
        gumbel_noise=False,
        seed=42,
        use_tt=True,
    )


def _legal_entropy(probs_row: np.ndarray) -> float:
    p = probs_row[probs_row > 1e-12].astype(np.float64)
    return float(-np.sum(p * np.log(p)))


# ---------------------------------------------------------------------------
# 1. canonical_fen5
# ---------------------------------------------------------------------------


def test_canonical_fen5_normalization_and_validation():
    fen6 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    assert canonical_fen5(fen6) == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0"

    fen6_hm = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 14 29"
    assert canonical_fen5(fen6_hm) == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 14"

    fen4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
    assert canonical_fen5(fen4) == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0"

    with pytest.raises(ValueError, match="at least 4 fields"):
        canonical_fen5("8/8/8/8/8/8/8/8 w -")
    with pytest.raises(ValueError, match="Invalid halfmove clock"):
        canonical_fen5("8/8/8/8/8/8/8/8 w - - notanint 1")
    with pytest.raises(ValueError, match=">= 0"):
        canonical_fen5("8/8/8/8/8/8/8/8 w - - -3 1")


# ---------------------------------------------------------------------------
# 2. policy_probs_from_raw_logits & PyTorchRawLogitBackend parity
# ---------------------------------------------------------------------------


def test_policy_probs_from_raw_logits_temperature_terminal_and_validation():
    white_board = chess.Board()
    black_board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    mate_board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert mate_board.is_checkmate()

    rng = np.random.default_rng(123)
    logits = rng.standard_normal((3, VOCAB_SIZE)).astype(np.float32) * 2.0
    boards = [white_board, black_board, mate_board]

    p_sharp = policy_probs_from_raw_logits(logits, boards, temperature=0.75)
    p_base = policy_probs_from_raw_logits(torch.from_numpy(logits), boards, temperature=1.0)
    p_soft = policy_probs_from_raw_logits(logits, boards, temperature=1.15)

    assert p_base.shape == (3, VOCAB_SIZE)
    assert p_base.dtype == np.float32
    # Terminal checkmate row must be all zeros
    assert np.all(p_base[2] == 0.0)
    assert np.all(p_sharp[2] == 0.0)

    # Monotone legal-policy entropy across tau (0.75 < 1.0 < 1.15)
    for row_idx in (0, 1):
        assert pytest.approx(float(np.sum(p_base[row_idx])), abs=1e-5) == 1.0
        h_sharp = _legal_entropy(p_sharp[row_idx])
        h_base = _legal_entropy(p_base[row_idx])
        h_soft = _legal_entropy(p_soft[row_idx])
        assert h_sharp < h_base < h_soft
        # Argmax invariance across tau > 0
        assert int(np.argmax(p_sharp[row_idx])) == int(np.argmax(p_base[row_idx]))
        assert int(np.argmax(p_soft[row_idx])) == int(np.argmax(p_base[row_idx]))

    # Empty batch
    empty_p = policy_probs_from_raw_logits(np.zeros((0, VOCAB_SIZE), dtype=np.float32), [])
    assert empty_p.shape == (0, VOCAB_SIZE)

    # Validation guards
    with pytest.raises(ValueError, match="temperature"):
        policy_probs_from_raw_logits(logits, boards, temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        policy_probs_from_raw_logits(logits, boards, temperature=float("nan"))
    with pytest.raises(ValueError, match="2D"):
        policy_probs_from_raw_logits(logits[0], [white_board])
    with pytest.raises(ValueError, match="batch size"):
        policy_probs_from_raw_logits(logits, [white_board])
    with pytest.raises(ValueError, match="vocab size"):
        policy_probs_from_raw_logits(np.zeros((1, 32), dtype=np.float32), [white_board])


def test_pytorch_raw_logit_backend_bit_exact_vs_pytorch_inference_backend():
    model = _tiny_loop_model_full_vocab(seed=42)
    ref_backend = PyTorchInferenceBackend(model, device="cpu", num_loops=2, amp_dtype="none")
    raw_backend = PyTorchRawLogitBackend(model, device="cpu", num_loops=2, amp_dtype="none")
    assert isinstance(raw_backend, RawLogitBackend)
    assert isinstance(raw_backend, BatchInferenceBackend)

    # Also test default device inference and empty batch
    raw_default_dev = PyTorchRawLogitBackend(model, num_loops=None)
    e_pol, e_wdl, e_mlh = raw_default_dev.evaluate_raw_batch([])
    assert e_pol.shape == (0, VOCAB_SIZE)
    assert e_wdl.shape == (0, 3)
    assert e_mlh.shape == (0,)

    boards = [
        chess.Board(),
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    ref_pol, ref_wdl, ref_mlh = ref_backend.evaluate_batch(boards)
    got_pol, got_wdl, got_mlh = raw_backend.evaluate_batch(boards)
    assert np.array_equal(got_pol, ref_pol)
    assert np.array_equal(got_wdl, ref_wdl)
    assert np.array_equal(got_mlh, ref_mlh)


# ---------------------------------------------------------------------------
# 3. CachedRawModelBackend (FEN5 distinction, precompute, npz roundtrip)
# ---------------------------------------------------------------------------


def test_cached_raw_model_backend_fen5_distinction_and_npz_roundtrip(tmp_path: Path):
    synth = _DeterministicSyntheticRawBackend("base")
    cache = CachedRawModelBackend(synth)
    assert isinstance(cache, RawLogitBackend)
    assert isinstance(cache, BatchInferenceBackend)

    # Same FEN4 but distinct halfmove clock (FEN5) must NOT collide!
    b_hm0 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    b_hm4 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 10")
    b_hm4_diff_fullmove = chess.Board(
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 25"
    )

    n_new = cache.precompute([b_hm0, b_hm4, b_hm4_diff_fullmove], batch_size=2)
    assert n_new == 2
    assert len(cache) == 2
    assert synth.total_boards == 2
    assert cache.precompute([b_hm0, b_hm4], batch_size=2) == 0

    entry0 = cache.get_cached(b_hm0.fen())
    entry4 = cache.get_cached(canonical_fen5(b_hm4.fen()))
    assert entry0 is not None and entry4 is not None
    assert not np.array_equal(entry0[0], entry4[0])
    assert cache.get_cached("not a valid fen") is None
    assert len(cache.cached_keys()) == 2

    # Empty batch & batch_size guard
    ep, ew, em = cache.evaluate_raw_batch([])
    assert ep.shape == (0, VOCAB_SIZE) and ew.shape == (0, 3) and em.shape == (0,)
    with pytest.raises(ValueError, match="batch_size"):
        cache.precompute([b_hm0], batch_size=0)

    # Save & reload bit-exact roundtrip into an offline raw_backend=None cache
    npz_path = tmp_path / "raw_cache.npz"
    assert cache.save_npz(npz_path) == 2
    offline = CachedRawModelBackend(raw_backend=None)
    assert offline.load_npz(npz_path) == 2
    assert offline.stats()["cache_size"] == 2

    pol1, wdl1, mlh1 = cache.evaluate_batch([b_hm0, b_hm4_diff_fullmove])
    pol2, wdl2, mlh2 = offline.evaluate_batch([b_hm0, b_hm4_diff_fullmove])
    assert np.array_equal(pol1, pol2)
    assert np.array_equal(wdl1, wdl2)
    assert np.array_equal(mlh1, mlh2)

    # Cache miss on raw_backend=None raises clearly
    with pytest.raises(RuntimeError, match="raw_backend=None"):
        offline.evaluate_raw_batch([chess.Board()])

    # Empty save/load roundtrip
    empty_cache = CachedRawModelBackend(None)
    empty_path = tmp_path / "empty_cache.npz"
    assert empty_cache.save_npz(empty_path) == 0
    reloaded_empty = CachedRawModelBackend(None)
    assert reloaded_empty.load_npz(empty_path) == 0


# ---------------------------------------------------------------------------
# 4. SwappedPolicyValueBackend & TemperatureScaledBackend inside Gumbel MCTS
# ---------------------------------------------------------------------------


def test_swapped_policy_value_backend_in_mcts64_and_mlh_source():
    base_cache = CachedRawModelBackend(
        _DeterministicSyntheticRawBackend("base", wdl_bias=0.4, mlh_base=30.0)
    )
    pln_cache = CachedRawModelBackend(
        _DeterministicSyntheticRawBackend("pln", wdl_bias=-0.4, mlh_base=70.0)
    )

    boards = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    pol_b, wdl_b, mlh_b = base_cache.evaluate_batch(boards)
    pol_p, wdl_p, mlh_p = pln_cache.evaluate_batch(boards)

    # Swap PB with default mlh_source="value"
    swap_val = SwappedPolicyValueBackend(pln_cache, base_cache, mlh_source="value")
    p_sv, w_sv, m_sv = swap_val.evaluate_batch(boards)
    assert np.array_equal(p_sv, pol_p)
    assert np.array_equal(w_sv, wdl_b)
    assert np.array_equal(m_sv, mlh_b)

    # Swap PB with mlh_source="policy"
    swap_pol = SwappedPolicyValueBackend(pln_cache, base_cache, mlh_source="policy")
    p_sp, w_sp, m_sp = swap_pol.evaluate_batch(boards)
    assert np.array_equal(p_sp, pol_p)
    assert np.array_equal(w_sp, wdl_b)
    assert np.array_equal(m_sp, mlh_p)

    # Invalid mlh_source
    with pytest.raises(ValueError, match="mlh_source"):
        SwappedPolicyValueBackend(pln_cache, base_cache, mlh_source="invalid")  # type: ignore[arg-type]

    # Pure (Base, Base) short-circuits & matches pure Base bit-for-bit in MCTS-64
    cfg64 = _gumbel_cfg(64)
    pure_res = BatchedMCTSEngine(base_cache, cfg64).search(boards[1])
    bb_backend = SwappedPolicyValueBackend(base_cache, base_cache)
    bb_res = BatchedMCTSEngine(bb_backend, cfg64).search(boards[1])
    assert bb_res.best_move == pure_res.best_move
    assert bb_res.wdl == pure_res.wdl

    # Swapped PB inside MCTS-64 evaluates both caches on interior nodes cleanly
    evals_b_before = len(base_cache)
    evals_p_before = len(pln_cache)
    pb_res = BatchedMCTSEngine(swap_val, cfg64).search(boards[1])
    assert pb_res.best_move in boards[1].legal_moves
    assert len(base_cache) > evals_b_before
    assert len(pln_cache) > evals_p_before


def test_temperature_scaled_backend_parity_and_mcts16_phase0_invariance():
    raw_cache = CachedRawModelBackend(_DeterministicSyntheticRawBackend("temp_base"))
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")

    t10 = TemperatureScaledBackend(raw_cache, temperature=1.0)
    t075 = TemperatureScaledBackend(raw_cache, temperature=0.75)
    t115 = TemperatureScaledBackend(raw_cache, temperature=1.15)

    p10, w10, m10 = t10.evaluate_batch([board])
    p075, w075, m075 = t075.evaluate_batch([board])
    p115, w115, m115 = t115.evaluate_batch([board])

    # WDL and MLH strictly invariant across temperatures
    assert np.array_equal(w10, w075) and np.array_equal(w10, w115)
    assert np.array_equal(m10, m075) and np.array_equal(m10, m115)
    assert _legal_entropy(p075[0]) < _legal_entropy(p10[0]) < _legal_entropy(p115[0])

    # tau=1.0 bit-identical to unscaled cache in MCTS-16 and MCTS-64
    for nodes in (16, 64):
        cfg = _gumbel_cfg(nodes)
        r_ref = BatchedMCTSEngine(raw_cache, cfg).search(board)
        r_t1 = BatchedMCTSEngine(t10, cfg).search(board)
        assert r_t1.best_move == r_ref.best_move
        assert r_t1.wdl == r_ref.wdl

    # MCTS-16 Phase-0 children are 100% identical across temperatures -> 0 new misses!
    fresh_cache = CachedRawModelBackend(_DeterministicSyntheticRawBackend("temp_mcts16"))
    cfg16 = _gumbel_cfg(16)
    BatchedMCTSEngine(TemperatureScaledBackend(fresh_cache, temperature=1.0), cfg16).search(board)
    evals_after_t1 = fresh_cache.total_nn_evals
    BatchedMCTSEngine(TemperatureScaledBackend(fresh_cache, temperature=0.75), cfg16).search(board)
    BatchedMCTSEngine(TemperatureScaledBackend(fresh_cache, temperature=1.15), cfg16).search(board)
    assert fresh_cache.total_nn_evals == evals_after_t1

    with pytest.raises(ValueError, match="temperature"):
        TemperatureScaledBackend(raw_cache, temperature=-0.5)


# ---------------------------------------------------------------------------
# 5. select_phase_stratified_superset_indices
# ---------------------------------------------------------------------------


def test_select_phase_stratified_superset_indices_nesting_and_guards():
    phases = ["opening"] * 50 + ["middlegame"] * 110 + ["endgame"] * 40
    idx32 = select_phase_stratified_indices(phases, 32, seed=2026)
    idx100 = select_phase_stratified_superset_indices(phases, idx32, 100, seed=2026)
    idx100_repeat = select_phase_stratified_superset_indices(phases, idx32, 100, seed=2026)

    assert np.array_equal(idx100, idx100_repeat)
    assert idx100.shape == (100,)
    assert idx100.dtype == np.int64
    assert np.all(idx100[:-1] < idx100[1:])
    assert set(idx32.tolist()).issubset(set(idx100.tolist()))

    counts = {
        p: sum(1 for i in idx100 if phases[i] == p) for p in ("opening", "middlegame", "endgame")
    }
    assert counts == {"opening": 25, "middlegame": 55, "endgame": 20}

    # target_n >= len(phases) returns full arange
    full = select_phase_stratified_superset_indices(phases, idx32, 200, seed=2026)
    assert np.array_equal(full, np.arange(200, dtype=np.int64))

    # Hamilton remainder tie-break path (non-divisible target_n=101)
    idx101 = select_phase_stratified_superset_indices(phases, idx32, 101, seed=2026)
    assert idx101.shape == (101,)
    assert set(idx32.tolist()).issubset(set(idx101.tolist()))

    # Validation guards
    with pytest.raises(ValueError, match="non-empty"):
        select_phase_stratified_superset_indices([], [], 10)
    with pytest.raises(ValueError, match="target_n"):
        select_phase_stratified_superset_indices(phases, [], 0)
    with pytest.raises(ValueError, match="duplicate"):
        select_phase_stratified_superset_indices(phases, [1, 1], 10)
    with pytest.raises(ValueError, match="out-of-range"):
        select_phase_stratified_superset_indices(phases, [200], 10)
    with pytest.raises(ValueError, match="exceeds target_n"):
        select_phase_stratified_superset_indices(phases, idx32, 10)
    # All 30 base indices in opening exceeds quota=25 for target_n=100
    with pytest.raises(ValueError, match="Hamilton quota"):
        select_phase_stratified_superset_indices(phases, list(range(30)), 100)


# ---------------------------------------------------------------------------
# 6. compute_move_agreement_summary
# ---------------------------------------------------------------------------


def test_compute_move_agreement_summary_exact_and_guards():
    moves_a = ["e2e4", "d2d4", "g1f3", "c2c4"]
    moves_b = ["e2e4", "c2c4", "g1f3", "e2e3"]
    cp_a = [0.0, 10.0, 5.0, 40.0]
    cp_b = [0.0, 30.0, 5.0, 20.0]

    res = compute_move_agreement_summary(moves_a, moves_b, cp_a, cp_b)
    assert res["n_positions"] == 4
    assert res["n_agree"] == 2
    assert res["n_disagree"] == 2
    assert pytest.approx(res["agreement_rate"]) == 0.5
    assert pytest.approx(res["flip_rate"]) == 0.5
    assert res["flip_indices"] == [1, 3]
    assert res["n_a_better"] == 1
    assert res["n_b_better"] == 1
    assert res["n_equal_cp"] == 2
    assert pytest.approx(res["mean_cp_loss_delta_a_minus_b"]) == 0.0
    assert pytest.approx(res["mean_cp_loss_delta_on_flips"]) == 0.0

    # Without CP losses
    res_no_cp = compute_move_agreement_summary(moves_a, moves_a)
    assert res_no_cp["n_disagree"] == 0
    assert "n_a_better" not in res_no_cp

    # Guards
    with pytest.raises(ValueError, match="non-empty"):
        compute_move_agreement_summary([], [])
    with pytest.raises(ValueError, match="length"):
        compute_move_agreement_summary(["e2e4"], ["e2e4", "d2d4"])
    with pytest.raises(ValueError, match="both"):
        compute_move_agreement_summary(moves_a, moves_b, cp_a, None)
    with pytest.raises(ValueError, match="CP-loss lengths"):
        compute_move_agreement_summary(moves_a, moves_b, [0.0], cp_b)


# ---------------------------------------------------------------------------
# 7. evaluate_interp15a_2x2_swap
# ---------------------------------------------------------------------------


def test_evaluate_interp15a_2x2_swap_pure_policy_value_and_interaction():
    n = 12
    phases = ["opening"] * 4 + ["middlegame"] * 4 + ["endgame"] * 4
    base_moves = [f"m{i}a" for i in range(n)]
    alt_moves = [f"m{i}b" for i in range(n)]

    # Case A: Pure Policy effect (-20 cp whenever PLN policy is used, 0 value effect, 0 interaction)
    cp_pol = {
        "base_pol_base_val": np.full(n, 30.0),
        "base_pol_pln_val": np.full(n, 30.0),
        "pln_pol_base_val": np.full(n, 10.0),
        "pln_pol_pln_val": np.full(n, 10.0),
    }
    sf_pol = {
        "base_pol_base_val": np.zeros(n),
        "base_pol_pln_val": np.zeros(n),
        "pln_pol_base_val": np.ones(n),
        "pln_pol_pln_val": np.ones(n),
    }
    mv_pol = {
        "base_pol_base_val": base_moves,
        "base_pol_pln_val": base_moves,
        "pln_pol_base_val": alt_moves,
        "pln_pol_pln_val": alt_moves,
    }
    nodes1_cp = {"base_r8": np.full(n, 50.0), "pln_r12": np.full(n, 45.0)}
    nodes1_sf = {"base_r8": np.zeros(n), "pln_r12": np.zeros(n)}

    res_pol = evaluate_interp15a_2x2_swap(
        cp_pol,
        sf_pol,
        mv_pol,
        phases=phases,
        nodes1_cp_losses=nodes1_cp,
        nodes1_sf_match=nodes1_sf,
        n_permutations=1000,
        n_bootstrap=400,
        seed=2026,
    )
    fac = res_pol["overall"]["factorial_effects"]
    assert (
        pytest.approx(fac["policy_main_effect"]["metrics"]["cp_loss"]["delta_a_minus_b"]) == -20.0
    )
    assert pytest.approx(fac["value_main_effect"]["metrics"]["cp_loss"]["delta_a_minus_b"]) == 0.0
    assert (
        pytest.approx(fac["policy_x_value_interaction"]["metrics"]["cp_loss"]["delta_a_minus_b"])
        == 0.0
    )
    assert (
        pytest.approx(fac["total_effect_pp_minus_bb"]["metrics"]["cp_loss"]["delta_a_minus_b"])
        == -20.0
    )
    assert res_pol["overall"]["algebraic_identity_max_abs_err"]["cp_loss"] < 1e-12
    # Exact 2^12 permutation p_two = 2 / 4096
    assert fac["policy_main_effect"]["metrics"]["cp_loss"]["exact_perm"] is True
    assert (
        pytest.approx(fac["policy_main_effect"]["metrics"]["cp_loss"]["p_two_sided"])
        == 2.0 / 4096.0
    )
    # Holm monotonicity: adjusted p >= raw p
    for eff_name in ("policy_main_effect", "value_main_effect", "policy_x_value_interaction"):
        m = fac[eff_name]["metrics"]["cp_loss"]
        assert m["p_two_holm_across_contrasts"] >= m["p_two_sided"] - 1e-12
    assert set(res_pol["by_phase"].keys()) == {"opening", "middlegame", "endgame"}
    assert "search_gains_vs_nodes1" in res_pol["overall"]

    # Case B: Pure Value effect + non-zero Interaction (checks exact identity total == pol_main + val_main)
    rng = np.random.default_rng(99)
    bb = rng.uniform(10.0, 50.0, size=n)
    bp = bb - 12.0  # Value improves by -12
    pb = bb - 4.0  # Policy alone improves by -4
    pp = bb - 26.0  # Interaction = (pp - pb) - (bp - bb) = (-22) - (-12) = -10
    res_int = evaluate_interp15a_2x2_swap(
        {
            "base_pol_base_val": bb,
            "base_pol_pln_val": bp,
            "pln_pol_base_val": pb,
            "pln_pol_pln_val": pp,
        },
        sf_pol,
        mv_pol,
        n_permutations=500,
        n_bootstrap=200,
        seed=7,
    )
    fac_i = res_int["overall"]["factorial_effects"]
    pol_m = fac_i["policy_main_effect"]["metrics"]["cp_loss"]["delta_a_minus_b"]
    val_m = fac_i["value_main_effect"]["metrics"]["cp_loss"]["delta_a_minus_b"]
    inter_m = fac_i["policy_x_value_interaction"]["metrics"]["cp_loss"]["delta_a_minus_b"]
    tot_m = fac_i["total_effect_pp_minus_bb"]["metrics"]["cp_loss"]["delta_a_minus_b"]
    assert pytest.approx(pol_m) == -9.0
    assert pytest.approx(val_m) == -17.0
    assert pytest.approx(inter_m) == -10.0
    assert pytest.approx(tot_m) == -26.0
    assert abs(tot_m - (pol_m + val_m)) < 1e-12
    assert len(res_int["overall"]["pairwise_contrasts"]) == 6
    assert len(res_int["overall"]["move_agreement"]) == 6

    # Validation guards
    with pytest.raises(ValueError, match="Missing canonical"):
        evaluate_interp15a_2x2_swap({"base_pol_base_val": bb}, sf_pol, mv_pol)
    with pytest.raises(ValueError, match="phases length"):
        evaluate_interp15a_2x2_swap(cp_pol, sf_pol, mv_pol, phases=["opening"])
    with pytest.raises(ValueError, match="Provide both"):
        evaluate_interp15a_2x2_swap(cp_pol, sf_pol, mv_pol, nodes1_cp_losses=nodes1_cp)
    with pytest.raises(ValueError, match="policy-source"):
        evaluate_interp15a_2x2_swap(
            cp_pol,
            sf_pol,
            mv_pol,
            nodes1_cp_losses={"wrong": bb},
            nodes1_sf_match={"wrong": np.zeros(n)},
        )


# ---------------------------------------------------------------------------
# 8. evaluate_interp15b_temperature_sweep
# ---------------------------------------------------------------------------


def test_evaluate_interp15b_temperature_sweep_monotonic_and_guards():
    n = 12
    phases = ["opening"] * 4 + ["middlegame"] * 4 + ["endgame"] * 4
    base_vec = np.linspace(5.0, 25.0, n)
    # Monotonically increasing CP loss with temperature tau: slope = +40 cp / unit tau
    cp_by_t = {
        0.75: base_vec + 40.0 * (0.75 - 1.0) + 15.0,
        0.85: base_vec + 40.0 * (0.85 - 1.0) + 15.0,
        1.0: base_vec + 15.0,
        1.15: base_vec + 40.0 * (1.15 - 1.0) + 15.0,
    }
    sf_by_t = {
        0.75: np.ones(n),
        0.85: np.ones(n),
        1.0: np.zeros(n),
        1.15: np.zeros(n),
    }
    mv_by_t = {
        0.75: [f"a{i}" for i in range(n)],
        0.85: [f"a{i}" for i in range(n)],
        1.0: [f"b{i}" for i in range(n)],
        1.15: [f"c{i}" for i in range(n)],
    }
    ref_cp = np.full(n, 2.0)
    ref_sf = np.ones(n)
    ref_mv = [f"a{i}" for i in range(n)]
    sharpness = {
        0.75: {"root_entropy": 1.00},
        0.85: {"root_entropy": 1.15},
        1.0: {"root_entropy": 1.30},
        1.15: {"root_entropy": 1.48},
    }

    res = evaluate_interp15b_temperature_sweep(
        cp_by_t,
        sf_by_t,
        mv_by_t,
        baseline_temp=1.0,
        reference_cp_losses=ref_cp,
        reference_sf_match=ref_sf,
        reference_moves=ref_mv,
        reference_name="pln_r12",
        sharpness_by_temp=sharpness,
        phases=phases,
        n_permutations=1000,
        n_bootstrap=400,
        seed=2026,
    )
    ov = res["overall"]
    assert res["temperature_keys"] == ["0.75", "0.85", "1.00", "1.15"]
    assert ov["temperatures"]["0.75"]["sharpness"]["root_entropy"] == 1.00
    assert ov["best_temperature_summary"]["best_temperature"] == 0.75
    assert pytest.approx(ov["best_temperature_summary"]["delta_best_minus_baseline_cp"]) == -10.0

    # Exact slope == +40 cp / unit tau with exact 2^12 permutation p
    slope_info = ov["dose_response"]["linear_cp_loss_slope_per_unit_tau"]
    assert pytest.approx(slope_info["mean_slope"], abs=1e-9) == 40.0
    assert slope_info["exact_perm"] is True
    assert pytest.approx(slope_info["p_two_sided"]) == 2.0 / 4096.0

    # Spearman rho across 4 temperatures == +1.0
    sp_info = ov["dose_response"]["mean_cp_loss_vs_tau_spearman"]
    assert sp_info["computed"] is True
    assert pytest.approx(sp_info["spearman_rho"], abs=1e-9) == 1.0

    # Contrasts vs baseline (3 non-baseline temps) and vs reference (all 4 temps)
    assert len(ov["contrasts_vs_baseline"]) == 3
    assert len(ov["contrasts_vs_reference"]) == 4
    assert ov["move_agreement_vs_baseline"]["tau_1.00_vs_tau_1.00"]["agreement_rate"] == 1.0
    assert ov["move_agreement_vs_reference"]["tau_0.75_vs_pln_r12"]["agreement_rate"] == 1.0
    assert set(res["by_phase"].keys()) == {"opening", "middlegame", "endgame"}

    # Spearman guard when < 4 temperatures
    res_2 = evaluate_interp15b_temperature_sweep(
        {0.75: cp_by_t[0.75], 1.0: cp_by_t[1.0]},
        {0.75: sf_by_t[0.75], 1.0: sf_by_t[1.0]},
        {0.75: mv_by_t[0.75], 1.0: mv_by_t[1.0]},
        n_permutations=200,
        n_bootstrap=100,
    )
    assert res_2["overall"]["dose_response"]["mean_cp_loss_vs_tau_spearman"]["computed"] is False

    # Validation guards
    with pytest.raises(ValueError, match="at least 2"):
        evaluate_interp15b_temperature_sweep(
            {1.0: cp_by_t[1.0]}, {1.0: sf_by_t[1.0]}, {1.0: mv_by_t[1.0]}
        )
    with pytest.raises(ValueError, match="baseline_temp"):
        evaluate_interp15b_temperature_sweep(
            {0.75: cp_by_t[0.75], 0.85: cp_by_t[0.85]},
            {0.75: sf_by_t[0.75], 0.85: sf_by_t[0.85]},
            {0.75: mv_by_t[0.75], 0.85: mv_by_t[0.85]},
            baseline_temp=1.0,
        )
    with pytest.raises(ValueError, match="Provide both"):
        evaluate_interp15b_temperature_sweep(
            cp_by_t, sf_by_t, mv_by_t, reference_cp_losses=ref_cp, reference_sf_match=None
        )
    with pytest.raises(ValueError, match="Invalid temperature"):
        evaluate_interp15b_temperature_sweep(
            {"bad": cp_by_t[1.0], 1.0: cp_by_t[1.0]},
            {"bad": sf_by_t[1.0], 1.0: sf_by_t[1.0]},
            {"bad": mv_by_t[1.0], 1.0: mv_by_t[1.0]},
        )
    with pytest.raises(ValueError, match="Duplicate temperature"):
        evaluate_interp15b_temperature_sweep(
            {1.0: cp_by_t[1.0], "1.00": cp_by_t[1.0]},
            {1.0: sf_by_t[1.0], "1.00": sf_by_t[1.0]},
            {1.0: mv_by_t[1.0], "1.00": mv_by_t[1.0]},
        )
