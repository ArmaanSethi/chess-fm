"""Comprehensive CPU unit & integration tests for ChessFM v2 Engine (TT, Syzygy, MCTS, UCI, Fastchess)."""

from __future__ import annotations

import io
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess
import chess.syzygy
import numpy as np
import pytest
import torch
import torch.nn as nn

import chessfm.engine as engine_pkg
from chessfm.chess_transformer.config import PRESETS
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.engine.match_eval import (
    FastchessConfig,
    build_fastchess_cmd,
    compute_pentanomial_llr,
    compute_sprt_bounds,
    parse_fastchess_output,
)
from chessfm.engine.mcts import (
    VOCAB_SIZE,
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
    SearchResult,
    UniformHeuristicBackend,
    _build_fallback_vocab,
    _flip_uci_fallback,
    _get_vocab_helpers,
    wdl_to_cp,
    wdl_to_value,
)
from chessfm.engine.syzygy import SyzygyProber
from chessfm.engine.tt import DRAW_WDL, TranspositionTable, TTEntry
from chessfm.engine.uci import (
    UCIEngine,
    load_chess_transformer_checkpoint,
    main,
    make_coach_analyzer_fn,
    parse_args,
    resolve_torch_device,
)

# ---------------------------------------------------------------------------
# Package export tests
# ---------------------------------------------------------------------------


def test_engine_package_exports() -> None:
    """All symbols declared in chessfm.engine.__all__ are importable."""
    assert len(engine_pkg.__all__) >= 25
    for name in engine_pkg.__all__:
        assert hasattr(engine_pkg, name), f"Missing export: {name}"


# ---------------------------------------------------------------------------
# 1. TranspositionTable (tt.py)
# ---------------------------------------------------------------------------


class TestTranspositionTable:
    def test_invalid_capacity_raises(self) -> None:
        with pytest.raises(ValueError, match="max_entries must be positive"):
            TranspositionTable(max_entries=0)
        with pytest.raises(ValueError, match="max_entries must be positive"):
            TranspositionTable(max_entries=-5)

    def test_from_hash_mb_sizing(self) -> None:
        tt = TranspositionTable.from_hash_mb(1)
        expected = (1 * 1024 * 1024) // TranspositionTable.BYTES_PER_ENTRY_ESTIMATE
        assert tt.max_entries == expected
        assert len(tt) == 0

    def test_store_lookup_stats_and_contains(self) -> None:
        tt = TranspositionTable(max_entries=16)
        board = chess.Board()
        assert board not in tt
        assert tt.lookup(board) is None

        stored = tt.store(board, {"e2e4": 0.6, "d2d4": 0.4}, (0.55, 0.30, 0.15), mlh=42.0, visits=3)
        assert isinstance(stored, TTEntry)
        assert board in tt
        assert len(tt) == 1

        hit = tt.lookup(board)
        assert hit is not None
        assert hit.wdl == pytest.approx((0.55, 0.30, 0.15))
        assert hit.mlh == pytest.approx(42.0)
        assert hit.policy_priors == {"e2e4": 0.6, "d2d4": 0.4}
        assert not hit.is_repetition_draw

        stats = tt.stats()
        assert stats["size"] == 1
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate"] == pytest.approx(0.5)
        assert stats["repetition_overrides"] == 0

    def test_store_non_mapping_priors_defaults_empty(self) -> None:
        tt = TranspositionTable(max_entries=8)
        board = chess.Board()
        entry = tt.store(board, np.zeros(VOCAB_SIZE, dtype=np.float32), (0.4, 0.4, 0.2), mlh=20.0)
        assert entry.policy_priors == {}

    def test_lru_eviction_at_capacity(self) -> None:
        tt = TranspositionTable(max_entries=2)
        b0 = chess.Board()
        b1 = chess.Board()
        b1.push_uci("e2e4")
        b2 = chess.Board()
        b2.push_uci("d2d4")

        tt.store(b0, {"e2e4": 1.0}, (0.5, 0.3, 0.2), mlh=30.0)
        tt.store(b1, {"e7e5": 1.0}, (0.4, 0.3, 0.3), mlh=28.0)
        # Access b0 so b1 becomes least recently used
        assert tt.lookup(b0) is not None

        tt.store(b2, {"d7d5": 1.0}, (0.45, 0.3, 0.25), mlh=29.0)
        assert len(tt) == 2
        assert b0 in tt
        assert b2 in tt
        assert b1 not in tt

    def test_path_aware_repetition_draw_override(self) -> None:
        tt = TranspositionTable(max_entries=16)
        board = chess.Board()
        zhash = TranspositionTable.board_hash(board)
        tt.store(board, {"e2e4": 0.8, "d2d4": 0.2}, (0.9, 0.05, 0.05), mlh=50.0)

        # Set path_hashes triggers 2-fold draw override
        rep_set = tt.lookup(board, path_hashes={zhash})
        assert rep_set is not None
        assert rep_set.is_repetition_draw is True
        assert rep_set.wdl == DRAW_WDL
        assert rep_set.mlh == 0.0
        assert rep_set.policy_priors == {"e2e4": 0.8, "d2d4": 0.2}

        # Sequence path_hashes with threshold=2 requires 2 prior occurrences
        no_rep = tt.lookup(board, path_hashes=[zhash], repetition_threshold=2)
        assert no_rep is not None and not no_rep.is_repetition_draw
        rep_list = tt.lookup(board, path_hashes=[zhash, zhash], repetition_threshold=2)
        assert rep_list is not None and rep_list.is_repetition_draw

        # Mapping path_hashes (counts dict)
        rep_map = tt.lookup(board, path_hashes={zhash: 2}, repetition_threshold=2)
        assert rep_map is not None and rep_map.is_repetition_draw

        # Threshold <= 0 disables repetition override
        disabled = tt.lookup(board, path_hashes={zhash}, repetition_threshold=0)
        assert disabled is not None and not disabled.is_repetition_draw

        assert tt.stats()["repetition_overrides"] == 3

        tt.clear()
        assert len(tt) == 0
        assert tt.stats()["hits"] == 0
        assert tt.stats()["misses"] == 0
        assert tt.stats()["repetition_overrides"] == 0


# ---------------------------------------------------------------------------
# 2. SyzygyProber (syzygy.py)
# ---------------------------------------------------------------------------


class TestSyzygyProber:
    def test_none_and_nonexistent_auto_disable(self, tmp_path: Path) -> None:
        board = chess.Board("8/8/8/8/8/4k3/4P3/4K3 w - - 0 1")
        with SyzygyProber(None) as prober_none:
            assert prober_none.available is False
            assert prober_none.probe_wdl(board) is None
            assert prober_none.probe_dtz(board) is None

        missing = tmp_path / "does_not_exist"
        with SyzygyProber(missing) as prober_missing:
            assert prober_missing.available is False
            assert prober_missing.probe_wdl(board) is None

        # Empty directory (no .rtbw/.rtbz files)
        with SyzygyProber(tmp_path) as prober_empty:
            assert prober_empty.available is False

    def test_open_tablebase_oserror_auto_disables(self, tmp_path: Path) -> None:
        (tmp_path / "KPvK.rtbw").write_bytes(b"fake")
        with patch("chess.syzygy.open_tablebase", side_effect=OSError("bad tb")):
            prober = SyzygyProber(tmp_path)
            assert prober.available is False

    def test_mocked_wdl_dtz_and_guards(self, tmp_path: Path) -> None:
        (tmp_path / "KPvK.rtbw").write_bytes(b"fake")
        mock_tb = MagicMock()

        with patch("chess.syzygy.open_tablebase", return_value=mock_tb):
            with SyzygyProber(tmp_path, max_pieces=4) as prober:
                assert prober.available is True

                # Too many pieces -> guard blocks probe
                start_board = chess.Board()
                assert prober.probe_wdl(start_board) is None
                assert prober.probe_dtz(start_board) is None
                mock_tb.probe_wdl.assert_not_called()

                # Castling rights present -> guard blocks probe
                castling_board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")
                assert prober.probe_wdl(castling_board) is None
                mock_tb.probe_wdl.assert_not_called()

                # Valid 3-piece endgame without castling
                endgame = chess.Board("8/8/8/8/8/4k3/4P3/4K3 w - - 0 1")
                for raw_wdl, expected in (
                    (2, (1.0, 0.0, 0.0)),
                    (-2, (0.0, 0.0, 1.0)),
                    (1, (0.0, 1.0, 0.0)),
                    (0, (0.0, 1.0, 0.0)),
                    (-1, (0.0, 1.0, 0.0)),
                ):
                    mock_tb.probe_wdl.return_value = raw_wdl
                    assert prober.probe_wdl(endgame) == expected

                mock_tb.probe_dtz.return_value = 14
                assert prober.probe_dtz(endgame) == 14

                # Missing tablebase errors return None cleanly
                mock_tb.probe_wdl.side_effect = chess.syzygy.MissingTableError()
                assert prober.probe_wdl(endgame) is None
                mock_tb.probe_dtz.side_effect = KeyError("missing")
                assert prober.probe_dtz(endgame) is None

            # Context manager exit closes tablebase
            mock_tb.close.assert_called_once()
            assert prober.available is False


# ---------------------------------------------------------------------------
# 3. MCTS (mcts.py)
# ---------------------------------------------------------------------------


class _ControlledBackend:
    """Deterministic test backend mapping FEN prefixes to custom (priors, wdl, mlh)."""

    def __init__(
        self,
        *,
        move_wdl: dict[str, tuple[float, float, float]] | None = None,
        move_mlh: dict[str, float] | None = None,
        root_priors: dict[str, float] | None = None,
        default_wdl: tuple[float, float, float] = (0.3, 0.4, 0.3),
        default_mlh: float = 30.0,
    ) -> None:
        self.move_wdl = move_wdl or {}
        self.move_mlh = move_mlh or {}
        self.root_priors = root_priors or {}
        self.default_wdl = default_wdl
        self.default_mlh = default_mlh
        self.batch_sizes: list[int] = []

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.batch_sizes.append(len(boards))
        move_to_idx, flip_fn = _get_vocab_helpers()
        b = len(boards)
        policy = np.zeros((b, VOCAB_SIZE), dtype=np.float32)
        wdl = np.zeros((b, 3), dtype=np.float32)
        mlh = np.zeros((b,), dtype=np.float32)

        for i, board in enumerate(boards):
            legal = list(board.legal_moves)
            is_black = board.turn == chess.BLACK
            if legal:
                for mv in legal:
                    uci = mv.uci()
                    key = flip_fn(uci) if is_black else uci
                    idx = move_to_idx.get(key, -1)
                    if 0 <= idx < VOCAB_SIZE:
                        policy[i, idx] = self.root_priors.get(uci, 1.0 / len(legal))
                s = policy[i].sum()
                if s > 0:
                    policy[i] /= s

            fen_key = board.board_fen()
            wdl[i] = self.move_wdl.get(fen_key, self.default_wdl)
            mlh[i] = self.move_mlh.get(fen_key, self.default_mlh)
        return policy, wdl, mlh


class TestMCTSHelpersAndBackends:
    def test_wdl_conversions_and_fallback_vocab(self) -> None:
        assert wdl_to_value((0.6, 0.2, 0.2), contempt=0.0) == pytest.approx(0.4)
        assert wdl_to_value((0.0, 1.0, 0.0), contempt=0.3) == pytest.approx(0.3)
        assert wdl_to_value((0.0, 1.0, 0.0), contempt=-0.3) == pytest.approx(-0.3)
        assert wdl_to_value((1.0, 1.0, 0.0), contempt=0.5) == 1.0

        assert abs(wdl_to_cp((0.3, 0.4, 0.3))) < 1e-6
        assert wdl_to_cp((0.99, 0.01, 0.0)) > 500.0
        assert wdl_to_cp((0.0, 0.01, 0.99)) < -500.0

        assert _flip_uci_fallback("e2e4") == "e7e5"
        assert _flip_uci_fallback("e7e8q") == "e2e1q"
        vocab = _build_fallback_vocab()
        assert len(vocab) == VOCAB_SIZE
        assert "e2e4" in vocab and "e7e8q" in vocab and "a2a1n" in vocab

    def test_uniform_heuristic_backend_normal_and_terminal(self) -> None:
        backend = UniformHeuristicBackend(temperature=1.0)
        assert isinstance(backend, BatchInferenceBackend)

        start = chess.Board()
        # Capture + promotion + check position
        promo_board = chess.Board("4k3/4P3/8/8/8/8/8/4K3 w - - 0 1")
        # Checkmate (Fool's mate)
        mate_board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        # Stalemate
        stale_board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")

        policy, wdl, mlh = backend.evaluate_batch([start, promo_board, mate_board, stale_board])
        assert policy.shape == (4, VOCAB_SIZE)
        assert wdl.shape == (4, 3)
        assert mlh.shape == (4,)

        assert np.isclose(policy[0].sum(), 1.0, atol=1e-5)
        assert np.isclose(wdl[0].sum(), 1.0, atol=1e-5)
        assert mlh[0] > 0.0

        # Checkmate: WDL=(0, 0, 1), mlh=0
        assert tuple(wdl[2]) == pytest.approx((0.0, 0.0, 1.0))
        assert mlh[2] == 0.0

        # Stalemate: WDL=(0, 1, 0), mlh=0
        assert tuple(wdl[3]) == pytest.approx((0.0, 1.0, 0.0))
        assert mlh[3] == 0.0

    def test_pytorch_backend_dense_and_looped(self) -> None:
        torch.manual_seed(0)
        dense_model = ChessTransformer(PRESETS["tiny_test"])
        dense_backend = PyTorchInferenceBackend(dense_model, device="cpu")

        # Empty batch
        p0, w0, m0 = dense_backend.evaluate_batch([])
        assert p0.shape == (0, VOCAB_SIZE)
        assert w0.shape == (0, 3)
        assert m0.shape == (0,)

        boards = [
            chess.Board(),
            chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
        ]
        p, w, m = dense_backend.evaluate_batch(boards)
        assert p.shape == (2, VOCAB_SIZE)
        assert w.shape == (2, 3)
        assert m.shape == (2,)
        assert np.allclose(p.sum(axis=-1), 1.0, atol=1e-5)
        assert np.allclose(w.sum(axis=-1), 1.0, atol=1e-5)
        assert np.all((m >= 0.0) & (m <= 200.0))

        # Looped transformer backend with explicit num_loops
        loop_model = LoopChessTransformer(PRESETS["loop_tiny_test"])
        loop_backend = PyTorchInferenceBackend(loop_model, num_loops=2)
        assert loop_backend._accepts_num_loops is True
        p_l, w_l, m_l = loop_backend.evaluate_batch(boards)
        assert p_l.shape == (2, VOCAB_SIZE)
        assert np.allclose(p_l.sum(axis=-1), 1.0, atol=1e-5)
        assert np.allclose(w_l.sum(axis=-1), 1.0, atol=1e-5)

        # Parameterless module falls back to CPU
        class _NoParamModel(nn.Module):
            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                b = x.shape[0]
                return {
                    "policy_logits": torch.zeros((b, VOCAB_SIZE)),
                    "wdl_logits": torch.zeros((b, 3)),
                    "mlh": torch.zeros((b, 1)),
                }

        noparam_backend = PyTorchInferenceBackend(_NoParamModel())
        assert noparam_backend.device == torch.device("cpu")


class TestBatchedMCTSEngine:
    def test_terminal_board_raises(self) -> None:
        engine = BatchedMCTSEngine()
        mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        with pytest.raises(ValueError, match="no legal moves"):
            engine.search(mate)

    @pytest.mark.parametrize(
        "mode,nodes", [("gumbel", 16), ("puct", 24), ("auto", 16), ("auto", 72)]
    )
    def test_search_modes_and_virtual_loss_batching(self, mode: str, nodes: int) -> None:
        cfg = MCTSConfig(
            nodes=nodes,
            search_mode=mode,  # type: ignore[arg-type]
            batch_size=4,
            gumbel_noise=False,
            seed=7,
        )
        engine = BatchedMCTSEngine(UniformHeuristicBackend(), cfg)
        board = chess.Board()
        res = engine.search(board)
        assert isinstance(res, SearchResult)
        assert res.best_move in board.legal_moves
        assert res.pv[0] == res.best_move
        assert sum(res.wdl) == pytest.approx(1.0, abs=1e-4)
        assert res.nodes >= 1
        assert res.nps > 0.0
        assert len(res.top_moves) >= 1

    def test_gumbel_noise_seeded_determinism(self) -> None:
        board = chess.Board()
        res1 = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=16, search_mode="gumbel", gumbel_noise=True, seed=123),
        ).search(board)
        res2 = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=16, search_mode="gumbel", gumbel_noise=True, seed=123),
        ).search(board)
        assert res1.best_move == res2.best_move
        assert res1.wdl == pytest.approx(res2.wdl)

    def test_single_legal_move_fast_path(self) -> None:
        # King in check with only one legal escape (Kh1 -> Kg1)
        board = chess.Board("6k1/8/8/8/8/8/5r2/7K w - - 0 1")
        legal = list(board.legal_moves)
        assert len(legal) == 1
        res = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=16, search_mode="gumbel", gumbel_noise=False),
        ).search(board)
        assert res.best_move == legal[0]
        assert res.nodes == 1

    @pytest.mark.parametrize("mode", ["gumbel", "puct"])
    def test_forced_mate_in_1_white_and_black(self, mode: str) -> None:
        # Scholar's mate in 1 for White: Qxf7# (h5f7)
        white_mate = chess.Board(
            "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        )
        cfg = MCTSConfig(nodes=48, search_mode=mode, batch_size=4, gumbel_noise=False, seed=0)  # type: ignore[arg-type]
        res_w = BatchedMCTSEngine(UniformHeuristicBackend(), cfg).search(white_mate)
        assert res_w.best_move == chess.Move.from_uci("h5f7")
        assert res_w.wdl[0] > 0.9

        # Black mate in 1: Qxf2# (h4f2)
        black_mate = chess.Board(
            "rnb1k1nr/pppp1ppp/8/2b1p3/4P2q/2N5/PPPP1PPP/R1BQKBNR b KQkq - 4 4"
        )
        res_b = BatchedMCTSEngine(UniformHeuristicBackend(), cfg).search(black_mate)
        assert res_b.best_move in black_mate.legal_moves
        # Verify the chosen move is actually a checkmate
        test_b = black_mate.copy()
        test_b.push(res_b.best_move)
        assert test_b.is_checkmate()
        assert res_b.wdl[0] > 0.9

    def test_wdl_contempt_effect(self) -> None:
        # Use K+P vs K+P (sufficient material) so children are evaluated by the backend.
        # e1d1 subtree -> exact draw (0, 1, 0); e1f1 subtree -> slight disadvantage (-0.10 for White).
        board = chess.Board("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1")
        m_draw = chess.Move.from_uci("e1d1")
        m_risk = chess.Move.from_uci("e1f1")

        class _ContemptBackend(_ControlledBackend):
            def evaluate_batch(
                self, boards: list[chess.Board]
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                policy, wdl, mlh = super().evaluate_batch(boards)
                for i, b in enumerate(boards):
                    wk = b.king(chess.WHITE)
                    if wk == chess.D1:
                        wdl[i] = (0.0, 1.0, 0.0)
                    elif wk == chess.F1:
                        # Slight disadvantage for White: W=0.45, L=0.55 from White POV
                        wdl[i] = (0.45, 0.0, 0.55) if b.turn == chess.WHITE else (0.55, 0.0, 0.45)
                return policy, wdl, mlh

        backend = _ContemptBackend(root_priors={"e1d1": 0.49, "e1f1": 0.49})
        # Positive contempt (+0.3): draw value = +0.3 > -0.10 -> prefers m_draw
        res_pos = BatchedMCTSEngine(
            backend,
            MCTSConfig(
                nodes=40, search_mode="puct", batch_size=4, contempt=0.3, k_mlh=0.0, use_tt=False
            ),
        ).search(board)
        # Negative contempt (-0.3): draw value = -0.3 < -0.10 -> avoids m_draw
        res_neg = BatchedMCTSEngine(
            backend,
            MCTSConfig(
                nodes=40, search_mode="puct", batch_size=4, contempt=-0.3, k_mlh=0.0, use_tt=False
            ),
        ).search(board)

        assert res_pos.best_move == m_draw
        assert res_neg.best_move == m_risk

    def test_mlh_tie_breaking_winning_and_losing(self) -> None:
        board = chess.Board("4k3/8/8/8/8/8/P6P/4K3 w - - 0 1")
        m_fast = chess.Move.from_uci("a2a3")
        m_slow = chess.Move.from_uci("h2h3")

        class _MLHBackend(_ControlledBackend):
            def __init__(self, *, white_winning: bool) -> None:
                super().__init__(root_priors={"a2a3": 0.45, "h2h3": 0.45})
                self.white_winning = white_winning

            def evaluate_batch(
                self, boards: list[chess.Board]
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                policy, wdl, mlh = super().evaluate_batch(boards)
                for i, b in enumerate(boards):
                    white_wdl = (0.9, 0.0, 0.1) if self.white_winning else (0.1, 0.0, 0.9)
                    wdl[i] = (
                        white_wdl if b.turn == chess.WHITE else (white_wdl[2], 0.0, white_wdl[0])
                    )
                    if b.piece_at(chess.A3) is not None:
                        mlh[i] = 5.0
                    elif b.piece_at(chess.H3) is not None:
                        mlh[i] = 95.0
                    else:
                        mlh[i] = 50.0
                return policy, wdl, mlh

        # Winning case (parent Q > 0): prefer smaller MLH (m_fast)
        res_win = BatchedMCTSEngine(
            _MLHBackend(white_winning=True),
            MCTSConfig(nodes=32, search_mode="puct", batch_size=1, k_mlh=0.5, use_tt=False),
        ).search(board)
        assert res_win.best_move == m_fast

        # Losing case (parent Q < 0): prefer larger MLH (m_slow)
        res_loss = BatchedMCTSEngine(
            _MLHBackend(white_winning=False),
            MCTSConfig(nodes=32, search_mode="puct", batch_size=1, k_mlh=0.5, use_tt=False),
        ).search(board)
        assert res_loss.best_move == m_slow

    def test_exact_terminal_50_move_stalemate_repetition_and_syzygy(self) -> None:
        # 50-move draw: halfmove_clock=99 -> any quiet move hits 100
        b50 = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 99 60")
        res50 = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=20, search_mode="puct", batch_size=4),
        ).search(b50)
        assert res50.wdl == pytest.approx(DRAW_WDL, abs=1e-4)

        # Stalemate child: White has Q+K vs K, Qf7 stalemates Black, Qa8# mates Black
        b_stale_parent = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
        res_s = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=32, search_mode="puct", batch_size=4),
        ).search(b_stale_parent)
        assert res_s.best_move in b_stale_parent.legal_moves
        # Should prefer mate over stalemate
        after = b_stale_parent.copy()
        after.push(res_s.best_move)
        assert not after.is_stalemate()

        # Path repetition draw: mark all 1-ply child hashes as already visited
        b_rep = chess.Board("4k3/8/8/8/8/8/8/4K2R w - - 0 1")
        child_hashes: set[int] = set()
        for mv in b_rep.legal_moves:
            c = b_rep.copy()
            c.push(mv)
            child_hashes.add(TranspositionTable.board_hash(c))
        res_rep = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=24, search_mode="puct", batch_size=4),
        ).search(b_rep, path_hashes=child_hashes)
        assert res_rep.wdl == pytest.approx(DRAW_WDL, abs=1e-4)

        # Syzygy terminal cutoff inside MCTS
        mock_syzygy = MagicMock(spec=SyzygyProber)
        mock_syzygy.available = True
        mock_syzygy.probe_wdl.return_value = (0.0, 0.0, 1.0)  # Child loses -> root wins!
        mock_syzygy.probe_dtz.return_value = 6
        res_tb = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=12, search_mode="puct", batch_size=4),
            syzygy=mock_syzygy,
        ).search(chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"))
        assert res_tb.wdl == pytest.approx((1.0, 0.0, 0.0), abs=1e-4)
        assert res_tb.mlh == pytest.approx(7.0, abs=1e-4)

    def test_mcts_with_pytorch_dense_and_looped_models(self) -> None:
        torch.manual_seed(1)
        dense_backend = PyTorchInferenceBackend(ChessTransformer(PRESETS["tiny_test"]))
        res_d = BatchedMCTSEngine(
            dense_backend,
            MCTSConfig(nodes=12, search_mode="gumbel", batch_size=4, gumbel_noise=False),
        ).search(chess.Board())
        assert res_d.best_move in chess.Board().legal_moves

        loop_backend = PyTorchInferenceBackend(
            LoopChessTransformer(PRESETS["loop_tiny_test"]), num_loops=2
        )
        res_l = BatchedMCTSEngine(
            loop_backend,
            MCTSConfig(nodes=12, search_mode="puct", batch_size=4),
        ).search(chess.Board())
        assert res_l.best_move in chess.Board().legal_moves


# ---------------------------------------------------------------------------
# 4. UCI Protocol & Coach Analyzer Adapter (uci.py)
# ---------------------------------------------------------------------------


class TestUCIEngineAndCoachAdapter:
    def test_full_uci_session(self) -> None:
        loop_backend = PyTorchInferenceBackend(
            LoopChessTransformer(PRESETS["loop_tiny_test"]), num_loops=2
        )
        uci = UCIEngine(
            backend=loop_backend,
            config=MCTSConfig(nodes=8, batch_size=4, gumbel_noise=False, seed=0),
        )

        # Blank & unknown commands
        assert uci.handle_command("   ") == []
        assert uci.handle_command("foobar baz") == []

        # uci handshake
        uci_out = uci.handle_command("uci")
        assert uci_out[0] == f"id name {UCIEngine.ENGINE_NAME}"
        assert uci_out[1] == f"id author {UCIEngine.ENGINE_AUTHOR}"
        assert uci_out[-1] == "uciok"
        assert any("option name SearchMode" in line for line in uci_out)

        # isready
        assert uci.handle_command("isready") == ["readyok"]

        # setoption for all supported options + edge cases
        assert uci.handle_command("setoption") == []  # malformed, no 'name'
        assert uci.handle_command("setoption name Hash value 2") == []
        assert uci.options["Hash"] == 2
        assert uci.handle_command("setoption name Threads value 4") == []
        assert uci.options["Threads"] == 4
        assert uci.handle_command("setoption name SyzygyPath value <empty>") == []
        assert uci.options["SyzygyPath"] == ""
        assert uci.handle_command("setoption name BatchSize value 4") == []
        assert uci.mcts.config.batch_size == 4
        assert uci.handle_command("setoption name Nodes value 6") == []
        assert uci.mcts.config.nodes == 6
        assert uci.handle_command("setoption name Contempt value 25") == []
        assert uci.mcts.config.contempt == pytest.approx(0.25)
        assert uci.handle_command("setoption name Contempt value -0.4") == []
        assert uci.mcts.config.contempt == pytest.approx(-0.4)
        assert uci.handle_command("setoption name SearchMode value puct") == []
        assert uci.mcts.config.search_mode == "puct"
        assert uci.handle_command("setoption name Loops value 3") == []
        assert uci.options["Loops"] == 3
        assert loop_backend.num_loops == 3
        # setoption with name but no value
        assert uci.handle_command("setoption name SyzygyPath") == []

        # ucinewgame
        assert uci.handle_command("ucinewgame") == []
        assert len(uci.mcts.tt) == 0
        assert uci.board.fen() == chess.STARTING_FEN

        # position startpos moves ... (and trailing illegal move stops cleanly)
        assert uci.handle_command("position") == []
        assert uci.handle_command("position invalid_tok") == []
        assert uci.handle_command("position startpos moves e2e4 e7e5 g1f3 a1h8") == []
        assert len(uci.move_history) == 3
        assert len(uci.path_hashes) == 3

        # go nodes
        go_nodes = uci.handle_command("go nodes 6")
        assert len(go_nodes) == 2
        assert go_nodes[0].startswith("info depth ")
        assert " wdl " in go_nodes[0]
        assert go_nodes[1].startswith("bestmove ")
        bm = chess.Move.from_uci(go_nodes[1].split()[1])
        assert bm in uci.board.legal_moves

        # position fen ... moves ...
        fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        assert uci.handle_command(f"position fen {fen} moves f1b5") == []
        assert uci.board.turn == chess.BLACK

        # go movetime / wtime+btime / depth / default / invalid token
        for cmd in (
            "go movetime 40",
            "go wtime 5000 btime 5000 winc 100 binc 100 movestogo 25",
            "go depth 1",
            "go",
            "go nodes notanint",
        ):
            out = uci.handle_command(cmd)
            assert len(out) == 2 and out[1].startswith("bestmove ")

        # Terminal position -> bestmove 0000
        mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        uci.handle_command(f"position fen {mate_fen}")
        assert uci.handle_command("go nodes 8") == ["bestmove 0000"]

        # stop & quit
        assert uci.handle_command("stop") == []
        assert uci.stopped is True
        assert uci.handle_command("quit") == []
        assert uci.quit_requested is True

    def test_stdio_loop_and_analyse(self) -> None:
        uci = UCIEngine(config=MCTSConfig(nodes=6, batch_size=2, gumbel_noise=False))
        inp = io.StringIO("uci\nisready\nposition startpos\ngo nodes 4\nquit\nextra_ignored\n")
        out = io.StringIO()
        uci.run_stdio_loop(inp=inp, out=out)
        text = out.getvalue()
        assert "uciok\n" in text
        assert "readyok\n" in text
        assert "bestmove " in text
        assert uci.quit_requested is True

        top = uci.analyse(chess.Board(), nodes=8, multipv=2)
        assert 1 <= len(top) <= 2
        mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        assert uci.analyse(mate) == []

    def test_make_coach_analyzer_fn_schema_and_mover_perspective(self) -> None:
        mcts = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=16, batch_size=4, gumbel_noise=False, seed=0),
        )
        uci = UCIEngine(mcts=mcts)

        # Works when given either UCIEngine or BatchedMCTSEngine
        analyzer_from_uci = make_coach_analyzer_fn(uci, default_nodes=16, source="test_engine")
        analyzer_from_mcts = make_coach_analyzer_fn(mcts, default_nodes=16, source="test_mcts")

        # 1. White to move, White up a full Queen -> positive mover-perspective eval_cp
        white_up_q = "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1"
        res_w = analyzer_from_uci(white_up_q, 2)
        assert res_w["source"] == "test_engine"
        assert res_w["best_move"] is not None
        assert res_w["best_san"] is not None
        assert res_w["eval_cp"] > 100.0
        assert 50.0 < res_w["win_prob"] <= 100.0
        assert len(res_w["pv"]) >= 1
        assert len(res_w["top_moves"]) >= 1
        for entry in res_w["top_moves"]:
            assert set(entry.keys()) == {"uci", "san", "cp", "pv"}

        # 2. Black to move, Black up a full Queen -> POSITIVE mover-perspective eval_cp!
        black_up_q = "4k3/4q3/8/8/8/8/8/4K3 b - - 0 1"
        res_b_up = analyzer_from_mcts(black_up_q, 2)
        assert res_b_up["source"] == "test_mcts"
        assert res_b_up["eval_cp"] > 100.0
        assert 50.0 < res_b_up["win_prob"] <= 100.0

        # 3. Black to move, Black down a full Queen -> NEGATIVE mover-perspective eval_cp!
        black_down_q = "4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1"
        res_b_down = analyzer_from_mcts(black_down_q, 2)
        assert res_b_down["eval_cp"] < -100.0
        assert 0.0 <= res_b_down["win_prob"] < 50.0

        # 4. Terminal positions: checkmate & stalemate
        mate_fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        res_mate = analyzer_from_uci(mate_fen, 2)
        assert res_mate["best_move"] is None
        assert res_mate["eval_cp"] == -10_000.0
        assert res_mate["win_prob"] == 0.0
        assert res_mate["pv"] == []

        stale_fen = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
        res_stale = analyzer_from_uci(stale_fen, 2)
        assert res_stale["best_move"] is None
        assert res_stale["eval_cp"] == 0.0
        assert res_stale["win_prob"] == 50.0

    def test_parse_args_and_main(self) -> None:
        args = parse_args(
            ["--nodes", "32", "--batch-size", "8", "--search-mode", "puct", "--contempt", "0.1"]
        )
        assert args.nodes == 32
        assert args.batch_size == 8
        assert args.search_mode == "puct"
        assert args.contempt == pytest.approx(0.1)

        with patch.object(UCIEngine, "run_stdio_loop") as mock_loop:
            main(["--nodes", "16", "--hash-mb", "2"])
            mock_loop.assert_called_once()

    def test_nodes_one_is_deterministic_prior_argmax_even_with_gumbel_noise(self) -> None:
        board = chess.Board()
        backend = _ControlledBackend(root_priors={"e2e4": 0.90, "d2d4": 0.05})
        expected = chess.Move.from_uci("e2e4")

        for mode in ("auto", "gumbel", "puct"):
            for seed in range(10):
                engine = BatchedMCTSEngine(
                    backend,
                    MCTSConfig(
                        nodes=1,
                        search_mode=mode,  # type: ignore[arg-type]
                        gumbel_noise=True,
                        seed=seed,
                        use_tt=False,
                    ),
                )
                res = engine.search(board)
                assert res.best_move == expected
                assert res.nodes == 1

    def test_load_chess_transformer_checkpoint_safetensors_pt_and_cli(self, tmp_path: Path) -> None:
        from dataclasses import replace

        from safetensors.torch import save_file

        assert resolve_torch_device("cpu") == torch.device("cpu")
        assert resolve_torch_device(torch.device("cpu")) == torch.device("cpu")
        assert isinstance(resolve_torch_device("auto"), torch.device)

        # 1. Dense .safetensors checkpoint
        torch.manual_seed(11)
        dense_ref = ChessTransformer(PRESETS["tiny_test"]).eval()
        st_dense = tmp_path / "dense_tiny.safetensors"
        save_file({k: v.contiguous() for k, v in dense_ref.state_dict().items()}, str(st_dense))

        dense_loaded = load_chess_transformer_checkpoint(st_dense, preset="tiny_test", device="cpu")
        x = torch.randn((1, 64, PRESETS["tiny_test"].input_channels))
        with torch.inference_mode():
            assert torch.allclose(
                dense_ref(x)["policy_logits"], dense_loaded(x)["policy_logits"], atol=1e-6
            )

        # 2. Looped .pt checkpoint (wrapped in model_state_dict + _orig_mod. prefix)
        torch.manual_seed(12)
        loop_cfg = replace(PRESETS["loop_tiny_test"], loop_regime="mor_expert_choice")
        loop_ref = LoopChessTransformer(loop_cfg).eval()
        pt_loop = tmp_path / "loop_mor.pt"
        prefixed_sd = {f"_orig_mod.{k}": v for k, v in loop_ref.state_dict().items()}
        torch.save({"step": 5, "model_state_dict": prefixed_sd}, pt_loop)

        loop_loaded = load_chess_transformer_checkpoint(
            pt_loop,
            preset="loop_tiny_test",
            looped=True,
            loop_regime="mor_expert_choice",
            device="cpu",
        )
        with torch.inference_mode():
            assert torch.allclose(
                loop_ref(x, num_loops=3)["policy_logits"],
                loop_loaded(x, num_loops=3)["policy_logits"],
                atol=1e-6,
            )

        # 3. Raw state_dict .pt checkpoint
        raw_pt = tmp_path / "dense_raw.pt"
        torch.save(dense_ref.state_dict(), raw_pt)
        raw_loaded = load_chess_transformer_checkpoint(raw_pt, preset="tiny_test", device="cpu")
        with torch.inference_mode():
            assert torch.allclose(
                dense_ref(x)["policy_logits"], raw_loaded(x)["policy_logits"], atol=1e-6
            )

        # 4. Error paths
        with pytest.raises(FileNotFoundError):
            load_chess_transformer_checkpoint(tmp_path / "missing.safetensors", preset="tiny_test")
        bad_pt = tmp_path / "bad.pt"
        torch.save([1, 2, 3], bad_pt)
        with pytest.raises(ValueError, match="Expected checkpoint dict"):
            load_chess_transformer_checkpoint(bad_pt, preset="tiny_test")

        # 5. CLI flags + main() wiring PyTorchInferenceBackend
        st_loop = tmp_path / "loop_ouro.safetensors"
        loop_ouro = LoopChessTransformer(PRESETS["loop_tiny_test"]).eval()
        save_file({k: v.contiguous() for k, v in loop_ouro.state_dict().items()}, str(st_loop))

        parsed = parse_args(
            [
                "--checkpoint",
                str(st_loop),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--loops",
                "3",
                "--device",
                "cpu",
                "--no-gumbel-noise",
                "--nodes",
                "1",
            ]
        )
        assert parsed.checkpoint == str(st_loop)
        assert parsed.preset == "loop_tiny_test"
        assert parsed.looped is True
        assert parsed.loop_regime == "ouro_halt"
        assert parsed.loops == 3
        assert parsed.device == "cpu"
        assert parsed.no_gumbel_noise is True

        captured: list[UCIEngine] = []

        def _capture_loop(self_uci: UCIEngine) -> None:
            captured.append(self_uci)

        with patch.object(UCIEngine, "run_stdio_loop", _capture_loop):
            main(
                [
                    "--checkpoint",
                    str(st_loop),
                    "--preset",
                    "loop_tiny_test",
                    "--looped",
                    "--loops",
                    "3",
                    "--device",
                    "cpu",
                    "--no-gumbel-noise",
                    "--nodes",
                    "1",
                ]
            )

        assert len(captured) == 1
        uci_engine = captured[0]
        assert isinstance(uci_engine.mcts.backend, PyTorchInferenceBackend)
        assert uci_engine.mcts.backend.num_loops == 3
        assert uci_engine.mcts.config.gumbel_noise is False
        out_go = uci_engine.handle_command("go nodes 1")
        assert len(out_go) == 2 and out_go[1].startswith("bestmove ")

    def test_amp_dtype_validation_cuda_autocast_and_uci_flags(self, tmp_path: Path) -> None:
        import contextlib

        from safetensors.torch import save_file

        dense_model = ChessTransformer(PRESETS["tiny_test"]).eval()

        # Valid amp_dtype values normalize cleanly on CPU
        for raw, expected in (("none", "none"), ("fp16", "fp16"), ("BF16", "bf16")):
            be = PyTorchInferenceBackend(dense_model, device="cpu", amp_dtype=raw)
            assert be.amp_dtype == expected
            p, w, m = be.evaluate_batch([chess.Board()])
            assert p.dtype == np.float32
            assert w.dtype == np.float32
            assert m.dtype == np.float32
            assert np.allclose(p.sum(axis=-1), 1.0, atol=1e-5)

        # Invalid amp_dtype raises ValueError
        for bad in ("int8", "fp32", "", "auto"):
            with pytest.raises(ValueError, match="Invalid amp_dtype"):
                PyTorchInferenceBackend(dense_model, device="cpu", amp_dtype=bad)
        with pytest.raises(ValueError, match="amp_dtype must be one of"):
            PyTorchInferenceBackend(dense_model, device="cpu", amp_dtype=123)  # type: ignore[arg-type]

        # Verify CUDA autocast branch invokes torch.autocast and casts float16 outputs back to FP32
        class _HalfOutputModel(nn.Module):
            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                b = x.shape[0]
                return {
                    "policy_logits": torch.zeros((b, VOCAB_SIZE), dtype=torch.float16),
                    "wdl_logits": torch.zeros((b, 3), dtype=torch.float16),
                    "mlh": torch.ones((b, 1), dtype=torch.float16),
                }

        cuda_be = PyTorchInferenceBackend(_HalfOutputModel(), device="cpu", amp_dtype="fp16")
        # Simulate CUDA device check without requiring a physical GPU
        cuda_be.device = torch.device("cuda")
        autocast_calls: list[tuple[str, torch.dtype]] = []

        def _fake_autocast(
            device_type: str, dtype: torch.dtype
        ) -> contextlib.AbstractContextManager:
            autocast_calls.append((device_type, dtype))
            return contextlib.nullcontext()

        orig_to = torch.Tensor.to

        def _cpu_redirect_to(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            if kwargs.get("device") == torch.device("cuda"):
                kwargs = {**kwargs, "device": torch.device("cpu")}
            return orig_to(self_t, *args, **kwargs)  # type: ignore[arg-type]

        with (
            patch("torch.autocast", side_effect=_fake_autocast),
            patch.object(torch.Tensor, "to", _cpu_redirect_to),
        ):
            p_h, w_h, m_h = cuda_be.evaluate_batch([chess.Board()])

        assert autocast_calls == [("cuda", torch.float16)]
        assert p_h.dtype == np.float32 and np.allclose(p_h.sum(axis=-1), 1.0, atol=1e-5)
        assert w_h.dtype == np.float32 and np.allclose(w_h.sum(axis=-1), 1.0, atol=1e-5)
        assert m_h.dtype == np.float32

        # UCI CLI --amp-dtype and --gumbel-m parsing and main() forwarding
        st_path = tmp_path / "tiny_dense.safetensors"
        save_file({k: v.contiguous() for k, v in dense_model.state_dict().items()}, str(st_path))

        parsed = parse_args(
            [
                "--checkpoint",
                str(st_path),
                "--preset",
                "tiny_test",
                "--device",
                "cpu",
                "--amp-dtype",
                "bf16",
                "--gumbel-m",
                "8",
            ]
        )
        assert parsed.amp_dtype == "bf16"
        assert parsed.gumbel_m == 8

        captured: list[UCIEngine] = []
        with patch.object(UCIEngine, "run_stdio_loop", lambda self_uci: captured.append(self_uci)):
            main(
                [
                    "--checkpoint",
                    str(st_path),
                    "--preset",
                    "tiny_test",
                    "--device",
                    "cpu",
                    "--amp-dtype",
                    "fp16",
                    "--gumbel-m",
                    "8",
                    "--nodes",
                    "16",
                ]
            )
        assert len(captured) == 1
        assert isinstance(captured[0].mcts.backend, PyTorchInferenceBackend)
        assert captured[0].mcts.backend.amp_dtype == "fp16"
        assert captured[0].mcts.config.gumbel_m == 8

    def test_run_v2_eval_and_interp_amp_and_search_flags(self, tmp_path: Path) -> None:
        import importlib.util

        import chess.pgn

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_v2_eval_and_interp.py"
        spec = importlib.util.spec_from_file_location("run_v2_eval_and_interp_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        args = mod.parse_args(
            [
                "--checkpoint",
                str(tmp_path / "dummy.safetensors"),
                "--preset",
                "tiny_test",
                "--output-dir",
                str(tmp_path / "out"),
                "--amp-dtype",
                "fp16",
                "--sf-batch-size",
                "32",
                "--sf-search-mode",
                "puct",
                "--sf-gumbel-m",
                "8",
            ]
        )
        assert args.amp_dtype == "fp16"
        assert args.sf_batch_size == 32
        assert args.sf_search_mode == "puct"
        assert args.sf_gumbel_m == 8

        # Verify run_multi_anchor_stockfish_match forwards all new flags into MCTS & backend
        dense_model = ChessTransformer(PRESETS["tiny_test"]).eval()
        captured_mcts: list[BatchedMCTSEngine] = []

        def _fake_play_game(
            mcts: BatchedMCTSEngine,
            sf_engine: object,
            *,
            opening_fen: str,
            model_is_white: bool,
            **kwargs: object,
        ) -> tuple[float, chess.pgn.Game, dict[str, object]]:
            captured_mcts.append(mcts)
            game = chess.pgn.Game()
            return (
                0.5,
                game,
                {
                    "opening_fen": opening_fen,
                    "model_color": "white" if model_is_white else "black",
                    "result": "1/2-1/2",
                    "model_score": 0.5,
                    "plies": 2,
                    "termination": "draw",
                },
            )

        fake_engine = MagicMock()
        fake_engine.id = {"name": "Stockfish 17.1"}
        fake_engine.options = {}

        with (
            patch.object(mod, "_find_stockfish_binary", return_value="/fake/stockfish"),
            patch.object(mod.chess.engine.SimpleEngine, "popen_uci", return_value=fake_engine),
            patch.object(mod, "_play_single_match_game", side_effect=_fake_play_game),
        ):
            rep = mod.run_multi_anchor_stockfish_match(
                dense_model,
                output_dir=tmp_path / "sf_out",
                device=torch.device("cpu"),
                sf_elos=[2400],
                sf_games=2,
                sf_nodes=16,
                sf_batch_size=32,
                sf_search_mode="gumbel",
                sf_gumbel_m=8,
                amp_dtype="bf16",
            )

        assert rep["amp_dtype"] == "bf16"
        assert rep["model_batch_size"] == 32
        assert rep["model_search_mode"] == "gumbel"
        assert rep["model_gumbel_m"] == 8
        assert len(captured_mcts) == 2
        assert isinstance(captured_mcts[0].backend, PyTorchInferenceBackend)
        assert captured_mcts[0].backend.amp_dtype == "bf16"
        assert captured_mcts[0].config.batch_size == 32
        assert captured_mcts[0].config.search_mode == "gumbel"
        assert captured_mcts[0].config.gumbel_m == 8

    def test_uci_handle_go_sanitizes_non_finite_wdl_and_scores(self) -> None:
        """Non-finite WDL/cp/nps from MCTS must never raise ValueError in UCIEngine._handle_go."""
        uci = UCIEngine(config=MCTSConfig(nodes=4, batch_size=2, gumbel_noise=False))
        uci.handle_command("position startpos")
        fake_res = SearchResult(
            best_move=chess.Move.from_uci("e2e4"),
            pv=[chess.Move.from_uci("e2e4")],
            wdl=(float("nan"), float("nan"), float("nan")),
            score_cp=float("nan"),
            mlh=20.0,
            nodes=16,
            nps=float("inf"),
        )
        with patch.object(uci.mcts, "search", return_value=fake_res):
            out = uci.handle_command("go nodes 16")
        assert len(out) == 2
        assert "score cp 0" in out[0]
        assert "nps 0" in out[0]
        assert "wdl 333 334 333" in out[0]
        assert out[1] == "bestmove e2e4"

        # All-zero/negative WDL also safely falls back to neutral sum=1000
        zero_res = SearchResult(
            best_move=chess.Move.from_uci("d2d4"),
            pv=[chess.Move.from_uci("d2d4")],
            wdl=(-0.1, 0.0, -0.2),
            score_cp=50_000.0,
            mlh=10.0,
            nodes=8,
            nps=-5.0,
        )
        with patch.object(uci.mcts, "search", return_value=zero_res):
            out_zero = uci.handle_command("go nodes 8")
        assert "score cp 10000" in out_zero[0]
        assert "nps 0" in out_zero[0]
        assert "wdl 333 334 333" in out_zero[0]
        assert out_zero[1] == "bestmove d2d4"


# ---------------------------------------------------------------------------
# 5. Fastchess Match Eval & Pentanomial SPRT (match_eval.py)
# ---------------------------------------------------------------------------


class TestMatchEval:
    def test_build_fastchess_cmd_variants(self) -> None:
        cfg = FastchessConfig(
            fastchess_bin="/usr/local/bin/fastchess",
            engine1_cmd="chessfm-uci",
            engine1_name="ChessFM-v2",
            engine1_options={"Hash": "256", "SearchMode": "puct"},
            engine2_cmd="stockfish",
            engine2_name="SF19",
            engine2_options={"Threads": "1"},
            tc="10+0.1",
            openings_file="openings.epd",
            pgnout="match.pgn",
            rounds=200,
            concurrency=8,
            repeat=True,
            recover=True,
            sprt_elo0=0.0,
            sprt_elo1=10.0,
        )
        cmd = build_fastchess_cmd(cfg)
        assert cmd[0] == "/usr/local/bin/fastchess"
        assert "option.Hash=256" in cmd
        assert "option.SearchMode=puct" in cmd
        assert "tc=10+0.1" in cmd
        assert "-repeat" in cmd and "-recover" in cmd
        assert "-openings" in cmd and "file=openings.epd" in cmd
        assert "-sprt" in cmd and "elo0=0.0" in cmd and "elo1=10.0" in cmd
        assert "-pgnout" in cmd and "file=match.pgn" in cmd

        # Nodes mode without SPRT, repeat, or recover
        cfg_nodes = FastchessConfig(
            nodes=64,
            repeat=False,
            recover=False,
            sprt_elo0=None,
            sprt_elo1=None,
        )
        cmd_nodes = build_fastchess_cmd(cfg_nodes)
        assert "nodes=64" in cmd_nodes
        assert "-sprt" not in cmd_nodes
        assert "-repeat" not in cmd_nodes
        assert "-recover" not in cmd_nodes

    def test_sprt_bounds_and_pentanomial_llr(self) -> None:
        lower, upper = compute_sprt_bounds(0.05, 0.05)
        assert lower == pytest.approx(math.log(0.05 / 0.95))
        assert upper == pytest.approx(math.log(0.95 / 0.05))

        with pytest.raises(ValueError, match="alpha and beta must be in"):
            compute_sprt_bounds(0.0, 0.05)
        with pytest.raises(ValueError, match="alpha and beta must be in"):
            compute_sprt_bounds(0.05, 1.0)

        with pytest.raises(ValueError, match="non-negative"):
            compute_pentanomial_llr(-1, 0, 0, 0, 0, 0.0, 10.0)

        assert compute_pentanomial_llr(0, 0, 0, 0, 0, 0.0, 10.0) == 0.0

        llr_win = compute_pentanomial_llr(5, 10, 40, 35, 30, 0.0, 10.0)
        llr_loss = compute_pentanomial_llr(30, 35, 40, 10, 5, 0.0, 10.0)
        assert llr_win > 0.0
        assert llr_loss < 0.0

    def test_parse_fastchess_output_h1_h0_running_and_edge_cases(self) -> None:
        stdout_h1 = """
Score of ChessFM vs Stockfish: 120 - 80 - 200 [0.550] 400
Elo difference: 34.8 +/- 24.2, LOS: 99.8 %, DrawRatio: 50.0 %
Ptnml(0-2): 10, 35, 95, 45, 15
SPRT: llr 2.96 (100.5%), lbound -2.94, ubound 2.94 - H1 was accepted
"""
        parsed_h1 = parse_fastchess_output(stdout_h1)
        assert parsed_h1["wins"] == 120
        assert parsed_h1["losses"] == 80
        assert parsed_h1["draws"] == 200
        assert parsed_h1["games"] == 400
        assert parsed_h1["score_rate"] == pytest.approx(0.55)
        assert parsed_h1["pentanomial"] == (10, 35, 95, 45, 15)
        assert parsed_h1["elo_diff"] == pytest.approx(34.8)
        assert parsed_h1["elo_error"] == pytest.approx(24.2)
        assert parsed_h1["llr"] == pytest.approx(2.96)
        assert parsed_h1["sprt_status"] == "H1"

        stdout_h0 = """
Score of ChessFM vs Stockfish: 70 - 130 - 200 [0.425] 400
Elo difference: -52.5 +/- 23.1
Ptnml(0-2): 25, 50, 90, 25, 10
SPRT: llr -2.97 (-101.0%), lbound -2.94, ubound 2.94 - H0 was accepted
"""
        parsed_h0 = parse_fastchess_output(stdout_h0)
        assert parsed_h0["sprt_status"] == "H0"
        assert parsed_h0["elo_diff"] == pytest.approx(-52.5)

        stdout_running = """
Score of ChessFM vs Stockfish: 10 - 10 - 20 [0.500] 40
Elo difference: nan +/- nan
SPRT: llr 0.12 (4.1%), lbound -2.94, ubound 2.94
"""
        parsed_run = parse_fastchess_output(stdout_running)
        assert parsed_run["sprt_status"] == "running"
        assert parsed_run["elo_diff"] is None
        assert parsed_run["elo_error"] is None

        # Bound crossing without explicit "accepted" text
        assert (
            parse_fastchess_output("SPRT: llr 3.10 (105%), lbound -2.94, ubound 2.94")[
                "sprt_status"
            ]
            == "H1"
        )
        assert (
            parse_fastchess_output("SPRT: llr -3.10 (-105%), lbound -2.94, ubound 2.94")[
                "sprt_status"
            ]
            == "H0"
        )

        empty = parse_fastchess_output("")
        assert empty["games"] == 0
        assert empty["sprt_status"] is None
