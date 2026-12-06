"""Deterministic CPU unit tests for DeepMind 10,000-Puzzle Evaluator & Overlap Auditor."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from chessfm.chess_transformer.config import PRESETS
from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    CHESSPOS64_SIZE,
    encode_position_to_chesspos64,
)
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig, UniformHeuristicBackend
from chessfm.eval.puzzles import (
    CHESSPOS64_KEY_BYTES,
    DEEPMIND_PUZZLES_URL,
    DEFAULT_RATING_BANDS,
    PuzzleRecord,
    audit_chesspos64_puzzle_overlap,
    build_puzzle_position_keys,
    check_amp_parity,
    discover_chesspos64_shards,
    download_deepmind_puzzles,
    encode_board_chesspos64_key,
    estimate_puzzle_elo,
    evaluate_model_on_puzzles,
    evaluate_puzzles_batched,
    load_puzzles_csv,
    main,
    make_mcts_puzzle_predictor,
    make_torch_puzzle_predictor,
    parse_args,
    parse_loop_list,
)

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _write_puzzles_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    fieldnames = ["PuzzleId", "Rating", "PGN", "Solution", "FEN", "Moves"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full = {"PGN": "", "Solution": "", **row}
            writer.writerow(full)
    return path


def _sample_puzzles() -> list[PuzzleRecord]:
    return [
        # 1. White mate in 1 (1 player ply, rating 399 -> tests 0-399 band)
        PuzzleRecord(
            puzzle_id="p_white_m1",
            rating=399,
            fen="r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3",
            moves=("g8f6", "h5f7"),
        ),
        # 2. Black mate in 1 (1 player ply, Black to move, rating 700)
        PuzzleRecord(
            puzzle_id="p_black_m1",
            rating=700,
            fen="rnbqkbnr/pppp1ppp/8/4p3/6P1/8/PPPPPP1P/RNBQKBNR w KQkq - 0 2",
            moves=("f2f3", "d8h4"),
        ),
        # 3. Alternate mate in 1 (White can mate with b2b8 OR h2h8, rating 1250)
        PuzzleRecord(
            puzzle_id="p_alt_mate",
            rating=1250,
            fen="4k3/R7/8/8/8/8/1R5R/4K3 b - - 0 1",
            moves=("e8d8", "b2b8"),
        ),
        # 4. 2-player-ply puzzle (4 UCI moves, Black to move, rating 1750)
        PuzzleRecord(
            puzzle_id="p_two_ply",
            rating=1750,
            fen=chess.STARTING_FEN,
            moves=("e2e4", "e7e5", "g1f3", "b8c6"),
        ),
        # 5. 3-player-ply puzzle (6 UCI moves, Black to move, rating 2200)
        PuzzleRecord(
            puzzle_id="p_three_ply",
            rating=2200,
            fen=chess.STARTING_FEN,
            moves=("d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"),
        ),
        # 6. White knight under-promotion (rating 2600)
        PuzzleRecord(
            puzzle_id="p_white_underpromo",
            rating=2600,
            fen="4k3/4P3/8/8/8/8/8/4K3 b - - 0 1",
            moves=("e8d7", "e7e8n"),
        ),
        # 7. Black rook under-promotion (rating 2867 -> tests 2800-3199 band)
        PuzzleRecord(
            puzzle_id="p_black_underpromo",
            rating=2867,
            fen="4k3/8/8/8/8/8/4p3/4K3 w - - 0 1",
            moves=("e1d2", "e2e1r"),
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Data Loading & Atomic Download
# ---------------------------------------------------------------------------


class TestPuzzleLoadingAndDownload:
    def test_puzzle_record_validation(self) -> None:
        rec = PuzzleRecord("id1", 1500, chess.STARTING_FEN, ("e2e4", "E7E5"))
        assert rec.moves == ("e2e4", "e7e5")
        assert rec.rating == 1500

        with pytest.raises(ValueError, match="puzzle_id"):
            PuzzleRecord("", 1500, chess.STARTING_FEN, ("e2e4", "e7e5"))
        with pytest.raises(ValueError, match="Invalid FEN"):
            PuzzleRecord("id1", 1500, "", ("e2e4", "e7e5"))
        with pytest.raises(ValueError, match="even number of moves"):
            PuzzleRecord("id1", 1500, chess.STARTING_FEN, ("e2e4",))
        with pytest.raises(ValueError, match="even number of moves"):
            PuzzleRecord("id1", 1500, chess.STARTING_FEN, ("e2e4", "e7e5", "g1f3"))

    def test_load_puzzles_csv_filters_and_errors(self, tmp_path: Path) -> None:
        puzzles = _sample_puzzles()
        csv_path = _write_puzzles_csv(
            tmp_path / "puzzles.csv",
            [
                {
                    "PuzzleId": p.puzzle_id,
                    "Rating": str(p.rating),
                    "FEN": p.fen,
                    "Moves": " ".join(p.moves),
                }
                for p in puzzles
            ],
        )

        loaded = load_puzzles_csv(csv_path)
        assert len(loaded) == len(puzzles)
        assert loaded[0].puzzle_id == "p_white_m1"

        limited = load_puzzles_csv(csv_path, limit=2)
        assert len(limited) == 2

        filtered = load_puzzles_csv(csv_path, min_rating=1000, max_rating=2500)
        assert [p.puzzle_id for p in filtered] == ["p_alt_mate", "p_two_ply", "p_three_ply"]

        with pytest.raises(FileNotFoundError):
            load_puzzles_csv(tmp_path / "missing.csv")
        with pytest.raises(ValueError, match="non-negative"):
            load_puzzles_csv(csv_path, limit=-1)

        bad_cols = tmp_path / "bad_cols.csv"
        bad_cols.write_text("PuzzleId,Rating\nabc,1200\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required columns"):
            load_puzzles_csv(bad_cols)

        bad_rating = _write_puzzles_csv(
            tmp_path / "bad_rating.csv",
            [
                {
                    "PuzzleId": "x",
                    "Rating": "notint",
                    "FEN": chess.STARTING_FEN,
                    "Moves": "e2e4 e7e5",
                }
            ],
        )
        with pytest.raises(ValueError, match="Invalid Rating"):
            load_puzzles_csv(bad_rating)

        bad_fen = _write_puzzles_csv(
            tmp_path / "bad_fen.csv",
            [{"PuzzleId": "x", "Rating": "1200", "FEN": "bad/fen", "Moves": "e2e4 e7e5"}],
        )
        with pytest.raises(ValueError, match="Invalid FEN"):
            load_puzzles_csv(bad_fen)

    def test_download_deepmind_puzzles_atomic_and_validation(self, tmp_path: Path) -> None:
        csv_bytes = (
            f"PuzzleId,Rating,PGN,Solution,FEN,Moves\np1,1200,,,{chess.STARTING_FEN},e2e4 e7e5\n"
        ).encode()

        class _FakeResp(io.BytesIO):
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        dest = tmp_path / "cache" / "deepmind_puzzles.csv"
        with patch("urllib.request.urlopen", return_value=_FakeResp(csv_bytes)) as mock_open:
            out = download_deepmind_puzzles(dest, url=DEEPMIND_PUZZLES_URL)
            assert out == dest
            assert dest.is_file()
            mock_open.assert_called_once()

            # Cached second call without force skips network
            out2 = download_deepmind_puzzles(dest, force=False)
            assert out2 == dest
            mock_open.assert_called_once()

        # Invalid download (0 data rows) cleans up tmp file and raises
        bad_dest = tmp_path / "bad.csv"
        empty_csv = b"PuzzleId,Rating,FEN,Moves\n"
        with patch("urllib.request.urlopen", return_value=_FakeResp(empty_csv)):
            with pytest.raises(ValueError, match="0 data rows"):
                download_deepmind_puzzles(bad_dest)
        assert not bad_dest.exists()
        assert not bad_dest.with_name(f".{bad_dest.name}.tmp").exists()


# ---------------------------------------------------------------------------
# 2. Exact Ply-Synchronous Protocol & Rating Bands
# ---------------------------------------------------------------------------


class TestEvaluatePuzzlesBatched:
    def test_exact_multiplying_alt_mate_early_fail_and_underpromo(self) -> None:
        puzzles = _sample_puzzles()

        # Map each board's FEN (first 4 fields) -> chosen UCI move
        # Build scripted policy:
        # - p_white_m1: exact h5f7 -> SOLVED
        # - p_black_m1: exact d8h4 -> SOLVED
        # - p_alt_mate: alternate checkmate h2h8 (instead of b2b8) -> SOLVED!
        # - p_two_ply: ply1 e7e5 correct, ply3 b8c6 correct -> SOLVED (2 plies)
        # - p_three_ply: ply1 d7d5 correct, ply3 WRONG c7c6 -> FAIL early (ply 5 NEVER queried!)
        # - p_white_underpromo: exact e7e8n -> SOLVED
        # - p_black_underpromo: exact e2e1r -> SOLVED
        script: dict[str, str] = {}

        def _register_ply(rec: PuzzleRecord, target_ply: int, move_uci: str) -> None:
            b = chess.Board(rec.fen)
            for p in range(target_ply):
                b.push_uci(rec.moves[p])
            script[" ".join(b.fen().split()[:4])] = move_uci

        _register_ply(puzzles[0], 1, "h5f7")
        _register_ply(puzzles[1], 1, "d8h4")
        _register_ply(puzzles[2], 1, "h2h8")  # Alternate legal checkmate!
        _register_ply(puzzles[3], 1, "e7e5")
        _register_ply(puzzles[3], 3, "b8c6")
        _register_ply(puzzles[4], 1, "d7d5")
        _register_ply(puzzles[4], 3, "c7c6")  # Wrong non-mating move on ply 3
        _register_ply(puzzles[5], 1, "e7e8n")
        _register_ply(puzzles[6], 1, "e2e1r")

        queried_keys: list[str] = []

        def _predict_batch(boards: list[chess.Board]) -> list[chess.Move]:
            out: list[chess.Move] = []
            for b in boards:
                key = " ".join(b.fen().split()[:4])
                queried_keys.append(key)
                out.append(chess.Move.from_uci(script[key]))
            return out

        report = evaluate_puzzles_batched(
            puzzles,
            _predict_batch,
            batch_size=3,
            exclude_ids={"p_white_m1", "p_three_ply"},
            save_per_puzzle=True,
        )

        # 6 of 7 solved (only p_three_ply failed on ply 3)
        assert report["total_puzzles"] == 7
        assert report["solved_count"] == 6
        assert report["accuracy"] == pytest.approx(6 / 7, abs=1e-5)
        assert report["accuracy_pct"] == pytest.approx(100.0 * 6 / 7, abs=1e-3)
        # All 7 got ply-1 right (p_three_ply passed ply 1, failed ply 3)
        assert report["first_move_accuracy"] == pytest.approx(1.0)
        # Plies evaluated: 1 + 1 + 1 + 2 + 2 (early fail, ply 5 skipped!) + 1 + 1 = 9
        assert report["total_player_plies_evaluated"] == 9
        assert len(queried_keys) == 9
        assert report["plies_per_sec"] > 0.0

        # Check per-puzzle map
        assert report["per_puzzle_solved"]["p_alt_mate"] is True
        assert report["per_puzzle_solved"]["p_white_underpromo"] is True
        assert report["per_puzzle_solved"]["p_black_underpromo"] is True
        assert report["per_puzzle_solved"]["p_three_ply"] is False

        # Check rating band totals sum to 7 including 0-399 and 2800-3199
        bands = report["by_rating_band"]
        assert set(bands.keys()) == {f"{lo}-{hi}" for lo, hi in DEFAULT_RATING_BANDS}
        assert sum(b["total"] for b in bands.values()) == 7
        assert bands["0-399"]["solved"] == 1 and bands["0-399"]["total"] == 1
        assert bands["2000-2399"]["solved"] == 0 and bands["2000-2399"]["total"] == 1
        assert bands["2800-3199"]["solved"] == 1 and bands["2800-3199"]["total"] == 1

        # Check disjoint_subset excludes p_white_m1 (solved) & p_three_ply (failed) -> 5/5 solved!
        disjoint = report["disjoint_subset"]
        assert disjoint["total_puzzles"] == 5
        assert disjoint["excluded_count"] == 2
        assert disjoint["solved_count"] == 5
        assert disjoint["accuracy"] == pytest.approx(1.0)

    def test_ply1_early_failure_and_illegal_move_handling(self) -> None:
        # 3-player-ply puzzle; fail immediately on ply 1 -> only 1 ply queried
        p3 = _sample_puzzles()[4]
        call_count = 0

        def _wrong_move(boards: list[chess.Board]) -> list[chess.Move]:
            nonlocal call_count
            call_count += len(boards)
            return [chess.Move.from_uci("a7a6") for _ in boards]

        rep = evaluate_puzzles_batched([p3], _wrong_move, batch_size=4)
        assert rep["solved_count"] == 0
        assert rep["first_move_accuracy"] == 0.0
        assert rep["total_player_plies_evaluated"] == 1
        assert call_count == 1

        # Illegal move returned by predictor is treated cleanly as failure
        rep_illegal = evaluate_puzzles_batched(
            [p3], lambda boards: [chess.Move.from_uci("a1h8") for _ in boards]
        )
        assert rep_illegal["solved_count"] == 0

        # Invalid batch_size or mismatched predictor output length raises
        with pytest.raises(ValueError, match="batch_size"):
            evaluate_puzzles_batched([p3], _wrong_move, batch_size=0)
        with pytest.raises(ValueError, match="returned 0 moves"):
            evaluate_puzzles_batched([p3], lambda boards: [])

        # Out-of-band rating goes to "other"
        extreme = PuzzleRecord("p_hi", 3500, chess.STARTING_FEN, ("e2e4", "e7e5"))
        rep_hi = evaluate_puzzles_batched(
            [extreme], lambda boards: [chess.Move.from_uci("e7e5") for _ in boards]
        )
        assert rep_hi["by_rating_band"]["other"]["total"] == 1
        assert rep_hi["by_rating_band"]["other"]["solved"] == 1


# ---------------------------------------------------------------------------
# 3. 1D Logistic MLE Puzzle Elo Estimator
# ---------------------------------------------------------------------------


class TestEstimatePuzzleElo:
    def test_symmetry_exact_midpoint_and_strict_monotonicity(self) -> None:
        ratings = [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200]
        # Symmetric around 1500: solve <= 1400, fail >= 1600 -> exact 1500.0
        mid = estimate_puzzle_elo(ratings, [1, 1, 1, 1, 0, 0, 0, 0])
        assert mid["converged"] is True
        assert mid["regularized"] is False
        assert mid["elo"] == pytest.approx(1500.0, abs=0.1)
        assert mid["slope"] > 0.0

        # Strictly monotonic across 0/8 -> 1/8 -> ... -> 8/8 solved
        prev_elo = -1e9
        for k in range(len(ratings) + 1):
            solved = [1] * k + [0] * (len(ratings) - k)
            est = estimate_puzzle_elo(ratings, solved)
            assert est["elo"] > prev_elo, f"Non-monotonic at k={k}: {est['elo']} <= {prev_elo}"
            assert est["solved_count"] == k
            assert est["regularized"] is (k == 0 or k == len(ratings))
            prev_elo = est["elo"]

    def test_empty_and_invalid_inputs(self) -> None:
        empty = estimate_puzzle_elo([], [])
        assert empty["elo"] is None
        assert empty["slope"] is None
        assert empty["n_puzzles"] == 0

        with pytest.raises(ValueError, match="equal length"):
            estimate_puzzle_elo([1000, 1200], [1])
        with pytest.raises(ValueError, match="positive"):
            estimate_puzzle_elo([1000], [1], elo_slope=-0.01)
        with pytest.raises(ValueError, match="finite"):
            estimate_puzzle_elo([float("nan")], [1])
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            estimate_puzzle_elo([1000], [2])


# ---------------------------------------------------------------------------
# 4. Canonical 34-Byte ChessPos64 Key & Overlap Auditor
# ---------------------------------------------------------------------------


class TestChessPos64OverlapAudit:
    def test_34_byte_key_matches_chesspos64_record_including_ep_and_meta_mask(self) -> None:
        # Case 1: Double pawn push with NO legal en passant -> ep_square normalized to 255
        b_no_ep = chess.Board()
        b_no_ep.push_uci("e2e4")
        assert b_no_ep.ep_square == chess.E3
        assert not b_no_ep.has_legal_en_passant()
        rec_no_ep = encode_position_to_chesspos64(
            b_no_ep.fen(), "e7e5", repetition=2, soft_top2=("c7c5",), soft_probs=(200, 55, 0)
        )
        raw_key = bytearray(rec_no_ep.tobytes()[:CHESSPOS64_KEY_BYTES])
        raw_key[32] &= 0x1F
        assert encode_board_chesspos64_key(b_no_ep) == bytes(raw_key)

        # Case 2: Double pawn push WITH legal en passant (White to move & Black to move)
        b_ep_w = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
        assert b_ep_w.has_legal_en_passant()
        rec_ep_w = encode_position_to_chesspos64(b_ep_w.fen(), "e5d6")
        assert encode_board_chesspos64_key(b_ep_w) == rec_ep_w.tobytes()[:CHESSPOS64_KEY_BYTES]

        b_ep_b = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
        assert b_ep_b.has_legal_en_passant()
        rec_ep_b = encode_position_to_chesspos64(b_ep_b.fen(), "d4e3")
        assert encode_board_chesspos64_key(b_ep_b) == rec_ep_b.tobytes()[:CHESSPOS64_KEY_BYTES]

    def test_build_keys_and_audit_synthetic_shard_overlap(self, tmp_path: Path) -> None:
        puzzles = _sample_puzzles()[:5]
        keys_player = build_puzzle_position_keys(puzzles, player_plies_only=True)
        keys_all = build_puzzle_position_keys(puzzles, player_plies_only=False)
        assert len(keys_all) >= len(keys_player) > 0

        # Build a 10-record ChessPos64 shard containing:
        # - 2 overlapping puzzle player-turn positions (puzzles[0] ply 1 and puzzles[3] ply 3)
        #   with non-zero repetition / soft bits to test bit-mask invariance!
        # - 8 disjoint positions from unrelated openings
        records: list[np.ndarray] = []

        # Overlap 1: puzzles[0] after Moves[0] ("g8f6"), White to play "h5f7"
        b0 = chess.Board(puzzles[0].fen)
        b0.push_uci(puzzles[0].moves[0])
        records.append(
            encode_position_to_chesspos64(
                b0.fen(), "h5f7", repetition=1, soft_top2=("h5e5",), soft_probs=(200, 55, 0)
            )
        )

        # Overlap 2: puzzles[3] at ply 3 (after e2e4 e7e5 g1f3), Black to play "b8c6"
        b3 = chess.Board(puzzles[3].fen)
        for mv in puzzles[3].moves[:3]:
            b3.push_uci(mv)
        records.append(encode_position_to_chesspos64(b3.fen(), "b8c6"))

        # 8 disjoint positions
        disjoint_lines = [
            ("c2c4", "e7e5"),
            ("g1f3", "d7d5"),
            ("b2b3", "e7e5"),
            ("g2g3", "d7d5"),
            ("f2f4", "d7d5"),
            ("b1c3", "d7d5"),
            ("e2e3", "e7e5"),
            ("a2a3", "e7e5"),
        ]
        for setup_mv, reply_mv in disjoint_lines:
            bd = chess.Board()
            bd.push_uci(setup_mv)
            records.append(encode_position_to_chesspos64(bd.fen(), reply_mv))

        shard_arr = np.concatenate(records)
        assert shard_arr.dtype == CHESSPOS64_DTYPE
        assert shard_arr.nbytes == 10 * CHESSPOS64_SIZE

        shard_path = tmp_path / "shard_000.bin"
        shard_path.write_bytes(shard_arr.tobytes())
        # Also write a val_shard.bin to verify discover_chesspos64_shards excludes it
        (tmp_path / "val_shard.bin").write_bytes(b"")

        discovered = discover_chesspos64_shards(tmp_path)
        assert discovered == [shard_path]
        assert discover_chesspos64_shards(shard_path) == [shard_path]

        audit = audit_chesspos64_puzzle_overlap(puzzles, discovered, chunk_records=3)
        assert audit["total_puzzles"] == 5
        assert audit["overlapping_puzzle_count"] == 2
        assert audit["overlapping_puzzle_ids"] == ["p_two_ply", "p_white_m1"]
        assert audit["overlap_pct"] == pytest.approx(40.0)
        assert audit["total_shard_positions_scanned"] == 10
        assert audit["shards_scanned"] == 1

        # Edge cases: empty puzzles, bad chunk_records, corrupted shard size, missing shard
        empty_audit = audit_chesspos64_puzzle_overlap([], discovered)
        assert empty_audit["overlapping_puzzle_count"] == 0
        with pytest.raises(ValueError, match="chunk_records"):
            audit_chesspos64_puzzle_overlap(puzzles, discovered, chunk_records=0)
        with pytest.raises(FileNotFoundError):
            audit_chesspos64_puzzle_overlap(puzzles, [tmp_path / "nope.bin"])
        corrupt = tmp_path / "corrupt.bin"
        corrupt.write_bytes(b"\x00" * 17)
        with pytest.raises(ValueError, match="not a multiple"):
            audit_chesspos64_puzzle_overlap(puzzles, [corrupt])

    def test_audit_detects_pseudo_legal_ep_in_both_raw_and_legal_ep_shards(
        self, tmp_path: Path
    ) -> None:
        # Opponent setup move e2e4 creates pseudo-legal ep_square=e3 (not legal en passant)
        ep_puzzle = PuzzleRecord(
            puzzle_id="p_pseudo_ep",
            rating=1500,
            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            moves=("e2e4", "e7e5"),
        )
        board = chess.Board(ep_puzzle.fen)
        board.push_uci("e2e4")
        assert board.ep_square == chess.E3
        assert not board.has_legal_en_passant()

        # Verify build_puzzle_position_keys emits BOTH raw-EP and legal-EP keys
        keys = build_puzzle_position_keys([ep_puzzle], player_plies_only=True)
        raw_key = encode_board_chesspos64_key(board, legal_ep_only=False)
        legal_key = encode_board_chesspos64_key(board, legal_ep_only=True)
        assert raw_key != legal_key
        assert raw_key in keys and legal_key in keys

        # Shard 1: packed with raw pseudo-legal EP (matches pack_lichess_shards.py)
        rec_raw_ep = encode_position_to_chesspos64(board.fen(en_passant="fen"), "e7e5")
        assert int(rec_raw_ep["ep_square"][0]) == (chess.E3 ^ 56)
        raw_shard = tmp_path / "raw_ep_shard.bin"
        raw_shard.write_bytes(rec_raw_ep.tobytes())

        # Shard 2: packed with legal-only EP (normalized to 255)
        rec_legal_ep = encode_position_to_chesspos64(board.fen(en_passant="legal"), "e7e5")
        assert int(rec_legal_ep["ep_square"][0]) == 255
        legal_shard = tmp_path / "legal_ep_shard.bin"
        legal_shard.write_bytes(rec_legal_ep.tobytes())

        audit_raw = audit_chesspos64_puzzle_overlap([ep_puzzle], [raw_shard])
        audit_legal = audit_chesspos64_puzzle_overlap([ep_puzzle], [legal_shard])
        assert audit_raw["overlapping_puzzle_count"] == 1
        assert audit_raw["overlapping_puzzle_ids"] == ["p_pseudo_ep"]
        assert audit_legal["overlapping_puzzle_count"] == 1
        assert audit_legal["overlapping_puzzle_ids"] == ["p_pseudo_ep"]


# ---------------------------------------------------------------------------
# 5. Torch & MCTS Predictors, AMP Parity Check, and CLI Smoke Run
# ---------------------------------------------------------------------------


class TestPredictorsAndCLI:
    def test_torch_predictor_dense_and_looped_and_mcts_predictor(self) -> None:
        torch.manual_seed(0)
        puzzles = _sample_puzzles()

        dense_model = ChessTransformer(PRESETS["tiny_test"]).eval()
        dense_pred = make_torch_puzzle_predictor(
            dense_model, device="cpu", batch_size=2, amp_dtype="none"
        )
        assert dense_pred([]) == []
        boards = [chess.Board(p.fen) for p in puzzles[:3]]
        for b, p in zip(boards, puzzles[:3], strict=True):
            b.push_uci(p.moves[0])
        moves = dense_pred(boards)
        assert len(moves) == 3
        for b, mv in zip(boards, moves, strict=True):
            assert mv in b.legal_moves

        # Looped model across R=1, 2, 4
        loop_model = LoopChessTransformer(PRESETS["loop_tiny_test"]).eval()
        rep_loop = evaluate_model_on_puzzles(
            loop_model,
            puzzles[:4],
            device="cpu",
            loops=[1, 2, 4],
            batch_size=2,
            amp_dtype="fp16",
            fp16_parity_check=True,
        )
        assert rep_loop["is_looped"] is True
        assert rep_loop["evaluated_loops"] == [1, 2, 4]
        assert set(rep_loop["results_by_loop"].keys()) == {"1", "2", "4"}
        assert rep_loop["fp16_parity"] is not None
        assert rep_loop["fp16_parity"]["positions_checked"] == 4
        assert rep_loop["fp16_parity"]["passed"] is True
        assert rep_loop["fp16_parity"]["top1_agreement"] == 1.0

        # Invalid amp_dtype / batch_size errors
        with pytest.raises(ValueError, match="Invalid amp_dtype"):
            make_torch_puzzle_predictor(dense_model, amp_dtype="fp8")
        with pytest.raises(ValueError, match="batch_size"):
            make_torch_puzzle_predictor(dense_model, batch_size=0)

        # MCTS predictor solves White & Black mate-in-1 puzzles via UniformHeuristicBackend
        mcts = BatchedMCTSEngine(
            UniformHeuristicBackend(),
            MCTSConfig(nodes=32, search_mode="gumbel", batch_size=4, gumbel_noise=False, seed=0),
        )
        mcts_pred = make_mcts_puzzle_predictor(mcts)
        mate_rep = evaluate_puzzles_batched(puzzles[:2], mcts_pred, batch_size=2)
        assert mate_rep["solved_count"] == 2
        assert mate_rep["accuracy"] == 1.0

        # evaluate_model_on_puzzles with mcts_nodes > 1
        rep_mcts = evaluate_model_on_puzzles(
            dense_model,
            puzzles[:2],
            device="cpu",
            mcts_nodes=4,
            mcts_batch_size=2,
            mcts_gumbel_m=4,
        )
        assert rep_mcts["mcts_nodes"] == 4
        assert rep_mcts["evaluated_loops"] == [1]

        # check_amp_parity on empty puzzle list
        empty_parity = check_amp_parity(dense_model, [], device="cpu")
        assert empty_parity["positions_checked"] == 0
        assert empty_parity["passed"] is True

    def test_parse_loop_list_and_cli_smoke(self, tmp_path: Path) -> None:
        assert parse_loop_list("1, 2, 4, 2, 8") == [1, 2, 4, 8]
        with pytest.raises(ValueError, match="positive"):
            parse_loop_list("0,2")
        with pytest.raises(ValueError, match="at least one"):
            parse_loop_list(" , ")

        # Save tiny looped checkpoint + tmp CSV + synthetic shard
        torch.manual_seed(7)
        loop_model = LoopChessTransformer(PRESETS["loop_tiny_test"]).eval()
        ckpt = tmp_path / "loop_tiny.safetensors"
        save_file({k: v.contiguous() for k, v in loop_model.state_dict().items()}, str(ckpt))

        puzzles = _sample_puzzles()[:3]
        csv_path = _write_puzzles_csv(
            tmp_path / "puzzles.csv",
            [
                {
                    "PuzzleId": p.puzzle_id,
                    "Rating": str(p.rating),
                    "FEN": p.fen,
                    "Moves": " ".join(p.moves),
                }
                for p in puzzles
            ],
        )

        # Synthetic shard overlapping puzzles[0]
        b0 = chess.Board(puzzles[0].fen)
        b0.push_uci(puzzles[0].moves[0])
        shard_dir = tmp_path / "shards"
        shard_dir.mkdir()
        (shard_dir / "shard_000.bin").write_bytes(
            encode_position_to_chesspos64(b0.fen(), "h5f7").tobytes()
        )

        out_json = tmp_path / "puzzle_report.json"
        argv = [
            "--checkpoint",
            str(ckpt),
            "--preset",
            "loop_tiny_test",
            "--looped",
            "--loops",
            "1,2",
            "--puzzles-csv",
            str(csv_path),
            "--limit",
            "3",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--amp-dtype",
            "none",
            "--overlap-shards-dir",
            str(shard_dir),
            "--fp16-parity-check",
            "--save-per-puzzle",
            "--output",
            str(out_json),
        ]
        parsed = parse_args(argv)
        assert parsed.preset == "loop_tiny_test"
        assert parsed.fp16_parity_check is True

        report = main(argv)
        assert out_json.is_file()
        disk_report = json.loads(out_json.read_text(encoding="utf-8"))
        assert disk_report["total_puzzles"] == 3
        assert disk_report["evaluated_loops"] == [1, 2]
        assert disk_report["overlap_audit"]["overlapping_puzzle_count"] == 1
        assert disk_report["results_by_loop"]["1"]["disjoint_subset"]["total_puzzles"] == 2
        assert "per_puzzle_solved" in disk_report["results_by_loop"]["2"]
        assert disk_report["fp16_parity"]["passed"] is True
        assert report["param_count"] > 0
