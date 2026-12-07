"""Comprehensive CPU tests for ChessPos64 data pipeline, PyTorch training loop, and self-play RL.

Covers:
- ``chessfm.chess_transformer.data`` (ChessPos64 dtype, encode/decode, Gate D2 atomic shards,
  R2RangeRingBuffer zero-disk streaming, ChessPos64Dataset & unpack_records_batch)
- ``chessfm.chess_transformer.train`` (TrainConfig, WSDSchedule, Gate K3 bit-exact checkpoints,
  train_step, run_training on Dense & Looped models, CLI)
- ``chessfm.chess_transformer.selfplay_rl`` (adaptive temperature, forward KL, EMA advantage,
  soft checkpoint entropy guard, EMA weight updates, selfplay_rl_step)
"""

from __future__ import annotations

import builtins
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch

from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    CHESSPOS64_SIZE,
    UNLABELED_MLH,
    VOCAB_SIZE,
    ChessPos64Dataset,
    R2RangeRingBuffer,
    _unpack_to_planes_tensor,
    decode_chesspos64_record,
    encode_position_to_chesspos64,
    unpack_records_batch,
    validate_shard,
    write_shard_atomic,
)
from chessfm.chess_transformer.heads import ChessMultiTaskLoss
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, legal_move_mask
from chessfm.chess_transformer.selfplay_rl import (
    SelfPlayRLConfig,
    _expected_value_from_outputs,
    compute_adaptive_temperature,
    compute_ema_advantage,
    compute_forward_kl_loss,
    selfplay_rl_step,
    update_ema_weights,
    validate_soft_checkpoint_entropy,
)
from chessfm.chess_transformer.train import (
    TrainConfig,
    WSDSchedule,
    _maybe_apply_qk_clip,
    _unpack_loss_output,
    load_checkpoint,
    run_training,
    save_checkpoint,
    seed_everything,
    train_step,
)
from chessfm.chess_transformer.train import (
    main as train_main,
)
from chessfm.chess_transformer.train import (
    parse_args as train_parse_args,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

START_FEN = chess.STARTING_FEN
BLACK_EP_FEN = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b Kq e3 5 2"
MIDDLEGAME_WHITE_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 6 5"
ENDGAME_BLACK_FEN = "8/5pk1/6p1/8/3K4/8/5P2/8 b - - 12 40"


def _make_sample_records(count: int = 8) -> np.ndarray:
    """Build ``count`` valid, diverse ChessPos64 records."""
    templates = [
        (START_FEN, "e2e4", 35, (0.50, 0.35, 0.15), 40, ("e2e4", "e7e5")),
        (BLACK_EP_FEN, "g8f6", 20, (0.40, 0.40, 0.20), UNLABELED_MLH, ("g8f6",)),
        (MIDDLEGAME_WHITE_FEN, "d2d3", 15, (0.45, 0.40, 0.15), 55, ("d2d3", "d7d6")),
        (ENDGAME_BLACK_FEN, "g7f6", -10, (0.20, 0.60, 0.20), 22, ()),
    ]
    rows = []
    for i in range(count):
        fen, move, cp, wdl, mlh, pv = templates[i % len(templates)]
        rec = encode_position_to_chesspos64(
            fen=fen,
            target_move_uci=move,
            cp_eval=cp + i,
            wdl=wdl,
            mlh_plies=mlh,
            pv_moves=pv,
            depth=18 + (i % 6),
            source_id=i % 4,
            soft_top2=(move,),
            soft_probs=(200, 55, 0),
        )
        rows.append(rec[0])
    return np.array(rows, dtype=CHESSPOS64_DTYPE)


# ===========================================================================
# 1. data.py — CHESSPOS64_DTYPE & Encode/Decode
# ===========================================================================


class TestChessPos64LayoutAndCodec:
    def test_dtype_itemsize_and_exact_field_offsets(self) -> None:
        assert CHESSPOS64_DTYPE.itemsize == CHESSPOS64_SIZE == 64
        expected_offsets = {
            "board_nibbles": 0,
            "meta_flags": 32,
            "ep_square": 33,
            "rule50": 34,
            "mlh_plies": 35,
            "target_move": 36,
            "pv_moves": 38,
            "wdl_wd": 46,
            "cp_eval": 50,
            "depth_and_src": 52,
            "soft_top2_moves": 54,
            "soft_probs_u8": 58,
            "game_hash_3b": 61,
        }
        actual_offsets = {name: CHESSPOS64_DTYPE.fields[name][1] for name in expected_offsets}
        assert actual_offsets == expected_offsets
        assert set(CHESSPOS64_DTYPE.names or ()) == set(expected_offsets)

    def test_encode_decode_white_to_move_round_trip(self) -> None:
        rec = encode_position_to_chesspos64(
            fen=START_FEN,
            target_move_uci="e2e4",
            cp_eval=35,
            wdl=(0.55, 0.30, 0.15),
            mlh_plies=42,
            pv_moves=("e2e4", "e7e5", "g1f3"),
            depth=24,
            source_id=3,
            soft_top2=("e2e4", "d2d4"),
            soft_probs=(180, 75, 0),
            repetition=1,
            cp_from_white=True,
        )
        assert rec.dtype == CHESSPOS64_DTYPE
        assert rec.shape == (1,)

        decoded = decode_chesspos64_record(rec)
        # Also verify scalar np.void input produces identical result
        decoded_scalar = decode_chesspos64_record(rec[0])
        assert decoded_scalar["target_move"] == decoded["target_move"]

        squares = decoded["board_squares"]
        assert squares.shape == (64,)
        assert squares[chess.E1] == 6  # own King
        assert squares[chess.E8] == 12  # opp King
        assert squares[chess.E2] == 1  # own Pawn
        assert squares[chess.E7] == 7  # opp Pawn
        assert decoded["castling_rights"] == (True, True, True, True)
        assert decoded["orig_side_to_move"] == 0
        assert decoded["repetition"] == 1
        assert decoded["has_soft_labels"] is True
        assert decoded["ep_square"] is None
        assert decoded["rule50"] == 0
        assert decoded["mlh_plies"] == 42
        assert decoded["target_move_uci"] == "e2e4"
        assert decoded["pv_moves_uci"] == ["e2e4", "e7e5", "g1f3"]
        assert pytest.approx(sum(decoded["wdl"]), abs=1e-5) == 1.0
        assert pytest.approx(decoded["wdl"][0], abs=1e-3) == 0.55
        assert pytest.approx(decoded["wdl"][1], abs=1e-3) == 0.30
        assert decoded["cp_eval"] == 35
        assert decoded["depth"] == 24
        assert decoded["source_id"] == 3
        assert len(decoded["soft_top2_moves"]) == 2
        assert decoded["soft_probs_u8"] == (180, 75, 0)
        assert len(decoded["game_hash_hex"]) == 6

    def test_encode_decode_black_to_move_vertical_flip_and_cp_negation(self) -> None:
        rec = encode_position_to_chesspos64(
            fen=BLACK_EP_FEN,
            target_move_uci="g8f6",
            cp_eval=120,
            wdl=(0.25, 0.50, 0.25),
            mlh_plies=UNLABELED_MLH,
            pv_moves=("g8f6", "b1c3"),
            cp_from_white=True,
        )
        decoded = decode_chesspos64_record(rec)
        squares = decoded["board_squares"]
        # Black king on e8 flips vertically to e1 as own king (code 6)
        assert squares[chess.E1] == 6
        # White king on e1 flips vertically to e8 as opp king (code 12)
        assert squares[chess.E8] == 12
        # Castling in FEN is "Kq": Black has Q only -> own=(False, True), White has K only -> opp=(True, False)
        assert decoded["castling_rights"] == (False, True, True, False)
        assert decoded["orig_side_to_move"] == 1
        # EP square e3 (sq 20) flips vertically to e6 (sq 20 ^ 56 = 44)
        assert decoded["ep_square"] == chess.E6
        assert decoded["rule50"] == 5
        assert decoded["mlh_plies"] is None
        # g8f6 flips vertically to g1f3; b1c3 flips to b8c6
        assert decoded["target_move_uci"] == "g1f3"
        assert decoded["pv_moves_uci"] == ["g1f3", "b8c6"]
        # cp_eval negated from White POV (+120) to Black STM POV (-120)
        assert decoded["cp_eval"] == -120

    def test_encode_black_cp_from_white_false_preserves_sign(self) -> None:
        rec = encode_position_to_chesspos64(
            fen=BLACK_EP_FEN,
            target_move_uci="g8f6",
            cp_eval=120,
            cp_from_white=False,
            mlh_plies=-5,
            soft_probs=(255, 0, 0),
        )
        decoded = decode_chesspos64_record(rec)
        assert decoded["cp_eval"] == 120
        assert decoded["mlh_plies"] is None
        assert decoded["soft_probs_u8"] == (255, 0, 0)
        assert decoded["has_soft_labels"] is False

    def test_encode_invalid_inputs_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="Illegal target_move_uci"):
            encode_position_to_chesspos64(START_FEN, "e2e5")

        with pytest.raises(ValueError, match="Unknown UCI move"):
            encode_position_to_chesspos64(START_FEN, "e2e4", pv_moves=("a1b4",))

        with pytest.raises(ValueError, match="WDL probabilities"):
            encode_position_to_chesspos64(START_FEN, "e2e4", wdl=(0.0, 0.0, 0.0))


# ===========================================================================
# 2. data.py — Gate D2 Atomic Shard Write & Validation
# ===========================================================================


class TestGateD2ShardValidation:
    def test_write_shard_atomic_and_validate_valid_shard(self, tmp_path: Path) -> None:
        records = _make_sample_records(6)
        shard_path = tmp_path / "shard_000.bin"
        manifest = write_shard_atomic(records, shard_path)

        assert shard_path.exists()
        assert not Path(f"{shard_path}.tmp").exists()
        manifest_path = Path(f"{shard_path}.manifest.json")
        assert manifest_path.exists()

        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert loaded_manifest == manifest
        assert manifest["format"] == "ChessPos64"
        assert manifest["num_records"] == 6
        assert manifest["byte_size"] == 6 * 64

        report = validate_shard(shard_path)
        assert report["valid"] is True
        assert report["errors"] == []
        assert report["sha256"] == manifest["sha256"]
        assert report["num_records"] == 6
        assert report["zero_boards"] == 0
        assert report["invalid_king_boards"] == 0
        assert report["rank18_pawn_boards"] == 0
        assert report["invalid_target_moves"] == 0
        assert report["invalid_pv_moves"] == 0
        assert report["invalid_wdl"] == 0

    def test_write_shard_atomic_rejects_empty_or_non_1d(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="non-empty 1D"):
            write_shard_atomic(np.zeros(0, dtype=CHESSPOS64_DTYPE), tmp_path / "empty.bin")

    def test_validate_shard_file_level_errors(self, tmp_path: Path) -> None:
        missing = validate_shard(tmp_path / "does_not_exist.bin")
        assert missing["valid"] is False
        assert "does not exist" in missing["errors"][0]

        empty_path = tmp_path / "empty.bin"
        empty_path.write_bytes(b"")
        empty_rep = validate_shard(empty_path)
        assert empty_rep["valid"] is False
        assert "empty" in empty_rep["errors"][0]

        bad_len_path = tmp_path / "bad_len.bin"
        bad_len_path.write_bytes(b"\x00" * 65)
        bad_len_rep = validate_shard(bad_len_path)
        assert bad_len_rep["valid"] is False
        assert "multiple of 64" in bad_len_rep["errors"][0]

    @pytest.mark.parametrize(
        ("corruption_kind", "expected_field"),
        [
            ("zero_board", "zero_boards"),
            ("missing_king", "invalid_king_boards"),
            ("rank1_pawn", "rank18_pawn_boards"),
            ("rank8_pawn", "rank18_pawn_boards"),
            ("bad_target_move", "invalid_target_moves"),
            ("bad_pv_move", "invalid_pv_moves"),
            ("bad_wdl_sum", "invalid_wdl"),
        ],
    )
    def test_validate_and_write_atomic_reject_corruptions(
        self,
        tmp_path: Path,
        corruption_kind: str,
        expected_field: str,
    ) -> None:
        records = _make_sample_records(3)
        if corruption_kind == "zero_board":
            records["board_nibbles"][0] = 0
        elif corruption_kind == "missing_king":
            # Clear own king on e1 (square 4 -> byte 2 low nibble)
            records["board_nibbles"][0, 2] &= 0xF0
        elif corruption_kind == "rank1_pawn":
            # Place own pawn (code 1) on a1 (square 0 -> byte 0 low nibble)
            records["board_nibbles"][0, 0] = (records["board_nibbles"][0, 0] & 0xF0) | 1
        elif corruption_kind == "rank8_pawn":
            # Place opp pawn (code 7) on h8 (square 63 -> byte 31 high nibble)
            records["board_nibbles"][0, 31] = (records["board_nibbles"][0, 31] & 0x0F) | (7 << 4)
        elif corruption_kind == "bad_target_move":
            records["target_move"][0] = VOCAB_SIZE
        elif corruption_kind == "bad_pv_move":
            records["pv_moves"][0, 0] = VOCAB_SIZE + 5
        elif corruption_kind == "bad_wdl_sum":
            records["wdl_wd"][0] = (40000, 30000)

        raw_path = tmp_path / f"corrupt_{corruption_kind}.bin"
        raw_path.write_bytes(records.tobytes())
        report = validate_shard(raw_path)
        assert report["valid"] is False
        assert report[expected_field] >= 1

        atomic_target = tmp_path / f"atomic_{corruption_kind}.bin"
        with pytest.raises(ValueError, match="Gate D2 shard validation failed"):
            write_shard_atomic(records, atomic_target)
        assert not atomic_target.exists()
        assert not Path(f"{atomic_target}.tmp").exists()


# ===========================================================================
# 3. data.py — R2RangeRingBuffer
# ===========================================================================


class TestR2RangeRingBuffer:
    def test_init_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="non-empty and equal length"):
            R2RangeRingBuffer([], [])
        with pytest.raises(ValueError, match="non-empty and equal length"):
            R2RangeRingBuffer(["u1"], [64, 128])
        with pytest.raises(ValueError, match="buffer_records"):
            R2RangeRingBuffer(["u1"], [64], buffer_records=0)
        with pytest.raises(ValueError, match="block_bytes"):
            R2RangeRingBuffer(["u1"], [64], block_bytes=65)
        with pytest.raises(ValueError, match="Each shard size"):
            R2RangeRingBuffer(["u1"], [65], block_bytes=64)

    def test_streaming_wrap_around_block_shuffling_and_zero_disk(self) -> None:
        shard_a = _make_sample_records(6).tobytes()
        shard_b = _make_sample_records(6).tobytes()
        blobs = {"r2://bucket/shard_a.bin": shard_a, "r2://bucket/shard_b.bin": shard_b}
        fetch_calls: list[tuple[str, int, int]] = []

        def mock_fetcher(url: str, start: int, end: int) -> bytes:
            fetch_calls.append((url, start, end))
            return blobs[url][start : end + 1]

        ring = R2RangeRingBuffer(
            shard_urls=list(blobs.keys()),
            shard_sizes=[len(shard_a), len(shard_b)],
            buffer_records=5,  # intentionally smaller than total 12 records to force wrap-around
            block_bytes=2 * CHESSPOS64_SIZE,
            range_fetcher=mock_fetcher,
            seed=123,
        )
        assert ring.capacity_bytes == 5 * 64
        assert ring.disk_bytes_written == 0
        assert ring.records_loaded == 0

        # Lazy prefill via sample_batch
        first_batch = ring.sample_batch(batch_size=3, refresh_blocks=1)
        assert first_batch.shape == (3,)
        assert first_batch.dtype == CHESSPOS64_DTYPE
        assert ring.records_loaded == 4
        assert ring.disk_bytes_written == 0

        # Force wrap-around & full block-order reshuffle (>6 blocks across 2 shards)
        for _ in range(8):
            ring.fill_next_block()
        assert ring.records_loaded == 5  # bounded at buffer_records
        assert ring.bytes_fetched == len(fetch_calls) * 2 * 64
        assert ring.disk_bytes_written == 0
        assert len({url for url, _, _ in fetch_calls}) == 2

        # iter_batches with refresh_every
        batches = list(ring.iter_batches(batch_size=4, num_batches=5, refresh_every=2))
        assert len(batches) == 5
        assert all(b.shape == (4,) and b.dtype == CHESSPOS64_DTYPE for b in batches)

    def test_ring_buffer_error_paths(self) -> None:
        shard = _make_sample_records(2).tobytes()

        def short_fetcher(url: str, start: int, end: int) -> bytes:
            return shard[:10]

        ring = R2RangeRingBuffer(
            shard_urls=["r2://bucket/s.bin"],
            shard_sizes=[len(shard)],
            buffer_records=4,
            block_bytes=64,
            range_fetcher=short_fetcher,
        )
        with pytest.raises(OSError, match="returned 10 bytes"):
            ring.fill_next_block()
        with pytest.raises(ValueError, match="batch_size"):
            ring.sample_batch(0)


# ===========================================================================
# 4. data.py — ChessPos64Dataset & Integration with Model + Loss
# ===========================================================================


class TestDatasetAndModelIntegration:
    def test_dataset_multi_shard_indexing_and_errors(self, tmp_path: Path) -> None:
        p1 = tmp_path / "s1.bin"
        p2 = tmp_path / "s2.bin"
        write_shard_atomic(_make_sample_records(3), p1)
        write_shard_atomic(_make_sample_records(4), p2)

        with pytest.raises(ValueError, match="At least one shard"):
            ChessPos64Dataset([])

        single_ds = ChessPos64Dataset(p1)
        assert len(single_ds) == 3

        ds = ChessPos64Dataset([p1, p2])
        assert len(ds) == 7
        x0, t0 = ds[0]
        x_last, t_last = ds[-1]
        assert x0.shape == (64, 112)
        assert x_last.shape == (64, 112)
        assert t0["wdl_targets"].shape == (3,)
        assert t_last["pv_moves"].shape == (4,)

        with pytest.raises(IndexError):
            _ = ds[7]
        with pytest.raises(IndexError):
            _ = ds[-8]

    def test_unpack_fallback_matches_board_encoding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        records = _make_sample_records(4)
        nibbles = torch.from_numpy(records["board_nibbles"].copy())
        meta = torch.from_numpy(records["meta_flags"].copy())
        ep = torch.from_numpy(records["ep_square"].copy())
        rule50 = torch.from_numpy(records["rule50"].copy())

        expected = _unpack_to_planes_tensor(nibbles, meta, ep, rule50)

        real_import = builtins.__import__

        def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "chessfm.chess_transformer.board_encoding":
                raise ImportError("forced fallback")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", blocked_import)
        fallback = _unpack_to_planes_tensor(nibbles, meta, ep, rule50)
        assert torch.allclose(fallback, expected, atol=0.0)

    def test_unpack_records_batch_integrates_with_transformer_and_loss(self) -> None:
        records = _make_sample_records(4)
        x_planes, targets = unpack_records_batch(records)
        assert x_planes.shape == (4, 64, 112)
        expected_keys = {
            "target_move",
            "wdl_targets",
            "win_prob_01",
            "cp_eval",
            "mlh_plies",
            "mlh_mask",
            "pv_moves",
            "has_soft_labels",
            "soft_top2_moves",
            "soft_probs",
        }
        assert expected_keys.issubset(targets.keys())
        assert bool(targets["mlh_mask"][1].item()) is False  # UNLABELED_MLH
        assert bool(targets["mlh_mask"][0].item()) is True

        cfg = get_config("tiny_test")
        model = ChessTransformer(cfg)
        loss_fn = ChessMultiTaskLoss(cfg)
        outputs = model(x_planes)
        loss_out = loss_fn(outputs, targets)
        assert isinstance(loss_out, dict) and "loss" in loss_out
        loss = loss_out["loss"]
        assert torch.isfinite(loss)
        loss.backward()


# ===========================================================================
# 5. train.py — TrainConfig, WSDSchedule, Checkpoints, train_step, run_training
# ===========================================================================


class TestTrainModule:
    def test_train_config_validation(self) -> None:
        with pytest.raises(ValueError, match="precision"):
            TrainConfig(precision="fp16")
        with pytest.raises(ValueError, match="batch_size"):
            TrainConfig(batch_size=0)
        with pytest.raises(ValueError, match="total_steps"):
            TrainConfig(total_steps=0)
        with pytest.raises(ValueError, match="warmup_steps"):
            TrainConfig(warmup_steps=-1)
        with pytest.raises(ValueError, match="min_lr_ratio"):
            TrainConfig(min_lr_ratio=1.5)

    def test_wsd_schedule_phases_and_validation(self) -> None:
        sched = WSDSchedule(total_steps=100, warmup_steps=10, cooldown_steps=20, min_lr_ratio=0.1)
        # Warmup: linear ramp from 1/10 to 1.0
        assert pytest.approx(sched(-5)) == 0.1
        assert pytest.approx(sched(0)) == 0.1
        assert pytest.approx(sched(4)) == 0.5
        assert pytest.approx(sched(9)) == 1.0
        # Stable plateau: steps 10..79
        assert sched(10) == 1.0
        assert sched(50) == 1.0
        assert sched(79) == 1.0
        # Cooldown: steps 80..99 cosine from 1.0 to 0.1
        assert pytest.approx(sched(80)) == 1.0
        assert pytest.approx(sched(90)) == 0.55  # midpoint of cosine [1.0, 0.1]
        assert sched(99) < 0.12
        assert sched(100) == 0.1
        assert pytest.approx(sched.get_lr(90, 0.02)) == 0.02 * 0.55

        # No cooldown -> always 1.0 after warmup
        flat_sched = WSDSchedule(total_steps=10, warmup_steps=0, cooldown_steps=0)
        assert flat_sched(0) == 1.0
        assert flat_sched(9) == 1.0

        with pytest.raises(ValueError, match="total_steps"):
            WSDSchedule(total_steps=0)
        with pytest.raises(ValueError, match="warmup_steps"):
            WSDSchedule(total_steps=10, warmup_steps=-1)
        with pytest.raises(ValueError, match="min_lr_ratio"):
            WSDSchedule(total_steps=10, min_lr_ratio=-0.1)

    def test_gate_k3_checkpoint_save_load_bit_exact_round_trip(self, tmp_path: Path) -> None:
        seed_everything(77)
        cfg = get_config("tiny_test")
        model = ChessTransformer(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        train_cfg = TrainConfig(model_preset="tiny_test", precision="fp32", total_steps=5)

        # Take one step so optimizer state is populated
        x_planes, targets = unpack_records_batch(_make_sample_records(2))
        train_step(model, (x_planes, targets), ChessMultiTaskLoss(cfg), opt, precision="fp32")

        ckpt_path = tmp_path / "gate_k3.pt"
        save_checkpoint(
            ckpt_path,
            model=model,
            optimizer=opt,
            step=1,
            config=train_cfg,
            data_cursor={"shard": 0, "offset": 128},
            metrics={"loss": 3.14},
        )
        assert ckpt_path.exists()
        assert not Path(f"{ckpt_path}.tmp").exists()

        # Sample RNG right after save
        ref_py = random.random()
        ref_np = float(np.random.rand())
        ref_th = torch.rand(4)
        orig_state = {k: v.clone() for k, v in model.state_dict().items()}

        # Mutate weights & advance RNG
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        _ = random.random(), np.random.rand(), torch.rand(4)

        meta = load_checkpoint(ckpt_path, model=model, optimizer=opt, restore_rng=True)
        assert meta["step"] == 1
        assert meta["config"]["model_preset"] == "tiny_test"
        assert meta["data_cursor"] == {"shard": 0, "offset": 128}
        assert meta["metrics"] == {"loss": 3.14}

        for k, v in model.state_dict().items():
            assert torch.equal(v, orig_state[k]), f"Weight mismatch at {k}"
        assert random.random() == ref_py
        assert float(np.random.rand()) == ref_np
        assert torch.equal(torch.rand(4), ref_th)

        # Also exercise dict config and None config paths
        save_checkpoint(tmp_path / "dict_cfg.pt", model, opt, step=2, config={"a": 1})
        save_checkpoint(tmp_path / "none_cfg.pt", model, opt, step=3, config=None)

    def test_train_step_helpers_and_qk_clip(self) -> None:
        # _unpack_loss_output variants
        t = torch.tensor(1.5)
        l1, m1 = _unpack_loss_output(t)
        assert l1 is t and m1 == {}
        l2, m2 = _unpack_loss_output((t, {"a": torch.tensor(2.0), "b": 3.0}))
        assert l2 is t and m2 == {"a": 2.0, "b": 3.0}
        l3, m3 = _unpack_loss_output({"loss": t, "c": torch.tensor(4.0)})
        assert l3 is t and m3 == {"c": 4.0}
        with pytest.raises(TypeError, match="Unsupported loss_fn return type"):
            _unpack_loss_output(123)

        # _maybe_apply_qk_clip branches
        model = ChessTransformer(get_config("tiny_test"))
        assert _maybe_apply_qk_clip(model, {"other": 1}, qk_clip_tau=10.0) is None
        assert _maybe_apply_qk_clip(model, {"max_attn_logit": 5.0}, qk_clip_tau=0.0) is None
        assert _maybe_apply_qk_clip(model, {"max_attn_logits": torch.tensor([20.0])}, 10.0) == 20.0
        assert _maybe_apply_qk_clip(model, {"max_attn_logits": [torch.tensor(15.0)]}, 10.0) == 15.0
        assert _maybe_apply_qk_clip(model, {"max_attn_logit": 8.0}, 10.0) == 8.0
        assert _maybe_apply_qk_clip(model, {"max_attn_logits": []}, 10.0) is None

        # Scalar max_attn_logit exceeding qk_clip_tau must trigger QK-Clip without TypeError
        first_qkv = next(
            mod.qkv_proj
            for mod in model.modules()
            if hasattr(mod, "qkv_proj") and isinstance(mod.qkv_proj, torch.nn.Linear)
        )
        qk_rows = (2 * first_qkv.weight.shape[0]) // 3
        before_qk = first_qkv.weight[:qk_rows].detach().clone()
        before_v = first_qkv.weight[qk_rows:].detach().clone()
        assert _maybe_apply_qk_clip(model, {"max_attn_logit": 40.0}, 10.0) == 40.0
        expected_gamma = math.sqrt(10.0 / 40.0)
        assert torch.allclose(first_qkv.weight[:qk_rows], before_qk * expected_gamma, atol=1e-6)
        assert torch.allclose(first_qkv.weight[qk_rows:], before_v, atol=0.0)

        # Multi-layer regression: layer_max_attn_logits=[5.0, 200.0] must clip ONLY layer 1
        ml_model = ChessTransformer(get_config("tiny_test"))
        assert len(ml_model.blocks) == 2
        w0_before = ml_model.blocks[0].qkv_proj.weight.detach().clone()
        w1_before = ml_model.blocks[1].qkv_proj.weight.detach().clone()
        ml_outputs = {
            "layer_max_attn_logits": torch.tensor([5.0, 200.0]),
            "max_attn_logit": torch.tensor(200.0),
        }
        returned_max = _maybe_apply_qk_clip(ml_model, ml_outputs, qk_clip_tau=100.0)
        assert returned_max == pytest.approx(200.0)
        # Layer 0 (5.0 <= 100.0) must be completely untouched
        assert torch.equal(ml_model.blocks[0].qkv_proj.weight, w0_before)
        # Layer 1 (200.0 > 100.0) Q/K rows scaled by sqrt(100/200), V rows untouched
        w1_qk_rows = (2 * w1_before.shape[0]) // 3
        gamma1 = math.sqrt(100.0 / 200.0)
        assert torch.allclose(
            ml_model.blocks[1].qkv_proj.weight[:w1_qk_rows],
            w1_before[:w1_qk_rows] * gamma1,
            atol=1e-6,
        )
        assert torch.equal(
            ml_model.blocks[1].qkv_proj.weight[w1_qk_rows:],
            w1_before[w1_qk_rows:],
        )

    def test_run_training_dense_and_looped_cpu_smoke(self, tmp_path: Path) -> None:
        shard_path = tmp_path / "train.bin"
        write_shard_atomic(_make_sample_records(4), shard_path)
        ds = ChessPos64Dataset(shard_path)

        # Dense 2-step CPU smoke (also triggers StopIteration wrap-around with batch_size=4)
        dense_cfg = TrainConfig(
            model_preset="tiny_test",
            batch_size=4,
            total_steps=2,
            warmup_steps=1,
            cooldown_steps=1,
            precision="fp32",
            checkpoint_dir=str(tmp_path / "dense_ckpts"),
            save_every=2,
            device="cpu",
            use_muon=True,
        )
        dense_res = run_training(dense_cfg, ds)
        assert dense_res["final_step"] == 2
        assert math.isfinite(dense_res["final_loss"])
        assert len(dense_res["history"]) == 2
        assert dense_res["checkpoint_path"] is not None
        assert Path(dense_res["checkpoint_path"]).exists()

        # Looped 2-step CPU smoke with AdamW fallback and bf16 autocast
        loop_cfg = TrainConfig(
            model_preset="loop_tiny_test",
            batch_size=2,
            total_steps=2,
            warmup_steps=1,
            cooldown_steps=0,
            precision="bf16",
            grad_clip_norm=0.0,
            checkpoint_dir=str(tmp_path / "loop_ckpts"),
            save_every=0,
            looped_mode=True,
            num_loops=2,
            device="cpu",
            use_muon=False,
        )
        loop_res = run_training(loop_cfg, ds)
        assert loop_res["final_step"] == 2
        assert math.isfinite(loop_res["final_loss"])
        assert loop_res["checkpoint_path"] is None

    def test_train_cli_parse_args_and_main(self, tmp_path: Path) -> None:
        shard_path = tmp_path / "cli.bin"
        write_shard_atomic(_make_sample_records(2), shard_path)
        argv = [
            "--shards",
            str(shard_path),
            "--preset",
            "tiny_test",
            "--batch-size",
            "2",
            "--total-steps",
            "1",
            "--warmup-steps",
            "0",
            "--cooldown-steps",
            "0",
            "--precision",
            "fp32",
            "--save-every",
            "0",
            "--device",
            "cpu",
        ]
        parsed = train_parse_args(argv)
        assert parsed.preset == "tiny_test"
        assert parsed.total_steps == 1

        res = train_main(argv)
        assert res["final_step"] == 1
        assert math.isfinite(res["final_loss"])


# ===========================================================================
# 6. selfplay_rl.py — Stage A3 Prior-Directed Self-Play RL
# ===========================================================================


class TestSelfPlayRL:
    def test_config_validation(self) -> None:
        with pytest.raises(ValueError, match="kl_beta"):
            SelfPlayRLConfig(kl_beta=-0.1)
        with pytest.raises(ValueError, match="ema_decay"):
            SelfPlayRLConfig(ema_decay=1.0)
        with pytest.raises(ValueError, match="min_temp"):
            SelfPlayRLConfig(min_temp=1.0, max_temp=0.5)
        with pytest.raises(ValueError, match="max_plies"):
            SelfPlayRLConfig(max_plies=0)

    def test_compute_adaptive_temperature(self) -> None:
        # Peaked 1-hot -> clamped to min_temp
        peaked = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        assert pytest.approx(float(compute_adaptive_temperature(peaked, 0.25, 1.5).item())) == 0.25

        # Uniform over 10 actions -> H = ln(10) ≈ 2.302 -> clamped to max_temp
        uniform = torch.full((1, 10), 0.1)
        assert pytest.approx(float(compute_adaptive_temperature(uniform, 0.25, 1.5).item())) == 1.5

        # Uniform over 2 actions -> H = ln(2) ≈ 0.6931 within [0.25, 1.5]
        two_way = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
        expected_h = math.log(2.0)
        assert (
            pytest.approx(float(compute_adaptive_temperature(two_way, 0.25, 1.5).item()), rel=1e-5)
            == expected_h
        )

        with pytest.raises(ValueError, match="min_temp"):
            compute_adaptive_temperature(two_way, min_temp=0.0, max_temp=1.0)

    def test_compute_forward_kl_loss(self) -> None:
        ref_probs = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
        legal_mask = torch.tensor([[True, True, True, False]])

        # Identical distribution -> KL == 0
        same_logits = torch.tensor([[math.log(0.5), math.log(0.3), math.log(0.2), 100.0]])
        kl_zero = compute_forward_kl_loss(same_logits, ref_probs, legal_mask)
        assert pytest.approx(float(kl_zero.item()), abs=1e-5) == 0.0

        # Divergent distribution -> strictly positive & finite (with and without mask)
        diff_logits = torch.tensor([[0.0, 0.0, 0.0, 50.0]])
        kl_masked = compute_forward_kl_loss(diff_logits, ref_probs, legal_mask)
        assert torch.isfinite(kl_masked) and float(kl_masked.item()) > 0.0

        kl_unmasked = compute_forward_kl_loss(
            torch.zeros((1, 4)), torch.tensor([[0.5, 0.5, 0.0, 0.0]])
        )
        assert torch.isfinite(kl_unmasked) and float(kl_unmasked.item()) > 0.0

    def test_compute_ema_advantage(self) -> None:
        next_v = torch.tensor([0.2, 0.8, 0.5])
        curr_v = torch.tensor([0.6, 0.3, 0.5])
        adv = compute_ema_advantage(next_v, curr_v)
        expected = torch.tensor([0.2, -0.1, 0.0])
        assert torch.allclose(adv, expected, atol=1e-6)

    def test_validate_soft_checkpoint_entropy(self) -> None:
        soft_probs = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.5, 0.5, 0.0, 0.0]])
        ok_soft, ent_soft = validate_soft_checkpoint_entropy(soft_probs, min_entropy=0.15)
        assert ok_soft is True
        assert ent_soft > 0.5

        peaked_probs = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.9999, 0.0001, 0.0, 0.0]])
        ok_peaked, ent_peaked = validate_soft_checkpoint_entropy(peaked_probs, min_entropy=0.15)
        assert ok_peaked is False
        assert ent_peaked < 0.01

    def test_update_ema_weights(self) -> None:
        online = torch.nn.Linear(4, 2)
        ema = copy.deepcopy(online)
        with torch.no_grad():
            online.weight.fill_(2.0)
            ema.weight.fill_(1.0)
        update_ema_weights(ema, online, decay=0.9)
        assert torch.allclose(ema.weight, torch.full_like(ema.weight, 1.1))

        with pytest.raises(ValueError, match="decay"):
            update_ema_weights(ema, online, decay=1.0)

    def test_expected_value_from_outputs_variants(self) -> None:
        wdl_v = _expected_value_from_outputs({"wdl_logits": torch.tensor([[10.0, -10.0, -10.0]])})
        assert pytest.approx(float(wdl_v.item()), abs=1e-3) == 1.0

        hl_v = _expected_value_from_outputs({"hl_gauss_logits": torch.zeros((1, 16))})
        assert pytest.approx(float(hl_v.item()), abs=1e-5) == 0.5

        with pytest.raises(KeyError, match="wdl_logits"):
            _expected_value_from_outputs({"policy_logits": torch.zeros((1, 4))})

    def test_selfplay_rl_step_and_soft_checkpoint_rejection(self) -> None:
        seed_everything(99)
        cfg = get_config("tiny_test")
        online = ChessTransformer(cfg)
        ref = copy.deepcopy(online)
        ema = copy.deepcopy(online)
        opt = torch.optim.AdamW(online.parameters(), lr=1e-3)

        records = _make_sample_records(2)
        x_planes, _ = unpack_records_batch(records)

        # Build valid legal masks and chosen legal actions
        board_w = chess.Board(START_FEN)
        board_b = chess.Board(BLACK_EP_FEN)
        mask_w = torch.from_numpy(legal_move_mask(board_w))
        mask_b = torch.from_numpy(legal_move_mask(board_b))
        legal_masks = torch.stack([mask_w, mask_b], dim=0)
        actions = torch.tensor([MOVE_TO_IDX["e2e4"], MOVE_TO_IDX["g1f3"]], dtype=torch.long)

        ref_before = {k: v.clone() for k, v in ref.state_dict().items()}
        ema_before = {k: v.clone() for k, v in ema.state_dict().items()}

        metrics = selfplay_rl_step(
            online_model=online,
            ref_model=ref,
            ema_model=ema,
            optimizer=opt,
            states=x_planes,
            next_states=x_planes,
            actions=actions,
            legal_masks=legal_masks,
            config=SelfPlayRLConfig(kl_beta=0.05, ema_decay=0.9),
        )
        expected_metric_keys = {
            "total_loss",
            "pg_loss",
            "forward_kl",
            "value_loss",
            "mean_advantage",
            "ref_entropy",
            "mean_adaptive_temp",
            "grad_norm",
        }
        assert set(metrics.keys()) == expected_metric_keys
        assert all(math.isfinite(v) for v in metrics.values())
        # Ref model remains frozen
        for k, v in ref.state_dict().items():
            assert torch.equal(v, ref_before[k])
        # EMA weights moved
        assert any(
            not torch.equal(ema.state_dict()[k], ema_before[k])
            for k in ema.state_dict()
            if ema.state_dict()[k].is_floating_point()
        )

        # Terminal step with done_mask + terminal_values + grad_clip_norm=0
        term_metrics = selfplay_rl_step(
            online_model=online,
            ref_model=ref,
            ema_model=ema,
            optimizer=opt,
            states=x_planes,
            next_states=x_planes,
            actions=actions,
            legal_masks=legal_masks,
            config=SelfPlayRLConfig(grad_clip_norm=0.0),
            done_mask=torch.tensor([True, False]),
            terminal_values=torch.tensor([1.0, 0.5]),
        )
        assert math.isfinite(term_metrics["total_loss"])

        # Peaked 1-hot ref model should be rejected when require_soft_checkpoint=True
        class _PeakedRefModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                bsz = x.shape[0]
                logits = torch.full((bsz, VOCAB_SIZE), -100.0)
                logits[0, MOVE_TO_IDX["e2e4"]] = 100.0
                logits[1, MOVE_TO_IDX["g1f3"]] = 100.0
                return {"policy_logits": logits, "wdl_logits": torch.zeros((bsz, 3))}

        with pytest.raises(ValueError, match="soft/Boltzmann WSD checkpoint"):
            selfplay_rl_step(
                online_model=online,
                ref_model=_PeakedRefModel(),
                ema_model=ema,
                optimizer=opt,
                states=x_planes,
                next_states=x_planes,
                actions=actions,
                legal_masks=legal_masks,
                config=SelfPlayRLConfig(require_soft_checkpoint=True, min_checkpoint_entropy=0.15),
            )


# ===========================================================================
# 7. Stage A Regression Tests (Fixes A1, A6, A7, A9, A10)
# ===========================================================================


class TestStageAFixesRegressions:
    def test_multitask_loss_branchless_all_masked_and_partial_matches_exact(self) -> None:
        """Fix A1 & A9: branchless MLH/PV return exact 0.0 when all masked and exact mean otherwise."""
        cfg = get_config("tiny_test", pv_horizon=3)
        loss_fn = ChessMultiTaskLoss(cfg)
        bsz = 3
        outputs = {
            "policy_logits": torch.randn(bsz, cfg.num_policy_moves, requires_grad=True),
            "hl_gauss_logits": torch.randn(bsz, cfg.hl_gauss_bins, requires_grad=True),
            "wdl_logits": torch.randn(bsz, 3, requires_grad=True),
            "mlh": torch.randn(bsz, 1, requires_grad=True),
            "pv_logits": torch.randn(bsz, 3, 2, 64, requires_grad=True),
        }

        # All MLH and PV masked -> exact 0.0 (no NaN!)
        all_masked_targets = {
            "target_move": torch.tensor([0, 1, 2], dtype=torch.long),
            "wdl_targets": torch.full((bsz, 3), 1.0 / 3.0),
            "win_prob_01": torch.full((bsz,), 0.5),
            "mlh_plies": torch.full((bsz,), 255, dtype=torch.long),
            "pv_moves": torch.full((bsz, 3), 65535, dtype=torch.long),
        }
        out_masked = loss_fn(outputs, all_masked_targets)
        assert torch.isfinite(out_masked["loss"])
        assert float(out_masked["mlh_loss"].item()) == 0.0
        assert float(out_masked["pv_loss"].item()) == 0.0

        # Partially valid MLH & PV -> finite, strictly positive, backward clean
        partial_targets = dict(all_masked_targets)
        partial_targets["mlh_plies"] = torch.tensor([25, 255, 50], dtype=torch.long)
        partial_targets["pv_moves"] = torch.tensor(
            [[10, 65535, 20], [65535, 65535, 65535], [30, 40, 65535]], dtype=torch.long
        )
        out_partial = loss_fn(outputs, partial_targets)
        assert torch.isfinite(out_partial["loss"])
        assert float(out_partial["mlh_loss"].item()) > 0.0
        assert float(out_partial["pv_loss"].item()) > 0.0
        out_partial["loss"].backward()
        assert outputs["pv_logits"].grad is not None

    def test_run_training_moves_loss_fn_to_target_device(self, tmp_path: Path) -> None:
        """Fix A1: run_training calls loss_fn.to(device) when loss_fn is an nn.Module."""
        shard_path = tmp_path / "dev_test.bin"
        write_shard_atomic(_make_sample_records(4), shard_path)
        ds = ChessPos64Dataset(shard_path)

        cfg = get_config("tiny_test")
        moved_devices: list[torch.device] = []

        class _TrackingLoss(ChessMultiTaskLoss):
            def to(self, *args: Any, **kwargs: Any) -> _TrackingLoss:
                if args:
                    moved_devices.append(torch.device(args[0]))
                return super().to(*args, **kwargs)

        loss_fn = _TrackingLoss(cfg)
        train_cfg = TrainConfig(
            model_preset="tiny_test",
            batch_size=2,
            total_steps=1,
            warmup_steps=0,
            cooldown_steps=0,
            precision="fp32",
            save_every=0,
            device="cpu",
        )
        res = run_training(train_cfg, ds, loss_fn=loss_fn)
        assert res["final_step"] == 1
        assert moved_devices == [torch.device("cpu")]

    def test_vectorized_win_prob_and_fast_shard_batch_loader_parity_and_prefetch(
        self, tmp_path: Path
    ) -> None:
        """Fix A6: vectorized win_prob, GPU-side raw unpack parity, and FastShardBatchLoader."""
        from chessfm.chess_transformer.data import (
            FastShardBatchLoader,
            _cp_to_win_prob_01_np,
            unpack_raw_batch_on_device,
            unpack_records_to_raw_tensors,
        )
        from chessfm.coach.classifier import win_prob_from_cp

        cps = np.array([-32000, -1000, -120, 0, 120, 1000, 32000], dtype=np.float32)
        vec = _cp_to_win_prob_01_np(cps)
        assert float(vec[0]) == 0.0
        assert float(vec[-1]) == 1.0
        for c, v in zip(cps[1:-1], vec[1:-1], strict=True):
            assert pytest.approx(float(v), abs=1e-6) == win_prob_from_cp(float(c)) / 100.0

        # Raw on-device unpack matches unpack_records_batch bit-for-bit
        recs = _make_sample_records(6)
        x_ref, t_ref = unpack_records_batch(recs)
        raw_x, raw_t = unpack_records_to_raw_tensors(recs)
        x_dev, t_dev = unpack_raw_batch_on_device(raw_x, raw_t, torch.device("cpu"))
        assert torch.allclose(x_dev, x_ref, atol=0.0)
        for k in t_ref:
            assert torch.equal(t_dev[k], t_ref[k])

        # FastShardBatchLoader determinism, state restore, and background prefetch parity
        p1 = tmp_path / "f1.bin"
        p2 = tmp_path / "f2.bin"
        write_shard_atomic(_make_sample_records(5), p1)
        write_shard_atomic(_make_sample_records(5), p2)

        loader_sync = FastShardBatchLoader(
            [p1, p2],
            batch_size=3,
            seed=99,
            block_records=4,
            unpack_on_device=True,
            prefetch_batches=0,
        )
        loader_pre = FastShardBatchLoader(
            [p1, p2],
            batch_size=3,
            seed=99,
            block_records=4,
            unpack_on_device=True,
            prefetch_batches=2,
        )
        try:
            b1_sync = loader_sync.next_batch()
            b1_pre = loader_pre.next_batch()
            assert torch.equal(b1_sync[0]["board_nibbles"], b1_pre[0]["board_nibbles"])
            assert loader_sync.get_state() == loader_pre.get_state()

            # Save state after batch 1, draw batch 2, then restore and re-draw batch 2
            saved_state = loader_pre.get_state()
            b2_expected = loader_pre.next_batch()
            loader_pre.set_state(saved_state)
            b2_restored = loader_pre.next_batch()
            assert torch.equal(b2_expected[0]["board_nibbles"], b2_restored[0]["board_nibbles"])
            assert torch.equal(b2_expected[1]["target_move"], b2_restored[1]["target_move"])
        finally:
            loader_sync.close()
            loader_pre.close()

    def test_gate_k3_bit_exact_resume_on_fast_shard_batch_loader(self, tmp_path: Path) -> None:
        """Fix A10: Uninterrupted 4-step run matches 2-step + checkpoint + 2-step --resume bit-for-bit."""
        from chessfm.chess_transformer.data import FastShardBatchLoader

        shard_path = tmp_path / "k3.bin"
        write_shard_atomic(_make_sample_records(12), shard_path)

        # Uninterrupted 4-step reference run
        ref_loader = FastShardBatchLoader(
            shard_path, batch_size=3, seed=77, block_records=6, unpack_on_device=True
        )
        ref_cfg = TrainConfig(
            model_preset="tiny_test",
            batch_size=3,
            total_steps=4,
            warmup_steps=1,
            cooldown_steps=1,
            precision="fp32",
            checkpoint_dir=str(tmp_path / "ref_ckpts"),
            save_every=0,
            seed=77,
            device="cpu",
            optimizer_type="adamw",
        )
        ref_model = ChessTransformer(get_config("tiny_test"))
        seed_everything(77)
        ref_model = ChessTransformer(get_config("tiny_test"))
        ref_res = run_training(ref_cfg, model=ref_model, train_loader=ref_loader)

        # Split run: 2 steps -> save checkpoint -> resume to step 4
        split_ckpt_dir = tmp_path / "split_ckpts"
        part1_loader = FastShardBatchLoader(
            shard_path, batch_size=3, seed=77, block_records=6, unpack_on_device=True
        )
        part1_cfg = copy.deepcopy(ref_cfg)
        part1_cfg.total_steps = 2
        part1_cfg.checkpoint_dir = str(split_ckpt_dir)
        part1_cfg.save_every = 2
        seed_everything(77)
        part1_model = ChessTransformer(get_config("tiny_test"))
        part1_res = run_training(part1_cfg, model=part1_model, train_loader=part1_loader)
        ckpt_path = part1_res["checkpoint_path"]
        assert ckpt_path is not None and Path(ckpt_path).exists()

        part2_loader = FastShardBatchLoader(
            shard_path, batch_size=3, seed=77, block_records=6, unpack_on_device=True
        )
        part2_cfg = copy.deepcopy(ref_cfg)
        part2_cfg.checkpoint_dir = str(split_ckpt_dir)
        part2_cfg.save_every = 0
        part2_cfg.resume_from = ckpt_path
        seed_everything(999)  # intentionally different initial seed before resume restores RNG
        part2_model = ChessTransformer(get_config("tiny_test"))
        part2_res = run_training(part2_cfg, model=part2_model, train_loader=part2_loader)

        assert part2_res["final_step"] == 4
        assert pytest.approx(part2_res["final_loss"], abs=1e-6) == ref_res["final_loss"]
        for k, v in ref_model.state_dict().items():
            assert torch.equal(part2_model.state_dict()[k], v), f"Resume weight mismatch at {k}"

    def test_speed_probe_report_json_and_synthetic_mlh_pv_active(self, tmp_path: Path) -> None:
        """Fix A7: --speed-probe writes complete JSON telemetry and exercises MLH & PV losses."""
        report_path = tmp_path / "k5_report.json"
        sf_path = tmp_path / "exported.safetensors"
        argv = [
            "--speed-probe",
            "--preset",
            "tiny_test",
            "--batch-size",
            "4",
            "--steps",
            "4",
            "--warmup-probe-steps",
            "1",
            "--warmup-steps",
            "1",
            "--cooldown-steps",
            "0",
            "--precision",
            "fp32",
            "--optimizer",
            "normuon",
            "--save-every",
            "0",
            "--log-every",
            "2",
            "--device",
            "cpu",
            "--report-out",
            str(report_path),
            "--export-safetensors",
            str(sf_path),
        ]
        res = train_main(argv)
        assert res["final_step"] == 4
        assert report_path.is_file()
        assert sf_path.is_file()

        report = json.loads(report_path.read_text(encoding="utf-8"))
        for key in (
            "steps_per_sec",
            "pos_per_sec",
            "mfu_pct",
            "ouro_adjusted_mfu_pct",
            "peak_vram_gb",
            "all_losses_finite",
            "max_attn_logit",
            "qk_clip_triggers",
            "mlh_loss",
            "pv_loss",
        ):
            assert key in report, f"Missing key {key} in speed_probe_report.json"
        assert report["all_losses_finite"] is True
        assert report["steps_per_sec"] > 0.0
        assert report["pos_per_sec"] > 0.0
        assert report["mlh_loss"] > 0.0
        assert report["pv_loss"] > 0.0

        # Exported safetensors loads cleanly with strict=True
        from safetensors.torch import load_file

        reloaded = ChessTransformer(get_config("tiny_test"))
        reloaded.load_state_dict(load_file(str(sf_path)), strict=True)

    def test_val_eval_and_cuda_rng_restore_cast(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fix A6 & A10: periodic validation eval + _restore_rng_states casts CUDA states to uint8."""
        from chessfm.chess_transformer.train import _restore_rng_states

        train_shard = tmp_path / "train.bin"
        val_shard = tmp_path / "val.bin"
        write_shard_atomic(_make_sample_records(6), train_shard)
        write_shard_atomic(_make_sample_records(4), val_shard)

        res = train_main(
            [
                "--shards",
                str(train_shard),
                "--val-shards",
                str(val_shard),
                "--val-every",
                "2",
                "--preset",
                "tiny_test",
                "--batch-size",
                "2",
                "--steps",
                "2",
                "--precision",
                "fp32",
                "--save-every",
                "0",
                "--device",
                "cpu",
            ]
        )
        assert len(res["val_history"]) == 1
        vh = res["val_history"][0]
        assert math.isfinite(vh["val_loss"])
        assert math.isfinite(vh["val_policy_loss"])
        assert 0.0 <= vh["val_top1"] <= 1.0
        assert math.isfinite(vh["val_wdl_loss"])

        # Verify _restore_rng_states coerces CUDA RNG tensors to cpu uint8
        received_states: list[torch.Tensor] = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(
            torch.cuda,
            "set_rng_state_all",
            lambda states: received_states.extend(states),
        )
        _restore_rng_states({"torch_cuda": [torch.ones(16, dtype=torch.int64)]})
        assert len(received_states) == 1
        assert received_states[0].dtype == torch.uint8
        assert received_states[0].device.type == "cpu"

    def test_train_step_no_sync_still_applies_qk_clip_on_device(self) -> None:
        """Non-synced steps (CUDA fast path) must still apply branchless QK-Clip every step."""
        from dataclasses import replace

        from chessfm.chess_transformer.looped_model import LoopChessTransformer

        torch.manual_seed(17)
        cfg = replace(get_config("loop_tiny_test"), use_qk_norm=False, loop_regime="ouro_halt")
        model = LoopChessTransformer(cfg)
        loss_fn = ChessMultiTaskLoss(cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

        # Inflate core_blocks[0] Q/K rows so attention logits strongly exceed tau=100.0
        core_qkv = model.core_blocks[0].qkv_proj
        qk_rows = (2 * core_qkv.weight.shape[0]) // 3
        with torch.no_grad():
            core_qkv.weight[:qk_rows].mul_(100.0)
        core_qk_before = core_qkv.weight[:qk_rows].detach().clone()
        core_v_before = core_qkv.weight[qk_rows:].detach().clone()
        prelude_before = model.prelude_blocks[0].qkv_proj.weight.detach().clone()

        batch = unpack_records_batch(_make_sample_records(4))
        step_out = train_step(
            model=model,
            batch=batch,
            loss_fn=loss_fn,
            optimizer=optimizer,
            qk_clip_tau=100.0,
            precision="fp32",
            sync_metrics=False,
        )

        clip_cnt_t = step_out["_qk_clip_count_tensor"]
        assert isinstance(clip_cnt_t, torch.Tensor)
        assert int(clip_cnt_t.item()) >= 1
        assert float(step_out["_max_logit_tensor"].item()) > 100.0
        # Inflated Q/K rows were scaled down substantially; V rows and non-exceeding prelude untouched
        assert float(core_qkv.weight[:qk_rows].norm().item()) < float(
            core_qk_before.norm().item() * 0.5
        )
        assert torch.equal(core_qkv.weight[qk_rows:], core_v_before)
        assert torch.equal(model.prelude_blocks[0].qkv_proj.weight, prelude_before)

    def test_data_dir_excludes_val_shards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--data-dir discovery must exclude val_*.bin and explicit --val-shards."""
        import chessfm.chess_transformer.data as data_mod
        import chessfm.chess_transformer.train as train_mod

        train_shard = tmp_path / "shard_000.bin"
        val_named = tmp_path / "val_shard.bin"
        explicit_val = tmp_path / "holdout.bin"
        write_shard_atomic(_make_sample_records(4), train_shard)
        write_shard_atomic(_make_sample_records(4), val_named)
        write_shard_atomic(_make_sample_records(4), explicit_val)

        captured_train_shards: list[list[Path]] = []
        real_loader = data_mod.FastShardBatchLoader

        def _capture_loader(shard_paths: Any, *args: Any, **kwargs: Any) -> Any:
            captured_train_shards.append([Path(p).resolve() for p in shard_paths])
            return real_loader(shard_paths, *args, **kwargs)

        monkeypatch.setattr(data_mod, "FastShardBatchLoader", _capture_loader)
        monkeypatch.setattr(
            train_mod,
            "run_training",
            lambda cfg, *args, **kwargs: {"final_step": 0, "val_shards": cfg.val_shards},
        )

        train_main(
            [
                "--data-dir",
                str(tmp_path),
                "--val-shards",
                str(explicit_val),
                "--preset",
                "tiny_test",
                "--batch-size",
                "2",
                "--steps",
                "1",
                "--precision",
                "fp32",
                "--device",
                "cpu",
            ]
        )
        assert captured_train_shards == [[train_shard.resolve()]]

    def test_val_dir_file_same_dir_and_colocated_auto_discovery(self, tmp_path: Path) -> None:
        """Verify colocated val_*.bin auto-discovery, file --val-dir, and --val-dir == --data-dir."""
        data_dir = tmp_path / "chesspos64"
        data_dir.mkdir()
        train_shard = data_dir / "shard_000.bin"
        val_shard = data_dir / "val_shard.bin"
        write_shard_atomic(_make_sample_records(6), train_shard)
        write_shard_atomic(_make_sample_records(4), val_shard)

        base_args = [
            "--data-dir",
            str(data_dir),
            "--val-every",
            "1",
            "--val-batches",
            "1",
            "--preset",
            "tiny_test",
            "--batch-size",
            "2",
            "--steps",
            "1",
            "--precision",
            "fp32",
            "--save-every",
            "0",
            "--device",
            "cpu",
        ]

        # Case 1: --val-dir points directly to a file (val_shard.bin)
        rep_file = tmp_path / "rep_file.json"
        res_file = train_main(
            [*base_args, "--val-dir", str(val_shard), "--report-out", str(rep_file)]
        )
        assert res_file["final_step"] == 1
        assert len(res_file["val_history"]) == 1
        data_file = json.loads(rep_file.read_text(encoding="utf-8"))
        assert data_file["val_shards_count"] == 1
        assert math.isfinite(data_file["final_val_loss"])
        assert 0.0 <= data_file["final_val_top1"] <= 1.0

        # Case 2: --val-dir resolves to the same directory as --data-dir (must only glob val_*.bin)
        rep_same = tmp_path / "rep_same.json"
        res_same = train_main(
            [*base_args, "--val-dir", str(data_dir), "--report-out", str(rep_same)]
        )
        assert res_same["final_step"] == 1
        assert len(res_same["val_history"]) == 1
        data_same = json.loads(rep_same.read_text(encoding="utf-8"))
        assert data_same["val_shards_count"] == 1
        assert math.isfinite(data_same["final_val_loss"])

        # Case 3: both --val-shards and --val-dir omitted -> auto-discover colocated val_*.bin
        rep_auto = tmp_path / "rep_auto.json"
        res_auto = train_main([*base_args, "--report-out", str(rep_auto)])
        assert res_auto["final_step"] == 1
        assert len(res_auto["val_history"]) == 1
        data_auto = json.loads(rep_auto.read_text(encoding="utf-8"))
        assert data_auto["val_shards_count"] == 1
        assert math.isfinite(data_auto["final_val_loss"])
        assert len(data_auto["val_history"]) == 1

    def test_data_board_encoding_and_packer_import_without_torch(self) -> None:
        """Shard packer and ChessPos64 schema/leakage utilities must import without PyTorch."""
        import subprocess
        import sys

        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['torch.utils'] = None\n"
            "sys.modules['torch.utils.data'] = None\n"
            "sys.path.insert(0, 'scripts')\n"
            "import pack_lichess_shards\n"
            "from chessfm.chess_transformer.board_encoding import canonical_leakage_keys\n"
            "from chessfm.chess_transformer.data import CHESSPOS64_DTYPE, write_shard_atomic\n"
            "keys = canonical_leakage_keys('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1')\n"
            "assert CHESSPOS64_DTYPE.itemsize == 64 and len(keys) >= 1\n"
            "assert callable(write_shard_atomic) and callable(pack_lichess_shards.pack_parquet_files_parallel)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"torch-free import failed:\n{proc.stderr}"

    def test_max_wall_minutes_ref_logits_and_metrics_jsonl(self, tmp_path: Path) -> None:
        data_dir = tmp_path / "prod_shards"
        data_dir.mkdir()
        write_shard_atomic(_make_sample_records(4), data_dir / "shard_000.bin")
        write_shard_atomic(_make_sample_records(4), data_dir / "val_shard.bin")

        ckpt_dir = tmp_path / "prod_ckpt"
        st_out = ckpt_dir / "final.safetensors"
        ref_out = ckpt_dir / "ref_logits.json"
        metrics_out = ckpt_dir / "metrics.jsonl"
        report_out = ckpt_dir / "report.json"

        res = train_main(
            [
                "--data-dir",
                str(data_dir),
                "--preset",
                "tiny_test",
                "--optimizer",
                "adamw",
                "--lr",
                "6e-4",
                "--batch-size",
                "2",
                "--steps",
                "20",
                "--eval-every",
                "10",
                "--val-batches",
                "1",
                "--log-every",
                "1",
                "--save-every",
                "10",
                "--precision",
                "fp32",
                "--device",
                "cpu",
                "--output-dir",
                str(ckpt_dir),
                "--export-safetensors",
                str(st_out),
                "--export-ref-logits",
                str(ref_out),
                "--metrics-jsonl",
                str(metrics_out),
                "--report-out",
                str(report_out),
                "--max-wall-minutes",
                "0.000001",
            ]
        )
        assert res["stopped_early_wall_budget"] is True
        assert res["final_step"] < 20
        assert st_out.is_file()
        assert (ckpt_dir / "latest.safetensors").is_file()
        assert (ckpt_dir / "best.safetensors").is_file()
        assert ref_out.is_file()
        assert metrics_out.is_file()
        assert report_out.is_file()

        ref_data = json.loads(ref_out.read_text(encoding="utf-8"))
        assert ref_data["seed"] == 2026
        assert ref_data["preset"] == "tiny_test"
        assert len(ref_data["policy_logits"]) == 2
        assert len(ref_data["policy_logits"][0]) == 1968

        lines = [json.loads(line) for line in metrics_out.read_text(encoding="utf-8").splitlines()]
        assert any(row["event"] == "train" for row in lines)
        assert any(row["event"] == "val" for row in lines)

        rep = json.loads(report_out.read_text(encoding="utf-8"))
        assert rep["stopped_early_wall_budget"] is True
        assert rep["best_val_loss"] is not None
        assert rep["exported_safetensors"] == str(st_out)
        assert rep["exported_ref_logits"] == str(ref_out)


class TestRandomizedHorizonAndPuzzleExclusion:
    def test_sample_training_horizon_modes(self) -> None:
        from chessfm.chess_transformer.train import sample_training_horizon

        model_cfg = get_config("loop_tiny_test")
        # fixed
        cfg_fixed = TrainConfig(
            model_preset="loop_tiny_test",
            looped_mode=True,
            num_loops=4,
            horizon_sampling="fixed",
        )
        assert sample_training_horizon(cfg_fixed, model_cfg) == 4

        # uniform over choices
        cfg_unif = TrainConfig(
            model_preset="loop_tiny_test",
            looped_mode=True,
            horizon_sampling="uniform",
            horizon_choices=(2, 4, 6),
        )
        g1 = torch.Generator().manual_seed(99)
        g2 = torch.Generator().manual_seed(99)
        draws1 = [sample_training_horizon(cfg_unif, model_cfg, g1) for _ in range(30)]
        draws2 = [sample_training_horizon(cfg_unif, model_cfg, g2) for _ in range(30)]
        assert draws1 == draws2
        assert set(draws1).issubset({2, 4, 6})
        assert len(set(draws1)) > 1

        # pln continuous bounds
        cfg_pln = TrainConfig(
            model_preset="loop_tiny_test",
            looped_mode=True,
            horizon_sampling="pln",
            min_train_loops=2,
            max_train_loops=8,
            pln_mean_loops=5.0,
            pln_sigma=0.45,
        )
        g3 = torch.Generator().manual_seed(123)
        pln_draws = [sample_training_horizon(cfg_pln, model_cfg, g3) for _ in range(40)]
        assert all(2 <= r <= 8 for r in pln_draws)

        # discrete_pln snapping
        cfg_dpln = TrainConfig(
            model_preset="loop_tiny_test",
            looped_mode=True,
            horizon_sampling="discrete_pln",
            min_train_loops=2,
            max_train_loops=8,
            pln_mean_loops=6.0,
            pln_sigma=0.45,
            horizon_choices=(2, 4, 6, 8),
        )
        g4 = torch.Generator().manual_seed(77)
        dpln_draws = [sample_training_horizon(cfg_dpln, model_cfg, g4) for _ in range(50)]
        assert set(dpln_draws).issubset({2, 4, 6, 8})
        assert len(set(dpln_draws)) >= 2

        with pytest.raises(ValueError, match="resume_from or init_from"):
            TrainConfig(resume_from="a.pt", init_from="b.safetensors")

    def test_fast_loader_excludes_puzzle_positions(self, tmp_path: Path) -> None:
        from chessfm.chess_transformer.data import (
            FastShardBatchLoader,
            load_puzzle_exclude_keys_csv,
        )

        # Build a shard containing START_FEN + 3 other positions
        shard_path = tmp_path / "shard_000.bin"
        recs = _make_sample_records(8)
        write_shard_atomic(recs, shard_path)

        # Create a mini puzzle CSV containing START_FEN (so 2 of 8 records match!)
        puz_csv = tmp_path / "mini_puzzles.csv"
        puz_csv.write_text(
            f"PuzzleId,FEN,Moves,Rating\np0001,{START_FEN},e2e4 e7e5,1500\n",
            encoding="utf-8",
        )
        exclude_keys = load_puzzle_exclude_keys_csv(puz_csv)
        assert len(exclude_keys) >= 2

        loader = FastShardBatchLoader(
            [shard_path],
            batch_size=3,
            seed=42,
            shuffle=False,
            unpack_on_device=True,
            infinite=False,
            exclude_board_keys=exclude_keys,
        )
        batches = list(loader)
        total_yielded = sum(int(raw["board_nibbles"].shape[0]) for raw, _ in batches)
        assert loader.excluded_records_count == 2
        assert total_yielded == 6

    def test_pln_init_from_deep_sup_and_single_pass_eval_parity(self, tmp_path: Path) -> None:
        from chessfm.chess_transformer.looped_model import LoopChessTransformer
        from chessfm.chess_transformer.train import export_model_safetensors
        from scripts.eval_pln_r8_compare import run_single_pass_val_shard_sweep

        data_dir = tmp_path / "shards"
        data_dir.mkdir()
        write_shard_atomic(_make_sample_records(8), data_dir / "shard_000.bin")
        write_shard_atomic(_make_sample_records(8), data_dir / "shard_001.bin")
        val_path = data_dir / "val_shard.bin"
        write_shard_atomic(_make_sample_records(8), val_path)

        puz_csv = tmp_path / "mini_puzzles.csv"
        puz_csv.write_text(
            f"PuzzleId,FEN,Moves,Rating\np0001,{START_FEN},e2e4 e7e5,1500\n",
            encoding="utf-8",
        )

        # Save initial loop_tiny_test weights
        base_cfg = get_config("loop_tiny_test")
        base_model = LoopChessTransformer(base_cfg)
        init_st = tmp_path / "init_loop.safetensors"
        export_model_safetensors(base_model, init_st)

        out_dir = tmp_path / "pln_out"
        pln_st = out_dir / "pln_final.safetensors"
        report_out = out_dir / "train_report.json"

        res = train_main(
            [
                "--data-dir",
                str(data_dir),
                "--shard-start",
                "1",
                "--exclude-puzzles-csv",
                str(puz_csv),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--num-loops",
                "4",
                "--init-from",
                str(init_st),
                "--horizon-sampling",
                "discrete_pln",
                "--horizon-choices",
                "2,4,6",
                "--min-train-loops",
                "2",
                "--max-train-loops",
                "6",
                "--pln-mean-loops",
                "4.5",
                "--deep-sup-weight",
                "0.5",
                "--ouro-beta",
                "0.02",
                "--optimizer",
                "adamw",
                "--lr",
                "3e-4",
                "--batch-size",
                "2",
                "--steps",
                "6",
                "--warmup-steps",
                "1",
                "--cooldown-steps",
                "2",
                "--val-every",
                "3",
                "--val-batches",
                "1",
                "--log-every",
                "2",
                "--save-every",
                "0",
                "--precision",
                "fp32",
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
                "--export-safetensors",
                str(pln_st),
                "--report-out",
                str(report_out),
            ]
        )
        assert pln_st.is_file()
        assert report_out.is_file()
        rep = json.loads(report_out.read_text(encoding="utf-8"))
        assert rep["horizon_sampling"] == "discrete_pln"
        assert rep["deep_sup_weight"] == pytest.approx(0.5)
        assert sum(rep["horizon_histogram"].values()) == 6
        assert set(int(k) for k in rep["horizon_histogram"]).issubset({2, 4, 6})
        assert rep["excluded_records_count"] >= 2
        assert any("deep_sup_loss" in h for h in res["history"])

        # Verify single-pass val shard sweep matches direct forward_coda parity
        sweep = run_single_pass_val_shard_sweep(
            base_model,
            val_path,
            loops=[1, 2, 4, 6],
            device=torch.device("cpu"),
            max_positions=8,
            batch_size=4,
            amp_bf16=False,
            verify_parity=True,
        )
        assert sweep["single_pass_parity_max_abs_diff"] is not None
        assert sweep["single_pass_parity_max_abs_diff"] < 1e-5
        assert set(sweep["results_by_loop"].keys()) == {"1", "2", "4", "6"}
        assert sweep["results_by_loop"]["6"]["mean_halt_depth"] is not None

    def test_wall_clock_adaptive_cooldown_triggers_smooth_cosine_decay(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="cooldown_wall_minutes must be positive"):
            TrainConfig(cooldown_wall_minutes=0.0)
        with pytest.raises(ValueError, match="strictly less than max_wall_minutes"):
            TrainConfig(cooldown_wall_minutes=10.0, max_wall_minutes=10.0)

        shard_path = tmp_path / "train.bin"
        write_shard_atomic(_make_sample_records(8), shard_path)
        ds = ChessPos64Dataset(shard_path)

        import chessfm.chess_transformer.train as train_mod

        clock = {"t": 0.0}

        def _fake_perf_counter() -> float:
            clock["t"] += 1.0
            return clock["t"]

        monkeypatch.setattr(train_mod.time, "perf_counter", _fake_perf_counter)

        cfg = TrainConfig(
            model_preset="loop_tiny_test",
            batch_size=2,
            total_steps=500,
            warmup_steps=1,
            cooldown_steps=50,
            precision="fp32",
            checkpoint_dir=str(tmp_path / "wall_cd"),
            save_every=0,
            log_every=1,
            looped_mode=True,
            num_loops=2,
            device="cpu",
            use_muon=True,
            warmup_probe_steps=0,
            cooldown_wall_minutes=0.05,  # 3.0 simulated sec
            max_wall_minutes=0.25,  # 15.0 simulated sec
        )
        res = run_training(cfg, ds)
        rep = res["speed_probe_report"]
        assert rep["wall_cooldown_triggered"] is True
        assert rep["wall_cooldown_start_step"] is not None
        assert rep["wall_cooldown_start_step"] >= 2
        assert rep["effective_total_steps"] < 500
        assert res["final_step"] <= rep["effective_total_steps"]
        assert res["final_step"] < 500
        assert res["history"][-1]["lr_mult"] < 1.0
