"""Comprehensive unit and integration tests for the core Chess Transformer stack.

Covers:
- chessfm.chess_transformer.config
- chessfm.chess_transformer.move_vocab
- chessfm.chess_transformer.board_encoding
- chessfm.chess_transformer.smolgen
- chessfm.chess_transformer.heads
- chessfm.chess_transformer.model
- chessfm.chess_transformer.muon
"""

from __future__ import annotations

import hashlib
import math

import chess
import numpy as np
import pytest
import torch
import torch.nn as nn

from chessfm.chess_transformer.board_encoding import (
    NUM_PLANES,
    NUM_SQUARES,
    canonical_leakage_keys,
    encode_fen_mode0,
    encode_history_mode1,
    unpack_chesspos64_to_planes,
    vertical_flip_board_tensor,
)
from chessfm.chess_transformer.config import (
    PRESETS,
    ChessTransformerConfig,
    estimate_flops_per_pos,
    get_config,
)
from chessfm.chess_transformer.heads import (
    ChessMultiTaskLoss,
    ChessOutputHeads,
    HLGaussWDLValueHead,
    Lc0AttentionPolicyHead,
    LearnedHaltingGate,
    MovesLeftHead,
    MultiPlyPVHead,
    SpatialUnsharedPolicyHead,
    cp_to_win_prob_01,
    hl_gauss_targets,
)
from chessfm.chess_transformer.model import (
    ChessBlock,
    ChessTransformer,
    DualModeBoardEmbedder,
    SwiGLU,
)
from chessfm.chess_transformer.move_vocab import (
    CANONICAL_ACTIVE_SIZE,
    IDX_TO_MOVE,
    LC0_COMPACT_INDICES,
    LC0_COMPACT_SIZE,
    MOVE_FROM_SQ,
    MOVE_PROMO_SLOT,
    MOVE_TO_IDX,
    MOVE_TO_SQ,
    VOCAB_SIZE,
    flip_move_uci,
    legal_move_mask,
    unflip_move,
    vocab_sha256,
)
from chessfm.chess_transformer.muon import (
    HybridOptimizer,
    Muon,
    NorMuon,
    apply_qk_clip,
    build_hybrid_optimizer,
    zeropower_via_newtonschulz5,
)
from chessfm.chess_transformer.smolgen import (
    GeometricAttentionBias,
    RMSNorm,
    SmolgenBias,
    StaticBias64,
    attention_with_bias,
)
from chessfm.coach.classifier import win_prob_from_cp

# =============================================================================
# 1. config.py
# =============================================================================

DENSE_PRESETS = (
    "tiny_test",
    "k1_ref",
    "edge_10m",
    "edge_25m",
    "scale_30m",
    "scale_50m",
    "scale_150m",
    "scale_300m",
    "scale_600m",
    "scale_1b",
)
LOOPED_PRESETS = ("loop_tiny_test", "loop_1m", "loop_50m", "loop_150m", "loop_300m")


@pytest.mark.parametrize("name", DENSE_PRESETS)
def test_dense_presets_valid(name: str) -> None:
    cfg = get_config(name)
    assert cfg.name == name
    assert cfg.is_looped is False
    assert cfg.loop_regime == "none"
    assert cfg.seq_len == 64
    assert cfg.d_head == cfg.d_model // cfg.n_heads
    assert cfg.d_model % cfg.n_heads == 0


@pytest.mark.parametrize("name", LOOPED_PRESETS)
def test_looped_presets_valid(name: str) -> None:
    cfg = get_config(name)
    assert cfg.name == name
    assert cfg.is_looped is True
    assert cfg.n_core >= 1
    assert 1 <= cfg.default_loops <= cfg.max_loops
    assert cfg.d_head == cfg.d_model // cfg.n_heads


def test_presets_exact_set_and_get_config_behavior() -> None:
    default_cfg = ChessTransformerConfig()
    assert default_cfg.name == "scale_50m"
    assert default_cfg.d_head == 64
    assert set(PRESETS.keys()) == set(DENSE_PRESETS) | set(LOOPED_PRESETS)

    # Case-insensitive lookup + fresh copy isolation
    cfg1 = get_config("TINY_TEST", bias_type="bias64", policy_head_type="lc0_attn")
    cfg2 = get_config("tiny_test")
    assert cfg1.bias_type == "bias64"
    assert cfg1.policy_head_type == "lc0_attn"
    assert cfg2.bias_type == "smolgen"
    assert cfg2.policy_head_type == "spatial_unshared"
    assert cfg1 is not PRESETS["tiny_test"]

    with pytest.raises(KeyError, match="Unknown ChessTransformer preset"):
        get_config("nonexistent_preset")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 0},
        {"n_heads": 0},
        {"d_model": 65, "n_heads": 4},
        {"n_layers": 0},
        {"d_ff": 0},
        {"input_channels": 0},
        {"seq_len": 32},
        {"policy_head_type": "invalid"},
        {"policy_head_dim": 0},
        {"value_compress_dim": 0},
        {"value_trunk_dim": 0},
        {"bias_type": "invalid"},
        {"history_plies": 4},
        {"loop_regime": "invalid"},
        {"injection_type": "invalid"},
        {"pv_horizon": 0},
        {"pv_horizon": 5},
        {"hl_gauss_bins": 1},
        {"hl_gauss_sigma": 0.0},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"qk_clip_tau": 0.0},
        {"n_prelude": -1},
        {"n_core": 0},
        {"n_coda": -1},
        {"default_loops": 0},
        {"default_loops": 100, "max_loops": 64},
        {"bptt_k": 0},
        {"mor_schedule": ()},
        {"mor_schedule": (64, 0)},
        {"mor_schedule": (65,)},
    ],
)
def test_config_validation_errors(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        get_config("tiny_test", **kwargs)


def test_estimate_flops_per_pos_dense_and_looped() -> None:
    dense = get_config("tiny_test")
    d = dense.d_model
    block_params = 4 * d * d + 3 * d * dense.d_ff
    expected_train = 6.0 * (dense.n_layers * block_params) * 64.0 * 1.09
    expected_infer = 2.0 * (dense.n_layers * block_params) * 64.0 * 1.09

    assert estimate_flops_per_pos(dense, training=True) == pytest.approx(expected_train)
    assert estimate_flops_per_pos(dense, training=False) == pytest.approx(expected_infer)
    assert estimate_flops_per_pos(dense, training=True) == pytest.approx(
        3.0 * estimate_flops_per_pos(dense, training=False)
    )

    looped = get_config("loop_tiny_test")
    f_default = estimate_flops_per_pos(looped, training=True)
    f_explicit = estimate_flops_per_pos(looped, num_loops=looped.default_loops, training=True)
    f_double = estimate_flops_per_pos(looped, num_loops=looped.default_loops * 2, training=True)
    assert f_default == pytest.approx(f_explicit)
    assert f_double > f_default

    with pytest.raises(ValueError, match="num_loops"):
        estimate_flops_per_pos(looped, num_loops=0)


# =============================================================================
# 2. move_vocab.py
# =============================================================================


def test_move_vocab_sizes_structure_and_sha256() -> None:
    assert VOCAB_SIZE == 1968
    assert CANONICAL_ACTIVE_SIZE == 1880
    assert LC0_COMPACT_SIZE == 1858
    assert len(IDX_TO_MOVE) == 1968
    assert len(MOVE_TO_IDX) == 1968
    assert len(set(IDX_TO_MOVE)) == 1968
    assert len(LC0_COMPACT_INDICES) == 1858

    # Breakdown: 1792 non-promo + 88 White promos + 88 Black promos
    assert all(len(m) == 4 for m in IDX_TO_MOVE[:1792])
    assert all(len(m) == 5 and m[1] == "7" and m[3] == "8" for m in IDX_TO_MOVE[1792:1880])
    assert all(len(m) == 5 and m[1] == "2" and m[3] == "1" for m in IDX_TO_MOVE[1880:1968])

    # LC0 compact subset excludes Black promos and White queen promos
    assert all(0 <= idx < CANONICAL_ACTIVE_SIZE for idx in LC0_COMPACT_INDICES)
    assert all(
        not (len(IDX_TO_MOVE[i]) == 5 and IDX_TO_MOVE[i][4] == "q") for i in LC0_COMPACT_INDICES
    )
    underpromos = [IDX_TO_MOVE[i] for i in LC0_COMPACT_INDICES if len(IDX_TO_MOVE[i]) == 5]
    assert len(underpromos) == 66

    # Precomputed square/promo decompositions match UCI strings
    for idx, uci in enumerate(IDX_TO_MOVE):
        from_sq = chess.parse_square(uci[:2])
        to_sq = chess.parse_square(uci[2:4])
        assert MOVE_FROM_SQ[idx] == from_sq
        assert MOVE_TO_SQ[idx] == to_sq
        if len(uci) == 5:
            assert MOVE_PROMO_SLOT[idx] == {"q": 0, "r": 1, "b": 2, "n": 3}[uci[4]]
        else:
            assert MOVE_PROMO_SLOT[idx] == -1

    # Deterministic SHA-256 stability
    digest = vocab_sha256()
    assert len(digest) == 64
    assert digest == vocab_sha256()
    expected_digest = hashlib.sha256("\n".join(IDX_TO_MOVE).encode("utf-8")).hexdigest()
    assert digest == expected_digest


def test_flip_move_uci_involution_and_unflip() -> None:
    assert flip_move_uci("e2e4") == "e7e5"
    assert flip_move_uci("g1f3") == "g8f6"
    assert flip_move_uci("a7a8q") == "a2a1q"
    assert flip_move_uci("h2g1n") == "h7g8n"

    # Involution across all 1,968 moves and closure within MOVE_TO_IDX
    for uci in IDX_TO_MOVE:
        flipped = flip_move_uci(uci)
        assert flipped in MOVE_TO_IDX
        assert flip_move_uci(flipped) == uci

    assert unflip_move("e2e4", is_black_turn=False) == "e2e4"
    assert unflip_move("e2e4", is_black_turn=True) == "e7e5"

    with pytest.raises(ValueError, match="Invalid UCI move"):
        flip_move_uci("e2")
    with pytest.raises(ValueError, match="Invalid UCI move"):
        flip_move_uci("e2e4qq")


def test_legal_move_mask_gate_d4() -> None:
    # Startpos (20 legal moves)
    start = chess.Board()
    mask_start = legal_move_mask(start, flipped=True)
    assert mask_start.shape == (VOCAB_SIZE,)
    assert mask_start.dtype == np.bool_
    assert int(mask_start.sum()) == 20
    assert {IDX_TO_MOVE[i] for i in np.flatnonzero(mask_start)} == {
        m.uci() for m in start.legal_moves
    }

    # Kiwipete (48 legal moves)
    kiwipete = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    mask_kiwi = legal_move_mask(kiwipete, flipped=True)
    assert int(mask_kiwi.sum()) == 48
    assert {IDX_TO_MOVE[i] for i in np.flatnonzero(mask_kiwi)} == {
        m.uci() for m in kiwipete.legal_moves
    }

    # White promotion position
    white_promo = chess.Board("8/P7/8/8/8/8/k7/4K3 w - - 0 1")
    mask_wp = legal_move_mask(white_promo, flipped=True)
    for promo in ("a7a8q", "a7a8r", "a7a8b", "a7a8n"):
        assert mask_wp[MOVE_TO_IDX[promo]]

    # Black-to-move promotion position (flipped vs unflipped)
    black_promo = chess.Board("4k3/7K/8/8/8/8/p7/8 b - - 0 1")
    mask_bp_flipped = legal_move_mask(black_promo, flipped=True)
    mask_bp_raw = legal_move_mask(black_promo, flipped=False)
    assert (
        int(mask_bp_flipped.sum()) == int(mask_bp_raw.sum()) == len(list(black_promo.legal_moves))
    )
    assert np.all(np.flatnonzero(mask_bp_flipped) < CANONICAL_ACTIVE_SIZE)
    for promo in ("a7a8q", "a7a8r", "a7a8b", "a7a8n"):
        assert mask_bp_flipped[MOVE_TO_IDX[promo]]
    for promo in ("a2a1q", "a2a1r", "a2a1b", "a2a1n"):
        assert mask_bp_raw[MOVE_TO_IDX[promo]]


# =============================================================================
# 3. board_encoding.py
# =============================================================================


def test_encode_fen_mode0_white_and_black_flip() -> None:
    start_fen = chess.STARTING_FEN
    planes = encode_fen_mode0(start_fen, flip_if_black=True)
    assert planes.shape == (NUM_SQUARES, NUM_PLANES)
    assert planes.dtype == np.float32

    # White king on e1 (sq 4, plane 5), Black king on e8 (sq 60, plane 11)
    assert planes[chess.E1, 5] == 1.0
    assert planes[chess.E8, 11] == 1.0
    # White pawns on rank 2 (squares 8..15, plane 0)
    assert np.all(planes[8:16, 0] == 1.0)
    # Mode 0 copies ply 0 pieces across all 7 history slots
    for k in range(7):
        start = 13 + k * 12
        np.testing.assert_array_equal(planes[:, start : start + 12], planes[:, 0:12])
    # Repetition planes all 0, castling all 1, stm=0, rule50=0, history_valid=0
    assert np.all(planes[:, 97:105] == 0.0)
    assert np.all(planes[:, 105:109] == 1.0)
    assert np.all(planes[:, 109] == 0.0)
    assert np.all(planes[:, 110] == 0.0)
    assert np.all(planes[:, 111] == 0.0)

    # Black to move with EP square e3, asymmetric castling Kq, halfmove=150 (clamped to 1.0)
    fen_b = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b Kq e3 150 1"
    pb_flip = encode_fen_mode0(fen_b, flip_if_black=True)
    pb_raw = encode_fen_mode0(fen_b, flip_if_black=False)

    # When flipped, Black king e8 -> e1 (sq 4) as OWN king (plane 5)
    assert pb_flip[chess.E1, 5] == 1.0
    assert pb_flip[chess.E8, 11] == 1.0
    # EP square e3 (sq 20) flips to e6 (sq 44)
    assert pb_flip[chess.E6, 12] == 1.0
    assert pb_raw[chess.E3, 12] == 1.0
    # Castling Kq: for Black POV own_K=0, own_Q=1, opp_K=1, opp_Q=0
    assert np.all(pb_flip[:, 105] == 0.0)
    assert np.all(pb_flip[:, 106] == 1.0)
    assert np.all(pb_flip[:, 107] == 1.0)
    assert np.all(pb_flip[:, 108] == 0.0)
    # Original STM = 1.0, rule50 clamped to 1.0
    assert np.all(pb_flip[:, 109] == 1.0)
    assert np.all(pb_flip[:, 110] == pytest.approx(1.0))

    # Equivariance with vertical_flip_board_tensor
    np.testing.assert_allclose(vertical_flip_board_tensor(pb_raw), pb_flip)

    with pytest.raises(ValueError, match="at least 4 fields"):
        encode_fen_mode0("8/8/8/8/8/8/8/8 w")
    with pytest.raises(ValueError, match="Invalid piece character"):
        encode_fen_mode0("8/8/8/4X3/8/8/8/8 w - - 0 1")


def test_encode_history_mode1_repetitions_and_dropout() -> None:
    with pytest.raises(ValueError, match="at least one"):
        encode_history_mode1([])

    # Build a 9-ply sequence with 3-fold repetition of start position:
    # Nf3 Nf6 Ng1 Ng8 Nf3 Nf6 Ng1 Ng8 (plus an EP check beforehand)
    board = chess.Board()
    boards = [board.copy()]
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"):
        board.push_uci(uci)
        boards.append(board.copy())

    planes = encode_history_mode1(boards, flip_if_black=True, history_dropout_p=0.0)
    assert planes.shape == (NUM_SQUARES, NUM_PLANES)
    # History valid mask = 1.0
    assert np.all(planes[:, 111] == 1.0)
    # Current position seen 3 times -> planes 97 and 98 both 1.0
    assert np.all(planes[:, 97] == 1.0)
    assert np.all(planes[:, 98] == 1.0)
    # Historical ply t=-1 (after 7th move Ng1, before Ng8) was seen twice -> plane 99 == 1.0
    assert np.all(planes[:, 99] == 1.0)
    # Past ply t=-1 had Black knight on f6 (opp knight = plane 7 in White POV)
    assert planes[chess.F6, 13 + 7] == 1.0
    assert planes[chess.G8, 13 + 7] == 0.0

    # Test EP square in Mode 1 with Black to move
    b_ep = chess.Board()
    b_ep_hist = [b_ep.copy()]
    b_ep.push_uci("e2e4")
    b_ep_hist.append(b_ep.copy())
    p_ep = encode_history_mode1(b_ep_hist, flip_if_black=True)
    assert p_ep[chess.E6, 12] == 1.0
    assert np.all(p_ep[:, 109] == 1.0)
    # Missing history slots (t=-2..-7) remain zero
    assert np.all(p_ep[:, 25:97] == 0.0)

    # History dropout p=1.0 falls back to Mode 0
    rng = np.random.default_rng(42)
    dropped = encode_history_mode1(boards, flip_if_black=True, history_dropout_p=1.0, rng=rng)
    expected_mode0 = encode_fen_mode0(boards[-1].fen(), flip_if_black=True)
    np.testing.assert_allclose(dropped, expected_mode0)


def test_vertical_flip_board_tensor_batch_and_errors() -> None:
    p1 = encode_fen_mode0(chess.STARTING_FEN)
    p2 = encode_fen_mode0(
        "r3k2r/pppppppp/8/8/4P3/8/PPPP1PPP/R3K2R b Kq e3 12 1", flip_if_black=False
    )
    batch = np.stack([p1, p2], axis=0)
    flipped_twice = vertical_flip_board_tensor(vertical_flip_board_tensor(batch))
    np.testing.assert_allclose(flipped_twice, batch)

    with pytest.raises(ValueError, match="Expected shape"):
        vertical_flip_board_tensor(np.zeros((64, 10), dtype=np.float32))


def _pack_fen_to_chesspos64(fen: str, rep_count: int = 0) -> tuple[np.ndarray, int, int, int]:
    """Pack a FEN into ChessPos64 fields (board_nibbles, meta_flags, ep_square, rule50)."""
    planes = encode_fen_mode0(fen, flip_if_black=True)
    sq_codes = np.zeros(64, dtype=np.uint8)
    for sq in range(64):
        nz = np.flatnonzero(planes[sq, 0:12])
        if len(nz) == 1:
            sq_codes[sq] = int(nz[0]) + 1
    nibbles = (sq_codes[0::2] | (sq_codes[1::2] << 4)).astype(np.uint8)

    flags = 0
    for i in range(4):
        if planes[0, 105 + i] > 0.5:
            flags |= 1 << i
    if planes[0, 109] > 0.5:
        flags |= 1 << 4
    flags |= (rep_count & 0x03) << 5

    ep_nz = np.flatnonzero(planes[:, 12])
    ep_sq = int(ep_nz[0]) if len(ep_nz) == 1 else 255

    parts = fen.split()
    rule50 = int(parts[4]) if len(parts) >= 5 else 0
    return nibbles, flags, ep_sq, rule50


def test_unpack_chesspos64_to_planes_parity() -> None:
    fens = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w Kq - 45 12",
        "8/8/8/3k4/8/3K4/8/8 b - - 130 80",
    ]
    packed = [_pack_fen_to_chesspos64(f, rep_count=0) for f in fens]
    nibbles = torch.tensor(np.stack([p[0] for p in packed]), dtype=torch.uint8)
    flags = torch.tensor([p[1] for p in packed], dtype=torch.uint8)
    ep = torch.tensor([p[2] for p in packed], dtype=torch.uint8)
    r50 = torch.tensor([p[3] for p in packed], dtype=torch.uint8)

    unpacked = unpack_chesspos64_to_planes(nibbles, flags, ep, r50)
    assert unpacked.shape == (len(fens), NUM_SQUARES, NUM_PLANES)
    assert unpacked.dtype == torch.float32

    for i, fen in enumerate(fens):
        expected = encode_fen_mode0(fen, flip_if_black=True)
        np.testing.assert_allclose(unpacked[i].numpy(), expected, atol=1e-6)

    # Repetition bits 5..6
    n0, f0, e0, r0 = _pack_fen_to_chesspos64(chess.STARTING_FEN, rep_count=2)
    u_rep = unpack_chesspos64_to_planes(
        torch.tensor(n0[None, :], dtype=torch.uint8),
        torch.tensor([f0], dtype=torch.uint8),
        torch.tensor([e0], dtype=torch.uint8),
        torch.tensor([r0], dtype=torch.uint8),
    )
    assert torch.all(u_rep[0, :, 97] == 1.0)
    assert torch.all(u_rep[0, :, 98] == 1.0)

    with pytest.raises(ValueError, match="Expected board_nibbles shape"):
        unpack_chesspos64_to_planes(
            torch.zeros((2, 16), dtype=torch.uint8),
            torch.zeros(2, dtype=torch.uint8),
            torch.full((2,), 255, dtype=torch.uint8),
            torch.zeros(2, dtype=torch.uint8),
        )


def test_canonical_leakage_keys() -> None:
    # With castling rights -> 2 keys (base + vertical color flip), normalized castling order
    fen_castle = "r3k2r/8/8/8/8/8/8/R3K2R w qK - 0 1"
    keys_castle = canonical_leakage_keys(fen_castle)
    assert len(keys_castle) == 2
    assert "r3k2r/8/8/8/8/8/8/R3K2R w Kq -" in keys_castle
    assert "r3k2r/8/8/8/8/8/8/R3K2R b Qk -" in keys_castle

    # Without castling rights + asymmetric pieces & EP -> 4 distinct keys
    fen_nocastle = "4k3/8/8/8/pP6/8/8/6K1 b - b3 0 1"
    keys_nc = canonical_leakage_keys(fen_nocastle)
    assert len(keys_nc) == 4
    assert "4k3/8/8/8/pP6/8/8/6K1 b - b3" in keys_nc
    assert "6k1/8/8/Pp6/8/8/8/4K3 w - b6" in keys_nc
    assert "3k4/8/8/8/6Pp/8/8/1K6 b - g3" in keys_nc
    assert "1k6/8/8/6pP/8/8/8/3K4 w - g6" in keys_nc

    # Without castling rights and without EP square
    keys_no_ep = canonical_leakage_keys("4k3/8/8/8/8/8/8/6K1 w - - 0 1")
    assert len(keys_no_ep) == 4
    assert "3k4/8/8/8/8/8/8/1K6 w - -" in keys_no_ep

    with pytest.raises(ValueError, match="at least 4 fields"):
        canonical_leakage_keys("8/8/8/8 w")


# =============================================================================
# 4. smolgen.py
# =============================================================================


def test_rmsnorm_smolgen_gab_static_and_attention() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(16)
    x = torch.randn(2, 64, 16)
    y = norm(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)

    # SmolgenBias full (64) and truncated (16)
    smolgen = SmolgenBias(d_model=32, n_heads=4, c_h=4, d_g=16, d_p=16, seq_len=64)
    shared = nn.Linear(16, 4096, bias=False)
    h64 = torch.randn(2, 64, 32, requires_grad=True)
    b64 = smolgen(h64, shared)
    assert b64.shape == (2, 4, 64, 64)
    b64.sum().backward()
    assert h64.grad is not None and shared.weight.grad is not None

    h16 = torch.randn(2, 16, 32)
    b16 = smolgen(h16, shared)
    assert b16.shape == (2, 4, 16, 16)

    # GeometricAttentionBias: translation invariance + truncation
    gab = GeometricAttentionBias(n_heads=4)
    with torch.no_grad():
        gab.rel_table.copy_(torch.randn(4, 15, 15))
    gb64 = gab(seq_len=64)
    gb16 = gab(seq_len=16)
    assert gb64.shape == (1, 4, 64, 64)
    assert gb16.shape == (1, 4, 16, 16)
    # Offset (a1->b2) == (b2->c3) == (+1 rank, +1 file)
    torch.testing.assert_close(gb64[0, :, chess.A1, chess.B2], gb64[0, :, chess.B2, chess.C3])

    # StaticBias64
    sb = StaticBias64(n_heads=4)
    assert sb(64).shape == (1, 4, 64, 64)
    assert sb(16).shape == (1, 4, 16, 16)

    # attention_with_bias: None bias, (B,H,S,S) bias, training dropout, max_attn_logit accuracy
    q = torch.randn(2, 4, 64, 8)
    k = torch.randn(2, 4, 64, 8)
    v = torch.randn(2, 4, 64, 8)
    out_none, max_logit = attention_with_bias(q, k, v, bias=None, dropout_p=0.1, training=False)
    expected_max = (torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(8)).amax()
    assert out_none.shape == q.shape
    assert max_logit.requires_grad is False
    torch.testing.assert_close(max_logit, expected_max)

    out_bias, _ = attention_with_bias(q, k, v, bias=gb64, dropout_p=0.1, training=True)
    assert out_bias.shape == q.shape


# =============================================================================
# 5. heads.py
# =============================================================================


def test_cp_to_win_prob_and_hl_gauss_targets() -> None:
    # Scalar matches win_prob_from_cp / 100.0
    assert cp_to_win_prob_01(0.0) == pytest.approx(0.5)
    for cp in (-1200.0, -300.0, -50.0, 75.0, 450.0, 1500.0):
        assert cp_to_win_prob_01(cp) == pytest.approx(win_prob_from_cp(cp) / 100.0)
    assert cp_to_win_prob_01(31000.0) == 1.0
    assert cp_to_win_prob_01(-31000.0) == 0.0
    assert cp_to_win_prob_01(0.0, mate=3) == 1.0
    assert cp_to_win_prob_01(0.0, mate=-1) == 0.0

    # Vectorized tensor parity
    cps = torch.tensor([-32000.0, -500.0, 0.0, 350.0, 32000.0])
    wp_t = cp_to_win_prob_01(cps)
    assert isinstance(wp_t, torch.Tensor)
    expected_t = torch.tensor([cp_to_win_prob_01(float(c)) for c in cps])
    torch.testing.assert_close(wp_t, expected_t, atol=1e-5, rtol=1e-5)

    # HL-Gauss targets
    probs = hl_gauss_targets(
        torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]), num_bins=64, sigma=0.75 / 64
    )
    assert probs.shape == (5, 64)
    assert torch.all(probs >= 0.0)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(5), atol=1e-5, rtol=1e-5)
    centers = (torch.arange(64, dtype=torch.float32) + 0.5) / 64.0
    means = (probs * centers).sum(dim=-1)
    assert abs(float(means[2]) - 0.5) < 1e-3


def test_individual_heads_and_halting_gate() -> None:
    torch.manual_seed(1)
    h = torch.randn(3, 64, 64, requires_grad=True)

    sp_head = SpatialUnsharedPolicyHead(d_model=64)
    sp_logits = sp_head(h)
    assert sp_logits.shape == (3, VOCAB_SIZE)

    lc0_head = Lc0AttentionPolicyHead(d_model=64, d_policy=32)
    lc0_logits = lc0_head(h)
    assert lc0_logits.shape == (3, VOCAB_SIZE)

    val_head = HLGaussWDLValueHead(d_model=64, hl_gauss_bins=64, seq_len=64, trunk_dim=64)
    hl_logits, wdl_logits, trunk = val_head(h)
    assert hl_logits.shape == (3, 64)
    assert wdl_logits.shape == (3, 3)
    assert trunk.shape == (3, 64)

    mlh_head = MovesLeftHead(in_dim=64)
    assert mlh_head(trunk).shape == (3, 1)

    pv_head = MultiPlyPVHead(d_model=64, pv_horizon=3)
    assert pv_head(h).shape == (3, 3, 2, 64)

    # LearnedHaltingGate: single-step, list trajectory, and stacked tensor trajectory
    gate = LearnedHaltingGate(d_model=64)
    haz_single, surv_single = gate(h)
    assert haz_single.shape == (3, 1)
    assert surv_single.shape == (3, 1)
    torch.testing.assert_close(haz_single + surv_single, torch.ones_like(haz_single))

    traj_list = [torch.randn(3, 64, 64) for _ in range(4)]
    traj_stacked = torch.stack(traj_list, dim=1)
    hp_list, sp_list = gate(traj_list)
    hp_stack, sp_stack = gate(traj_stacked)
    torch.testing.assert_close(hp_list, hp_stack)
    torch.testing.assert_close(sp_list, sp_stack)
    assert hp_stack.shape == (3, 4)
    torch.testing.assert_close(hp_stack.sum(dim=1), torch.ones(3), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sp_stack[:, -1], torch.zeros(3))
    assert torch.all((hp_stack >= 0.0) & (hp_stack <= 1.0))


def test_chess_multitask_loss_hard_soft_and_masking() -> None:
    torch.manual_seed(2)
    cfg = get_config("tiny_test")
    heads = ChessOutputHeads(cfg)
    loss_fn = ChessMultiTaskLoss(cfg)

    h = torch.randn(4, 64, cfg.d_model, requires_grad=True)
    outputs = heads(h)

    # 1. Hard policy + cp_eval + WDL + mixed valid/masked MLH & PV
    targets_hard = {
        "target_move": torch.tensor([0, 10, 100, 1800]),
        "cp_eval": torch.tensor([-500.0, 0.0, 250.0, 32000.0]),
        "wdl_targets": torch.tensor(
            [
                [0.0, 0.2, 0.8],
                [0.2, 0.6, 0.2],
                [0.7, 0.2, 0.1],
                [1.0, 0.0, 0.0],
            ]
        ),
        "mlh_plies": torch.tensor([20, 255, -1, 80]),
        "pv_moves": torch.tensor(
            [
                [0, 15, 65535],
                [65535, 65535, 65535],
                [42, -1, 100],
                [5, 6, 7],
            ]
        ),
    }
    res_hard = loss_fn(outputs, targets_hard)
    expected_total = (
        res_hard["policy_loss"]
        + loss_fn.lambda_hl * res_hard["hl_gauss_loss"]
        + loss_fn.lambda_wdl * res_hard["wdl_loss"]
        + loss_fn.lambda_mlh * res_hard["mlh_loss"]
        + loss_fn.lambda_pv * res_hard["pv_loss"]
    )
    torch.testing.assert_close(res_hard["loss"], expected_total)
    assert all(torch.isfinite(v) and float(v.detach()) > 0.0 for v in res_hard.values())
    res_hard["loss"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # 2. Soft policy + win_prob_01 + all-masked MLH & PV
    soft_p = torch.softmax(torch.randn(4, VOCAB_SIZE), dim=-1)
    targets_soft = {
        "soft_policy_targets": soft_p,
        "win_prob_01": torch.tensor([0.1, 0.5, 0.8, 0.99]),
        "mlh_plies": torch.tensor([255, 255, -1, 255]),
        "pv_moves": torch.full((4, 3), 65535),
    }
    res_soft = loss_fn(outputs, targets_soft)
    assert float(res_soft["policy_loss"].detach()) > 0.0
    assert float(res_soft["hl_gauss_loss"].detach()) > 0.0
    assert float(res_soft["wdl_loss"].detach()) == 0.0
    assert float(res_soft["mlh_loss"].detach()) == 0.0
    assert float(res_soft["pv_loss"].detach()) == 0.0

    # 3. Empty targets -> all zeros
    res_empty = loss_fn(outputs, {})
    assert float(res_empty["loss"]) == 0.0


# =============================================================================
# 6. model.py
# =============================================================================


def test_embedder_swiglu_and_standalone_block() -> None:
    torch.manual_seed(3)
    cfg = get_config("tiny_test", use_qk_norm=False)
    embedder = DualModeBoardEmbedder(cfg)
    x = torch.randn(2, 64, 112)
    h = embedder(x)
    assert h.shape == (2, 64, cfg.d_model)
    assert embedder(x[:, :16, :]).shape == (2, 16, cfg.d_model)

    ffn = SwiGLU(cfg.d_model, cfg.d_ff)
    assert ffn(h).shape == h.shape

    # Standalone ChessBlock owns its own smolgen proj when shared_smolgen_proj=None
    block = ChessBlock(cfg, layer_depth=2, shared_smolgen_proj=None)
    assert block._owned_smolgen_proj is not None
    assert block.q_norm is None and block.k_norm is None
    out, max_logit = block(h)
    assert out.shape == h.shape
    assert max_logit.ndim == 0

    # Error if shared ref is cleared
    block._shared_smolgen_ref = (None,)
    with pytest.raises(RuntimeError, match="shared_smolgen_proj"):
        block(h)


@pytest.mark.parametrize("policy_head_type", ["spatial_unshared", "lc0_attn"])
@pytest.mark.parametrize("bias_type", ["smolgen", "smolgen_gab", "gab", "bias64"])
def test_chess_transformer_forward_features_and_grad_flow(
    policy_head_type: str,
    bias_type: str,
) -> None:
    torch.manual_seed(4)
    cfg = get_config(
        "tiny_test",
        policy_head_type=policy_head_type,
        bias_type=bias_type,
    )
    model = ChessTransformer(cfg)
    loss_fn = ChessMultiTaskLoss(cfg)

    # Shared smolgen projection appears at most once in state_dict
    smolgen_proj_keys = [k for k in model.state_dict() if "shared_smolgen_proj" in k]
    if bias_type in ("smolgen", "smolgen_gab"):
        assert smolgen_proj_keys == ["shared_smolgen_proj.weight"]
    else:
        assert smolgen_proj_keys == []

    x = torch.randn(2, 64, 112)
    outputs, features = model.forward_features(x)
    assert len(features) == cfg.n_layers
    assert all(f.shape == (2, 64, cfg.d_model) for f in features)
    assert outputs["policy_logits"].shape == (2, VOCAB_SIZE)
    assert outputs["hl_gauss_logits"].shape == (2, cfg.hl_gauss_bins)
    assert outputs["wdl_logits"].shape == (2, 3)
    assert outputs["mlh"].shape == (2, 1)
    assert outputs["pv_logits"].shape == (2, cfg.pv_horizon, 2, 64)
    assert outputs["layer_max_attn_logits"].shape == (cfg.n_layers,)
    torch.testing.assert_close(outputs["max_attn_logit"], outputs["layer_max_attn_logits"].amax())

    # forward() matches forward_features()[0]
    model.eval()
    with torch.no_grad():
        out_fwd = model(x)
        out_feat, _ = model.forward_features(x)
    torch.testing.assert_close(out_fwd["policy_logits"], out_feat["policy_logits"])

    # Full backward gradient flow across all trainable parameters
    model.train()
    outputs = model(x)
    targets = {
        "target_move": torch.tensor([12, 1805]),
        "cp_eval": torch.tensor([100.0, -200.0]),
        "wdl_targets": torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.3, 0.6]]),
        "mlh_plies": torch.tensor([30, 55]),
        "pv_moves": torch.tensor([[12, 34, 56], [78, 90, 110]]),
    }
    losses = loss_fn(outputs, targets)
    losses["loss"].backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_parameter_count_trainable_only() -> None:
    model = ChessTransformer(get_config("tiny_test"))
    total = model.parameter_count(trainable_only=False)
    assert total == model.parameter_count(trainable_only=True)
    assert total > 0

    model.embedder.pos_emb.weight.requires_grad_(False)
    frozen_numel = model.embedder.pos_emb.weight.numel()
    assert model.parameter_count(trainable_only=True) == total - frozen_numel


# =============================================================================
# 7. muon.py
# =============================================================================


@pytest.mark.parametrize("shape", [(16, 16), (8, 24), (24, 8)])
def test_zeropower_via_newtonschulz5_shapes_and_orthogonality(shape: tuple[int, int]) -> None:
    torch.manual_seed(5)
    g = torch.randn(*shape, dtype=torch.float32)
    out = zeropower_via_newtonschulz5(g, steps=5)
    assert out.shape == shape
    assert out.dtype == g.dtype
    assert torch.isfinite(out).all()

    # Undo RMS scale: 5-step quintic NS5 (3.4445, -4.7750, 2.0315) maps singular values into ~[0.5, 1.3]
    m, n = shape
    rms_scale = 0.2 * math.sqrt(max(m, n))
    u = out / rms_scale
    gram = u @ u.T if m <= n else u.T @ u
    diag = torch.diagonal(gram)
    off_diag = gram - torch.diag(diag)
    assert torch.all((diag > 0.45) & (diag < 1.35))
    assert float(off_diag.abs().max()) < 0.25


def test_zeropower_validation_errors() -> None:
    with pytest.raises(ValueError, match="2D tensor"):
        zeropower_via_newtonschulz5(torch.randn(4, 4, 4))
    with pytest.raises(ValueError, match="steps"):
        zeropower_via_newtonschulz5(torch.randn(4, 4), steps=0)


def test_muon_and_normuon_optimizers() -> None:
    torch.manual_seed(6)
    p1 = nn.Parameter(torch.randn(8, 12))
    p_no_grad = nn.Parameter(torch.randn(8, 12))

    # Validation errors
    with pytest.raises(ValueError, match="learning rate"):
        Muon([p1], lr=-1e-3)
    with pytest.raises(ValueError, match="momentum"):
        Muon([p1], momentum=1.0)
    with pytest.raises(ValueError, match="weight_decay"):
        Muon([p1], weight_decay=-0.1)

    # Muon step with closure, nesterov=False, and weight_decay=0.0
    opt = Muon([p1, p_no_grad], lr=0.05, momentum=0.9, nesterov=False, weight_decay=0.0)
    before_p1 = p1.detach().clone()
    before_ng = p_no_grad.detach().clone()

    def closure() -> float:
        opt.zero_grad()
        loss = (p1**2).sum()
        loss.backward()
        return float(loss.item())

    loss_val = opt.step(closure=closure)
    assert loss_val is not None and loss_val > 0.0
    assert not torch.allclose(p1, before_p1)
    torch.testing.assert_close(p_no_grad, before_ng)

    # 1D parameter grad raises ValueError
    p1d = nn.Parameter(torch.randn(8))
    p1d.grad = torch.randn(8)
    opt_1d = Muon([p1d])
    with pytest.raises(ValueError, match="only supports 2D"):
        opt_1d.step()

    # NorMuon equalizes row RMS while preserving overall RMS
    normuon = NorMuon([nn.Parameter(torch.randn(8, 12))])
    raw_update = torch.randn(8, 12) * torch.arange(1, 9, dtype=torch.float32).unsqueeze(-1)
    normed = normuon._post_orthogonalize(raw_update)
    row_rms = normed.pow(2).mean(dim=-1).sqrt()
    total_rms = raw_update.pow(2).mean().sqrt()
    torch.testing.assert_close(
        row_rms, torch.full_like(row_rms, float(total_rms)), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("use_normuon", [False, True])
@pytest.mark.parametrize("muon_smolgen", [False, True])
def test_build_hybrid_optimizer_gate_k4(use_normuon: bool, muon_smolgen: bool) -> None:
    torch.manual_seed(7)
    model = ChessTransformer(get_config("tiny_test"))
    # Freeze one parameter to confirm frozen params are excluded
    model.embedder.pos_emb.weight.requires_grad_(False)

    opt = build_hybrid_optimizer(
        model,
        lr_muon=0.02,
        lr_adamw=3e-4,
        use_normuon=use_normuon,
        muon_smolgen=muon_smolgen,
    )
    assert isinstance(opt, HybridOptimizer)
    assert opt.muon is not None and opt.adamw is not None
    assert isinstance(opt.muon, NorMuon if use_normuon else Muon)

    # Gate K4: 100% completeness & 0% overlap across all trainable parameters
    expected_ids = {id(p) for p in model.parameters() if p.requires_grad}
    muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
    adamw_ids = {id(p) for g in opt.adamw.param_groups for p in g["params"]}

    assert muon_ids.isdisjoint(adamw_ids)
    assert (muon_ids | adamw_ids) == expected_ids
    assert sum(len(g["params"]) for g in opt.param_groups) == len(expected_ids)

    # Verify specific parameter routing
    assert id(model.blocks[0].qkv_proj.weight) in muon_ids
    assert id(model.blocks[0].o_proj.weight) in muon_ids
    assert id(model.blocks[0].ffn.w_gate.weight) in muon_ids
    assert id(model.embedder.proj.weight) in adamw_ids
    assert id(model.shared_smolgen_proj.weight) in adamw_ids
    assert id(model.heads.policy_head.weight) in adamw_ids

    smolgen_compress_id = id(model.blocks[0].smolgen.compress.weight)
    if muon_smolgen:
        assert smolgen_compress_id in muon_ids
    else:
        assert smolgen_compress_id in adamw_ids

    # Check AdamW group weight decay separation
    group_map = {g["group_name"]: g for g in opt.adamw.param_groups}
    assert group_map["heads"]["weight_decay"] == pytest.approx(0.01)
    assert group_map["embed_norm_small"]["weight_decay"] == 0.0

    # End-to-end zero_grad + step (with closure) + state_dict round-trip
    x = torch.randn(2, 64, 112)

    def closure() -> float:
        opt.zero_grad()
        out = model(x)
        loss = out["policy_logits"].pow(2).mean() + out["wdl_logits"].pow(2).mean()
        loss.backward()
        return float(loss.item())

    loss_val = opt.step(closure=closure)
    assert loss_val is not None and loss_val > 0.0

    sd = opt.state_dict()
    assert sd["muon"] is not None and sd["adamw"] is not None
    opt.load_state_dict(sd)


def test_build_hybrid_optimizer_single_group_models() -> None:
    # Model with only 1D params -> muon is None
    only_1d = RMSNorm(16)
    opt_1d = build_hybrid_optimizer(only_1d)
    assert opt_1d.muon is None
    assert opt_1d.adamw is not None
    assert opt_1d.state_dict()["muon"] is None

    # Model with only a single 2D hidden linear (no bias) -> adamw is None
    only_2d = nn.Linear(16, 16, bias=False)
    opt_2d = build_hybrid_optimizer(only_2d)
    assert opt_2d.muon is not None
    assert opt_2d.adamw is None
    assert opt_2d.state_dict()["adamw"] is None


def test_apply_qk_clip_rescaling_and_noop() -> None:
    torch.manual_seed(8)
    model = ChessTransformer(get_config("tiny_test"))
    d = model.config.d_model
    qk_rows = 2 * d

    # Snapshot weights before clipping
    w0_before = model.blocks[0].qkv_proj.weight.detach().clone()
    w1_before = model.blocks[1].qkv_proj.weight.detach().clone()

    # No-op when all logits <= tau (including exact boundary == tau)
    clipped_none = apply_qk_clip(model, [50.0, 100.0], tau=100.0)
    assert clipped_none == []
    torch.testing.assert_close(model.blocks[0].qkv_proj.weight, w0_before)
    torch.testing.assert_close(model.blocks[1].qkv_proj.weight, w1_before)

    # Layer 1 exceeds tau=100.0 (s_max=400.0 -> gamma=0.5), Layer 0 untouched
    clipped = apply_qk_clip(model, torch.tensor([80.0, 400.0]), tau=100.0)
    assert clipped == [1]
    torch.testing.assert_close(model.blocks[0].qkv_proj.weight, w0_before)
    torch.testing.assert_close(model.blocks[1].qkv_proj.weight[:qk_rows], w1_before[:qk_rows] * 0.5)
    # V projection rows (last d rows) must be completely untouched
    torch.testing.assert_close(model.blocks[1].qkv_proj.weight[qk_rows:], w1_before[qk_rows:])

    # Also verify qkv_proj with bias is clipped on [:qk_rows] only
    class _WithBiasBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv_proj = nn.Linear(8, 24, bias=True)

    blk = _WithBiasBlock()
    b_before = blk.qkv_proj.bias.detach().clone()
    assert apply_qk_clip(blk, [400.0], tau=100.0) == [0]
    torch.testing.assert_close(blk.qkv_proj.bias[:16], b_before[:16] * 0.5)
    torch.testing.assert_close(blk.qkv_proj.bias[16:], b_before[16:])

    with pytest.raises(ValueError, match="tau must be positive"):
        apply_qk_clip(model, [200.0], tau=0.0)


def test_dense_gab_compact_heads_and_fp32_embed_and_heads_under_bf16_autocast() -> None:
    torch.manual_seed(99)
    cfg = get_config(
        "tiny_test",
        bias_type="gab",
        policy_head_type="lc0_attn",
        policy_head_dim=48,
        value_compress_dim=4,
        value_trunk_dim=64,
        fp32_embed_and_heads=True,
    )
    model = ChessTransformer(cfg)
    assert model.shared_smolgen_proj is None
    assert model.heads.policy_head.d_policy == 48
    assert model.heads.value_head.compress_dim == 4
    assert model.heads.value_head.trunk_dim == 64
    assert model.heads.mlh_head.proj.in_features == 64

    x = torch.randn(2, 64, 112, dtype=torch.float32)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(x)
    for key in ("policy_logits", "hl_gauss_logits", "wdl_logits", "mlh", "pv_logits"):
        assert out[key].dtype == torch.float32
        assert torch.isfinite(out[key]).all()

    # Non-autocast bf16 input also produces FP32 heads
    model.eval()
    with torch.no_grad():
        out_bf16 = model(x.to(torch.bfloat16))
    assert out_bf16["policy_logits"].dtype == torch.float32


def test_hl_gauss_wdl_value_head_fp16_overflow_guard_and_fp32_parity() -> None:
    """High-magnitude FP16 inputs/autocast must not overflow SwiGLU to NaN in HLGaussWDLValueHead."""
    torch.manual_seed(101)
    head = HLGaussWDLValueHead(
        d_model=32, hl_gauss_bins=64, seq_len=64, trunk_dim=64, compress_dim=16
    )
    expected_keys = {
        "compress.weight",
        "w_gate.weight",
        "w_up.weight",
        "w_down.weight",
        "norm.weight",
        "hl_gauss_proj.weight",
        "hl_gauss_proj.bias",
        "wdl_proj.weight",
        "wdl_proj.bias",
    }
    assert set(head.state_dict().keys()) == expected_keys

    # Construct high-magnitude activations whose SwiGLU product exceeds FP16 max (65,504):
    # w_gate(z) ~ 400, w_up(z) ~ 400 -> F.silu(400) * 400 ~ 160,000 > 65,504.
    with torch.no_grad():
        head.compress.weight.fill_(0.5)
        head.w_gate.weight.fill_(0.05)
        head.w_up.weight.fill_(0.05)
        head.w_down.weight.fill_(0.05)
    h_fp32 = torch.full((2, 64, 32), 2.5, dtype=torch.float32)
    h_fp16 = h_fp32.half()

    # Verify the raw FP16 SwiGLU product genuinely overflows FP16 (>65,504 -> inf)
    with torch.no_grad():
        z_raw16 = torch.nn.functional.linear(h_fp16, head.compress.weight.half()).reshape(2, -1)
        g_raw16 = torch.nn.functional.linear(z_raw16, head.w_gate.weight.half())
        u_raw16 = torch.nn.functional.linear(z_raw16, head.w_up.weight.half())
        assert not torch.isfinite(torch.nn.functional.silu(g_raw16) * u_raw16).all()

    # 1. FP32 reference vs explicit float16 input (with FP32 weights)
    with torch.no_grad():
        hl_ref, wdl_ref, trunk_ref = head(h_fp32)
        hl_16, wdl_16, trunk_16 = head(h_fp16)

    for t in (hl_ref, wdl_ref, trunk_ref, hl_16, wdl_16, trunk_16):
        assert t.dtype == torch.float32
        assert torch.isfinite(t).all()
    torch.testing.assert_close(hl_16, hl_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(wdl_16, wdl_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(trunk_16, trunk_ref, atol=1e-4, rtol=1e-4)

    # 2. Active CPU FP16 autocast must also stay finite and match FP32
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        hl_amp, wdl_amp, trunk_amp = head(h_fp32)
    for t in (hl_amp, wdl_amp, trunk_amp):
        assert t.dtype == torch.float32
        assert torch.isfinite(t).all()
    torch.testing.assert_close(wdl_amp, wdl_ref, atol=1e-5, rtol=1e-5)

    # 3. Explicitly .half() weights + .half() input + MovesLeftHead stays finite and dtype-safe
    head_half = HLGaussWDLValueHead(
        d_model=32, hl_gauss_bins=64, seq_len=64, trunk_dim=64, compress_dim=16
    )
    head_half.load_state_dict(head.state_dict())
    head_half = head_half.half()
    mlh_half = MovesLeftHead(in_dim=64).half()
    with torch.no_grad():
        hl_hh, wdl_hh, trunk_hh = head_half(h_fp16)
        mlh_out = mlh_half(trunk_hh)
    assert torch.isfinite(hl_hh).all() and torch.isfinite(wdl_hh).all()
    assert torch.isfinite(mlh_out).all()
    torch.testing.assert_close(wdl_hh, wdl_ref, atol=1e-2, rtol=1e-2)
