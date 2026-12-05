"""Core 64-square bidirectional Chess Transformer package."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # board_encoding
    "NUM_PLANES": ("board_encoding", "NUM_PLANES"),
    "NUM_SQUARES": ("board_encoding", "NUM_SQUARES"),
    "canonical_leakage_keys": ("board_encoding", "canonical_leakage_keys"),
    "encode_fen_mode0": ("board_encoding", "encode_fen_mode0"),
    "encode_history_mode1": ("board_encoding", "encode_history_mode1"),
    "unpack_chesspos64_to_planes": ("board_encoding", "unpack_chesspos64_to_planes"),
    "vertical_flip_board_tensor": ("board_encoding", "vertical_flip_board_tensor"),
    # config
    "PRESETS": ("config", "PRESETS"),
    "ChessTransformerConfig": ("config", "ChessTransformerConfig"),
    "estimate_flops_per_pos": ("config", "estimate_flops_per_pos"),
    "get_config": ("config", "get_config"),
    # heads
    "ChessMultiTaskLoss": ("heads", "ChessMultiTaskLoss"),
    "ChessOutputHeads": ("heads", "ChessOutputHeads"),
    "HLGaussWDLValueHead": ("heads", "HLGaussWDLValueHead"),
    "Lc0AttentionPolicyHead": ("heads", "Lc0AttentionPolicyHead"),
    "LearnedHaltingGate": ("heads", "LearnedHaltingGate"),
    "MovesLeftHead": ("heads", "MovesLeftHead"),
    "MultiPlyPVHead": ("heads", "MultiPlyPVHead"),
    "SpatialUnsharedPolicyHead": ("heads", "SpatialUnsharedPolicyHead"),
    "cp_to_win_prob_01": ("heads", "cp_to_win_prob_01"),
    "hl_gauss_targets": ("heads", "hl_gauss_targets"),
    # model
    "ChessBlock": ("model", "ChessBlock"),
    "ChessTransformer": ("model", "ChessTransformer"),
    "DualModeBoardEmbedder": ("model", "DualModeBoardEmbedder"),
    "SwiGLU": ("model", "SwiGLU"),
    # move_vocab
    "CANONICAL_ACTIVE_SIZE": ("move_vocab", "CANONICAL_ACTIVE_SIZE"),
    "IDX_TO_MOVE": ("move_vocab", "IDX_TO_MOVE"),
    "LC0_COMPACT_INDICES": ("move_vocab", "LC0_COMPACT_INDICES"),
    "LC0_COMPACT_SIZE": ("move_vocab", "LC0_COMPACT_SIZE"),
    "MOVE_FROM_SQ": ("move_vocab", "MOVE_FROM_SQ"),
    "MOVE_PROMO_SLOT": ("move_vocab", "MOVE_PROMO_SLOT"),
    "MOVE_TO_IDX": ("move_vocab", "MOVE_TO_IDX"),
    "MOVE_TO_SQ": ("move_vocab", "MOVE_TO_SQ"),
    "VOCAB_SIZE": ("move_vocab", "VOCAB_SIZE"),
    "flip_move_uci": ("move_vocab", "flip_move_uci"),
    "legal_move_mask": ("move_vocab", "legal_move_mask"),
    "unflip_move": ("move_vocab", "unflip_move"),
    "vocab_sha256": ("move_vocab", "vocab_sha256"),
    # muon
    "HybridOptimizer": ("muon", "HybridOptimizer"),
    "Muon": ("muon", "Muon"),
    "NorMuon": ("muon", "NorMuon"),
    "apply_qk_clip": ("muon", "apply_qk_clip"),
    "build_hybrid_optimizer": ("muon", "build_hybrid_optimizer"),
    "zeropower_via_newtonschulz5": ("muon", "zeropower_via_newtonschulz5"),
    # smolgen
    "GeometricAttentionBias": ("smolgen", "GeometricAttentionBias"),
    "RMSNorm": ("smolgen", "RMSNorm"),
    "SmolgenBias": ("smolgen", "SmolgenBias"),
    "StaticBias64": ("smolgen", "StaticBias64"),
    "attention_with_bias": ("smolgen", "attention_with_bias"),
}

__all__ = [
    "CANONICAL_ACTIVE_SIZE",
    "IDX_TO_MOVE",
    "LC0_COMPACT_INDICES",
    "LC0_COMPACT_SIZE",
    "MOVE_FROM_SQ",
    "MOVE_PROMO_SLOT",
    "MOVE_TO_IDX",
    "MOVE_TO_SQ",
    "NUM_PLANES",
    "NUM_SQUARES",
    "PRESETS",
    "VOCAB_SIZE",
    "ChessBlock",
    "ChessMultiTaskLoss",
    "ChessOutputHeads",
    "ChessTransformer",
    "ChessTransformerConfig",
    "DualModeBoardEmbedder",
    "GeometricAttentionBias",
    "HLGaussWDLValueHead",
    "HybridOptimizer",
    "Lc0AttentionPolicyHead",
    "LearnedHaltingGate",
    "MovesLeftHead",
    "MultiPlyPVHead",
    "Muon",
    "NorMuon",
    "RMSNorm",
    "SmolgenBias",
    "SpatialUnsharedPolicyHead",
    "StaticBias64",
    "SwiGLU",
    "apply_qk_clip",
    "attention_with_bias",
    "build_hybrid_optimizer",
    "canonical_leakage_keys",
    "cp_to_win_prob_01",
    "encode_fen_mode0",
    "encode_history_mode1",
    "estimate_flops_per_pos",
    "flip_move_uci",
    "get_config",
    "hl_gauss_targets",
    "legal_move_mask",
    "unflip_move",
    "unpack_chesspos64_to_planes",
    "vertical_flip_board_tensor",
    "vocab_sha256",
    "zeropower_via_newtonschulz5",
]


def __getattr__(name: str) -> Any:
    """Lazily import PyTorch-backed submodules on attribute access (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    submod_name, attr_name = target
    mod = importlib.import_module(f"{__name__}.{submod_name}")
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
