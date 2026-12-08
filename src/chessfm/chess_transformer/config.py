"""Configuration dataclasses, presets, and FLOPs estimators for Chess Transformer models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

VALID_BIAS_TYPES = frozenset({"smolgen", "smolgen_gab", "gab", "bias64"})
VALID_POLICY_HEAD_TYPES = frozenset({"spatial_unshared", "lc0_attn"})
VALID_HISTORY_PLIES = frozenset({1, 8})
VALID_LOOP_REGIMES = frozenset(
    {
        "none",
        "ouro_halt",
        "huginn_dory",
        "mor_expert_choice",
        "uploop_loopres",
        "gram_schmidt",
        "loop_mup",
        "arloop",
        "mhc_loop",
    }
)
VALID_INJECTION_TYPES = frozenset({"concat", "ortho_inj", "dory_ngpt"})


@dataclass
class ChessTransformerConfig:
    """Configuration for Dense and Looped 64-square bidirectional Chess Transformers."""

    name: str = "scale_50m"
    n_layers: int = 16
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 1344
    input_channels: int = 112
    seq_len: int = 64

    # Smolgen & attention bias
    smolgen_c_h: int = 16
    smolgen_d_g: int = 128
    smolgen_d_p: int = 128
    bias_type: str = "smolgen"

    # Output heads & multi-task targets
    policy_head_type: str = "spatial_unshared"
    policy_head_dim: int | None = None
    num_policy_moves: int = 1968
    value_compress_dim: int = 32
    value_trunk_dim: int = 256
    hl_gauss_bins: int = 128
    hl_gauss_sigma: float = 0.75 / 128
    pv_horizon: int = 3
    mlh_max_plies: int = 200
    history_plies: int = 8
    fp32_embed_and_heads: bool = False

    # Attention stability & regularization
    use_qk_norm: bool = True
    qk_clip_tau: float = 100.0
    dropout: float = 0.0

    # Track A-Loop (Latent-Recurrent / Looped Transformer) parameters
    loop_regime: str = "none"
    n_prelude: int = 2
    n_core: int = 6
    n_coda: int = 2
    default_loops: int = 8
    max_loops: int = 64
    bptt_k: int = 4
    injection_type: str = "concat"
    mor_schedule: tuple[int, ...] = (64, 64, 32, 32, 16, 16, 8, 8)
    # 2026 Architecture Shootout v2 regime hyperparameters (strictly flag-gated)
    gs_alpha_init: float = 0.0
    loop_mup_alpha: float | None = None
    arloop_window: int = 4
    mhc_streams: int = 2
    mhc_sinkhorn_iters: int = 10

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.input_channels <= 0:
            raise ValueError(f"input_channels must be positive, got {self.input_channels}")
        if self.seq_len != 64:
            raise ValueError(f"seq_len must be 64 for 8x8 chess board, got {self.seq_len}")
        if self.policy_head_type not in VALID_POLICY_HEAD_TYPES:
            raise ValueError(
                f"policy_head_type must be one of {sorted(VALID_POLICY_HEAD_TYPES)}, "
                f"got {self.policy_head_type!r}"
            )
        if self.bias_type not in VALID_BIAS_TYPES:
            raise ValueError(
                f"bias_type must be one of {sorted(VALID_BIAS_TYPES)}, got {self.bias_type!r}"
            )
        if self.history_plies not in VALID_HISTORY_PLIES:
            raise ValueError(
                f"history_plies must be one of {sorted(VALID_HISTORY_PLIES)}, "
                f"got {self.history_plies}"
            )
        if self.loop_regime not in VALID_LOOP_REGIMES:
            raise ValueError(
                f"loop_regime must be one of {sorted(VALID_LOOP_REGIMES)}, got {self.loop_regime!r}"
            )
        if self.injection_type not in VALID_INJECTION_TYPES:
            raise ValueError(
                f"injection_type must be one of {sorted(VALID_INJECTION_TYPES)}, "
                f"got {self.injection_type!r}"
            )
        if self.policy_head_dim is not None and self.policy_head_dim <= 0:
            raise ValueError(f"policy_head_dim must be positive, got {self.policy_head_dim}")
        if self.value_compress_dim <= 0:
            raise ValueError(f"value_compress_dim must be positive, got {self.value_compress_dim}")
        if self.value_trunk_dim <= 0:
            raise ValueError(f"value_trunk_dim must be positive, got {self.value_trunk_dim}")
        if not (1 <= self.pv_horizon <= 4):
            raise ValueError(f"pv_horizon must be in [1, 4], got {self.pv_horizon}")
        if self.hl_gauss_bins < 2:
            raise ValueError(f"hl_gauss_bins must be >= 2, got {self.hl_gauss_bins}")
        if self.hl_gauss_sigma <= 0.0:
            raise ValueError(f"hl_gauss_sigma must be positive, got {self.hl_gauss_sigma}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.qk_clip_tau <= 0.0:
            raise ValueError(f"qk_clip_tau must be positive, got {self.qk_clip_tau}")
        if self.n_prelude < 0 or self.n_core < 1 or self.n_coda < 0:
            raise ValueError(
                f"Invalid loop topology: n_prelude={self.n_prelude}, "
                f"n_core={self.n_core}, n_coda={self.n_coda}"
            )
        if not (1 <= self.default_loops <= self.max_loops):
            raise ValueError(
                f"default_loops ({self.default_loops}) must be in [1, max_loops ({self.max_loops})]"
            )
        if self.bptt_k < 1:
            raise ValueError(f"bptt_k must be >= 1, got {self.bptt_k}")
        if not self.mor_schedule or any(k < 1 or k > 64 for k in self.mor_schedule):
            raise ValueError(
                f"mor_schedule must be non-empty with values in [1, 64], got {self.mor_schedule}"
            )
        if self.loop_mup_alpha is not None and self.loop_mup_alpha <= 0.0:
            raise ValueError(f"loop_mup_alpha must be positive, got {self.loop_mup_alpha}")
        if self.arloop_window < 1:
            raise ValueError(f"arloop_window must be >= 1, got {self.arloop_window}")
        if self.mhc_streams < 2:
            raise ValueError(f"mhc_streams must be >= 2, got {self.mhc_streams}")
        if self.mhc_sinkhorn_iters < 1:
            raise ValueError(f"mhc_sinkhorn_iters must be >= 1, got {self.mhc_sinkhorn_iters}")

    @property
    def d_head(self) -> int:
        """Per-head attention dimension."""
        return self.d_model // self.n_heads

    @property
    def is_looped(self) -> bool:
        """Whether this configuration uses a recurrent looped core."""
        return self.loop_regime != "none"


PRESETS: dict[str, ChessTransformerConfig] = {
    # Dense presets
    "tiny_test": ChessTransformerConfig(
        name="tiny_test",
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_ff=128,
        smolgen_c_h=8,
        smolgen_d_g=32,
        smolgen_d_p=32,
    ),
    "k1_ref": ChessTransformerConfig(
        name="k1_ref",
        n_layers=4,
        d_model=256,
        n_heads=4,
        d_ff=640,
        smolgen_c_h=16,
        smolgen_d_g=64,
        smolgen_d_p=64,
    ),
    "edge_10m": ChessTransformerConfig(
        name="edge_10m",
        n_layers=8,
        d_model=256,
        n_heads=8,
        d_ff=640,
        smolgen_c_h=16,
        smolgen_d_g=64,
        smolgen_d_p=64,
    ),
    "edge_25m": ChessTransformerConfig(
        name="edge_25m",
        n_layers=12,
        d_model=384,
        n_heads=8,
        d_ff=1024,
        smolgen_c_h=16,
        smolgen_d_g=96,
        smolgen_d_p=96,
    ),
    "scale_30m": ChessTransformerConfig(
        name="scale_30m",
        n_layers=12,
        d_model=384,
        n_heads=6,
        d_ff=1024,
        smolgen_c_h=16,
        smolgen_d_g=128,
        smolgen_d_p=128,
    ),
    "scale_50m": ChessTransformerConfig(
        name="scale_50m",
        n_layers=16,
        d_model=512,
        n_heads=8,
        d_ff=1344,
        smolgen_c_h=16,
        smolgen_d_g=128,
        smolgen_d_p=128,
    ),
    "scale_150m": ChessTransformerConfig(
        name="scale_150m",
        n_layers=20,
        d_model=768,
        n_heads=12,
        d_ff=2048,
        smolgen_c_h=24,
        smolgen_d_g=192,
        smolgen_d_p=128,
    ),
    "scale_300m": ChessTransformerConfig(
        name="scale_300m",
        n_layers=24,
        d_model=1024,
        n_heads=16,
        d_ff=2688,
        smolgen_c_h=32,
        smolgen_d_g=256,
        smolgen_d_p=256,
    ),
    "scale_600m": ChessTransformerConfig(
        name="scale_600m",
        n_layers=28,
        d_model=1280,
        n_heads=20,
        d_ff=3328,
        smolgen_c_h=32,
        smolgen_d_g=256,
        smolgen_d_p=256,
    ),
    "scale_1b": ChessTransformerConfig(
        name="scale_1b",
        n_layers=32,
        d_model=1536,
        n_heads=24,
        d_ff=4096,
        smolgen_c_h=32,
        smolgen_d_g=256,
        smolgen_d_p=256,
    ),
    # Looped presets (Track A-Loop)
    "loop_tiny_test": ChessTransformerConfig(
        name="loop_tiny_test",
        n_layers=4,
        d_model=64,
        n_heads=4,
        d_ff=128,
        smolgen_c_h=8,
        smolgen_d_g=32,
        smolgen_d_p=32,
        loop_regime="ouro_halt",
        n_prelude=1,
        n_core=2,
        n_coda=1,
        default_loops=4,
        max_loops=16,
        bptt_k=2,
        mor_schedule=(64, 32, 16, 8),
    ),
    "loop_1m": ChessTransformerConfig(
        name="loop_1m",
        n_layers=5,
        d_model=128,
        n_heads=4,
        d_ff=256,
        bias_type="gab",
        use_qk_norm=True,
        policy_head_type="lc0_attn",
        policy_head_dim=128,
        value_compress_dim=4,
        value_trunk_dim=64,
        fp32_embed_and_heads=True,
        loop_regime="ouro_halt",
        n_prelude=1,
        n_core=3,
        n_coda=1,
        default_loops=8,
        max_loops=64,
        bptt_k=4,
    ),
    "loop_50m": ChessTransformerConfig(
        name="loop_50m",
        n_layers=10,
        d_model=512,
        n_heads=8,
        d_ff=1536,
        smolgen_c_h=16,
        smolgen_d_g=128,
        smolgen_d_p=128,
        loop_regime="ouro_halt",
        n_prelude=2,
        n_core=6,
        n_coda=2,
        default_loops=8,
        max_loops=64,
        bptt_k=4,
    ),
    "loop_150m": ChessTransformerConfig(
        name="loop_150m",
        n_layers=17,
        d_model=768,
        n_heads=12,
        d_ff=2048,
        smolgen_c_h=24,
        smolgen_d_g=192,
        smolgen_d_p=128,
        loop_regime="ouro_halt",
        n_prelude=4,
        n_core=9,
        n_coda=4,
        default_loops=8,
        max_loops=64,
        bptt_k=4,
    ),
    "loop_300m": ChessTransformerConfig(
        name="loop_300m",
        n_layers=20,
        d_model=1024,
        n_heads=16,
        d_ff=2688,
        smolgen_c_h=32,
        smolgen_d_g=256,
        smolgen_d_p=256,
        loop_regime="ouro_halt",
        n_prelude=4,
        n_core=12,
        n_coda=4,
        default_loops=8,
        max_loops=64,
        bptt_k=4,
    ),
}


def get_config(name: str, **overrides: Any) -> ChessTransformerConfig:
    """Return a fresh copy of a named ``ChessTransformerConfig`` preset.

    Args:
        name: Case-insensitive preset name in :data:`PRESETS`.
        **overrides: Optional dataclass field overrides applied via ``replace``.
    """
    key = name.lower()
    if key not in PRESETS:
        available = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown ChessTransformer preset {name!r}. Available: {available}")
    return replace(PRESETS[key], **overrides)


def estimate_flops_per_pos(
    config: ChessTransformerConfig,
    num_loops: int | None = None,
    training: bool = True,
) -> float:
    """Estimate FLOPs per 64-square chess position using the canonical formula.

    Uses ``F_pos = 6 * N_eff * seq_len * 1.09`` for training (forward + backward)
    and ``2 * N_eff * seq_len * 1.09`` for inference, where ``N_eff`` is the
    effective number of active Transformer block parameters across the executed
    depth (accounting for recurrent loop iterations when ``config.is_looped``).
    """
    d = config.d_model
    block_params = 4 * d * d + 3 * d * config.d_ff

    if config.is_looped:
        loops = config.default_loops if num_loops is None else num_loops
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")
        effective_layers = config.n_prelude + config.n_core * loops + config.n_coda
    else:
        effective_layers = config.n_layers

    n_eff = effective_layers * block_params
    multiplier = 6.0 if training else 2.0
    return multiplier * float(n_eff) * float(config.seq_len) * 1.09
