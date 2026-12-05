"""Standalone JAX/Flax TPU v5e-8 / Google TRC trainer and safetensors parity utilities.

All ``jax`` / ``flax`` / ``optax`` imports are lazy so importing this package on CPU-only
environments (without JAX installed) always succeeds cleanly.
"""

from __future__ import annotations

from chessfm.chess_transformer.jax_tpu.train_jax import (
    HAS_FLAX,
    HAS_JAX,
    HAS_OPTAX,
    JAXTrainConfig,
    export_flax_to_safetensors,
    flax_to_pytorch_state_dict,
    load_safetensors_as_flax,
    pytorch_to_flax_state_dict,
)

__all__ = [
    "HAS_FLAX",
    "HAS_JAX",
    "HAS_OPTAX",
    "JAXTrainConfig",
    "export_flax_to_safetensors",
    "flax_to_pytorch_state_dict",
    "load_safetensors_as_flax",
    "pytorch_to_flax_state_dict",
]
