"""JAX/Flax + Optax Muon TPU v5e-8 / TRC trainer & pure-NumPy safetensors parity converter.

Supports both Dense (``ChessTransformer``) and Looped (``LoopChess-50M`` with Expert-Choice
static ``k_r`` Per-Square MoR) architectures using ``jax.experimental.shard_map`` data
parallelism and zero-disk Cloudflare R2 streaming via ``R2RangeRingBuffer``.

All ``jax`` / ``flax`` / ``optax`` imports are guarded/lazy so that importing this module
and running the pure-NumPy Flax <-> PyTorch weight conversion and ``.safetensors`` export
work identically on CPU-only environments without JAX installed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file as safetensors_load_np
from safetensors.numpy import save_file as safetensors_save_np

# ---------------------------------------------------------------------------
# Lazy / Optional Dependency Guards
# ---------------------------------------------------------------------------

HAS_JAX: bool = importlib.util.find_spec("jax") is not None
HAS_FLAX: bool = importlib.util.find_spec("flax") is not None
HAS_OPTAX: bool = importlib.util.find_spec("optax") is not None

_FLAX_IDX_RE = re.compile(
    r"\b(prelude_blocks|core_blocks|coda_blocks|blocks|prelude|core|coda)_(\d+)\b"
)
_PT_IDX_RE = re.compile(
    r"\b(prelude_blocks|core_blocks|coda_blocks|blocks|prelude|core|coda)\.(\d+)\b"
)
_EMBEDDING_SEGMENTS = frozenset({"pos_emb", "piece_emb", "meta_emb", "embedding", "emb"})


def _require_jax_stack() -> tuple[Any, Any, Any, Any]:
    """Lazily import ``(jax, jnp, flax.linen, optax)`` or raise a clear ImportError."""
    if not (HAS_JAX and HAS_FLAX and HAS_OPTAX):
        missing = [
            name
            for name, ok in (("jax", HAS_JAX), ("flax", HAS_FLAX), ("optax", HAS_OPTAX))
            if not ok
        ]
        raise ImportError(
            f"JAX TPU training requires {', '.join(missing)}. "
            "Install JAX/Flax/Optax on a TPU VM or Kaggle TPU v5e-8 runtime."
        )
    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import optax

    return jax, jnp, nn, optax


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class JAXTrainConfig:
    """Configuration for JAX/Flax TPU v5e-8 / Google TRC ChessTransformer training."""

    model_preset: str = "scale_50m"
    looped_mode: bool = False
    loop_regime: str = "mor_expert_choice"
    mor_schedule: tuple[int, ...] = (64, 64, 32, 32, 16, 16, 8, 8)
    global_batch_size: int = 2048
    lr_muon: float = 0.02
    lr_adamw: float = 3e-4
    min_lr_ratio: float = 0.0
    weight_decay: float = 0.01
    total_steps: int = 100_000
    warmup_steps: int = 1_000
    cooldown_steps: int = 10_000
    data_dir: str | None = None
    shard_urls: tuple[str, ...] = ()
    shard_sizes: tuple[int, ...] = ()
    ring_buffer_records: int = 524_288
    block_bytes: int = 262_144
    output_dir: str = "checkpoints/jax_tpu"
    export_safetensors_path: str | None = None
    session_budget_hours: float = 8.5
    save_every: int = 2_000
    export_only: bool = False
    checkpoint_path: str | None = None
    seed: int = 42
    bfloat16: bool = True

    def __post_init__(self) -> None:
        if self.global_batch_size <= 0:
            raise ValueError("global_batch_size must be positive")
        if self.total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if self.warmup_steps < 0 or self.cooldown_steps < 0:
            raise ValueError("warmup_steps and cooldown_steps must be non-negative")
        if self.ring_buffer_records <= 0:
            raise ValueError("ring_buffer_records must be positive")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive")


# ---------------------------------------------------------------------------
# Pure-NumPy Flax <-> PyTorch Weight Parity & Safetensors Export
# ---------------------------------------------------------------------------


def _flatten_param_tree(tree: Mapping[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    """Flatten a nested Flax pytree or flat mapping into ``{dot_key: np.ndarray}``."""
    flat: dict[str, np.ndarray] = {}
    for key, val in tree.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            flat.update(_flatten_param_tree(val, full_key))
        else:
            flat[full_key] = np.asarray(val)
    return flat


def _is_embedding_key(pt_key_without_suffix: str) -> bool:
    parts = pt_key_without_suffix.split(".")
    return len(parts) > 0 and parts[-1] in _EMBEDDING_SEGMENTS


def flax_to_pytorch_state_dict(flax_params: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Convert Flax parameter dict (flat or nested) into PyTorch ``state_dict`` layout.

    Handles:
    - Stripping optional top-level ``params.`` wrapper.
    - Renaming indexed modules ``blocks_0`` / ``prelude_0`` / ``core_0`` / ``coda_0``
      to PyTorch dot notation ``blocks.0`` / ``prelude.0`` / ``core.0`` / ``coda.0``.
    - Transposing 2D linear ``.kernel`` ``(in, out)`` -> ``.weight`` ``(out, in)``.
    - Mapping ``.embedding`` -> ``.weight`` and 1D ``.scale`` -> ``.weight`` without transpose.
    - Preserving biases and 3D+ tensors (e.g., ``spatial_unshared`` ``(64, d, 68)``) identically.
    """
    flat = _flatten_param_tree(flax_params)
    pt_state: dict[str, np.ndarray] = {}

    for raw_key, arr in flat.items():
        key = raw_key[7:] if raw_key.startswith("params.") else raw_key
        key = _FLAX_IDX_RE.sub(r"\1.\2", key)

        if key.endswith(".kernel"):
            pt_key = key[: -len(".kernel")] + ".weight"
            if arr.ndim == 2:
                pt_arr = np.ascontiguousarray(arr.T)
            else:
                pt_arr = np.ascontiguousarray(arr)
        elif key.endswith(".embedding"):
            pt_key = key[: -len(".embedding")] + ".weight"
            pt_arr = np.ascontiguousarray(arr)
        elif key.endswith(".scale"):
            pt_key = key[: -len(".scale")] + ".weight"
            pt_arr = np.ascontiguousarray(arr)
        else:
            pt_key = key
            pt_arr = np.ascontiguousarray(arr)

        pt_state[pt_key] = pt_arr

    return pt_state


def pytorch_to_flax_state_dict(pt_state: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Exact inverse of ``flax_to_pytorch_state_dict`` converting PyTorch weights to Flax layout.

    Maps:
    - ``blocks.0`` / ``prelude.0`` / ``core.0`` / ``coda.0`` -> ``blocks_0`` / etc.
    - 1D ``.weight`` -> ``.scale`` (no transpose).
    - 2D embedding ``.weight`` (e.g., ``pos_emb.weight``) -> ``.embedding`` (no transpose).
    - 2D linear ``.weight`` ``(out, in)`` -> ``.kernel`` ``(in, out)`` (transposed).
    - Biases and 3D+ tensors preserved identically.
    """
    flax_state: dict[str, np.ndarray] = {}

    for raw_key, val in pt_state.items():
        arr = np.asarray(val)
        key = _PT_IDX_RE.sub(r"\1_\2", raw_key)

        if key.endswith(".weight"):
            stem = key[: -len(".weight")]
            if arr.ndim == 1:
                flax_key = stem + ".scale"
                flax_arr = np.ascontiguousarray(arr)
            elif arr.ndim == 2 and _is_embedding_key(stem):
                flax_key = stem + ".embedding"
                flax_arr = np.ascontiguousarray(arr)
            elif arr.ndim == 2:
                flax_key = stem + ".kernel"
                flax_arr = np.ascontiguousarray(arr.T)
            else:
                flax_key = key
                flax_arr = np.ascontiguousarray(arr)
        else:
            flax_key = key
            flax_arr = np.ascontiguousarray(arr)

        flax_state[flax_key] = flax_arr

    return flax_state


def export_flax_to_safetensors(
    flax_params: Mapping[str, Any],
    output_path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export Flax parameters to a PyTorch-compatible ``.safetensors`` file atomically."""
    pt_state = flax_to_pytorch_state_dict(flax_params)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp")
    meta = {"format": "pt", "source": "chessfm.jax_tpu"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    safetensors_save_np(pt_state, str(tmp_path), metadata=meta)
    os.replace(tmp_path, target)
    return target


def load_safetensors_as_flax(path: str | Path) -> dict[str, np.ndarray]:
    """Load a PyTorch-layout ``.safetensors`` file and convert back to Flax parameter layout."""
    pt_state = safetensors_load_np(str(Path(path)))
    return pytorch_to_flax_state_dict(pt_state)


# ---------------------------------------------------------------------------
# Parameter Partitioning Helper (Muon vs AdamW) — Pure Python, Testable on CPU
# ---------------------------------------------------------------------------


def classify_param_for_optimizer(key: str, shape: tuple[int, ...]) -> str:
    """Classify a flattened parameter path into ``'muon'`` or ``'adamw'`` (Gate K4 parity).

    Routes 2D hidden Transformer matrices (``W_qkv``, ``W_o``, ``W_gate``, ``W_up``,
    ``W_down``) with ``min(shape) > 256`` (or interior block linear kernels) to ``'muon'``
    and all embeddings, 1D norms, biases, output heads, and shared Smolgen projections
    to ``'adamw'``.
    """
    if len(shape) != 2:
        return "adamw"
    lower = key.lower()
    if any(
        tok in lower
        for tok in ("embed", "pos_emb", "heads", "shared_smolgen", "norm", "bias", "router")
    ):
        return "adamw"
    if "smolgen" in lower and min(shape) <= 256:
        return "adamw"
    return "muon"


# ---------------------------------------------------------------------------
# Lazy JAX/Flax Model, Optimizer & Sharded TPU Trainer
# ---------------------------------------------------------------------------


def build_flax_chess_transformer(model_config: Any, looped_mode: bool = False) -> Any:
    """Construct a Flax Linen Dense or Looped ChessTransformer with 1:1 PyTorch parameter parity."""
    jax, jnp, nn, _ = _require_jax_stack()

    from chessfm.chess_transformer.move_vocab import (
        MOVE_FROM_SQ,
        MOVE_PROMO_SLOT,
        MOVE_TO_SQ,
    )

    class FlaxRMSNorm(nn.Module):
        dim: int
        eps: float = 1e-6

        @nn.compact
        def __call__(self, x: Any) -> Any:
            scale = self.param("scale", nn.initializers.ones, (self.dim,))
            rms = jnp.sqrt(
                jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True) + self.eps
            )
            return (x.astype(jnp.float32) / rms).astype(x.dtype) * scale

    class FlaxDualModeBoardEmbedder(nn.Module):
        d_model: int
        seq_len: int = 64

        @nn.compact
        def __call__(self, x: Any) -> Any:
            h = nn.Dense(self.d_model, use_bias=False, name="proj")(x)
            pos_emb = nn.Embed(self.seq_len, self.d_model, name="pos_emb")(jnp.arange(x.shape[1]))
            return h + pos_emb[None, :, :]

    class FlaxSwiGLU(nn.Module):
        d_model: int
        d_ff: int

        @nn.compact
        def __call__(self, x: Any) -> Any:
            gate = nn.silu(nn.Dense(self.d_ff, use_bias=False, name="w_gate")(x))
            up = nn.Dense(self.d_ff, use_bias=False, name="w_up")(x)
            return nn.Dense(self.d_model, use_bias=False, name="w_down")(gate * up)

    class FlaxSmolgenBias(nn.Module):
        n_heads: int
        c_h: int
        d_g: int
        d_p: int

        @nn.compact
        def __call__(self, x: Any, shared_proj: Any) -> Any:
            bsz = x.shape[0]
            z = nn.Dense(self.c_h, use_bias=False, name="compress")(x)
            z = z.reshape((bsz, 64 * self.c_h))
            g = FlaxRMSNorm(self.d_g, name="norm1")(
                nn.silu(nn.Dense(self.d_g, use_bias=False, name="fc1")(z))
            )
            p = FlaxRMSNorm(self.n_heads * self.d_p, name="norm2")(
                nn.silu(nn.Dense(self.n_heads * self.d_p, use_bias=False, name="fc2")(g))
            )
            p = p.reshape((bsz, self.n_heads, self.d_p))
            bias = shared_proj(p)
            return bias.reshape((bsz, self.n_heads, 64, 64))

    class FlaxChessBlock(nn.Module):
        d_model: int
        n_heads: int
        d_ff: int
        c_h: int
        d_g: int
        d_p: int
        use_qk_norm: bool = True

        @nn.compact
        def __call__(self, x: Any, shared_proj: Any, smolgen_bias: Any | None = None) -> Any:
            bsz, seq_len, _ = x.shape
            d_head = self.d_model // self.n_heads

            h = FlaxRMSNorm(self.d_model, name="norm1")(x)
            qkv = nn.Dense(3 * self.d_model, use_bias=False, name="qkv_proj")(h)
            qkv = qkv.reshape((bsz, seq_len, 3, self.n_heads, d_head))
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = jnp.swapaxes(q, 1, 2)
            k = jnp.swapaxes(k, 1, 2)
            v = jnp.swapaxes(v, 1, 2)

            if self.use_qk_norm:
                q = FlaxRMSNorm(d_head, name="q_norm")(q)
                k = FlaxRMSNorm(d_head, name="k_norm")(k)

            scores = jnp.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(d_head)
            if smolgen_bias is not None:
                scores = scores + smolgen_bias
            elif seq_len == 64:
                bias = FlaxSmolgenBias(self.n_heads, self.c_h, self.d_g, self.d_p, name="smolgen")(
                    h, shared_proj
                )
                scores = scores + bias

            attn = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(x.dtype)
            out = jnp.einsum("bhij,bhjd->bhid", attn, v)
            out = jnp.swapaxes(out, 1, 2).reshape((bsz, seq_len, self.d_model))
            x = x + nn.Dense(self.d_model, use_bias=False, name="o_proj")(out)

            h2 = FlaxRMSNorm(self.d_model, name="norm2")(x)
            x = x + FlaxSwiGLU(self.d_model, self.d_ff, name="ffn")(h2)
            return x

    class FlaxSpatialUnsharedPolicyHead(nn.Module):
        d_model: int
        num_moves: int

        @nn.compact
        def __call__(self, h: Any) -> Any:
            weight = self.param(
                "weight", nn.initializers.normal(stddev=0.02), (64, self.d_model, 68)
            )
            bias = self.param("bias", nn.initializers.zeros, (64, 68))
            raw = jnp.einsum("bsd,sdk->bsk", h, weight) + bias  # (B, 64, 68)

            from_idx = jnp.asarray(MOVE_FROM_SQ[: self.num_moves], dtype=jnp.int32)
            to_idx = jnp.asarray(MOVE_TO_SQ[: self.num_moves], dtype=jnp.int32)
            promo_raw = jnp.asarray(MOVE_PROMO_SLOT[: self.num_moves], dtype=jnp.int32)
            is_promo = promo_raw >= 0
            promo_slot = jnp.where(is_promo, 64 + promo_raw, 0)

            base = raw[:, from_idx, to_idx]
            promo_bonus = raw[:, from_idx, promo_slot]
            return base + jnp.where(is_promo[None, :], promo_bonus, 0.0)

    class FlaxHLGaussWDLValueHead(nn.Module):
        hl_gauss_bins: int
        trunk_dim: int = 256

        @nn.compact
        def __call__(self, h: Any) -> tuple[Any, Any, Any]:
            bsz = h.shape[0]
            z = nn.Dense(32, use_bias=False, name="compress")(h).reshape((bsz, 64 * 32))
            v_gate = nn.silu(nn.Dense(self.trunk_dim, use_bias=False, name="w_gate")(z))
            v_up = nn.Dense(self.trunk_dim, use_bias=False, name="w_up")(z)
            v_down = nn.Dense(self.trunk_dim, use_bias=False, name="w_down")(v_gate * v_up)
            trunk = FlaxRMSNorm(self.trunk_dim, name="norm")(v_down)
            hl_gauss_logits = nn.Dense(self.hl_gauss_bins, name="hl_gauss_proj")(trunk)
            wdl_logits = nn.Dense(3, name="wdl_proj")(trunk)
            return hl_gauss_logits, wdl_logits, trunk

    class FlaxMovesLeftHead(nn.Module):
        @nn.compact
        def __call__(self, trunk: Any) -> Any:
            return nn.Dense(1, name="proj")(trunk)

    class FlaxMultiPlyPVHead(nn.Module):
        pv_horizon: int = 3

        @nn.compact
        def __call__(self, h: Any) -> Any:
            bsz, seq_len, _ = h.shape
            out = nn.Dense(self.pv_horizon * 2, name="proj")(h)
            out = out.reshape((bsz, seq_len, self.pv_horizon, 2))
            return jnp.transpose(out, (0, 2, 3, 1))

    class FlaxLearnedHaltingGate(nn.Module):
        d_model: int

        @nn.compact
        def __call__(self, h: Any) -> Any:
            pooled = jnp.mean(h, axis=-2)
            normed = FlaxRMSNorm(self.d_model, name="norm")(pooled)
            return jax.nn.sigmoid(nn.Dense(1, name="proj")(normed)).squeeze(-1)

    class FlaxLoopInputInjector(nn.Module):
        d_model: int

        @nn.compact
        def __call__(self, h: Any, e: Any) -> Any:
            return nn.Dense(self.d_model, use_bias=False, name="proj")(
                jnp.concatenate([h, e], axis=-1)
            )

    class FlaxChessHeads(nn.Module):
        d_model: int
        num_policy_moves: int
        hl_gauss_bins: int
        pv_horizon: int = 3

        @nn.compact
        def __call__(self, h: Any) -> dict[str, Any]:
            policy_logits = FlaxSpatialUnsharedPolicyHead(
                self.d_model, self.num_policy_moves, name="policy_head"
            )(h)
            hl_gauss_logits, wdl_logits, trunk = FlaxHLGaussWDLValueHead(
                self.hl_gauss_bins, name="value_head"
            )(h)
            mlh = FlaxMovesLeftHead(name="mlh_head")(trunk)
            pv_logits = FlaxMultiPlyPVHead(self.pv_horizon, name="pv_head")(h)
            return {
                "policy_logits": policy_logits,
                "hl_gauss_logits": hl_gauss_logits,
                "wdl_logits": wdl_logits,
                "mlh": mlh,
                "pv_logits": pv_logits,
            }

    class FlaxChessTransformer(nn.Module):
        cfg: Any

        @nn.compact
        def __call__(self, x: Any) -> dict[str, Any]:
            h = FlaxDualModeBoardEmbedder(self.cfg.d_model, self.cfg.seq_len, name="embedder")(x)
            shared_proj = nn.Dense(4096, use_bias=False, name="shared_smolgen_proj")
            for i in range(self.cfg.n_layers):
                h = FlaxChessBlock(
                    d_model=self.cfg.d_model,
                    n_heads=self.cfg.n_heads,
                    d_ff=self.cfg.d_ff,
                    c_h=self.cfg.smolgen_c_h,
                    d_g=self.cfg.smolgen_d_g,
                    d_p=self.cfg.smolgen_d_p,
                    use_qk_norm=self.cfg.use_qk_norm,
                    name=f"blocks_{i}",
                )(h, shared_proj)
            h = FlaxRMSNorm(self.cfg.d_model, name="final_norm")(h)
            return FlaxChessHeads(
                self.cfg.d_model,
                self.cfg.num_policy_moves,
                self.cfg.hl_gauss_bins,
                self.cfg.pv_horizon,
                name="heads",
            )(h)

    class FlaxLoopChessTransformer(nn.Module):
        """Flax LoopChess-50M with 1:1 PyTorch parameter parity."""

        cfg: Any

        @nn.compact
        def __call__(self, x: Any) -> dict[str, Any]:
            bsz = x.shape[0]
            h = FlaxDualModeBoardEmbedder(self.cfg.d_model, self.cfg.seq_len, name="embedder")(x)
            shared_proj = nn.Dense(4096, use_bias=False, name="shared_smolgen_proj")

            for i in range(self.cfg.n_prelude):
                h = FlaxChessBlock(
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    self.cfg.smolgen_c_h,
                    self.cfg.smolgen_d_g,
                    self.cfg.smolgen_d_p,
                    self.cfg.use_qk_norm,
                    name=f"prelude_blocks_{i}",
                )(h, shared_proj)

            e = h
            core_blocks = [
                FlaxChessBlock(
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    self.cfg.smolgen_c_h,
                    self.cfg.smolgen_d_g,
                    self.cfg.smolgen_d_p,
                    self.cfg.use_qk_norm,
                    name=f"core_blocks_{i}",
                )
                for i in range(self.cfg.n_core)
            ]
            regime = getattr(self.cfg, "loop_regime", "ouro_halt")
            mor_router = nn.Dense(1, name="mor_router") if regime == "mor_expert_choice" else None
            halting_gate = (
                FlaxLearnedHaltingGate(self.cfg.d_model, name="halting_gate")
                if regime == "ouro_halt"
                else None
            )
            input_injector = (
                FlaxLoopInputInjector(self.cfg.d_model, name="input_injector")
                if regime == "huginn_dory"
                else None
            )

            schedule = (
                self.cfg.mor_schedule
                if regime == "mor_expert_choice" and self.cfg.mor_schedule
                else (64,) * self.cfg.default_loops
            )
            for k_r in schedule:
                h_in = input_injector(h, e) if input_injector is not None else h
                if regime == "mor_expert_choice" and mor_router is not None:
                    scores = jax.nn.sigmoid(mor_router(h_in).squeeze(-1))  # (B, 64)
                    if k_r >= 64:
                        cur = h_in
                        for blk in core_blocks:
                            cur = blk(cur, shared_proj)
                        h = h + (cur - h) * scores[..., None]
                    else:
                        top_scores, top_idx = jax.lax.top_k(scores, int(k_r))
                        gates = top_scores[..., None]
                        batch_idx = jnp.arange(bsz)[:, None]
                        active = h_in[batch_idx, top_idx]
                        cur = active
                        for blk in core_blocks:
                            cur = blk(cur, shared_proj)
                        h = h.at[batch_idx, top_idx].add(gates * (cur - active))
                else:
                    cur = h_in
                    for blk in core_blocks:
                        cur = blk(cur, shared_proj)
                    h = cur
                    if halting_gate is not None:
                        _ = halting_gate(h)

            for i in range(self.cfg.n_coda):
                h = FlaxChessBlock(
                    self.cfg.d_model,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    self.cfg.smolgen_c_h,
                    self.cfg.smolgen_d_g,
                    self.cfg.smolgen_d_p,
                    self.cfg.use_qk_norm,
                    name=f"coda_blocks_{i}",
                )(h, shared_proj)

            h = FlaxRMSNorm(self.cfg.d_model, name="final_norm")(h)
            return FlaxChessHeads(
                self.cfg.d_model,
                self.cfg.num_policy_moves,
                self.cfg.hl_gauss_bins,
                self.cfg.pv_horizon,
                name="heads",
            )(h)

    if looped_mode or getattr(model_config, "loop_regime", "none") != "none":
        return FlaxLoopChessTransformer(model_config)
    return FlaxChessTransformer(model_config)


def build_jax_optimizer(config: JAXTrainConfig, params: Any) -> Any:
    """Build ``optax.multi_transform`` combining ``optax.contrib.muon`` + ``optax.adamw``."""
    jax, jnp, _, optax = _require_jax_stack()

    def _wsd_schedule(base_lr: float) -> Any:
        decay_start = max(config.warmup_steps, config.total_steps - config.cooldown_steps)

        def schedule_fn(step: Any) -> Any:
            s = step.astype(jnp.float32)
            warm = (s + 1.0) / max(1.0, float(config.warmup_steps))
            progress = jnp.clip(
                (s - float(decay_start)) / max(1.0, float(config.cooldown_steps)), 0.0, 1.0
            )
            cool = config.min_lr_ratio + (1.0 - config.min_lr_ratio) * 0.5 * (
                1.0 + jnp.cos(jnp.pi * progress)
            )
            mult = jnp.where(
                s < float(config.warmup_steps),
                warm,
                jnp.where(s < float(decay_start), 1.0, cool),
            )
            return base_lr * mult

        return schedule_fn

    muon_lr = _wsd_schedule(config.lr_muon)
    adamw_lr = _wsd_schedule(config.lr_adamw)

    if hasattr(optax, "contrib") and hasattr(optax.contrib, "muon"):
        muon_tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.contrib.muon(learning_rate=muon_lr, weight_decay=config.weight_decay),
        )
    else:
        muon_tx = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=adamw_lr, b1=0.9, b2=0.95, weight_decay=config.weight_decay),
        )

    adamw_tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=adamw_lr, b1=0.9, b2=0.95, weight_decay=config.weight_decay),
    )

    def _label_tree(tree: Any, path: str = "") -> Any:
        if isinstance(tree, Mapping):
            return {k: _label_tree(v, f"{path}.{k}" if path else str(k)) for k, v in tree.items()}
        return classify_param_for_optimizer(path, tuple(tree.shape))

    labels = _label_tree(params)
    return optax.multi_transform({"muon": muon_tx, "adamw": adamw_tx}, labels)


def make_sharded_train_step(model: Any, tx: Any, mesh: Any) -> Any:
    """Create a ``jax.experimental.shard_map`` data-parallel TPU training step."""
    jax, jnp, _, optax = _require_jax_stack()
    from jax.experimental.shard_map import shard_map
    from jax.sharding import PartitionSpec as P

    def _local_step(
        params: Any, opt_state: Any, x: Any, policy_target: Any, wdl_target: Any
    ) -> Any:
        def loss_fn(p: Any) -> Any:
            out = model.apply(p, x)
            pol_loss = optax.softmax_cross_entropy_with_integer_labels(
                out["policy_logits"], policy_target
            ).mean()
            wdl_loss = optax.softmax_cross_entropy(out["wdl_logits"], wdl_target).mean()
            return pol_loss + 0.25 * wdl_loss

        loss, grads = jax.value_and_grad(loss_fn)(params)
        grads = jax.lax.pmean(grads, axis_name="data")
        loss = jax.lax.pmean(loss, axis_name="data")
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, loss

    return jax.jit(
        shard_map(
            _local_step,
            mesh=mesh,
            in_specs=(P(), P(), P("data"), P("data"), P("data")),
            out_specs=(P(), P(), P()),
        )
    )


class LocalShardBatchIterator:
    """Zero-copy ``np.memmap`` batch iterator over local/mounted ``ChessPos64`` shards.

    Designed for Kaggle Private Datasets mounted read-only under ``/kaggle/input/...``
    (214.75 GB free quota, 0 bytes written to ``/kaggle/working``) or local NVMe SSDs.
    """

    def __init__(
        self,
        data_dir: str | Path,
        seed: int = 42,
        start_step: int = 0,
    ) -> None:
        from chessfm.chess_transformer.data import CHESSPOS64_DTYPE

        root = Path(data_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"ChessPos64 data_dir does not exist: {root}")
        shard_paths = sorted(root.glob("*.bin"))
        if not shard_paths:
            raise FileNotFoundError(f"No *.bin ChessPos64 shards found in {root}")

        self.shard_paths: tuple[Path, ...] = tuple(shard_paths)
        self._mmaps: list[np.memmap[Any, Any]] = [
            np.memmap(p, dtype=CHESSPOS64_DTYPE, mode="r") for p in self.shard_paths
        ]
        self._lengths: np.ndarray = np.array([len(m) for m in self._mmaps], dtype=np.int64)
        self.total_records: int = int(np.sum(self._lengths))
        if self.total_records <= 0:
            raise ValueError(f"All shards in {root} are empty")
        self._cum_lengths: np.ndarray = np.cumsum(self._lengths)
        self._rng = np.random.default_rng(int(seed) + int(start_step))
        self.disk_bytes_written: int = 0

    def iter_batches(self, batch_size: int, num_steps: int) -> Iterator[np.ndarray]:
        """Yield ``num_steps`` random-sampled ``CHESSPOS64_DTYPE`` batches."""
        from chessfm.chess_transformer.data import CHESSPOS64_DTYPE

        for _ in range(num_steps):
            indices = self._rng.integers(0, self.total_records, size=batch_size, dtype=np.int64)
            shard_ids = np.searchsorted(self._cum_lengths, indices, side="right")
            out = np.empty(batch_size, dtype=CHESSPOS64_DTYPE)
            for sid in np.unique(shard_ids):
                mask = shard_ids == sid
                base = int(self._cum_lengths[sid - 1]) if sid > 0 else 0
                local_idx = indices[mask] - base
                out[mask] = self._mmaps[int(sid)][local_idx]
            yield out


def run_jax_training(config: JAXTrainConfig) -> dict[str, Any]:
    """Train on TPU from either local/Kaggle Private Dataset ``--data-dir`` or R2 streaming."""
    jax, jnp, _, _ = _require_jax_stack()
    from jax.sharding import Mesh

    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.data import R2RangeRingBuffer, unpack_records_batch

    model_cfg = get_config(config.model_preset)
    model = build_flax_chess_transformer(model_cfg, looped_mode=config.looped_mode)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.safetensors"
    state_file = out_dir / "train_state.json"

    rng = jax.random.PRNGKey(config.seed)
    dummy_x = jnp.zeros(
        (1, 64, model_cfg.input_channels), dtype=jnp.bfloat16 if config.bfloat16 else jnp.float32
    )
    params = model.init(rng, dummy_x)

    start_step = 0
    resume_src: Path | None = None
    if config.checkpoint_path and Path(config.checkpoint_path).is_file():
        resume_src = Path(config.checkpoint_path)
    elif latest_ckpt.is_file():
        resume_src = latest_ckpt

    if resume_src is not None:
        params = load_safetensors_as_flax(resume_src)
        if state_file.is_file():
            try:
                saved_state = json.loads(state_file.read_text(encoding="utf-8"))
                start_step = int(saved_state.get("step", 0))
            except (OSError, ValueError, TypeError):
                start_step = 0

    has_data_source = bool(config.data_dir) or bool(config.shard_urls)
    is_export_only = config.export_only or (
        bool(config.export_safetensors_path) and not has_data_source
    )
    if is_export_only:
        exported_path = None
        if config.export_safetensors_path:
            exported_path = str(
                export_flax_to_safetensors(
                    params,
                    config.export_safetensors_path,
                    metadata={
                        "preset": config.model_preset,
                        "looped": str(config.looped_mode),
                        "step": str(start_step),
                    },
                )
            )
        return {
            "final_step": start_step,
            "final_loss": float("nan"),
            "disk_bytes_written_by_ring": 0,
            "exported_safetensors": exported_path,
        }

    tx = build_jax_optimizer(config, params)
    opt_state = tx.init(params)

    devices = jax.devices()
    mesh = Mesh(np.array(devices), axis_names=("data",))
    step_fn = make_sharded_train_step(model, tx, mesh)

    remaining_steps = max(0, config.total_steps - start_step)
    batch_source: Any
    if config.data_dir:
        batch_source = LocalShardBatchIterator(
            config.data_dir, seed=config.seed, start_step=start_step
        )
    else:
        batch_source = R2RangeRingBuffer(
            shard_urls=config.shard_urls,
            shard_sizes=config.shard_sizes,
            buffer_records=config.ring_buffer_records,
            block_bytes=config.block_bytes,
            seed=config.seed + start_step,
        )
        batch_source.prefill()

    t0 = time.monotonic()
    budget_seconds = config.session_budget_hours * 3600.0
    final_loss = float("nan")
    current_step = start_step
    stopped_for_budget = False

    for raw_batch in batch_source.iter_batches(config.global_batch_size, remaining_steps):
        x_pt, targets_pt = unpack_records_batch(raw_batch)
        x_j = jnp.asarray(x_pt.numpy(), dtype=jnp.bfloat16 if config.bfloat16 else jnp.float32)
        pol_j = jnp.asarray(targets_pt["target_move"].numpy(), dtype=jnp.int32)
        wdl_j = jnp.asarray(targets_pt["wdl_targets"].numpy(), dtype=jnp.float32)
        params, opt_state, loss_val = step_fn(params, opt_state, x_j, pol_j, wdl_j)
        current_step += 1
        final_loss = float(loss_val)

        if current_step % config.save_every == 0:
            export_flax_to_safetensors(
                params,
                latest_ckpt,
                metadata={
                    "preset": config.model_preset,
                    "looped": str(config.looped_mode),
                    "step": str(current_step),
                },
            )
            state_file.write_text(
                json.dumps(
                    {
                        "step": current_step,
                        "total_steps": config.total_steps,
                        "loss": final_loss,
                        "preset": config.model_preset,
                        "looped": config.looped_mode,
                        "elapsed_sec": round(time.monotonic() - t0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        if (time.monotonic() - t0) >= budget_seconds:
            stopped_for_budget = True
            break

    # Always persist latest resumable checkpoint at session end
    export_flax_to_safetensors(
        params,
        latest_ckpt,
        metadata={
            "preset": config.model_preset,
            "looped": str(config.looped_mode),
            "step": str(current_step),
        },
    )
    state_file.write_text(
        json.dumps(
            {
                "step": current_step,
                "total_steps": config.total_steps,
                "loss": final_loss,
                "preset": config.model_preset,
                "looped": config.looped_mode,
                "stopped_for_budget": stopped_for_budget,
                "elapsed_sec": round(time.monotonic() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    exported_path = None
    if config.export_safetensors_path:
        exported_path = str(
            export_flax_to_safetensors(
                params,
                config.export_safetensors_path,
                metadata={
                    "preset": config.model_preset,
                    "looped": str(config.looped_mode),
                    "step": str(current_step),
                },
            )
        )

    return {
        "final_step": current_step,
        "final_loss": final_loss,
        "stopped_for_budget": stopped_for_budget,
        "disk_bytes_written_by_ring": batch_source.disk_bytes_written,
        "exported_safetensors": exported_path,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Dense/Looped ChessTransformer on TPU v5e-8 / TRC with JAX/Flax + Muon"
    )
    parser.add_argument("--preset", default="scale_50m")
    parser.add_argument("--looped", action="store_true", dest="looped_mode")
    parser.add_argument(
        "--global-batch-size",
        "--batch-size",
        dest="global_batch_size",
        type=int,
        default=2048,
    )
    parser.add_argument("--lr-muon", type=float, default=0.02)
    parser.add_argument("--lr-adamw", type=float, default=3e-4)
    parser.add_argument(
        "--total-steps",
        "--steps",
        dest="total_steps",
        type=int,
        default=100_000,
    )
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--cooldown-steps", type=int, default=10_000)
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Local or Kaggle mounted directory (/kaggle/input/...) containing ChessPos64 *.bin shards",
    )
    parser.add_argument("--shard-url", action="append", default=[], dest="shard_urls")
    parser.add_argument("--shard-size", action="append", type=int, default=[], dest="shard_sizes")
    parser.add_argument(
        "--r2-base-url",
        default="",
        help="Base URL for streaming shards shard_000.bin..shard_{N-1}.bin",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help="Number of streaming shards to expand from --r2-base-url",
    )
    parser.add_argument("--ring-buffer-records", type=int, default=524_288)
    parser.add_argument("--output-dir", default="checkpoints/jax_tpu")
    parser.add_argument(
        "--save-every",
        type=int,
        default=2_000,
        help="Save resumable latest.safetensors checkpoint every N steps (default: 2000)",
    )
    parser.add_argument(
        "--session-budget-hours",
        type=float,
        default=8.5,
        help="Wall-clock session budget in hours (e.g. 8.5 for Kaggle 9h limit)",
    )
    parser.add_argument("--export-safetensors", default=None)
    parser.add_argument(
        "--export-only",
        action="store_true",
        dest="export_only",
        help="Skip training and export weights directly to --export-safetensors",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional checkpoint path (.safetensors) to load before training or exporting",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not args.shard_urls and args.r2_base_url and args.num_shards > 0:
        base = args.r2_base_url.rstrip("/")
        args.shard_urls = [f"{base}/shard_{idx:03d}.bin" for idx in range(args.num_shards)]
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    cfg = JAXTrainConfig(
        model_preset=args.preset,
        looped_mode=args.looped_mode,
        global_batch_size=args.global_batch_size,
        lr_muon=args.lr_muon,
        lr_adamw=args.lr_adamw,
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        cooldown_steps=args.cooldown_steps,
        data_dir=args.data_dir,
        shard_urls=tuple(args.shard_urls),
        shard_sizes=tuple(args.shard_sizes),
        ring_buffer_records=args.ring_buffer_records,
        output_dir=args.output_dir,
        export_safetensors_path=args.export_safetensors,
        session_budget_hours=args.session_budget_hours,
        save_every=args.save_every,
        export_only=args.export_only,
        checkpoint_path=args.checkpoint_path,
        seed=args.seed,
    )
    return run_jax_training(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
