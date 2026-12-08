"""Unit, mathematical-invariant & Gate K6 PyTorch<->JAX parity tests for Shootout v2 regimes.

Covers all 4 new 2026 Architecture Shootout v2 regimes:
1. ``gram_schmidt``: 1-scalar orthogonal loop-update gate (attacking cos=0.9999 drift).
2. ``loop_mup``: 1/R residual branch scaling (arXiv:2606.18524).
3. ``arloop``: causal sliding-window depth attention over recent W loop states (arXiv:2611.05234).
4. ``mhc_loop``: manifold-constrained hyper-connections with doubly-stochastic Sinkhorn mixing
   (arXiv:2512.24880).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from chessfm.chess_transformer.config import VALID_LOOP_REGIMES, ChessTransformerConfig, get_config
from chessfm.chess_transformer.jax_tpu import train_jax
from chessfm.chess_transformer.jax_tpu.train_jax import (
    build_flax_chess_transformer,
    classify_param_group,
    export_flax_to_safetensors,
    flax_to_pytorch_state_dict,
    load_safetensors_as_flax_tree,
    pytorch_to_flax_state_dict,
)
from chessfm.chess_transformer.looped_model import (
    ARLoopDepthAttention,
    LoopChessTransformer,
    MHCLoopMixer,
    compute_ouro_loss,
    sinkhorn_knopp,
)
from chessfm.chess_transformer.muon import _is_muon_parameter, build_hybrid_optimizer

SHOOTOUT_V2_REGIMES = ("gram_schmidt", "loop_mup", "arloop", "mhc_loop")


# ---------------------------------------------------------------------------
# Strict CPU Flax/JAX tracer harness (catches any TracerArrayConversionError)
# ---------------------------------------------------------------------------


def _build_strict_flax_harness() -> tuple[Any, Any, Any, dict[str, np.ndarray]]:
    """Build a strict tracer-checking Flax/JAX runtime for CPU Gate K6 parity verification."""

    def _unwrap(obj: Any) -> Any:
        if isinstance(obj, _StrictTracer):
            return obj._arr
        if isinstance(obj, tuple):
            return tuple(_unwrap(v) for v in obj)
        return obj

    class _StrictTracer:
        def __init__(self, arr: Any, dtype: Any = None) -> None:
            self._arr = np.asarray(arr, dtype=dtype)

        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("TracerArrayConversionError: __array__ called on traced array")

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def dtype(self) -> Any:
            return self._arr.dtype

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def astype(self, dtype: Any) -> _StrictTracer:
            return _StrictTracer(self._arr.astype(dtype))

        def reshape(self, shape: Any) -> _StrictTracer:
            return _StrictTracer(self._arr.reshape(shape))

        def squeeze(self, axis: Any = None) -> _StrictTracer:
            return _StrictTracer(np.squeeze(self._arr, axis=axis))

        def __getitem__(self, idx: Any) -> _StrictTracer:
            return _StrictTracer(self._arr[_unwrap(idx)])

        def __add__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr + _unwrap(o))

        def __radd__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(_unwrap(o) + self._arr)

        def __sub__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr - _unwrap(o))

        def __rsub__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(_unwrap(o) - self._arr)

        def __mul__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr * _unwrap(o))

        def __rmul__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(_unwrap(o) * self._arr)

        def __truediv__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr / _unwrap(o))

        def __rtruediv__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(_unwrap(o) / self._arr)

        def __lt__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr < _unwrap(o))

        def __le__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr <= _unwrap(o))

        def __gt__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr > _unwrap(o))

        def __ge__(self, o: Any) -> _StrictTracer:
            return _StrictTracer(self._arr >= _unwrap(o))

        def __eq__(self, o: Any) -> Any:
            return _StrictTracer(self._arr == _unwrap(o))

    class _StrictJnp:
        bfloat16 = np.float32
        float32 = np.float32
        int32 = np.int32

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> _StrictTracer:
            return _StrictTracer(_unwrap(val), dtype=dtype)

        @staticmethod
        def arange(*args: Any, dtype: Any = None) -> _StrictTracer:
            return _StrictTracer(np.arange(*args, dtype=dtype))

        @staticmethod
        def zeros(shape: Any, dtype: Any = None) -> _StrictTracer:
            return _StrictTracer(np.zeros(shape, dtype=dtype))

        @staticmethod
        def ones(shape: Any, dtype: Any = None) -> _StrictTracer:
            return _StrictTracer(np.ones(shape, dtype=dtype))

        @staticmethod
        def zeros_like(x: Any) -> _StrictTracer:
            return _StrictTracer(np.zeros_like(_unwrap(x)))

        @staticmethod
        def full(shape: Any, fill_value: Any, dtype: Any = None) -> _StrictTracer:
            return _StrictTracer(np.full(shape, fill_value, dtype=dtype))

        @staticmethod
        def clip(x: Any, lo: Any, hi: Any) -> _StrictTracer:
            return _StrictTracer(np.clip(_unwrap(x), lo, hi))

        @staticmethod
        def mean(x: Any, axis: Any = None, keepdims: bool = False) -> _StrictTracer:
            return _StrictTracer(np.mean(_unwrap(x), axis=axis, keepdims=keepdims))

        @staticmethod
        def sum(x: Any, axis: Any = None, keepdims: bool = False) -> _StrictTracer:
            return _StrictTracer(np.sum(_unwrap(x), axis=axis, keepdims=keepdims))

        @staticmethod
        def square(x: Any) -> _StrictTracer:
            return _StrictTracer(np.square(_unwrap(x)))

        @staticmethod
        def exp(x: Any) -> _StrictTracer:
            return _StrictTracer(np.exp(_unwrap(x)))

        @staticmethod
        def max(x: Any, axis: Any = None, keepdims: bool = False) -> _StrictTracer:
            return _StrictTracer(np.max(_unwrap(x), axis=axis, keepdims=keepdims))

        @staticmethod
        def maximum(a: Any, b: Any) -> _StrictTracer:
            return _StrictTracer(np.maximum(_unwrap(a), _unwrap(b)))

        @staticmethod
        def minimum(a: Any, b: Any) -> _StrictTracer:
            return _StrictTracer(np.minimum(_unwrap(a), _unwrap(b)))

        @staticmethod
        def swapaxes(x: Any, a: int, b: int) -> _StrictTracer:
            return _StrictTracer(np.swapaxes(_unwrap(x), a, b))

        @staticmethod
        def transpose(x: Any, axes: Any) -> _StrictTracer:
            return _StrictTracer(np.transpose(_unwrap(x), axes))

        @staticmethod
        def einsum(eq: str, *ops: Any) -> _StrictTracer:
            return _StrictTracer(np.einsum(eq, *(_unwrap(o) for o in ops)))

        @staticmethod
        def matmul(a: Any, b: Any) -> _StrictTracer:
            return _StrictTracer(np.matmul(_unwrap(a), _unwrap(b)))

        @staticmethod
        def where(cond: Any, a: Any, b: Any) -> _StrictTracer:
            return _StrictTracer(np.where(_unwrap(cond), _unwrap(a), _unwrap(b)))

        @staticmethod
        def stack(xs: Any, axis: int = 0) -> _StrictTracer:
            return _StrictTracer(np.stack([_unwrap(x) for x in xs], axis=axis))

        @staticmethod
        def concatenate(xs: Any, axis: int = -1) -> _StrictTracer:
            return _StrictTracer(np.concatenate([_unwrap(x) for x in xs], axis=axis))

    class _StrictJax:
        class lax:
            @staticmethod
            def rsqrt(x: Any) -> _StrictTracer:
                return _StrictTracer(1.0 / np.sqrt(_unwrap(x)))

            @staticmethod
            def stop_gradient(x: Any) -> Any:
                return x

            @staticmethod
            def top_k(x: Any, k: int) -> tuple[_StrictTracer, _StrictTracer]:
                arr = _unwrap(x)
                idx = np.argsort(-arr, axis=-1)[..., :k].astype(np.int32)
                vals = np.take_along_axis(arr, idx, axis=-1)
                return _StrictTracer(vals), _StrictTracer(idx)

        class nn:
            @staticmethod
            def softmax(x: Any, axis: int = -1) -> _StrictTracer:
                arr = _unwrap(x).astype(np.float32)
                shifted = arr - np.max(arr, axis=axis, keepdims=True)
                exp_v = np.exp(shifted)
                return _StrictTracer(exp_v / np.sum(exp_v, axis=axis, keepdims=True))

            @staticmethod
            def sigmoid(x: Any) -> _StrictTracer:
                arr = _unwrap(x).astype(np.float32)
                return _StrictTracer(1.0 / (1.0 + np.exp(-arr)))

        class scipy:
            class special:
                @staticmethod
                def logsumexp(x: Any, axis: Any = None, keepdims: bool = False) -> _StrictTracer:
                    arr = _unwrap(x).astype(np.float32)
                    m = np.max(arr, axis=axis, keepdims=True)
                    out = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
                    if not keepdims:
                        out = np.squeeze(out, axis=axis)
                    return _StrictTracer(out.astype(np.float32))

    def _stack_tree(items: list[Any]) -> Any:
        first = items[0]
        if isinstance(first, _StrictTracer):
            return _StrictTracer(np.stack([x._arr for x in items], axis=0))
        if isinstance(first, tuple):
            return tuple(_stack_tree([it[i] for it in items]) for i in range(len(first)))
        if isinstance(first, dict):
            return {k: _stack_tree([it[k] for it in items]) for k in first}
        return items

    active_params: dict[str, np.ndarray] = {}
    scope_stack: list[str] = []

    class _ScopedModule:
        def __init__(self, *args: Any, name: str | None = None, **kwargs: Any) -> None:
            self.name = name
            self._parent_scope = tuple(scope_stack)
            fields: list[str] = []
            for cls in reversed(type(self).__mro__):
                if cls in (object, _ScopedModule):
                    continue
                for fname in getattr(cls, "__annotations__", {}):
                    if fname not in fields:
                        fields.append(fname)
            for fname, val in zip(fields, args, strict=False):
                setattr(self, fname, val)
            for fname in fields[len(args) :]:
                if fname in kwargs:
                    setattr(self, fname, kwargs.pop(fname))
                elif hasattr(type(self), fname):
                    setattr(self, fname, getattr(type(self), fname))
            for k, v in kwargs.items():
                setattr(self, k, v)
            if hasattr(self, "setup") and callable(self.setup):
                if self.name is not None:
                    scope_stack.append(self.name)
                try:
                    self.setup()
                finally:
                    if self.name is not None:
                        scope_stack.pop()

        def __init_subclass__(cls, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            if "__call__" in cls.__dict__:
                orig_call = cls.__dict__["__call__"]

                def _wrapped_call(self: Any, *args: Any, **kw: Any) -> Any:
                    saved = list(scope_stack)
                    if self.name is not None:
                        scope_stack[:] = [*self._parent_scope, self.name]
                    try:
                        return orig_call(self, *args, **kw)
                    finally:
                        scope_stack[:] = saved

                cls.__call__ = _wrapped_call  # type: ignore[method-assign]

        def is_initializing(self) -> bool:
            return False

        def param(
            self,
            name: str,
            init_fn: Any,
            shape: tuple[int, ...],
            dtype: Any = np.float32,
        ) -> np.ndarray:
            del init_fn, dtype
            key = ".".join((*scope_stack, name))
            arr = active_params[key]
            assert arr.shape == shape, f"Shape mismatch on {key}: {arr.shape} != {shape}"
            return arr

    class _ScopedDense:
        def __init__(
            self,
            features: int,
            use_bias: bool = True,
            name: str | None = None,
            **kwargs: Any,
        ) -> None:
            self.features = features
            self.use_bias = use_bias
            self.name = name
            self.dtype = kwargs.get("dtype", np.float32)
            self._parent_scope = tuple(scope_stack)

        def __call__(self, x: Any) -> _StrictTracer:
            arr = _unwrap(x).astype(np.float32)
            base_scope = self._parent_scope if self._parent_scope else tuple(scope_stack)
            prefix = (*base_scope, self.name) if self.name is not None else base_scope
            kernel = active_params[".".join((*prefix, "kernel"))].astype(np.float32)
            out = arr @ kernel
            if self.use_bias:
                bias = active_params[".".join((*prefix, "bias"))].astype(np.float32)
                out = out + bias
            return _StrictTracer(out.astype(self.dtype))

    class _ScopedEmbed:
        def __init__(
            self,
            num_embeddings: int,
            features: int,
            name: str | None = None,
            **kwargs: Any,
        ) -> None:
            del num_embeddings, features
            self.name = name
            self.dtype = kwargs.get("dtype", np.float32)
            self._parent_scope = tuple(scope_stack)

        def __call__(self, idx: Any) -> _StrictTracer:
            base_scope = self._parent_scope if self._parent_scope else tuple(scope_stack)
            prefix = (*base_scope, self.name) if self.name is not None else base_scope
            table = active_params[".".join((*prefix, "embedding"))].astype(np.float32)
            return _StrictTracer(table[_unwrap(idx)].astype(self.dtype))

    class _FakeInit:
        ones = staticmethod(lambda *a, **kw: None)
        zeros = staticmethod(lambda *a, **kw: None)
        normal = staticmethod(lambda stddev=0.02: lambda *a, **kw: None)
        lecun_normal = staticmethod(lambda: lambda *a, **kw: None)

    class _ScopedNn:
        Module = _ScopedModule
        Dense = _ScopedDense
        Embed = _ScopedEmbed
        initializers = _FakeInit()

        @staticmethod
        def compact(fn: Any) -> Any:
            return fn

        @staticmethod
        def silu(x: Any) -> _StrictTracer:
            arr = _unwrap(x).astype(np.float32)
            return _StrictTracer(arr / (1.0 + np.exp(-arr)))

        @staticmethod
        def remat(fn: Any, **kwargs: Any) -> Any:
            del kwargs
            return fn

        @staticmethod
        def scan(fn: Any, **kwargs: Any) -> Any:
            del kwargs

            def _run(mdl: Any, carry: Any, xs: Any) -> tuple[Any, Any]:
                xs_arr = _unwrap(xs)
                outs: list[Any] = []
                for i in range(xs_arr.shape[0]):
                    carry, y = fn(mdl, carry, _StrictTracer(np.asarray(xs_arr[i], dtype=np.int32)))
                    outs.append(y)
                return carry, _stack_tree(outs)

            return _run

    return _StrictJax(), _StrictJnp(), _ScopedNn(), active_params


# ---------------------------------------------------------------------------
# 1. Config & CLI Validation
# ---------------------------------------------------------------------------


def test_shootout_v2_config_and_cli_validation() -> None:
    """Verify all 4 Shootout v2 regimes are valid, flag-gated, and validate hyperparameters."""
    for regime in SHOOTOUT_V2_REGIMES:
        assert regime in VALID_LOOP_REGIMES
        cfg = get_config("loop_tiny_test", loop_regime=regime)
        assert cfg.is_looped

    with pytest.raises(ValueError, match="loop_mup_alpha"):
        get_config("loop_tiny_test", loop_regime="loop_mup", loop_mup_alpha=0.0)
    with pytest.raises(ValueError, match="arloop_window"):
        get_config("loop_tiny_test", loop_regime="arloop", arloop_window=0)
    with pytest.raises(ValueError, match="mhc_streams"):
        get_config("loop_tiny_test", loop_regime="mhc_loop", mhc_streams=1)
    with pytest.raises(ValueError, match="mhc_sinkhorn_iters"):
        get_config("loop_tiny_test", loop_regime="mhc_loop", mhc_sinkhorn_iters=0)
    with pytest.raises(ValueError, match="n_iters"):
        sinkhorn_knopp(torch.zeros(2, 2), n_iters=0)
    with pytest.raises(ValueError, match="window_size"):
        ARLoopDepthAttention(64, window_size=0)
    with pytest.raises(ValueError, match="num_streams"):
        MHCLoopMixer(num_streams=1)
    with pytest.raises(ValueError, match="sinkhorn_iters"):
        MHCLoopMixer(num_streams=2, sinkhorn_iters=0)

    # Verify CLI parsing in train_jax
    for regime in SHOOTOUT_V2_REGIMES:
        args = train_jax.parse_args(
            [
                "--preset",
                "loop_1m",
                "--looped",
                "--loop-regime",
                regime,
                "--gs-alpha-init",
                "0.5",
                "--loop-mup-alpha",
                "0.125",
                "--arloop-window",
                "4",
                "--mhc-streams",
                "2",
                "--mhc-sinkhorn-iters",
                "10",
            ]
        )
        assert args.loop_regime == regime
        jcfg = train_jax.JAXTrainConfig(
            model_preset=args.preset,
            looped_mode=args.looped_mode,
            loop_regime=args.loop_regime,
            gs_alpha_init=args.gs_alpha_init,
            loop_mup_alpha=args.loop_mup_alpha,
            arloop_window=args.arloop_window,
            mhc_streams=args.mhc_streams,
            mhc_sinkhorn_iters=args.mhc_sinkhorn_iters,
        )
        assert jcfg.loop_regime == regime

    # Verify Gate K4 optimizer grouping
    assert classify_param_group("params.gs_alpha", (1,)) == "adamw_nodecay"
    assert classify_param_group("params.mhc_mixer.res_logits", (2, 2)) == "adamw_nodecay"
    assert classify_param_group("params.mhc_mixer.pre_logits", (2,)) == "adamw_nodecay"
    assert classify_param_group("params.arloop_attn.q_proj.kernel", (128, 32)) == "muon"
    assert classify_param_group("params.arloop_attn.norm.scale", (128,)) == "adamw_nodecay"


# ---------------------------------------------------------------------------
# 2. Forward + Backward Finite Gradients & Controlled Param Counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", SHOOTOUT_V2_REGIMES)
def test_shootout_v2_pytorch_forward_backward_and_ouro_supervision(regime: str) -> None:
    """Every Shootout v2 regime runs clean forward+backward with finite non-NaN gradients."""
    torch.manual_seed(123)
    cfg = get_config(
        "loop_tiny_test",
        bias_type="gab",
        loop_regime=regime,
        default_loops=4,
        max_loops=16,
    )
    model = LoopChessTransformer(cfg).train()
    x = torch.randn(2, 64, 112)
    out = model(x, num_loops=4, return_loop_outputs=True)

    assert out["policy_logits"].shape == (2, 1968)
    assert out["wdl_logits"].shape == (2, 3)
    assert out["halt_probs"].shape == (2, 4)
    assert len(out["loop_outputs"]) == 4
    assert torch.allclose(out["halt_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)

    loop_losses = [
        lo["policy_logits"].pow(2).mean()
        + lo["wdl_logits"].pow(2).mean()
        + lo["hl_gauss_logits"].pow(2).mean()
        + lo["mlh"].pow(2).mean()
        + lo["pv_logits"].pow(2).mean()
        for lo in out["loop_outputs"]
    ]
    loss, _ = compute_ouro_loss(loop_losses, out["halt_probs"], beta=0.05)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {regime} param {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {regime} param {name}"

    if regime == "gram_schmidt":
        assert model.gs_alpha is not None and float(model.gs_alpha.grad.abs().item()) > 0.0
    if regime == "arloop":
        assert model.arloop_attn is not None
        assert float(model.arloop_attn.q_proj.weight.grad.abs().max().item()) > 0.0
    if regime == "mhc_loop":
        assert model.mhc_mixer is not None
        assert float(model.mhc_mixer.res_logits.grad.abs().max().item()) > 0.0


def test_controlled_ablation_param_counts() -> None:
    """gram_schmidt adds EXACTLY +1 scalar param over ouro_halt; loop_mup adds +0 params."""
    base_cfg = get_config("loop_1m", loop_regime="ouro_halt")
    gs_cfg = get_config("loop_1m", loop_regime="gram_schmidt")
    mup_cfg = get_config("loop_1m", loop_regime="loop_mup")

    n_base = LoopChessTransformer(base_cfg).parameter_count()
    n_gs = LoopChessTransformer(gs_cfg).parameter_count()
    n_mup = LoopChessTransformer(mup_cfg).parameter_count()

    assert n_base == 928_291
    assert n_gs == n_base + 1
    assert n_mup == n_base


# ---------------------------------------------------------------------------
# 3. Mathematical Invariants for All 4 New Regimes
# ---------------------------------------------------------------------------


def test_gram_schmidt_exact_orthogonality_and_zero_gate_equivalence() -> None:
    """sigmoid(gs_alpha)->1 yields |cos(dh_r, dh_{r-1})| < 1e-5; sigmoid->0 matches ouro_halt."""
    torch.manual_seed(7)
    cfg_ouro = get_config(
        "loop_tiny_test", bias_type="gab", loop_regime="ouro_halt", default_loops=6
    )
    cfg_gs_orth = replace(cfg_ouro, loop_regime="gram_schmidt", gs_alpha_init=20.0)
    cfg_gs_off = replace(cfg_ouro, loop_regime="gram_schmidt", gs_alpha_init=-20.0)

    m_ouro = LoopChessTransformer(cfg_ouro).eval()
    m_orth = LoopChessTransformer(cfg_gs_orth).eval()
    m_off = LoopChessTransformer(cfg_gs_off).eval()

    # Copy identical backbone weights into both gram_schmidt models
    ouro_sd = m_ouro.state_dict()
    m_orth.load_state_dict({**ouro_sd, "gs_alpha": torch.tensor([20.0])})
    m_off.load_state_dict({**ouro_sd, "gs_alpha": torch.tensor([-20.0])})

    x = torch.randn(3, 64, 112)
    with torch.no_grad():
        out_ouro, traj_ouro = m_ouro.forward_trajectory(x, num_loops=6)
        _, traj_orth = m_orth.forward_trajectory(x, num_loops=6)
        out_off, _ = m_off.forward_trajectory(x, num_loops=6)

    # 1. Loop 1 (r=0) has NO projection -> bit-identical to ouro_halt loop 1
    assert torch.allclose(traj_orth["states"][1], traj_ouro["states"][1], atol=1e-6)

    # 2. For every loop r >= 2, dh_r = states[r] - states[r-1] is orthogonal to dh_{r-1}
    states = traj_orth["states"]  # length 7: [h_0, h_1, ..., h_6]
    deltas = [states[r] - states[r - 1] for r in range(1, len(states))]
    for r in range(1, len(deltas)):
        d_prev = deltas[r - 1].double()
        d_cur = deltas[r].double()
        cos = (d_cur * d_prev).sum(dim=-1) / (
            d_cur.norm(dim=-1).clamp(min=1e-12) * d_prev.norm(dim=-1).clamp(min=1e-12)
        )
        max_abs_cos = float(cos.abs().max().item())
        assert max_abs_cos < 1e-5, f"Loop {r} cos(dh_r, dh_{{r-1}}) = {max_abs_cos:.3e} >= 1e-5"

    # 3. With gs_alpha = -20.0 (sigmoid ~ 2e-9), gram_schmidt matches ouro_halt
    max_diff_off = float((out_off["policy_logits"] - out_ouro["policy_logits"]).abs().max().item())
    assert max_diff_off < 1e-4


def test_loop_mup_exact_one_over_r_delta_scaling() -> None:
    """loop_mup scales core delta by exact 1 / R (and custom loop_mup_alpha when configured)."""
    torch.manual_seed(11)
    cfg_ouro = get_config(
        "loop_tiny_test", bias_type="gab", loop_regime="ouro_halt", default_loops=4
    )
    cfg_mup = replace(cfg_ouro, loop_regime="loop_mup")
    cfg_custom = replace(cfg_ouro, loop_regime="loop_mup", loop_mup_alpha=0.3)

    m_ouro = LoopChessTransformer(cfg_ouro).eval()
    m_mup = LoopChessTransformer(cfg_mup).eval()
    m_custom = LoopChessTransformer(cfg_custom).eval()
    m_mup.load_state_dict(m_ouro.state_dict())
    m_custom.load_state_dict(m_ouro.state_dict())

    x = torch.randn(2, 64, 112)
    with torch.no_grad():
        _, t_ouro = m_ouro.forward_trajectory(x, num_loops=8)
        _, t_mup8 = m_mup.forward_trajectory(x, num_loops=8)
        _, t_mup4 = m_mup.forward_trajectory(x, num_loops=4)
        _, t_custom = m_custom.forward_trajectory(x, num_loops=8)
        # Also verify standalone forward_core_step defaults to default_loops=4 and supports total_loops=R
        h0 = m_mup.forward_prelude(x)
        h1_step_default = m_mup.forward_core_step(h0, h0, loop_idx=0)
        h1_step_r8 = m_mup.forward_core_step(h0, h0, loop_idx=0, total_loops=8)

    dh_ouro = t_ouro["states"][1] - t_ouro["states"][0]
    dh_mup8 = t_mup8["states"][1] - t_mup8["states"][0]
    dh_mup4 = t_mup4["states"][1] - t_mup4["states"][0]
    dh_custom = t_custom["states"][1] - t_custom["states"][0]

    assert torch.allclose(dh_mup8, dh_ouro / 8.0, atol=1e-6)
    assert torch.allclose(dh_mup4, dh_ouro / 4.0, atol=1e-6)
    assert torch.allclose(dh_custom, dh_ouro * 0.3, atol=1e-6)
    assert torch.allclose(h1_step_default, t_mup4["states"][1], atol=1e-6)
    assert torch.allclose(h1_step_r8, t_mup8["states"][1], atol=1e-6)

    with pytest.raises(ValueError, match="total_loops"):
        m_mup.forward_core_step(h0, h0, loop_idx=0, total_loops=0)


def test_arloop_strict_causal_window_zero_future_leakage() -> None:
    """arloop attends ONLY to valid causal past window [r-W+1..r] with zero future/outside leakage."""
    torch.manual_seed(19)
    w = 4
    attn = ARLoopDepthAttention(d_model=64, window_size=w).eval()
    h = torch.randn(2, 64, 64)
    hist_a = torch.randn(2, w, 64, 64)
    hist_a[:, -1] = h

    # At loop_idx = 0, ONLY slot w-1 is valid; mutating slots 0..w-2 must have EXACT 0.0 effect!
    hist_b = hist_a.clone()
    hist_b[:, :-1] = torch.randn_like(hist_b[:, :-1]) * 100.0
    with torch.no_grad():
        out_a0 = attn(h, hist_a, loop_idx=0)
        out_b0 = attn(h, hist_b, loop_idx=0)
    assert float((out_a0 - out_b0).abs().max().item()) == 0.0

    # At loop_idx = 1, ONLY slots w-2 and w-1 are valid; mutating slots 0..w-3 has EXACT 0.0 effect!
    hist_c = hist_a.clone()
    hist_c[:, :-2] = torch.randn_like(hist_c[:, :-2]) * 100.0
    with torch.no_grad():
        out_a1 = attn(h, hist_a, loop_idx=1)
        out_c1 = attn(h, hist_c, loop_idx=1)
    assert float((out_a1 - out_c1).abs().max().item()) == 0.0

    # Full model causality: running R=4 vs R=8 yields bit-identical states[0..4] (zero future leakage)
    cfg = get_config(
        "loop_tiny_test", bias_type="gab", loop_regime="arloop", arloop_window=3, default_loops=4
    )
    model = LoopChessTransformer(cfg).eval()
    x = torch.randn(2, 64, 112)
    with torch.no_grad():
        _, traj4 = model.forward_trajectory(x, num_loops=4)
        _, traj8 = model.forward_trajectory(x, num_loops=8)
    for r in range(5):
        assert float((traj4["states"][r] - traj8["states"][r]).abs().max().item()) == 0.0


@pytest.mark.parametrize("num_streams", [2, 4])
def test_mhc_loop_sinkhorn_doubly_stochastic_invariant(num_streams: int) -> None:
    """mHC Sinkhorn-Knopp matrix is strictly doubly stochastic (rows=cols=1, >=0, ||H||_2 <= 1)."""
    torch.manual_seed(31)
    mixer10 = MHCLoopMixer(num_streams=num_streams, sinkhorn_iters=10)
    mixer100 = MHCLoopMixer(num_streams=num_streams, sinkhorn_iters=100)

    cases = [
        (mixer10, mixer10.res_logits.detach().clone()),
        (mixer10, torch.randn(num_streams, num_streams) * 0.75),
        (mixer100, torch.randn(num_streams, num_streams) * 2.5),
    ]
    for mixer, logits in cases:
        with torch.no_grad():
            mixer.res_logits.copy_(logits)
            mat = mixer.mixing_matrix()
        assert mat.shape == (num_streams, num_streams)
        assert float(mat.min().item()) >= 0.0
        assert torch.allclose(mat.sum(dim=-1), torch.ones(num_streams), atol=1e-5)
        assert torch.allclose(mat.sum(dim=-2), torch.ones(num_streams), atol=1e-5)
        # Spectral norm of any doubly-stochastic matrix is strictly <= 1.0
        sv_max = float(torch.linalg.svdvals(mat)[0].item())
        assert sv_max <= 1.0 + 1e-5


# ---------------------------------------------------------------------------
# 4. Gate K6 PyTorch <-> Flax Parity for ALL 4 New Regimes (Fixed & PLN!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("regime", SHOOTOUT_V2_REGIMES)
def test_shootout_v2_gate_k6_pytorch_flax_parity_and_pln(
    regime: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exact .safetensors roundtrip + Gate K6 PyTorch<->Flax parity (<1e-4, KL<1e-6) for all 4 regimes."""
    strict_jax, strict_jnp, scoped_nn, active_params = _build_strict_flax_harness()
    monkeypatch.setattr(
        train_jax,
        "_require_jax_stack",
        lambda: (strict_jax, strict_jnp, scoped_nn, None),
    )

    torch.manual_seed(2026)
    cfg = get_config(
        "loop_tiny_test",
        bias_type="gab",
        loop_regime=regime,
        default_loops=4,
        max_loops=12,
        gs_alpha_init=0.75,
        arloop_window=3,
        mhc_streams=3,
        mhc_sinkhorn_iters=10,
    )
    pt_model = LoopChessTransformer(cfg).eval()
    # Perturb non-zero logits in mhc_mixer so asymmetric Sinkhorn weights are rigorously tested!
    if regime == "mhc_loop" and pt_model.mhc_mixer is not None:
        with torch.no_grad():
            pt_model.mhc_mixer.res_logits.copy_(torch.randn(3, 3))
            pt_model.mhc_mixer.pre_logits.copy_(torch.randn(3))
            pt_model.mhc_mixer.post_logits.copy_(torch.randn(3))
            pt_model.mhc_mixer.out_logits.copy_(torch.randn(3))

    pt_sd = {k: v.detach().cpu().numpy() for k, v in pt_model.state_dict().items()}
    flax_flat = pytorch_to_flax_state_dict(pt_sd)

    # 1. Exact .safetensors roundtrip (Flax -> safetensors -> Flax -> PyTorch)
    ckpt_path = tmp_path / f"{regime}.safetensors"
    export_flax_to_safetensors(flax_flat, ckpt_path, metadata={"loop_regime": regime})
    loaded_tree = load_safetensors_as_flax_tree(ckpt_path, as_jax=False)
    rt_pt = flax_to_pytorch_state_dict(loaded_tree)
    assert set(rt_pt.keys()) == set(pt_sd.keys())
    for k in pt_sd:
        assert np.allclose(rt_pt[k], pt_sd[k], atol=1e-7), f"Roundtrip mismatch on {regime} key {k}"

    loaded_flat = train_jax._flatten_param_tree(loaded_tree["params"])
    active_params.clear()
    active_params.update(loaded_flat)

    x_np = np.random.default_rng(77).standard_normal((2, 64, 112)).astype(np.float32)
    x_traced = strict_jnp.asarray(x_np)

    # 2. Fixed-loop Gate K6 parity (both return_all_loops=False and True + return_loop_states=True)
    flax_fixed = build_flax_chess_transformer(
        cfg, looped_mode=True, compute_dtype=np.float32, use_remat=True
    )
    fx_eval = flax_fixed(x_traced, return_all_loops=False, return_loop_states=True, train=False)
    with torch.no_grad():
        pt_eval, pt_traj = pt_model.forward_trajectory(torch.from_numpy(x_np), num_loops=4)

    for hkey in ("policy_logits", "wdl_logits", "hl_gauss_logits", "mlh", "pv_logits"):
        diff = float(np.max(np.abs(fx_eval[hkey]._arr - pt_eval[hkey].numpy())))
        assert diff < 1e-4, f"{regime} fixed {hkey} max_abs_diff={diff}"

    pt_pol = pt_eval["policy_logits"]
    fx_pol = torch.from_numpy(fx_eval["policy_logits"]._arr)
    lp = torch.log_softmax(pt_pol, dim=-1)
    lq = torch.log_softmax(fx_pol, dim=-1)
    kl = float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item())
    assert kl < 1e-6, f"{regime} fixed policy_kl={kl}"

    # Verify loop_states (R, B, 64, d) parity
    pt_states = torch.stack(pt_traj["states"][1:], dim=0).numpy()
    fx_states = fx_eval["loop_states"]._arr
    assert fx_states.shape == pt_states.shape
    assert float(np.max(np.abs(fx_states - pt_states))) < 1e-4

    # 3. Static-scan PLN parity (scan_loops=6, active_loops in {2, 4, 6}, zero TracerArrayConversionError)
    flax_pln = build_flax_chess_transformer(
        cfg, looped_mode=True, compute_dtype=np.float32, use_remat=True, scan_loops=6
    )
    for act_r in (2, 4, 6):
        fx_pln = flax_pln(
            x_traced,
            return_all_loops=True,
            return_loop_states=True,
            train=True,
            active_loops=strict_jnp.asarray(np.asarray(act_r, dtype=np.int32)),
        )
        with torch.no_grad():
            pt_act = pt_model(torch.from_numpy(x_np), num_loops=act_r, return_loop_outputs=True)

        for hkey in ("policy_logits", "wdl_logits", "hl_gauss_logits", "mlh", "pv_logits"):
            diff = float(np.max(np.abs(fx_pln[hkey]._arr - pt_act[hkey].numpy())))
            assert diff < 1e-4, f"{regime} PLN R={act_r} {hkey} max_abs_diff={diff}"

        hp_fx = fx_pln["halt_probs"]._arr
        hp_pt = pt_act["halt_probs"].numpy()
        assert hp_fx.shape == (2, 6)
        assert float(np.max(np.abs(hp_fx[:, :act_r] - hp_pt))) < 1e-5
        if act_r < 6:
            assert float(np.max(np.abs(hp_fx[:, act_r:]))) == 0.0
        assert np.allclose(hp_fx.sum(axis=-1), 1.0, atol=1e-5)


def test_existing_configs_remain_backward_compatible() -> None:
    """Confirm default presets (scale_50m, loop_1m, loop_50m) retain exact historical configs."""
    assert ChessTransformerConfig().loop_regime == "none"
    assert get_config("loop_1m").loop_regime == "ouro_halt"
    assert get_config("loop_50m").loop_regime == "ouro_halt"
    assert get_config("scale_50m").loop_regime == "none"


@pytest.mark.parametrize("regime", ("ouro_halt", *SHOOTOUT_V2_REGIMES))
def test_shootout_v2_pytorch_jax_optimizer_routing_parity(regime: str) -> None:
    """PyTorch build_hybrid_optimizer / _is_muon_parameter matches JAX classify_param_group 1:1."""
    cfg = get_config(
        "loop_tiny_test",
        bias_type="gab",
        loop_regime=regime,
        default_loops=4,
        max_loops=12,
        mhc_streams=2,
    )
    model = LoopChessTransformer(cfg)
    hybrid = build_hybrid_optimizer(model, muon_smolgen=False)

    muon_ids = (
        {id(p) for grp in hybrid.muon.param_groups for p in grp["params"]}
        if hybrid.muon is not None
        else set()
    )
    adamw_decay_ids: set[int] = set()
    adamw_nodecay_ids: set[int] = set()
    if hybrid.adamw is not None:
        for grp in hybrid.adamw.param_groups:
            if float(grp["weight_decay"]) > 0.0:
                adamw_decay_ids.update(id(p) for p in grp["params"])
            else:
                adamw_nodecay_ids.update(id(p) for p in grp["params"])

    mismatches: list[tuple[str, tuple[int, ...], str, str]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in muon_ids:
            pt_group = "muon"
        elif pid in adamw_decay_ids:
            pt_group = "adamw_decay"
        else:
            assert pid in adamw_nodecay_ids, f"Unassigned param {name}"
            pt_group = "adamw_nodecay"

        assert (pt_group == "muon") == _is_muon_parameter(name, param, muon_smolgen=False)
        jax_group = classify_param_group(f"params.{name}", tuple(param.shape))
        if pt_group != jax_group:
            mismatches.append((name, tuple(param.shape), pt_group, jax_group))

    assert mismatches == [], f"PyTorch vs JAX optimizer group mismatch for {regime}: {mismatches}"
    if regime == "mhc_loop" and model.mhc_mixer is not None:
        assert not _is_muon_parameter(
            "mhc_mixer.res_logits", model.mhc_mixer.res_logits, muon_smolgen=False
        )
        assert id(model.mhc_mixer.res_logits) in adamw_nodecay_ids


def test_sinkhorn_extreme_logit_gap_doubly_stochastic_finite_grad_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Log-domain Sinkhorn stays doubly-stochastic with finite grads and PyTorch<->JAX parity at gap=-1000."""
    extreme_np = np.array([[0.0, -1000.0], [0.5, -1001.0]], dtype=np.float32)

    # 1. Direct PyTorch forward + backward stress test (previously NaN at gap <= -104)
    logits = torch.tensor(extreme_np, dtype=torch.float32, requires_grad=True)
    mat = sinkhorn_knopp(logits, n_iters=10)
    assert torch.isfinite(mat).all()
    row_err = float((mat.sum(dim=-1) - 1.0).abs().max().item())
    col_err = float((mat.sum(dim=-2) - 1.0).abs().max().item())
    assert row_err < 1e-5, f"row_err={row_err}"
    assert col_err < 1e-5, f"col_err={col_err}"

    loss = (mat * torch.tensor([[1.0, 2.0], [3.0, 4.0]])).sum()
    loss.backward()
    grad_finite = logits.grad is not None and bool(torch.isfinite(logits.grad).all().item())
    assert grad_finite is True

    # 2. Gate K6 PyTorch <-> Flax parity under the exact same extreme res_logits
    strict_jax, strict_jnp, scoped_nn, active_params = _build_strict_flax_harness()
    monkeypatch.setattr(
        train_jax,
        "_require_jax_stack",
        lambda: (strict_jax, strict_jnp, scoped_nn, None),
    )

    torch.manual_seed(99)
    cfg = get_config(
        "loop_tiny_test",
        bias_type="gab",
        loop_regime="mhc_loop",
        default_loops=4,
        max_loops=8,
        mhc_streams=2,
        mhc_sinkhorn_iters=10,
    )
    pt_model = LoopChessTransformer(cfg).eval()
    assert pt_model.mhc_mixer is not None
    with torch.no_grad():
        pt_model.mhc_mixer.res_logits.copy_(torch.from_numpy(extreme_np))

    pt_sd = {k: v.detach().cpu().numpy() for k, v in pt_model.state_dict().items()}
    ckpt_path = tmp_path / "mhc_extreme.safetensors"
    export_flax_to_safetensors(pytorch_to_flax_state_dict(pt_sd), ckpt_path)
    loaded_tree = load_safetensors_as_flax_tree(ckpt_path, as_jax=False)
    active_params.clear()
    active_params.update(train_jax._flatten_param_tree(loaded_tree["params"]))

    flax_model = build_flax_chess_transformer(
        cfg, looped_mode=True, compute_dtype=np.float32, use_remat=False
    )
    x_np = np.random.default_rng(1234).standard_normal((2, 64, 112)).astype(np.float32)
    fx_out = flax_model(strict_jnp.asarray(x_np), return_all_loops=False, train=False)
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(x_np), num_loops=4)

    fx_pol = fx_out["policy_logits"]._arr
    pt_pol = pt_out["policy_logits"].numpy()
    assert np.isfinite(fx_pol).all()
    assert np.isfinite(pt_pol).all()
    assert float(np.max(np.abs(fx_pol - pt_pol))) < 1e-4
