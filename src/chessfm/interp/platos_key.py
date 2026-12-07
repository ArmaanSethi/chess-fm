"""INTERP #9-v2: Chess "Plato's Key" — Functional Cross-Architecture & Cross-Scale Representation Transplantation.

Implements pure closed-form Orthogonal / Semi-Orthogonal Procrustes alignment
plus a single global scalar via thin SVD (zero gradient descent), inspired by
Stanford Hazy Research's *Plato's Key* (Nov 2026), together with an
unconstrained closed-form Ridge regression control baseline and exact chess
oracle functional transplantation tests:

1. ``PlatosKeyTransform`` & ``fit_platos_key``:
   Centers donor ``(N, d_d)`` and recipient ``(N, d_r)`` 64-square hidden states
   in float64, solves thin SVD of ``X_dc^T X_rc = U S V^T``, forms the strictly
   orthogonal / semi-orthogonal map ``R = U V^T``, and computes the exact
   closed-form optimal global scalar ``alpha = <X_dc R, X_rc>_F / ||X_dc R||_F^2``.
2. ``RidgeLinearTransform`` & ``fit_ridge_map``:
   Closed-form unconstrained linear control ``(X_dc^T X_dc + lambda I)^{-1} X_dc^T X_rc``.
3. ``extract_layer_states``, ``extract_native_outputs``, & ``forward_from_graft``:
   Mid-forward-pass state extraction and grafting for both dense
   ``ChessTransformer`` (at layer ``L``) and looped ``LoopChessTransformer``
   (at loop ``r`` across all 4 looped regimes), preserving bit-exact identity
   graft parity (``max_abs_diff < 1e-5``).
4. ``evaluate_transplantation``:
   Exact Stockfish / move-oracle evaluation on disjoint test boards:
   - Full-board graft (``Donor(A) -> Recipient(A)``): legal & raw top-1 accuracy,
     ``delta_top1_acc``, donor/recipient top-1 agreement, policy KL, WDL
     accuracy/agreement, and test-set ``R^2`` / cosine similarity.
   - Counterfactual board swap (``Donor(B) -> Recipient(A)`` where ``B = roll(A, 1)``):
     exact flip rate, legal-on-B & unconstrained match to ``Donor(B)`` and
     ``Stockfish(B)``, compared directly against the **Recipient Self-Swap Ceiling**
     (``Recipient(B) -> Recipient(A)``) to quantify causal transport fraction.
   - Seamless cross-scale "thought injection" (``d_d != d_r``, e.g., ``50M -> 1M``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.move_vocab import MOVE_FROM_SQ, MOVE_TO_SQ
from chessfm.interp.loop_dynamics import compute_step_deltas, mann_whitney_u

_VALID_AMP_DTYPES = frozenset({"none", "fp16", "bf16"})


def _finite_or_none(value: float) -> float | None:
    """Return ``float(value)`` if finite, else ``None`` (prevents JSON ``NaN``/``Inf``)."""
    val = float(value)
    return val if math.isfinite(val) else None


# ---------------------------------------------------------------------------
# Internal numerical & model-inspection helpers
# ---------------------------------------------------------------------------


def _to_2d_float64(states: np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    """Convert ``(N, D)`` or ``(B, S, D)`` activations into contiguous 2D float64 array."""
    arr = (
        states.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(states, torch.Tensor)
        else np.asarray(states, dtype=np.float64)
    )
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, D) or 3D (B, S, D), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def compute_reconstruction_metrics(
    x_pred: np.ndarray | torch.Tensor,
    x_true: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute exact float64 ``R^2``, mean cosine similarity, MSE, and relative L2 error."""
    pred = _to_2d_float64(x_pred, "x_pred")
    true = _to_2d_float64(x_true, "x_true")
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: x_pred {pred.shape} vs x_true {true.shape}")

    diff = pred - true
    ss_res = float(np.sum(diff * diff))
    true_centered = true - true.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum(true_centered * true_centered))
    if ss_tot > eps:
        r2 = 1.0 - (ss_res / ss_tot)
    else:
        r2 = 1.0 if ss_res <= eps else 0.0

    mse = float(ss_res / pred.size)
    true_norm = float(np.linalg.norm(true))
    rel_l2 = float(np.linalg.norm(diff) / true_norm) if true_norm > eps else 0.0

    dots = np.sum(pred * true, axis=-1)
    norms = np.linalg.norm(pred, axis=-1) * np.linalg.norm(true, axis=-1)
    valid = norms > eps
    cosine = float(np.mean(dots[valid] / norms[valid])) if np.any(valid) else 0.0

    return {
        "r2": float(r2),
        "cosine": float(cosine),
        "mse": float(mse),
        "relative_l2": float(rel_l2),
    }


def compute_orthogonality_error(rotation: np.ndarray) -> float:
    """Compute Frobenius orthogonality error ``||R^T R - I||_F`` (or ``||R R^T - I||_F`` if ``d_d < d_r``)."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"rotation must be 2D, got shape {r.shape}")
    d_d, d_r = r.shape
    if d_d >= d_r:
        gram = r.T @ r
        eye = np.eye(d_r, dtype=np.float64)
    else:
        gram = r @ r.T
        eye = np.eye(d_d, dtype=np.float64)
    return float(np.linalg.norm(gram - eye, ord="fro"))


def is_looped_model(model: nn.Module) -> bool:
    """Return True if ``model`` is a ``LoopChessTransformer`` (recurrent core)."""
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "is_looped"):
        return bool(cfg.is_looped) and hasattr(model, "forward_core_step")
    return hasattr(model, "forward_core_step") and hasattr(model, "forward_prelude")


def parse_tap_index(tap: int | str) -> int:
    """Parse an integer tap index from an int or string like ``'L12'``, ``'r4'``, or ``'8'``."""
    if isinstance(tap, bool):
        raise ValueError(f"Invalid boolean tap specification: {tap!r}")
    if isinstance(tap, (int, np.integer)):
        idx = int(tap)
    elif isinstance(tap, str):
        cleaned = tap.strip()
        if not cleaned:
            raise ValueError("Empty tap specification")
        if cleaned[0] in ("L", "l", "R", "r"):
            cleaned = cleaned[1:]
        try:
            idx = int(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid tap specification: {tap!r}") from exc
    else:
        raise ValueError(f"Unsupported tap type {type(tap).__name__}: {tap!r}")

    if idx < 0:
        raise ValueError(f"Tap index must be >= 0, got {idx}")
    return idx


def format_tap_key(tap: int | str, *, looped: bool) -> str:
    """Format canonical tap key: ``'r{k}'`` for looped models, ``'L{k}'`` for dense models."""
    idx = parse_tap_index(tap)
    return f"r{idx}" if looped else f"L{idx}"


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _autocast_context(device: torch.device, amp_dtype: str):
    mode = str(amp_dtype).lower()
    if mode not in _VALID_AMP_DTYPES:
        raise ValueError(f"amp_dtype must be one of {sorted(_VALID_AMP_DTYPES)}, got {amp_dtype!r}")
    if mode == "none":
        return nullcontext()
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    if device.type == "cpu" and mode == "bf16":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


def _to_board_tensor(board_planes: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(board_planes, torch.Tensor):
        t = board_planes.detach()
    else:
        t = torch.from_numpy(np.asarray(board_planes, dtype=np.float32))
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3:
        raise ValueError(f"board_planes must have shape (B, 64, C), got {tuple(t.shape)}")
    return t.float()


def _to_state_tensor(states: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(states, torch.Tensor):
        t = states.detach()
    else:
        t = torch.from_numpy(np.asarray(states, dtype=np.float32))
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3:
        raise ValueError(f"states must have shape (B, 64, D), got {tuple(t.shape)}")
    return t.float()


def _apply_affine_transform(
    x_donor: np.ndarray | torch.Tensor,
    mu_donor: np.ndarray,
    mu_recipient: np.ndarray,
    matrix: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray | torch.Tensor:
    """Apply ``mu_recipient + scale * ((x_donor - mu_donor) @ matrix)`` preserving type/shape."""
    d_d, _ = matrix.shape
    if isinstance(x_donor, torch.Tensor):
        if x_donor.shape[-1] != d_d:
            raise ValueError(
                f"Expected donor trailing dim {d_d}, got tensor shape {tuple(x_donor.shape)}"
            )
        out_dtype = x_donor.dtype if x_donor.is_floating_point() else torch.float32
        work_dtype = torch.float32 if x_donor.device.type == "mps" else torch.float64
        mu_d_t = torch.as_tensor(mu_donor, device=x_donor.device, dtype=work_dtype)
        mu_r_t = torch.as_tensor(mu_recipient, device=x_donor.device, dtype=work_dtype)
        mat_t = torch.as_tensor(matrix, device=x_donor.device, dtype=work_dtype)
        centered = x_donor.to(dtype=work_dtype) - mu_d_t
        mapped = mu_r_t + (float(scale) * torch.matmul(centered, mat_t))
        return mapped.to(dtype=out_dtype)

    arr = np.asarray(x_donor)
    if arr.shape[-1] != d_d:
        raise ValueError(f"Expected donor trailing dim {d_d}, got array shape {arr.shape}")
    out_np_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    centered_np = arr.astype(np.float64, copy=False) - mu_donor
    mapped_np = mu_recipient + float(scale) * (centered_np @ matrix)
    return mapped_np.astype(out_np_dtype, copy=False)


# ---------------------------------------------------------------------------
# 1. Closed-Form Plato's Key (Orthogonal / Semi-Orthogonal Procrustes + Scale)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlatosKeyTransform:
    """Closed-form geometry-preserving Orthogonal / Semi-Orthogonal Procrustes + global scale map.

    Maps donor hidden states ``x`` via:
    ``T(x) = mu_recipient + scale * ((x - mu_donor) @ rotation)``
    where ``rotation`` satisfies ``R^T R = I`` (if ``d_d >= d_r``) or
    ``R R^T = I`` (if ``d_d < d_r``).
    """

    mu_donor: np.ndarray
    mu_recipient: np.ndarray
    rotation: np.ndarray
    scale: float
    singular_values: np.ndarray
    fit_r2: float
    fit_cosine: float
    orthogonality_error: float

    @property
    def d_donor(self) -> int:
        return int(self.rotation.shape[0])

    @property
    def d_recipient(self) -> int:
        return int(self.rotation.shape[1])

    @overload
    def transform(self, x_donor: np.ndarray) -> np.ndarray: ...

    @overload
    def transform(self, x_donor: torch.Tensor) -> torch.Tensor: ...

    def transform(self, x_donor: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Map donor hidden states ``(..., d_donor)`` into recipient space ``(..., d_recipient)``."""
        return _apply_affine_transform(
            x_donor,
            self.mu_donor,
            self.mu_recipient,
            self.rotation,
            scale=self.scale,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar diagnostics and leading singular values for JSON reports."""
        sv = np.asarray(self.singular_values, dtype=np.float64)
        return {
            "method": "platos_key_procrustes_svd",
            "d_donor": self.d_donor,
            "d_recipient": self.d_recipient,
            "is_cross_scale": self.d_donor != self.d_recipient,
            "scale": float(self.scale),
            "fit_r2": _finite_or_none(self.fit_r2),
            "fit_cosine": _finite_or_none(self.fit_cosine),
            "orthogonality_error": float(self.orthogonality_error),
            "singular_value_sum": float(np.sum(sv)),
            "top_singular_values": [float(v) for v in sv[:8]],
        }


def fit_platos_key(
    X_donor: np.ndarray | torch.Tensor,
    X_recipient: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-12,
) -> PlatosKeyTransform:
    """Fit exact closed-form Plato's Key via thin SVD (zero gradient descent).

    Solves the Orthogonal / Semi-Orthogonal Procrustes problem with a single
    global scalar ``alpha > 0`` in float64:

    1. Center ``X_dc = X_d - mu_d`` and ``X_rc = X_r - mu_r``.
    2. Compute cross-covariance ``M = X_dc^T @ X_rc`` of shape ``(d_d, d_r)``.
    3. Compute thin SVD ``M = U diag(S) V^T`` and set ``R = U @ V^T``.
    4. Compute exact closed-form global scalar
       ``alpha = <X_dc @ R, X_rc>_F / max(||X_dc @ R||_F^2, eps)``.

    Args:
        X_donor: Donor activations of shape ``(N, d_d)`` or ``(B, 64, d_d)``.
        X_recipient: Recipient activations of shape ``(N, d_r)`` or ``(B, 64, d_r)``.
        eps: Numerical floor for degenerate zero-variance denominators.

    Returns:
        Frozen :class:`PlatosKeyTransform` with verified orthogonality error
        ``< 1e-5``.
    """
    x_d = _to_2d_float64(X_donor, "X_donor")
    x_r = _to_2d_float64(X_recipient, "X_recipient")
    if x_d.shape[0] != x_r.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X_donor has {x_d.shape[0]} rows vs X_recipient {x_r.shape[0]}"
        )

    mu_d = x_d.mean(axis=0)
    mu_r = x_r.mean(axis=0)
    x_dc = x_d - mu_d
    x_rc = x_r - mu_r

    cross_cov = x_dc.T @ x_rc  # (d_d, d_r)
    u, s, vt = np.linalg.svd(cross_cov, full_matrices=False)
    rotation = np.ascontiguousarray(u @ vt, dtype=np.float64)

    projected = x_dc @ rotation  # (N, d_r)
    denom = float(np.sum(projected * projected))
    numer = float(np.sum(projected * x_rc))
    if denom <= eps:
        scale = 1.0
    else:
        scale = max(numer / denom, eps)

    x_pred = mu_r + scale * projected
    metrics = compute_reconstruction_metrics(x_pred, x_r, eps=eps)
    ortho_err = compute_orthogonality_error(rotation)

    return PlatosKeyTransform(
        mu_donor=np.ascontiguousarray(mu_d, dtype=np.float64),
        mu_recipient=np.ascontiguousarray(mu_r, dtype=np.float64),
        rotation=rotation,
        scale=float(scale),
        singular_values=np.ascontiguousarray(s, dtype=np.float64),
        fit_r2=metrics["r2"],
        fit_cosine=metrics["cosine"],
        orthogonality_error=ortho_err,
    )


# ---------------------------------------------------------------------------
# 2. Unconstrained Closed-Form Ridge Control Baseline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RidgeLinearTransform:
    """Unconstrained closed-form Ridge regression baseline (control vs. Plato's Key).

    Unlike :class:`PlatosKeyTransform`, this linear map does NOT preserve angles
    or relative norms; it serves strictly as an unconstrained upper/control
    reference to test whether pure geometry-preserving rotation + scalar scale
    captures functional representation alignment.
    """

    mu_donor: np.ndarray
    mu_recipient: np.ndarray
    weight: np.ndarray
    ridge_lambda: float
    fit_r2: float
    fit_cosine: float

    @property
    def d_donor(self) -> int:
        return int(self.weight.shape[0])

    @property
    def d_recipient(self) -> int:
        return int(self.weight.shape[1])

    @overload
    def transform(self, x_donor: np.ndarray) -> np.ndarray: ...

    @overload
    def transform(self, x_donor: torch.Tensor) -> torch.Tensor: ...

    def transform(self, x_donor: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """Map donor hidden states ``(..., d_donor)`` via ``mu_r + (x - mu_d) @ W``."""
        return _apply_affine_transform(
            x_donor,
            self.mu_donor,
            self.mu_recipient,
            self.weight,
            scale=1.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "unconstrained_ridge_control",
            "d_donor": self.d_donor,
            "d_recipient": self.d_recipient,
            "ridge_lambda": float(self.ridge_lambda),
            "fit_r2": _finite_or_none(self.fit_r2),
            "fit_cosine": _finite_or_none(self.fit_cosine),
        }


def fit_ridge_map(
    X_donor: np.ndarray | torch.Tensor,
    X_recipient: np.ndarray | torch.Tensor,
    ridge_lambda: float = 1e-2,
) -> RidgeLinearTransform:
    """Fit closed-form unconstrained Ridge map ``(X_dc^T X_dc + lambda I)^{-1} X_dc^T X_rc``."""
    if ridge_lambda < 0.0:
        raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}")

    x_d = _to_2d_float64(X_donor, "X_donor")
    x_r = _to_2d_float64(X_recipient, "X_recipient")
    if x_d.shape[0] != x_r.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X_donor has {x_d.shape[0]} rows vs X_recipient {x_r.shape[0]}"
        )

    mu_d = x_d.mean(axis=0)
    mu_r = x_r.mean(axis=0)
    x_dc = x_d - mu_d
    x_rc = x_r - mu_r

    if ridge_lambda == 0.0:
        weight, _, _, _ = np.linalg.lstsq(x_dc, x_rc, rcond=None)
    else:
        d_d = x_dc.shape[1]
        gram = x_dc.T @ x_dc + float(ridge_lambda) * np.eye(d_d, dtype=np.float64)
        rhs = x_dc.T @ x_rc
        weight = np.linalg.solve(gram, rhs)

    weight = np.ascontiguousarray(weight, dtype=np.float64)
    x_pred = mu_r + (x_dc @ weight)
    metrics = compute_reconstruction_metrics(x_pred, x_r)

    return RidgeLinearTransform(
        mu_donor=np.ascontiguousarray(mu_d, dtype=np.float64),
        mu_recipient=np.ascontiguousarray(mu_r, dtype=np.float64),
        weight=weight,
        ridge_lambda=float(ridge_lambda),
        fit_r2=metrics["r2"],
        fit_cosine=metrics["cosine"],
    )


# ---------------------------------------------------------------------------
# 3. Hidden State Extraction, Native Outputs & Mid-Forward-Pass Grafting
# ---------------------------------------------------------------------------


def extract_layer_states(
    model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    *,
    tap_points: Sequence[int | str],
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
) -> dict[str, np.ndarray]:
    """Extract 64-square hidden states ``(B, 64, d)`` at requested layers or loops.

    - For dense ``ChessTransformer``: extracts post-block states at ``L in {1..n_layers}``
      (and optionally ``L = 0`` for post-embedder) via ``register_forward_hook``
      (cleaned up in ``finally``). Keys are ``"L{L}"``.
    - For looped ``LoopChessTransformer``: extracts post-loop states at ``r in {1..max_r}``
      (and optionally ``r = 0`` for post-prelude) via ``forward_prelude`` +
      iterative ``forward_core_step``. Keys are ``"r{r}"``.
    """
    if len(tap_points) == 0:
        raise ValueError("tap_points must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    x_all = _to_board_tensor(board_planes)
    n_boards = x_all.shape[0]
    target_device = _resolve_device(device)
    looped = is_looped_model(model)

    # Parse unique tap indices while preserving order.
    parsed_taps: list[tuple[int, str]] = []
    seen: set[int] = set()
    for tap in tap_points:
        idx = parse_tap_index(tap)
        if idx not in seen:
            seen.add(idx)
            parsed_taps.append((idx, format_tap_key(idx, looped=looped)))

    if not looped:
        n_layers = len(model.blocks)
        for idx, _ in parsed_taps:
            if idx < 0 or idx > n_layers:
                raise ValueError(
                    f"Dense tap layer {idx} out of valid range [0, {n_layers}] for {model.config.name}"
                )
    else:
        max_allowed = int(getattr(model.config, "max_loops", 64))
        for idx, _ in parsed_taps:
            if idx < 0 or idx > max_allowed:
                raise ValueError(
                    f"Looped tap r={idx} out of valid range [0, {max_allowed}] for {model.config.name}"
                )

    chunks: dict[str, list[np.ndarray]] = {key: [] for _, key in parsed_taps}
    was_training = model.training
    model.eval()
    try:
        if looped:
            max_r = max(idx for idx, _ in parsed_taps)
            idx_to_key = dict(parsed_taps)
            with torch.inference_mode():
                for start in range(0, n_boards, batch_size):
                    end = min(n_boards, start + batch_size)
                    xb = x_all[start:end].to(device=target_device)
                    with _autocast_context(target_device, amp_dtype):
                        e = model.forward_prelude(xb)
                        h = e
                        if 0 in idx_to_key:
                            chunks[idx_to_key[0]].append(
                                h.detach().to(device="cpu", dtype=torch.float32).numpy()
                            )
                        for loop_idx in range(max_r):
                            h = model.forward_core_step(h, e, loop_idx=loop_idx)
                            step_num = loop_idx + 1
                            if step_num in idx_to_key:
                                chunks[idx_to_key[step_num]].append(
                                    h.detach().to(device="cpu", dtype=torch.float32).numpy()
                                )
        else:
            batch_captured: dict[str, np.ndarray] = {}
            handles: list[Any] = []
            try:
                for idx, key in parsed_taps:
                    module = model.embedder if idx == 0 else model.blocks[idx - 1]

                    def _make_hook(tap_key: str):
                        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                            tensor = out[0] if isinstance(out, tuple) else out
                            batch_captured[tap_key] = (
                                tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
                            )

                        return _hook

                    handles.append(module.register_forward_hook(_make_hook(key)))

                with torch.inference_mode():
                    for start in range(0, n_boards, batch_size):
                        end = min(n_boards, start + batch_size)
                        xb = x_all[start:end].to(device=target_device)
                        batch_captured.clear()
                        with _autocast_context(target_device, amp_dtype):
                            _ = model(xb)
                        for _, key in parsed_taps:
                            chunks[key].append(batch_captured[key])
            finally:
                for handle in handles:
                    handle.remove()
    finally:
        if was_training:
            model.train()

    return {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}


def extract_native_outputs(
    model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    *,
    num_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
) -> dict[str, torch.Tensor]:
    """Run native forward pass in batches and return CPU float32 head outputs."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    x_all = _to_board_tensor(board_planes)
    n_boards = x_all.shape[0]
    target_device = _resolve_device(device)
    looped = is_looped_model(model)

    out_keys = ("policy_logits", "wdl_logits", "mlh")
    collected: dict[str, list[torch.Tensor]] = {k: [] for k in out_keys}

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, n_boards, batch_size):
                end = min(n_boards, start + batch_size)
                xb = x_all[start:end].to(device=target_device)
                with _autocast_context(target_device, amp_dtype):
                    out = model(xb, num_loops=num_loops) if looped else model(xb)
                for key in out_keys:
                    if key in out and isinstance(out[key], torch.Tensor):
                        collected[key].append(
                            out[key].detach().to(device="cpu", dtype=torch.float32)
                        )
    finally:
        if was_training:
            model.train()

    return {k: torch.cat(v, dim=0) for k, v in collected.items() if v}


def forward_from_graft(
    recipient_model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    grafted_state: torch.Tensor | np.ndarray,
    *,
    inject_at: int | str,
    total_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
) -> dict[str, torch.Tensor]:
    """Continue ``recipient_model`` from ``grafted_state`` injected at layer ``L`` or loop ``r``.

    - For dense ``ChessTransformer`` (``inject_at = L``): executes
      ``blocks[L:] -> final_norm -> heads`` starting from ``grafted_state``.
    - For looped ``LoopChessTransformer`` (``inject_at = r``, ``total_loops = R``):
      executes remaining core loops ``r .. R-1`` (computing
      ``e = forward_prelude(board_planes)`` when needed for ``huginn_dory``
      re-injection) followed by ``forward_coda(h)``.

    Identity graft (``grafted_state == recipient native state``) reproduces
    recipient native ``policy_logits`` with ``max_abs_diff < 1e-5``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    x_all = _to_board_tensor(board_planes)
    g_all = _to_state_tensor(grafted_state)
    if x_all.shape[0] != g_all.shape[0]:
        raise ValueError(
            f"Batch size mismatch: board_planes ({x_all.shape[0]}) vs grafted_state ({g_all.shape[0]})"
        )
    expected_d = int(recipient_model.config.d_model)
    expected_seq = int(recipient_model.config.seq_len)
    if g_all.shape[1] != expected_seq or g_all.shape[2] != expected_d:
        raise ValueError(
            f"grafted_state must have shape (B, {expected_seq}, {expected_d}), "
            f"got {tuple(g_all.shape)}"
        )

    inject_idx = parse_tap_index(inject_at)
    target_device = _resolve_device(device)
    looped = is_looped_model(recipient_model)

    if looped:
        resolved_loops = (
            int(recipient_model.config.default_loops) if total_loops is None else int(total_loops)
        )
        if resolved_loops < 1:
            raise ValueError(f"total_loops must be >= 1, got {resolved_loops}")
        if inject_idx < 0 or inject_idx > resolved_loops:
            raise ValueError(
                f"Looped inject_at={inject_idx} must be in [0, total_loops={resolved_loops}]"
            )
    else:
        n_layers = len(recipient_model.blocks)
        if inject_idx < 0 or inject_idx > n_layers:
            raise ValueError(f"Dense inject_at={inject_idx} must be in [0, n_layers={n_layers}]")
        resolved_loops = n_layers

    out_keys = ("policy_logits", "wdl_logits", "mlh")
    collected: dict[str, list[torch.Tensor]] = {k: [] for k in out_keys}
    n_boards = g_all.shape[0]
    fp32_heads = bool(getattr(recipient_model.config, "fp32_embed_and_heads", False))
    needs_prelude_e = (
        looped
        and inject_idx < resolved_loops
        and getattr(recipient_model.config, "loop_regime", "") == "huginn_dory"
    )

    was_training = recipient_model.training
    recipient_model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, n_boards, batch_size):
                end = min(n_boards, start + batch_size)
                hb = g_all[start:end].to(device=target_device)
                with _autocast_context(target_device, amp_dtype):
                    if looped:
                        if needs_prelude_e:
                            xb = x_all[start:end].to(device=target_device)
                            eb = recipient_model.forward_prelude(xb)
                        else:
                            eb = hb
                        h = hb
                        for loop_idx in range(inject_idx, resolved_loops):
                            h = recipient_model.forward_core_step(h, eb, loop_idx=loop_idx)
                        out = recipient_model.forward_coda(h)
                    else:
                        h = hb
                        shared_proj = getattr(recipient_model, "shared_smolgen_proj", None)
                        for block in recipient_model.blocks[inject_idx:]:
                            h, _ = block(h, shared_smolgen_proj=shared_proj)
                        if fp32_heads and target_device.type in ("cuda", "cpu"):
                            with torch.autocast(device_type=target_device.type, enabled=False):
                                h_out = recipient_model.final_norm(h.float())
                                out = recipient_model.heads(h_out)
                        else:
                            h_out = recipient_model.final_norm(h)
                            out = recipient_model.heads(h_out)

                for key in out_keys:
                    if key in out and isinstance(out[key], torch.Tensor):
                        collected[key].append(
                            out[key].detach().to(device="cpu", dtype=torch.float32)
                        )
    finally:
        if was_training:
            recipient_model.train()

    return {k: torch.cat(v, dim=0) for k, v in collected.items() if v}


# ---------------------------------------------------------------------------
# 4. Functional Transplantation Evaluation Suite (Exact Chess Oracle)
# ---------------------------------------------------------------------------


def _mask_policy_logits(
    logits: torch.Tensor,
    legal_masks: torch.Tensor | None,
) -> torch.Tensor:
    """Mask illegal moves to ``-1e9`` (leaving rows with zero legal moves unmasked)."""
    lg = logits.detach().to(device="cpu", dtype=torch.float64)
    if legal_masks is None:
        return lg
    mask = legal_masks.to(device="cpu", dtype=torch.bool)
    has_any = mask.any(dim=-1, keepdim=True)
    effective_mask = torch.where(has_any, mask, torch.ones_like(mask))
    return lg.masked_fill(~effective_mask, -1e9)


def _per_board_policy_kl(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    legal_masks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact per-board ``KL(p || q)`` in float64 over legal (or full) moves."""
    lp = _mask_policy_logits(logits_p, legal_masks)
    lq = _mask_policy_logits(logits_q, legal_masks)
    log_p = F.log_softmax(lp, dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(lq, dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)


def _mean_policy_kl(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    legal_masks: torch.Tensor | None = None,
) -> float:
    """Compute exact mean ``KL(p || q)`` in float64 over legal (or full) action distributions."""
    return float(_per_board_policy_kl(logits_p, logits_q, legal_masks).mean().item())


def _safe_ratio(numer: float, denom: float, *, eps: float = 1e-12) -> float | None:
    if abs(denom) <= eps:
        return None
    return float(numer / denom)


def _safe_pct(numer: float, denom: float, *, eps: float = 1e-12) -> float | None:
    ratio = _safe_ratio(numer, denom, eps=eps)
    return None if ratio is None else float(100.0 * ratio)


def _normalize_optional_mask(
    legal_masks: torch.Tensor | np.ndarray | None,
    batch_size: int,
    vocab_size: int,
) -> torch.Tensor | None:
    if legal_masks is None:
        return None
    mask = (
        legal_masks.detach().to(device="cpu", dtype=torch.bool)
        if isinstance(legal_masks, torch.Tensor)
        else torch.from_numpy(np.asarray(legal_masks, dtype=bool))
    )
    if mask.shape != (batch_size, vocab_size):
        raise ValueError(
            f"legal_masks must have shape ({batch_size}, {vocab_size}), got {tuple(mask.shape)}"
        )
    return mask


def _normalize_best_moves(
    best_move_idx: torch.Tensor | np.ndarray | Sequence[int],
    batch_size: int,
) -> torch.Tensor:
    if isinstance(best_move_idx, torch.Tensor):
        t = best_move_idx.detach().to(device="cpu", dtype=torch.long).view(-1)
    else:
        t = torch.tensor(list(best_move_idx), dtype=torch.long)
    if t.shape[0] != batch_size:
        raise ValueError(f"best_move_idx length ({t.shape[0]}) != batch size ({batch_size})")
    return t


def _normalize_wdl_target_classes(
    wdl_targets: torch.Tensor | np.ndarray | None,
    batch_size: int,
) -> torch.Tensor | None:
    if wdl_targets is None:
        return None
    t = (
        wdl_targets.detach().to(device="cpu")
        if isinstance(wdl_targets, torch.Tensor)
        else torch.from_numpy(np.asarray(wdl_targets))
    )
    if t.ndim == 2 and t.shape == (batch_size, 3):
        return t.argmax(dim=-1).long()
    if t.ndim == 1 and t.shape[0] == batch_size:
        return t.long()
    raise ValueError(
        f"wdl_targets must have shape ({batch_size}, 3) or ({batch_size},), got {tuple(t.shape)}"
    )


def _eval_full_board_metrics(
    graft_outputs: dict[str, torch.Tensor],
    *,
    best_moves: torch.Tensor,
    donor_logits: torch.Tensor,
    recipient_logits: torch.Tensor,
    donor_wdl: torch.Tensor | None,
    recipient_wdl: torch.Tensor | None,
    legal_masks: torch.Tensor | None,
    wdl_classes: torch.Tensor | None,
    recipient_native_top1_acc: float,
    recipient_native_unconstrained_acc: float,
) -> dict[str, Any]:
    graft_logits = graft_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    donor_masked = _mask_policy_logits(donor_logits, legal_masks)
    recip_masked = _mask_policy_logits(recipient_logits, legal_masks)
    graft_masked = _mask_policy_logits(graft_logits, legal_masks)

    donor_top1 = donor_masked.argmax(dim=-1)
    recip_top1 = recip_masked.argmax(dim=-1)
    graft_top1 = graft_masked.argmax(dim=-1)
    graft_raw_top1 = graft_logits.argmax(dim=-1)

    grafted_top1_acc = float((graft_top1 == best_moves).double().mean().item())
    grafted_raw_acc = float((graft_raw_top1 == best_moves).double().mean().item())
    if legal_masks is not None:
        legal_argmax_rate = float(
            legal_masks.gather(1, graft_raw_top1.unsqueeze(1)).squeeze(1).double().mean().item()
        )
    else:
        legal_argmax_rate = 1.0

    donor_agree = float((graft_top1 == donor_top1).double().mean().item())
    recip_agree = float((graft_top1 == recip_top1).double().mean().item())

    kl_donor_graft = _mean_policy_kl(donor_logits, graft_logits, legal_masks)
    kl_recip_graft = _mean_policy_kl(recipient_logits, graft_logits, legal_masks)

    graft_wdl = (
        graft_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in graft_outputs
        else None
    )
    graft_wdl_acc: float | None = None
    donor_wdl_agree: float | None = None
    recip_wdl_agree: float | None = None
    if graft_wdl is not None:
        graft_wdl_cls = graft_wdl.argmax(dim=-1)
        if wdl_classes is not None:
            graft_wdl_acc = float((graft_wdl_cls == wdl_classes).double().mean().item())
        if donor_wdl is not None:
            donor_wdl_agree = float(
                (graft_wdl_cls == donor_wdl.argmax(dim=-1)).double().mean().item()
            )
        if recipient_wdl is not None:
            recip_wdl_agree = float(
                (graft_wdl_cls == recipient_wdl.argmax(dim=-1)).double().mean().item()
            )

    return {
        "grafted_top1_acc": grafted_top1_acc,
        "grafted_unconstrained_top1_acc": grafted_raw_acc,
        "grafted_legal_argmax_rate": legal_argmax_rate,
        "delta_top1_acc": grafted_top1_acc - recipient_native_top1_acc,
        "delta_unconstrained_top1_acc": float(grafted_raw_acc - recipient_native_unconstrained_acc),
        "donor_graft_top1_agreement": donor_agree,
        "recipient_graft_top1_agreement": recip_agree,
        "kl_donor_to_graft": kl_donor_graft,
        "kl_recipient_to_graft": kl_recip_graft,
        "grafted_wdl_acc": graft_wdl_acc,
        "donor_graft_wdl_agreement": donor_wdl_agree,
        "recipient_graft_wdl_agreement": recip_wdl_agree,
    }


def _eval_counterfactual_metrics(
    swap_outputs: dict[str, torch.Tensor],
    *,
    source_B_logits: torch.Tensor,
    recipient_A_logits: torch.Tensor,
    best_moves_B: torch.Tensor,
    legal_masks_A: torch.Tensor | None,
    legal_masks_B: torch.Tensor | None,
    source_B_wdl: torch.Tensor | None,
    source_label: str,
) -> dict[str, Any]:
    swap_logits = swap_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    swap_raw_top1 = swap_logits.argmax(dim=-1)

    src_B_masked = _mask_policy_logits(source_B_logits, legal_masks_B)
    src_B_top1 = src_B_masked.argmax(dim=-1)
    src_B_raw_top1 = source_B_logits.detach().to(device="cpu", dtype=torch.float64).argmax(dim=-1)

    recip_A_top1 = _mask_policy_logits(recipient_A_logits, legal_masks_A).argmax(dim=-1)
    swap_on_A_top1 = _mask_policy_logits(swap_logits, legal_masks_A).argmax(dim=-1)
    swap_on_B_top1 = _mask_policy_logits(swap_logits, legal_masks_B).argmax(dim=-1)

    legal_B_matches_src_B = float((swap_on_B_top1 == src_B_top1).double().mean().item())
    legal_B_matches_sf_B = float((swap_on_B_top1 == best_moves_B).double().mean().item())
    legal_A_flipped = float((swap_on_A_top1 != recip_A_top1).double().mean().item())
    raw_matches_src_B = float((swap_raw_top1 == src_B_top1).double().mean().item())
    raw_matches_src_B_raw = float((swap_raw_top1 == src_B_raw_top1).double().mean().item())
    raw_matches_sf_B = float((swap_raw_top1 == best_moves_B).double().mean().item())

    if legal_masks_B is not None:
        raw_legal_on_B = float(
            legal_masks_B.gather(1, swap_raw_top1.unsqueeze(1)).squeeze(1).double().mean().item()
        )
    else:
        raw_legal_on_B = 1.0

    if legal_masks_A is not None:
        raw_legal_on_A = float(
            legal_masks_A.gather(1, swap_raw_top1.unsqueeze(1)).squeeze(1).double().mean().item()
        )
    else:
        raw_legal_on_A = 1.0

    kl_src_B_to_swap = _mean_policy_kl(source_B_logits, swap_logits, legal_masks_B)

    wdl_match: float | None = None
    if source_B_wdl is not None and "wdl_logits" in swap_outputs:
        swap_wdl = swap_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        wdl_match = float(
            (swap_wdl.argmax(dim=-1) == source_B_wdl.argmax(dim=-1)).double().mean().item()
        )

    return {
        f"legal_on_B_matches_{source_label}_B": legal_B_matches_src_B,
        "legal_on_B_matches_stockfish_B": legal_B_matches_sf_B,
        "legal_on_A_flipped_from_recipient_A": legal_A_flipped,
        f"unconstrained_matches_{source_label}_B": raw_matches_src_B,
        f"unconstrained_matches_{source_label}_B_raw": raw_matches_src_B_raw,
        "unconstrained_matches_stockfish_B": raw_matches_sf_B,
        "unconstrained_is_legal_on_B": raw_legal_on_B,
        "unconstrained_is_legal_on_A": raw_legal_on_A,
        f"kl_{source_label}_B_to_swap": kl_src_B_to_swap,
        f"wdl_matches_{source_label}_B": wdl_match,
    }


def evaluate_transplantation(
    recipient_model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    donor_test_states: np.ndarray | torch.Tensor,
    recipient_test_states: np.ndarray | torch.Tensor,
    platos_key: PlatosKeyTransform,
    *,
    inject_at: int | str,
    best_move_idx: torch.Tensor | np.ndarray | Sequence[int],
    donor_native_outputs: dict[str, torch.Tensor],
    recipient_native_outputs: dict[str, torch.Tensor],
    legal_masks: torch.Tensor | np.ndarray | None = None,
    wdl_targets: torch.Tensor | np.ndarray | None = None,
    ridge_control: RidgeLinearTransform | None = None,
    total_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
    counterfactual_shift: int = 1,
) -> dict[str, Any]:
    """Run full-board graft, counterfactual board swap, and cross-scale evaluation.

    Evaluates:
    1. **Full-board graft** (``Donor(A) -> Recipient(A)``): top-1 Stockfish accuracy,
       ``delta_top1_acc`` vs recipient native, donor/recipient top-1 agreement,
       mean policy KL, WDL accuracy/agreement, and test-set ``R^2`` & cosine.
    2. **Counterfactual board swap** (``Donor(B) -> Recipient(A)``, ``B = roll(A, shift)``):
       flip rate and match to ``Donor(B)`` & ``Stockfish(B)`` vs. the exact
       **Recipient Self-Swap Ceiling** (``Recipient(B) -> Recipient(A)``),
       yielding causal transport fractions.
    3. **Optional Ridge control baseline** under identical protocol.
    """
    x_boards = _to_board_tensor(board_planes)
    d_states_np = _to_state_tensor(donor_test_states).numpy()
    r_states_np = _to_state_tensor(recipient_test_states).numpy()

    batch_n = x_boards.shape[0]
    if d_states_np.shape[0] != batch_n or r_states_np.shape[0] != batch_n:
        raise ValueError(
            f"Batch size mismatch: boards={batch_n}, donor_states={d_states_np.shape[0]}, "
            f"recipient_states={r_states_np.shape[0]}"
        )

    donor_logits = (
        donor_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    recip_logits = (
        recipient_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    if donor_logits.shape[0] != batch_n or recip_logits.shape[0] != batch_n:
        raise ValueError(
            f"Native output batch mismatch: expected {batch_n}, got donor={donor_logits.shape[0]}, "
            f"recipient={recip_logits.shape[0]}"
        )
    if donor_logits.shape[1] != recip_logits.shape[1]:
        raise ValueError(
            f"Policy vocab mismatch: donor={donor_logits.shape[1]} vs recipient={recip_logits.shape[1]}"
        )

    vocab_size = int(recip_logits.shape[1])
    best_moves = _normalize_best_moves(best_move_idx, batch_n)
    masks_t = _normalize_optional_mask(legal_masks, batch_n, vocab_size)
    wdl_classes = _normalize_wdl_target_classes(wdl_targets, batch_n)

    donor_wdl = (
        donor_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in donor_native_outputs
        else None
    )
    recip_wdl = (
        recipient_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in recipient_native_outputs
        else None
    )

    # Native baselines on test boards.
    donor_masked = _mask_policy_logits(donor_logits, masks_t)
    recip_masked = _mask_policy_logits(recip_logits, masks_t)
    donor_top1 = donor_masked.argmax(dim=-1)
    recip_top1 = recip_masked.argmax(dim=-1)
    donor_raw_top1 = donor_logits.argmax(dim=-1)
    recip_raw_top1 = recip_logits.argmax(dim=-1)

    donor_native_acc = float((donor_top1 == best_moves).double().mean().item())
    donor_native_raw_acc = float((donor_raw_top1 == best_moves).double().mean().item())
    recip_native_acc = float((recip_top1 == best_moves).double().mean().item())
    recip_native_raw_acc = float((recip_raw_top1 == best_moves).double().mean().item())

    native_baselines: dict[str, Any] = {
        "donor_top1_acc": donor_native_acc,
        "donor_unconstrained_top1_acc": donor_native_raw_acc,
        "recipient_top1_acc": recip_native_acc,
        "recipient_unconstrained_top1_acc": recip_native_raw_acc,
        "donor_recipient_top1_agreement": float((donor_top1 == recip_top1).double().mean().item()),
        "kl_donor_to_recipient": _mean_policy_kl(donor_logits, recip_logits, masks_t),
        "donor_wdl_acc": (
            float((donor_wdl.argmax(dim=-1) == wdl_classes).double().mean().item())
            if (donor_wdl is not None and wdl_classes is not None)
            else None
        ),
        "recipient_wdl_acc": (
            float((recip_wdl.argmax(dim=-1) == wdl_classes).double().mean().item())
            if (recip_wdl is not None and wdl_classes is not None)
            else None
        ),
    }

    # Recipient self-swap ceiling (Recipient(B) -> Recipient running Board A).
    run_cf = batch_n >= 2
    shift = int(counterfactual_shift) % batch_n if run_cf else 0
    if run_cf and shift == 0:
        shift = 1

    self_swap_ceiling: dict[str, Any]
    if run_cf:
        rolled_recip_states = np.roll(r_states_np, shift=shift, axis=0)
        best_moves_B = torch.roll(best_moves, shifts=shift, dims=0)
        masks_B = torch.roll(masks_t, shifts=shift, dims=0) if masks_t is not None else None
        donor_logits_B = torch.roll(donor_logits, shifts=shift, dims=0)
        recip_logits_B = torch.roll(recip_logits, shifts=shift, dims=0)
        donor_wdl_B = torch.roll(donor_wdl, shifts=shift, dims=0) if donor_wdl is not None else None
        recip_wdl_B = torch.roll(recip_wdl, shifts=shift, dims=0) if recip_wdl is not None else None

        self_swap_out = forward_from_graft(
            recipient_model,
            x_boards,
            rolled_recip_states,
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        self_swap_ceiling = _eval_counterfactual_metrics(
            self_swap_out,
            source_B_logits=recip_logits_B,
            recipient_A_logits=recip_logits,
            best_moves_B=best_moves_B,
            legal_masks_A=masks_t,
            legal_masks_B=masks_B,
            source_B_wdl=recip_wdl_B,
            source_label="recipient",
        )
    else:
        self_swap_ceiling = {"skipped": True, "reason": "need_at_least_2_boards"}

    def _run_transform_eval(
        transform: PlatosKeyTransform | RidgeLinearTransform,
    ) -> dict[str, Any]:
        mapped_states = np.asarray(transform.transform(d_states_np), dtype=np.float32)
        recon = compute_reconstruction_metrics(mapped_states, r_states_np)

        graft_out = forward_from_graft(
            recipient_model,
            x_boards,
            mapped_states,
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        full_board = _eval_full_board_metrics(
            graft_out,
            best_moves=best_moves,
            donor_logits=donor_logits,
            recipient_logits=recip_logits,
            donor_wdl=donor_wdl,
            recipient_wdl=recip_wdl,
            legal_masks=masks_t,
            wdl_classes=wdl_classes,
            recipient_native_top1_acc=recip_native_acc,
            recipient_native_unconstrained_acc=recip_native_raw_acc,
        )
        full_board["test_r2"] = recon["r2"]
        full_board["test_cosine"] = recon["cosine"]
        full_board["test_mse"] = recon["mse"]
        full_board["test_relative_l2"] = recon["relative_l2"]

        if run_cf:
            rolled_mapped = np.roll(mapped_states, shift=shift, axis=0)
            cf_out = forward_from_graft(
                recipient_model,
                x_boards,
                rolled_mapped,
                inject_at=inject_at,
                total_loops=total_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            cf_metrics = _eval_counterfactual_metrics(
                cf_out,
                source_B_logits=donor_logits_B,
                recipient_A_logits=recip_logits,
                best_moves_B=best_moves_B,
                legal_masks_A=masks_t,
                legal_masks_B=masks_B,
                source_B_wdl=donor_wdl_B,
                source_label="donor",
            )
            cf_metrics["causal_transport_fraction_donor_B"] = _safe_ratio(
                cf_metrics["legal_on_B_matches_donor_B"],
                self_swap_ceiling["legal_on_B_matches_recipient_B"],
            )
            cf_metrics["causal_transport_fraction_stockfish_B"] = _safe_ratio(
                cf_metrics["legal_on_B_matches_stockfish_B"],
                self_swap_ceiling["legal_on_B_matches_stockfish_B"],
            )
            cf_metrics["causal_transport_fraction_unconstrained_donor_B"] = _safe_ratio(
                cf_metrics["unconstrained_matches_donor_B"],
                self_swap_ceiling["unconstrained_matches_recipient_B"],
            )
            cf_metrics["causal_transport_fraction_flip"] = _safe_ratio(
                cf_metrics["legal_on_A_flipped_from_recipient_A"],
                self_swap_ceiling["legal_on_A_flipped_from_recipient_A"],
            )
            cf_metrics["causal_transport_fraction_legality_B"] = _safe_ratio(
                cf_metrics["unconstrained_is_legal_on_B"],
                self_swap_ceiling["unconstrained_is_legal_on_B"],
            )
        else:
            cf_metrics = {"skipped": True, "reason": "need_at_least_2_boards"}

        return {
            "transform": transform.to_dict(),
            "full_board": full_board,
            "counterfactual_swap": cf_metrics,
        }

    platos_eval = _run_transform_eval(platos_key)
    looped = is_looped_model(recipient_model)
    resolved_loops = (
        (int(recipient_model.config.default_loops) if total_loops is None else int(total_loops))
        if looped
        else len(recipient_model.blocks)
    )

    result: dict[str, Any] = {
        "num_test_boards": int(batch_n),
        "inject_at": format_tap_key(inject_at, looped=looped),
        "inject_index": parse_tap_index(inject_at),
        "recipient_is_looped": looped,
        "total_loops": resolved_loops,
        "d_donor": platos_key.d_donor,
        "d_recipient": platos_key.d_recipient,
        "is_cross_scale": platos_key.d_donor != platos_key.d_recipient,
        "native_baselines": native_baselines,
        "self_swap_ceiling": self_swap_ceiling,
        "platos_key": platos_eval,
    }

    if ridge_control is not None:
        ridge_eval = _run_transform_eval(ridge_control)
        result["ridge_control"] = ridge_eval
        result["platos_vs_ridge_delta"] = {
            "top1_acc_diff": (
                platos_eval["full_board"]["grafted_top1_acc"]
                - ridge_eval["full_board"]["grafted_top1_acc"]
            ),
            "test_r2_diff": (
                platos_eval["full_board"]["test_r2"] - ridge_eval["full_board"]["test_r2"]
            ),
            "test_cosine_diff": (
                platos_eval["full_board"]["test_cosine"] - ridge_eval["full_board"]["test_cosine"]
            ),
            "kl_donor_to_graft_diff": (
                platos_eval["full_board"]["kl_donor_to_graft"]
                - ridge_eval["full_board"]["kl_donor_to_graft"]
            ),
        }

    return result


# ---------------------------------------------------------------------------
# 5. INTERP #9b-v2: 3-Model Transitive Composition & Subspace Alignment
# ---------------------------------------------------------------------------


def compose_platos_keys(
    first: PlatosKeyTransform,
    second: PlatosKeyTransform,
    *,
    X_donor: np.ndarray | torch.Tensor | None = None,
    X_recipient: np.ndarray | torch.Tensor | None = None,
    reorthogonalize: bool = False,
    eps: float = 1e-12,
) -> PlatosKeyTransform:
    """Compose two row-vector Plato's Keys ``T_chain(x) = second(first(x))``.

    Because :class:`PlatosKeyTransform` acts on row vectors via
    ``T(x) = mu_r + alpha * ((x - mu_d) @ R)``, the exact single-matrix
    composition (requiring zero middle-model inference) is:

    - ``R_chain = first.rotation @ second.rotation`` (shape ``(d_A, d_C)``)
    - ``scale_chain = first.scale * second.scale``
    - ``mu_dst = second.mu_recipient + second.scale * ((first.mu_recipient - second.mu_donor) @ second.rotation)``

    In monotonic dimension regimes (``d_A >= d_B >= d_C`` or ``d_A <= d_B <= d_C``),
    ``R_chain`` is provably exact semi-orthogonal without re-orthogonalization.
    In non-monotonic bottleneck regimes (e.g. ``d_A > d_B < d_C``), setting
    ``reorthogonalize=True`` applies polar projection ``U @ V^T`` onto the
    nearest Stiefel matrix.
    """
    if first.d_recipient != second.d_donor:
        raise ValueError(
            f"Incompatible key dimensions for composition: first.d_recipient "
            f"({first.d_recipient}) != second.d_donor ({second.d_donor})"
        )
    if (X_donor is None) != (X_recipient is None):
        raise ValueError("X_donor and X_recipient must either both be provided or both be None")

    r_chain = np.ascontiguousarray(
        np.asarray(first.rotation, dtype=np.float64)
        @ np.asarray(second.rotation, dtype=np.float64),
        dtype=np.float64,
    )
    if reorthogonalize:
        u, _, vt = np.linalg.svd(r_chain, full_matrices=False)
        r_chain = np.ascontiguousarray(u @ vt, dtype=np.float64)

    sv = np.ascontiguousarray(np.linalg.svd(r_chain, compute_uv=False), dtype=np.float64)
    scale_chain = float(first.scale) * float(second.scale)
    mu_src = np.ascontiguousarray(first.mu_donor, dtype=np.float64)
    mu_offset = (
        np.asarray(first.mu_recipient, dtype=np.float64)
        - np.asarray(second.mu_donor, dtype=np.float64)
    ) @ np.asarray(second.rotation, dtype=np.float64)
    mu_dst = np.ascontiguousarray(
        np.asarray(second.mu_recipient, dtype=np.float64) + float(second.scale) * mu_offset,
        dtype=np.float64,
    )
    ortho_err = compute_orthogonality_error(r_chain)

    if X_donor is not None and X_recipient is not None:
        x_d = _to_2d_float64(X_donor, "X_donor")
        x_r = _to_2d_float64(X_recipient, "X_recipient")
        if x_d.shape[0] != x_r.shape[0]:
            raise ValueError(
                f"Sample count mismatch: X_donor ({x_d.shape[0]}) vs X_recipient ({x_r.shape[0]})"
            )
        if x_d.shape[1] != first.d_donor or x_r.shape[1] != second.d_recipient:
            raise ValueError(
                f"Feature dim mismatch: expected ({first.d_donor}, {second.d_recipient}), "
                f"got ({x_d.shape[1]}, {x_r.shape[1]})"
            )
        x_pred = mu_dst + scale_chain * ((x_d - mu_src) @ r_chain)
        metrics = compute_reconstruction_metrics(x_pred, x_r, eps=eps)
        fit_r2 = metrics["r2"]
        fit_cosine = metrics["cosine"]
    else:
        fit_r2 = float("nan")
        fit_cosine = float("nan")

    return PlatosKeyTransform(
        mu_donor=mu_src,
        mu_recipient=mu_dst,
        rotation=r_chain,
        scale=scale_chain,
        singular_values=sv,
        fit_r2=fit_r2,
        fit_cosine=fit_cosine,
        orthogonality_error=ortho_err,
    )


def compose_platos_key_chain(
    transforms: Sequence[PlatosKeyTransform],
    *,
    X_donor: np.ndarray | torch.Tensor | None = None,
    X_recipient: np.ndarray | torch.Tensor | None = None,
    reorthogonalize: bool = False,
    eps: float = 1e-12,
) -> PlatosKeyTransform:
    """Left-fold :func:`compose_platos_keys` over a sequence of ``>= 2`` transforms."""
    if len(transforms) < 2:
        raise ValueError(
            f"compose_platos_key_chain requires at least 2 transforms, got {len(transforms)}"
        )
    if (X_donor is None) != (X_recipient is None):
        raise ValueError("X_donor and X_recipient must either both be provided or both be None")

    acc = transforms[0]
    last_idx = len(transforms) - 1
    for idx in range(1, len(transforms)):
        is_last = idx == last_idx
        acc = compose_platos_keys(
            acc,
            transforms[idx],
            X_donor=X_donor if is_last else None,
            X_recipient=X_recipient if is_last else None,
            reorthogonalize=reorthogonalize,
            eps=eps,
        )
    return acc


def compose_ridge_maps(
    first: RidgeLinearTransform,
    second: RidgeLinearTransform,
    *,
    X_donor: np.ndarray | torch.Tensor | None = None,
    X_recipient: np.ndarray | torch.Tensor | None = None,
    eps: float = 1e-12,
) -> RidgeLinearTransform:
    """Compose two unconstrained Ridge maps ``T_chain(x) = second(first(x))``."""
    if first.d_recipient != second.d_donor:
        raise ValueError(
            f"Incompatible Ridge dimensions for composition: first.d_recipient "
            f"({first.d_recipient}) != second.d_donor ({second.d_donor})"
        )
    if (X_donor is None) != (X_recipient is None):
        raise ValueError("X_donor and X_recipient must either both be provided or both be None")

    w_chain = np.ascontiguousarray(
        np.asarray(first.weight, dtype=np.float64) @ np.asarray(second.weight, dtype=np.float64),
        dtype=np.float64,
    )
    mu_src = np.ascontiguousarray(first.mu_donor, dtype=np.float64)
    mu_offset = (
        np.asarray(first.mu_recipient, dtype=np.float64)
        - np.asarray(second.mu_donor, dtype=np.float64)
    ) @ np.asarray(second.weight, dtype=np.float64)
    mu_dst = np.ascontiguousarray(
        np.asarray(second.mu_recipient, dtype=np.float64) + mu_offset,
        dtype=np.float64,
    )
    ridge_lambda = float(max(first.ridge_lambda, second.ridge_lambda))

    if X_donor is not None and X_recipient is not None:
        x_d = _to_2d_float64(X_donor, "X_donor")
        x_r = _to_2d_float64(X_recipient, "X_recipient")
        if x_d.shape[0] != x_r.shape[0]:
            raise ValueError(
                f"Sample count mismatch: X_donor ({x_d.shape[0]}) vs X_recipient ({x_r.shape[0]})"
            )
        if x_d.shape[1] != first.d_donor or x_r.shape[1] != second.d_recipient:
            raise ValueError(
                f"Feature dim mismatch: expected ({first.d_donor}, {second.d_recipient}), "
                f"got ({x_d.shape[1]}, {x_r.shape[1]})"
            )
        x_pred = mu_dst + ((x_d - mu_src) @ w_chain)
        metrics = compute_reconstruction_metrics(x_pred, x_r, eps=eps)
        fit_r2 = metrics["r2"]
        fit_cosine = metrics["cosine"]
    else:
        fit_r2 = float("nan")
        fit_cosine = float("nan")

    return RidgeLinearTransform(
        mu_donor=mu_src,
        mu_recipient=mu_dst,
        weight=w_chain,
        ridge_lambda=ridge_lambda,
        fit_r2=fit_r2,
        fit_cosine=fit_cosine,
    )


def fit_random_orthogonal_key(
    X_donor: np.ndarray | torch.Tensor,
    X_recipient: np.ndarray | torch.Tensor,
    *,
    seed: int = 0,
    eps: float = 1e-12,
    match_norm: bool = True,
) -> PlatosKeyTransform:
    """Construct a Haar-uniform random orthogonal/semi-orthogonal control key.

    Uses Mezzadri's diagonal sign-corrected QR factorization to draw a genuinely
    Haar-uniform orthogonal (or Stiefel semi-orthogonal) matrix ``R_rand`` of
    shape ``(d_d, d_r)``. When ``match_norm=True`` (default), sets the global
    scalar to the exact RMS norm ratio ``||X_rc||_F / ||X_dc @ R_rand||_F`` so
    the random control injects energy-matched activations rather than collapsing
    to the mean vector ``mu_r`` when ``<X_dc R_rand, X_rc>_F <= 0``.
    """
    x_d = _to_2d_float64(X_donor, "X_donor")
    x_r = _to_2d_float64(X_recipient, "X_recipient")
    if x_d.shape[0] != x_r.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X_donor has {x_d.shape[0]} rows vs X_recipient {x_r.shape[0]}"
        )

    d_d, d_r = x_d.shape[1], x_r.shape[1]
    rng = np.random.default_rng(seed)
    if d_d >= d_r:
        z = rng.standard_normal((d_d, d_r))
        q, r_fac = np.linalg.qr(z, mode="reduced")
        signs = np.where(np.diag(r_fac) >= 0.0, 1.0, -1.0)
        rotation = np.ascontiguousarray(q * signs[None, :], dtype=np.float64)
    else:
        z = rng.standard_normal((d_r, d_d))
        q, r_fac = np.linalg.qr(z, mode="reduced")
        signs = np.where(np.diag(r_fac) >= 0.0, 1.0, -1.0)
        rotation = np.ascontiguousarray((q * signs[None, :]).T, dtype=np.float64)

    mu_d = x_d.mean(axis=0)
    mu_r = x_r.mean(axis=0)
    x_dc = x_d - mu_d
    x_rc = x_r - mu_r

    projected = x_dc @ rotation
    denom = float(np.sum(projected * projected))
    numer = float(np.sum(projected * x_rc))
    rc_norm_sq = float(np.sum(x_rc * x_rc))

    if denom <= eps:
        scale = 1.0
    elif match_norm:
        scale = math.sqrt(rc_norm_sq / denom) if rc_norm_sq > eps else 1.0
    else:
        scale = max(numer / denom, eps)

    x_pred = mu_r + scale * projected
    metrics = compute_reconstruction_metrics(x_pred, x_r, eps=eps)
    ortho_err = compute_orthogonality_error(rotation)
    sv = np.ascontiguousarray(np.linalg.svd(rotation, compute_uv=False), dtype=np.float64)

    return PlatosKeyTransform(
        mu_donor=np.ascontiguousarray(mu_d, dtype=np.float64),
        mu_recipient=np.ascontiguousarray(mu_r, dtype=np.float64),
        rotation=rotation,
        scale=float(scale),
        singular_values=sv,
        fit_r2=metrics["r2"],
        fit_cosine=metrics["cosine"],
        orthogonality_error=ortho_err,
    )


def compute_subspace_alignment(
    rotation_a: np.ndarray,
    rotation_b: np.ndarray,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Measure principal-angle subspace alignment between two rotation matrices of equal shape."""
    a = np.asarray(rotation_a, dtype=np.float64)
    b = np.asarray(rotation_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D matrices, got shapes {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: rotation_a {a.shape} vs rotation_b {b.shape}")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"Rotation matrices must be non-empty, got shape {a.shape}")

    d_d, d_r = a.shape
    k = min(d_d, d_r)
    overlap = (a.T @ b) if d_d >= d_r else (a @ b.T)
    sv = np.linalg.svd(overlap, compute_uv=False)
    cosines = np.clip(sv, 0.0, 1.0)
    frob_sim = float(np.linalg.norm(overlap, ord="fro") / math.sqrt(k))
    b_norm = float(np.linalg.norm(b, ord="fro"))
    rel_diff = float(np.linalg.norm(a - b, ord="fro") / max(b_norm, eps))

    return {
        "subspace_dim": float(k),
        "mean_principal_cosine": float(np.mean(cosines)),
        "min_principal_cosine": float(np.min(cosines)),
        "max_principal_cosine": float(np.max(cosines)),
        "frobenius_similarity": frob_sim,
        "relative_matrix_diff": rel_diff,
    }


def evaluate_transitive_composition(
    recipient_model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    donor_test_states: np.ndarray | torch.Tensor,
    recipient_test_states: np.ndarray | torch.Tensor,
    composed_key: PlatosKeyTransform,
    direct_key: PlatosKeyTransform,
    *,
    inject_at: int | str,
    best_move_idx: torch.Tensor | np.ndarray | Sequence[int],
    donor_native_outputs: dict[str, torch.Tensor],
    recipient_native_outputs: dict[str, torch.Tensor],
    legal_masks: torch.Tensor | np.ndarray | None = None,
    wdl_targets: torch.Tensor | np.ndarray | None = None,
    composed_ridge: RidgeLinearTransform | None = None,
    direct_ridge: RidgeLinearTransform | None = None,
    random_key: PlatosKeyTransform | None = None,
    total_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
    counterfactual_shift: int = 1,
) -> dict[str, Any]:
    """Evaluate 3-model transitive composition ``R_chain`` vs direct ``R_direct`` on exact chess oracles.

    Runs exact functional transplantation for ``composed_key`` and ``direct_key``
    (plus optional composed/direct Ridge and Haar-random orthogonal controls)
    without redundant self-swap or graft forward passes, and computes direct
    retention percentages, move agreement, ``KL(direct || chain)``, and
    principal-angle subspace alignment.
    """
    if (
        composed_key.d_donor != direct_key.d_donor
        or composed_key.d_recipient != direct_key.d_recipient
    ):
        raise ValueError(
            f"Shape mismatch between composed_key ({composed_key.d_donor}, {composed_key.d_recipient}) "
            f"and direct_key ({direct_key.d_donor}, {direct_key.d_recipient})"
        )

    x_boards = _to_board_tensor(board_planes)
    d_states_np = _to_state_tensor(donor_test_states).numpy()
    r_states_np = _to_state_tensor(recipient_test_states).numpy()
    batch_n = x_boards.shape[0]
    if d_states_np.shape[0] != batch_n or r_states_np.shape[0] != batch_n:
        raise ValueError(
            f"Batch size mismatch: boards={batch_n}, donor_states={d_states_np.shape[0]}, "
            f"recipient_states={r_states_np.shape[0]}"
        )

    donor_logits = (
        donor_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    recip_logits = (
        recipient_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    vocab_size = int(recip_logits.shape[1])
    best_moves = _normalize_best_moves(best_move_idx, batch_n)
    masks_t = _normalize_optional_mask(legal_masks, batch_n, vocab_size)
    wdl_classes = _normalize_wdl_target_classes(wdl_targets, batch_n)

    donor_wdl = (
        donor_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in donor_native_outputs
        else None
    )
    recip_wdl = (
        recipient_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in recipient_native_outputs
        else None
    )

    donor_masked = _mask_policy_logits(donor_logits, masks_t)
    recip_masked = _mask_policy_logits(recip_logits, masks_t)
    donor_top1 = donor_masked.argmax(dim=-1)
    recip_top1 = recip_masked.argmax(dim=-1)

    recip_native_acc = float((recip_top1 == best_moves).double().mean().item())
    recip_native_raw_acc = float((recip_logits.argmax(dim=-1) == best_moves).double().mean().item())

    native_baselines: dict[str, Any] = {
        "donor_top1_acc": float((donor_top1 == best_moves).double().mean().item()),
        "donor_unconstrained_top1_acc": float(
            (donor_logits.argmax(dim=-1) == best_moves).double().mean().item()
        ),
        "recipient_top1_acc": recip_native_acc,
        "recipient_unconstrained_top1_acc": recip_native_raw_acc,
        "donor_recipient_top1_agreement": float((donor_top1 == recip_top1).double().mean().item()),
        "kl_donor_to_recipient": _mean_policy_kl(donor_logits, recip_logits, masks_t),
    }

    run_cf = batch_n >= 2
    shift = int(counterfactual_shift) % batch_n if run_cf else 0
    if run_cf and shift == 0:
        shift = 1

    if run_cf:
        rolled_recip_states = np.roll(r_states_np, shift=shift, axis=0)
        best_moves_B = torch.roll(best_moves, shifts=shift, dims=0)
        masks_B = torch.roll(masks_t, shifts=shift, dims=0) if masks_t is not None else None
        donor_logits_B = torch.roll(donor_logits, shifts=shift, dims=0)
        recip_logits_B = torch.roll(recip_logits, shifts=shift, dims=0)
        donor_wdl_B = torch.roll(donor_wdl, shifts=shift, dims=0) if donor_wdl is not None else None
        recip_wdl_B = torch.roll(recip_wdl, shifts=shift, dims=0) if recip_wdl is not None else None

        self_swap_out = forward_from_graft(
            recipient_model,
            x_boards,
            rolled_recip_states,
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        self_swap_ceiling = _eval_counterfactual_metrics(
            self_swap_out,
            source_B_logits=recip_logits_B,
            recipient_A_logits=recip_logits,
            best_moves_B=best_moves_B,
            legal_masks_A=masks_t,
            legal_masks_B=masks_B,
            source_B_wdl=recip_wdl_B,
            source_label="recipient",
        )
    else:
        self_swap_ceiling = {"skipped": True, "reason": "need_at_least_2_boards"}

    def _eval_one(
        transform: PlatosKeyTransform | RidgeLinearTransform,
    ) -> tuple[dict[str, Any], torch.Tensor]:
        mapped_states = np.asarray(transform.transform(d_states_np), dtype=np.float32)
        recon = compute_reconstruction_metrics(mapped_states, r_states_np)
        graft_out = forward_from_graft(
            recipient_model,
            x_boards,
            mapped_states,
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        full_board = _eval_full_board_metrics(
            graft_out,
            best_moves=best_moves,
            donor_logits=donor_logits,
            recipient_logits=recip_logits,
            donor_wdl=donor_wdl,
            recipient_wdl=recip_wdl,
            legal_masks=masks_t,
            wdl_classes=wdl_classes,
            recipient_native_top1_acc=recip_native_acc,
            recipient_native_unconstrained_acc=recip_native_raw_acc,
        )
        full_board["test_r2"] = recon["r2"]
        full_board["test_cosine"] = recon["cosine"]
        full_board["test_mse"] = recon["mse"]
        full_board["test_relative_l2"] = recon["relative_l2"]

        if run_cf:
            rolled_mapped = np.roll(mapped_states, shift=shift, axis=0)
            cf_out = forward_from_graft(
                recipient_model,
                x_boards,
                rolled_mapped,
                inject_at=inject_at,
                total_loops=total_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            cf_metrics = _eval_counterfactual_metrics(
                cf_out,
                source_B_logits=donor_logits_B,
                recipient_A_logits=recip_logits,
                best_moves_B=best_moves_B,
                legal_masks_A=masks_t,
                legal_masks_B=masks_B,
                source_B_wdl=donor_wdl_B,
                source_label="donor",
            )
            cf_metrics["causal_transport_fraction_donor_B"] = _safe_ratio(
                cf_metrics["legal_on_B_matches_donor_B"],
                self_swap_ceiling["legal_on_B_matches_recipient_B"],
            )
            cf_metrics["causal_transport_fraction_stockfish_B"] = _safe_ratio(
                cf_metrics["legal_on_B_matches_stockfish_B"],
                self_swap_ceiling["legal_on_B_matches_stockfish_B"],
            )
            cf_metrics["causal_transport_fraction_unconstrained_donor_B"] = _safe_ratio(
                cf_metrics["unconstrained_matches_donor_B"],
                self_swap_ceiling["unconstrained_matches_recipient_B"],
            )
            cf_metrics["causal_transport_fraction_flip"] = _safe_ratio(
                cf_metrics["legal_on_A_flipped_from_recipient_A"],
                self_swap_ceiling["legal_on_A_flipped_from_recipient_A"],
            )
            cf_metrics["causal_transport_fraction_legality_B"] = _safe_ratio(
                cf_metrics["unconstrained_is_legal_on_B"],
                self_swap_ceiling["unconstrained_is_legal_on_B"],
            )
        else:
            cf_metrics = {"skipped": True, "reason": "need_at_least_2_boards"}

        payload = {
            "transform": transform.to_dict(),
            "full_board": full_board,
            "counterfactual_swap": cf_metrics,
        }
        return payload, graft_out["policy_logits"].detach().to(device="cpu", dtype=torch.float64)

    composed_eval, composed_logits = _eval_one(composed_key)
    direct_eval, direct_logits = _eval_one(direct_key)

    chain_fb = composed_eval["full_board"]
    direct_fb = direct_eval["full_board"]
    chain_cf = composed_eval["counterfactual_swap"]
    direct_cf = direct_eval["counterfactual_swap"]

    chain_top1 = _mask_policy_logits(composed_logits, masks_t).argmax(dim=-1)
    direct_top1 = _mask_policy_logits(direct_logits, masks_t).argmax(dim=-1)
    chain_vs_direct_agree = float((chain_top1 == direct_top1).double().mean().item())
    kl_direct_to_chain = _mean_policy_kl(direct_logits, composed_logits, masks_t)

    comparison: dict[str, Any] = {
        "top1_retention_pct": _safe_pct(
            chain_fb["grafted_top1_acc"], direct_fb["grafted_top1_acc"]
        ),
        "cf_b_retention_pct": (
            _safe_pct(
                chain_cf["legal_on_B_matches_donor_B"],
                direct_cf["legal_on_B_matches_donor_B"],
            )
            if run_cf
            else None
        ),
        "cf_stockfish_b_retention_pct": (
            _safe_pct(
                chain_cf["legal_on_B_matches_stockfish_B"],
                direct_cf["legal_on_B_matches_stockfish_B"],
            )
            if run_cf
            else None
        ),
        "r2_retention_pct": (
            _safe_pct(chain_fb["test_r2"], direct_fb["test_r2"])
            if direct_fb["test_r2"] > 1e-12
            else None
        ),
        "cosine_retention_pct": (
            _safe_pct(chain_fb["test_cosine"], direct_fb["test_cosine"])
            if direct_fb["test_cosine"] > 1e-12
            else None
        ),
        "top1_acc_diff": float(chain_fb["grafted_top1_acc"] - direct_fb["grafted_top1_acc"]),
        "cf_b_diff": (
            float(chain_cf["legal_on_B_matches_donor_B"] - direct_cf["legal_on_B_matches_donor_B"])
            if run_cf
            else None
        ),
        "chain_vs_direct_top1_agreement": chain_vs_direct_agree,
        "kl_direct_to_chain": kl_direct_to_chain,
        "subspace_alignment": compute_subspace_alignment(
            composed_key.rotation, direct_key.rotation
        ),
        "scale_ratio": _safe_ratio(composed_key.scale, direct_key.scale),
    }

    looped = is_looped_model(recipient_model)
    resolved_loops = (
        (int(recipient_model.config.default_loops) if total_loops is None else int(total_loops))
        if looped
        else len(recipient_model.blocks)
    )

    result: dict[str, Any] = {
        "num_test_boards": int(batch_n),
        "inject_at": format_tap_key(inject_at, looped=looped),
        "inject_index": parse_tap_index(inject_at),
        "recipient_is_looped": looped,
        "total_loops": resolved_loops,
        "d_donor": composed_key.d_donor,
        "d_recipient": composed_key.d_recipient,
        "is_cross_scale": composed_key.d_donor != composed_key.d_recipient,
        "native_baselines": native_baselines,
        "self_swap_ceiling": self_swap_ceiling,
        "composed": composed_eval,
        "direct": direct_eval,
        "comparison": comparison,
    }

    if composed_ridge is not None:
        comp_r_eval, _ = _eval_one(composed_ridge)
        result["composed_ridge"] = comp_r_eval
        comparison["composed_platos_vs_composed_ridge_top1_diff"] = float(
            chain_fb["grafted_top1_acc"] - comp_r_eval["full_board"]["grafted_top1_acc"]
        )
        if run_cf:
            comparison["composed_platos_vs_composed_ridge_cf_b_diff"] = float(
                chain_cf["legal_on_B_matches_donor_B"]
                - comp_r_eval["counterfactual_swap"]["legal_on_B_matches_donor_B"]
            )
    if direct_ridge is not None:
        dir_r_eval, _ = _eval_one(direct_ridge)
        result["direct_ridge"] = dir_r_eval
    if composed_ridge is not None and direct_ridge is not None:
        comparison["ridge_top1_retention_pct"] = _safe_pct(
            result["composed_ridge"]["full_board"]["grafted_top1_acc"],
            result["direct_ridge"]["full_board"]["grafted_top1_acc"],
        )
        if run_cf:
            comparison["ridge_cf_b_retention_pct"] = _safe_pct(
                result["composed_ridge"]["counterfactual_swap"]["legal_on_B_matches_donor_B"],
                result["direct_ridge"]["counterfactual_swap"]["legal_on_B_matches_donor_B"],
            )

    if random_key is not None:
        rand_eval, _ = _eval_one(random_key)
        result["random_orthogonal_control"] = rand_eval
        comparison["composed_vs_random_top1_diff"] = float(
            chain_fb["grafted_top1_acc"] - rand_eval["full_board"]["grafted_top1_acc"]
        )
        if run_cf:
            comparison["composed_vs_random_cf_b_diff"] = float(
                chain_cf["legal_on_B_matches_donor_B"]
                - rand_eval["counterfactual_swap"]["legal_on_B_matches_donor_B"]
            )

    return result


# ---------------------------------------------------------------------------
# 6. INTERP #9c-v2: Localized Square-Selective PV-Square Surgery
# ---------------------------------------------------------------------------

_VALID_LOOP_DELTA_MODES = frozenset({"cumulative_step_delta", "net_displacement", "last_step"})


def _stack_trajectory_to_4d_tensor(
    states: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Convert trajectory states to contiguous float32 tensor of shape ``(T, B, S, D)``."""
    if isinstance(states, torch.Tensor):
        stacked = states.detach().to(device="cpu", dtype=torch.float32)
    elif isinstance(states, np.ndarray):
        stacked = torch.from_numpy(np.asarray(states, dtype=np.float32))
    else:
        if len(states) < 2:
            raise ValueError(f"states trajectory must contain at least 2 steps, got {len(states)}")
        items = [
            s.detach().to(device="cpu", dtype=torch.float32)
            if isinstance(s, torch.Tensor)
            else torch.from_numpy(np.asarray(s, dtype=np.float32))
            for s in states
        ]
        stacked = torch.stack(items, dim=0)

    if stacked.ndim == 3:
        # (T, S, D) -> (T, 1, S, D)
        stacked = stacked.unsqueeze(1)
    elif stacked.ndim != 4:
        raise ValueError(
            f"states must normalize to 3D (T, S, D) or 4D (T, B, S, D), got {tuple(stacked.shape)}"
        )
    if stacked.shape[0] < 2:
        raise ValueError(
            f"states trajectory must contain at least 2 steps, got T={stacked.shape[0]}"
        )
    if not bool(torch.isfinite(stacked).all()):
        raise ValueError("states contains non-finite values (NaN or Inf)")
    return stacked.contiguous()


def compute_per_square_loop_delta(
    states: Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor,
    *,
    mode: str = "cumulative_step_delta",
) -> np.ndarray:
    """Compute unsupervised per-square loop-delta salience scores ``(B, S)`` (INTERP #7c-v2).

    - ``"cumulative_step_delta"`` (default): exact match to INTERP #7c-v2
      ``compute_step_deltas(states)["per_square_deltas"].sum(dim=1)``.
    - ``"net_displacement"``: ``||h^{(R)} - h^{(0)}||_2`` per square.
    - ``"last_step"``: ``||h^{(R)} - h^{(R-1)}||_2`` per square.
    """
    if mode not in _VALID_LOOP_DELTA_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_LOOP_DELTA_MODES)}, got {mode!r}")

    h = _stack_trajectory_to_4d_tensor(states)  # (T, B, S, D)
    if mode == "cumulative_step_delta":
        per_sq = compute_step_deltas(h)["per_square_deltas"]  # (B, R, S)
        scores = per_sq.sum(dim=1).to(dtype=torch.float64).cpu().numpy()
    elif mode == "net_displacement":
        diff = (h[-1] - h[0]).to(dtype=torch.float64)
        scores = diff.norm(dim=-1).cpu().numpy()
    else:
        diff = (h[-1] - h[-2]).to(dtype=torch.float64)
        scores = diff.norm(dim=-1).cpu().numpy()
    return np.ascontiguousarray(scores, dtype=np.float64)


def select_topk_squares(
    square_scores: np.ndarray | torch.Tensor,
    *,
    k: int = 8,
    largest: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically select Top-k (or Bottom-k) square indices and boolean mask ``(B, S)``.

    Uses stable ``mergesort`` tie-breaking (lowest square index wins ties).
    """
    scores = (
        square_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(square_scores, torch.Tensor)
        else np.asarray(square_scores, dtype=np.float64)
    )
    if scores.ndim != 2:
        raise ValueError(f"square_scores must be 2D (B, S), got shape {scores.shape}")
    batch_size, num_squares = scores.shape
    if batch_size < 1 or num_squares < 1:
        raise ValueError(f"square_scores must be non-empty, got shape {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("square_scores contains non-finite values (NaN or Inf)")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {k!r}")
    k_int = int(k)
    if k_int < 1 or k_int > num_squares:
        raise ValueError(f"k must be in [1, {num_squares}], got {k_int}")

    order_key = -scores if largest else scores
    indices = np.argsort(order_key, axis=-1, kind="mergesort")[:, :k_int].astype(
        np.int64, copy=False
    )
    mask = np.zeros((batch_size, num_squares), dtype=bool)
    np.put_along_axis(mask, indices, True, axis=-1)
    return np.ascontiguousarray(indices, dtype=np.int64), np.ascontiguousarray(mask, dtype=bool)


def sample_random_square_masks(
    batch_size: int,
    *,
    k: int = 8,
    num_squares: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically sample ``k`` distinct squares per board without replacement."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if num_squares < 1:
        raise ValueError(f"num_squares must be >= 1, got {num_squares}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {k!r}")
    k_int = int(k)
    if k_int < 1 or k_int > num_squares:
        raise ValueError(f"k must be in [1, {num_squares}], got {k_int}")

    rng = np.random.default_rng(seed)
    masks = np.zeros((batch_size, num_squares), dtype=bool)
    for idx in range(batch_size):
        chosen = rng.choice(num_squares, size=k_int, replace=False)
        masks[idx, chosen] = True
    return masks


def blend_square_states(
    base_states: np.ndarray | torch.Tensor,
    donor_mapped_states: np.ndarray | torch.Tensor,
    square_mask: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Splice ``donor_mapped_states`` onto ``base_states`` strictly at ``square_mask == True``."""
    base = _to_state_tensor(base_states).numpy()
    donor = _to_state_tensor(donor_mapped_states).numpy()
    if base.shape != donor.shape:
        raise ValueError(
            f"State shape mismatch: base_states {base.shape} vs donor_mapped_states {donor.shape}"
        )
    mask = (
        square_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
        if isinstance(square_mask, torch.Tensor)
        else np.asarray(square_mask, dtype=bool)
    )
    if mask.ndim != 2 or mask.shape != base.shape[:2]:
        raise ValueError(f"square_mask must have shape {base.shape[:2]}, got {mask.shape}")
    return np.ascontiguousarray(np.where(mask[..., None], donor, base), dtype=np.float32)


def _compute_move_square_coverage(
    square_mask: np.ndarray,
    move_indices: torch.Tensor,
) -> dict[str, float]:
    """Compute fraction of boards whose move's from-square, to-square, or both fall inside ``square_mask``."""
    batch_n = int(square_mask.shape[0])
    moves_np = move_indices.detach().cpu().numpy().astype(np.int64, copy=False)
    from_sq = np.array([MOVE_FROM_SQ[int(m)] for m in moves_np], dtype=np.int64)
    to_sq = np.array([MOVE_TO_SQ[int(m)] for m in moves_np], dtype=np.int64)
    row_idx = np.arange(batch_n, dtype=np.int64)
    from_in = square_mask[row_idx, from_sq]
    to_in = square_mask[row_idx, to_sq]
    return {
        "from_sq_in_mask_rate": float(np.mean(from_in)),
        "to_sq_in_mask_rate": float(np.mean(to_in)),
        "either_sq_in_mask_rate": float(np.mean(from_in | to_in)),
        "both_sq_in_mask_rate": float(np.mean(from_in & to_in)),
    }


def _eval_localized_counterfactual_metrics(
    swap_outputs: dict[str, torch.Tensor],
    *,
    source_B_logits: torch.Tensor,
    recipient_A_logits: torch.Tensor,
    best_moves_B: torch.Tensor,
    legal_masks_A: torch.Tensor | None,
    legal_masks_B: torch.Tensor | None,
    source_B_wdl: torch.Tensor | None,
    square_mask: np.ndarray,
    source_label: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute discrete + continuous counterfactual surgery metrics and per-board diagnostic arrays."""
    metrics = _eval_counterfactual_metrics(
        swap_outputs,
        source_B_logits=source_B_logits,
        recipient_A_logits=recipient_A_logits,
        best_moves_B=best_moves_B,
        legal_masks_A=legal_masks_A,
        legal_masks_B=legal_masks_B,
        source_B_wdl=source_B_wdl,
        source_label=source_label,
    )

    swap_logits = swap_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    src_B_top1 = _mask_policy_logits(source_B_logits, legal_masks_B).argmax(dim=-1)

    swap_logp_B = F.log_softmax(_mask_policy_logits(swap_logits, legal_masks_B), dim=-1)
    recip_A_logp_B = F.log_softmax(_mask_policy_logits(recipient_A_logits, legal_masks_B), dim=-1)
    swap_probs_B = swap_logp_B.exp()
    recip_A_probs_B = recip_A_logp_B.exp()

    gather_idx = src_B_top1.unsqueeze(1)
    prob_graft = swap_probs_B.gather(1, gather_idx).squeeze(1)
    prob_recip_A = recip_A_probs_B.gather(1, gather_idx).squeeze(1)
    delta_prob = prob_graft - prob_recip_A
    logp_shift = swap_logp_B.gather(1, gather_idx).squeeze(1) - recip_A_logp_B.gather(
        1, gather_idx
    ).squeeze(1)

    kl_src_to_swap = _per_board_policy_kl(source_B_logits, swap_logits, legal_masks_B)
    kl_src_to_recip_A = _per_board_policy_kl(source_B_logits, recipient_A_logits, legal_masks_B)
    kl_reduction = kl_src_to_recip_A - kl_src_to_swap

    raw_prob_graft = F.softmax(swap_logits, dim=-1).gather(1, gather_idx).squeeze(1)
    raw_prob_recip_A = F.softmax(recipient_A_logits, dim=-1).gather(1, gather_idx).squeeze(1)
    delta_raw_prob = raw_prob_graft - raw_prob_recip_A

    src_cov = _compute_move_square_coverage(square_mask, src_B_top1)
    sf_cov = _compute_move_square_coverage(square_mask, best_moves_B)

    metrics[f"mean_prob_{source_label}_B_top1_on_B"] = float(prob_graft.mean().item())
    metrics[f"mean_prob_recipient_A_for_{source_label}_B_top1_on_B"] = float(
        prob_recip_A.mean().item()
    )
    metrics[f"delta_prob_{source_label}_B_top1_on_B"] = float(delta_prob.mean().item())
    metrics[f"mean_logp_shift_{source_label}_B_top1"] = float(logp_shift.mean().item())
    metrics[f"kl_{source_label}_B_to_graft"] = float(kl_src_to_swap.mean().item())
    metrics[f"kl_{source_label}_B_to_recipient_A"] = float(kl_src_to_recip_A.mean().item())
    metrics["kl_reduction_vs_recipient_A"] = float(kl_reduction.mean().item())
    metrics[f"raw_prob_{source_label}_B_top1"] = float(raw_prob_graft.mean().item())
    metrics[f"delta_raw_prob_{source_label}_B_top1"] = float(delta_raw_prob.mean().item())
    metrics["pv_from_to_coverage"] = {
        f"{source_label}_top1_from_sq_in_mask_rate": src_cov["from_sq_in_mask_rate"],
        f"{source_label}_top1_to_sq_in_mask_rate": src_cov["to_sq_in_mask_rate"],
        f"{source_label}_top1_either_sq_in_mask_rate": src_cov["either_sq_in_mask_rate"],
        f"{source_label}_top1_both_sq_in_mask_rate": src_cov["both_sq_in_mask_rate"],
        "stockfish_B_from_sq_in_mask_rate": sf_cov["from_sq_in_mask_rate"],
        "stockfish_B_to_sq_in_mask_rate": sf_cov["to_sq_in_mask_rate"],
        "stockfish_B_either_sq_in_mask_rate": sf_cov["either_sq_in_mask_rate"],
        "stockfish_B_both_sq_in_mask_rate": sf_cov["both_sq_in_mask_rate"],
    }

    per_board = {
        "delta_prob": delta_prob.numpy(),
        "kl_reduction": kl_reduction.numpy(),
    }
    return metrics, per_board


def _aggregate_seed_metric_dicts(
    seed_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute element-wise ``mean`` and ``std`` across multi-seed metric dictionaries."""
    mean_out: dict[str, Any] = {}
    std_out: dict[str, Any] = {}
    first = seed_results[0]
    for key, val in first.items():
        if key == "seed":
            continue
        if isinstance(val, dict):
            sub_mean, sub_std = _aggregate_seed_metric_dicts([r[key] for r in seed_results])
            mean_out[key] = sub_mean
            std_out[key] = sub_std
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            arr = np.array([float(r[key]) for r in seed_results], dtype=np.float64)
            mean_out[key] = float(np.mean(arr))
            std_out[key] = float(np.std(arr, ddof=0))
        elif val is None:
            mean_out[key] = None
            std_out[key] = None
    return mean_out, std_out


def evaluate_localized_surgery(
    recipient_model: nn.Module,
    board_planes: torch.Tensor | np.ndarray,
    donor_test_states: np.ndarray | torch.Tensor,
    recipient_test_states: np.ndarray | torch.Tensor,
    platos_key: PlatosKeyTransform,
    donor_square_scores: np.ndarray | torch.Tensor,
    *,
    inject_at: int | str,
    best_move_idx: torch.Tensor | np.ndarray | Sequence[int],
    donor_native_outputs: dict[str, torch.Tensor],
    recipient_native_outputs: dict[str, torch.Tensor],
    k_squares: int = 8,
    random_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    same_board_random_seeds: Sequence[int] | None = None,
    include_bottom_k: bool = True,
    include_same_board: bool = True,
    legal_masks: torch.Tensor | np.ndarray | None = None,
    wdl_targets: torch.Tensor | np.ndarray | None = None,
    total_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    amp_dtype: str = "none",
    counterfactual_shift: int = 1,
) -> dict[str, Any]:
    """Run localized square-selective Plato's Key surgery (INTERP #9c-v2).

    Splices ONLY ``k_squares`` mapped donor square states into the recipient's
    native state via genuine (non-equivariant) :func:`forward_from_graft` calls
    under four controlled conditions:

    1. ``top_k_pv``: Donor Board B's Top-k unsupervised loop-delta PV squares.
    2. ``random_k``: Multi-seed uniformly sampled ``k`` squares (``mean +- std``
       + exact one-sided :func:`mann_whitney_u` p-value vs ``top_k_pv``).
    3. ``bottom_k`` (optional): Donor Board B's ``k`` quietest squares.
    4. ``all_64`` & ``self_swap_{top_k,all_64}``: Full-board and native
       self-swap causal ceilings.

    Optionally also evaluates same-board ``A -> A`` sparse injection.
    """
    if len(random_seeds) < 1:
        raise ValueError("random_seeds must contain at least one seed")
    sb_seeds = tuple(random_seeds if same_board_random_seeds is None else same_board_random_seeds)
    if include_same_board and len(sb_seeds) < 1:
        raise ValueError("same_board_random_seeds must contain at least one seed")

    x_boards = _to_board_tensor(board_planes)
    d_states_np = _to_state_tensor(donor_test_states).numpy()
    r_states_np = _to_state_tensor(recipient_test_states).numpy()
    batch_n, num_squares, _ = r_states_np.shape
    if x_boards.shape[0] != batch_n or d_states_np.shape[0] != batch_n:
        raise ValueError(
            f"Batch size mismatch: boards={x_boards.shape[0]}, donor={d_states_np.shape[0]}, "
            f"recipient={batch_n}"
        )

    scores_np = (
        donor_square_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(donor_square_scores, torch.Tensor)
        else np.asarray(donor_square_scores, dtype=np.float64)
    )
    if scores_np.shape != (batch_n, num_squares):
        raise ValueError(
            f"donor_square_scores must have shape ({batch_n}, {num_squares}), got {scores_np.shape}"
        )
    if not np.all(np.isfinite(scores_np)):
        raise ValueError("donor_square_scores contains non-finite values (NaN or Inf)")

    donor_logits = (
        donor_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    recip_logits = (
        recipient_native_outputs["policy_logits"].detach().to(device="cpu", dtype=torch.float64)
    )
    vocab_size = int(recip_logits.shape[1])
    best_moves = _normalize_best_moves(best_move_idx, batch_n)
    masks_t = _normalize_optional_mask(legal_masks, batch_n, vocab_size)
    wdl_classes = _normalize_wdl_target_classes(wdl_targets, batch_n)

    donor_wdl = (
        donor_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in donor_native_outputs
        else None
    )
    recip_wdl = (
        recipient_native_outputs["wdl_logits"].detach().to(device="cpu", dtype=torch.float64)
        if "wdl_logits" in recipient_native_outputs
        else None
    )

    donor_masked = _mask_policy_logits(donor_logits, masks_t)
    recip_masked = _mask_policy_logits(recip_logits, masks_t)
    donor_top1 = donor_masked.argmax(dim=-1)
    recip_top1 = recip_masked.argmax(dim=-1)
    recip_native_acc = float((recip_top1 == best_moves).double().mean().item())
    recip_native_raw_acc = float((recip_logits.argmax(dim=-1) == best_moves).double().mean().item())

    native_baselines: dict[str, Any] = {
        "donor_top1_acc": float((donor_top1 == best_moves).double().mean().item()),
        "recipient_top1_acc": recip_native_acc,
        "donor_recipient_top1_agreement": float((donor_top1 == recip_top1).double().mean().item()),
        "kl_donor_to_recipient": _mean_policy_kl(donor_logits, recip_logits, masks_t),
    }

    mapped_A = np.asarray(platos_key.transform(d_states_np), dtype=np.float32)
    all_true_mask = np.ones((batch_n, num_squares), dtype=bool)

    run_cf = batch_n >= 2
    shift = int(counterfactual_shift) % batch_n if run_cf else 0
    if run_cf and shift == 0:
        shift = 1

    counterfactual_section: dict[str, Any]
    if run_cf:
        mapped_B = np.roll(mapped_A, shift=shift, axis=0)
        recip_B = np.roll(r_states_np, shift=shift, axis=0)
        scores_B = np.roll(scores_np, shift=shift, axis=0)
        best_moves_B = torch.roll(best_moves, shifts=shift, dims=0)
        masks_B = torch.roll(masks_t, shifts=shift, dims=0) if masks_t is not None else None
        donor_logits_B = torch.roll(donor_logits, shifts=shift, dims=0)
        recip_logits_B = torch.roll(recip_logits, shifts=shift, dims=0)
        donor_wdl_B = torch.roll(donor_wdl, shifts=shift, dims=0) if donor_wdl is not None else None
        recip_wdl_B = torch.roll(recip_wdl, shifts=shift, dims=0) if recip_wdl is not None else None

        _, top_k_mask_B = select_topk_squares(scores_B, k=k_squares, largest=True)

        def _run_cf_condition(
            source_states_B: np.ndarray,
            sq_mask: np.ndarray,
            *,
            source_B_logits: torch.Tensor,
            source_B_wdl: torch.Tensor | None,
            source_label: str,
        ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            blended = blend_square_states(r_states_np, source_states_B, sq_mask)
            out = forward_from_graft(
                recipient_model,
                x_boards,
                blended,
                inject_at=inject_at,
                total_loops=total_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            return _eval_localized_counterfactual_metrics(
                out,
                source_B_logits=source_B_logits,
                recipient_A_logits=recip_logits,
                best_moves_B=best_moves_B,
                legal_masks_A=masks_t,
                legal_masks_B=masks_B,
                source_B_wdl=source_B_wdl,
                square_mask=sq_mask,
                source_label=source_label,
            )

        # Self-swap ceilings (Recipient(B) -> Recipient(A))
        self_swap_all64, _ = _run_cf_condition(
            recip_B,
            all_true_mask,
            source_B_logits=recip_logits_B,
            source_B_wdl=recip_wdl_B,
            source_label="recipient",
        )
        self_swap_top_k, _ = _run_cf_condition(
            recip_B,
            top_k_mask_B,
            source_B_logits=recip_logits_B,
            source_B_wdl=recip_wdl_B,
            source_label="recipient",
        )

        # Donor conditions: all_64, top_k_pv, multi-seed random_k, optional bottom_k
        all_64_cf, _ = _run_cf_condition(
            mapped_B,
            all_true_mask,
            source_B_logits=donor_logits_B,
            source_B_wdl=donor_wdl_B,
            source_label="donor",
        )
        top_k_cf, top_k_pb = _run_cf_condition(
            mapped_B,
            top_k_mask_B,
            source_B_logits=donor_logits_B,
            source_B_wdl=donor_wdl_B,
            source_label="donor",
        )

        rand_seed_dicts: list[dict[str, Any]] = []
        rand_dp_list: list[np.ndarray] = []
        rand_kl_list: list[np.ndarray] = []
        for s_val in random_seeds:
            r_mask = sample_random_square_masks(
                batch_n, k=k_squares, num_squares=num_squares, seed=int(s_val)
            )
            r_metrics, r_pb = _run_cf_condition(
                mapped_B,
                r_mask,
                source_B_logits=donor_logits_B,
                source_B_wdl=donor_wdl_B,
                source_label="donor",
            )
            r_metrics["seed"] = int(s_val)
            rand_seed_dicts.append(r_metrics)
            rand_dp_list.append(r_pb["delta_prob"])
            rand_kl_list.append(r_pb["kl_reduction"])

        rand_mean, rand_std = _aggregate_seed_metric_dicts(rand_seed_dicts)
        rand_dp_board_mean = np.mean(np.stack(rand_dp_list, axis=0), axis=0)
        rand_kl_board_mean = np.mean(np.stack(rand_kl_list, axis=0), axis=0)

        mwu_dp_u, mwu_dp_p = mann_whitney_u(
            top_k_pb["delta_prob"], rand_dp_board_mean, alternative="greater"
        )
        mwu_kl_u, mwu_kl_p = mann_whitney_u(
            top_k_pb["kl_reduction"], rand_kl_board_mean, alternative="greater"
        )

        stat_tests: dict[str, Any] = {
            "top_k_vs_random_k_delta_prob_mwu": {
                "u_stat": mwu_dp_u,
                "p_value": mwu_dp_p,
                "alternative": "greater",
            },
            "top_k_vs_random_k_kl_reduction_mwu": {
                "u_stat": mwu_kl_u,
                "p_value": mwu_kl_p,
                "alternative": "greater",
            },
            "top_k_vs_random_k_paired_win_rate_delta_prob": float(
                np.mean(top_k_pb["delta_prob"] > rand_dp_board_mean)
            ),
            "top_k_vs_random_k_paired_win_rate_kl_reduction": float(
                np.mean(top_k_pb["kl_reduction"] > rand_kl_board_mean)
            ),
        }

        bottom_k_cf: dict[str, Any] | None = None
        if include_bottom_k:
            _, bottom_k_mask_B = select_topk_squares(scores_B, k=k_squares, largest=False)
            bottom_k_cf, bottom_k_pb = _run_cf_condition(
                mapped_B,
                bottom_k_mask_B,
                source_B_logits=donor_logits_B,
                source_B_wdl=donor_wdl_B,
                source_label="donor",
            )
            bot_dp_u, bot_dp_p = mann_whitney_u(
                top_k_pb["delta_prob"], bottom_k_pb["delta_prob"], alternative="greater"
            )
            bot_kl_u, bot_kl_p = mann_whitney_u(
                top_k_pb["kl_reduction"], bottom_k_pb["kl_reduction"], alternative="greater"
            )
            stat_tests["top_k_vs_bottom_k_delta_prob_mwu"] = {
                "u_stat": bot_dp_u,
                "p_value": bot_dp_p,
                "alternative": "greater",
            }
            stat_tests["top_k_vs_bottom_k_kl_reduction_mwu"] = {
                "u_stat": bot_kl_u,
                "p_value": bot_kl_p,
                "alternative": "greater",
            }

        localization_summary = {
            "k_squares": int(k_squares),
            "fraction_of_board": float(k_squares / num_squares),
            "top_k_vs_random_k_ratio": {
                "legal_on_B_matches_donor_B": _safe_ratio(
                    top_k_cf["legal_on_B_matches_donor_B"],
                    rand_mean["legal_on_B_matches_donor_B"],
                ),
                "legal_on_A_flipped_from_recipient_A": _safe_ratio(
                    top_k_cf["legal_on_A_flipped_from_recipient_A"],
                    rand_mean["legal_on_A_flipped_from_recipient_A"],
                ),
                "delta_prob_donor_B_top1_on_B": _safe_ratio(
                    top_k_cf["delta_prob_donor_B_top1_on_B"],
                    rand_mean["delta_prob_donor_B_top1_on_B"],
                ),
                "kl_reduction_vs_recipient_A": _safe_ratio(
                    top_k_cf["kl_reduction_vs_recipient_A"],
                    rand_mean["kl_reduction_vs_recipient_A"],
                ),
                "raw_prob_donor_B_top1": _safe_ratio(
                    top_k_cf["raw_prob_donor_B_top1"],
                    rand_mean["raw_prob_donor_B_top1"],
                ),
            },
            "top_k_pct_of_all64": {
                "legal_on_B_matches_donor_B": _safe_pct(
                    top_k_cf["legal_on_B_matches_donor_B"],
                    all_64_cf["legal_on_B_matches_donor_B"],
                ),
                "legal_on_A_flipped_from_recipient_A": _safe_pct(
                    top_k_cf["legal_on_A_flipped_from_recipient_A"],
                    all_64_cf["legal_on_A_flipped_from_recipient_A"],
                ),
                "delta_prob_donor_B_top1_on_B": _safe_pct(
                    top_k_cf["delta_prob_donor_B_top1_on_B"],
                    all_64_cf["delta_prob_donor_B_top1_on_B"],
                ),
                "kl_reduction_vs_recipient_A": _safe_pct(
                    top_k_cf["kl_reduction_vs_recipient_A"],
                    all_64_cf["kl_reduction_vs_recipient_A"],
                ),
                "raw_prob_donor_B_top1": _safe_pct(
                    top_k_cf["raw_prob_donor_B_top1"],
                    all_64_cf["raw_prob_donor_B_top1"],
                ),
            },
            "top_k_pct_of_self_swap_top_k": {
                "legal_on_B_matches_source_B": _safe_pct(
                    top_k_cf["legal_on_B_matches_donor_B"],
                    self_swap_top_k["legal_on_B_matches_recipient_B"],
                ),
                "delta_prob_source_B_top1_on_B": _safe_pct(
                    top_k_cf["delta_prob_donor_B_top1_on_B"],
                    self_swap_top_k["delta_prob_recipient_B_top1_on_B"],
                ),
                "kl_reduction_vs_recipient_A": _safe_pct(
                    top_k_cf["kl_reduction_vs_recipient_A"],
                    self_swap_top_k["kl_reduction_vs_recipient_A"],
                ),
            },
            "statistical_tests": stat_tests,
        }

        counterfactual_section = {
            "top_k_pv": top_k_cf,
            "random_k": {
                "seeds": [int(s) for s in random_seeds],
                "mean": rand_mean,
                "std": rand_std,
                "per_seed": rand_seed_dicts,
            },
            "all_64": all_64_cf,
            "self_swap_top_k": self_swap_top_k,
            "self_swap_all_64": self_swap_all64,
            "localization_summary": localization_summary,
        }
        if bottom_k_cf is not None:
            counterfactual_section["bottom_k"] = bottom_k_cf
    else:
        counterfactual_section = {"skipped": True, "reason": "need_at_least_2_boards"}

    same_board_section: dict[str, Any] | None = None
    if include_same_board:
        _, top_k_mask_A = select_topk_squares(scores_np, k=k_squares, largest=True)

        def _run_sb_condition(sq_mask: np.ndarray) -> dict[str, Any]:
            blended = blend_square_states(r_states_np, mapped_A, sq_mask)
            out = forward_from_graft(
                recipient_model,
                x_boards,
                blended,
                inject_at=inject_at,
                total_loops=total_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            fb = _eval_full_board_metrics(
                out,
                best_moves=best_moves,
                donor_logits=donor_logits,
                recipient_logits=recip_logits,
                donor_wdl=donor_wdl,
                recipient_wdl=recip_wdl,
                legal_masks=masks_t,
                wdl_classes=wdl_classes,
                recipient_native_top1_acc=recip_native_acc,
                recipient_native_unconstrained_acc=recip_native_raw_acc,
            )
            cov = _compute_move_square_coverage(sq_mask, donor_top1)
            fb["donor_top1_from_sq_in_mask_rate"] = cov["from_sq_in_mask_rate"]
            fb["donor_top1_to_sq_in_mask_rate"] = cov["to_sq_in_mask_rate"]
            return fb

        sb_all64 = _run_sb_condition(all_true_mask)
        sb_top_k = _run_sb_condition(top_k_mask_A)
        sb_rand_dicts: list[dict[str, Any]] = []
        for s_val in sb_seeds:
            r_mask_A = sample_random_square_masks(
                batch_n, k=k_squares, num_squares=num_squares, seed=int(s_val)
            )
            sb_r = _run_sb_condition(r_mask_A)
            sb_r["seed"] = int(s_val)
            sb_rand_dicts.append(sb_r)
        sb_rand_mean, sb_rand_std = _aggregate_seed_metric_dicts(sb_rand_dicts)

        same_board_section = {
            "top_k_pv": sb_top_k,
            "random_k": {
                "seeds": [int(s) for s in sb_seeds],
                "mean": sb_rand_mean,
                "std": sb_rand_std,
                "per_seed": sb_rand_dicts,
            },
            "all_64": sb_all64,
        }
        if include_bottom_k:
            _, bottom_k_mask_A = select_topk_squares(scores_np, k=k_squares, largest=False)
            same_board_section["bottom_k"] = _run_sb_condition(bottom_k_mask_A)

    looped = is_looped_model(recipient_model)
    resolved_loops = (
        (int(recipient_model.config.default_loops) if total_loops is None else int(total_loops))
        if looped
        else len(recipient_model.blocks)
    )

    result: dict[str, Any] = {
        "num_test_boards": int(batch_n),
        "k_squares": int(k_squares),
        "inject_at": format_tap_key(inject_at, looped=looped),
        "inject_index": parse_tap_index(inject_at),
        "recipient_is_looped": looped,
        "total_loops": resolved_loops,
        "d_donor": platos_key.d_donor,
        "d_recipient": platos_key.d_recipient,
        "is_cross_scale": platos_key.d_donor != platos_key.d_recipient,
        "transform": platos_key.to_dict(),
        "native_baselines": native_baselines,
        "counterfactual": counterfactual_section,
    }
    if same_board_section is not None:
        result["same_board"] = same_board_section
    return result
