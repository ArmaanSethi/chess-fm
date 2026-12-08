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
from pathlib import Path
from typing import Any, overload

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import _flip_square_vertical
from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    MOVE_FROM_SQ,
    MOVE_TO_IDX,
    MOVE_TO_SQ,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.eval.puzzles import (
    PuzzleRecord,
    encode_board_chesspos64_key,
    estimate_puzzle_elo,
)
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


# ---------------------------------------------------------------------------
# 7. INTERP #12: Dark Tactics Recovery via Plato's Key
# ---------------------------------------------------------------------------

DARK_TACTICS_RATING_BANDS: tuple[tuple[int, int], ...] = (
    (0, 1199),
    (1200, 1599),
    (1600, 1999),
    (2000, 2399),
    (2400, 9999),
)

TACTICAL_CATEGORIES: tuple[str, ...] = (
    "mate_in_1",
    "mate_in_2plus",
    "promotion",
    "first_move_check_non_mate",
    "first_move_capture_non_check",
    "quiet_tactic",
)

_VALID_DARK_TACTICS_MODES = frozenset({"full", "full_board_only"})


def wilson_proportion_ci(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> dict[str, int | float | None]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    k = int(successes)
    n = int(total)
    if n < 0:
        raise ValueError(f"total must be >= 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"successes must be in [0, {n}], got {k}")
    if z <= 0.0 or not math.isfinite(z):
        raise ValueError(f"z must be positive and finite, got {z!r}")

    if n == 0:
        return {
            "successes": 0,
            "total": 0,
            "rate": None,
            "ci_low": None,
            "ci_high": None,
        }

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    ci_low = 0.0 if k == 0 else max(0.0, center - half)
    ci_high = 1.0 if k == n else min(1.0, center + half)
    return {
        "successes": k,
        "total": n,
        "rate": float(p),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply step-down Holm-Bonferroni multiple-testing correction clipped to ``[0, 1]``."""
    if not p_values:
        return {}

    items: list[tuple[str, float]] = []
    for key, raw_p in p_values.items():
        val = float(raw_p)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"p-value for {key!r} must be finite in [0, 1], got {raw_p!r}")
        items.append((key, val))

    m = len(items)
    ordered = sorted(items, key=lambda kv: (kv[1], kv[0]))
    adjusted_map: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p_val) in enumerate(ordered):
        adj = min(1.0, float(m - rank) * p_val)
        running_max = max(running_max, adj)
        adjusted_map[key] = float(running_max)

    return {key: adjusted_map[key] for key in p_values}


def _log_binom_half_pmf(k: int, n: int) -> float:
    """Compute ``log(C(n, k) * 2^-n)`` stably for arbitrary ``n``."""
    return (
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - float(n) * math.log(2.0)
    )


def _exact_mcnemar_test(n_a_only: int, n_b_only: int) -> dict[str, int | float]:
    """Exact binomial McNemar test returning both ``p_two_sided`` and ``p_one_sided`` (``A > B``)."""
    a = int(n_a_only)
    b = int(n_b_only)
    if a < 0 or b < 0:
        raise ValueError(f"Discordant counts must be >= 0, got n_a_only={a}, n_b_only={b}")
    n_disc = a + b
    if n_disc == 0:
        return {
            "n_a_only": 0,
            "n_b_only": 0,
            "n_discordant": 0,
            "p_two_sided": 1.0,
            "p_one_sided": 1.0,
        }

    k_min = min(a, b)
    if n_disc <= 900:
        denom = float(1 << n_disc)
        tail_min = sum(math.comb(n_disc, j) for j in range(k_min + 1)) / denom
        p_two = min(1.0, 2.0 * tail_min)
        p_one = sum(math.comb(n_disc, j) for j in range(a, n_disc + 1)) / denom
    else:
        tail_min = sum(math.exp(_log_binom_half_pmf(j, n_disc)) for j in range(k_min + 1))
        p_two = min(1.0, 2.0 * tail_min)
        p_one = sum(math.exp(_log_binom_half_pmf(j, n_disc)) for j in range(a, n_disc + 1))

    return {
        "n_a_only": a,
        "n_b_only": b,
        "n_discordant": n_disc,
        "p_two_sided": float(min(max(p_two, 0.0), 1.0)),
        "p_one_sided": float(min(max(p_one, 0.0), 1.0)),
    }


def fit_unrotated_identity_key(
    X_donor: np.ndarray | torch.Tensor,
    X_recipient: np.ndarray | torch.Tensor,
    *,
    match_norm: bool = True,
    eps: float = 1e-12,
) -> PlatosKeyTransform:
    """Construct an unrotated identity / leading semi-orthogonal slice control key.

    Sets ``R = I`` when ``d_d == d_r`` or ``R[:min_d, :min_d] = I`` when
    ``d_d != d_r`` (so ``||R^T R - I||_F == 0.0`` or ``||R R^T - I||_F == 0.0``
    exactly), centered on ``(mu_donor, mu_recipient)`` with exact RMS energy
    matching (``match_norm=True``) or optimal positive scalar (``match_norm=False``).
    Isolates the contribution of orthogonal Procrustes SVD rotation ``R`` from
    mean/scale matching alone.
    """
    x_d = _to_2d_float64(X_donor, "X_donor")
    x_r = _to_2d_float64(X_recipient, "X_recipient")
    if x_d.shape[0] != x_r.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X_donor has {x_d.shape[0]} rows vs X_recipient {x_r.shape[0]}"
        )

    d_d, d_r = x_d.shape[1], x_r.shape[1]
    min_d = min(d_d, d_r)
    rotation = np.zeros((d_d, d_r), dtype=np.float64)
    rotation[:min_d, :min_d] = np.eye(min_d, dtype=np.float64)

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
    sv = np.ones(min_d, dtype=np.float64)

    return PlatosKeyTransform(
        mu_donor=np.ascontiguousarray(mu_d, dtype=np.float64),
        mu_recipient=np.ascontiguousarray(mu_r, dtype=np.float64),
        rotation=np.ascontiguousarray(rotation, dtype=np.float64),
        scale=float(scale),
        singular_values=sv,
        fit_r2=metrics["r2"],
        fit_cosine=metrics["cosine"],
        orthogonality_error=ortho_err,
    )


@dataclass(frozen=True)
class CanonicalPuzzlePlies:
    """Pre-extracted canonical odd-ply boards & exact DeepMind scoring tables.

    Because DeepMind's exact-sequence puzzle protocol never branches off
    ``rec.moves``, every player-turn position reachable under any grafting
    condition belongs to this deterministic ``M``-row flat table indexed by
    CSR offsets ``puzzle_ply_offsets`` of shape ``(N + 1,)``.
    """

    puzzles: tuple[PuzzleRecord, ...]
    puzzle_ply_offsets: np.ndarray
    board_planes: np.ndarray
    legal_masks: np.ndarray
    expected_move_idx: np.ndarray
    checkmate_move_masks: np.ndarray
    oracle_pv_square_masks: np.ndarray
    tactical_categories: tuple[str, ...]
    player_ply_counts: np.ndarray
    board_keys_34b: tuple[bytes, ...]
    all_premove_keys_34b: frozenset[bytes]
    ply_is_black: np.ndarray
    ply1_fens: tuple[str, ...]

    @property
    def num_puzzles(self) -> int:
        return len(self.puzzles)

    @property
    def num_plies(self) -> int:
        return int(self.board_planes.shape[0])


def _classify_puzzle_tactical_category(rec: PuzzleRecord) -> str:
    """Deterministically assign one mutually exclusive tactical motif category."""
    board = chess.Board(rec.fen)
    board.push_uci(rec.moves[0])  # Opponent setup move

    mv1 = chess.Move.from_uci(rec.moves[1])
    ply1_is_capture = board.is_capture(mv1)
    any_player_promotion = mv1.promotion is not None

    board.push(mv1)
    ply1_is_mate = board.is_checkmate()
    ply1_is_check = board.is_check()

    for ply in range(2, len(rec.moves)):
        mv = chess.Move.from_uci(rec.moves[ply])
        if (ply % 2) == 1 and mv.promotion is not None:
            any_player_promotion = True
        board.push(mv)

    ends_in_mate = board.is_checkmate()
    if ply1_is_mate:
        return "mate_in_1"
    if ends_in_mate:
        return "mate_in_2plus"
    if any_player_promotion:
        return "promotion"
    if ply1_is_check:
        return "first_move_check_non_mate"
    if ply1_is_capture:
        return "first_move_capture_non_check"
    return "quiet_tactic"


def build_canonical_puzzle_plies(puzzles: Sequence[PuzzleRecord]) -> CanonicalPuzzlePlies:
    """Build deterministic canonical STM-flipped odd-ply boards and exact checkmate masks."""
    puzzle_tuple = tuple(puzzles)
    n_puzzles = len(puzzle_tuple)
    if n_puzzles == 0:
        raise ValueError("puzzles must be non-empty")

    offsets = np.zeros(n_puzzles + 1, dtype=np.int64)
    player_ply_counts = np.zeros(n_puzzles, dtype=np.int64)
    total_plies = 0
    for i, rec in enumerate(puzzle_tuple):
        n_pp = len(rec.moves) // 2
        player_ply_counts[i] = n_pp
        total_plies += n_pp
        offsets[i + 1] = total_plies

    vocab_size = len(IDX_TO_MOVE)
    board_planes = np.zeros((total_plies, 64, 112), dtype=np.float32)
    legal_masks = np.zeros((total_plies, vocab_size), dtype=bool)
    expected_move_idx = np.zeros(total_plies, dtype=np.int64)
    checkmate_move_masks = np.zeros((total_plies, vocab_size), dtype=bool)
    oracle_pv_square_masks = np.zeros((total_plies, 64), dtype=bool)
    ply_is_black = np.zeros(total_plies, dtype=bool)

    board_keys_34b: list[bytes] = []
    all_premove_keys: set[bytes] = set()
    tactical_categories: list[str] = []
    ply1_fens: list[str] = []

    row = 0
    for rec in puzzle_tuple:
        tactical_categories.append(_classify_puzzle_tactical_category(rec))
        board = chess.Board(rec.fen)
        for ply, uci in enumerate(rec.moves):
            # Record every pre-move position key (both legal-EP and raw-EP) for overlap audit
            key_legal = encode_board_chesspos64_key(board, legal_ep_only=True)
            all_premove_keys.add(key_legal)
            if board.ep_square is not None and not board.has_legal_en_passant():
                all_premove_keys.add(encode_board_chesspos64_key(board, legal_ep_only=False))

            if (ply % 2) == 1:
                is_black = board.turn == chess.BLACK
                if ply == 1:
                    ply1_fens.append(board.fen())

                board_planes[row] = encode_fen_mode0(board.fen(), flip_if_black=True)
                lmask = legal_move_mask(board, flipped=True)
                legal_masks[row] = lmask
                ply_is_black[row] = is_black
                board_keys_34b.append(key_legal)

                canon_uci = flip_move_uci(uci) if is_black else uci
                exp_idx = MOVE_TO_IDX.get(canon_uci)
                if exp_idx is None or not bool(lmask[exp_idx]):
                    raise ValueError(
                        f"Expected solution move {uci!r} (canon {canon_uci!r}) at ply {ply} "
                        f"is not legal in puzzle {rec.puzzle_id!r}"
                    )
                expected_move_idx[row] = exp_idx

                # Precompute exact immediate-checkmate legal moves for bit-exact DeepMind parity
                for mv in board.legal_moves:
                    board.push(mv)
                    is_mate = board.is_checkmate()
                    board.pop()
                    if is_mate:
                        mv_uci = mv.uci()
                        canon_mv = flip_move_uci(mv_uci) if is_black else mv_uci
                        cm_idx = MOVE_TO_IDX.get(canon_mv)
                        if cm_idx is not None:
                            checkmate_move_masks[row, cm_idx] = True

                # Oracle PV squares in canonical STM coordinates for remaining solution plies
                for rem_uci in rec.moves[ply:]:
                    rem_mv = chess.Move.from_uci(rem_uci)
                    f_sq = (
                        _flip_square_vertical(rem_mv.from_square)
                        if is_black
                        else rem_mv.from_square
                    )
                    t_sq = _flip_square_vertical(rem_mv.to_square) if is_black else rem_mv.to_square
                    oracle_pv_square_masks[row, f_sq] = True
                    oracle_pv_square_masks[row, t_sq] = True

                row += 1

            board.push_uci(uci)

    return CanonicalPuzzlePlies(
        puzzles=puzzle_tuple,
        puzzle_ply_offsets=offsets,
        board_planes=np.ascontiguousarray(board_planes, dtype=np.float32),
        legal_masks=np.ascontiguousarray(legal_masks, dtype=bool),
        expected_move_idx=np.ascontiguousarray(expected_move_idx, dtype=np.int64),
        checkmate_move_masks=np.ascontiguousarray(checkmate_move_masks, dtype=bool),
        oracle_pv_square_masks=np.ascontiguousarray(oracle_pv_square_masks, dtype=bool),
        tactical_categories=tuple(tactical_categories),
        player_ply_counts=player_ply_counts,
        board_keys_34b=tuple(board_keys_34b),
        all_premove_keys_34b=frozenset(all_premove_keys),
        ply_is_black=ply_is_black,
        ply1_fens=tuple(ply1_fens),
    )


def build_oracle_pv_topk_masks(
    oracle_pv_masks: np.ndarray | torch.Tensor,
    fallback_scores: np.ndarray | torch.Tensor,
    *,
    k: int = 8,
) -> np.ndarray:
    """Build exact cardinality-``k`` oracle PV masks padded/truncated via ``fallback_scores``."""
    pv = (
        oracle_pv_masks.detach().to(device="cpu", dtype=torch.bool).numpy()
        if isinstance(oracle_pv_masks, torch.Tensor)
        else np.asarray(oracle_pv_masks, dtype=bool)
    )
    scores = (
        fallback_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(fallback_scores, torch.Tensor)
        else np.asarray(fallback_scores, dtype=np.float64)
    )
    if pv.ndim != 2 or scores.shape != pv.shape:
        raise ValueError(
            f"oracle_pv_masks {pv.shape} and fallback_scores {scores.shape} must be matching 2D"
        )
    batch_n, num_squares = pv.shape
    if batch_n < 1 or num_squares < 1:
        raise ValueError(f"oracle_pv_masks must be non-empty, got shape {pv.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("fallback_scores contains non-finite values (NaN or Inf)")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer, got {k!r}")
    k_int = int(k)
    if k_int < 1 or k_int > num_squares:
        raise ValueError(f"k must be in [1, {num_squares}], got {k_int}")

    out = np.zeros((batch_n, num_squares), dtype=bool)
    for i in range(batch_n):
        row_pv = pv[i]
        row_scores = scores[i]
        pv_idx = np.flatnonzero(row_pv)
        n_pv = int(pv_idx.size)
        if n_pv == k_int:
            out[i, pv_idx] = True
        elif n_pv < k_int:
            out[i, pv_idx] = True
            non_pv_idx = np.flatnonzero(~row_pv)
            order = np.argsort(-row_scores[non_pv_idx], kind="mergesort")
            chosen_pad = non_pv_idx[order[: k_int - n_pv]]
            out[i, chosen_pad] = True
        else:
            order = np.argsort(-row_scores[pv_idx], kind="mergesort")
            chosen_pv = pv_idx[order[:k_int]]
            out[i, chosen_pv] = True
    return out


def _select_legal_argmax_indices(
    policy_logits: torch.Tensor | np.ndarray,
    legal_masks: np.ndarray,
) -> np.ndarray:
    """Match ``make_torch_puzzle_predictor`` FP32 ``-inf`` legal masking & argmax identically."""
    logits_t = (
        policy_logits.detach().to(device="cpu", dtype=torch.float32)
        if isinstance(policy_logits, torch.Tensor)
        else torch.from_numpy(np.asarray(policy_logits, dtype=np.float32))
    )
    mask_t = torch.from_numpy(np.asarray(legal_masks, dtype=bool))
    if logits_t.shape != mask_t.shape:
        raise ValueError(
            f"policy_logits shape {tuple(logits_t.shape)} != legal_masks shape {tuple(mask_t.shape)}"
        )
    has_any = mask_t.any(dim=-1, keepdim=True)
    eff_mask = torch.where(has_any, mask_t, torch.ones_like(mask_t))
    masked = logits_t.masked_fill(~eff_mask, -float("inf"))
    return masked.argmax(dim=-1).numpy().astype(np.int64, copy=False)


def score_puzzle_predictions_exact(
    policy_logits: torch.Tensor | np.ndarray,
    bundle: CanonicalPuzzlePlies,
) -> dict[str, np.ndarray]:
    """Score full multi-ply and ply-1 puzzles with bit-exact parity to ``evaluate_puzzles_batched``."""
    pred_idx = _select_legal_argmax_indices(policy_logits, bundle.legal_masks)
    n_plies = bundle.num_plies
    n_puzzles = bundle.num_puzzles

    is_exact = pred_idx == bundle.expected_move_idx
    is_mate = bundle.checkmate_move_masks[np.arange(n_plies, dtype=np.int64), pred_idx]
    ply_correct = is_exact | is_mate

    solved_full = np.zeros(n_puzzles, dtype=bool)
    solved_first_move = np.zeros(n_puzzles, dtype=bool)
    offsets = bundle.puzzle_ply_offsets

    for i in range(n_puzzles):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        solved_first_move[i] = bool(ply_correct[start])
        solved = False
        for r in range(start, end):
            if is_mate[r]:
                solved = True
                break
            if not is_exact[r]:
                solved = False
                break
            if r == end - 1:
                solved = True
        solved_full[i] = solved

    return {
        "solved_full": solved_full,
        "solved_first_move": solved_first_move,
        "pred_move_idx": pred_idx,
        "ply_correct": ply_correct,
    }


def compute_dark_tactics_contingency(
    native_solved: np.ndarray | Sequence[bool],
    graft_solved: np.ndarray | Sequence[bool],
    *,
    donor_solved: np.ndarray | Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute full 2x2 Dark Tactics Recovery & Collateral Damage contingency with Wilson 95% CIs."""
    native = np.asarray(native_solved, dtype=bool).ravel()
    graft = np.asarray(graft_solved, dtype=bool).ravel()
    if native.shape != graft.shape:
        raise ValueError(f"native_solved shape {native.shape} != graft_solved shape {graft.shape}")
    n_total = int(native.size)
    n_native_pass = int(np.sum(native))
    n_native_fail = int(np.sum(~native))
    n_graft_pass = int(np.sum(graft))

    n_recovered = int(np.sum((~native) & graft))  # n01: native fail -> graft pass
    n_regressed = int(np.sum(native & (~graft)))  # n10: native pass -> graft fail
    n_both_pass = int(np.sum(native & graft))  # n11
    n_both_fail = int(np.sum((~native) & (~graft)))  # n00

    native_ci = wilson_proportion_ci(n_native_pass, n_total)
    graft_ci = wilson_proportion_ci(n_graft_pass, n_total)
    rec_ci = wilson_proportion_ci(n_recovered, n_native_fail)
    dmg_ci = wilson_proportion_ci(n_regressed, n_native_pass)
    net_gain_count = n_recovered - n_regressed
    net_delta_acc = float(net_gain_count / n_total) if n_total > 0 else None

    mc_net = _exact_mcnemar_test(n_recovered, n_regressed)
    rec_rate = rec_ci["rate"]
    dmg_rate = dmg_ci["rate"]
    rate_ratio = (
        _safe_ratio(float(rec_rate), float(dmg_rate))
        if (rec_rate is not None and dmg_rate is not None)
        else None
    )

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_native_pass": n_native_pass,
        "n_native_fail": n_native_fail,
        "n_graft_pass": n_graft_pass,
        "n_recovered": n_recovered,
        "n_regressed": n_regressed,
        "n_both_pass": n_both_pass,
        "n_both_fail": n_both_fail,
        "native_acc": native_ci,
        "graft_acc": graft_ci,
        "recovery": rec_ci,
        "collateral_damage": dmg_ci,
        "recovery_rate": rec_ci["rate"],
        "collateral_damage_rate": dmg_ci["rate"],
        "net_gain_count": net_gain_count,
        "net_delta_acc": net_delta_acc,
        "recovery_to_damage_count_ratio": _safe_ratio(float(n_recovered), float(n_regressed)),
        "recovery_to_damage_rate_ratio": rate_ratio,
        "mcnemar_net": {
            "n_recovered": mc_net["n_a_only"],
            "n_regressed": mc_net["n_b_only"],
            "n_discordant": mc_net["n_discordant"],
            "p_two_sided": mc_net["p_two_sided"],
            "p_one_sided": mc_net["p_one_sided"],
            "one_sided_alternative": "n_recovered > n_regressed",
        },
    }

    if donor_solved is not None:
        donor = np.asarray(donor_solved, dtype=bool).ravel()
        if donor.shape != native.shape:
            raise ValueError(
                f"donor_solved shape {donor.shape} != native_solved shape {native.shape}"
            )
        donor_only_fail = (~native) & donor
        neither_fail = (~native) & (~donor)
        both_known = native & donor
        native_only = native & (~donor)

        out["donor_conditioned"] = {
            "donor_known_recovery": wilson_proportion_ci(
                int(np.sum(donor_only_fail & graft)), int(np.sum(donor_only_fail))
            ),
            "neither_solved_recovery": wilson_proportion_ci(
                int(np.sum(neither_fail & graft)), int(np.sum(neither_fail))
            ),
            "both_known_retention": wilson_proportion_ci(
                int(np.sum(both_known & graft)), int(np.sum(both_known))
            ),
            "native_only_retention": wilson_proportion_ci(
                int(np.sum(native_only & graft)), int(np.sum(native_only))
            ),
        }

    return out


def compare_conditions_on_subset(
    cond_a_solved: np.ndarray | Sequence[bool],
    cond_b_solved: np.ndarray | Sequence[bool],
    subset_mask: np.ndarray | Sequence[bool],
    *,
    direction: str = "a_greater_than_b",
) -> dict[str, Any]:
    """Exact paired McNemar comparison of Condition A vs Condition B on a boolean subset."""
    if direction not in ("a_greater_than_b", "b_greater_than_a"):
        raise ValueError(
            f"direction must be 'a_greater_than_b' or 'b_greater_than_a', got {direction!r}"
        )
    a_all = np.asarray(cond_a_solved, dtype=bool).ravel()
    b_all = np.asarray(cond_b_solved, dtype=bool).ravel()
    mask = np.asarray(subset_mask, dtype=bool).ravel()
    if not (a_all.shape == b_all.shape == mask.shape):
        raise ValueError(
            f"Shape mismatch: cond_a={a_all.shape}, cond_b={b_all.shape}, subset_mask={mask.shape}"
        )

    a = a_all[mask]
    b = b_all[mask]
    n_sub = int(a.size)
    n_a_only = int(np.sum(a & (~b)))
    n_b_only = int(np.sum((~a) & b))
    n_both = int(np.sum(a & b))
    n_neither = int(np.sum((~a) & (~b)))

    rate_a = wilson_proportion_ci(int(np.sum(a)), n_sub)
    rate_b = wilson_proportion_ci(int(np.sum(b)), n_sub)
    diff = (
        float(rate_a["rate"] - rate_b["rate"])
        if (rate_a["rate"] is not None and rate_b["rate"] is not None)
        else None
    )

    if direction == "a_greater_than_b":
        mc = _exact_mcnemar_test(n_a_only, n_b_only)
    else:
        mc = _exact_mcnemar_test(n_b_only, n_a_only)

    return {
        "n_subset": n_sub,
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "n_both": n_both,
        "n_neither": n_neither,
        "rate_a": rate_a,
        "rate_b": rate_b,
        "rate_diff_a_minus_b": diff,
        "direction": direction,
        "n_discordant": mc["n_discordant"],
        "p_two_sided": mc["p_two_sided"],
        "p_one_sided": mc["p_one_sided"],
    }


def _run_grafted_puzzle_inference(
    recipient_model: nn.Module,
    bundle: CanonicalPuzzlePlies,
    grafted_states: np.ndarray,
    *,
    inject_at: int | str,
    total_loops: int | None,
    device: str | torch.device,
    batch_size: int,
    amp_dtype: str,
) -> dict[str, Any]:
    """Run ply-synchronous early-terminating grafted inference (exact parity, ~30% fewer FLOPs)."""
    n_puzzles = bundle.num_puzzles
    n_plies = bundle.num_plies
    offsets = bundle.puzzle_ply_offsets
    ply_counts = bundle.player_ply_counts

    solved_full = np.zeros(n_puzzles, dtype=bool)
    solved_first_move = np.zeros(n_puzzles, dtype=bool)
    pred_move_idx = np.full(n_plies, -1, dtype=np.int64)
    ply_correct = np.zeros(n_plies, dtype=bool)
    ply1_logits: np.ndarray | None = None
    plies_evaluated = 0

    active = np.arange(n_puzzles, dtype=np.int64)
    step = 0
    while active.size > 0:
        rows = offsets[active] + step
        out = forward_from_graft(
            recipient_model,
            bundle.board_planes[rows],
            grafted_states[rows],
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        logits = out["policy_logits"]
        if step == 0:
            ply1_logits = logits.detach().to(device="cpu", dtype=torch.float32).numpy()

        step_preds = _select_legal_argmax_indices(logits, bundle.legal_masks[rows])
        step_exact = step_preds == bundle.expected_move_idx[rows]
        step_mate = bundle.checkmate_move_masks[rows, step_preds]
        step_ok = step_exact | step_mate

        pred_move_idx[rows] = step_preds
        ply_correct[rows] = step_ok
        plies_evaluated += int(rows.size)

        if step == 0:
            solved_first_move[active] = step_ok

        next_active_list: list[int] = []
        for idx_pos, puz_idx in enumerate(active):
            puz_i = int(puz_idx)
            if step_mate[idx_pos]:
                solved_full[puz_i] = True
            elif step_exact[idx_pos]:
                if step + 1 >= int(ply_counts[puz_i]):
                    solved_full[puz_i] = True
                else:
                    next_active_list.append(puz_i)
            # Else: wrong non-mating move -> immediate FAIL

        active = np.asarray(next_active_list, dtype=np.int64)
        step += 1

    return {
        "solved_full": solved_full,
        "solved_first_move": solved_first_move,
        "pred_move_idx": pred_move_idx,
        "ply_correct": ply_correct,
        "ply1_policy_logits": ply1_logits,
        "plies_evaluated": plies_evaluated,
    }


def _canon_idx_to_real_uci(move_idx: int, is_black: bool) -> str | None:
    if move_idx < 0:
        return None
    uci = IDX_TO_MOVE[int(move_idx)]
    return flip_move_uci(uci) if is_black else uci


def _canon_mask_to_real_squares_alg(square_mask_row: np.ndarray, is_black: bool) -> list[str]:
    canon_sqs = np.flatnonzero(square_mask_row)
    real_sqs = [_flip_square_vertical(int(sq)) if is_black else int(sq) for sq in canon_sqs]
    return [chess.square_name(sq) for sq in sorted(real_sqs)]


def _build_dark_tactics_breakdowns(
    bundle: CanonicalPuzzlePlies,
    *,
    native_solved: np.ndarray,
    donor_solved: np.ndarray,
    cond_solved: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute rating-band, tactical-category, and ply-depth breakdowns (every partition sums to N)."""
    n_puzzles = bundle.num_puzzles
    ratings = np.array([rec.rating for rec in bundle.puzzles], dtype=np.int64)

    def _summarize_mask(mask: np.ndarray) -> dict[str, Any]:
        n_sub = int(np.sum(mask))
        nat_sub = native_solved[mask]
        don_sub = donor_solved[mask]
        entry: dict[str, Any] = {
            "total": n_sub,
            "native_solved": int(np.sum(nat_sub)),
            "native_acc": wilson_proportion_ci(int(np.sum(nat_sub)), n_sub)["rate"],
            "donor_solved": int(np.sum(don_sub)),
            "donor_acc": wilson_proportion_ci(int(np.sum(don_sub)), n_sub)["rate"],
            "conditions": {},
        }
        for cname in (
            "platos_key_all64",
            "platos_key_top8_unsupervised_pv",
            "haar_random_all64",
            "unrotated_identity_all64",
        ):
            if cname in cond_solved:
                ct = compute_dark_tactics_contingency(
                    nat_sub, cond_solved[cname][mask], donor_solved=don_sub
                )
                entry["conditions"][cname] = {
                    "graft_solved": ct["n_graft_pass"],
                    "graft_acc": ct["graft_acc"]["rate"],
                    "n_recovered": ct["n_recovered"],
                    "n_regressed": ct["n_regressed"],
                    "recovery_rate": ct["recovery_rate"],
                    "collateral_damage_rate": ct["collateral_damage_rate"],
                    "net_delta_acc": ct["net_delta_acc"],
                    "donor_known_recovery_rate": ct["donor_conditioned"]["donor_known_recovery"][
                        "rate"
                    ],
                }
        return entry

    by_rating: dict[str, Any] = {}
    placed = np.zeros(n_puzzles, dtype=bool)
    for lo, hi in DARK_TACTICS_RATING_BANDS:
        label = f"{lo}+" if hi >= 9999 else f"{lo}-{hi}"
        m = (ratings >= lo) & (ratings <= hi) & (~placed)
        placed |= m
        by_rating[label] = _summarize_mask(m)
    if np.any(~placed):
        by_rating["other"] = _summarize_mask(~placed)

    cat_arr = np.asarray(bundle.tactical_categories)
    by_category = {cat: _summarize_mask(cat_arr == cat) for cat in TACTICAL_CATEGORIES}

    ply_counts = bundle.player_ply_counts
    by_ply_depth = {
        "1_ply": _summarize_mask(ply_counts == 1),
        "2_ply": _summarize_mask(ply_counts == 2),
        "3_ply": _summarize_mask(ply_counts == 3),
        "4plus_ply": _summarize_mask(ply_counts >= 4),
    }

    return {
        "by_rating_band": by_rating,
        "by_tactical_category": by_category,
        "by_ply_depth": by_ply_depth,
    }


def _collect_recovered_examples(
    bundle: CanonicalPuzzlePlies,
    *,
    mode_key: str,
    native_solved: np.ndarray,
    donor_solved: np.ndarray,
    native_ply1_pred: np.ndarray,
    donor_ply1_pred: np.ndarray,
    cond_runs: dict[str, dict[str, Any]],
    top8_unsupervised_mask: np.ndarray | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """Collect concrete highest-rating dark-tactics recovery case studies."""
    if top_k <= 0:
        return []

    all64_run = cond_runs.get("platos_key_all64")
    top8_run = cond_runs.get("platos_key_top8_unsupervised_pv")
    haar_run = cond_runs.get("haar_random_all64")
    unrot_run = cond_runs.get("unrotated_identity_all64")

    all64_s = (
        all64_run[mode_key] if all64_run is not None else np.zeros(bundle.num_puzzles, dtype=bool)
    )
    top8_s = (
        top8_run[mode_key] if top8_run is not None else np.zeros(bundle.num_puzzles, dtype=bool)
    )

    recovered_mask = (~native_solved) & (all64_s | top8_s)
    cand_indices = np.flatnonzero(recovered_mask)
    if cand_indices.size == 0:
        return []

    # Prioritize puzzles recovered by BOTH all64 and top8, then donor-solved, then highest rating
    def _sort_key(idx: int) -> tuple[int, int, int, str]:
        both = int(bool(all64_s[idx]) and bool(top8_s[idx]))
        don = int(bool(donor_solved[idx]))
        rating = int(bundle.puzzles[idx].rating)
        return (-both, -don, -rating, bundle.puzzles[idx].puzzle_id)

    ranked = sorted((int(i) for i in cand_indices), key=_sort_key)[:top_k]
    offsets = bundle.puzzle_ply_offsets
    examples: list[dict[str, Any]] = []
    for idx in ranked:
        rec = bundle.puzzles[idx]
        ply1_row = int(offsets[idx])
        is_black = bool(bundle.ply_is_black[ply1_row])

        solved_by: dict[str, bool] = {
            "native_recipient": bool(native_solved[idx]),
            "native_donor": bool(donor_solved[idx]),
        }
        for cname in (
            "platos_key_all64",
            "platos_key_top8_unsupervised_pv",
            "haar_random_all64",
            "unrotated_identity_all64",
            "platos_key_bottom8",
            "platos_key_top8_oracle_pv",
            "ridge_all64",
        ):
            if cname in cond_runs:
                solved_by[cname] = bool(cond_runs[cname][mode_key][idx])

        ex: dict[str, Any] = {
            "puzzle_id": rec.puzzle_id,
            "rating": int(rec.rating),
            "category": bundle.tactical_categories[idx],
            "player_plies": int(bundle.player_ply_counts[idx]),
            "initial_fen": rec.fen,
            "ply1_fen": bundle.ply1_fens[idx],
            "moves": list(rec.moves),
            "expected_ply1_uci": rec.moves[1],
            "native_uci": _canon_idx_to_real_uci(int(native_ply1_pred[idx]), is_black),
            "donor_uci": _canon_idx_to_real_uci(int(donor_ply1_pred[idx]), is_black),
            "graft_all64_uci": (
                _canon_idx_to_real_uci(int(all64_run["pred_move_idx"][ply1_row]), is_black)
                if all64_run is not None
                else None
            ),
            "graft_top8_uci": (
                _canon_idx_to_real_uci(int(top8_run["pred_move_idx"][ply1_row]), is_black)
                if top8_run is not None
                else None
            ),
            "haar_rand_uci": (
                _canon_idx_to_real_uci(int(haar_run["pred_move_idx"][ply1_row]), is_black)
                if haar_run is not None
                else None
            ),
            "unrotated_uci": (
                _canon_idx_to_real_uci(int(unrot_run["pred_move_idx"][ply1_row]), is_black)
                if unrot_run is not None
                else None
            ),
            "solved_by": solved_by,
            "top8_squares_alg": (
                _canon_mask_to_real_squares_alg(top8_unsupervised_mask[ply1_row], is_black)
                if top8_unsupervised_mask is not None
                else None
            ),
        }
        examples.append(ex)
    return examples


def _build_mode_report(
    bundle: CanonicalPuzzlePlies,
    *,
    mode_key: str,
    native_scored: dict[str, np.ndarray],
    donor_scored: dict[str, np.ndarray],
    cond_runs: dict[str, dict[str, Any]],
    random_seed_runs: list[tuple[int, dict[str, Any]]],
    top8_unsupervised_mask: np.ndarray | None,
    self_graft_max_abs_diff: float | None,
    top_examples_k: int,
) -> dict[str, Any]:
    """Assemble complete contingency, Elo, statistical tests, breakdowns, and examples for one mode."""
    ratings = [rec.rating for rec in bundle.puzzles]
    native_solved = native_scored[mode_key]
    donor_solved = donor_scored[mode_key]
    n_total = bundle.num_puzzles
    ply1_rows = bundle.puzzle_ply_offsets[:-1]

    native_baselines = {
        "n_puzzles": n_total,
        "recipient_native": {
            **wilson_proportion_ci(int(np.sum(native_solved)), n_total),
            "estimated_puzzle_elo": estimate_puzzle_elo(ratings, native_solved.tolist()),
        },
        "donor_native": {
            **wilson_proportion_ci(int(np.sum(donor_solved)), n_total),
            "estimated_puzzle_elo": estimate_puzzle_elo(ratings, donor_solved.tolist()),
        },
        "n_recipient_fail_donor_pass": int(np.sum((~native_solved) & donor_solved)),
        "n_recipient_fail_donor_fail": int(
            np.sum((~native_solved) & (~donor_solved)),
        ),
        "n_recipient_pass_donor_pass": int(np.sum(native_solved & donor_solved)),
        "n_recipient_pass_donor_fail": int(np.sum(native_solved & (~donor_solved))),
    }

    conditions_report: dict[str, Any] = {}
    cond_solved_map: dict[str, np.ndarray] = {}

    for cname, run_data in cond_runs.items():
        solved_arr = run_data[mode_key]
        cond_solved_map[cname] = solved_arr
        ct = compute_dark_tactics_contingency(native_solved, solved_arr, donor_solved=donor_solved)
        ct["estimated_puzzle_elo"] = estimate_puzzle_elo(ratings, solved_arr.tolist())
        ct["plies_evaluated"] = int(run_data["plies_evaluated"])
        if cname in ("platos_key_top8_oracle_pv", "haar_random_top8_oracle_pv"):
            ct["diagnostic_label"] = "secondary_oracle_pv_diagnostic_not_primary"
        if cname == "self_graft_ceiling":
            ct["max_abs_diff_ply1_logits"] = self_graft_max_abs_diff
            ct["parity_verified"] = bool(
                self_graft_max_abs_diff is not None
                and self_graft_max_abs_diff < 5e-5
                and ct["n_recovered"] == 0
                and ct["n_regressed"] == 0
            )
        conditions_report[cname] = ct

    if random_seed_runs:
        per_seed_reports: list[dict[str, Any]] = []
        for s_val, s_run in random_seed_runs:
            s_solved = s_run[mode_key]
            s_ct = compute_dark_tactics_contingency(
                native_solved, s_solved, donor_solved=donor_solved
            )
            s_ct["seed"] = int(s_val)
            s_ct["estimated_puzzle_elo"] = estimate_puzzle_elo(ratings, s_solved.tolist())
            per_seed_reports.append(s_ct)

        def _seed_mean_std(extractor: Any) -> dict[str, float | None]:
            vals = [extractor(r) for r in per_seed_reports]
            if any(v is None for v in vals):
                return {"mean": None, "std": None}
            arr = np.asarray(vals, dtype=np.float64)
            return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=0))}

        conditions_report["platos_key_random8"] = {
            "seeds": [int(s) for s, _ in random_seed_runs],
            "graft_acc": _seed_mean_std(lambda r: r["graft_acc"]["rate"]),
            "recovery_rate": _seed_mean_std(lambda r: r["recovery_rate"]),
            "collateral_damage_rate": _seed_mean_std(lambda r: r["collateral_damage_rate"]),
            "net_delta_acc": _seed_mean_std(lambda r: r["net_delta_acc"]),
            "donor_known_recovery_rate": _seed_mean_std(
                lambda r: r["donor_conditioned"]["donor_known_recovery"]["rate"]
            ),
            "estimated_puzzle_elo": _seed_mean_std(lambda r: r["estimated_puzzle_elo"]["elo"]),
            "per_seed": per_seed_reports,
        }

    # Pre-registered paired statistical tests (ALL report p_two_sided, p_one_sided, p_two_sided_holm)
    native_fail_mask = ~native_solved
    native_pass_mask = native_solved
    stat_tests: dict[str, dict[str, Any]] = {}

    if "platos_key_all64" in cond_solved_map:
        all64_s = cond_solved_map["platos_key_all64"]
        stat_tests["all64_vs_native_net"] = {
            **conditions_report["platos_key_all64"]["mcnemar_net"],
            "comparison": "platos_key_all64 vs native_recipient (all puzzles, net gain)",
        }
        if "haar_random_all64" in cond_solved_map:
            stat_tests["all64_vs_haar_random_all64_on_native_fail"] = compare_conditions_on_subset(
                all64_s,
                cond_solved_map["haar_random_all64"],
                native_fail_mask,
                direction="a_greater_than_b",
            )
        if "unrotated_identity_all64" in cond_solved_map:
            stat_tests["all64_vs_unrotated_all64_on_native_fail"] = compare_conditions_on_subset(
                all64_s,
                cond_solved_map["unrotated_identity_all64"],
                native_fail_mask,
                direction="a_greater_than_b",
            )
        if "ridge_all64" in cond_solved_map:
            stat_tests["all64_vs_ridge_all64_on_native_fail"] = compare_conditions_on_subset(
                all64_s,
                cond_solved_map["ridge_all64"],
                native_fail_mask,
                direction="a_greater_than_b",
            )

    if "platos_key_top8_unsupervised_pv" in cond_solved_map:
        top8_s = cond_solved_map["platos_key_top8_unsupervised_pv"]
        stat_tests["top8_unsupervised_vs_native_net"] = {
            **conditions_report["platos_key_top8_unsupervised_pv"]["mcnemar_net"],
            "comparison": "platos_key_top8_unsupervised_pv vs native_recipient (all puzzles, net gain)",
        }
        if "haar_random_top8_unsupervised_pv" in cond_solved_map:
            stat_tests["top8_unsupervised_vs_haar_top8_on_native_fail"] = (
                compare_conditions_on_subset(
                    top8_s,
                    cond_solved_map["haar_random_top8_unsupervised_pv"],
                    native_fail_mask,
                    direction="a_greater_than_b",
                )
            )
        if "platos_key_bottom8" in cond_solved_map:
            stat_tests["top8_unsupervised_vs_bottom8_on_native_fail"] = (
                compare_conditions_on_subset(
                    top8_s,
                    cond_solved_map["platos_key_bottom8"],
                    native_fail_mask,
                    direction="a_greater_than_b",
                )
            )
        if "platos_key_all64" in cond_solved_map:
            # Collateral damage reduction: on native_pass, does top8 retain MORE than all64?
            stat_tests["top8_unsupervised_vs_all64_retention_on_native_pass"] = (
                compare_conditions_on_subset(
                    top8_s,
                    cond_solved_map["platos_key_all64"],
                    native_pass_mask,
                    direction="a_greater_than_b",
                )
            )
            stat_tests["top8_unsupervised_vs_all64_recovery_on_native_fail"] = (
                compare_conditions_on_subset(
                    top8_s,
                    cond_solved_map["platos_key_all64"],
                    native_fail_mask,
                    direction="a_greater_than_b",
                )
            )
        if random_seed_runs:
            per_seed_cmp: list[dict[str, Any]] = []
            rand_fail_matrix: list[np.ndarray] = []
            for s_val, s_run in random_seed_runs:
                s_solved = s_run[mode_key]
                cmp = compare_conditions_on_subset(
                    top8_s, s_solved, native_fail_mask, direction="a_greater_than_b"
                )
                cmp["seed"] = int(s_val)
                per_seed_cmp.append(cmp)
                rand_fail_matrix.append(s_solved[native_fail_mask].astype(np.float64))

            # Pre-registered seed-0 exact McNemar plus multi-seed summary & MWU
            seed0_cmp = dict(per_seed_cmp[0])
            seed0_cmp["per_seed_mcnemar"] = per_seed_cmp
            seed0_cmp["median_p_two_sided"] = float(
                np.median([c["p_two_sided"] for c in per_seed_cmp])
            )
            seed0_cmp["median_p_one_sided"] = float(
                np.median([c["p_one_sided"] for c in per_seed_cmp])
            )
            if int(np.sum(native_fail_mask)) > 0:
                mean_rand_on_fail = np.mean(np.stack(rand_fail_matrix, axis=0), axis=0)
                u_stat, mwu_p_one = mann_whitney_u(
                    top8_s[native_fail_mask].astype(np.float64),
                    mean_rand_on_fail,
                    alternative="greater",
                )
                _, mwu_p_two = mann_whitney_u(
                    top8_s[native_fail_mask].astype(np.float64),
                    mean_rand_on_fail,
                    alternative="two-sided",
                )
                seed0_cmp["multi_seed_mwu_on_native_fail"] = {
                    "u_stat": float(u_stat),
                    "p_two_sided": float(mwu_p_two),
                    "p_one_sided": float(mwu_p_one),
                }
            stat_tests["top8_unsupervised_vs_random8_on_native_fail"] = seed0_cmp

    if (
        "platos_key_top8_oracle_pv" in cond_solved_map
        and "haar_random_top8_oracle_pv" in cond_solved_map
    ):
        stat_tests["top8_oracle_vs_haar_oracle_on_native_fail"] = {
            **compare_conditions_on_subset(
                cond_solved_map["platos_key_top8_oracle_pv"],
                cond_solved_map["haar_random_top8_oracle_pv"],
                native_fail_mask,
                direction="a_greater_than_b",
            ),
            "diagnostic_label": "secondary_oracle_pv_diagnostic_not_primary",
        }

    # Holm-Bonferroni correction over all two-sided p-values in stat_tests
    raw_p_two = {name: float(entry["p_two_sided"]) for name, entry in stat_tests.items()}
    holm_p_two = holm_bonferroni_adjust(raw_p_two)
    for name, adj_p in holm_p_two.items():
        stat_tests[name]["p_two_sided_holm"] = adj_p

    breakdowns = _build_dark_tactics_breakdowns(
        bundle,
        native_solved=native_solved,
        donor_solved=donor_solved,
        cond_solved=cond_solved_map,
    )

    examples = _collect_recovered_examples(
        bundle,
        mode_key=mode_key,
        native_solved=native_solved,
        donor_solved=donor_solved,
        native_ply1_pred=native_scored["pred_move_idx"][ply1_rows],
        donor_ply1_pred=donor_scored["pred_move_idx"][ply1_rows],
        cond_runs=cond_runs,
        top8_unsupervised_mask=top8_unsupervised_mask,
        top_k=top_examples_k,
    )

    return {
        "native_baselines": native_baselines,
        "conditions": conditions_report,
        "statistical_comparisons": stat_tests,
        "breakdowns": breakdowns,
        "recovered_examples": examples,
    }


def evaluate_dark_tactics_recovery(
    recipient_model: nn.Module,
    bundle: CanonicalPuzzlePlies,
    donor_states: np.ndarray | torch.Tensor,
    recipient_states: np.ndarray | torch.Tensor,
    platos_key: PlatosKeyTransform,
    unsupervised_square_scores: np.ndarray | torch.Tensor,
    *,
    donor_native_outputs: dict[str, torch.Tensor],
    recipient_native_outputs: dict[str, torch.Tensor],
    inject_at: int | str,
    haar_random_key: PlatosKeyTransform | None = None,
    unrotated_key: PlatosKeyTransform | None = None,
    ridge_control: RidgeLinearTransform | None = None,
    k_squares: int = 8,
    random_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    include_oracle_pv_diagnostic: bool = True,
    include_bottom_k: bool = True,
    include_self_graft: bool = True,
    conditions_mode: str = "full",
    total_loops: int | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
    amp_dtype: str = "none",
    top_examples_k: int = 15,
    condition_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate INTERP #12 Dark Tactics Recovery via Plato's Key across full & localized conditions.

    Measures whether transplanting a donor model's hidden representation via a
    zero-gradient orthogonal/semi-orthogonal Procrustes map recovers tactical
    puzzles that the recipient fails natively, while symmetrically auditing
    collateral damage on native successes and testing against Haar-random,
    unrotated identity, Random-k, Bottom-k, Self-Graft ceiling, Oracle-PV
    (secondary diagnostic), and unconstrained Ridge controls.
    """
    if conditions_mode not in _VALID_DARK_TACTICS_MODES:
        raise ValueError(
            f"conditions_mode must be one of {sorted(_VALID_DARK_TACTICS_MODES)}, "
            f"got {conditions_mode!r}"
        )
    if conditions_mode == "full" and len(random_seeds) < 1:
        raise ValueError("random_seeds must contain at least one seed when conditions_mode='full'")

    d_states = _to_state_tensor(donor_states).numpy()
    r_states = _to_state_tensor(recipient_states).numpy()
    n_plies = bundle.num_plies
    if d_states.shape[0] != n_plies or r_states.shape[0] != n_plies:
        raise ValueError(
            f"State row count mismatch: bundle has {n_plies} plies, "
            f"donor={d_states.shape[0]}, recipient={r_states.shape[0]}"
        )
    num_squares = int(r_states.shape[1])

    scores_np = (
        unsupervised_square_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
        if isinstance(unsupervised_square_scores, torch.Tensor)
        else np.asarray(unsupervised_square_scores, dtype=np.float64)
    )
    if scores_np.shape != (n_plies, num_squares):
        raise ValueError(
            f"unsupervised_square_scores must have shape ({n_plies}, {num_squares}), "
            f"got {scores_np.shape}"
        )
    if not np.all(np.isfinite(scores_np)):
        raise ValueError("unsupervised_square_scores contains non-finite values")

    donor_scored = score_puzzle_predictions_exact(donor_native_outputs["policy_logits"], bundle)
    native_scored = score_puzzle_predictions_exact(
        recipient_native_outputs["policy_logits"], bundle
    )
    ply1_rows = bundle.puzzle_ply_offsets[:-1]
    native_ply1_logits = (
        recipient_native_outputs["policy_logits"][ply1_rows]
        .detach()
        .to(device="cpu", dtype=torch.float32)
        .numpy()
    )

    mapped_plato = np.asarray(platos_key.transform(d_states), dtype=np.float32)
    mapped_haar = (
        np.asarray(haar_random_key.transform(d_states), dtype=np.float32)
        if haar_random_key is not None
        else None
    )
    mapped_unrot = (
        np.asarray(unrotated_key.transform(d_states), dtype=np.float32)
        if unrotated_key is not None
        else None
    )
    mapped_ridge = (
        np.asarray(ridge_control.transform(d_states), dtype=np.float32)
        if ridge_control is not None
        else None
    )

    cache_root = Path(condition_cache_dir) if condition_cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    def _run_cond(
        cond_name: str, states_in: np.ndarray, *, save_ply1_logits: bool = False
    ) -> dict[str, Any]:
        cpath = (cache_root / f"{cond_name}.npz") if cache_root is not None else None
        if cpath is not None and cpath.is_file():
            with np.load(cpath) as zf:
                if (
                    int(zf["solved_full"].shape[0]) == bundle.num_puzzles
                    and int(zf["pred_move_idx"].shape[0]) == bundle.num_plies
                    and (not save_ply1_logits or "ply1_policy_logits" in zf)
                ):
                    loaded: dict[str, Any] = {
                        "solved_full": zf["solved_full"].astype(bool, copy=True),
                        "solved_first_move": zf["solved_first_move"].astype(bool, copy=True),
                        "pred_move_idx": zf["pred_move_idx"].astype(np.int64, copy=True),
                        "ply_correct": zf["ply_correct"].astype(bool, copy=True),
                        "plies_evaluated": int(zf["plies_evaluated"]),
                        "ply1_policy_logits": (
                            zf["ply1_policy_logits"].astype(np.float32, copy=True)
                            if "ply1_policy_logits" in zf
                            else None
                        ),
                    }
                    return loaded

        res = _run_grafted_puzzle_inference(
            recipient_model,
            bundle,
            states_in,
            inject_at=inject_at,
            total_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype=amp_dtype,
        )
        if cpath is not None:
            payload: dict[str, Any] = {
                "solved_full": res["solved_full"],
                "solved_first_move": res["solved_first_move"],
                "pred_move_idx": res["pred_move_idx"],
                "ply_correct": res["ply_correct"],
                "plies_evaluated": np.int64(res["plies_evaluated"]),
            }
            if save_ply1_logits and res["ply1_policy_logits"] is not None:
                payload["ply1_policy_logits"] = res["ply1_policy_logits"]
            np.savez(cpath, **payload)
            print(
                f"    [cond] {cond_name}: solved={int(np.sum(res['solved_full']))}/{bundle.num_puzzles} "
                f"(plies={res['plies_evaluated']})",
                flush=True,
            )
        return res

    cond_runs: dict[str, dict[str, Any]] = {}
    random_seed_runs: list[tuple[int, dict[str, Any]]] = []
    top8_unsupervised_mask: np.ndarray | None = None
    self_graft_max_abs_diff: float | None = None

    # 1. Full-board Plato's Key
    cond_runs["platos_key_all64"] = _run_cond("platos_key_all64", mapped_plato)

    # 5. Haar-random full-board
    if mapped_haar is not None:
        cond_runs["haar_random_all64"] = _run_cond("haar_random_all64", mapped_haar)

    # 7. Unrotated identity full-board
    if mapped_unrot is not None:
        cond_runs["unrotated_identity_all64"] = _run_cond("unrotated_identity_all64", mapped_unrot)

    # 10. Unconstrained Ridge full-board control
    if mapped_ridge is not None:
        cond_runs["ridge_all64"] = _run_cond("ridge_all64", mapped_ridge)

    # 8. Self-graft ceiling (bit-exact parity verification)
    if include_self_graft:
        self_run = _run_cond("self_graft_ceiling", r_states, save_ply1_logits=True)
        cond_runs["self_graft_ceiling"] = self_run
        self_graft_max_abs_diff = float(
            np.max(np.abs(self_run["ply1_policy_logits"] - native_ply1_logits))
        )

    if conditions_mode == "full":
        # 2. PRIMARY localized zero-oracle Top-k unsupervised PV surgery
        _, top8_unsupervised_mask = select_topk_squares(scores_np, k=k_squares, largest=True)
        cond_runs["platos_key_top8_unsupervised_pv"] = _run_cond(
            "platos_key_top8_unsupervised_pv",
            blend_square_states(r_states, mapped_plato, top8_unsupervised_mask),
        )

        # 6. Haar-random localized Top-k unsupervised PV control
        if mapped_haar is not None:
            cond_runs["haar_random_top8_unsupervised_pv"] = _run_cond(
                "haar_random_top8_unsupervised_pv",
                blend_square_states(r_states, mapped_haar, top8_unsupervised_mask),
            )

        # 3. Multi-seed Random-k localized control
        for s_val in random_seeds:
            r_mask = sample_random_square_masks(
                n_plies, k=k_squares, num_squares=num_squares, seed=int(s_val)
            )
            random_seed_runs.append(
                (
                    int(s_val),
                    _run_cond(
                        f"platos_key_random8_seed{int(s_val)}",
                        blend_square_states(r_states, mapped_plato, r_mask),
                    ),
                )
            )

        # 4. Bottom-k quiet squares control
        if include_bottom_k:
            _, bottom_mask = select_topk_squares(scores_np, k=k_squares, largest=False)
            cond_runs["platos_key_bottom8"] = _run_cond(
                "platos_key_bottom8",
                blend_square_states(r_states, mapped_plato, bottom_mask),
            )

        # 9. Secondary diagnostic: Oracle PV Top-k (paired with Haar-random Oracle PV)
        if include_oracle_pv_diagnostic:
            oracle_mask = build_oracle_pv_topk_masks(
                bundle.oracle_pv_square_masks, scores_np, k=k_squares
            )
            cond_runs["platos_key_top8_oracle_pv"] = _run_cond(
                "platos_key_top8_oracle_pv",
                blend_square_states(r_states, mapped_plato, oracle_mask),
            )
            if mapped_haar is not None:
                cond_runs["haar_random_top8_oracle_pv"] = _run_cond(
                    "haar_random_top8_oracle_pv",
                    blend_square_states(r_states, mapped_haar, oracle_mask),
                )

    looped = is_looped_model(recipient_model)
    resolved_loops = (
        (int(recipient_model.config.default_loops) if total_loops is None else int(total_loops))
        if looped
        else len(recipient_model.blocks)
    )

    transforms_meta: dict[str, Any] = {
        "platos_key": platos_key.to_dict(),
    }
    if haar_random_key is not None:
        transforms_meta["haar_random_key"] = haar_random_key.to_dict()
    if unrotated_key is not None:
        transforms_meta["unrotated_identity_key"] = unrotated_key.to_dict()
    if ridge_control is not None:
        transforms_meta["ridge_control"] = ridge_control.to_dict()

    return {
        "num_puzzles": bundle.num_puzzles,
        "num_canonical_plies": bundle.num_plies,
        "k_squares": int(k_squares),
        "conditions_mode": conditions_mode,
        "inject_at": format_tap_key(inject_at, looped=looped),
        "inject_index": parse_tap_index(inject_at),
        "recipient_is_looped": looped,
        "total_loops": resolved_loops,
        "d_donor": platos_key.d_donor,
        "d_recipient": platos_key.d_recipient,
        "is_cross_scale": platos_key.d_donor != platos_key.d_recipient,
        "self_graft_max_abs_diff": self_graft_max_abs_diff,
        "transforms": transforms_meta,
        "full_multi_ply": _build_mode_report(
            bundle,
            mode_key="solved_full",
            native_scored=native_scored,
            donor_scored=donor_scored,
            cond_runs=cond_runs,
            random_seed_runs=random_seed_runs,
            top8_unsupervised_mask=top8_unsupervised_mask,
            self_graft_max_abs_diff=self_graft_max_abs_diff,
            top_examples_k=top_examples_k,
        ),
        "first_move_ply1": _build_mode_report(
            bundle,
            mode_key="solved_first_move",
            native_scored=native_scored,
            donor_scored=donor_scored,
            cond_runs=cond_runs,
            random_seed_runs=random_seed_runs,
            top8_unsupervised_mask=top8_unsupervised_mask,
            self_graft_max_abs_diff=self_graft_max_abs_diff,
            top_examples_k=top_examples_k,
        ),
    }
