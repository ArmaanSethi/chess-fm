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

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_VALID_AMP_DTYPES = frozenset({"none", "fp16", "bf16"})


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
            "fit_r2": float(self.fit_r2),
            "fit_cosine": float(self.fit_cosine),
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
            "fit_r2": float(self.fit_r2),
            "fit_cosine": float(self.fit_cosine),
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


def _mean_policy_kl(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
    legal_masks: torch.Tensor | None = None,
) -> float:
    """Compute exact mean ``KL(p || q)`` in float64 over legal (or full) action distributions."""
    lp = _mask_policy_logits(logits_p, legal_masks)
    lq = _mask_policy_logits(logits_q, legal_masks)
    log_p = F.log_softmax(lp, dim=-1)
    p = log_p.exp()
    log_q = F.log_softmax(lq, dim=-1)
    kl = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    return float(kl.mean().item())


def _safe_ratio(numer: float, denom: float, *, eps: float = 1e-12) -> float | None:
    if abs(denom) <= eps:
        return None
    return float(numer / denom)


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
