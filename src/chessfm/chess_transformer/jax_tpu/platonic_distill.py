"""Procrustes-Aligned Loop-Trajectory Distillation ("Platonic Distillation") for JAX/TPU.

Implements closed-form semi-orthogonal Procrustes trajectory alignment and frozen
loop-trajectory distillation from a large looped teacher (e.g. ``LoopChess-50M``,
``d_t=512``) into a compact looped student (e.g. ``LoopChess-1M``, ``d_s=128``):

1. **Closed-form Semi-Orthogonal Procrustes Map** (:class:`PlatonicAlignmentMap`):
   Fits per-loop (or loop-shared) ``(R_r, alpha_r, mu_{s,r}, mu_{t,r})`` in float64 via
   thin SVD with zero gradient descent on the alignment map itself, preserving
   ``||R_r R_r^T - I_{d_s}||_F < 1e-12`` (for ``d_s <= d_t``).
2. **Disjoint Calibration & Atomic ``.npz`` Persistence**:
   Verifies strict ``0.00%`` canonical 34-byte ChessPos64 overlap against held-out
   validation shards and DeepMind 10K puzzles before calibrating, and saves/loads
   frozen maps as ``platonic_map.npz``.
3. **BF16-Safe JAX Trajectory Loss** (:func:`compute_platonic_distill_loss_jax`):
   Projects student loop trajectory ``h_S^(r)`` into the teacher's Platonic subspace
   with explicit ``jax.lax.stop_gradient`` on both teacher activations/logits and the
   frozen Procrustes map, computes teacher-RMS-normalized MSE masked strictly to
   ``r < active_loops`` (PLN-safe), plus optional temperature-scaled policy KL.

Zero ``torch`` imports occur anywhere in this module so it remains 100% safe to import
inside JAX/TPU processes.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _to_2d_float64(states: Any, name: str) -> np.ndarray:
    """Convert ``(N, D)`` or ``(B, S, D)`` activations into contiguous 2D float64 array."""
    if hasattr(states, "detach") and callable(states.detach):
        arr = np.asarray(states.detach().cpu().numpy(), dtype=np.float64)
    else:
        arr = np.asarray(states, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, D) or 3D (B, S, D), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float64)


def compute_semi_orthogonality_error(rotation: np.ndarray) -> float:
    """Return ``||R R^T - I_{d_s}||_F`` (when ``d_s <= d_t``) or ``||R^T R - I_{d_t}||_F``."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"rotation must be 2D, got shape {r.shape}")
    d_s, d_t = r.shape
    if d_s <= d_t:
        gram = r @ r.T
        eye = np.eye(d_s, dtype=np.float64)
    else:
        gram = r.T @ r
        eye = np.eye(d_t, dtype=np.float64)
    return float(np.linalg.norm(gram - eye, ord="fro"))


def fit_procrustes_single_loop(
    h_student: Any,
    h_teacher: Any,
    *,
    eps: float = 1e-12,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float, float, float]:
    """Fit closed-form semi-orthogonal Procrustes ``(R, alpha, mu_s, mu_t)`` in float64.

    Solves ``min_{R: semi-orth, alpha > 0} ||(X_s - mu_s) @ R * alpha + mu_t - X_t||_F^2``
    via thin SVD of the cross-covariance ``(X_s - mu_s)^T @ (X_t - mu_t)``.

    Returns:
        ``(rotation, scale, mu_student, mu_teacher, fit_r2, fit_cosine, ortho_error)``
        where ``rotation`` has shape ``(d_s, d_t)`` and satisfies
        ``||R R^T - I_{d_s}||_F < 1e-12`` for ``d_s <= d_t``.
    """
    x_s = _to_2d_float64(h_student, "h_student")
    x_t = _to_2d_float64(h_teacher, "h_teacher")
    if x_s.shape[0] != x_t.shape[0]:
        raise ValueError(
            f"Sample count mismatch: h_student has {x_s.shape[0]} rows vs h_teacher {x_t.shape[0]}"
        )

    mu_s = np.ascontiguousarray(x_s.mean(axis=0), dtype=np.float64)
    mu_t = np.ascontiguousarray(x_t.mean(axis=0), dtype=np.float64)
    x_sc = x_s - mu_s
    x_tc = x_t - mu_t

    cross_cov = x_sc.T @ x_tc  # (d_s, d_t)
    u, _s, vt = np.linalg.svd(cross_cov, full_matrices=False)
    rotation = np.ascontiguousarray(u @ vt, dtype=np.float64)

    projected = x_sc @ rotation  # (N, d_t)
    denom = float(np.sum(projected * projected))
    numer = float(np.sum(projected * x_tc))
    scale = 1.0 if denom <= eps else max(numer / denom, eps)

    x_pred = mu_t + scale * projected
    diff = x_pred - x_t
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum(x_tc * x_tc))
    fit_r2 = (1.0 - ss_res / ss_tot) if ss_tot > eps else (1.0 if ss_res <= eps else 0.0)

    dots = np.sum(x_pred * x_t, axis=-1)
    norms = np.linalg.norm(x_pred, axis=-1) * np.linalg.norm(x_t, axis=-1)
    valid = norms > eps
    fit_cosine = float(np.mean(dots[valid] / norms[valid])) if np.any(valid) else 0.0
    ortho_err = compute_semi_orthogonality_error(rotation)

    return rotation, float(scale), mu_s, mu_t, float(fit_r2), fit_cosine, ortho_err


@dataclass(frozen=True)
class PlatonicAlignmentMap:
    """Frozen multi-loop semi-orthogonal Procrustes map from student to teacher subspace.

    For loop index ``r in [0, R_align)``, maps student state ``h_S^(r)`` of shape
    ``(..., d_s)`` into teacher space ``(..., d_t)`` via:
    ``proj(h_S^(r)) = ((h_S^(r) - mu_student[r]) @ rotations[r]) * scales[r] + mu_teacher[r]``.
    """

    rotations: np.ndarray  # (R_align, d_s, d_t), float64
    scales: np.ndarray  # (R_align,), float64
    mu_student: np.ndarray  # (R_align, d_s), float64
    mu_teacher: np.ndarray  # (R_align, d_t), float64
    fit_r2: np.ndarray  # (R_align,), float64
    fit_cosine: np.ndarray  # (R_align,), float64
    orthogonality_errors: np.ndarray  # (R_align,), float64
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        rot = np.asarray(self.rotations, dtype=np.float64)
        sc = np.asarray(self.scales, dtype=np.float64)
        ms = np.asarray(self.mu_student, dtype=np.float64)
        mt = np.asarray(self.mu_teacher, dtype=np.float64)
        if rot.ndim != 3:
            raise ValueError(f"rotations must be 3D (R, d_s, d_t), got shape {rot.shape}")
        r_align, d_s, d_t = rot.shape
        if r_align < 1 or d_s < 1 or d_t < 1:
            raise ValueError(f"rotations dimensions must be positive, got {rot.shape}")
        if sc.shape != (r_align,):
            raise ValueError(f"scales shape {sc.shape} != ({r_align},)")
        if ms.shape != (r_align, d_s):
            raise ValueError(f"mu_student shape {ms.shape} != ({r_align}, {d_s})")
        if mt.shape != (r_align, d_t):
            raise ValueError(f"mu_teacher shape {mt.shape} != ({r_align}, {d_t})")
        for name, arr in (
            ("rotations", rot),
            ("scales", sc),
            ("mu_student", ms),
            ("mu_teacher", mt),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        if np.any(sc <= 0.0):
            raise ValueError("All scales must be strictly positive")

    @property
    def r_align(self) -> int:
        return int(self.rotations.shape[0])

    @property
    def d_student(self) -> int:
        return int(self.rotations.shape[1])

    @property
    def d_teacher(self) -> int:
        return int(self.rotations.shape[2])

    @property
    def max_orthogonality_error(self) -> float:
        return float(np.max(self.orthogonality_errors))

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize compact diagnostics suitable for JSON telemetry reports."""
        return {
            "r_align": self.r_align,
            "d_student": self.d_student,
            "d_teacher": self.d_teacher,
            "scales": [float(x) for x in self.scales],
            "fit_r2": [float(x) for x in self.fit_r2],
            "fit_cosine": [float(x) for x in self.fit_cosine],
            "orthogonality_errors": [float(x) for x in self.orthogonality_errors],
            "max_orthogonality_error": self.max_orthogonality_error,
            "metadata": dict(self.metadata),
        }


def _normalize_trajectory_sequence(traj: Any, name: str) -> list[np.ndarray]:
    if isinstance(traj, np.ndarray):
        if traj.ndim not in (3, 4):
            raise ValueError(
                f"{name} ndarray must be 3D (R, N, D) or 4D (R, B, S, D), got shape {traj.shape}"
            )
        return [traj[r] for r in range(traj.shape[0])]
    if isinstance(traj, Sequence):
        if len(traj) == 0:
            raise ValueError(f"{name} sequence must be non-empty")
        return list(traj)
    raise TypeError(f"{name} must be a 3D/4D ndarray or sequence of loop states, got {type(traj)}")


def fit_platonic_trajectory_map(
    student_trajectory: Any,
    teacher_trajectory: Any,
    *,
    shared_map: bool = False,
    metadata: Mapping[str, Any] | None = None,
    eps: float = 1e-12,
) -> PlatonicAlignmentMap:
    """Fit frozen semi-orthogonal Procrustes maps across loops ``r = 1..R_align``.

    Args:
        student_trajectory: ``(R_align, B, 64, d_s)`` array or sequence of ``R_align``
            student loop activation tensors.
        teacher_trajectory: ``(R_align, B, 64, d_t)`` array or sequence of ``R_align``
            teacher loop activation tensors.
        shared_map: If True, fits a single pooled semi-orthogonal Procrustes map across
            all ``R_align`` loops and broadcasts it across loops. If False (default), fits
            one exact map per loop ``r``.
        metadata: Optional JSON-serializable calibration metadata.
        eps: Numerical floor for degenerate denominators.
    """
    s_list = _normalize_trajectory_sequence(student_trajectory, "student_trajectory")
    t_list = _normalize_trajectory_sequence(teacher_trajectory, "teacher_trajectory")
    if len(s_list) != len(t_list):
        raise ValueError(
            f"Trajectory loop count mismatch: student has {len(s_list)} loops vs teacher {len(t_list)}"
        )
    r_align = len(s_list)
    meta = dict(metadata) if metadata is not None else {}
    meta["shared_map"] = bool(shared_map)

    if shared_map:
        s_all = np.concatenate([_to_2d_float64(s, f"student[{r}]") for r, s in enumerate(s_list)])
        t_all = np.concatenate([_to_2d_float64(t, f"teacher[{r}]") for r, t in enumerate(t_list)])
        rot, scale, mu_s, mu_t, r2, cos, ortho = fit_procrustes_single_loop(s_all, t_all, eps=eps)
        return PlatonicAlignmentMap(
            rotations=np.repeat(rot[None, :, :], r_align, axis=0),
            scales=np.full((r_align,), scale, dtype=np.float64),
            mu_student=np.repeat(mu_s[None, :], r_align, axis=0),
            mu_teacher=np.repeat(mu_t[None, :], r_align, axis=0),
            fit_r2=np.full((r_align,), r2, dtype=np.float64),
            fit_cosine=np.full((r_align,), cos, dtype=np.float64),
            orthogonality_errors=np.full((r_align,), ortho, dtype=np.float64),
            metadata=meta,
        )

    rotations: list[np.ndarray] = []
    scales: list[float] = []
    mu_students: list[np.ndarray] = []
    mu_teachers: list[np.ndarray] = []
    fit_r2s: list[float] = []
    fit_cosines: list[float] = []
    ortho_errors: list[float] = []

    for r in range(r_align):
        rot, scale, mu_s, mu_t, r2, cos, ortho = fit_procrustes_single_loop(
            s_list[r], t_list[r], eps=eps
        )
        rotations.append(rot)
        scales.append(scale)
        mu_students.append(mu_s)
        mu_teachers.append(mu_t)
        fit_r2s.append(r2)
        fit_cosines.append(cos)
        ortho_errors.append(ortho)

    return PlatonicAlignmentMap(
        rotations=np.ascontiguousarray(np.stack(rotations, axis=0), dtype=np.float64),
        scales=np.ascontiguousarray(np.asarray(scales, dtype=np.float64)),
        mu_student=np.ascontiguousarray(np.stack(mu_students, axis=0), dtype=np.float64),
        mu_teacher=np.ascontiguousarray(np.stack(mu_teachers, axis=0), dtype=np.float64),
        fit_r2=np.ascontiguousarray(np.asarray(fit_r2s, dtype=np.float64)),
        fit_cosine=np.ascontiguousarray(np.asarray(fit_cosines, dtype=np.float64)),
        orthogonality_errors=np.ascontiguousarray(np.asarray(ortho_errors, dtype=np.float64)),
        metadata=meta,
    )


def save_platonic_map(alignment_map: PlatonicAlignmentMap, path: str | Path) -> Path:
    """Persist a frozen :class:`PlatonicAlignmentMap` atomically as ``.npz``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{target}.tmp.npz")
    meta_json = json.dumps(alignment_map.metadata, sort_keys=True)
    np.savez(
        tmp_path,
        rotations=np.asarray(alignment_map.rotations, dtype=np.float64),
        scales=np.asarray(alignment_map.scales, dtype=np.float64),
        mu_student=np.asarray(alignment_map.mu_student, dtype=np.float64),
        mu_teacher=np.asarray(alignment_map.mu_teacher, dtype=np.float64),
        fit_r2=np.asarray(alignment_map.fit_r2, dtype=np.float64),
        fit_cosine=np.asarray(alignment_map.fit_cosine, dtype=np.float64),
        orthogonality_errors=np.asarray(alignment_map.orthogonality_errors, dtype=np.float64),
        metadata_json=np.asarray(meta_json),
    )
    os.replace(tmp_path, target)
    return target


def load_platonic_map(
    path: str | Path,
    *,
    max_ortho_tol: float = 1e-10,
) -> PlatonicAlignmentMap:
    """Load and validate a frozen :class:`PlatonicAlignmentMap` from ``.npz``."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Platonic alignment map not found: {src}")
    with np.load(src, allow_pickle=False) as data:
        required = ("rotations", "scales", "mu_student", "mu_teacher")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Invalid platonic_map.npz ({src}): missing keys {missing}")
        rotations = np.asarray(data["rotations"], dtype=np.float64)
        scales = np.asarray(data["scales"], dtype=np.float64)
        mu_student = np.asarray(data["mu_student"], dtype=np.float64)
        mu_teacher = np.asarray(data["mu_teacher"], dtype=np.float64)
        r_align = int(rotations.shape[0])
        fit_r2 = (
            np.asarray(data["fit_r2"], dtype=np.float64)
            if "fit_r2" in data
            else np.zeros((r_align,), dtype=np.float64)
        )
        fit_cosine = (
            np.asarray(data["fit_cosine"], dtype=np.float64)
            if "fit_cosine" in data
            else np.zeros((r_align,), dtype=np.float64)
        )
        # Always recompute exact orthogonality error on load to guard against corruption
        ortho_errors = np.asarray(
            [compute_semi_orthogonality_error(rotations[r]) for r in range(r_align)],
            dtype=np.float64,
        )
        if float(np.max(ortho_errors)) > max_ortho_tol:
            raise ValueError(
                f"Loaded Platonic map fails semi-orthogonality check: "
                f"max ||R R^T - I||_F = {float(np.max(ortho_errors)):.3e} > {max_ortho_tol:.1e}"
            )
        meta: dict[str, Any] = {}
        if "metadata_json" in data:
            raw_meta = str(data["metadata_json"].item())
            if raw_meta:
                meta = json.loads(raw_meta)

    return PlatonicAlignmentMap(
        rotations=rotations,
        scales=scales,
        mu_student=mu_student,
        mu_teacher=mu_teacher,
        fit_r2=fit_r2,
        fit_cosine=fit_cosine,
        orthogonality_errors=ortho_errors,
        metadata=meta,
    )


def project_student_trajectory_np(
    student_states: np.ndarray,
    alignment_map: PlatonicAlignmentMap,
) -> np.ndarray:
    """Project student loop states ``(R, B, 64, d_s)`` into teacher subspace in float64."""
    arr = np.asarray(student_states, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"student_states must be 4D (R, B, 64, d_s), got shape {arr.shape}")
    r_use = min(arr.shape[0], alignment_map.r_align)
    if arr.shape[-1] != alignment_map.d_student:
        raise ValueError(
            f"student_states trailing dim {arr.shape[-1]} != d_student {alignment_map.d_student}"
        )
    hs = arr[:r_use]
    mu_s = alignment_map.mu_student[:r_use, None, None, :]
    mu_t = alignment_map.mu_teacher[:r_use, None, None, :]
    rot = alignment_map.rotations[:r_use]
    scales = alignment_map.scales[:r_use, None, None, None]
    return np.einsum("rbsd,rdt->rbst", hs - mu_s, rot) * scales + mu_t


def platonic_map_to_jax_arrays(
    alignment_map: PlatonicAlignmentMap,
    jnp_mod: Any,
    *,
    dtype: Any = None,
) -> dict[str, Any]:
    """Convert frozen :class:`PlatonicAlignmentMap` leaves to FP32/custom-dtype JAX arrays."""
    target_dtype = jnp_mod.float32 if dtype is None else dtype
    return {
        "rotations": jnp_mod.asarray(alignment_map.rotations, dtype=target_dtype),
        "scales": jnp_mod.asarray(alignment_map.scales, dtype=target_dtype),
        "mu_student": jnp_mod.asarray(alignment_map.mu_student, dtype=target_dtype),
        "mu_teacher": jnp_mod.asarray(alignment_map.mu_teacher, dtype=target_dtype),
    }


def verify_disjoint_calibration_records(
    calib_records: np.ndarray,
    *,
    val_records: np.ndarray | None = None,
    exclude_keys: np.ndarray | None = None,
    exclude_puzzles_csv: str | Path | None = None,
) -> dict[str, int]:
    """Verify strict ``0%`` canonical 34-byte overlap between calibration and val/puzzles.

    Raises ``ValueError`` if any calibration position collides with ``val_records``,
    ``exclude_keys``, or ``exclude_puzzles_csv``.
    """
    from chessfm.chess_transformer.jax_tpu.train_jax import (
        load_puzzle_exclude_keys_from_csv,
        records_to_chesspos64_keys,
    )

    calib_keys = records_to_chesspos64_keys(calib_records)
    val_overlap = 0
    if val_records is not None and len(val_records) > 0:
        val_sorted = np.unique(records_to_chesspos64_keys(val_records))
        idx = np.searchsorted(val_sorted, calib_keys)
        idx_c = np.minimum(idx, len(val_sorted) - 1)
        val_overlap = int(np.sum((idx < len(val_sorted)) & (val_sorted[idx_c] == calib_keys)))

    puzzle_overlap = 0
    exc_parts: list[np.ndarray] = []
    if exclude_keys is not None and len(exclude_keys) > 0:
        exc_parts.append(np.sort(exclude_keys.ravel()))
    if exclude_puzzles_csv is not None and str(exclude_puzzles_csv).strip():
        exc_parts.append(load_puzzle_exclude_keys_from_csv(exclude_puzzles_csv))
    if exc_parts:
        exc_sorted = np.unique(np.concatenate(exc_parts) if len(exc_parts) > 1 else exc_parts[0])
        if len(exc_sorted) > 0:
            idx = np.searchsorted(exc_sorted, calib_keys)
            idx_c = np.minimum(idx, len(exc_sorted) - 1)
            puzzle_overlap = int(
                np.sum((idx < len(exc_sorted)) & (exc_sorted[idx_c] == calib_keys))
            )

    if val_overlap > 0 or puzzle_overlap > 0:
        raise ValueError(
            f"Calibration slice is NOT strictly disjoint: "
            f"val_overlap={val_overlap}, puzzle_overlap={puzzle_overlap}"
        )
    return {
        "n_calibration": int(len(calib_records)),
        "val_overlap": val_overlap,
        "puzzle_overlap": puzzle_overlap,
    }


def sample_disjoint_calibration_records(
    data_dir: str | Path,
    n_boards: int,
    *,
    val_dir: str | Path | None = None,
    val_shards: int = 1,
    exclude_puzzles_csv: str | Path | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, int]]:
    """Sample ``n_boards`` calibration records guaranteed disjoint from val & DeepMind puzzles."""
    if n_boards < 1:
        raise ValueError(f"n_boards must be >= 1, got {n_boards}")
    from chessfm.chess_transformer.jax_tpu.train_jax import (
        CHESSPOS64_DTYPE,
        LocalShardBatchIterator,
        records_to_chesspos64_keys,
    )

    iterator = LocalShardBatchIterator(
        data_dir=data_dir,
        seed=seed,
        val_shards=val_shards,
        val_dir=val_dir,
        ring_buffer_records=max(n_boards * 4, 4096),
        block_records=max(n_boards * 2, 2048),
        exclude_puzzles_csv=exclude_puzzles_csv,
    )
    # Build sorted validation key set so calibration records cannot overlap val even across shards
    val_keys_list: list[np.ndarray] = []
    for mm in iterator._val_mmaps:
        if len(mm) > 0:
            val_keys_list.append(records_to_chesspos64_keys(np.asarray(mm, dtype=CHESSPOS64_DTYPE)))
    val_sorted = (
        np.unique(np.concatenate(val_keys_list))
        if val_keys_list
        else np.empty(
            0, dtype=records_to_chesspos64_keys(np.empty(0, dtype=CHESSPOS64_DTYPE)).dtype
        )
    )

    collected: list[np.ndarray] = []
    seen_keys: set[bytes] = set()
    needed = n_boards
    max_draws = max(16, (n_boards // 256) + 8)
    for batch in iterator.iter_batches(
        batch_size=min(max(n_boards, 256), 4096), num_steps=max_draws
    ):
        keys = records_to_chesspos64_keys(batch)
        if len(val_sorted) > 0:
            idx = np.searchsorted(val_sorted, keys)
            idx_c = np.minimum(idx, len(val_sorted) - 1)
            in_val = (idx < len(val_sorted)) & (val_sorted[idx_c] == keys)
            keep_mask = ~in_val
        else:
            keep_mask = np.ones(len(batch), dtype=bool)
        for rec, key_val, keep in zip(batch, keys, keep_mask, strict=True):
            if not keep:
                continue
            kb = key_val.tobytes()
            if kb in seen_keys:
                continue
            seen_keys.add(kb)
            collected.append(rec)
            if len(collected) >= needed:
                break
        if len(collected) >= needed:
            break

    if len(collected) < needed:
        raise ValueError(
            f"Could only collect {len(collected)} disjoint calibration boards (requested {needed})"
        )
    calib_arr = np.ascontiguousarray(np.array(collected[:needed], dtype=CHESSPOS64_DTYPE))
    val_all = (
        np.concatenate([np.asarray(mm, dtype=CHESSPOS64_DTYPE) for mm in iterator._val_mmaps])
        if iterator._val_mmaps
        else None
    )
    audit = verify_disjoint_calibration_records(
        calib_arr,
        val_records=val_all,
        exclude_puzzles_csv=exclude_puzzles_csv,
    )
    audit["excluded_records_dropped"] = int(iterator.excluded_records_dropped)
    return calib_arr, audit


def compute_platonic_distill_loss_jax(
    student_states: Any,
    teacher_states: Any,
    platonic_arrays: Mapping[str, Any],
    *,
    jax: Any,
    jnp: Any,
    student_policy_logits: Any | None = None,
    teacher_policy_logits: Any | None = None,
    active_loops: Any | None = None,
    kl_temperature: float = 2.0,
    eps: float = 1e-6,
) -> tuple[Any, Any, dict[str, Any]]:
    """Compute BF16-safe Platonic loop-trajectory MSE + optional policy KL loss in FP32.

    Guarantees:
    - Exact zero gradient flow into ``teacher_states``, ``teacher_policy_logits``, and
      every array in ``platonic_arrays`` via explicit ``jax.lax.stop_gradient``.
    - Teacher-RMS-normalized per-loop MSE for scale stability across loop depth ``r``.
    - Exact masking when ``active_loops < R_align`` (zero loss contribution and zero
      gradient flow into inactive loops ``r >= active_loops``).

    Args:
        student_states: Student loop states of shape ``(R_s, B, 64, d_s)``.
        teacher_states: Frozen teacher loop states of shape ``(R_t, B, 64, d_t)``.
        platonic_arrays: Mapping with ``rotations`` ``(R_m, d_s, d_t)``, ``scales`` ``(R_m,)``,
            ``mu_student`` ``(R_m, d_s)``, ``mu_teacher`` ``(R_m, d_t)``.
        jax: JAX module.
        jnp: ``jax.numpy`` module.
        student_policy_logits: Optional student final policy logits ``(B, V)``.
        teacher_policy_logits: Optional teacher final policy logits ``(B, V)``.
        active_loops: Optional traced int32 scalar for PLN masking.
        kl_temperature: Temperature ``T > 0`` for optional policy KL distillation.
        eps: Numerical stability floor.

    Returns:
        ``(l_platonic, l_kl, metrics_dict)``.
    """
    if kl_temperature <= 0.0:
        raise ValueError(f"kl_temperature must be positive, got {kl_temperature}")

    r_align = min(
        int(student_states.shape[0]),
        int(teacher_states.shape[0]),
        int(platonic_arrays["rotations"].shape[0]),
    )
    if r_align < 1:
        raise ValueError(f"Aligned loop count must be >= 1, got {r_align}")

    hs = student_states[:r_align].astype(jnp.float32)  # (R, B, 64, d_s)
    ht = jax.lax.stop_gradient(teacher_states[:r_align].astype(jnp.float32))  # (R, B, 64, d_t)

    rot = jax.lax.stop_gradient(platonic_arrays["rotations"][:r_align].astype(jnp.float32))
    scales = jax.lax.stop_gradient(platonic_arrays["scales"][:r_align].astype(jnp.float32))[
        :, None, None, None
    ]
    mu_s = jax.lax.stop_gradient(platonic_arrays["mu_student"][:r_align].astype(jnp.float32))[
        :, None, None, :
    ]
    mu_t = jax.lax.stop_gradient(platonic_arrays["mu_teacher"][:r_align].astype(jnp.float32))[
        :, None, None, :
    ]

    proj_s = jnp.einsum("rbsd,rdt->rbst", hs - mu_s, rot) * scales + mu_t  # (R, B, 64, d_t)
    teacher_rms_sq = jax.lax.stop_gradient(jnp.mean(jnp.square(ht), axis=(1, 2, 3)) + float(eps))
    per_loop_mse = jnp.mean(jnp.square(proj_s - ht), axis=(1, 2, 3)) / teacher_rms_sq  # (R,)

    # Diagnostic cosine similarity between projected student and teacher states (detached)
    proj_det = jax.lax.stop_gradient(proj_s)
    dot = jnp.sum(proj_det * ht, axis=-1)
    denom = jnp.sqrt(
        jnp.maximum(jnp.sum(jnp.square(proj_det), axis=-1), float(eps))
        * jnp.maximum(jnp.sum(jnp.square(ht), axis=-1), float(eps))
    )
    per_loop_cos = jnp.mean(dot / denom, axis=(1, 2))  # (R,)

    if active_loops is not None:
        act = jnp.clip(jnp.asarray(active_loops, dtype=jnp.int32), 1, r_align)
        active_mask = jnp.arange(r_align, dtype=jnp.int32) < act
        active_mask_f = active_mask.astype(jnp.float32)
        denom_r = jnp.maximum(jnp.sum(active_mask_f), 1.0)
        l_platonic = jnp.sum(jnp.where(active_mask, per_loop_mse, 0.0)) / denom_r
        platonic_cos = jnp.sum(jnp.where(active_mask, per_loop_cos, 0.0)) / denom_r
    else:
        l_platonic = jnp.mean(per_loop_mse)
        platonic_cos = jnp.mean(per_loop_cos)

    if student_policy_logits is not None and teacher_policy_logits is not None:
        temp = float(kl_temperature)
        s_log_p = jax.nn.log_softmax(student_policy_logits.astype(jnp.float32) / temp, axis=-1)
        t_scaled = jax.lax.stop_gradient(teacher_policy_logits.astype(jnp.float32) / temp)
        t_log_p = jax.nn.log_softmax(t_scaled, axis=-1)
        t_p = jnp.exp(t_log_p)
        l_kl = jnp.mean(jnp.sum(t_p * (t_log_p - s_log_p), axis=-1)) * (temp * temp)
    else:
        l_kl = jnp.asarray(0.0, dtype=jnp.float32)

    metrics = {
        "platonic_loss": l_platonic,
        "platonic_kl_loss": l_kl,
        "platonic_cosine": platonic_cos,
    }
    return l_platonic, l_kl, metrics


def calibrate_platonic_map_jax(
    *,
    student_preset: str,
    student_ckpt: str | Path,
    teacher_preset: str,
    teacher_ckpt: str | Path,
    data_dir: str | Path,
    output_path: str | Path,
    val_dir: str | Path | None = None,
    val_shards: int = 1,
    exclude_puzzles_csv: str | Path | None = None,
    n_boards: int = 2048,
    batch_size: int = 256,
    r_align: int = 8,
    shared_map: bool = False,
    seed: int = 2026,
    student_regime: str | None = None,
    teacher_regime: str | None = None,
    bfloat16: bool = False,
) -> PlatonicAlignmentMap:
    """Calibrate & save a frozen ``platonic_map.npz`` using JAX/Flax checkpoints on TPU/CPU."""
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.jax_tpu.train_jax import (
        _require_jax_stack,
        build_flax_chess_transformer,
        load_safetensors_as_flax_tree,
        pack_records_for_device,
        unpack_chesspos64_jax,
    )

    jax, jnp, _, _ = _require_jax_stack()
    s_overrides = {"loop_regime": student_regime} if student_regime else {}
    t_overrides = {"loop_regime": teacher_regime} if teacher_regime else {}
    s_cfg = get_config(student_preset, **s_overrides)
    t_cfg = get_config(teacher_preset, **t_overrides)

    c_dtype = jnp.bfloat16 if bfloat16 else jnp.float32
    s_model = build_flax_chess_transformer(
        s_cfg, looped_mode=True, compute_dtype=c_dtype, use_remat=False, scan_loops=r_align
    )
    t_model = build_flax_chess_transformer(
        t_cfg, looped_mode=True, compute_dtype=c_dtype, use_remat=False, scan_loops=r_align
    )

    s_init_dtype = jnp.float32 if getattr(s_cfg, "fp32_embed_and_heads", False) else c_dtype
    t_init_dtype = jnp.float32 if getattr(t_cfg, "fp32_embed_and_heads", False) else c_dtype
    s_tmpl = s_model.init(
        jax.random.PRNGKey(0), jnp.zeros((1, 64, s_cfg.input_channels), dtype=s_init_dtype)
    )
    t_tmpl = t_model.init(
        jax.random.PRNGKey(0), jnp.zeros((1, 64, t_cfg.input_channels), dtype=t_init_dtype)
    )
    if hasattr(s_tmpl, "unfreeze"):
        s_tmpl = s_tmpl.unfreeze()
    if hasattr(t_tmpl, "unfreeze"):
        t_tmpl = t_tmpl.unfreeze()

    s_params = load_safetensors_as_flax_tree(student_ckpt, template_params=s_tmpl, as_jax=True)
    t_params = load_safetensors_as_flax_tree(teacher_ckpt, template_params=t_tmpl, as_jax=True)

    calib_records, audit = sample_disjoint_calibration_records(
        data_dir=data_dir,
        n_boards=n_boards,
        val_dir=val_dir,
        val_shards=val_shards,
        exclude_puzzles_csv=exclude_puzzles_csv,
        seed=seed,
    )

    @jax.jit
    def _extract_batch(
        sp: Any, tp: Any, batch: Mapping[str, Any]
    ) -> tuple[Any, Any]:  # pragma: no cover - requires real JAX runtime
        xs = unpack_chesspos64_jax(
            batch["board_nibbles"],
            batch["meta_flags"],
            batch["ep_square"],
            batch["rule50"],
            dtype=s_init_dtype,
        )
        xt = unpack_chesspos64_jax(
            batch["board_nibbles"],
            batch["meta_flags"],
            batch["ep_square"],
            batch["rule50"],
            dtype=t_init_dtype,
        )
        s_out = s_model.apply(sp, xs, return_all_loops=False, return_loop_states=True, train=False)
        t_out = t_model.apply(tp, xt, return_all_loops=False, return_loop_states=True, train=False)
        return (
            s_out["loop_states"].astype(jnp.float32),
            t_out["loop_states"].astype(jnp.float32),
        )

    s_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []
    for start in range(0, len(calib_records), batch_size):
        chunk = calib_records[start : start + batch_size]
        packed = pack_records_for_device(chunk)
        packed_jax = {k: jnp.asarray(v) for k, v in packed.items()}
        s_st, t_st = _extract_batch(s_params, t_params, packed_jax)
        s_chunks.append(np.asarray(jax.device_get(s_st), dtype=np.float64))
        t_chunks.append(np.asarray(jax.device_get(t_st), dtype=np.float64))

    s_traj = np.concatenate(s_chunks, axis=1)  # (R_align, N, 64, d_s)
    t_traj = np.concatenate(t_chunks, axis=1)  # (R_align, N, 64, d_t)

    alignment_map = fit_platonic_trajectory_map(
        s_traj,
        t_traj,
        shared_map=shared_map,
        metadata={
            "student_preset": student_preset,
            "teacher_preset": teacher_preset,
            "student_ckpt": str(student_ckpt),
            "teacher_ckpt": str(teacher_ckpt),
            "r_align": r_align,
            "seed": seed,
            **audit,
        },
    )
    save_platonic_map(alignment_map, output_path)
    return alignment_map


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate a frozen semi-orthogonal Procrustes Platonic Distillation map (.npz)"
    )
    parser.add_argument("--student-preset", default="loop_1m")
    parser.add_argument("--student-ckpt", required=True)
    parser.add_argument("--student-regime", default=None)
    parser.add_argument("--teacher-preset", default="loop_50m")
    parser.add_argument("--teacher-ckpt", required=True)
    parser.add_argument("--teacher-regime", default=None)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--val-shards", type=int, default=1)
    parser.add_argument("--exclude-puzzles-csv", default=None)
    parser.add_argument("--n-boards", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--r-align", type=int, default=8)
    parser.add_argument("--shared-map", action="store_true")
    parser.add_argument("--bfloat16", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", required=True, help="Output path for platonic_map.npz")
    parser.add_argument("--summary-json", default=None, help="Optional JSON diagnostics output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:  # pragma: no cover - CLI entry point
    args = parse_args(argv)
    alignment_map = calibrate_platonic_map_jax(
        student_preset=args.student_preset,
        student_ckpt=args.student_ckpt,
        teacher_preset=args.teacher_preset,
        teacher_ckpt=args.teacher_ckpt,
        data_dir=args.data_dir,
        output_path=args.output,
        val_dir=args.val_dir,
        val_shards=args.val_shards,
        exclude_puzzles_csv=args.exclude_puzzles_csv,
        n_boards=args.n_boards,
        batch_size=args.batch_size,
        r_align=args.r_align,
        shared_map=args.shared_map,
        seed=args.seed,
        student_regime=args.student_regime,
        teacher_regime=args.teacher_regime,
        bfloat16=args.bfloat16,
    )
    summary = alignment_map.to_summary_dict()
    if args.summary_json:
        out_json = Path(args.summary_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[platonic] Saved frozen map -> {args.output} "
        f"(R={alignment_map.r_align}, {alignment_map.d_student}->{alignment_map.d_teacher}, "
        f"max_ortho_err={alignment_map.max_orthogonality_error:.2e}, "
        f"mean_cos={float(np.mean(alignment_map.fit_cosine)):.4f})",
        flush=True,
    )
    return summary


if __name__ == "__main__":  # pragma: no cover
    main()
