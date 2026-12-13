"""INTERP #49: TransLatent-Inspired Unified Platonic Coordinate Frame (O(M) GPA)
& Multi-Donor Pooled Grafting across 7 ChessFM Architectures.

Bridges TransLatent (arXiv:2612.09098, Dec 2026) to ChessFM v2 with pure,
deterministic float64 analysis on the strict zero-leakage 250-calibration /
300-evaluation disjoint live MCTS-256 FEN4 split (0 FEN4 overlap):

1. **Unified Platonic Coordinate Frame (O(M) Iterative GPA)**:
   - Fits M=5 orthogonal maps ``W_m in O(512)`` + scalar amplitudes to a single
     canonical frame ``Z*`` over 5 core 512-D architectures (``Dense-58M``,
     ``loop_50m_scaled``, ``Loop-Base``, ``Loop-PLN``, ``Loop-ARLoop``) instead
     of ``M(M-1) = 20`` pairwise maps, auditing ``ortho_err <= 1e-12`` on every
     orthogonal map.
2. **Zero-Refit Held-Out Attachment (Same-Dim & Cross-Scale)**:
   - Attaches held-out ``Loop-OuroHalt-S2`` (d=512, orthogonal ``512x512``) and
     ``Loop-1M-Scaled-PLN`` (d=128, rectangular semi-orthogonal ``128x512``) to
     the frozen canonical frame ``Z*`` with 1 map each (total 7 maps vs 42
     pairwise maps = 6.0x compression).
3. **Unified O(M) vs Pairwise O(M^2) vs 3-Seed Haar Alignment Audit**:
   - Compares held-out ``R^2`` and cosine across all 42 ordered pairs (20 core
     + 22 held-out), plus multi-donor centroid reconstruction ``R^2`` in ``Z*``.
4. **Multi-Donor Pooled Grafting on 300 SF-17.1-Annotated Positions**:
   - Target A (``Dense-58M L12``): Native vs Single-Donor vs 2/3/4-Donor Pooled
     vs 3-Seed Haar Pooled Null across ``alpha in {0.4, 0.6}``.
   - Target B (``loop_50m_scaled r=4 -> r=8``): Native vs Single-Donor vs
     3-Donor Pooled vs 3-Seed Haar Pooled Null across ``alpha in {0.4, 0.6}``.
5. **Universal Unified-Frame Probe (Zero-Shot Cross-Architecture Transfer)**:
   - Fits ONE linear probe in ``Z*`` on core-model calibration states only and
     evaluates zero-shot SF-17.1 value ``R^2`` / AUROC & sharpness AUROC on
     held-out ``Loop-OuroHalt-S2`` and ``Loop-1M-Scaled-PLN`` vs 3-seed Haar.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp27 import compute_auroc
from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
)
from chessfm.interp.interp32 import (
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
)
from chessfm.interp.interp33 import compute_paired_comparison
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    compute_orthogonality_error,
    compute_reconstruction_metrics,
    fit_platos_key,
)

CORE_ARCH_ORDER: tuple[str, ...] = (
    "dense_58m",
    "loop_50m_scaled",
    "loop_base",
    "loop_pln",
    "loop_arloop",
)

HELDOUT_ARCH_ORDER: tuple[str, ...] = (
    "loop_ouro_halt_s2",
    "loop_1m_scaled_pln",
)

ALL_ARCH_ORDER: tuple[str, ...] = CORE_ARCH_ORDER + HELDOUT_ARCH_ORDER

POOL_ALPHAS: tuple[float, ...] = (0.4, 0.6)
SIGNIFICANCE_ALPHA: float = 0.05

TARGET_A_DONOR_SETS: dict[str, tuple[str, ...]] = {
    "single_donor": ("loop_50m_scaled",),
    "pooled_2_donor": ("loop_50m_scaled", "loop_pln"),
    "pooled_3_donor": ("loop_50m_scaled", "loop_pln", "loop_base"),
    "pooled_4_donor": ("loop_50m_scaled", "loop_pln", "loop_base", "loop_arloop"),
}

TARGET_B_DONOR_SETS: dict[str, tuple[str, ...]] = {
    "single_donor": ("dense_58m",),
    "pooled_3_donor": ("dense_58m", "loop_pln", "loop_arloop"),
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _flatten_float64(states: np.ndarray, name: str) -> tuple[np.ndarray, tuple[int, ...]]:
    """Flatten ``(..., D)`` states to ``(N, D)`` contiguous float64 and return leading shape."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"{name} must have ndim >= 2, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    lead_shape = arr.shape[:-1]
    flat = np.ascontiguousarray(arr.reshape(-1, arr.shape[-1]), dtype=np.float64)
    return flat, lead_shape


def _sample_haar_semi_orthogonal(d_model: int, d_frame: int, seed: int) -> np.ndarray:
    """Sample a strictly orthogonal / semi-orthogonal Haar matrix of shape ``(d_model, d_frame)``."""
    rng = np.random.default_rng(int(seed))
    if d_model >= d_frame:
        g = rng.standard_normal((d_model, d_frame))
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        mat = q * signs[None, :]
    else:
        g = rng.standard_normal((d_frame, d_model))
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        mat = (q * signs[None, :]).T
    return np.ascontiguousarray(mat, dtype=np.float64)


def _solve_orthogonal_procrustes(x_src: np.ndarray, y_tgt: np.ndarray) -> np.ndarray:
    """Solve ``min_W ||x_src @ W - y_tgt||_F`` over orthogonal / semi-orthogonal ``W``."""
    cross = x_src.T @ y_tgt
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


def _safe_pearson_r(y_pred: np.ndarray, y_true: np.ndarray, eps: float = 1e-12) -> float:
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    yp_c = yp - np.mean(yp)
    yt_c = yt - np.mean(yt)
    denom = float(np.linalg.norm(yp_c) * np.linalg.norm(yt_c))
    if denom <= eps:
        return 0.0
    return float(np.dot(yp_c, yt_c) / denom)


# ---------------------------------------------------------------------------
# 1. Unified Platonic Coordinate Frame (O(M) Iterative GPA)
# ---------------------------------------------------------------------------


@dataclass
class UnifiedFrameAdapter:
    """Single-model orthogonal / semi-orthogonal encoder & decoder into the Unified Frame."""

    arch: str
    d_model: int
    d_frame: int
    is_core: bool
    mu: np.ndarray
    rms: float
    W: np.ndarray
    scale_to_frame: float
    decode_scale: float
    ortho_err: float
    fit_r2_to_frame: float
    fit_cosine_to_frame: float

    def encode(self, states: np.ndarray) -> np.ndarray:
        """Map native states ``(..., d_model)`` into canonical Unified Frame ``(..., d_frame)``."""
        flat, lead = _flatten_float64(states, f"{self.arch}.encode")
        if flat.shape[1] != self.d_model:
            raise ValueError(
                f"{self.arch} expected trailing dim {self.d_model}, got {flat.shape[1]}"
            )
        z = ((flat - self.mu[None, :]) / self.rms) @ self.W
        return z.reshape(*lead, self.d_frame)

    def decode(self, z_states: np.ndarray) -> np.ndarray:
        """Map Unified Frame states ``(..., d_frame)`` back to native space ``(..., d_model)``."""
        flat, lead = _flatten_float64(z_states, f"{self.arch}.decode")
        if flat.shape[1] != self.d_frame:
            raise ValueError(f"{self.arch} expected frame dim {self.d_frame}, got {flat.shape[1]}")
        x_hat = self.mu[None, :] + self.decode_scale * (flat @ self.W.T)
        return x_hat.reshape(*lead, self.d_model)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "d_model": int(self.d_model),
            "d_frame": int(self.d_frame),
            "is_core": bool(self.is_core),
            "rms": float(self.rms),
            "scale_to_frame": float(self.scale_to_frame),
            "decode_scale": float(self.decode_scale),
            "ortho_err": float(self.ortho_err),
            "ortho_verified": bool(self.ortho_err <= DEFAULT_ORTHO_TOL),
            "fit_r2_to_frame": float(self.fit_r2_to_frame),
            "fit_cosine_to_frame": float(self.fit_cosine_to_frame),
        }


@dataclass
class UnifiedPlatonicFrame:
    """Canonical Platonic coordinate frame ``Z*`` with ``O(M)`` orthogonal adapters."""

    d_frame: int
    n_calib_tokens: int
    core_archs: tuple[str, ...]
    z_star_calib: np.ndarray
    adapters: dict[str, UnifiedFrameAdapter]
    haar_adapters: dict[str, dict[int, UnifiedFrameAdapter]]
    gpa_iterations: int
    gpa_converged: bool
    gpa_history: list[dict[str, float]]
    max_ortho_err: float

    def _get_adapter(self, arch: str, haar_seed: int | None = None) -> UnifiedFrameAdapter:
        if haar_seed is None:
            if arch not in self.adapters:
                raise KeyError(f"Architecture {arch!r} not registered in UnifiedPlatonicFrame")
            return self.adapters[arch]
        if arch not in self.haar_adapters or int(haar_seed) not in self.haar_adapters[arch]:
            raise KeyError(f"Haar adapter missing for arch={arch!r}, seed={haar_seed}")
        return self.haar_adapters[arch][int(haar_seed)]

    def translate(
        self,
        donor: str,
        recipient: str,
        x_donor: np.ndarray,
        *,
        haar_seed: int | None = None,
    ) -> np.ndarray:
        """Translate ``donor -> Z* -> recipient`` using O(M) adapters."""
        z = self._get_adapter(donor, haar_seed=haar_seed).encode(x_donor)
        return self._get_adapter(recipient, haar_seed=haar_seed).decode(z)

    def pool_donors_in_frame(
        self,
        donors: Sequence[str],
        states_by_arch: Mapping[str, np.ndarray],
        *,
        weights: Sequence[float] | None = None,
        haar_seed: int | None = None,
    ) -> np.ndarray:
        """Compute weighted centroid of multiple donors inside the Unified Frame ``Z*``."""
        donor_list = list(donors)
        if not donor_list:
            raise ValueError("donors must be non-empty")
        if weights is None:
            w = np.full(len(donor_list), 1.0 / len(donor_list), dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (len(donor_list),) or np.sum(w) <= 0.0:
                raise ValueError("Invalid pooling weights")
            w = w / np.sum(w)

        acc: np.ndarray | None = None
        for idx, d_arch in enumerate(donor_list):
            z_d = self._get_adapter(d_arch, haar_seed=haar_seed).encode(states_by_arch[d_arch])
            if acc is None:
                acc = float(w[idx]) * z_d
            else:
                acc = acc + float(w[idx]) * z_d
        assert acc is not None
        return acc

    def pool_and_decode(
        self,
        donors: Sequence[str],
        recipient: str,
        states_by_arch: Mapping[str, np.ndarray],
        *,
        weights: Sequence[float] | None = None,
        haar_seed: int | None = None,
    ) -> np.ndarray:
        """Pool donors in ``Z*`` and decode into ``recipient`` native coordinate space."""
        z_pooled = self.pool_donors_in_frame(
            donors, states_by_arch, weights=weights, haar_seed=haar_seed
        )
        # Note: for Haar null, donors are mapped with Haar rotations while recipient
        # decode uses the recipient's true basis (or Haar basis); using the recipient's
        # true adapter for decode keeps recipient amplitude/orientation exact while
        # ensuring donor->recipient map W_donor_haar @ W_recip^T is Haar-distributed!
        return self.adapters[recipient].decode(z_pooled)


def _build_adapter_against_zstar(
    arch: str,
    x_calib_flat: np.ndarray,
    z_star_calib: np.ndarray,
    *,
    is_core: bool,
    w_matrix: np.ndarray,
    ortho_tol: float,
) -> UnifiedFrameAdapter:
    """Build a verified ``UnifiedFrameAdapter`` from a pre-computed orthogonal map ``W``."""
    ortho_err = float(compute_orthogonality_error(w_matrix))
    if ortho_err > float(ortho_tol):
        raise ValueError(f"Orthogonality error for {arch!r} is {ortho_err:.3e} > {ortho_tol:.1e}")

    mu = np.mean(x_calib_flat, axis=0)
    x_c = x_calib_flat - mu[None, :]
    rms = float(np.sqrt(np.mean(x_c * x_c)))
    if rms <= 1e-12:
        raise ValueError(f"Degenerate zero-variance calibration states for {arch!r}")
    x_tilde = x_c / rms

    z_proj = x_tilde @ w_matrix
    denom_z = float(np.sum(z_proj * z_proj))
    scale_to_frame = float(np.sum(z_proj * z_star_calib) / denom_z) if denom_z > 1e-12 else 1.0

    z_back = z_star_calib @ w_matrix.T
    denom_back = float(np.sum(z_back * z_back))
    decode_scale = float(np.sum(z_back * x_c) / denom_back) if denom_back > 1e-12 else rms

    fit_metrics = compute_reconstruction_metrics(z_proj * scale_to_frame, z_star_calib)

    return UnifiedFrameAdapter(
        arch=arch,
        d_model=int(x_calib_flat.shape[1]),
        d_frame=int(z_star_calib.shape[1]),
        is_core=bool(is_core),
        mu=mu,
        rms=rms,
        W=w_matrix,
        scale_to_frame=scale_to_frame,
        decode_scale=decode_scale,
        ortho_err=ortho_err,
        fit_r2_to_frame=float(fit_metrics["r2"]),
        fit_cosine_to_frame=float(fit_metrics["cosine"]),
    )


def fit_unified_platonic_frame_gpa(
    calib_states_by_arch: Mapping[str, np.ndarray],
    *,
    core_archs: Sequence[str] = CORE_ARCH_ORDER,
    max_iter: int = 25,
    tol: float = 1e-9,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> UnifiedPlatonicFrame:
    """Fit a single canonical Platonic coordinate frame ``Z*`` via iterative GPA.

    For ``M`` core architectures of dimension ``D`` (512):
      1. Center and unit-RMS normalize each architecture's calibration states
         ``X_tilde_m = (X_m - mu_m) / rms_m``.
      2. Initialize ``Z*`` to the first core architecture's normalized states.
      3. Alternate until ``||Z*_new - Z*||_F / ||Z*||_F < tol``:
         - ``W_m = argmin_{W in O(D)} ||X_tilde_m @ W - Z*||_F`` via SVD.
         - ``Z*_raw = (1 / M) * sum_m (X_tilde_m @ W_m)``.
         - ``Z* = Z*_raw / rms(Z*_raw)``.
      4. Audit ``||W_m^T W_m - I||_F <= ortho_tol`` on every map and build
         3-seed Haar random orthogonal control adapters.
    """
    archs = tuple(core_archs)
    if len(archs) < 2:
        raise ValueError(f"GPA requires at least 2 core architectures, got {len(archs)}")

    flats: dict[str, np.ndarray] = {}
    x_tildes: dict[str, np.ndarray] = {}
    n_tok: int | None = None
    d_frame: int | None = None

    for arch in archs:
        if arch not in calib_states_by_arch:
            raise KeyError(f"Missing calibration states for core architecture {arch!r}")
        flat, _ = _flatten_float64(calib_states_by_arch[arch], f"calib[{arch}]")
        if n_tok is None:
            n_tok, d_frame = flat.shape
        elif flat.shape != (n_tok, d_frame):
            raise ValueError(
                f"Core GPA requires matching (N, D) shapes: {arch!r} has {flat.shape}, "
                f"expected {(n_tok, d_frame)}"
            )
        flats[arch] = flat
        xc = flat - np.mean(flat, axis=0, keepdims=True)
        rms = float(np.sqrt(np.mean(xc * xc)))
        if rms <= 1e-12:
            raise ValueError(f"Zero-variance states for core arch {arch!r}")
        x_tildes[arch] = xc / rms

    assert n_tok is not None and d_frame is not None

    # Initialize Z* to the first core architecture
    z_star = x_tildes[archs[0]].copy()
    w_maps: dict[str, np.ndarray] = {arch: np.eye(d_frame, dtype=np.float64) for arch in archs}
    history: list[dict[str, float]] = []
    converged = False
    iters_done = 0

    for it in range(1, int(max_iter) + 1):
        iters_done = it
        aligned_sum = np.zeros_like(z_star)
        sq_dists: list[float] = []
        for arch in archs:
            w_m = _solve_orthogonal_procrustes(x_tildes[arch], z_star)
            w_maps[arch] = w_m
            proj = x_tildes[arch] @ w_m
            aligned_sum += proj
            diff = proj - z_star
            sq_dists.append(float(np.mean(diff * diff)))

        z_raw = aligned_sum / float(len(archs))
        z_rms = float(np.sqrt(np.mean(z_raw * z_raw)))
        if z_rms <= 1e-12:
            raise RuntimeError("GPA canonical frame collapsed to zero norm")
        z_next = z_raw / z_rms

        rel_change = float(np.linalg.norm(z_next - z_star) / max(np.linalg.norm(z_star), 1e-12))
        history.append(
            {
                "iter": float(it),
                "mean_mse_to_zstar": float(np.mean(sq_dists)),
                "z_raw_rms": z_rms,
                "rel_change": rel_change,
            }
        )
        z_star = z_next
        if rel_change < float(tol):
            converged = True
            break

    # Final exact orthogonal refit against converged Z*
    adapters: dict[str, UnifiedFrameAdapter] = {}
    haar_adapters: dict[str, dict[int, UnifiedFrameAdapter]] = {}
    max_ortho_err = 0.0

    for arch_idx, arch in enumerate(archs):
        w_final = _solve_orthogonal_procrustes(x_tildes[arch], z_star)
        adapter = _build_adapter_against_zstar(
            arch,
            flats[arch],
            z_star,
            is_core=True,
            w_matrix=w_final,
            ortho_tol=ortho_tol,
        )
        adapters[arch] = adapter
        max_ortho_err = max(max_ortho_err, adapter.ortho_err)

        haar_adapters[arch] = {}
        for s in haar_seeds:
            # Deterministic distinct seed per (arch, haar_seed)
            w_haar = _sample_haar_semi_orthogonal(d_frame, d_frame, int(s) * 1009 + arch_idx * 37)
            h_adapter = _build_adapter_against_zstar(
                arch,
                flats[arch],
                z_star,
                is_core=True,
                w_matrix=w_haar,
                ortho_tol=ortho_tol,
            )
            # Match true adapter's decode_scale so Haar control has realistic amplitude
            h_adapter.decode_scale = adapter.decode_scale
            haar_adapters[arch][int(s)] = h_adapter
            max_ortho_err = max(max_ortho_err, h_adapter.ortho_err)

    return UnifiedPlatonicFrame(
        d_frame=d_frame,
        n_calib_tokens=n_tok,
        core_archs=archs,
        z_star_calib=z_star,
        adapters=adapters,
        haar_adapters=haar_adapters,
        gpa_iterations=iters_done,
        gpa_converged=converged,
        gpa_history=history,
        max_ortho_err=max_ortho_err,
    )


# ---------------------------------------------------------------------------
# 2. Zero-Refit Held-Out Model Attachment (Same-Dim & Cross-Scale)
# ---------------------------------------------------------------------------


def attach_heldout_model_to_unified_frame(
    frame: UnifiedPlatonicFrame,
    arch: str,
    calib_states: np.ndarray,
    *,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> UnifiedFrameAdapter:
    """Attach a held-out architecture to the frozen Unified Frame ``Z*`` with 1 map.

    Supports both same-dimension (``512 -> 512``, square orthogonal) and
    cross-scale (``128 -> 512``, rectangular semi-orthogonal ``W W^T = I_128``)
    architectures without ever modifying ``frame.z_star_calib`` or core adapters.
    """
    if arch in frame.adapters:
        raise ValueError(f"Architecture {arch!r} is already registered in UnifiedPlatonicFrame")

    flat, _ = _flatten_float64(calib_states, f"heldout_calib[{arch}]")
    if flat.shape[0] != frame.n_calib_tokens:
        raise ValueError(
            f"Token count mismatch for {arch!r}: got {flat.shape[0]}, "
            f"expected {frame.n_calib_tokens}"
        )

    xc = flat - np.mean(flat, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(xc * xc)))
    if rms <= 1e-12:
        raise ValueError(f"Zero-variance calibration states for held-out arch {arch!r}")
    x_tilde = xc / rms

    w_h = _solve_orthogonal_procrustes(x_tilde, frame.z_star_calib)
    adapter = _build_adapter_against_zstar(
        arch,
        flat,
        frame.z_star_calib,
        is_core=False,
        w_matrix=w_h,
        ortho_tol=ortho_tol,
    )
    frame.adapters[arch] = adapter
    frame.max_ortho_err = max(frame.max_ortho_err, adapter.ortho_err)

    arch_offset = len(frame.adapters) + 10
    frame.haar_adapters[arch] = {}
    for s in haar_seeds:
        w_haar = _sample_haar_semi_orthogonal(
            flat.shape[1], frame.d_frame, int(s) * 1009 + arch_offset * 37
        )
        h_adapter = _build_adapter_against_zstar(
            arch,
            flat,
            frame.z_star_calib,
            is_core=False,
            w_matrix=w_haar,
            ortho_tol=ortho_tol,
        )
        h_adapter.decode_scale = adapter.decode_scale
        frame.haar_adapters[arch][int(s)] = h_adapter
        frame.max_ortho_err = max(frame.max_ortho_err, h_adapter.ortho_err)

    return adapter


# ---------------------------------------------------------------------------
# 3. Unified O(M) vs Pairwise O(M^2) vs 3-Seed Haar Alignment Audit
# ---------------------------------------------------------------------------


def evaluate_unified_vs_pairwise_alignment(
    frame: UnifiedPlatonicFrame,
    calib_states_by_arch: Mapping[str, np.ndarray],
    eval_states_by_arch: Mapping[str, np.ndarray],
    *,
    all_archs: Sequence[str] | None = None,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
    ortho_tol: float = DEFAULT_ORTHO_TOL,
) -> dict[str, Any]:
    """Compare Unified Frame ``O(M)`` vs Pairwise Procrustes ``O(M^2)`` vs Haar on held-out eval."""
    archs = tuple(all_archs) if all_archs is not None else tuple(frame.adapters.keys())
    core_set = set(frame.core_archs)

    pairs: dict[str, dict[str, Any]] = {}
    buckets: dict[str, list[dict[str, float]]] = {
        "all": [],
        "core_to_core": [],
        "heldout_involved": [],
        "core_to_heldout": [],
        "heldout_to_core": [],
        "heldout_to_heldout": [],
    }

    # Pre-encode all eval states into Z* once per architecture (O(M) work instead of O(M^2))
    z_eval_by_arch: dict[str, np.ndarray] = {
        a: frame.adapters[a].encode(eval_states_by_arch[a]) for a in archs
    }
    z_eval_haar_by_arch: dict[str, dict[int, np.ndarray]] = {
        a: {
            int(s): frame.haar_adapters[a][int(s)].encode(eval_states_by_arch[a])
            for s in haar_seeds
        }
        for a in archs
    }

    max_composed_ortho_err = 0.0
    for donor in archs:
        for recip in archs:
            if donor == recip:
                continue
            pair_key = f"{donor}__to__{recip}"

            # Direct pairwise Procrustes (strictly orthogonal)
            pk = fit_platos_key(calib_states_by_arch[donor], calib_states_by_arch[recip])
            pw_ortho = float(pk.orthogonality_error)
            if pw_ortho > float(ortho_tol):
                raise ValueError(
                    f"Pairwise Procrustes ortho_err={pw_ortho:.3e} > {ortho_tol:.1e} for {pair_key}"
                )
            pw_m = compute_reconstruction_metrics(
                pk.transform(eval_states_by_arch[donor]), eval_states_by_arch[recip]
            )
            pw_r2 = float(pw_m["r2"])
            pw_cos = float(pw_m["cosine"])

            # Unified Frame O(M) translation (reuses pre-encoded Z*)
            x_hat_uni = frame.adapters[recip].decode(z_eval_by_arch[donor])
            uni_m = compute_reconstruction_metrics(x_hat_uni, eval_states_by_arch[recip])
            uni_r2 = float(uni_m["r2"])
            uni_cos = float(uni_m["cosine"])

            # 3-Seed Haar Random Orthogonal Null (W_donor_haar @ W_recip^T is Haar-distributed)
            u_haar_r2s: list[float] = []
            u_haar_coss: list[float] = []
            for s in haar_seeds:
                x_h = frame.adapters[recip].decode(z_eval_haar_by_arch[donor][int(s)])
                hm = compute_reconstruction_metrics(x_h, eval_states_by_arch[recip])
                u_haar_r2s.append(float(hm["r2"]))
                u_haar_coss.append(float(hm["cosine"]))
            haar_r2 = float(np.mean(u_haar_r2s))
            haar_cos = float(np.mean(u_haar_coss))

            # Check orthogonality of composed map W_donor @ W_recip^T when square
            w_d = frame.adapters[donor].W
            w_r = frame.adapters[recip].W
            w_comp = w_d @ w_r.T
            comp_ortho = (
                float(compute_orthogonality_error(w_comp))
                if w_d.shape == (frame.d_frame, frame.d_frame)
                and w_r.shape == (frame.d_frame, frame.d_frame)
                else max(frame.adapters[donor].ortho_err, frame.adapters[recip].ortho_err)
            )
            max_composed_ortho_err = max(max_composed_ortho_err, comp_ortho)

            retention = float(uni_r2 / pw_r2) if abs(pw_r2) > 1e-12 else 0.0
            row = {
                "donor": donor,
                "recipient": recip,
                "donor_is_core": donor in core_set,
                "recipient_is_core": recip in core_set,
                "unified_r2": uni_r2,
                "unified_cosine": uni_cos,
                "pairwise_r2": pw_r2,
                "pairwise_cosine": pw_cos,
                "haar_r2": haar_r2,
                "haar_cosine": haar_cos,
                "unified_haar_r2": float(np.mean(u_haar_r2s)),
                "unified_haar_cosine": float(np.mean(u_haar_coss)),
                "delta_r2_unified_minus_pairwise": uni_r2 - pw_r2,
                "delta_cos_unified_minus_pairwise": uni_cos - pw_cos,
                "r2_retention_ratio": retention,
                "delta_r2_unified_vs_haar": uni_r2 - haar_r2,
                "composed_ortho_err": comp_ortho,
                "pairwise_ortho_err": pw_ortho,
            }
            pairs[pair_key] = row

            rec = {
                "unified_r2": uni_r2,
                "unified_cosine": uni_cos,
                "pairwise_r2": pw_r2,
                "pairwise_cosine": pw_cos,
                "haar_r2": haar_r2,
                "haar_cosine": haar_cos,
                "delta_r2": uni_r2 - pw_r2,
                "retention": retention,
            }
            buckets["all"].append(rec)
            if donor in core_set and recip in core_set:
                buckets["core_to_core"].append(rec)
            else:
                buckets["heldout_involved"].append(rec)
                if donor in core_set and recip not in core_set:
                    buckets["core_to_heldout"].append(rec)
                elif donor not in core_set and recip in core_set:
                    buckets["heldout_to_core"].append(rec)
                else:
                    buckets["heldout_to_heldout"].append(rec)

    def _agg(rows: list[dict[str, float]]) -> dict[str, Any]:
        if not rows:
            return {"n_pairs": 0}
        return {
            "n_pairs": len(rows),
            "unified_r2_mean": float(np.mean([r["unified_r2"] for r in rows])),
            "unified_r2_median": float(np.median([r["unified_r2"] for r in rows])),
            "unified_cosine_mean": float(np.mean([r["unified_cosine"] for r in rows])),
            "pairwise_r2_mean": float(np.mean([r["pairwise_r2"] for r in rows])),
            "pairwise_r2_median": float(np.median([r["pairwise_r2"] for r in rows])),
            "pairwise_cosine_mean": float(np.mean([r["pairwise_cosine"] for r in rows])),
            "haar_r2_mean": float(np.mean([r["haar_r2"] for r in rows])),
            "haar_cosine_mean": float(np.mean([r["haar_cosine"] for r in rows])),
            "delta_r2_mean": float(np.mean([r["delta_r2"] for r in rows])),
            "r2_retention_ratio_mean": float(np.mean([r["retention"] for r in rows])),
        }

    # Multi-donor centroid geometric reconstruction in Unified Frame
    multi_donor_geom: dict[str, dict[str, Any]] = {}
    for target_label, recipient, donor_sets in (
        ("target_a_dense_58m", "dense_58m", TARGET_A_DONOR_SETS),
        ("target_b_loop_50m_scaled", "loop_50m_scaled", TARGET_B_DONOR_SETS),
    ):
        if recipient not in eval_states_by_arch or recipient not in frame.adapters:
            continue
        tgt_eval = eval_states_by_arch[recipient]
        res_t: dict[str, Any] = {}
        for set_name, donors in donor_sets.items():
            if not all(d in eval_states_by_arch and d in frame.adapters for d in donors):
                continue
            x_hat = frame.pool_and_decode(donors, recipient, eval_states_by_arch)
            m = compute_reconstruction_metrics(x_hat, tgt_eval)
            h_r2s = []
            h_coss = []
            for s in haar_seeds:
                xh = frame.pool_and_decode(donors, recipient, eval_states_by_arch, haar_seed=int(s))
                hm = compute_reconstruction_metrics(xh, tgt_eval)
                h_r2s.append(float(hm["r2"]))
                h_coss.append(float(hm["cosine"]))
            res_t[set_name] = {
                "donors": list(donors),
                "n_donors": len(donors),
                "heldout_r2": float(m["r2"]),
                "heldout_cosine": float(m["cosine"]),
                "haar_heldout_r2_mean": float(np.mean(h_r2s)),
                "haar_heldout_cosine_mean": float(np.mean(h_coss)),
            }
        multi_donor_geom[target_label] = res_t

    m_total = len(archs)
    m_core = len(frame.core_archs)
    return {
        "n_archs_total": m_total,
        "n_archs_core": m_core,
        "n_archs_heldout": m_total - m_core,
        "n_maps_unified": m_total,
        "n_maps_pairwise": m_total * (m_total - 1),
        "map_compression_factor": float(m_total - 1),
        "max_adapter_ortho_err": float(frame.max_ortho_err),
        "max_composed_ortho_err": float(max_composed_ortho_err),
        "all_ortho_verified": bool(
            frame.max_ortho_err <= ortho_tol and max_composed_ortho_err <= ortho_tol
        ),
        "gpa_convergence": {
            "iterations": int(frame.gpa_iterations),
            "converged": bool(frame.gpa_converged),
            "final_mse_to_zstar": float(frame.gpa_history[-1]["mean_mse_to_zstar"]),
            "final_rel_change": float(frame.gpa_history[-1]["rel_change"]),
        },
        "adapters": {a: frame.adapters[a].to_metadata_dict() for a in archs},
        "aggregates": {k: _agg(v) for k, v in buckets.items()},
        "multi_donor_reconstruction": multi_donor_geom,
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# 4. Multi-Donor Pooled Grafting Evaluation (300 SF-17.1-Annotated Positions)
# ---------------------------------------------------------------------------


def _summarize_single_arm_metrics(
    arm: Mapping[str, Any],
    *,
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
) -> dict[str, Any]:
    cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
    n = int(cp.size)
    wdl_pred = np.asarray(arm["wdl_expected"], dtype=np.float64)
    hl_pred = np.asarray(arm["hl_expected"], dtype=np.float64)
    return {
        "policy": {
            "overall": _summarize_cp_losses(cp.tolist()),
            "by_phase": {
                ph: _summarize_cp_losses([float(cp[i]) for i in range(n) if phases[i] == ph])
                for ph in PHASES
            },
        },
        "value": {
            "wdl_value": _evaluate_value_head_metrics(
                wdl_pred, target_win_prob, sf_cp_mover, phases
            ),
            "hl_gauss_value": _evaluate_value_head_metrics(
                hl_pred, target_win_prob, sf_cp_mover, phases
            ),
        },
    }


def _evaluate_target_pooled_arms(
    *,
    target_name: str,
    native_arm: Mapping[str, Any],
    arms_by_alpha: Mapping[float, Mapping[str, Mapping[str, Any]]],
    haar_arms_by_alpha: Mapping[float, Mapping[int, Mapping[str, Any]]],
    donor_set_order: Sequence[str],
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    alphas: Sequence[float],
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, Any]:
    nat_cp = np.asarray(native_arm["top1_cp_loss"], dtype=np.float64)
    nat_moves = list(native_arm["top1_moves_uci"])
    nat_wdl_sq = (np.asarray(native_arm["wdl_expected"], dtype=np.float64) - target_win_prob) ** 2
    native_summary = _summarize_single_arm_metrics(
        native_arm, phases=phases, target_win_prob=target_win_prob, sf_cp_mover=sf_cp_mover
    )

    by_alpha: dict[str, Any] = {}
    best_overall_acpl = float("inf")
    best_overall_key: tuple[str, str] | None = None

    for a_idx, alpha in enumerate(alphas):
        a_key = f"alpha_{alpha:.1f}"
        a_arms = arms_by_alpha[float(alpha)]
        h_arms = haar_arms_by_alpha[float(alpha)]

        haar_cp_mat = np.stack(
            [np.asarray(h_arms[s]["top1_cp_loss"], dtype=np.float64) for s in sorted(h_arms)],
            axis=0,
        )
        haar_mean_cp = np.mean(haar_cp_mat, axis=0)
        haar_wdl_sq_mat = np.stack(
            [
                (np.asarray(h_arms[s]["wdl_expected"], dtype=np.float64) - target_win_prob) ** 2
                for s in sorted(h_arms)
            ],
            axis=0,
        )
        haar_mean_wdl_sq = np.mean(haar_wdl_sq_mat, axis=0)

        haar_per_seed = {
            str(s): _summarize_single_arm_metrics(
                h_arms[s], phases=phases, target_win_prob=target_win_prob, sf_cp_mover=sf_cp_mover
            )
            for s in sorted(h_arms)
        }
        haar_summary = {
            "acpl_mean": float(
                np.mean([v["policy"]["overall"]["acpl"] for v in haar_per_seed.values()])
            ),
            "blunder_150_pct_mean": float(
                np.mean(
                    [
                        100.0 * float(v["policy"]["overall"]["blunder_150_rate"])
                        for v in haar_per_seed.values()
                    ]
                )
            ),
            "wdl_brier_mean": float(
                np.mean(
                    [v["value"]["wdl_value"]["overall"]["brier"] for v in haar_per_seed.values()]
                )
            ),
            "hl_brier_mean": float(
                np.mean(
                    [
                        v["value"]["hl_gauss_value"]["overall"]["brier"]
                        for v in haar_per_seed.values()
                    ]
                )
            ),
            "per_seed": haar_per_seed,
        }

        single_arm = a_arms["single_donor"]
        single_cp = np.asarray(single_arm["top1_cp_loss"], dtype=np.float64)
        single_wdl_sq = (
            np.asarray(single_arm["wdl_expected"], dtype=np.float64) - target_win_prob
        ) ** 2

        cond_results: dict[str, Any] = {}
        for c_idx, cond_name in enumerate(donor_set_order):
            if cond_name not in a_arms:
                continue
            arm = a_arms[cond_name]
            base_m = _summarize_single_arm_metrics(
                arm, phases=phases, target_win_prob=target_win_prob, sf_cp_mover=sf_cp_mover
            )
            cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
            wdl_sq = (np.asarray(arm["wdl_expected"], dtype=np.float64) - target_win_prob) ** 2
            moves = list(arm["top1_moves_uci"])
            agree_nat = float(np.mean([m == nm for m, nm in zip(moves, nat_moves, strict=True)]))

            s_base = int(seed) + a_idx * 100 + c_idx * 10
            vs_nat = compute_paired_comparison(
                cp, nat_cp, n_boot=n_boot, n_perm=n_perm, seed=s_base + 1
            )
            vs_single = compute_paired_comparison(
                cp, single_cp, n_boot=n_boot, n_perm=n_perm, seed=s_base + 2
            )
            vs_haar = compute_paired_comparison(
                cp, haar_mean_cp, n_boot=n_boot, n_perm=n_perm, seed=s_base + 3
            )
            vs_nat_wdl = compute_paired_comparison(
                wdl_sq, nat_wdl_sq, n_boot=n_boot, n_perm=n_perm, seed=s_base + 4
            )
            vs_single_wdl = compute_paired_comparison(
                wdl_sq, single_wdl_sq, n_boot=n_boot, n_perm=n_perm, seed=s_base + 5
            )
            vs_haar_wdl = compute_paired_comparison(
                wdl_sq, haar_mean_wdl_sq, n_boot=n_boot, n_perm=n_perm, seed=s_base + 6
            )

            acpl_val = float(base_m["policy"]["overall"]["acpl"])
            if acpl_val < best_overall_acpl:
                best_overall_acpl = acpl_val
                best_overall_key = (a_key, cond_name)

            cond_results[cond_name] = {
                "acpl": acpl_val,
                "blunder_150_pct": 100.0 * float(base_m["policy"]["overall"]["blunder_150_rate"]),
                "wdl_brier": float(base_m["value"]["wdl_value"]["overall"]["brier"]),
                "hl_brier": float(base_m["value"]["hl_gauss_value"]["overall"]["brier"]),
                "move_agreement_with_native": agree_nat,
                "move_override_rate_vs_native": 1.0 - agree_nat,
                "paired_cp_vs_native": vs_nat,
                "paired_cp_vs_single_donor": vs_single,
                "paired_cp_vs_haar3": vs_haar,
                "paired_wdl_brier_vs_native": vs_nat_wdl,
                "paired_wdl_brier_vs_single_donor": vs_single_wdl,
                "paired_wdl_brier_vs_haar3": vs_haar_wdl,
                "policy": base_m["policy"],
                "value": base_m["value"],
            }

        by_alpha[a_key] = {
            "alpha": float(alpha),
            "haar3_pooled_null": haar_summary,
            "conditions": cond_results,
        }

    return {
        "target": target_name,
        "native": {
            "acpl": float(native_summary["policy"]["overall"]["acpl"]),
            "blunder_150_pct": 100.0
            * float(native_summary["policy"]["overall"]["blunder_150_rate"]),
            "wdl_brier": float(native_summary["value"]["wdl_value"]["overall"]["brier"]),
            "hl_brier": float(native_summary["value"]["hl_gauss_value"]["overall"]["brier"]),
            "policy": native_summary["policy"],
            "value": native_summary["value"],
        },
        "best_condition": {
            "alpha_key": best_overall_key[0] if best_overall_key else None,
            "condition": best_overall_key[1] if best_overall_key else None,
            "acpl": float(best_overall_acpl) if math.isfinite(best_overall_acpl) else None,
        },
        "by_alpha": by_alpha,
    }


def evaluate_multi_donor_pooled_grafting_300pos(
    *,
    target_a_arms_by_alpha: Mapping[float, Mapping[str, Mapping[str, Any]]],
    target_a_haar_by_alpha: Mapping[float, Mapping[int, Mapping[str, Any]]],
    target_b_arms_by_alpha: Mapping[float, Mapping[str, Mapping[str, Any]]],
    target_b_haar_by_alpha: Mapping[float, Mapping[int, Mapping[str, Any]]],
    native_dense_arm: Mapping[str, Any],
    native_loop50m_scaled_arm: Mapping[str, Any],
    phases: Sequence[str],
    target_win_prob: np.ndarray,
    sf_cp_mover: np.ndarray,
    alphas: Sequence[float] = POOL_ALPHAS,
    n_boot: int = 2000,
    n_perm: int = 4000,
    seed: int = 49,
) -> dict[str, Any]:
    """Evaluate multi-donor pooled grafting on Target A (Dense-58M) and Target B (loop_50m_scaled)."""
    target_a = _evaluate_target_pooled_arms(
        target_name="dense_58m_l12",
        native_arm=native_dense_arm,
        arms_by_alpha=target_a_arms_by_alpha,
        haar_arms_by_alpha=target_a_haar_by_alpha,
        donor_set_order=tuple(TARGET_A_DONOR_SETS.keys()),
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        alphas=alphas,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )
    target_b = _evaluate_target_pooled_arms(
        target_name="loop_50m_scaled_r4_to_r8",
        native_arm=native_loop50m_scaled_arm,
        arms_by_alpha=target_b_arms_by_alpha,
        haar_arms_by_alpha=target_b_haar_by_alpha,
        donor_set_order=tuple(TARGET_B_DONOR_SETS.keys()),
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        alphas=alphas,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed + 500,
    )
    return {
        "alphas": [float(a) for a in alphas],
        "target_a_dense_58m_l12": target_a,
        "target_b_loop_50m_scaled_r4_to_r8": target_b,
    }


# ---------------------------------------------------------------------------
# 5. Universal Unified-Frame Linear Probe (Zero-Shot Held-Out Transfer)
# ---------------------------------------------------------------------------


def _fit_ridge_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, float]:
    """Closed-form ridge regression ``y ~ x @ w + b`` in float64."""
    x_mean = np.mean(x_train, axis=0)
    y_mean = float(np.mean(y_train))
    xc = x_train - x_mean[None, :]
    yc = y_train - y_mean
    d = xc.shape[1]
    a = xc.T @ xc + float(lam) * np.eye(d, dtype=np.float64)
    b = xc.T @ yc
    w = np.linalg.solve(a, b)
    bias = y_mean - float(x_mean @ w)
    return w, bias


def _select_ridge_lambda_cv(
    x_by_arch: Mapping[str, np.ndarray],
    y_pos: np.ndarray,
    archs: Sequence[str],
    ridge_grid: Sequence[float],
    n_folds: int = 5,
) -> float:
    """Select ridge lambda via position-grouped k-fold CV on calibration data only."""
    n_pos = int(y_pos.size)
    best_lam = float(ridge_grid[0])
    best_mse = float("inf")
    for lam in ridge_grid:
        sq_errs: list[float] = []
        for fold in range(n_folds):
            val_mask = (np.arange(n_pos) % n_folds) == fold
            tr_mask = ~val_mask
            x_tr = np.concatenate([x_by_arch[a][tr_mask] for a in archs], axis=0)
            y_tr = np.concatenate([y_pos[tr_mask] for _ in archs], axis=0)
            w, b = _fit_ridge_regression(x_tr, y_tr, float(lam))
            for a in archs:
                pred = x_by_arch[a][val_mask] @ w + b
                sq_errs.append(float(np.mean((pred - y_pos[val_mask]) ** 2)))
        mse = float(np.mean(sq_errs))
        if mse < best_mse:
            best_mse = mse
            best_lam = float(lam)
    return best_lam


def _board_mean_pool(states: np.ndarray) -> np.ndarray:
    """Mean-pool ``(N, 64, D)`` board states to ``(N, D)`` (or pass through ``(N, D)``)."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim == 3:
        return np.mean(arr, axis=1)
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected 2D or 3D states for board pooling, got {arr.shape}")


def evaluate_universal_unified_probe(
    frame: UnifiedPlatonicFrame,
    calib_states_by_arch: Mapping[str, np.ndarray],
    eval_states_by_arch: Mapping[str, np.ndarray],
    *,
    calib_sf_cp_mover: np.ndarray,
    eval_sf_cp_mover: np.ndarray,
    calib_win_prob: np.ndarray,
    eval_win_prob: np.ndarray,
    ridge_grid: Sequence[float] = (1.0, 10.0, 100.0, 1000.0),
    sharp_threshold_cp: float = 100.0,
    haar_seeds: Sequence[int] = DEFAULT_HAAR_SEEDS,
) -> dict[str, Any]:
    """Fit ONE linear probe in ``Z*`` on core calibration states and test zero-shot transfer.

    Fits:
      1. **Value probe**: predicts Stockfish-17.1 mover win-probability ``[0, 1]``
         (evaluated by held-out ``R^2``, Pearson ``r``, RMSE, and positive-advantage
         AUROC ``sf_cp_mover >= 50`` vs ``<= -50``).
      2. **Tactical sharpness probe**: predicts ``|sf_cp_mover| / 400`` (evaluated by
         binary decisive/sharp position AUROC ``|sf_cp_mover| >= sharp_threshold_cp``).

    Zero-shot evaluated on all core architectures, held-out ``Loop-OuroHalt-S2`` (d=512),
    held-out ``Loop-1M-Scaled-PLN`` (d=128), and 3-seed Haar controls.
    """
    core_archs = list(frame.core_archs)
    all_archs = list(frame.adapters.keys())
    heldout_archs = [a for a in all_archs if a not in set(core_archs)]

    y_cal_val = np.asarray(calib_win_prob, dtype=np.float64)
    y_ev_val = np.asarray(eval_win_prob, dtype=np.float64)
    cp_cal = np.asarray(calib_sf_cp_mover, dtype=np.float64)
    cp_ev = np.asarray(eval_sf_cp_mover, dtype=np.float64)

    y_cal_sharp = np.abs(cp_cal) / 400.0
    sharp_ev_bin = (np.abs(cp_ev) >= float(sharp_threshold_cp)).astype(np.int64)
    adv_ev_bin = (cp_ev > 0.0).astype(np.int64)

    # Encode calibration states into Z* and board-mean-pool to (N_calib, D_frame)
    z_cal_by_arch: dict[str, np.ndarray] = {
        a: _board_mean_pool(frame.adapters[a].encode(calib_states_by_arch[a])) for a in core_archs
    }

    lam_val = _select_ridge_lambda_cv(z_cal_by_arch, y_cal_val, core_archs, ridge_grid)
    lam_sharp = _select_ridge_lambda_cv(z_cal_by_arch, y_cal_sharp, core_archs, ridge_grid)

    x_tr_all = np.concatenate([z_cal_by_arch[a] for a in core_archs], axis=0)
    y_tr_val_all = np.concatenate([y_cal_val for _ in core_archs], axis=0)
    y_tr_sharp_all = np.concatenate([y_cal_sharp for _ in core_archs], axis=0)

    w_val, b_val = _fit_ridge_regression(x_tr_all, y_tr_val_all, lam_val)
    w_sharp, b_sharp = _fit_ridge_regression(x_tr_all, y_tr_sharp_all, lam_sharp)

    def _eval_z_features(z_feat: np.ndarray) -> dict[str, float]:
        pred_val = z_feat @ w_val + b_val
        pred_sharp = z_feat @ w_sharp + b_sharp

        ss_res = float(np.sum((pred_val - y_ev_val) ** 2))
        ss_tot = float(np.sum((y_ev_val - np.mean(y_ev_val)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        rmse = float(np.sqrt(np.mean((pred_val - y_ev_val) ** 2)))
        pearson_r = _safe_pearson_r(pred_val, y_ev_val)

        adv_auroc = (
            float(compute_auroc(adv_ev_bin, pred_val))
            if 0 < int(np.sum(adv_ev_bin)) < adv_ev_bin.size
            else 0.5
        )
        sharp_auroc = (
            float(compute_auroc(sharp_ev_bin, pred_sharp))
            if 0 < int(np.sum(sharp_ev_bin)) < sharp_ev_bin.size
            else 0.5
        )
        return {
            "value_r2": float(r2),
            "value_pearson_r": float(pearson_r),
            "value_rmse": float(rmse),
            "advantage_auroc": float(adv_auroc),
            "sharpness_auroc": float(sharp_auroc),
        }

    per_arch: dict[str, Any] = {}
    for arch in all_archs:
        z_ev = _board_mean_pool(frame.adapters[arch].encode(eval_states_by_arch[arch]))
        uni_res = _eval_z_features(z_ev)

        haar_res_list: list[dict[str, float]] = []
        for s in haar_seeds:
            z_h = _board_mean_pool(
                frame.haar_adapters[arch][int(s)].encode(eval_states_by_arch[arch])
            )
            haar_res_list.append(_eval_z_features(z_h))

        haar_mean = {k: float(np.mean([hr[k] for hr in haar_res_list])) for k in uni_res}
        per_arch[arch] = {
            "is_core": arch in set(core_archs),
            "d_model": int(frame.adapters[arch].d_model),
            "unified_probe": uni_res,
            "haar3_null": haar_mean,
            "delta_vs_haar": {k: float(uni_res[k] - haar_mean[k]) for k in uni_res},
        }

    # Also evaluate pooled centroid of all 5 core models
    z_core_pool = _board_mean_pool(frame.pool_donors_in_frame(core_archs, eval_states_by_arch))
    core_pool_res = _eval_z_features(z_core_pool)

    return {
        "n_train_rows": int(x_tr_all.shape[0]),
        "n_eval_positions": int(y_ev_val.size),
        "core_train_archs": core_archs,
        "heldout_zero_shot_archs": heldout_archs,
        "selected_ridge_lambda_value": float(lam_val),
        "selected_ridge_lambda_sharpness": float(lam_sharp),
        "sharp_threshold_cp": float(sharp_threshold_cp),
        "eval_sharp_positive_rate": float(np.mean(sharp_ev_bin)),
        "eval_advantage_positive_rate": float(np.mean(adv_ev_bin)),
        "core_pooled_centroid_eval": core_pool_res,
        "per_arch": per_arch,
    }


# ---------------------------------------------------------------------------
# 6. Compact Zero-Path / Zero-NaN Summary Builder
# ---------------------------------------------------------------------------


def build_compact_interp49_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build a compact, sanitized JSON summary of INTERP #49 with 0 paths and 0 NaN/Inf."""
    align = report["unified_vs_pairwise_alignment"]
    graft = report["multi_donor_pooled_grafting"]
    probe = report["universal_unified_probe"]

    def _compact_target(t_dict: Mapping[str, Any]) -> dict[str, Any]:
        out_a: dict[str, Any] = {}
        for a_key, a_val in t_dict["by_alpha"].items():
            conds = {}
            for c_name, c_val in a_val["conditions"].items():
                conds[c_name] = {
                    "acpl": float(c_val["acpl"]),
                    "blunder_150_pct": float(c_val["blunder_150_pct"]),
                    "wdl_brier": float(c_val["wdl_brier"]),
                    "delta_acpl_vs_native": float(
                        c_val["paired_cp_vs_native"]["mean_diff_a_minus_b"]
                    ),
                    "perm_p_vs_native": float(c_val["paired_cp_vs_native"]["perm_p_two_sided"]),
                    "delta_acpl_vs_single": float(
                        c_val["paired_cp_vs_single_donor"]["mean_diff_a_minus_b"]
                    ),
                    "perm_p_vs_single": float(
                        c_val["paired_cp_vs_single_donor"]["perm_p_two_sided"]
                    ),
                    "delta_acpl_vs_haar3": float(
                        c_val["paired_cp_vs_haar3"]["mean_diff_a_minus_b"]
                    ),
                    "perm_p_vs_haar3": float(c_val["paired_cp_vs_haar3"]["perm_p_two_sided"]),
                }
            out_a[a_key] = {
                "alpha": float(a_val["alpha"]),
                "haar3_acpl_mean": float(a_val["haar3_pooled_null"]["acpl_mean"]),
                "haar3_blunder_150_pct_mean": float(
                    a_val["haar3_pooled_null"]["blunder_150_pct_mean"]
                ),
                "haar3_wdl_brier_mean": float(a_val["haar3_pooled_null"]["wdl_brier_mean"]),
                "conditions": conds,
            }
        return {
            "native_acpl": float(t_dict["native"]["acpl"]),
            "native_blunder_150_pct": float(t_dict["native"]["blunder_150_pct"]),
            "native_wdl_brier": float(t_dict["native"]["wdl_brier"]),
            "best_condition": dict(t_dict["best_condition"]),
            "by_alpha": out_a,
        }

    probe_compact = {
        arch: {
            "is_core": bool(v["is_core"]),
            "d_model": int(v["d_model"]),
            "value_r2": float(v["unified_probe"]["value_r2"]),
            "value_pearson_r": float(v["unified_probe"]["value_pearson_r"]),
            "advantage_auroc": float(v["unified_probe"]["advantage_auroc"]),
            "sharpness_auroc": float(v["unified_probe"]["sharpness_auroc"]),
            "haar_value_r2": float(v["haar3_null"]["value_r2"]),
            "haar_advantage_auroc": float(v["haar3_null"]["advantage_auroc"]),
            "haar_sharpness_auroc": float(v["haar3_null"]["sharpness_auroc"]),
        }
        for arch, v in probe["per_arch"].items()
    }

    summary: dict[str, Any] = {
        "schema_version": str(report.get("schema_version", "interp49_v1")),
        "repo_root": ".",
        "elapsed_seconds": float(report.get("elapsed_seconds", 0.0)),
        "zero_leakage_split": dict(report["zero_leakage_split"]),
        "unified_frame": {
            "n_archs_total": int(align["n_archs_total"]),
            "n_archs_core": int(align["n_archs_core"]),
            "n_archs_heldout": int(align["n_archs_heldout"]),
            "n_maps_unified": int(align["n_maps_unified"]),
            "n_maps_pairwise": int(align["n_maps_pairwise"]),
            "map_compression_factor": float(align["map_compression_factor"]),
            "max_adapter_ortho_err": float(align["max_adapter_ortho_err"]),
            "max_composed_ortho_err": float(align["max_composed_ortho_err"]),
            "all_ortho_verified": bool(align["all_ortho_verified"]),
            "gpa_convergence": dict(align["gpa_convergence"]),
            "aggregates": dict(align["aggregates"]),
            "multi_donor_reconstruction": dict(align["multi_donor_reconstruction"]),
        },
        "multi_donor_pooling": {
            "target_a_dense_58m_l12": _compact_target(graft["target_a_dense_58m_l12"]),
            "target_b_loop_50m_scaled_r4_to_r8": _compact_target(
                graft["target_b_loop_50m_scaled_r4_to_r8"]
            ),
        },
        "universal_probe": {
            "n_train_rows": int(probe["n_train_rows"]),
            "n_eval_positions": int(probe["n_eval_positions"]),
            "selected_ridge_lambda_value": float(probe["selected_ridge_lambda_value"]),
            "selected_ridge_lambda_sharpness": float(probe["selected_ridge_lambda_sharpness"]),
            "core_pooled_centroid_eval": dict(probe["core_pooled_centroid_eval"]),
            "per_arch": probe_compact,
        },
    }

    sanitized = sanitize_for_json(summary)
    verify_no_forbidden_paths(sanitized)
    verify_no_nan_inf(sanitized)
    return sanitized


__all__ = [
    "ALL_ARCH_ORDER",
    "CORE_ARCH_ORDER",
    "DEFAULT_HAAR_SEEDS",
    "DEFAULT_N_CALIB",
    "DEFAULT_ORTHO_TOL",
    "HELDOUT_ARCH_ORDER",
    "POOL_ALPHAS",
    "TARGET_A_DONOR_SETS",
    "TARGET_B_DONOR_SETS",
    "UnifiedFrameAdapter",
    "UnifiedPlatonicFrame",
    "attach_heldout_model_to_unified_frame",
    "build_compact_interp49_summary",
    "evaluate_multi_donor_pooled_grafting_300pos",
    "evaluate_unified_vs_pairwise_alignment",
    "evaluate_universal_unified_probe",
    "fit_unified_platonic_frame_gpa",
]
