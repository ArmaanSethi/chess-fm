"""INTERP #15: Causal 2x2 Policy x Value Head Swap & Policy Temperature Intervention.

Tests the exact causal mechanism behind ``INTERP #14B``'s search-regime crossover
between ``LoopChess-50M-PLN (R=12)`` and ``Base LoopChess-50M (R=8)`` inside Gumbel
MCTS via two zero-gradient interventions:

1. **Part 15A — Exact 2x2 Policy x Value Causal Swap:**
   Independently crosses Policy Prior source (``Base R=8`` vs ``PLN R=12``) against
   Value + MLH evaluation source (``Base R=8`` vs ``PLN R=12``) at EVERY MCTS node
   (root and expanded interior nodes) via :class:`SwappedPolicyValueBackend`:
   - ``base_pol_base_val`` (``BB``) — pure Base control
   - ``base_pol_pln_val`` (``BP``) — Base Policy + PLN Value/MLH
   - ``pln_pol_base_val`` (``PB``) — PLN Policy + Base Value/MLH (zero-gradient hybrid)
   - ``pln_pol_pln_val`` (``PP``) — pure PLN control

   Decomposes matched position-level metrics orthogonally into
   ``policy_main_effect``, ``value_main_effect``, and ``policy_x_value_interaction``
   with the exact algebraic identity ``total_effect_pp_minus_bb == policy_main + value_main``,
   paired sign-flip permutation ``p_one``/``p_two`` (exact ``2^n_nonzero`` enumeration
   for ``n_nonzero <= 14``, deterministic MC otherwise), paired bootstrap 95% CIs,
   and Holm-Bonferroni family-wise error control.

2. **Part 15B — Zero-Gradient Policy Temperature Intervention:**
   Scales raw pre-softmax policy logits by ``1 / tau`` (``tau > 0``) via
   :class:`TemperatureScaledBackend` while holding WDL and MLH strictly invariant,
   testing whether scalar temperature sharpening reproduces ``PLN R=12``'s search
   advantage with zero training.

All cached neural evaluations are keyed by canonical 5-field FEN (:func:`canonical_fen5`)
to match ``encode_fen_mode0`` (whose plane 110 encodes ``halfmove_clock / 100``), and
store raw FP32 policy logits for lossless temperature scaling and bit-exact parity at
``tau == 1.0``.
"""

from __future__ import annotations

import contextlib
import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import chess
import numpy as np
import torch

from chessfm.engine.mcts import (
    VOCAB_SIZE,
    BatchInferenceBackend,
    _resolve_amp_dtype,
)
from chessfm.interp.circuit_breaker import paired_bootstrap_mean_diff_ci
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    compare_models_paired_13b,
)
from chessfm.interp.interp14 import compute_move_cp_loss_metrics
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.zero_grad_lab import paired_permutation_diff_pvalue

# Canonical 2x2 factorial cell names in deterministic order.
CANONICAL_SWAP_CELLS: tuple[str, str, str, str] = (
    "base_pol_base_val",
    "base_pol_pln_val",
    "pln_pol_base_val",
    "pln_pol_pln_val",
)

# All 6 ordered pairwise contrasts across the 4 factorial cells.
SWAP_PAIRWISE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("pln_pol_pln_val", "base_pol_base_val"),
    ("pln_pol_base_val", "base_pol_base_val"),
    ("pln_pol_base_val", "pln_pol_pln_val"),
    ("base_pol_pln_val", "base_pol_base_val"),
    ("pln_pol_pln_val", "base_pol_pln_val"),
    ("pln_pol_base_val", "base_pol_pln_val"),
)

_MOVE_METRICS: tuple[str, ...] = (
    "cp_loss",
    "is_blunder_100cp",
    "is_severe_300cp",
    "sf_best_match",
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _to_f64_1d(values: Sequence[float] | np.ndarray | torch.Tensor, name: str) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    arr = np.ascontiguousarray(arr.ravel(), dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_temperature(temperature: float) -> float:
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    return temp


def _format_temp_key(temp: float) -> str:
    if abs(temp * 100.0 - round(temp * 100.0)) < 1e-9:
        return f"{temp:.2f}"
    return f"{temp:g}"


def _hamilton_phase_quotas(
    groups: Mapping[str, Sequence[int]],
    n_total: int,
    target_n: int,
) -> dict[str, int]:
    """Compute exact Largest Remainder (Hamilton) quotas across sorted phase names."""
    phase_names = sorted(groups.keys())
    exact_q = {p: (float(target_n) * len(groups[p])) / float(n_total) for p in phase_names}
    quotas = {p: min(len(groups[p]), int(math.floor(exact_q[p]))) for p in phase_names}
    remainder = int(target_n) - sum(quotas.values())
    if remainder > 0:
        order = sorted(
            phase_names,
            key=lambda p: (exact_q[p] - quotas[p], len(groups[p]), p),
            reverse=True,
        )
        for p in order:
            if remainder <= 0:
                break
            if quotas[p] < len(groups[p]):
                quotas[p] += 1
                remainder -= 1
    return quotas


# ---------------------------------------------------------------------------
# 1. Canonical FEN5 Keying & Raw-Logit Policy Softmax
# ---------------------------------------------------------------------------


def canonical_fen5(fen: str) -> str:
    """Return canonical 5-field FEN matching ``encode_fen_mode0`` inputs.

    Preserves piece placement, side-to-move, castling rights, en-passant square,
    and halfmove clock (defaulting to ``"0"`` if only 4 FEN fields are provided),
    dropping only the fullmove number which is unused by ``encode_fen_mode0``.
    """
    parts = fen.strip().split()
    if len(parts) < 4:
        raise ValueError(f"Expected FEN with at least 4 fields, got {fen!r}")
    if len(parts) == 4:
        halfmove_str = "0"
    else:
        try:
            hm = int(parts[4])
        except ValueError as exc:
            raise ValueError(f"Invalid halfmove clock {parts[4]!r} in FEN {fen!r}") from exc
        if hm < 0:
            raise ValueError(f"Halfmove clock must be >= 0, got {hm} in FEN {fen!r}")
        halfmove_str = str(hm)
    return " ".join((parts[0], parts[1], parts[2], parts[3], halfmove_str))


@runtime_checkable
class RawLogitBackend(Protocol):
    """Protocol for batched neural evaluation returning raw policy logits."""

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a batch of boards returning raw pre-softmax policy logits.

        Returns:
            Tuple ``(policy_logits, wdl_probs, mlh_plies)`` in ``float32`` with
            shapes ``([B, V], [B, 3], [B])``.
        """
        ...


def policy_probs_from_raw_logits(
    policy_logits: np.ndarray | torch.Tensor,
    boards: Sequence[chess.Board],
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Compute exact FP32 legal-masked softmax probabilities from raw policy logits.

    Skips division when ``temperature == 1.0`` to preserve bit-exact parity with
    :class:`chessfm.engine.mcts.PyTorchInferenceBackend`. Terminal boards with no
    legal moves yield all-zero probability rows.
    """
    from chessfm.chess_transformer.move_vocab import legal_move_mask

    temp = _validate_temperature(temperature)
    if isinstance(policy_logits, torch.Tensor):
        logits_t = policy_logits.detach().cpu().to(dtype=torch.float32)
    else:
        logits_t = torch.from_numpy(np.asarray(policy_logits, dtype=np.float32))

    if logits_t.ndim != 2:
        raise ValueError(f"policy_logits must be 2D [B, V], got shape {tuple(logits_t.shape)}")
    batch_size, vocab_size = int(logits_t.shape[0]), int(logits_t.shape[1])
    if batch_size != len(boards):
        raise ValueError(f"policy_logits batch size {batch_size} != len(boards) {len(boards)}")
    if batch_size == 0:
        return np.zeros((0, vocab_size), dtype=np.float32)

    masks = np.stack([legal_move_mask(b, flipped=True) for b in boards], axis=0)
    if masks.shape[1] != vocab_size:
        raise ValueError(
            f"policy_logits vocab size {vocab_size} != legal_move_mask size {masks.shape[1]}"
        )

    scaled_logits = logits_t if temp == 1.0 else (logits_t / temp)
    mask_t = torch.from_numpy(masks).to(dtype=torch.bool)
    has_legal = mask_t.any(dim=-1, keepdim=True)
    masked_logits = scaled_logits.masked_fill(~mask_t, -1e9)
    probs = torch.softmax(masked_logits, dim=-1)
    probs = torch.where(has_legal, probs, torch.zeros_like(probs))
    return probs.numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Raw-Logit PyTorch Backend, FEN5 Cache, Causal Swap & Temperature Backends
# ---------------------------------------------------------------------------


class PyTorchRawLogitBackend:
    """PyTorch backend returning raw FP32 policy logits alongside WDL and MLH.

    Matches :class:`chessfm.engine.mcts.PyTorchInferenceBackend` forward math
    verbatim so that ``policy_probs_from_raw_logits(..., temperature=1.0)`` is
    bit-identical to ``PyTorchInferenceBackend.evaluate_batch``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str | torch.device | None = None,
        num_loops: int | None = None,
        amp_dtype: str = "none",
    ) -> None:
        self.model = model
        self.model.eval()
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.num_loops = num_loops
        self.amp_dtype, self._torch_amp_dtype = _resolve_amp_dtype(amp_dtype)
        sig = inspect.signature(model.forward)
        self._accepts_num_loops = "num_loops" in sig.parameters

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` and return raw FP32 ``(policy_logits, wdl_probs, mlh_plies)``."""
        from chessfm.chess_transformer.board_encoding import encode_fen_mode0

        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, VOCAB_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        encoded = np.stack([encode_fen_mode0(b.fen(), flip_if_black=True) for b in boards], axis=0)
        x = torch.from_numpy(encoded).to(device=self.device, dtype=torch.float32)

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=self._torch_amp_dtype)
            if (self._torch_amp_dtype is not None and self.device.type == "cuda")
            else contextlib.nullcontext()
        )

        with torch.inference_mode():
            with autocast_ctx:
                if self._accepts_num_loops and self.num_loops is not None:
                    outputs = self.model(x, num_loops=self.num_loops)
                else:
                    outputs = self.model(x)

            policy_logits = outputs["policy_logits"].float()
            wdl_probs = torch.softmax(outputs["wdl_logits"].float(), dim=-1)
            raw_mlh = outputs["mlh"].float().squeeze(-1)
            mlh_plies = torch.expm1(raw_mlh.clamp(min=0.0, max=6.0)).clamp(min=0.0, max=200.0)

        return (
            policy_logits.cpu().numpy().astype(np.float32),
            wdl_probs.cpu().numpy().astype(np.float32),
            mlh_plies.cpu().numpy().astype(np.float32),
        )

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` returning legal-masked ``policy_probs`` at ``tau = 1.0``."""
        raw_logits, wdl_probs, mlh_plies = self.evaluate_raw_batch(boards)
        pol_probs = policy_probs_from_raw_logits(raw_logits, boards, temperature=1.0)
        return pol_probs, wdl_probs, mlh_plies


class CachedRawModelBackend:
    """FEN5-keyed persistent raw-logit cache implementing both raw and MCTS protocols.

    Stores lossless FP32 ``(policy_logits [V], wdl_probs [3], mlh_plies)`` per
    canonical 5-field FEN so multiple causal-swap cells and temperature values
    can share a single persistent cache without redundant neural evaluations.
    """

    def __init__(self, raw_backend: RawLogitBackend | None = None) -> None:
        self.raw_backend: RawLogitBackend | None = raw_backend
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.total_nn_evals: int = 0
        self._vocab_size: int = VOCAB_SIZE

    def __len__(self) -> int:
        return len(self._cache)

    def get_cached(self, fen5: str) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return cached ``(policy_logits, wdl_probs, mlh_plies)`` for ``fen5`` if present."""
        entry = self._cache.get(fen5)
        if entry is not None:
            return entry
        try:
            key = canonical_fen5(fen5)
        except ValueError:
            return None
        return self._cache.get(key)

    def cached_keys(self) -> list[str]:
        """Return a deterministic list of all cached canonical FEN5 keys."""
        return list(self._cache.keys())

    def stats(self) -> dict[str, int]:
        """Return exact cache telemetry counters."""
        return {
            "cache_size": len(self._cache),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "total_nn_evals": int(self.total_nn_evals),
        }

    def evaluate_raw_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` returning cached or newly computed raw FP32 outputs."""
        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, self._vocab_size), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        keys = [canonical_fen5(b.fen()) for b in boards]
        missing_boards: list[chess.Board] = []
        missing_keys: list[str] = []
        queued_missing: set[str] = set()

        for b, key in zip(boards, keys, strict=True):
            if key in self._cache or key in queued_missing:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                queued_missing.add(key)
                missing_keys.append(key)
                missing_boards.append(b)

        if missing_boards:
            if self.raw_backend is None:
                raise RuntimeError(
                    f"Cache miss on {len(missing_boards)} position(s) with raw_backend=None "
                    f"(first key: {missing_keys[0]!r})"
                )
            logits_b, wdl_b, mlh_b = self.raw_backend.evaluate_raw_batch(missing_boards)
            logits_arr = np.asarray(logits_b, dtype=np.float32)
            wdl_arr = np.asarray(wdl_b, dtype=np.float32)
            mlh_arr = np.asarray(mlh_b, dtype=np.float32).ravel()
            if logits_arr.ndim == 2 and logits_arr.shape[1] > 0:
                self._vocab_size = int(logits_arr.shape[1])
            for idx, key in enumerate(missing_keys):
                self._cache[key] = (
                    np.ascontiguousarray(logits_arr[idx], dtype=np.float32).copy(),
                    np.ascontiguousarray(wdl_arr[idx], dtype=np.float32).copy(),
                    float(mlh_arr[idx]),
                )
            self.total_nn_evals += len(missing_boards)

        out_logits = np.empty((batch_size, self._vocab_size), dtype=np.float32)
        out_wdl = np.empty((batch_size, 3), dtype=np.float32)
        out_mlh = np.empty((batch_size,), dtype=np.float32)
        for i, key in enumerate(keys):
            l_row, w_row, m_val = self._cache[key]
            out_logits[i] = l_row
            out_wdl[i] = w_row
            out_mlh[i] = m_val

        return out_logits, out_wdl, out_mlh

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Implement :class:`BatchInferenceBackend` at ``temperature = 1.0``."""
        raw_logits, wdl_probs, mlh_plies = self.evaluate_raw_batch(boards)
        pol_probs = policy_probs_from_raw_logits(raw_logits, boards, temperature=1.0)
        return pol_probs, wdl_probs, mlh_plies

    def precompute(self, boards: Sequence[chess.Board], *, batch_size: int = 16) -> int:
        """Batch-evaluate all uncached unique FEN5 boards into the cache."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        unique_missing: list[chess.Board] = []
        seen: set[str] = set()
        for b in boards:
            key = canonical_fen5(b.fen())
            if key not in self._cache and key not in seen:
                seen.add(key)
                unique_missing.append(b)
        if not unique_missing:
            return 0
        for start in range(0, len(unique_missing), int(batch_size)):
            chunk = unique_missing[start : start + int(batch_size)]
            self.evaluate_raw_batch(chunk)
        return len(unique_missing)

    def save_npz(self, path: str | Path) -> int:
        """Atomically persist all cached FP32 entries to an ``.npz`` archive."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._cache.keys())
        n = len(keys)
        if n == 0:
            fen5_arr = np.asarray([], dtype="<U1")
            logits_arr = np.zeros((0, self._vocab_size), dtype=np.float32)
            wdl_arr = np.zeros((0, 3), dtype=np.float32)
            mlh_arr = np.zeros((0,), dtype=np.float32)
        else:
            fen5_arr = np.asarray(keys, dtype=str)
            logits_arr = np.stack([self._cache[k][0] for k in keys], axis=0).astype(
                np.float32, copy=False
            )
            wdl_arr = np.stack([self._cache[k][1] for k in keys], axis=0).astype(
                np.float32, copy=False
            )
            mlh_arr = np.asarray([self._cache[k][2] for k in keys], dtype=np.float32)

        tmp = dst.with_name(f"{dst.stem}.tmp.npz")
        np.savez(
            tmp,
            fen5s=fen5_arr,
            policy_logits=logits_arr,
            wdl_probs=wdl_arr,
            mlh_plies=mlh_arr,
        )
        tmp.replace(dst)
        return n

    def load_npz(self, path: str | Path) -> int:
        """Load cached FP32 entries from an ``.npz`` archive into this cache."""
        src = Path(path)
        with np.load(src, allow_pickle=False) as z:
            fen5s = z["fen5s"]
            logits = np.asarray(z["policy_logits"], dtype=np.float32)
            wdl = np.asarray(z["wdl_probs"], dtype=np.float32)
            mlh = np.asarray(z["mlh_plies"], dtype=np.float32).ravel()

        n = int(fen5s.shape[0])
        if logits.ndim == 2 and logits.shape[1] > 0:
            self._vocab_size = int(logits.shape[1])
        for idx in range(n):
            key = canonical_fen5(str(fen5s[idx]))
            self._cache[key] = (
                np.ascontiguousarray(logits[idx], dtype=np.float32).copy(),
                np.ascontiguousarray(wdl[idx], dtype=np.float32).copy(),
                float(mlh[idx]),
            )
        return n


class SwappedPolicyValueBackend:
    """MCTS backend pairing Policy priors from one model with Value+MLH from another.

    Applies at every evaluated node (root and interior tree leaves). Defaults to
    ``mlh_source="value"`` because ``mlh`` enters interior PUCT (``k_mlh = 0.02``)
    strictly as a value-shaping modifier, preserving exact identity when
    ``policy_backend`` and ``value_backend`` represent the same model.
    """

    def __init__(
        self,
        policy_backend: BatchInferenceBackend,
        value_backend: BatchInferenceBackend,
        *,
        mlh_source: Literal["value", "policy"] = "value",
    ) -> None:
        if mlh_source not in ("value", "policy"):
            raise ValueError(f"mlh_source must be 'value' or 'policy', got {mlh_source!r}")
        self.policy_backend = policy_backend
        self.value_backend = value_backend
        self.mlh_source: Literal["value", "policy"] = mlh_source

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(policy_probs from policy_backend, wdl from value_backend, mlh)``."""
        if self.policy_backend is self.value_backend:
            return self.policy_backend.evaluate_batch(boards)

        pol_probs, _pol_wdl, pol_mlh = self.policy_backend.evaluate_batch(boards)
        _val_pol, val_wdl, val_mlh = self.value_backend.evaluate_batch(boards)
        chosen_mlh = val_mlh if self.mlh_source == "value" else pol_mlh
        return (
            np.asarray(pol_probs, dtype=np.float32),
            np.asarray(val_wdl, dtype=np.float32),
            np.asarray(chosen_mlh, dtype=np.float32),
        )


class TemperatureScaledBackend:
    """Zero-gradient temperature intervention on policy logits inside MCTS.

    Divides raw pre-softmax policy logits by ``temperature`` prior to legal-move
    masking and softmax while passing ``wdl_probs`` and ``mlh_plies`` unmodified.
    """

    def __init__(self, raw_backend: RawLogitBackend, *, temperature: float = 1.0) -> None:
        self.raw_backend = raw_backend
        self.temperature: float = _validate_temperature(temperature)

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate ``boards`` with temperature-scaled legal policy probabilities."""
        raw_logits, wdl_probs, mlh_plies = self.raw_backend.evaluate_raw_batch(boards)
        pol_probs = policy_probs_from_raw_logits(raw_logits, boards, temperature=self.temperature)
        return (
            pol_probs,
            np.asarray(wdl_probs, dtype=np.float32),
            np.asarray(mlh_plies, dtype=np.float32),
        )


# ---------------------------------------------------------------------------
# 3. Deterministic Nested Phase-Stratified Superset Selector
# ---------------------------------------------------------------------------


def select_phase_stratified_superset_indices(
    phases: Sequence[str],
    base_indices: Sequence[int] | np.ndarray,
    target_n: int,
    *,
    seed: int = 2026,
) -> np.ndarray:
    """Extend ``base_indices`` to ``target_n`` preserving exact Hamilton phase quotas.

    Guarantees strict nesting ``set(base_indices) <= set(result)``, exact phase
    quotas for ``target_n``, sorted ``int64`` output, and deterministic sampling
    under ``seed``.
    """
    n_total = len(phases)
    if n_total == 0:
        raise ValueError("phases must be non-empty")
    if target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n}")

    base_arr = np.asarray(base_indices, dtype=np.int64).ravel()
    if base_arr.size != len(set(int(x) for x in base_arr)):
        raise ValueError("base_indices contains duplicate entries")
    if np.any(base_arr < 0) or np.any(base_arr >= n_total):
        raise ValueError(f"base_indices contains out-of-range index for n_total={n_total}")
    if base_arr.size > int(target_n):
        raise ValueError(f"len(base_indices)={base_arr.size} exceeds target_n={target_n}")

    if int(target_n) >= n_total:
        return np.arange(n_total, dtype=np.int64)

    groups: dict[str, list[int]] = {}
    for idx, p in enumerate(phases):
        groups.setdefault(str(p), []).append(idx)

    quotas = _hamilton_phase_quotas(groups, n_total, int(target_n))
    base_set = {int(x) for x in base_arr}
    base_counts: dict[str, int] = {p: 0 for p in groups}
    for idx in base_set:
        base_counts[str(phases[idx])] += 1

    for p, q in quotas.items():
        if base_counts[p] > q:
            raise ValueError(
                f"base_indices has {base_counts[p]} items in phase {p!r}, "
                f"which exceeds target_n={target_n} Hamilton quota {q}"
            )

    rng = np.random.default_rng(seed)
    chosen: list[int] = list(base_set)
    for p in sorted(groups.keys()):
        need = quotas[p] - base_counts[p]
        if need > 0:
            available = np.asarray(
                [idx for idx in groups[p] if idx not in base_set], dtype=np.int64
            )
            picks = rng.choice(available, size=need, replace=False)
            chosen.extend(int(x) for x in picks)

    return np.sort(np.asarray(chosen, dtype=np.int64))


# ---------------------------------------------------------------------------
# 4. Move Agreement Summary
# ---------------------------------------------------------------------------


def compute_move_agreement_summary(
    moves_a: Sequence[str],
    moves_b: Sequence[str],
    cp_losses_a: Sequence[float] | np.ndarray | None = None,
    cp_losses_b: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize exact move agreement, flip indices, and optional CP-loss outcomes."""
    n = len(moves_a)
    if n == 0:
        raise ValueError("moves_a must be non-empty")
    if len(moves_b) != n:
        raise ValueError(f"moves_b length {len(moves_b)} != moves_a length {n}")

    flip_indices = [i for i in range(n) if str(moves_a[i]) != str(moves_b[i])]
    n_disagree = len(flip_indices)
    n_agree = n - n_disagree

    out: dict[str, Any] = {
        "n_positions": n,
        "n_agree": n_agree,
        "n_disagree": n_disagree,
        "agreement_rate": float(n_agree / n),
        "flip_rate": float(n_disagree / n),
        "flip_indices": flip_indices,
    }

    if (cp_losses_a is None) ^ (cp_losses_b is None):
        raise ValueError("Provide both cp_losses_a and cp_losses_b, or neither")

    if cp_losses_a is not None and cp_losses_b is not None:
        la = _to_f64_1d(cp_losses_a, "cp_losses_a")
        lb = _to_f64_1d(cp_losses_b, "cp_losses_b")
        if la.size != n or lb.size != n:
            raise ValueError(f"CP-loss lengths ({la.size}, {lb.size}) must match move length {n}")
        diff = la - lb
        tol = 1e-12
        n_a_better = int(np.sum(diff < -tol))
        n_b_better = int(np.sum(diff > tol))
        n_equal_cp = int(n - n_a_better - n_b_better)
        out["n_a_better"] = n_a_better
        out["n_b_better"] = n_b_better
        out["n_equal_cp"] = n_equal_cp
        out["mean_cp_loss_delta_a_minus_b"] = float(np.mean(diff))
        out["mean_cp_loss_delta_on_flips"] = (
            float(np.mean(diff[flip_indices])) if n_disagree > 0 else 0.0
        )

    return sanitize_for_json(out)


# ---------------------------------------------------------------------------
# 5. Part 15A: Exact 2x2 Policy x Value Causal Swap Evaluation
# ---------------------------------------------------------------------------


def evaluate_interp15a_2x2_swap(
    cp_losses_by_cell: Mapping[str, Sequence[float] | np.ndarray],
    sf_match_by_cell: Mapping[str, Sequence[bool | float] | np.ndarray],
    moves_by_cell: Mapping[str, Sequence[str]],
    *,
    phases: Sequence[str] | None = None,
    nodes1_cp_losses: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    nodes1_sf_match: Mapping[str, Sequence[bool | float] | np.ndarray] | None = None,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate exact 2x2 Policy x Value factorial decomposition & pairwise contrasts.

    Requires all 4 canonical cell keys (``base_pol_base_val``, ``base_pol_pln_val``,
    ``pln_pol_base_val``, ``pln_pol_pln_val``) with aligned per-position vectors.
    Enforces the exact algebraic identity ``total_effect_pp_minus_bb ==
    policy_main_effect + value_main_effect`` to ``< 1e-12``.
    """
    missing_cp = [c for c in CANONICAL_SWAP_CELLS if c not in cp_losses_by_cell]
    missing_sf = [c for c in CANONICAL_SWAP_CELLS if c not in sf_match_by_cell]
    missing_mv = [c for c in CANONICAL_SWAP_CELLS if c not in moves_by_cell]
    if missing_cp or missing_sf or missing_mv:
        raise ValueError(
            f"Missing canonical 2x2 cell keys: cp={missing_cp}, sf={missing_sf}, moves={missing_mv}"
        )

    losses: dict[str, np.ndarray] = {}
    matches: dict[str, np.ndarray] = {}
    moves: dict[str, list[str]] = {}
    n_ref: int | None = None

    for cell in CANONICAL_SWAP_CELLS:
        arr_l = _to_f64_1d(cp_losses_by_cell[cell], f"cp_losses[{cell!r}]")
        arr_m = _to_f64_1d(sf_match_by_cell[cell], f"sf_match[{cell!r}]")
        mv_list = [str(m) for m in moves_by_cell[cell]]
        if arr_l.size == 0:
            raise ValueError(f"Cell {cell!r} must be non-empty")
        if arr_l.size != arr_m.size or arr_l.size != len(mv_list):
            raise ValueError(
                f"Cell {cell!r} length mismatch: cp={arr_l.size}, sf={arr_m.size}, moves={len(mv_list)}"
            )
        if n_ref is None:
            n_ref = int(arr_l.size)
        elif arr_l.size != n_ref:
            raise ValueError(f"Cell {cell!r} length {arr_l.size} != {n_ref}")
        losses[cell] = arr_l
        matches[cell] = arr_m
        moves[cell] = mv_list

    assert n_ref is not None
    if phases is not None and len(phases) != n_ref:
        raise ValueError(f"phases length {len(phases)} != {n_ref}")

    if (nodes1_cp_losses is None) ^ (nodes1_sf_match is None):
        raise ValueError("Provide both nodes1_cp_losses and nodes1_sf_match, or neither")

    n1_losses_for_cell: dict[str, np.ndarray] | None = None
    n1_matches_for_cell: dict[str, np.ndarray] | None = None
    if nodes1_cp_losses is not None and nodes1_sf_match is not None:
        n1_losses_for_cell = {}
        n1_matches_for_cell = {}
        # Map each cell to its policy-source nodes=1 baseline (or explicit per-cell key)
        policy_source_key = {
            "base_pol_base_val": "base_r8",
            "base_pol_pln_val": "base_r8",
            "pln_pol_base_val": "pln_r12",
            "pln_pol_pln_val": "pln_r12",
        }
        for cell in CANONICAL_SWAP_CELLS:
            src_key = cell if cell in nodes1_cp_losses else policy_source_key[cell]
            if src_key not in nodes1_cp_losses or src_key not in nodes1_sf_match:
                raise ValueError(
                    f"nodes1 baselines must supply either cell key {cell!r} or "
                    f"policy-source key {policy_source_key[cell]!r}"
                )
            al = _to_f64_1d(nodes1_cp_losses[src_key], f"nodes1_cp_losses[{src_key!r}]")
            am = _to_f64_1d(nodes1_sf_match[src_key], f"nodes1_sf_match[{src_key!r}]")
            if al.size != n_ref or am.size != n_ref:
                raise ValueError(
                    f"nodes1 baseline {src_key!r} lengths ({al.size}, {am.size}) != {n_ref}"
                )
            n1_losses_for_cell[cell] = al
            n1_matches_for_cell[cell] = am

    def _eval_slice(indices: np.ndarray, *, slice_seed: int) -> dict[str, Any]:
        n_slice = int(indices.size)
        cell_summary: dict[str, dict[str, Any]] = {}
        per_pos: dict[str, dict[str, np.ndarray]] = {}
        slice_moves: dict[str, list[str]] = {}

        for cell in CANONICAL_SWAP_CELLS:
            res = compute_move_cp_loss_metrics(
                losses[cell][indices],
                matches[cell][indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            per_pos[cell] = res["per_position"]
            cell_summary[cell] = {k: v for k, v in res.items() if k != "per_position"}
            slice_moves[cell] = [moves[cell][int(i)] for i in indices]

        zeros_map = {m: np.zeros(n_slice, dtype=np.float64) for m in _MOVE_METRICS}

        # Orthogonal 2x2 factorial effects per position
        pol_main_vecs: dict[str, np.ndarray] = {}
        val_main_vecs: dict[str, np.ndarray] = {}
        inter_vecs: dict[str, np.ndarray] = {}
        total_vecs: dict[str, np.ndarray] = {}
        identity_errors: dict[str, float] = {}

        for m in _MOVE_METRICS:
            bb = per_pos["base_pol_base_val"][m]
            bp = per_pos["base_pol_pln_val"][m]
            pb = per_pos["pln_pol_base_val"][m]
            pp = per_pos["pln_pol_pln_val"][m]
            pol_main = 0.5 * ((pb - bb) + (pp - bp))
            val_main = 0.5 * ((bp - bb) + (pp - pb))
            inter = (pp - pb) - (bp - bb)
            total = pp - bb
            err = float(np.max(np.abs(total - (pol_main + val_main))))
            if err >= 1e-12:
                raise RuntimeError(
                    f"Algebraic identity violation on metric {m!r}: max_abs_err={err:.3e}"
                )
            pol_main_vecs[m] = pol_main
            val_main_vecs[m] = val_main
            inter_vecs[m] = inter
            total_vecs[m] = total
            identity_errors[m] = err

        raw_factorial_3 = {
            "policy_main_effect": compare_models_paired_13b(
                pol_main_vecs,
                zeros_map,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 100,
            ),
            "value_main_effect": compare_models_paired_13b(
                val_main_vecs,
                zeros_map,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 200,
            ),
            "policy_x_value_interaction": compare_models_paired_13b(
                inter_vecs,
                zeros_map,
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 300,
            ),
        }
        adj_factorial = adjust_pairwise_contrasts_holm(raw_factorial_3)
        total_effect_res = compare_models_paired_13b(
            total_vecs,
            zeros_map,
            metrics=_MOVE_METRICS,
            n_permutations=n_permutations,
            n_bootstrap=n_bootstrap,
            seed=slice_seed + 400,
        )
        adj_factorial["total_effect_pp_minus_bb"] = total_effect_res

        # All 6 pairwise contrasts with separate Holm family
        raw_pairwise: dict[str, dict[str, Any]] = {}
        move_agreement: dict[str, dict[str, Any]] = {}
        for idx_c, (c_a, c_b) in enumerate(SWAP_PAIRWISE_CONTRASTS):
            cname = f"{c_a}_vs_{c_b}"
            raw_pairwise[cname] = compare_models_paired_13b(
                per_pos[c_a],
                per_pos[c_b],
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 1_000 + idx_c * 100,
            )
            move_agreement[cname] = compute_move_agreement_summary(
                slice_moves[c_a],
                slice_moves[c_b],
                per_pos[c_a]["cp_loss"],
                per_pos[c_b]["cp_loss"],
            )
        adj_pairwise = adjust_pairwise_contrasts_holm(raw_pairwise)

        slice_out: dict[str, Any] = {
            "n_samples": n_slice,
            "cells": cell_summary,
            "factorial_effects": adj_factorial,
            "algebraic_identity_max_abs_err": identity_errors,
            "pairwise_contrasts": adj_pairwise,
            "move_agreement": move_agreement,
        }

        if n1_losses_for_cell is not None and n1_matches_for_cell is not None:
            raw_gains: dict[str, dict[str, Any]] = {}
            for idx_g, cell in enumerate(CANONICAL_SWAP_CELLS):
                n1_res = compute_move_cp_loss_metrics(
                    n1_losses_for_cell[cell][indices],
                    n1_matches_for_cell[cell][indices],
                    blunder_threshold_cp=blunder_threshold_cp,
                    severe_threshold_cp=severe_threshold_cp,
                )
                raw_gains[f"{cell}_minus_nodes1"] = compare_models_paired_13b(
                    per_pos[cell],
                    n1_res["per_position"],
                    metrics=_MOVE_METRICS,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + 5_000 + idx_g * 100,
                )
            slice_out["search_gains_vs_nodes1"] = adjust_pairwise_contrasts_holm(raw_gains)

        return slice_out

    all_idx = np.arange(n_ref, dtype=np.int64)
    result: dict[str, Any] = {
        "n_positions": n_ref,
        "canonical_cells": list(CANONICAL_SWAP_CELLS),
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "overall": _eval_slice(all_idx, slice_seed=seed),
    }

    if phases is not None:
        phase_strs = [str(p) for p in phases]
        by_phase: dict[str, Any] = {}
        for p_idx, phase_name in enumerate(sorted(set(phase_strs))):
            idx = np.flatnonzero(np.asarray([p == phase_name for p in phase_strs], dtype=bool))
            by_phase[phase_name] = _eval_slice(idx, slice_seed=seed + 20_000 + p_idx * 1_000)
        result["by_phase"] = by_phase

    return sanitize_for_json(result)


# ---------------------------------------------------------------------------
# 6. Part 15B: Zero-Gradient Policy Temperature Intervention Evaluation
# ---------------------------------------------------------------------------


def evaluate_interp15b_temperature_sweep(
    cp_losses_by_temp: Mapping[float | str, Sequence[float] | np.ndarray],
    sf_match_by_temp: Mapping[float | str, Sequence[bool | float] | np.ndarray],
    moves_by_temp: Mapping[float | str, Sequence[str]],
    *,
    baseline_temp: float = 1.0,
    reference_cp_losses: Sequence[float] | np.ndarray | None = None,
    reference_sf_match: Sequence[bool | float] | np.ndarray | None = None,
    reference_moves: Sequence[str] | None = None,
    reference_name: str = "pln_r12",
    sharpness_by_temp: Mapping[float | str, Mapping[str, Any]] | None = None,
    phases: Sequence[str] | None = None,
    blunder_threshold_cp: float = 100.0,
    severe_threshold_cp: float = 300.0,
    n_permutations: int = 10_000,
    n_bootstrap: int = 2_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate zero-gradient policy temperature sweep inside Gumbel MCTS.

    Computes per-temperature move metrics, paired contrasts vs ``baseline_temp``
    and optional external ``reference`` (e.g. ``PLN R=12``) with Holm-Bonferroni
    corrections across each temperature family, move-agreement summaries, a
    per-position linear CP-loss slope test against ``0``, and Spearman rank
    correlation of mean CP-loss vs ``tau`` (when ``len(temps) >= 4``).
    """
    if len(cp_losses_by_temp) < 2:
        raise ValueError("cp_losses_by_temp must contain at least 2 temperatures")

    def _parse_temp_map(raw_map: Mapping[float | str, Any], label: str) -> dict[float, Any]:
        parsed: dict[float, Any] = {}
        for k, v in raw_map.items():
            try:
                t = _validate_temperature(float(k))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid temperature key {k!r} in {label}") from exc
            if any(abs(t - existing) < 1e-9 for existing in parsed):
                raise ValueError(f"Duplicate temperature key {t} in {label}")
            parsed[t] = v
        return parsed

    parsed_cp = _parse_temp_map(cp_losses_by_temp, "cp_losses_by_temp")
    parsed_sf = _parse_temp_map(sf_match_by_temp, "sf_match_by_temp")
    parsed_mv = _parse_temp_map(moves_by_temp, "moves_by_temp")
    parsed_sharp = (
        _parse_temp_map(sharpness_by_temp, "sharpness_by_temp")
        if sharpness_by_temp is not None
        else None
    )

    temps_sorted = sorted(parsed_cp.keys())

    def _lookup_temp(pmap: Mapping[float, Any], t: float, label: str) -> Any:
        for k, v in pmap.items():
            if abs(k - t) < 1e-9:
                return v
        raise ValueError(f"Temperature {t} missing from {label}")

    if len(parsed_sf) != len(temps_sorted) or len(parsed_mv) != len(temps_sorted):
        raise ValueError("cp_losses_by_temp, sf_match_by_temp, and moves_by_temp keys must match")

    base_t_val = _validate_temperature(baseline_temp)
    matched_base = [t for t in temps_sorted if abs(t - base_t_val) < 1e-9]
    if not matched_base:
        raise ValueError(
            f"baseline_temp={baseline_temp} not present in temperatures {temps_sorted}"
        )
    base_temp = matched_base[0]
    base_key = _format_temp_key(base_temp)

    temp_keys = [_format_temp_key(t) for t in temps_sorted]
    losses: dict[str, np.ndarray] = {}
    matches: dict[str, np.ndarray] = {}
    moves: dict[str, list[str]] = {}
    n_ref: int | None = None

    for t, tk in zip(temps_sorted, temp_keys, strict=True):
        arr_l = _to_f64_1d(parsed_cp[t], f"cp_losses[{tk!r}]")
        arr_m = _to_f64_1d(_lookup_temp(parsed_sf, t, "sf_match_by_temp"), f"sf_match[{tk!r}]")
        mv_list = [str(m) for m in _lookup_temp(parsed_mv, t, "moves_by_temp")]
        if arr_l.size == 0:
            raise ValueError(f"Temperature {tk!r} must be non-empty")
        if arr_l.size != arr_m.size or arr_l.size != len(mv_list):
            raise ValueError(
                f"Temperature {tk!r} length mismatch: cp={arr_l.size}, sf={arr_m.size}, moves={len(mv_list)}"
            )
        if n_ref is None:
            n_ref = int(arr_l.size)
        elif arr_l.size != n_ref:
            raise ValueError(f"Temperature {tk!r} length {arr_l.size} != {n_ref}")
        losses[tk] = arr_l
        matches[tk] = arr_m
        moves[tk] = mv_list

    assert n_ref is not None
    if phases is not None and len(phases) != n_ref:
        raise ValueError(f"phases length {len(phases)} != {n_ref}")

    if (reference_cp_losses is None) ^ (reference_sf_match is None):
        raise ValueError("Provide both reference_cp_losses and reference_sf_match, or neither")

    ref_losses: np.ndarray | None = None
    ref_matches: np.ndarray | None = None
    ref_moves_list: list[str] | None = None
    if reference_cp_losses is not None and reference_sf_match is not None:
        ref_losses = _to_f64_1d(reference_cp_losses, "reference_cp_losses")
        ref_matches = _to_f64_1d(reference_sf_match, "reference_sf_match")
        if ref_losses.size != n_ref or ref_matches.size != n_ref:
            raise ValueError(
                f"Reference lengths ({ref_losses.size}, {ref_matches.size}) != {n_ref}"
            )
    if reference_moves is not None:
        ref_moves_list = [str(m) for m in reference_moves]
        if len(ref_moves_list) != n_ref:
            raise ValueError(f"reference_moves length {len(ref_moves_list)} != {n_ref}")

    temps_arr = np.asarray(temps_sorted, dtype=np.float64)
    t_centered = temps_arr - float(np.mean(temps_arr))
    t_denom = float(np.sum(t_centered**2))

    def _eval_slice(
        indices: np.ndarray, *, slice_seed: int, include_sharpness: bool
    ) -> dict[str, Any]:
        n_slice = int(indices.size)
        cond_summary: dict[str, dict[str, Any]] = {}
        per_pos: dict[str, dict[str, np.ndarray]] = {}
        slice_moves: dict[str, list[str]] = {}

        for t, tk in zip(temps_sorted, temp_keys, strict=True):
            res = compute_move_cp_loss_metrics(
                losses[tk][indices],
                matches[tk][indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            per_pos[tk] = res["per_position"]
            summary_entry = {
                "temperature": float(t),
                **{k: v for k, v in res.items() if k != "per_position"},
            }
            if include_sharpness and parsed_sharp is not None:
                for sk, sv in parsed_sharp.items():
                    if abs(sk - t) < 1e-9:
                        summary_entry["sharpness"] = dict(sv)
                        break
            cond_summary[tk] = summary_entry
            slice_moves[tk] = [moves[tk][int(i)] for i in indices]

        # Paired contrasts vs baseline temperature (Holm-adjusted across non-baseline temps)
        raw_vs_base: dict[str, dict[str, Any]] = {}
        agree_vs_base: dict[str, dict[str, Any]] = {}
        non_base_idx = 0
        for tk in temp_keys:
            agree_vs_base[f"tau_{tk}_vs_tau_{base_key}"] = compute_move_agreement_summary(
                slice_moves[tk],
                slice_moves[base_key],
                per_pos[tk]["cp_loss"],
                per_pos[base_key]["cp_loss"],
            )
            if tk == base_key:
                continue
            cname = f"tau_{tk}_vs_tau_{base_key}"
            raw_vs_base[cname] = compare_models_paired_13b(
                per_pos[tk],
                per_pos[base_key],
                metrics=_MOVE_METRICS,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
                seed=slice_seed + 100 + non_base_idx * 100,
            )
            non_base_idx += 1
        adj_vs_base = adjust_pairwise_contrasts_holm(raw_vs_base) if raw_vs_base else {}

        # Optional reference comparisons (e.g. Base tau vs PLN R=12)
        ref_summary: dict[str, Any] | None = None
        adj_vs_ref: dict[str, dict[str, Any]] = {}
        agree_vs_ref: dict[str, dict[str, Any]] = {}
        if ref_losses is not None and ref_matches is not None:
            ref_res = compute_move_cp_loss_metrics(
                ref_losses[indices],
                ref_matches[indices],
                blunder_threshold_cp=blunder_threshold_cp,
                severe_threshold_cp=severe_threshold_cp,
            )
            ref_per_pos = ref_res["per_position"]
            ref_summary = {k: v for k, v in ref_res.items() if k != "per_position"}
            raw_vs_ref: dict[str, dict[str, Any]] = {}
            for idx_t, tk in enumerate(temp_keys):
                cname = f"tau_{tk}_vs_{reference_name}"
                raw_vs_ref[cname] = compare_models_paired_13b(
                    per_pos[tk],
                    ref_per_pos,
                    metrics=_MOVE_METRICS,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                    seed=slice_seed + 2_000 + idx_t * 100,
                )
            adj_vs_ref = adjust_pairwise_contrasts_holm(raw_vs_ref)

        if ref_moves_list is not None:
            ref_slice_moves = [ref_moves_list[int(i)] for i in indices]
            for tk in temp_keys:
                cname = f"tau_{tk}_vs_{reference_name}"
                agree_vs_ref[cname] = compute_move_agreement_summary(
                    slice_moves[tk],
                    ref_slice_moves,
                    per_pos[tk]["cp_loss"] if ref_losses is not None else None,
                    ref_losses[indices] if ref_losses is not None else None,
                )

        # Per-position OLS slope of cp_loss on temperature tau
        loss_matrix = np.stack([per_pos[tk]["cp_loss"] for tk in temp_keys], axis=1)  # (N, T)
        loss_centered = loss_matrix - np.mean(loss_matrix, axis=1, keepdims=True)
        per_pos_slopes = (loss_centered @ t_centered) / t_denom
        zeros = np.zeros(n_slice, dtype=np.float64)
        slope_perm = paired_permutation_diff_pvalue(
            per_pos_slopes,
            zeros,
            n_permutations=n_permutations,
            seed=slice_seed + 6_000,
        )
        slope_boot = paired_bootstrap_mean_diff_ci(
            per_pos_slopes,
            zeros,
            n_bootstrap=n_bootstrap,
            seed=slice_seed + 7_000,
        )

        mean_cp_by_temp = np.asarray(
            [cond_summary[tk]["mean_cp_loss"] for tk in temp_keys], dtype=np.float64
        )
        spearman_info: dict[str, Any]
        if len(temps_sorted) >= 4:
            rho, sp_p = spearman_rank_correlation(temps_arr, mean_cp_by_temp)
            spearman_info = {
                "n_temperatures": len(temps_sorted),
                "spearman_rho": float(rho),
                "p_two_sided_approx": float(sp_p),
                "computed": True,
            }
        else:
            spearman_info = {
                "n_temperatures": len(temps_sorted),
                "spearman_rho": None,
                "p_two_sided_approx": None,
                "computed": False,
                "note": "Requires >= 4 temperatures for Spearman rank correlation",
            }

        best_idx = int(np.argmin(mean_cp_by_temp))
        best_tk = temp_keys[best_idx]
        best_summary: dict[str, Any] = {
            "best_temperature": float(temps_sorted[best_idx]),
            "best_temp_key": best_tk,
            "best_mean_cp_loss": float(mean_cp_by_temp[best_idx]),
            "baseline_mean_cp_loss": float(cond_summary[base_key]["mean_cp_loss"]),
            "delta_best_minus_baseline_cp": float(
                mean_cp_by_temp[best_idx] - cond_summary[base_key]["mean_cp_loss"]
            ),
        }
        if ref_summary is not None:
            best_summary["reference_name"] = reference_name
            best_summary["reference_mean_cp_loss"] = float(ref_summary["mean_cp_loss"])
            best_summary["delta_best_minus_reference_cp"] = float(
                mean_cp_by_temp[best_idx] - ref_summary["mean_cp_loss"]
            )

        out_slice: dict[str, Any] = {
            "n_samples": n_slice,
            "temperatures": cond_summary,
            "contrasts_vs_baseline": adj_vs_base,
            "move_agreement_vs_baseline": agree_vs_base,
            "dose_response": {
                "linear_cp_loss_slope_per_unit_tau": {
                    "n_paired": n_slice,
                    "mean_slope": float(slope_perm["mean_diff"]),
                    "ci95_low": float(slope_boot["ci_low"]),
                    "ci95_high": float(slope_boot["ci_high"]),
                    "p_one_sided_greater": float(slope_perm["p_one_sided_greater"]),
                    "p_one_sided_less": float(slope_perm["p_one_sided_less"]),
                    "p_two_sided": float(slope_perm["p_two_sided"]),
                    "exact_perm": bool(slope_perm["exact"]),
                    "n_nonzero": int(slope_perm["n_nonzero"]),
                },
                "mean_cp_loss_vs_tau_spearman": spearman_info,
            },
            "best_temperature_summary": best_summary,
        }
        if ref_summary is not None:
            out_slice["reference"] = {"name": reference_name, "metrics": ref_summary}
            out_slice["contrasts_vs_reference"] = adj_vs_ref
        if agree_vs_ref:
            out_slice["move_agreement_vs_reference"] = agree_vs_ref
        return out_slice

    all_idx = np.arange(n_ref, dtype=np.int64)
    result: dict[str, Any] = {
        "n_positions": n_ref,
        "temperatures_evaluated": [float(t) for t in temps_sorted],
        "temperature_keys": temp_keys,
        "baseline_temperature": float(base_temp),
        "baseline_temp_key": base_key,
        "reference_name": reference_name if ref_losses is not None else None,
        "n_permutations": int(n_permutations),
        "n_bootstrap": int(n_bootstrap),
        "overall": _eval_slice(all_idx, slice_seed=seed, include_sharpness=True),
    }

    if phases is not None:
        phase_strs = [str(p) for p in phases]
        by_phase: dict[str, Any] = {}
        for p_idx, phase_name in enumerate(sorted(set(phase_strs))):
            idx = np.flatnonzero(np.asarray([p == phase_name for p in phase_strs], dtype=bool))
            by_phase[phase_name] = _eval_slice(
                idx, slice_seed=seed + 20_000 + p_idx * 1_000, include_sharpness=False
            )
        result["by_phase"] = by_phase

    return sanitize_for_json(result)


__all__ = [
    "CachedRawModelBackend",
    "PyTorchRawLogitBackend",
    "RawLogitBackend",
    "SwappedPolicyValueBackend",
    "TemperatureScaledBackend",
    "canonical_fen5",
    "compute_move_agreement_summary",
    "evaluate_interp15a_2x2_swap",
    "evaluate_interp15b_temperature_sweep",
    "policy_probs_from_raw_logits",
    "select_phase_stratified_superset_indices",
]
