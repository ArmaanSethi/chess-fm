#!/usr/bin/env python3
"""Reproducible CPU CLI runner for INTERP #12: Dark Tactics Recovery via Plato's Key.

Tests whether zero-gradient closed-form Orthogonal / Semi-Orthogonal Procrustes
representation transplantation (``Plato's Key``) recovers tactical chess puzzles
that a recipient model fails natively — across both cross-scale compression
(``LoopChess-50M -> LoopChess-1M`` 44x, ``Dense 58M -> LoopChess-1M`` 62.7x)
and same-scale cross-architecture transfer (``Dense 58M -> LoopChess-50M``) —
on strictly train-disjoint DeepMind 10K puzzles at ``$0.00`` local CPU cost.

Enforces strict scientific invariants before writing any output JSON:
1. Excludes all train-overlapping DeepMind puzzle IDs (307 IDs from
   ``chesspos64_puzzle_overlap.json``) before deterministic sampling.
2. Programmatically audits ``0`` canonical 34-byte board-key overlap between
   calibration boards and ALL pre-move puzzle positions.
3. Asserts ``orthogonality_error < 1e-12`` for Plato's Key, Haar-random, and
   unrotated-identity transforms, and bit-exact self-graft parity
   (``max_abs_diff < 5e-5``, ``0`` recoveries, ``0`` regressions).
4. Evaluates all 10 controlled conditions (full-board, zero-oracle Top-8
   unsupervised PV, multi-seed Random-8, Bottom-8, Haar-random full/Top-8,
   Unrotated Identity, Self-Graft ceiling, secondary Oracle-PV diagnostic +
   Haar-Oracle control, and unconstrained Ridge) with both ``p_two_sided``,
   ``p_one_sided``, and Holm-Bonferroni correction, and rejects ``NaN``/``Inf``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device
from chessfm.eval.puzzles import PuzzleRecord, load_puzzles_csv
from chessfm.interp.platos_key import (
    CanonicalPuzzlePlies,
    build_canonical_puzzle_plies,
    evaluate_dark_tactics_recovery,
    extract_layer_states,
    fit_platos_key,
    fit_random_orthogonal_key,
    fit_ridge_map,
    fit_unrotated_identity_key,
    is_looped_model,
    parse_tap_index,
)

# Pre-registered optimal tap pairs from Phase 2/3 val_shard.bin grids (ZERO puzzle p-hacking)
DEFAULT_PAIR_SPECS: dict[str, dict[str, Any]] = {
    "loop50m_to_loop1m": {
        "donor_tag": "loop_50m",
        "recipient_tag": "loop_1m",
        "selector_source": "donor",
        "filename": "pair_loop50m_to_loop1m.json",
        "taps": [
            ("r6", "r8", "full"),
            ("r6", "r4", "full"),
        ],
    },
    "dense50m_to_loop1m": {
        "donor_tag": "scale_50m",
        "recipient_tag": "loop_1m",
        "selector_source": "recipient",
        "filename": "pair_dense50m_to_loop1m.json",
        "taps": [
            ("L12", "r8", "full"),
        ],
    },
    "dense50m_to_loop50m": {
        "donor_tag": "scale_50m",
        "recipient_tag": "loop_50m",
        "selector_source": "recipient",
        "filename": "pair_dense50m_to_loop50m.json",
        "taps": [
            ("L12", "r6", "full"),
            ("L12", "r4", "full_board_only"),
            ("L12", "r2", "full_board_only"),
        ],
    },
}


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/torch/Path objects and fail on non-finite floats."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return _sanitize_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {val}")
        return val
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {obj}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json_strict(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _record_board_key_34b(record: np.void) -> bytes:
    """Canonical 34-byte board key matching ``encode_board_chesspos64_key``."""
    return (
        bytes(record["board_nibbles"])
        + bytes([int(record["meta_flags"]) & 0x1F])
        + bytes([int(record["ep_square"])])
    )


def load_calibration_fit_split(
    val_shard_path: str | Path,
    *,
    n_fit: int = 500,
    calib_seed: int = 42,
) -> dict[str, Any]:
    """Load exact canonical ``n_fit`` deduplicated calibration boards and their 34-byte keys.

    Matches ``run_platos_key.py`` / ``run_platos_key_v2.py`` permutation &
    deduplication order bit-for-bit so pre-cached ``fit_*.npy`` files align
    row-for-row with these calibration keys.
    """
    if n_fit < 1:
        raise ValueError(f"n_fit must be >= 1, got {n_fit}")
    shard_path = Path(val_shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {shard_path}")

    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(mm.shape[0])
    if n_total < n_fit:
        del mm
        raise ValueError(f"Shard {shard_path} has {n_total} records, fewer than n_fit={n_fit}")

    rng = np.random.default_rng(calib_seed)
    perm = rng.permutation(n_total)

    fit_indices: list[int] = []
    fit_keys: list[bytes] = []
    seen_keys: set[bytes] = set()
    for idx_np in perm:
        idx = int(idx_np)
        key = _record_board_key_34b(mm[idx])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        fit_indices.append(idx)
        fit_keys.append(key)
        if len(fit_indices) >= n_fit:
            break

    if len(fit_indices) < n_fit:
        del mm
        raise ValueError(
            f"Shard {shard_path} has only {len(fit_indices)} unique boards, need n_fit={n_fit}"
        )

    fit_records = np.array(mm[fit_indices], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    fit_planes = unpack_chesspos64_to_planes_branchless(
        torch.from_numpy(fit_records["board_nibbles"].copy()),
        torch.from_numpy(fit_records["meta_flags"].copy()),
        torch.from_numpy(fit_records["ep_square"].copy()),
        torch.from_numpy(fit_records["rule50"].copy()),
    )
    return {
        "shard_path": str(shard_path),
        "n_fit": int(n_fit),
        "calib_seed": int(calib_seed),
        "fit_planes": fit_planes,
        "fit_keys_34b": frozenset(fit_keys),
    }


def select_disjoint_puzzles(
    puzzles_csv: str | Path,
    *,
    overlap_json: str | Path | None,
    n_puzzles: int,
    seed: int = 2026,
) -> tuple[list[PuzzleRecord], dict[str, Any]]:
    """Load DeepMind puzzles, exclude ALL train-overlapping IDs, and sample ``n_puzzles``."""
    all_puzzles = load_puzzles_csv(puzzles_csv)
    overlap_ids: set[str] = set()
    if overlap_json is not None and str(overlap_json).strip():
        ov_path = Path(overlap_json)
        if not ov_path.is_file():
            raise FileNotFoundError(f"Overlap JSON not found: {ov_path}")
        ov_data = json.loads(ov_path.read_text(encoding="utf-8"))
        overlap_ids = set(str(pid) for pid in ov_data.get("overlapping_puzzle_ids", []))

    disjoint_pool = [p for p in all_puzzles if p.puzzle_id not in overlap_ids]
    n_excluded = len(all_puzzles) - len(disjoint_pool)
    if n_puzzles > len(disjoint_pool):
        raise ValueError(
            f"Requested n_puzzles={n_puzzles}, but only {len(disjoint_pool)} disjoint puzzles exist"
        )

    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(disjoint_pool), size=n_puzzles, replace=False))
    selected = [disjoint_pool[int(i)] for i in chosen_idx]

    # Paranoid check: zero overlap IDs in selected set
    leaked = sum(1 for p in selected if p.puzzle_id in overlap_ids)
    if leaked != 0:
        raise RuntimeError(f"Disjointness violation: {leaked} train-overlapping puzzles leaked!")

    audit = {
        "n_puzzles_total": len(all_puzzles),
        "n_train_overlap_excluded": n_excluded,
        "n_disjoint_pool": len(disjoint_pool),
        "n_eval_puzzles": len(selected),
        "eval_vs_train_overlap_ids": leaked,
        "sampling_seed": int(seed),
    }
    return selected, audit


def _try_load_calib_fit_tap(
    search_dirs: list[Path],
    *,
    tag: str,
    tap_key: str,
    n_fit: int,
    calib_seed: int,
) -> np.ndarray | None:
    """Attempt read-only load of pre-cached calibration ``fit_{tap_key}.npy``."""
    for base in search_dirs:
        model_dir = base / tag
        meta_path = model_dir / "meta.json"
        arr_path = model_dir / f"fit_{tap_key}.npy"
        if not (meta_path.is_file() and arr_path.is_file()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("n_fit", -1)) == n_fit and int(meta.get("seed", -1)) == calib_seed:
            arr = np.load(arr_path)
            if arr.shape[0] == n_fit:
                return np.ascontiguousarray(arr, dtype=np.float32)
    return None


def _extract_model_puzzle_cache(
    model: torch.nn.Module,
    *,
    tag: str,
    bundle: CanonicalPuzzlePlies,
    save_taps: list[str],
    total_loops: int | None,
    device: torch.device,
    batch_size: int,
    cache_dir: Path,
    calib_fit_planes: torch.Tensor | None,
    calib_missing_taps: list[str],
    n_fit: int,
    calib_seed: int,
) -> dict[str, Any]:
    """Extract puzzle taps, native logits, and on-the-fly cumulative loop-delta (peak RAM < 1.5 GiB).

    Saves each tap directly to disk under ``cache_dir / tag`` so subsequent
    phases load only one tap at a time.
    """
    model_dir = cache_dir / tag
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_path = model_dir / "puzzle_cache_meta.json"

    looped = is_looped_model(model)
    n_plies = bundle.num_plies
    d_model = int(model.config.d_model)
    vocab_size = int(bundle.legal_masks.shape[1])

    # Extract any missing calibration fit taps first
    if calib_missing_taps and calib_fit_planes is not None:
        print(
            f"[{tag}] Extracting {len(calib_missing_taps)} missing calibration taps "
            f"{calib_missing_taps} on n_fit={n_fit}...",
            flush=True,
        )
        t_cal = time.perf_counter()
        cal_states = extract_layer_states(
            model,
            calib_fit_planes,
            tap_points=calib_missing_taps,
            device=device,
            batch_size=batch_size,
        )
        for tk, arr in cal_states.items():
            np.save(model_dir / f"fit_{tk}.npy", np.ascontiguousarray(arr, dtype=np.float32))
        cal_meta = {
            "tag": tag,
            "n_fit": int(n_fit),
            "seed": int(calib_seed),
            "fit_taps": sorted(calib_missing_taps),
        }
        (model_dir / "meta.json").write_text(json.dumps(cal_meta, indent=2), encoding="utf-8")
        print(
            f"[{tag}] Calibration extraction done in {time.perf_counter() - t_cal:.1f}s", flush=True
        )

    # Check if puzzle cache already matches exact puzzle count & first/last IDs
    cache_sig = {
        "tag": tag,
        "n_puzzles": bundle.num_puzzles,
        "n_plies": n_plies,
        "first_puzzle_id": bundle.puzzles[0].puzzle_id,
        "last_puzzle_id": bundle.puzzles[-1].puzzle_id,
        "taps": sorted(save_taps),
        "total_loops": int(total_loops) if (looped and total_loops is not None) else None,
    }
    if meta_path.is_file():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        all_files_ok = (model_dir / "native_policy_logits.npy").is_file() and all(
            (model_dir / f"puzzle_{tk}.npy").is_file() for tk in save_taps
        )
        if looped:
            all_files_ok = all_files_ok and (model_dir / "puzzle_cum_delta.npy").is_file()
        if existing == cache_sig and all_files_ok:
            print(f"[{tag}] Reusing verified puzzle extraction cache at {model_dir}", flush=True)
            return {"cache_dir": model_dir, "reused": True, "elapsed_sec": 0.0}

    t0 = time.perf_counter()
    tap_indices = {parse_tap_index(tk): tk for tk in save_taps}
    progress_path = model_dir / "puzzle_progress.json"

    start_ply = 0
    if progress_path.is_file():
        prog = json.loads(progress_path.read_text(encoding="utf-8"))
        files_exist = (model_dir / "native_policy_logits.npy").is_file() and all(
            (model_dir / f"puzzle_{tk}.npy").is_file() for tk in save_taps
        )
        if looped:
            files_exist = files_exist and (model_dir / "puzzle_cum_delta.npy").is_file()
        if prog.get("cache_sig") == cache_sig and files_exist:
            start_ply = int(prog.get("completed_plies", 0))
            start_ply = max(0, min(start_ply, n_plies))

    mm_mode = "r+" if start_ply > 0 else "w+"
    tap_buffers: dict[str, np.memmap] = {
        tk: np.lib.format.open_memmap(
            model_dir / f"puzzle_{tk}.npy",
            mode=mm_mode,
            dtype=np.float32,
            shape=(n_plies, 64, d_model),
        )
        for tk in save_taps
    }
    native_logits = np.lib.format.open_memmap(
        model_dir / "native_policy_logits.npy",
        mode=mm_mode,
        dtype=np.float32,
        shape=(n_plies, vocab_size),
    )
    cum_delta = (
        np.lib.format.open_memmap(
            model_dir / "puzzle_cum_delta.npy",
            mode=mm_mode,
            dtype=np.float64,
            shape=(n_plies, 64),
        )
        if looped
        else None
    )

    print(
        f"[{tag}] Extracting puzzle states ({start_ply}/{n_plies} done, taps={save_taps}, looped={looped})...",
        flush=True,
    )

    was_training = model.training
    model.eval()
    x_all = torch.from_numpy(bundle.board_planes)

    def _flush_progress(done_plies: int, batch_num: int) -> None:
        if batch_num % 2 != 0 and done_plies < n_plies:
            return
        for buf in tap_buffers.values():
            buf.flush()
        native_logits.flush()
        if cum_delta is not None:
            cum_delta.flush()
        progress_path.write_text(
            json.dumps({"cache_sig": cache_sig, "completed_plies": int(done_plies)}),
            encoding="utf-8",
        )
        elapsed_now = max(1e-6, time.perf_counter() - t0)
        done_delta = done_plies - start_ply
        rate = done_delta / elapsed_now
        rem_sec = (n_plies - done_plies) / max(rate, 1e-6)
        print(
            f"  [{tag}] {done_plies}/{n_plies} plies ({100.0 * done_plies / n_plies:.1f}%, "
            f"{rate:.2f} plies/s, ETA {rem_sec / 60.0:.1f}m)",
            flush=True,
        )

    try:
        if looped:
            resolved_r = (
                int(model.config.default_loops) if total_loops is None else int(total_loops)
            )
            with torch.inference_mode():
                batch_num = 0
                for start in range(start_ply, n_plies, batch_size):
                    end = min(n_plies, start + batch_size)
                    xb = x_all[start:end].to(device=device)
                    e = model.forward_prelude(xb)
                    h = e
                    if 0 in tap_indices:
                        tap_buffers[tap_indices[0]][start:end] = (
                            h.detach().to(device="cpu", dtype=torch.float32).numpy()
                        )
                    batch_delta = np.zeros((end - start, 64), dtype=np.float64)
                    for loop_idx in range(resolved_r):
                        h_next = model.forward_core_step(h, e, loop_idx=loop_idx)
                        if cum_delta is not None:
                            batch_delta += (
                                (h_next.float() - h.float())
                                .norm(dim=-1)
                                .detach()
                                .to(device="cpu", dtype=torch.float64)
                                .numpy()
                            )
                        h = h_next
                        step_num = loop_idx + 1
                        if step_num in tap_indices:
                            tap_buffers[tap_indices[step_num]][start:end] = (
                                h.detach().to(device="cpu", dtype=torch.float32).numpy()
                            )
                    if cum_delta is not None:
                        cum_delta[start:end] = batch_delta
                    out = model.forward_coda(h)
                    native_logits[start:end] = (
                        out["policy_logits"].detach().to(device="cpu", dtype=torch.float32).numpy()
                    )
                    batch_num += 1
                    _flush_progress(end, batch_num)
        else:
            batch_captured: dict[str, np.ndarray] = {}
            handles: list[Any] = []
            try:
                for idx, tk in tap_indices.items():
                    mod = model.embedder if idx == 0 else model.blocks[idx - 1]

                    def _make_hook(tap_key: str):
                        def _hook(_m: torch.nn.Module, _inp: Any, out_val: Any) -> None:
                            t_out = out_val[0] if isinstance(out_val, tuple) else out_val
                            batch_captured[tap_key] = (
                                t_out.detach().to(device="cpu", dtype=torch.float32).numpy()
                            )

                        return _hook

                    handles.append(mod.register_forward_hook(_make_hook(tk)))

                with torch.inference_mode():
                    batch_num = 0
                    for start in range(start_ply, n_plies, batch_size):
                        end = min(n_plies, start + batch_size)
                        xb = x_all[start:end].to(device=device)
                        batch_captured.clear()
                        out = model(xb)
                        native_logits[start:end] = (
                            out["policy_logits"]
                            .detach()
                            .to(device="cpu", dtype=torch.float32)
                            .numpy()
                        )
                        for tk in save_taps:
                            tap_buffers[tk][start:end] = batch_captured[tk]
                        batch_num += 1
                        _flush_progress(end, batch_num)
            finally:
                for handle in handles:
                    handle.remove()
    finally:
        if was_training:
            model.train()

    for buf in tap_buffers.values():
        buf.flush()
    native_logits.flush()
    if cum_delta is not None:
        cum_delta.flush()
    meta_path.write_text(json.dumps(cache_sig, indent=2), encoding="utf-8")
    if progress_path.is_file():
        progress_path.unlink()

    elapsed = time.perf_counter() - t0
    print(
        f"[{tag}] Extraction saved to {model_dir} in {elapsed:.1f}s "
        f"({(n_plies - start_ply) / max(elapsed, 1e-6):.1f} plies/s)",
        flush=True,
    )
    return {"cache_dir": model_dir, "reused": False, "elapsed_sec": round(elapsed, 2)}


def _parse_int_list(raw: str) -> tuple[int, ...]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated int list, got {raw!r}")
    return tuple(vals)


def run_dark_tactics_experiment(
    *,
    puzzles_csv: str | Path,
    overlap_json: str | Path | None,
    val_shard: str | Path,
    calib_cache_dirs: list[Path],
    work_cache_dir: str | Path,
    output_dir: str | Path,
    model_specs: dict[str, dict[str, Any]],
    pair_specs: dict[str, dict[str, Any]],
    selected_pairs: list[str],
    n_fit: int = 500,
    n_puzzles: int = 1000,
    seed: int = 2026,
    calib_seed: int = 42,
    k_squares: int = 8,
    random_seeds_50m: tuple[int, ...] = (0, 1, 2),
    random_seeds_1m: tuple[int, ...] = (0, 1, 2, 3, 4),
    batch_size: int = 32,
    threads: int = 2,
    device: str = "cpu",
    ridge_lambda: float = 1e-2,
) -> dict[str, Any]:
    """Run the complete INTERP #12 Dark Tactics Recovery experiment end-to-end."""
    t_global = time.perf_counter()
    if threads > 0:
        torch.set_num_threads(int(threads))
    target_device = resolve_torch_device(device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_cache = Path(work_cache_dir)
    work_cache.mkdir(parents=True, exist_ok=True)

    # 1. Select strictly disjoint DeepMind puzzles and build canonical plies
    selected_puzzles, puzzle_audit = select_disjoint_puzzles(
        puzzles_csv,
        overlap_json=overlap_json,
        n_puzzles=n_puzzles,
        seed=seed,
    )
    t_build = time.perf_counter()
    bundle = build_canonical_puzzle_plies(selected_puzzles)
    print(
        f"[Bundle] Built {bundle.num_puzzles} disjoint puzzles -> "
        f"{bundle.num_plies} canonical player plies in {time.perf_counter() - t_build:.2f}s",
        flush=True,
    )

    # 2. Load calibration fit split & enforce programmatic 0-overlap audit
    calib_split = load_calibration_fit_split(val_shard, n_fit=n_fit, calib_seed=calib_seed)
    calib_eval_overlap = len(calib_split["fit_keys_34b"] & bundle.all_premove_keys_34b)
    if calib_eval_overlap != 0:
        raise RuntimeError(
            f"Calibration vs eval 34-byte board key overlap MUST be 0, found {calib_eval_overlap}"
        )

    disjointness_audit: dict[str, Any] = {
        **puzzle_audit,
        "n_eval_player_plies": bundle.num_plies,
        "n_eval_all_premove_keys": len(bundle.all_premove_keys_34b),
        "n_calib_boards": calib_split["n_fit"],
        "calib_seed": calib_split["calib_seed"],
        "calib_vs_eval_key34_overlap": calib_eval_overlap,
    }
    print(
        f"[Audit] PASS: eval_vs_train_overlap_ids={disjointness_audit['eval_vs_train_overlap_ids']}, "
        f"calib_vs_eval_key34_overlap={calib_eval_overlap}",
        flush=True,
    )

    # Determine required models & taps across selected pairs
    active_pair_specs = {name: pair_specs[name] for name in selected_pairs}
    required_taps_by_model: dict[str, set[str]] = {}
    for pspec in active_pair_specs.values():
        d_tag = pspec["donor_tag"]
        r_tag = pspec["recipient_tag"]
        required_taps_by_model.setdefault(d_tag, set())
        required_taps_by_model.setdefault(r_tag, set())
        for d_tap, r_tap, _mode in pspec["taps"]:
            required_taps_by_model[d_tag].add(d_tap)
            required_taps_by_model[r_tag].add(r_tap)

    all_calib_search = [work_cache, *calib_cache_dirs]
    extraction_timings: dict[str, Any] = {}

    # 3. Extract puzzle states fastest-first (loop_1m -> scale_50m -> loop_50m)
    priority_order = {"loop_1m": 0, "scale_50m": 1, "loop_50m": 2}
    ordered_models = sorted(
        required_taps_by_model.items(),
        key=lambda kv: (priority_order.get(kv[0], 99), kv[0]),
    )
    for mtag, needed_taps in ordered_models:
        mspec = model_specs[mtag]
        sorted_taps = sorted(needed_taps, key=parse_tap_index)
        missing_calib = [
            tk
            for tk in sorted_taps
            if _try_load_calib_fit_tap(
                all_calib_search, tag=mtag, tap_key=tk, n_fit=n_fit, calib_seed=calib_seed
            )
            is None
        ]
        model = load_chess_transformer_checkpoint(
            mspec["checkpoint"],
            preset=mspec["preset"],
            device=target_device,
        )
        extraction_timings[mtag] = _extract_model_puzzle_cache(
            model,
            tag=mtag,
            bundle=bundle,
            save_taps=sorted_taps,
            total_loops=mspec.get("total_loops"),
            device=target_device,
            batch_size=batch_size,
            cache_dir=work_cache,
            calib_fit_planes=calib_split["fit_planes"] if missing_calib else None,
            calib_missing_taps=missing_calib,
            n_fit=n_fit,
            calib_seed=calib_seed,
        )
        del model
        gc.collect()

    # 4. Evaluate each pair incrementally (with per-tap caching) and save per-pair JSON immediately
    pair_reports: dict[str, Any] = {}
    headline_rows: list[dict[str, Any]] = []
    tap_cache_root = work_cache / "taps"

    for pair_name, pspec in active_pair_specs.items():
        t_pair = time.perf_counter()
        d_tag = pspec["donor_tag"]
        r_tag = pspec["recipient_tag"]
        selector_src = pspec["selector_source"]
        r_spec = model_specs[r_tag]
        d_spec = model_specs[d_tag]

        print(f"\n=== Evaluating Pair: {pair_name} ({d_tag} -> {r_tag}) ===", flush=True)
        recip_model = load_chess_transformer_checkpoint(
            r_spec["checkpoint"],
            preset=r_spec["preset"],
            device=target_device,
        )
        r_is_1m = int(recip_model.config.d_model) <= 128
        rand_seeds = random_seeds_1m if r_is_1m else random_seeds_50m

        donor_native = {
            "policy_logits": torch.from_numpy(
                np.load(work_cache / d_tag / "native_policy_logits.npy")
            )
        }
        recip_native = {
            "policy_logits": torch.from_numpy(
                np.load(work_cache / r_tag / "native_policy_logits.npy")
            )
        }
        sel_tag = d_tag if selector_src == "donor" else r_tag
        unsupervised_scores = np.load(work_cache / sel_tag / "puzzle_cum_delta.npy")

        taps_out: dict[str, Any] = {}
        transform_verif_by_tap: dict[str, Any] = {}

        for d_tap, r_tap, cond_mode in pspec["taps"]:
            tap_label = f"{d_tap}_to_{r_tap}"
            tap_sig = {
                "pair": pair_name,
                "tap": tap_label,
                "cond_mode": cond_mode,
                "n_puzzles": bundle.num_puzzles,
                "first_puzzle_id": bundle.puzzles[0].puzzle_id,
                "last_puzzle_id": bundle.puzzles[-1].puzzle_id,
                "n_fit": int(n_fit),
                "calib_seed": int(calib_seed),
                "k_squares": int(k_squares),
                "rand_seeds": [int(s) for s in rand_seeds],
            }
            tap_cache_file = tap_cache_root / pair_name / f"{tap_label}.json"

            if tap_cache_file.is_file():
                cached_tap = json.loads(tap_cache_file.read_text(encoding="utf-8"))
                if cached_tap.get("tap_sig") == tap_sig:
                    print(f"  [{pair_name}] Reusing cached tap {tap_label}", flush=True)
                    tap_res = cached_tap["tap_res"]
                    verif_entry = cached_tap["verif"]
                    taps_out[tap_label] = tap_res
                    transform_verif_by_tap[tap_label] = verif_entry
                    fm = tap_res["full_multi_ply"]
                    all64 = fm["conditions"]["platos_key_all64"]
                    haar64 = fm["conditions"]["haar_random_all64"]
                    unrot64 = fm["conditions"]["unrotated_identity_all64"]
                    top8 = fm["conditions"].get("platos_key_top8_unsupervised_pv")
                    headline_rows.append(
                        {
                            "pair": pair_name,
                            "tap": tap_label,
                            "conditions_mode": cond_mode,
                            "full_multi_ply": {
                                "native_acc": fm["native_baselines"]["recipient_native"]["rate"],
                                "donor_acc": fm["native_baselines"]["donor_native"]["rate"],
                                "platos_key_all64_acc": all64["graft_acc"]["rate"],
                                "platos_key_all64_recovery_rate": all64["recovery_rate"],
                                "platos_key_all64_damage_rate": all64["collateral_damage_rate"],
                                "platos_key_all64_net_delta_acc": all64["net_delta_acc"],
                                "platos_key_all64_donor_known_recovery": all64["donor_conditioned"][
                                    "donor_known_recovery"
                                ]["rate"],
                                "haar_random_all64_recovery_rate": haar64["recovery_rate"],
                                "unrotated_all64_recovery_rate": unrot64["recovery_rate"],
                                "top8_unsupervised_recovery_rate": (
                                    top8["recovery_rate"] if top8 is not None else None
                                ),
                                "top8_unsupervised_damage_rate": (
                                    top8["collateral_damage_rate"] if top8 is not None else None
                                ),
                                "top8_unsupervised_net_delta_acc": (
                                    top8["net_delta_acc"] if top8 is not None else None
                                ),
                                "p_two_sided_all64_vs_haar": fm["statistical_comparisons"][
                                    "all64_vs_haar_random_all64_on_native_fail"
                                ]["p_two_sided"],
                                "p_two_sided_holm_all64_vs_haar": fm["statistical_comparisons"][
                                    "all64_vs_haar_random_all64_on_native_fail"
                                ]["p_two_sided_holm"],
                            },
                        }
                    )
                    continue

            t_tap = time.perf_counter()
            print(
                f"  [{pair_name}] Tap {tap_label} (mode={cond_mode}, seeds={list(rand_seeds)})...",
                flush=True,
            )

            cal_d = _try_load_calib_fit_tap(
                all_calib_search, tag=d_tag, tap_key=d_tap, n_fit=n_fit, calib_seed=calib_seed
            )
            cal_r = _try_load_calib_fit_tap(
                all_calib_search, tag=r_tag, tap_key=r_tap, n_fit=n_fit, calib_seed=calib_seed
            )
            if cal_d is None or cal_r is None:
                raise RuntimeError(
                    f"Missing calibration fit tensors for {d_tag}:{d_tap} or {r_tag}:{r_tap}"
                )

            platos_key = fit_platos_key(cal_d, cal_r)
            haar_key = fit_random_orthogonal_key(cal_d, cal_r, seed=calib_seed, match_norm=True)
            unrot_key = fit_unrotated_identity_key(cal_d, cal_r, match_norm=True)
            ridge_key = fit_ridge_map(cal_d, cal_r, ridge_lambda=ridge_lambda)

            # Hard mathematical assertions on orthogonality
            if platos_key.orthogonality_error >= 1e-12:
                raise AssertionError(
                    f"platos_key_ortho_err={platos_key.orthogonality_error} >= 1e-12"
                )
            if haar_key.orthogonality_error >= 1e-12:
                raise AssertionError(
                    f"haar_random_ortho_err={haar_key.orthogonality_error} >= 1e-12"
                )
            if unrot_key.orthogonality_error >= 1e-12:
                raise AssertionError(
                    f"unrotated_ortho_err={unrot_key.orthogonality_error} >= 1e-12"
                )

            del cal_d, cal_r

            d_states = np.load(work_cache / d_tag / f"puzzle_{d_tap}.npy")
            r_states = np.load(work_cache / r_tag / f"puzzle_{r_tap}.npy")

            tap_res = evaluate_dark_tactics_recovery(
                recip_model,
                bundle,
                d_states,
                r_states,
                platos_key,
                unsupervised_scores,
                donor_native_outputs=donor_native,
                recipient_native_outputs=recip_native,
                inject_at=r_tap,
                haar_random_key=haar_key,
                unrotated_key=unrot_key,
                ridge_control=ridge_key,
                k_squares=k_squares,
                random_seeds=rand_seeds,
                include_oracle_pv_diagnostic=(cond_mode == "full"),
                include_bottom_k=(cond_mode == "full"),
                include_self_graft=True,
                conditions_mode=cond_mode,
                total_loops=r_spec.get("total_loops"),
                device=target_device,
                batch_size=batch_size,
                condition_cache_dir=tap_cache_root / pair_name / f"{tap_label}_conds",
            )

            del d_states, r_states
            gc.collect()

            # Hard self-graft parity assertions (5e-5 allows 1-8 FP32 ULPs from different batch grouping over ~2M logits)
            sg_diff = tap_res["self_graft_max_abs_diff"]
            sg_full = tap_res["full_multi_ply"]["conditions"]["self_graft_ceiling"]
            sg_ply1 = tap_res["first_move_ply1"]["conditions"]["self_graft_ceiling"]
            if sg_diff is None or sg_diff >= 5e-5:
                raise AssertionError(f"Self-graft max_abs_diff={sg_diff} >= 5e-5 for {tap_label}")
            if sg_full["n_recovered"] != 0 or sg_full["n_regressed"] != 0:
                raise AssertionError(f"Self-graft full parity violated: {sg_full}")
            if sg_ply1["n_recovered"] != 0 or sg_ply1["n_regressed"] != 0:
                raise AssertionError(f"Self-graft ply1 parity violated: {sg_ply1}")

            tap_res["elapsed_sec"] = round(time.perf_counter() - t_tap, 2)
            taps_out[tap_label] = tap_res

            verif_entry = {
                "platos_key_ortho_err": platos_key.orthogonality_error,
                "haar_random_ortho_err": haar_key.orthogonality_error,
                "unrotated_ortho_err": unrot_key.orthogonality_error,
                "self_graft_max_abs_diff": sg_diff,
                "self_graft_full_recovered": sg_full["n_recovered"],
                "self_graft_full_regressed": sg_full["n_regressed"],
            }
            transform_verif_by_tap[tap_label] = verif_entry
            _write_json_strict(
                tap_cache_file,
                {"tap_sig": tap_sig, "tap_res": tap_res, "verif": verif_entry},
            )

            # Print concise verified summary line
            fm = tap_res["full_multi_ply"]
            all64 = fm["conditions"]["platos_key_all64"]
            haar64 = fm["conditions"]["haar_random_all64"]
            unrot64 = fm["conditions"]["unrotated_identity_all64"]
            top8 = fm["conditions"].get("platos_key_top8_unsupervised_pv")
            print(
                f"    Done {tap_label} ({tap_res['elapsed_sec']:.1f}s) | "
                f"Native={fm['native_baselines']['recipient_native']['rate'] * 100:.2f}% | "
                f"Donor={fm['native_baselines']['donor_native']['rate'] * 100:.2f}% | "
                f"All64 rec={all64['n_recovered']}/{all64['n_native_fail']} "
                f"({(all64['recovery_rate'] or 0.0) * 100:.2f}%), dmg={all64['n_regressed']}/{all64['n_native_pass']} | "
                f"Haar64 rec={haar64['n_recovered']}/{haar64['n_native_fail']} | "
                f"Unrot64 rec={unrot64['n_recovered']}/{unrot64['n_native_fail']}"
                + (
                    f" | Top8 rec={top8['n_recovered']}/{top8['n_native_fail']}, "
                    f"dmg={top8['n_regressed']}/{top8['n_native_pass']}"
                    if top8 is not None
                    else ""
                ),
                flush=True,
            )

            headline_rows.append(
                {
                    "pair": pair_name,
                    "tap": tap_label,
                    "conditions_mode": cond_mode,
                    "full_multi_ply": {
                        "native_acc": fm["native_baselines"]["recipient_native"]["rate"],
                        "donor_acc": fm["native_baselines"]["donor_native"]["rate"],
                        "platos_key_all64_acc": all64["graft_acc"]["rate"],
                        "platos_key_all64_recovery_rate": all64["recovery_rate"],
                        "platos_key_all64_damage_rate": all64["collateral_damage_rate"],
                        "platos_key_all64_net_delta_acc": all64["net_delta_acc"],
                        "platos_key_all64_donor_known_recovery": all64["donor_conditioned"][
                            "donor_known_recovery"
                        ]["rate"],
                        "haar_random_all64_recovery_rate": haar64["recovery_rate"],
                        "unrotated_all64_recovery_rate": unrot64["recovery_rate"],
                        "top8_unsupervised_recovery_rate": (
                            top8["recovery_rate"] if top8 is not None else None
                        ),
                        "top8_unsupervised_damage_rate": (
                            top8["collateral_damage_rate"] if top8 is not None else None
                        ),
                        "top8_unsupervised_net_delta_acc": (
                            top8["net_delta_acc"] if top8 is not None else None
                        ),
                        "p_two_sided_all64_vs_haar": fm["statistical_comparisons"][
                            "all64_vs_haar_random_all64_on_native_fail"
                        ]["p_two_sided"],
                        "p_two_sided_holm_all64_vs_haar": fm["statistical_comparisons"][
                            "all64_vs_haar_random_all64_on_native_fail"
                        ]["p_two_sided_holm"],
                    },
                }
            )

        del recip_model
        gc.collect()

        # Primary tap verification summary at top level (max across taps for strictness)
        verif_top = {
            "platos_key_ortho_err": max(
                v["platos_key_ortho_err"] for v in transform_verif_by_tap.values()
            ),
            "haar_random_ortho_err": max(
                v["haar_random_ortho_err"] for v in transform_verif_by_tap.values()
            ),
            "unrotated_ortho_err": max(
                v["unrotated_ortho_err"] for v in transform_verif_by_tap.values()
            ),
            "self_graft_max_abs_diff": max(
                v["self_graft_max_abs_diff"] for v in transform_verif_by_tap.values()
            ),
            "by_tap": transform_verif_by_tap,
        }

        pair_payload: dict[str, Any] = {
            "experiment": "interp_12_dark_tactics_recovery",
            "schema_version": "dark_tactics_v1",
            "pair_name": pair_name,
            "donor": {
                "tag": d_tag,
                "preset": d_spec["preset"],
                "checkpoint": str(d_spec["checkpoint"]),
                "total_loops": d_spec.get("total_loops"),
            },
            "recipient": {
                "tag": r_tag,
                "preset": r_spec["preset"],
                "checkpoint": str(r_spec["checkpoint"]),
                "total_loops": r_spec.get("total_loops"),
            },
            "unsupervised_selector_source": selector_src,
            "pre_registered_taps": [
                {"donor_tap": dt, "recipient_tap": rt, "conditions_mode": cm}
                for dt, rt, cm in pspec["taps"]
            ],
            "disjointness_audit": disjointness_audit,
            "transform_verification": verif_top,
            "taps": taps_out,
            "elapsed_sec": round(time.perf_counter() - t_pair, 2),
        }

        pair_file = out_root / pspec["filename"]
        _write_json_strict(pair_file, pair_payload)
        print(f"=== Saved {pair_file} ({pair_payload['elapsed_sec']:.1f}s) ===", flush=True)
        pair_reports[pair_name] = {
            "file": str(pair_file),
            "transform_verification": verif_top,
            "elapsed_sec": pair_payload["elapsed_sec"],
        }

    master_summary: dict[str, Any] = {
        "experiment": "interp_12_dark_tactics_recovery",
        "schema_version": "dark_tactics_v1",
        "disjointness_audit": disjointness_audit,
        "extraction_timings": extraction_timings,
        "pairs": pair_reports,
        "headline_table": headline_rows,
        "total_elapsed_sec": round(time.perf_counter() - t_global, 2),
    }
    summary_path = out_root / "dark_tactics_recovery_summary.json"
    _write_json_strict(summary_path, master_summary)
    print(
        f"\n[COMPLETE] Saved master summary to {summary_path} in {master_summary['total_elapsed_sec']:.1f}s",
        flush=True,
    )
    return master_summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="INTERP #12: Dark Tactics Recovery via Plato's Key (Local CPU $0)"
    )
    parser.add_argument(
        "--puzzles-csv",
        type=str,
        default="results/phase3_loop1m_scaled/deepmind_puzzles.csv",
    )
    parser.add_argument(
        "--overlap-json",
        type=str,
        default="results/phase2_step1_kaggle/step1_results/chesspos64_puzzle_overlap.json",
    )
    parser.add_argument("--val-shard", type=str, default="/tmp/val_shard.bin")
    parser.add_argument("--calib-cache-dir", type=str, default="/tmp/plato_cache")
    parser.add_argument(
        "--calib-cache-1m-dir",
        type=str,
        default="results/phase3_platos_key_v2/cache",
    )
    parser.add_argument(
        "--work-cache-dir",
        type=str,
        default="results/phase5_interp12_dark_tactics/cache",
    )
    parser.add_argument(
        "--scale50m-ckpt",
        type=str,
        default="checkpoints/prod_scale_50m/scale_50m.safetensors",
    )
    parser.add_argument(
        "--loop50m-ckpt",
        type=str,
        default="checkpoints/prod_loop_50m/loop_50m.safetensors",
    )
    parser.add_argument(
        "--loop1m-ckpt",
        type=str,
        default="checkpoints/prod_loop_1m/loop_1m.safetensors",
    )
    parser.add_argument("--scale50m-preset", type=str, default="scale_50m")
    parser.add_argument("--loop50m-preset", type=str, default="loop_50m")
    parser.add_argument("--loop1m-preset", type=str, default="loop_1m")
    parser.add_argument("--loop50m-loops", type=int, default=8)
    parser.add_argument("--loop1m-loops", type=int, default=8)
    parser.add_argument("--n-fit", type=int, default=500)
    parser.add_argument("--n-puzzles", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--calib-seed", type=int, default=42)
    parser.add_argument("--k-squares", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--pairs",
        type=str,
        default="loop50m_to_loop1m,dense50m_to_loop1m,dense50m_to_loop50m",
    )
    parser.add_argument("--random-seeds-50m", type=str, default="0,1,2")
    parser.add_argument("--random-seeds-1m", type=str, default="0,1,2,3,4")
    parser.add_argument("--ridge-lambda", type=float, default=1e-2)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/phase5_interp12_dark_tactics",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    selected_pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    unknown = [p for p in selected_pairs if p not in DEFAULT_PAIR_SPECS]
    if unknown:
        raise ValueError(f"Unknown pair names {unknown}; valid: {sorted(DEFAULT_PAIR_SPECS)}")

    model_specs = {
        "scale_50m": {
            "checkpoint": args.scale50m_ckpt,
            "preset": args.scale50m_preset,
            "total_loops": None,
        },
        "loop_50m": {
            "checkpoint": args.loop50m_ckpt,
            "preset": args.loop50m_preset,
            "total_loops": int(args.loop50m_loops),
        },
        "loop_1m": {
            "checkpoint": args.loop1m_ckpt,
            "preset": args.loop1m_preset,
            "total_loops": int(args.loop1m_loops),
        },
    }

    calib_dirs = [Path(args.calib_cache_dir), Path(args.calib_cache_1m_dir)]
    run_dark_tactics_experiment(
        puzzles_csv=args.puzzles_csv,
        overlap_json=args.overlap_json if args.overlap_json else None,
        val_shard=args.val_shard,
        calib_cache_dirs=calib_dirs,
        work_cache_dir=args.work_cache_dir,
        output_dir=args.output_dir,
        model_specs=model_specs,
        pair_specs=DEFAULT_PAIR_SPECS,
        selected_pairs=selected_pairs,
        n_fit=args.n_fit,
        n_puzzles=args.n_puzzles,
        seed=args.seed,
        calib_seed=args.calib_seed,
        k_squares=args.k_squares,
        random_seeds_50m=_parse_int_list(args.random_seeds_50m),
        random_seeds_1m=_parse_int_list(args.random_seeds_1m),
        batch_size=args.batch_size,
        threads=args.threads,
        device=args.device,
        ridge_lambda=args.ridge_lambda,
    )


if __name__ == "__main__":
    main()
