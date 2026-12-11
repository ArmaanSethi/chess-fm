#!/usr/bin/env python3
"""INTERP #34 Local CPU Runner ($0.00): The Half-Life of a Transplanted Thought.

Tests the Continuation-Loop Wash-Out Law predicted by INTERP #33 on
``Loop-50M PLN (R=12)`` by holding total depth fixed at ``R = 12`` and sweeping
injection depth ``r_graft in [2, 4, 6, 8, 10, 12]`` (continuation loops
``k_rem = 12 - r_graft in [10, 8, 6, 4, 2, 0]``) at ``alpha = 0.6`` on the exact
300 live MCTS-256 contested positions & 250 disjoint calibration FEN4s from
INTERP #33 (``overlap_count == 0``).

Measurements:
  1. Exact Procrustes ``Dense-58M L12 -> Loop-50M PLN r_graft`` alignment
     (``ortho_err < 1e-12``, held-out ``R^2``, cosine) at every ``r_graft``.
  2. Policy ACPL & Gap Recovery % + paired permutation tests vs Native
     ``PLN R=12``, vs ``Dense-58M``, vs ``r_graft = 4``, and vs 3-seed Haar
     control at optimal ``r*``.
  3. Value-head preservation (WDL & HL-Gauss Brier) at every ``r_graft``.
  4. Thought Half-Life ``tau_half`` via direct latent perturbation norm decay
     ``||h_graft(r) - h_native(r)||_2 / ||h_graft(r_graft) - h_native(r_graft)||_2``
     and legal-move policy KL ``KL(p_graft(r) || p_native(r))`` for
     ``r_graft in (2, 4)`` across ``r = r_graft..12``.

Reuses ``Dense-58M`` states and SF-17.1 ``d=10`` caches from INTERP #33 / #32.
Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase22_interp34/interp34_report.json``
  - ``results/phase22_interp34/interp34_summary.json``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.interp.interp22 import default_checkpoint_specs, load_checkpoint_from_spec
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import decode_top1_legal_move, legal_move_mask
from chessfm.interp.interp32 import (
    CP_CLIP,
    PHASES,
    _evaluate_value_head_metrics,
    _summarize_cp_losses,
    canonical_fen4,
    hl_gauss_logits_to_expected_score,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    wdl_logits_to_expected_score,
)
from chessfm.interp.interp34 import (
    DEFAULT_ALPHA,
    DEFAULT_DECAY_INJECT_RS,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    DEFAULT_R_GRAFTS,
    DEFAULT_TOTAL_LOOPS,
    build_compact_interp34_summary,
    compute_legal_policy_kl,
    evaluate_depth_sweep,
    fit_and_eval_alignment_pair,
    select_disjoint_calibration_fen4s,
    summarize_decay_trajectory,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase22_interp34"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"
INTERP33_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache"

PLN_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c1/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c2/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c3/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c4/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c5/p15_h2h_mcts256_results/h2h_match.pgn",
)

# Exact same seed pool as INTERP #33 so the 250 calibration FEN4s are bit-for-bit identical.
CALIB_SEED_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp32/cache/sf171_d10_fen4_cache.json",
    "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
    "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
    "results/phase18_interp24/cache/sf171_d10_fen4_cache.json",
)

EXTRA_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp33/cache/sf171_d10_fen4_cache.json",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _save_arm_cache(arm_key: str, arm: dict[str, Any]) -> None:
    ARMS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "wdl_expected": [float(x) for x in arm["wdl_expected"]],
        "hl_expected": [float(x) for x in arm["hl_expected"]],
        "top1_moves_uci": list(arm["top1_moves_uci"]),
        "post_fen4_list": list(arm["post_fen4_list"]),
        "post_fens": dict(arm["post_fens"]),
    }
    _atomic_write_json(ARMS_CACHE_DIR / f"{arm_key}.json", payload)


def _load_arm_cache(arm_key: str, *, alt_dir: Path | None = None) -> dict[str, Any] | None:
    for base in (ARMS_CACHE_DIR, alt_dir):
        if base is None:
            continue
        path = base / f"{arm_key}.json"
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {
                "wdl_expected": np.asarray(raw["wdl_expected"], dtype=np.float64),
                "hl_expected": np.asarray(raw["hl_expected"], dtype=np.float64),
                "top1_moves_uci": list(raw["top1_moves_uci"]),
                "post_fen4_list": list(raw["post_fen4_list"]),
                "post_fens": dict(raw["post_fens"]),
            }
    return None


def _resolve_sf171_binary(cli_sf_bin: str | None) -> Path:
    if cli_sf_bin and cli_sf_bin.strip():
        return Path(cli_sf_bin.strip())
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    candidates = (
        Path(tempfile.gettempdir())
        / "stockfish_17_1"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT
        / "results"
        / "phase5_onnx_parity"
        / "sf171_bin"
        / "extracted"
        / "stockfish"
        / "stockfish-ubuntu-x86-64-avx2",
        REPO_ROOT / "bin" / "stockfish-17.1",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _detect_sf_version(sf_bin: Path) -> str:
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    try:
        name = str(eng.id.get("name", ""))
        if "17.1" not in name:
            raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
        return name
    finally:
        eng.quit()


def _sf_eval_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    sf_bin, depth, hash_mb, items = args
    eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
    try:
        name = str(eng.id.get("name", ""))
        if "17.1" not in name:
            raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
        eng.configure({"Threads": 1, "Hash": int(hash_mb)})
        out: dict[str, float] = {}
        limit = chess.engine.Limit(depth=int(depth))
        for fen4, full_fen in items:
            board = chess.Board(full_fen)
            if board.is_checkmate():
                out[fen4] = -CP_CLIP if board.turn == chess.WHITE else CP_CLIP
                continue
            if board.is_stalemate() or board.is_insufficient_material():
                out[fen4] = 0.0
                continue
            info = eng.analyse(board, limit)
            score = info["score"].white()
            cp = score.score(mate_score=int(CP_CLIP))
            out[fen4] = float(max(-CP_CLIP, min(CP_CLIP, float(cp if cp is not None else 0.0))))
        return out
    finally:
        eng.quit()


def _evaluate_missing_fens(
    unique_fens: dict[str, str],
    sf_cache: dict[str, float],
    local_cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int = 32,
) -> int:
    missing = [(k, v) for k, v in unique_fens.items() if k not in sf_cache]
    print(
        f"[INTERP #34] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
        f"{len(unique_fens) - len(missing)} cached, {len(missing)} to eval (workers={workers})",
        flush=True,
    )
    if not missing:
        return 0
    t0 = time.perf_counter()
    newly_evaluated: dict[str, float] = {}
    if workers <= 1 or len(missing) < 24:
        res = _sf_eval_chunk((str(sf_bin), depth, hash_mb, missing))
        sf_cache.update(res)
        newly_evaluated.update(res)
    else:
        n_chunks = max(workers * 4, 8)
        chunk_size = max(1, (len(missing) + n_chunks - 1) // n_chunks)
        tasks = [
            (str(sf_bin), depth, hash_mb, missing[i : i + chunk_size])
            for i in range(0, len(missing), chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_sf_eval_chunk, tasks):
                sf_cache.update(res)
                newly_evaluated.update(res)
    existing_local = (
        json.loads(local_cache_path.read_text(encoding="utf-8"))
        if local_cache_path.exists()
        else {}
    )
    existing_local.update(newly_evaluated)
    _atomic_write_json(local_cache_path, existing_local)
    print(
        f"[INTERP #34] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return len(missing)


def _load_dense_states(
    specs: dict[str, Any],
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Load cached Dense-58M L12 states & outputs from INTERP #33 (or extract if absent)."""
    for cand in (
        INTERP33_CACHE_DIR / "dense_states_and_outputs.npz",
        CACHE_DIR / "dense_states_and_outputs.npz",
    ):
        if cand.exists():
            data = np.load(cand)
            h_cal = data["h_cal"].astype(np.float64)
            h_ev = data["h_ev"].astype(np.float64)
            if h_cal.shape[0] == x_calib.shape[0] and h_ev.shape[0] == x_eval.shape[0]:
                print(f"[INTERP #34] Reused cached Dense-58M states from {cand.name}.", flush=True)
                return (
                    h_cal,
                    h_ev,
                    {
                        "policy_logits": data["policy_logits"].astype(np.float64),
                        "wdl_logits": data["wdl_logits"].astype(np.float64),
                        "hl_gauss_logits": data["hl_gauss_logits"].astype(np.float64),
                    },
                )

    t0 = time.perf_counter()
    dense_model = load_checkpoint_from_spec(
        specs["prod_scale_50m"], REPO_ROOT, device="cpu", strict=True
    )
    h_cal_chunks: list[np.ndarray] = []
    h_ev_chunks: list[np.ndarray] = []
    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            h = dense_model.embedder(xb)
            for i in range(12):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            h_cal_chunks.append(h.numpy().astype(np.float32))
        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            h = dense_model.embedder(xb)
            for i in range(12):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            h_ev_chunks.append(h.numpy().astype(np.float32))
            for i in range(12, len(dense_model.blocks)):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            out = dense_model.heads(dense_model.final_norm(h))
            pol_chunks.append(out["policy_logits"].numpy().astype(np.float32))
            wdl_chunks.append(out["wdl_logits"].numpy().astype(np.float32))
            hl_chunks.append(out["hl_gauss_logits"].numpy().astype(np.float32))
    del dense_model

    h_cal_arr = np.concatenate(h_cal_chunks, axis=0)
    h_ev_arr = np.concatenate(h_ev_chunks, axis=0)
    pol_arr = np.concatenate(pol_chunks, axis=0)
    wdl_arr = np.concatenate(wdl_chunks, axis=0)
    hl_arr = np.concatenate(hl_chunks, axis=0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / "dense_states_and_outputs.npz",
        h_cal=h_cal_arr,
        h_ev=h_ev_arr,
        policy_logits=pol_arr,
        wdl_logits=wdl_arr,
        hl_gauss_logits=hl_arr,
    )
    print(f"[INTERP #34] Extracted Dense-58M in {time.perf_counter() - t0:.1f}s.", flush=True)
    return (
        h_cal_arr.astype(np.float64),
        h_ev_arr.astype(np.float64),
        {
            "policy_logits": pol_arr.astype(np.float64),
            "wdl_logits": wdl_arr.astype(np.float64),
            "hl_gauss_logits": hl_arr.astype(np.float64),
        },
    )


def _extract_pln_all_loops(
    pln_model: Any,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    r_grafts: tuple[int, ...] = DEFAULT_R_GRAFTS,
    total_loops: int = DEFAULT_TOTAL_LOOPS,
    need_all_eval_loops: bool = True,
    batch_size: int = 64,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    torch.Tensor,
    dict[int, np.ndarray],
    dict[str, np.ndarray],
]:
    """Extract PLN states for ``r_grafts`` on calib and ``r=2..total_loops`` on eval."""
    compact_cache = CACHE_DIR / "pln_rgraft_states.npz"
    if not need_all_eval_loops and compact_cache.exists():
        data = np.load(compact_cache)
        print("[INTERP #34] Loaded cached Loop-50M PLN r_graft states.", flush=True)
        h_cal_out = {r: data[f"h_cal_{r}"].astype(np.float64) for r in r_grafts}
        h_ev_out = {r: data[f"h_ev_{r}"].astype(np.float64) for r in r_grafts}
        e_ev_out = torch.from_numpy(data["e_ev"].astype(np.float32))
        native_r12_out = {
            "policy_logits": data["policy_logits"].astype(np.float64),
            "wdl_logits": data["wdl_logits"].astype(np.float64),
            "hl_gauss_logits": data["hl_gauss_logits"].astype(np.float64),
        }
        return (
            h_cal_out,
            h_ev_out,
            e_ev_out,
            {total_loops: native_r12_out["policy_logits"]},
            native_r12_out,
        )

    t0 = time.perf_counter()
    r_graft_set = set(r_grafts)
    eval_rs = list(range(2, total_loops + 1)) if need_all_eval_loops else list(r_grafts)
    eval_r_set = set(eval_rs)
    h_cal_by_r: dict[int, list[np.ndarray]] = {r: [] for r in r_grafts}
    h_ev_by_r: dict[int, list[np.ndarray]] = {r: [] for r in eval_rs}
    native_pol_by_r: dict[int, list[np.ndarray]] = (
        {r: [] for r in eval_rs} if need_all_eval_loops else {total_loops: []}
    )
    e_ev_chunks: list[np.ndarray] = []
    final_wdl_chunks: list[np.ndarray] = []
    final_hl_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            e = pln_model.forward_prelude(xb)
            h = e
            for loop_i in range(total_loops):
                h = pln_model.forward_core_step(h, e, loop_idx=loop_i)
                r = loop_i + 1
                if r in r_graft_set:
                    h_cal_by_r[r].append(h.numpy().astype(np.float32))

        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            e = pln_model.forward_prelude(xb)
            e_ev_chunks.append(e.numpy().astype(np.float32))
            h = e
            for loop_i in range(total_loops):
                h = pln_model.forward_core_step(h, e, loop_idx=loop_i)
                r = loop_i + 1
                if r in eval_r_set:
                    h_ev_by_r[r].append(h.numpy().astype(np.float32))
                if (need_all_eval_loops and r >= 2) or r == total_loops:
                    out_r = pln_model.forward_coda(h)
                    native_pol_by_r[r].append(out_r["policy_logits"].numpy().astype(np.float32))
                    if r == total_loops:
                        final_wdl_chunks.append(out_r["wdl_logits"].numpy().astype(np.float32))
                        final_hl_chunks.append(out_r["hl_gauss_logits"].numpy().astype(np.float32))

    h_cal_f32 = {r: np.concatenate(chunks, axis=0) for r, chunks in h_cal_by_r.items()}
    h_ev_f32 = {r: np.concatenate(chunks, axis=0) for r, chunks in h_ev_by_r.items()}
    pol_by_r_f32 = {r: np.concatenate(chunks, axis=0) for r, chunks in native_pol_by_r.items()}
    e_ev_f32 = np.concatenate(e_ev_chunks, axis=0)
    wdl_f32 = np.concatenate(final_wdl_chunks, axis=0)
    hl_f32 = np.concatenate(final_hl_chunks, axis=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, np.ndarray] = {
        "e_ev": e_ev_f32,
        "policy_logits": pol_by_r_f32[total_loops],
        "wdl_logits": wdl_f32,
        "hl_gauss_logits": hl_f32,
    }
    for r in r_grafts:
        save_dict[f"h_cal_{r}"] = h_cal_f32[r]
        save_dict[f"h_ev_{r}"] = h_ev_f32[r]
    np.savez(compact_cache, **save_dict)

    h_cal_out = {r: arr.astype(np.float64) for r, arr in h_cal_f32.items()}
    h_ev_out = {r: arr.astype(np.float64) for r, arr in h_ev_f32.items()}
    pol_by_r_out = {r: arr.astype(np.float64) for r, arr in pol_by_r_f32.items()}
    native_r12_out = {
        "policy_logits": pol_by_r_out[total_loops],
        "wdl_logits": wdl_f32.astype(np.float64),
        "hl_gauss_logits": hl_f32.astype(np.float64),
    }
    print(
        f"[INTERP #34] Extracted Loop-50M PLN native states (r=1..{total_loops}, "
        f"all_loops={need_all_eval_loops}) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return h_cal_out, h_ev_out, torch.from_numpy(e_ev_f32), pol_by_r_out, native_r12_out


def _run_graft_and_optional_decay(
    pln_model: Any,
    e_eval: torch.Tensor,
    h_dense_eval: np.ndarray,
    h_pln_eval_by_r: dict[int, np.ndarray],
    native_pol_by_r: dict[int, np.ndarray],
    key: PlatosKeyTransform | None,
    *,
    alpha: float,
    r_graft: int,
    total_loops: int,
    track_decay: bool,
    positions: list[dict[str, Any]],
    legal_indices: list[np.ndarray],
    dense_moves: list[str],
    batch_size: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    """Graft at ``r_graft`` and continue ``r_graft -> total_loops``, optionally tracking decay."""
    h_native_r0 = h_pln_eval_by_r[r_graft]
    if key is None or float(alpha) == 0.0:
        h_start = h_native_r0.astype(np.float32)
    else:
        mapped = np.asarray(key.transform(h_dense_eval), dtype=np.float64)
        h_start = ((1.0 - float(alpha)) * h_native_r0 + float(alpha) * mapped).astype(np.float32)

    n = h_start.shape[0]
    per_loop_abs_norms: dict[int, list[np.ndarray]] = (
        {r: [] for r in range(r_graft, total_loops + 1)} if track_decay else {}
    )
    per_loop_pol_logits: dict[int, list[np.ndarray]] = (
        {r: [] for r in range(r_graft, total_loops + 1)} if track_decay else {}
    )

    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            eb = e_eval[start:end]

            if track_decay:
                diff0 = h.numpy().astype(np.float64) - h_pln_eval_by_r[r_graft][start:end]
                per_loop_abs_norms[r_graft].append(
                    np.linalg.norm(diff0.reshape(end - start, -1), axis=1)
                )
                out0 = pln_model.forward_coda(h)
                per_loop_pol_logits[r_graft].append(
                    out0["policy_logits"].numpy().astype(np.float64)
                )

            for loop_i in range(r_graft, total_loops):
                h = pln_model.forward_core_step(h, eb, loop_idx=loop_i)
                r = loop_i + 1
                if track_decay:
                    diff_r = h.numpy().astype(np.float64) - h_pln_eval_by_r[r][start:end]
                    per_loop_abs_norms[r].append(
                        np.linalg.norm(diff_r.reshape(end - start, -1), axis=1)
                    )
                    out_r = pln_model.forward_coda(h)
                    per_loop_pol_logits[r].append(out_r["policy_logits"].numpy().astype(np.float64))
                    if r == total_loops:
                        pol_chunks.append(out_r["policy_logits"].numpy().astype(np.float64))
                        wdl_chunks.append(out_r["wdl_logits"].numpy().astype(np.float64))
                        hl_chunks.append(out_r["hl_gauss_logits"].numpy().astype(np.float64))

            if not track_decay or r_graft == total_loops:
                out_f = pln_model.forward_coda(h)
                pol_chunks.append(out_f["policy_logits"].numpy().astype(np.float64))
                wdl_chunks.append(out_f["wdl_logits"].numpy().astype(np.float64))
                hl_chunks.append(out_f["hl_gauss_logits"].numpy().astype(np.float64))

    final_out = {
        "policy_logits": np.concatenate(pol_chunks, axis=0),
        "wdl_logits": np.concatenate(wdl_chunks, axis=0),
        "hl_gauss_logits": np.concatenate(hl_chunks, axis=0),
    }

    decay_summary: dict[str, Any] | None = None
    if track_decay:
        abs_by_r = {r: np.concatenate(chunks, axis=0) for r, chunks in per_loop_abs_norms.items()}
        norm0 = np.maximum(abs_by_r[r_graft], 1e-12)
        rel_by_r = {r: abs_by_r[r] / norm0 for r in abs_by_r}
        kl_by_r: dict[int, np.ndarray] = {}
        agree_nat_by_r: dict[int, float] = {}
        agree_den_by_r: dict[int, float] = {}
        for r in range(r_graft, total_loops + 1):
            graft_pol_r = np.concatenate(per_loop_pol_logits[r], axis=0)
            nat_pol_r = native_pol_by_r[r]
            kl_by_r[r] = compute_legal_policy_kl(graft_pol_r, nat_pol_r, legal_indices)
            g_moves = [
                decode_top1_legal_move(graft_pol_r[i], chess.Board(str(positions[i]["full_fen"])))
                for i in range(n)
            ]
            n_moves = [
                decode_top1_legal_move(nat_pol_r[i], chess.Board(str(positions[i]["full_fen"])))
                for i in range(n)
            ]
            agree_nat_by_r[r] = float(
                sum(1 for a, b in zip(g_moves, n_moves, strict=True) if a == b) / n
            )
            agree_den_by_r[r] = float(
                sum(1 for a, b in zip(g_moves, dense_moves, strict=True) if a == b) / n
            )
        decay_summary = summarize_decay_trajectory(
            r_graft=r_graft,
            total_loops=total_loops,
            per_loop_rel_norms=rel_by_r,
            per_loop_abs_norms=abs_by_r,
            per_loop_policy_kl=kl_by_r,
            per_loop_agree_native=agree_nat_by_r,
            per_loop_agree_dense=agree_den_by_r,
        )

    return final_out, decay_summary


def _decode_outputs(
    outputs: dict[str, np.ndarray],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    pol_logits = outputs["policy_logits"]
    wdl_expected = wdl_logits_to_expected_score(outputs["wdl_logits"])
    hl_expected = hl_gauss_logits_to_expected_score(outputs["hl_gauss_logits"])

    top1_moves: list[str] = []
    post_fen4s: list[str] = []
    post_fens: dict[str, str] = {}
    for i, pos in enumerate(positions):
        board = chess.Board(str(pos["full_fen"]))
        mv_uci = decode_top1_legal_move(pol_logits[i], board, flipped=True)
        top1_moves.append(mv_uci)
        board.push(chess.Move.from_uci(mv_uci))
        pf_full = board.fen()
        pf4 = canonical_fen4(pf_full)
        post_fen4s.append(pf4)
        if pf4 not in post_fens:
            post_fens[pf4] = pf_full

    return {
        "wdl_expected": wdl_expected,
        "hl_expected": hl_expected,
        "top1_moves_uci": top1_moves,
        "post_fen4_list": post_fen4s,
        "post_fens": post_fens,
    }


def _attach_cp_losses(
    arm: dict[str, Any],
    positions: list[dict[str, Any]],
    sf_cache: dict[str, float],
) -> None:
    losses = np.empty(len(positions), dtype=np.float64)
    for i, pos in enumerate(positions):
        sign = 1.0 if bool(pos["turn_is_white"]) else -1.0
        v_before_m = max(-CP_CLIP, min(CP_CLIP, sign * float(pos["sf_cp_white"])))
        pf4 = arm["post_fen4_list"][i]
        v_after_m = max(-CP_CLIP, min(CP_CLIP, sign * float(sf_cache[pf4])))
        losses[i] = max(0.0, v_before_m - v_after_m)
    arm["top1_cp_loss"] = losses


def _summarize_native_arm(
    arm: dict[str, Any],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    phases = [str(p["phase"]) for p in positions]
    target_prob = np.array([float(p["sf_win_prob_mover"]) for p in positions], dtype=np.float64)
    sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in positions], dtype=np.float64)
    cp = np.asarray(arm["top1_cp_loss"], dtype=np.float64)
    n = int(cp.size)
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
                arm["wdl_expected"], target_prob, sf_cp_mover, phases
            ),
            "hl_gauss_value": _evaluate_value_head_metrics(
                arm["hl_expected"], target_prob, sf_cp_mover, phases
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #34 local CPU analysis ($0.00).")
    parser.add_argument("--n-calib", type=int, default=DEFAULT_N_CALIB)
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=34)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #34] Starting | Stockfish={sf_version} | alpha={args.alpha}", flush=True)

    # 1. Load calibration seed SF cache (identical pool to INTERP #33 for bit-exact 250 calib FEN4s)
    calib_seed_sf_cache: dict[str, float] = {}
    seed_hits_by_file: dict[str, int] = {}
    for rel in CALIB_SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            added = 0
            for k, v in raw.items():
                if k not in calib_seed_sf_cache:
                    calib_seed_sf_cache[str(k)] = float(v)
                    added += 1
            seed_hits_by_file[rel] = added

    # 2. Reconstruct exact 300 eval positions (seed=32) & 250 disjoint calibration FEN4s (seed=33)
    pln_paths = [REPO_ROOT / p for p in PLN_PGN_REL_PATHS]
    pln_games, _ = parse_h2h_pgns(pln_paths, arm_a_token="loop_50m_pln", arm_b_token="scale_50m")
    eval_positions = sample_phase_stratified_contested_positions(
        pln_games,
        calib_seed_sf_cache,
        n_total=int(args.n_probe),
        seed=32,
    )
    eval_fen4s = [str(p["fen4"]) for p in eval_positions]
    eval_phase_counts = {ph: sum(1 for p in eval_positions if p["phase"] == ph) for ph in PHASES}

    calib_info = select_disjoint_calibration_fen4s(
        list(calib_seed_sf_cache.keys()),
        eval_fen4s,
        n_calib=int(args.n_calib),
        seed=33,  # Exact same seed as INTERP #33
    )
    calib_fen4s: list[str] = calib_info["calib_fen4s"]
    assert calib_info["overlap_count"] == 0

    # Merge INTERP #33 + local INTERP #34 SF caches AFTER calib selection
    sf_cache: dict[str, float] = dict(calib_seed_sf_cache)
    for rel in EXTRA_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            added = 0
            for k, v in raw.items():
                if k not in sf_cache:
                    sf_cache[str(k)] = float(v)
                    added += 1
            seed_hits_by_file[rel] = added

    local_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    if local_cache_path.exists():
        raw = json.loads(local_cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            sf_cache[str(k)] = float(v)

    x_calib = torch.from_numpy(
        np.stack([encode_fen_mode0(f"{f4} 0 1", flip_if_black=True) for f4 in calib_fen4s], axis=0)
    ).float()
    x_eval = torch.from_numpy(
        np.stack(
            [encode_fen_mode0(str(p["full_fen"]), flip_if_black=True) for p in eval_positions],
            axis=0,
        )
    ).float()
    legal_indices = [
        np.flatnonzero(legal_move_mask(chess.Board(str(p["full_fen"])), flipped=True))
        for p in eval_positions
    ]

    specs = {s.model_id: s for s in default_checkpoint_specs()}

    # 3. Dense-58M L12 states & outputs (reused from INTERP #33 cache -> 0s!)
    h_dense_cal, h_dense_ev, dense_out = _load_dense_states(
        specs, x_calib, x_eval, batch_size=int(args.batch_size)
    )
    dense_arm = _load_arm_cache("dense_58m", alt_dir=INTERP33_CACHE_DIR / "arms")
    if dense_arm is None:
        dense_arm = _decode_outputs(dense_out, eval_positions)
    _save_arm_cache("dense_58m", dense_arm)
    dense_moves = list(dense_arm["top1_moves_uci"])

    # 4. Load Loop-50M PLN and extract all loop states r=1..12
    need_all_eval_loops = any(
        not (CACHE_DIR / f"decay_r{r}.json").exists() for r in DEFAULT_DECAY_INJECT_RS
    )
    pln_model = load_checkpoint_from_spec(
        specs["prod_loop_50m_pln"], REPO_ROOT, device="cpu", strict=True
    )
    h_pln_cal_by_r, h_pln_ev_by_r, e_pln_ev, native_pol_by_r, pln_nat_out = _extract_pln_all_loops(
        pln_model,
        x_calib,
        x_eval,
        r_grafts=DEFAULT_R_GRAFTS,
        total_loops=DEFAULT_TOTAL_LOOPS,
        need_all_eval_loops=need_all_eval_loops,
        batch_size=int(args.batch_size),
    )

    pln_nat_arm = _load_arm_cache("pln_native", alt_dir=INTERP33_CACHE_DIR / "arms")
    if pln_nat_arm is None:
        pln_nat_arm = _decode_outputs(pln_nat_out, eval_positions)
    _save_arm_cache("pln_native", pln_nat_arm)

    # Identity graft check at r_graft=8 (alpha=0.0 must match native R=12 exactly)
    id_out, _ = _run_graft_and_optional_decay(
        pln_model,
        e_pln_ev[:8],
        h_dense_ev[:8],
        {r: v[:8] for r, v in h_pln_ev_by_r.items()},
        {r: v[:8] for r, v in native_pol_by_r.items()},
        None,
        alpha=0.0,
        r_graft=8,
        total_loops=DEFAULT_TOTAL_LOOPS,
        track_decay=False,
        positions=eval_positions[:8],
        legal_indices=legal_indices[:8],
        dense_moves=dense_moves[:8],
        batch_size=8,
    )
    id_max_diff = float(np.max(np.abs(id_out["policy_logits"] - pln_nat_out["policy_logits"][:8])))
    if id_max_diff > 1e-4:
        raise RuntimeError(f"PLN identity graft mismatch at r=8: max_abs_diff={id_max_diff}")
    print(
        f"[INTERP #34] Identity graft check (r=8, alpha=0): max_abs_diff={id_max_diff:.2e}",
        flush=True,
    )

    # 5. Fit Procrustes & 3-seed Haar keys at every r_graft in [2, 4, 6, 8, 10, 12]
    depth_alignments: dict[int, dict[str, Any]] = {}
    pk_by_r: dict[int, PlatosKeyTransform] = {}
    haar_keys_by_r: dict[int, list[PlatosKeyTransform]] = {}

    for r_graft in DEFAULT_R_GRAFTS:
        align, pk, haar_keys = fit_and_eval_alignment_pair(
            h_dense_cal,
            h_pln_cal_by_r[r_graft],
            h_dense_ev,
            h_pln_ev_by_r[r_graft],
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        assert float(align["procrustes"]["ortho_err"]) < 1e-12
        depth_alignments[r_graft] = align
        pk_by_r[r_graft] = pk
        haar_keys_by_r[r_graft] = haar_keys
        print(
            f"[INTERP #34] Align r={r_graft:2d} (k_rem={12 - r_graft:2d}): "
            f"ortho_err={align['procrustes']['ortho_err']:.2e} | "
            f"heldout_R2={align['procrustes']['heldout_r2']:.4f} | "
            f"cos={align['procrustes']['heldout_cosine']:.4f}",
            flush=True,
        )

    # 6. Run depth sweep at alpha=0.6 + decay trajectory tracking for r_graft in (2, 4)
    depth_arms: dict[int, dict[str, Any]] = {}
    decay_trajectories: dict[str, dict[str, Any]] = {}

    for r_graft in DEFAULT_R_GRAFTS:
        arm_key = f"pln_proc_r{r_graft}_a{args.alpha:.1f}"
        track_decay = r_graft in DEFAULT_DECAY_INJECT_RS
        decay_cache_path = CACHE_DIR / f"decay_r{r_graft}.json"

        cached_arm = _load_arm_cache(arm_key)
        cached_decay = (
            json.loads(decay_cache_path.read_text(encoding="utf-8"))
            if (track_decay and decay_cache_path.exists())
            else None
        )
        if cached_arm is not None and (not track_decay or cached_decay is not None):
            depth_arms[r_graft] = cached_arm
            if track_decay and cached_decay is not None:
                decay_trajectories[f"r_graft_{r_graft}"] = cached_decay
            print(f"[INTERP #34] Loaded cached {arm_key}.", flush=True)
            continue

        t_r = time.perf_counter()
        out, decay_res = _run_graft_and_optional_decay(
            pln_model,
            e_pln_ev,
            h_dense_ev,
            h_pln_ev_by_r,
            native_pol_by_r,
            pk_by_r[r_graft],
            alpha=float(args.alpha),
            r_graft=r_graft,
            total_loops=DEFAULT_TOTAL_LOOPS,
            track_decay=track_decay,
            positions=eval_positions,
            legal_indices=legal_indices,
            dense_moves=dense_moves,
            batch_size=int(args.batch_size),
        )
        arm = _decode_outputs(out, eval_positions)
        _save_arm_cache(arm_key, arm)
        depth_arms[r_graft] = arm
        if track_decay and decay_res is not None:
            _atomic_write_json(decay_cache_path, decay_res)
            decay_trajectories[f"r_graft_{r_graft}"] = decay_res
        print(
            f"[INTERP #34] {arm_key} (k_rem={12 - r_graft}, decay={track_decay}) done in "
            f"{time.perf_counter() - t_r:.1f}s.",
            flush=True,
        )

    # 7. Evaluate missing SF-17.1 d=10 post-move FEN4s for depth sweep to identify optimal r*
    sweep_post_fens: dict[str, str] = {}
    for arm in [dense_arm, pln_nat_arm, *depth_arms.values()]:
        sweep_post_fens.update(arm["post_fens"])
    n_new_sf_1 = _evaluate_missing_fens(
        sweep_post_fens,
        sf_cache,
        local_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )

    _attach_cp_losses(dense_arm, eval_positions, sf_cache)
    _attach_cp_losses(pln_nat_arm, eval_positions, sf_cache)
    for r_graft in DEFAULT_R_GRAFTS:
        _attach_cp_losses(depth_arms[r_graft], eval_positions, sf_cache)

    best_r = min(DEFAULT_R_GRAFTS, key=lambda r: float(np.mean(depth_arms[r]["top1_cp_loss"])))
    best_acpl = float(np.mean(depth_arms[best_r]["top1_cp_loss"]))
    print(
        f"[INTERP #34] Optimal r* = {best_r} (k_rem={12 - best_r}, ACPL={best_acpl:.2f} cp). "
        f"Running 3-seed Haar control at r*={best_r}...",
        flush=True,
    )

    # 8. Run 3-seed Haar control at optimal r*
    haar_at_best_r_arms: dict[int, dict[str, Any]] = {}
    for hseed, hkey in zip(DEFAULT_HAAR_SEEDS, haar_keys_by_r[best_r], strict=True):
        h_arm_key = f"pln_haar_r{best_r}_s{hseed}_a{args.alpha:.1f}"
        cached_h = _load_arm_cache(h_arm_key)
        if cached_h is not None:
            haar_at_best_r_arms[hseed] = cached_h
            print(f"[INTERP #34] Loaded cached {h_arm_key}.", flush=True)
            continue
        t_h = time.perf_counter()
        out_h, _ = _run_graft_and_optional_decay(
            pln_model,
            e_pln_ev,
            h_dense_ev,
            h_pln_ev_by_r,
            native_pol_by_r,
            hkey,
            alpha=float(args.alpha),
            r_graft=best_r,
            total_loops=DEFAULT_TOTAL_LOOPS,
            track_decay=False,
            positions=eval_positions,
            legal_indices=legal_indices,
            dense_moves=dense_moves,
            batch_size=int(args.batch_size),
        )
        arm_h = _decode_outputs(out_h, eval_positions)
        _save_arm_cache(h_arm_key, arm_h)
        haar_at_best_r_arms[hseed] = arm_h
        print(
            f"[INTERP #34] {h_arm_key} done in {time.perf_counter() - t_h:.1f}s.",
            flush=True,
        )

    del pln_model, e_pln_ev

    haar_post_fens: dict[str, str] = {}
    for arm_h in haar_at_best_r_arms.values():
        haar_post_fens.update(arm_h["post_fens"])
    n_new_sf_2 = _evaluate_missing_fens(
        haar_post_fens,
        sf_cache,
        local_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )
    for hseed in DEFAULT_HAAR_SEEDS:
        _attach_cp_losses(haar_at_best_r_arms[hseed], eval_positions, sf_cache)

    # 9. Full statistical evaluation & sanitized report output
    natives_report = {
        "dense_58m": _summarize_native_arm(dense_arm, eval_positions),
        "loop_50m_pln_r12": _summarize_native_arm(pln_nat_arm, eval_positions),
    }

    sweep_results = evaluate_depth_sweep(
        positions=eval_positions,
        donor_arm=dense_arm,
        native_pln_arm=pln_nat_arm,
        depth_arms=depth_arms,
        depth_alignments=depth_alignments,
        haar_at_best_r_arms=haar_at_best_r_arms,
        best_r_override=best_r,
        total_loops=DEFAULT_TOTAL_LOOPS,
        alpha=float(args.alpha),
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    all_post_fens = {**sweep_post_fens, **haar_post_fens}
    elapsed_total = time.perf_counter() - t_start
    report: dict[str, Any] = {
        "schema_version": "interp34_v1",
        "repo_root": ".",
        "elapsed_seconds": float(elapsed_total),
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "cp_clip": float(CP_CLIP),
            "unique_postmove_fen4s": len(all_post_fens),
            "newly_evaluated_postmove_fen4s": int(n_new_sf_1 + n_new_sf_2),
            "seed_cache_loaded_entries": seed_hits_by_file,
        },
        "zero_leakage_split": {
            "n_calib": int(calib_info["n_calib"]),
            "n_eval": int(len(eval_positions)),
            "overlap_count": int(calib_info["overlap_count"]),
            "phase_counts_calib": dict(calib_info["phase_counts_calib"]),
            "phase_counts_eval": dict(eval_phase_counts),
            "eval_source": (
                "results/phase22_interp32/interp32_report.json (seed=32 exact reconstruction)"
            ),
            "calib_source": (
                "Identical 250 disjoint FEN4s as INTERP #33 (seed=33, overlap_count=0)"
            ),
        },
        "identity_graft_check": {
            "r_graft": 8,
            "max_abs_logit_diff": float(id_max_diff),
        },
        "inputs": {
            "checkpoints": {
                "dense_58m": "checkpoints/prod_scale_50m/scale_50m.safetensors",
                "loop_50m_pln_r12": "checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
            },
            "r_grafts": list(DEFAULT_R_GRAFTS),
            "total_loops": DEFAULT_TOTAL_LOOPS,
            "alpha": float(args.alpha),
            "haar_seeds": list(DEFAULT_HAAR_SEEDS),
            "decay_inject_rs": list(DEFAULT_DECAY_INJECT_RS),
        },
        "natives": natives_report,
        "depth_sweep_results": sweep_results,
        "decay_trajectories": decay_trajectories,
    }
    summary = build_compact_interp34_summary(report)

    report_clean = sanitize_for_json(report)
    summary_clean = sanitize_for_json(summary)
    verify_no_forbidden_paths(report_clean)
    verify_no_forbidden_paths(summary_clean)
    verify_no_nan_inf(report_clean)
    verify_no_nan_inf(summary_clean)

    report_path = OUT_DIR / "interp34_report.json"
    summary_path = OUT_DIR / "interp34_summary.json"
    _atomic_write_json(report_path, report_clean)
    _atomic_write_json(summary_path, summary_clean)

    print(
        f"[INTERP #34] DONE in {elapsed_total:.1f}s -> {report_path.relative_to(REPO_ROOT)}, "
        f"{summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
