#!/usr/bin/env python3
"""INTERP #35 Local CPU Runner ($0.00): Mechanistic Anatomy of Nullspace Dissipation.

Decomposes the INTERP #34 paradox on ``Loop-50M PLN (R=12)`` (exponential
policy-KL decay ``tau_half=1.22`` loops vs. ``2.17x`` raw L2 perturbation
expansion) and runs causal surgery at ``r* = 8, k_rem = 4``:

1. Exact per-square Radial vs. Tangential (RMSNorm scale-invariance nullspace)
   and Policy-Readout SVD subspace (``k in [16, 32, 64, 128]``) decomposition
   of ``Delta h(r) = h_graft(r) - h_native(r)`` across ``r = r_graft..12`` for
   Procrustes and 3-seed Haar controls at ``r_graft in (2, 4)``.
2. Causal surgery on all 300 eval positions at ``r* = 8, k_rem = 4``:
   - Pure tangential / norm-matched SLERP (``alpha = 0.6``) vs. Linear
     ``alpha = 0.6``: tests whether eliminating radial norm perturbation
     preserves the ``66.4%`` policy gap recovery while eliminating WDL Brier
     drift (``0.00890, p = 0.044``).
   - Top-``k`` policy-readout subspace filtered graft (``k in [64, 128, 256]``
     out of ``512`` dims): finds the minimum subspace rank ``k`` capturing
     ``>= 90%`` of the linear policy gain while minimizing value-Brier drift.

Reuses exact 250 calib / 300 eval disjoint FEN4s, Dense-58M & PLN cached states,
and SF-17.1 ``d=10`` caches from INTERP #32/#33/#34.
Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase23_interp35/interp35_report.json``
  - ``results/phase23_interp35/interp35_summary.json``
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

from chessfm.interp.interp22 import default_checkpoint_specs, load_checkpoint_from_spec
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    decode_top1_legal_move,
    fit_and_eval_alignment_pair,
)
from chessfm.interp.interp32 import (
    CP_CLIP,
    PHASES,
    canonical_fen4,
    hl_gauss_logits_to_expected_score,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    wdl_logits_to_expected_score,
)
from chessfm.interp.interp33 import select_disjoint_calibration_fen4s
from chessfm.interp.interp35 import (
    DEFAULT_ALPHA,
    DEFAULT_DECAY_INJECT_RS,
    DEFAULT_N_SUBSPACE,
    DEFAULT_SUBSPACE_KS,
    DEFAULT_SURGERY_R_GRAFT,
    DEFAULT_SURGERY_RANKS,
    DEFAULT_TOTAL_LOOPS,
    aggregate_haar_subspace_trajectories,
    apply_norm_matched_slerp,
    apply_readout_subspace_graft,
    build_compact_interp35_summary,
    compute_policy_readout_svd,
    decompose_radial_tangential,
    decompose_readout_subspace,
    evaluate_surgery_arms,
    summarize_subspace_trajectory,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase23_interp35"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"
INTERP33_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache"
INTERP34_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp34" / "cache"

PLN_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c1/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c2/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c3/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c4/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c5/p15_h2h_mcts256_results/h2h_match.pgn",
)

CALIB_SEED_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp32/cache/sf171_d10_fen4_cache.json",
    "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
    "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
    "results/phase18_interp24/cache/sf171_d10_fen4_cache.json",
)

EXTRA_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp33/cache/sf171_d10_fen4_cache.json",
    "results/phase22_interp34/cache/sf171_d10_fen4_cache.json",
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


def _load_arm_cache(arm_key: str, *, alt_dirs: tuple[Path, ...] = ()) -> dict[str, Any] | None:
    for base in (ARMS_CACHE_DIR, *alt_dirs):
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
        f"[INTERP #35] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
        f"{len(unique_fens) - len(missing)} cached, {len(missing)} to eval (workers={workers})",
        flush=True,
    )
    if not missing:
        return 0
    t0 = time.perf_counter()
    newly_evaluated: dict[str, float] = {}
    if workers <= 1 or len(missing) < 16:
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
        f"[INTERP #35] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return len(missing)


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


def _select_stratified_subspace_indices(
    positions: list[dict[str, Any]],
    n_subspace: int,
) -> np.ndarray:
    """Select deterministic phase-stratified indices from the 300 eval positions."""
    n_total = len(positions)
    if n_subspace >= n_total:
        return np.arange(n_total, dtype=np.int64)
    per_phase = n_subspace // len(PHASES)
    rem = n_subspace - per_phase * len(PHASES)
    chosen: list[int] = []
    for idx_ph, ph in enumerate(PHASES):
        ph_indices = [i for i, p in enumerate(positions) if p["phase"] == ph]
        k = per_phase + (1 if idx_ph < rem else 0)
        chosen.extend(ph_indices[:k])
    return np.array(sorted(chosen), dtype=np.int64)


def _fill_native_odd_loops(
    pln_model: Any,
    h_even_sub: dict[int, np.ndarray],
    e_sub: torch.Tensor,
    *,
    batch_size: int = 64,
) -> dict[int, np.ndarray]:
    """Compute odd native loops r in (3, 5, 7, 9, 11) via 1 core step from cached even loops."""
    out: dict[int, np.ndarray] = dict(h_even_sub)
    n = e_sub.shape[0]
    with torch.inference_mode():
        for r_even in (2, 4, 6, 8, 10):
            h_prev = h_even_sub[r_even].astype(np.float32)
            chunks: list[np.ndarray] = []
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                hb = torch.from_numpy(h_prev[start:end])
                eb = e_sub[start:end]
                h_next = pln_model.forward_core_step(hb, eb, loop_idx=r_even)
                chunks.append(h_next.numpy().astype(np.float64))
            out[r_even + 1] = np.concatenate(chunks, axis=0)
    return out


def _run_subspace_trajectory(
    pln_model: Any,
    e_sub: torch.Tensor,
    h_dense_sub: np.ndarray,
    h_native_sub_by_r: dict[int, np.ndarray],
    key: PlatosKeyTransform,
    readout_vt: np.ndarray,
    *,
    r_graft: int,
    total_loops: int,
    alpha: float,
    ks: tuple[int, ...] = DEFAULT_SUBSPACE_KS,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run one graft trajectory r = r_graft..total_loops and decompose Delta h(r) at every loop."""
    h_nat_r0 = h_native_sub_by_r[r_graft]
    mapped = np.asarray(key.transform(h_dense_sub), dtype=np.float64)
    h_cur = ((1.0 - float(alpha)) * h_nat_r0 + float(alpha) * mapped).astype(np.float32)
    n = h_cur.shape[0]
    d_model = int(h_cur.shape[-1])

    per_loop_rt: dict[int, dict[str, np.ndarray]] = {}
    per_loop_ro_tot: dict[int, dict[int, np.ndarray]] = {}
    per_loop_ro_tan: dict[int, dict[int, np.ndarray]] = {}

    def _record_loop(r_idx: int, h_graft_f64: np.ndarray) -> None:
        h_nat = h_native_sub_by_r[r_idx]
        rt = decompose_radial_tangential(h_graft_f64, h_nat)
        delta_h = h_graft_f64 - h_nat
        ro_tot = decompose_readout_subspace(delta_h, readout_vt, ks=ks)
        ro_tan = decompose_readout_subspace(rt["delta_tan"], readout_vt, ks=ks)
        # Drop large 3D array before storing
        rt_compact = {k: v for k, v in rt.items() if k != "delta_tan"}
        per_loop_rt[r_idx] = rt_compact
        per_loop_ro_tot[r_idx] = ro_tot
        per_loop_ro_tan[r_idx] = ro_tan

    _record_loop(r_graft, h_cur.astype(np.float64))

    with torch.inference_mode():
        h_running = h_cur
        for loop_i in range(r_graft, total_loops):
            chunks: list[np.ndarray] = []
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                hb = torch.from_numpy(h_running[start:end])
                eb = e_sub[start:end]
                h_next = pln_model.forward_core_step(hb, eb, loop_idx=loop_i)
                chunks.append(h_next.numpy().astype(np.float32))
            h_running = np.concatenate(chunks, axis=0)
            _record_loop(loop_i + 1, h_running.astype(np.float64))

    return summarize_subspace_trajectory(
        r_graft=r_graft,
        total_loops=total_loops,
        per_loop_rt=per_loop_rt,
        per_loop_readout_total=per_loop_ro_tot,
        per_loop_readout_tan=per_loop_ro_tan,
        d_model=d_model,
        ks=ks,
    )


def _run_surgery_continuation(
    pln_model: Any,
    e_eval: torch.Tensor,
    h_start_f64: np.ndarray,
    *,
    r_graft: int,
    total_loops: int,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Continue grafted states from r_graft -> total_loops and run coda + heads."""
    h_start = h_start_f64.astype(np.float32)
    n = h_start.shape[0]
    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            eb = e_eval[start:end]
            for loop_i in range(r_graft, total_loops):
                h = pln_model.forward_core_step(h, eb, loop_idx=loop_i)
            out_f = pln_model.forward_coda(h)
            pol_chunks.append(out_f["policy_logits"].numpy().astype(np.float64))
            wdl_chunks.append(out_f["wdl_logits"].numpy().astype(np.float64))
            hl_chunks.append(out_f["hl_gauss_logits"].numpy().astype(np.float64))
    return {
        "policy_logits": np.concatenate(pol_chunks, axis=0),
        "wdl_logits": np.concatenate(wdl_chunks, axis=0),
        "hl_gauss_logits": np.concatenate(hl_chunks, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #35 local CPU analysis ($0.00).")
    parser.add_argument("--n-calib", type=int, default=DEFAULT_N_CALIB)
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--n-subspace", type=int, default=DEFAULT_N_SUBSPACE)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(
        f"[INTERP #35] Starting | Stockfish={sf_version} | alpha={args.alpha} | "
        f"n_subspace={args.n_subspace}",
        flush=True,
    )

    # 1. Reconstruct exact 300 eval positions (seed=32) & 250 disjoint calib FEN4s (seed=33)
    calib_seed_sf_cache: dict[str, float] = {}
    for rel in CALIB_SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k not in calib_seed_sf_cache:
                    calib_seed_sf_cache[str(k)] = float(v)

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
        seed=33,
    )
    assert calib_info["overlap_count"] == 0

    # Merge INTERP #33/#34 + local SF caches AFTER calib selection
    sf_cache: dict[str, float] = dict(calib_seed_sf_cache)
    for rel in EXTRA_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k not in sf_cache:
                    sf_cache[str(k)] = float(v)
    local_sf_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    if local_sf_cache_path.exists():
        raw = json.loads(local_sf_cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            sf_cache[str(k)] = float(v)

    # 2. Load cached Dense-58M L12 & Loop-50M PLN states from INTERP #33 / #34 (0s!)
    dense_npz = np.load(INTERP33_CACHE_DIR / "dense_states_and_outputs.npz")
    h_dense_cal = dense_npz["h_cal"].astype(np.float64)
    h_dense_ev = dense_npz["h_ev"].astype(np.float64)
    assert h_dense_cal.shape[0] == int(args.n_calib)
    assert h_dense_ev.shape[0] == int(args.n_probe)

    pln_npz = np.load(INTERP34_CACHE_DIR / "pln_rgraft_states.npz")
    e_pln_ev = torch.from_numpy(pln_npz["e_ev"].astype(np.float32))
    h_pln_cal_by_r = {r: pln_npz[f"h_cal_{r}"].astype(np.float64) for r in (2, 4, 6, 8, 10, 12)}
    h_pln_ev_by_r = {r: pln_npz[f"h_ev_{r}"].astype(np.float64) for r in (2, 4, 6, 8, 10, 12)}
    print("[INTERP #35] Reused cached Dense-58M and Loop-50M PLN states (0s).", flush=True)

    # 3. Load Loop-50M PLN model & compute Policy/Value Readout SVD
    specs = {s.model_id: s for s in default_checkpoint_specs()}
    pln_model = load_checkpoint_from_spec(
        specs["prod_loop_50m_pln"], REPO_ROOT, device="cpu", strict=True
    )
    policy_w = pln_model.heads.policy_head.weight.detach().numpy().astype(np.float64)
    final_norm_w = pln_model.final_norm.weight.detach().numpy().astype(np.float64)
    value_w = pln_model.heads.value_head.compress.weight.detach().numpy().astype(np.float64)
    svd_info = compute_policy_readout_svd(
        policy_w,
        final_norm_weight=final_norm_w,
        value_compress_weight=value_w,
        ks=(16, 32, 64, 128, 256),
    )
    readout_vt: np.ndarray = svd_info["Vt"]
    print(
        f"[INTERP #35] Policy readout SVD: eff_rank={svd_info['effective_rank']:.2f} | "
        f"E_64={svd_info['cumulative_energy_by_k']['64']:.4f} | "
        f"E_128={svd_info['cumulative_energy_by_k']['128']:.4f} | "
        f"val_ov_64={svd_info['value_overlap_by_k']['64']:.4f}",
        flush=True,
    )

    # 4. Fit Procrustes & 3-seed Haar keys at r_graft in (2, 4, 8)
    pk_by_r: dict[int, PlatosKeyTransform] = {}
    haar_by_r: dict[int, list[PlatosKeyTransform]] = {}
    align_by_r: dict[str, dict[str, Any]] = {}
    for r_g in (2, 4, 8):
        align, pk, haar_keys = fit_and_eval_alignment_pair(
            h_dense_cal,
            h_pln_cal_by_r[r_g],
            h_dense_ev,
            h_pln_ev_by_r[r_g],
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        assert float(align["procrustes"]["ortho_err"]) < 1e-12
        pk_by_r[r_g] = pk
        haar_by_r[r_g] = haar_keys
        align_by_r[f"r_{r_g}"] = align

    # 5. Part 1: Radial/Tangential + Readout Subspace Decomposition across r=2..12
    sub_idx = _select_stratified_subspace_indices(eval_positions, int(args.n_subspace))
    e_sub = e_pln_ev[sub_idx]
    h_dense_sub = h_dense_ev[sub_idx]
    h_even_sub = {r: h_pln_ev_by_r[r][sub_idx] for r in (2, 4, 6, 8, 10, 12)}

    subspace_cache_path = CACHE_DIR / f"subspace_decomp_n{len(sub_idx)}.json"
    if subspace_cache_path.exists():
        subspace_block = json.loads(subspace_cache_path.read_text(encoding="utf-8"))
        print(
            f"[INTERP #35] Loaded cached subspace decomposition ({subspace_cache_path.name}).",
            flush=True,
        )
    else:
        t_sub = time.perf_counter()
        h_native_sub_by_r = _fill_native_odd_loops(
            pln_model, h_even_sub, e_sub, batch_size=int(args.batch_size)
        )
        print(
            f"[INTERP #35] Filled native odd loops r=3,5,7,9,11 on n={len(sub_idx)} "
            f"in {time.perf_counter() - t_sub:.1f}s.",
            flush=True,
        )

        procrustes_trajs: dict[str, dict[str, Any]] = {}
        haar_trajs_by_r: dict[str, list[dict[str, Any]]] = {}
        procrustes_vs_haar: dict[str, dict[str, Any]] = {}

        for r_g in DEFAULT_DECAY_INJECT_RS:
            t_r = time.perf_counter()
            p_traj = _run_subspace_trajectory(
                pln_model,
                e_sub,
                h_dense_sub,
                h_native_sub_by_r,
                pk_by_r[r_g],
                readout_vt,
                r_graft=r_g,
                total_loops=DEFAULT_TOTAL_LOOPS,
                alpha=float(args.alpha),
                ks=DEFAULT_SUBSPACE_KS,
                batch_size=int(args.batch_size),
            )
            h_list: list[dict[str, Any]] = []
            for hk in haar_by_r[r_g]:
                h_list.append(
                    _run_subspace_trajectory(
                        pln_model,
                        e_sub,
                        h_dense_sub,
                        h_native_sub_by_r,
                        hk,
                        readout_vt,
                        r_graft=r_g,
                        total_loops=DEFAULT_TOTAL_LOOPS,
                        alpha=float(args.alpha),
                        ks=DEFAULT_SUBSPACE_KS,
                        batch_size=int(args.batch_size),
                    )
                )
            comp = aggregate_haar_subspace_trajectories(p_traj, h_list, ks=DEFAULT_SUBSPACE_KS)
            rk = f"r_graft_{r_g}"
            procrustes_trajs[rk] = p_traj
            haar_trajs_by_r[rk] = h_list
            procrustes_vs_haar[rk] = comp

            last = comp["per_loop"][-1]
            print(
                f"[INTERP #35] Subspace r_graft={r_g} done in {time.perf_counter() - t_r:.1f}s | "
                f"delta_rel={last['procrustes_delta_norm_rel']:.2f}x | "
                f"rad_frac={last['procrustes_radial_energy_frac']:.3f} | "
                f"ang={comp['per_loop'][0]['procrustes_angular_rad']:.3f}->{last['procrustes_angular_rad']:.3f} rad | "
                f"ro_64={last['procrustes_readout_energy_frac_by_k']['64']:.3f} "
                f"(Haar={last['haar_readout_energy_frac_mean_by_k']['64']:.3f})",
                flush=True,
            )

        subspace_block = {
            "n_subspace": int(len(sub_idx)),
            "subspace_ks": list(DEFAULT_SUBSPACE_KS),
            "procrustes": procrustes_trajs,
            "haar_seeds": haar_trajs_by_r,
            "procrustes_vs_haar": procrustes_vs_haar,
        }
        _atomic_write_json(subspace_cache_path, subspace_block)

    # 6. Part 2: Causal Surgery at r* = 8, k_rem = 4 (ALL 300 eval positions)
    alt_arm_dirs = (INTERP34_CACHE_DIR / "arms", INTERP33_CACHE_DIR / "arms")
    dense_arm = _load_arm_cache("dense_58m", alt_dirs=alt_arm_dirs)
    pln_nat_arm = _load_arm_cache("pln_native", alt_dirs=alt_arm_dirs)
    linear_r8_arm = _load_arm_cache(f"pln_proc_r8_a{args.alpha:.1f}", alt_dirs=alt_arm_dirs)
    assert dense_arm is not None and pln_nat_arm is not None and linear_r8_arm is not None

    h_nat_8 = h_pln_ev_by_r[DEFAULT_SURGERY_R_GRAFT]
    mapped_8 = np.asarray(pk_by_r[DEFAULT_SURGERY_R_GRAFT].transform(h_dense_ev), dtype=np.float64)

    # 6a. Norm-matched SLERP at r=8
    h_slerp_8 = apply_norm_matched_slerp(h_nat_8, mapped_8, float(args.alpha))
    slerp_max_norm_diff = float(
        np.max(np.abs(np.linalg.norm(h_slerp_8, axis=-1) - np.linalg.norm(h_nat_8, axis=-1)))
    )
    assert slerp_max_norm_diff < 1e-11, f"SLERP norm preservation violated: {slerp_max_norm_diff}"
    slerp_key = f"pln_slerp_r8_a{args.alpha:.1f}"
    slerp_r8_arm = _load_arm_cache(slerp_key)
    if slerp_r8_arm is None:
        t_s = time.perf_counter()
        slerp_out = _run_surgery_continuation(
            pln_model,
            e_pln_ev,
            h_slerp_8,
            r_graft=DEFAULT_SURGERY_R_GRAFT,
            total_loops=DEFAULT_TOTAL_LOOPS,
            batch_size=int(args.batch_size),
        )
        slerp_r8_arm = _decode_outputs(slerp_out, eval_positions)
        _save_arm_cache(slerp_key, slerp_r8_arm)
        print(
            f"[INTERP #35] SLERP r=8 done in {time.perf_counter() - t_s:.1f}s "
            f"(max_norm_diff={slerp_max_norm_diff:.2e}).",
            flush=True,
        )
    else:
        print(f"[INTERP #35] Loaded cached {slerp_key}.", flush=True)

    # 6b. Top-k policy-readout subspace filtered grafts at r=8 (k = 64, 128, 256)
    rank_arms: dict[int, dict[str, Any]] = {}
    for rank_k in DEFAULT_SURGERY_RANKS:
        rk_key = f"pln_rank{rank_k}_r8_a{args.alpha:.1f}"
        cached_rk = _load_arm_cache(rk_key)
        if cached_rk is not None:
            rank_arms[rank_k] = cached_rk
            print(f"[INTERP #35] Loaded cached {rk_key}.", flush=True)
            continue
        t_k = time.perf_counter()
        h_rk_8 = apply_readout_subspace_graft(
            h_nat_8, mapped_8, float(args.alpha), readout_vt, rank_k=rank_k
        )
        rk_out = _run_surgery_continuation(
            pln_model,
            e_pln_ev,
            h_rk_8,
            r_graft=DEFAULT_SURGERY_R_GRAFT,
            total_loops=DEFAULT_TOTAL_LOOPS,
            batch_size=int(args.batch_size),
        )
        rk_arm = _decode_outputs(rk_out, eval_positions)
        _save_arm_cache(rk_key, rk_arm)
        rank_arms[rank_k] = rk_arm
        print(
            f"[INTERP #35] Rank-{rank_k} readout graft r=8 done in {time.perf_counter() - t_k:.1f}s.",
            flush=True,
        )

    # 7. Evaluate any missing post-move FEN4s with Stockfish 17.1 d=10
    all_arms = [dense_arm, pln_nat_arm, linear_r8_arm, slerp_r8_arm, *rank_arms.values()]
    unique_post_fens: dict[str, str] = {}
    for arm in all_arms:
        unique_post_fens.update(arm["post_fens"])

    sf_newly_evaled = _evaluate_missing_fens(
        unique_post_fens,
        sf_cache,
        local_sf_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )
    for arm in all_arms:
        _attach_cp_losses(arm, eval_positions, sf_cache)

    # 8. Statistical evaluation of causal surgery arms
    surgery_eval = evaluate_surgery_arms(
        positions=eval_positions,
        native_arm=pln_nat_arm,
        dense_arm=dense_arm,
        linear_r8_arm=linear_r8_arm,
        slerp_r8_arm=slerp_r8_arm,
        rank_arms=rank_arms,
        slerp_max_norm_diff=slerp_max_norm_diff,
        r_graft=DEFAULT_SURGERY_R_GRAFT,
        total_loops=DEFAULT_TOTAL_LOOPS,
        alpha=float(args.alpha),
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    elapsed = float(time.perf_counter() - t_start)
    report: dict[str, Any] = {
        "schema_version": "interp35_v1",
        "repo_root": ".",
        "elapsed_seconds": elapsed,
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "newly_evaluated_fen4s": int(sf_newly_evaled),
            "total_unique_post_fen4s": int(len(unique_post_fens)),
        },
        "zero_leakage_split": {
            "n_calib": int(args.n_calib),
            "n_eval": int(args.n_probe),
            "n_subspace": int(len(sub_idx)),
            "overlap_count": int(calib_info["overlap_count"]),
            "phase_counts_calib": dict(calib_info["phase_counts_calib"]),
            "phase_counts_eval": eval_phase_counts,
        },
        "alignments": align_by_r,
        "readout_svd": {
            "d_model": int(svd_info["d_model"]),
            "effective_rank": float(svd_info["effective_rank"]),
            "cumulative_energy_by_k": dict(svd_info["cumulative_energy_by_k"]),
            "value_rank": int(svd_info["value_rank"]),
            "value_overlap_by_k": dict(svd_info["value_overlap_by_k"]),
            "top_32_singular_values": [float(x) for x in svd_info["singular_values"][:32]],
        },
        "subspace_decomposition": subspace_block,
        "causal_surgery_r8": surgery_eval,
    }
    summary = build_compact_interp35_summary(report)

    clean_report = sanitize_for_json(report)
    clean_summary = sanitize_for_json(summary)
    assert verify_no_nan_inf(clean_report) == [], "NaN/Inf in report!"
    assert verify_no_forbidden_paths(clean_report) == [], "Forbidden path in report!"
    assert verify_no_nan_inf(clean_summary) == [], "NaN/Inf in summary!"
    assert verify_no_forbidden_paths(clean_summary) == [], "Forbidden path in summary!"

    _atomic_write_json(OUT_DIR / "interp35_report.json", clean_report)
    _atomic_write_json(OUT_DIR / "interp35_summary.json", clean_summary)
    print(f"[INTERP #35] Complete in {elapsed:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
