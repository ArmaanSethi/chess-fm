#!/usr/bin/env python3
"""INTERP #49 Local CPU Runner ($0.00): TransLatent-Inspired Unified Platonic
Coordinate Frame (O(M) GPA) & Multi-Donor Pooled Grafting across 7 ChessFM
Architectures.

Reuses the exact 250-calibration / 300-evaluation disjoint live MCTS-256 FEN4
split and SF-17.1 ``d=10`` caches from INTERP #33/#39/#40 (verifying ``0`` FEN4
overlap and exact cached-state alignment).

Writes zero-devbox-path, zero-NaN reports:
  - ``results/phase30_interp49/interp49_report.json``
  - ``results/phase30_interp49/interp49_summary.json``
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch
from safetensors.torch import load_file

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer
from chessfm.interp.interp22 import default_checkpoint_specs, load_checkpoint_from_spec
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import decode_top1_legal_move
from chessfm.interp.interp32 import (
    CP_CLIP,
    PHASES,
    canonical_fen4,
    hl_gauss_logits_to_expected_score,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    sf_cp_to_win_prob,
    wdl_logits_to_expected_score,
)
from chessfm.interp.interp33 import select_disjoint_calibration_fen4s
from chessfm.interp.interp49 import (
    ALL_ARCH_ORDER,
    CORE_ARCH_ORDER,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    POOL_ALPHAS,
    TARGET_A_DONOR_SETS,
    TARGET_B_DONOR_SETS,
    attach_heldout_model_to_unified_frame,
    build_compact_interp49_summary,
    evaluate_multi_donor_pooled_grafting_300pos,
    evaluate_unified_vs_pairwise_alignment,
    evaluate_universal_unified_probe,
    fit_unified_platonic_frame_gpa,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase30_interp49"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"

INTERP33_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache"
INTERP39_ARMS_DIR = REPO_ROOT / "results" / "phase25_interp39" / "cache" / "arms"
INTERP40_CACHE_DIR = REPO_ROOT / "results" / "phase26_interp40" / "cache"

CKPT_50M_SCALED_REL = "results/phase25_tpu/kaggle_ds_p1b_ckpts/loop_50m_scaled.safetensors"
CKPT_1M_SCALED_PLN_REL = "results/phase25_tpu/kaggle_ds_p1b_ckpts/loop_1m_scaled_pln.safetensors"
CKPT_ARLOOP_REL = (
    "results/phase29_tpu_shootout_v2/stage2_loop50m_h2h/loop_50m_arloop/best.safetensors"
)
CKPT_OURO_HALT_S2_REL = (
    "results/phase29_tpu_shootout_v2/stage2_loop50m_h2h/loop_50m_ouro_halt/best.safetensors"
)

PLN_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c1/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c2/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c3/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c4/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c5/p15_h2h_mcts256_results/h2h_match.pgn",
)

SEED_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp32/cache/sf171_d10_fen4_cache.json",
    "results/phase20_interp26/cache/sf171_d10_fen4_cache.json",
    "results/phase19_interp25/cache/sf171_d10_fen4_cache.json",
    "results/phase18_interp24/cache/sf171_d10_fen4_cache.json",
)

EXTRA_SF_CACHE_REL_PATHS: tuple[str, ...] = (
    "results/phase22_interp33/cache/sf171_d10_fen4_cache.json",
    "results/phase24_interp38/cache/sf171_d10_fen4_cache.json",
    "results/phase25_interp39/cache/sf171_d10_fen4_cache.json",
    "results/phase26_interp40/cache/sf171_d10_fen4_cache.json",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _load_arm_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "wdl_expected": np.asarray(raw["wdl_expected"], dtype=np.float64),
        "hl_expected": np.asarray(raw["hl_expected"], dtype=np.float64),
        "top1_moves_uci": list(raw["top1_moves_uci"]),
        "post_fen4_list": list(raw["post_fen4_list"]),
        "post_fens": dict(raw["post_fens"]),
    }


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


def _load_safetensors_model(
    ckpt_rel: str,
    *,
    preset: str,
    loop_regime: str = "ouro_halt",
) -> torch.nn.Module:
    ckpt_path = REPO_ROOT / ckpt_rel
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_rel}")
    cfg = get_config(preset)
    if cfg.is_looped:
        cfg = replace(cfg, loop_regime=loop_regime, injection_type="concat")
        model: torch.nn.Module = LoopChessTransformer(cfg)
    else:
        model = ChessTransformer(cfg)
    sd = load_file(str(ckpt_path), device="cpu")
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {
            (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()
        }
    model.load_state_dict(sd, strict=True)
    model.to(device=torch.device("cpu"), dtype=torch.float32)
    model.eval()
    return model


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
        f"[INTERP #49] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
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
        f"[INTERP #49] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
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
        mv = chess.Move.from_uci(mv_uci)
        if mv not in board.legal_moves:
            raise RuntimeError(f"Illegal top-1 move {mv_uci!r} at idx={i}")
        top1_moves.append(mv_uci)
        board.push(mv)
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


def _extract_or_load_loop_r4(
    ckpt_rel: str,
    cache_name: str,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    preset: str = "loop_50m",
    loop_regime: str = "ouro_halt",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = CACHE_DIR / f"{cache_name}_r4_states.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[INTERP #49] Loaded cached {cache_name} r4 states.", flush=True)
        return d["h_cal_r4"].astype(np.float64), d["h_ev_r4"].astype(np.float64)

    t0 = time.perf_counter()
    model = _load_safetensors_model(ckpt_rel, preset=preset, loop_regime=loop_regime)
    h_cal_chunks: list[np.ndarray] = []
    h_ev_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            e = model.forward_prelude(xb)
            h = e
            for loop_i in range(4):
                h = model.forward_core_step(h, e, loop_idx=loop_i)
            h_cal_chunks.append(h.numpy().astype(np.float32))

        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            e = model.forward_prelude(xb)
            h = e
            for loop_i in range(4):
                h = model.forward_core_step(h, e, loop_idx=loop_i)
            h_ev_chunks.append(h.numpy().astype(np.float32))

    del model
    h_cal = np.concatenate(h_cal_chunks, axis=0)
    h_ev = np.concatenate(h_ev_chunks, axis=0)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, h_cal_r4=h_cal, h_ev_r4=h_ev)
    print(
        f"[INTERP #49] Extracted {cache_name} r4 states in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return h_cal.astype(np.float64), h_ev.astype(np.float64)


def _continue_dense_from_l12(
    dense_model: Any,
    h_start_np: np.ndarray,
    *,
    inject_layer: int = 12,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    h_start = np.asarray(h_start_np, dtype=np.float32)
    pol_c: list[np.ndarray] = []
    wdl_c: list[np.ndarray] = []
    hl_c: list[np.ndarray] = []
    n_blocks = len(dense_model.blocks)
    with torch.inference_mode():
        for start in range(0, h_start.shape[0], batch_size):
            end = min(h_start.shape[0], start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            for i in range(inject_layer, n_blocks):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            out = dense_model.heads(dense_model.final_norm(h))
            pol_c.append(out["policy_logits"].numpy().astype(np.float64))
            wdl_c.append(out["wdl_logits"].numpy().astype(np.float64))
            hl_c.append(out["hl_gauss_logits"].numpy().astype(np.float64))
    return {
        "policy_logits": np.concatenate(pol_c, axis=0),
        "wdl_logits": np.concatenate(wdl_c, axis=0),
        "hl_gauss_logits": np.concatenate(hl_c, axis=0),
    }


def _continue_loop_from_r4(
    loop_model: Any,
    e_eval: torch.Tensor,
    h_start_np: np.ndarray,
    *,
    inject_r: int = 4,
    total_loops: int = 8,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    h_start = np.asarray(h_start_np, dtype=np.float32)
    pol_c: list[np.ndarray] = []
    wdl_c: list[np.ndarray] = []
    hl_c: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, h_start.shape[0], batch_size):
            end = min(h_start.shape[0], start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            eb = e_eval[start:end]
            for loop_i in range(inject_r, total_loops):
                h = loop_model.forward_core_step(h, eb, loop_idx=loop_i)
            out = loop_model.forward_coda(h)
            pol_c.append(out["policy_logits"].numpy().astype(np.float64))
            wdl_c.append(out["wdl_logits"].numpy().astype(np.float64))
            hl_c.append(out["hl_gauss_logits"].numpy().astype(np.float64))
    return {
        "policy_logits": np.concatenate(pol_c, axis=0),
        "wdl_logits": np.concatenate(wdl_c, axis=0),
        "hl_gauss_logits": np.concatenate(hl_c, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #49 local CPU analysis ($0.00).")
    parser.add_argument("--n-calib", type=int, default=DEFAULT_N_CALIB)
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=49)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #49] Starting | {sf_version} | threads={args.num_threads}", flush=True)

    # 1. Exact 300-eval (seed=32) & 250-calib (seed=33) zero-leakage FEN4 split
    seed_sf_cache: dict[str, float] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k not in seed_sf_cache:
                    seed_sf_cache[str(k)] = float(v)

    pln_paths = [REPO_ROOT / p for p in PLN_PGN_REL_PATHS]
    pln_games, _ = parse_h2h_pgns(pln_paths, arm_a_token="loop_50m_pln", arm_b_token="scale_50m")
    eval_positions = sample_phase_stratified_contested_positions(
        pln_games,
        seed_sf_cache,
        n_total=int(args.n_probe),
        seed=32,
    )
    eval_fen4s = [str(p["fen4"]) for p in eval_positions]
    eval_phase_counts = {ph: sum(1 for p in eval_positions if p["phase"] == ph) for ph in PHASES}

    calib_info = select_disjoint_calibration_fen4s(
        list(seed_sf_cache.keys()),
        eval_fen4s,
        n_calib=int(args.n_calib),
        seed=33,
    )
    calib_fen4s: list[str] = calib_info["calib_fen4s"]
    overlap_count = len(set(calib_fen4s) & set(eval_fen4s))
    if overlap_count != 0 or calib_info["overlap_count"] != 0:
        raise AssertionError(f"Zero-leakage violation: overlap_count={overlap_count}")
    print(
        f"[INTERP #49] Disjoint split verified: n_calib={len(calib_fen4s)}, "
        f"n_eval={len(eval_fen4s)}, overlap={overlap_count}",
        flush=True,
    )

    # Merge all extra SF-17.1 caches
    sf_cache: dict[str, float] = dict(seed_sf_cache)
    for rel in EXTRA_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                sf_cache[str(k)] = float(v)
    local_sf_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    if local_sf_cache_path.exists():
        raw = json.loads(local_sf_cache_path.read_text(encoding="utf-8"))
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

    # 2. Load cached states for 5 architectures + extract 2 Phase 29 architectures
    dense_npz = np.load(INTERP33_CACHE_DIR / "dense_states_and_outputs.npz")
    base_npz = np.load(INTERP33_CACHE_DIR / "base_states_and_native.npz")
    pln_npz = np.load(INTERP33_CACHE_DIR / "pln_states_and_native.npz")
    s50_npz = np.load(INTERP40_CACHE_DIR / "loop_50m_scaled_states.npz")
    s1m_npz = np.load(INTERP40_CACHE_DIR / "loop_1m_scaled_pln_states.npz")

    h_arloop_cal, h_arloop_ev = _extract_or_load_loop_r4(
        CKPT_ARLOOP_REL,
        "loop_arloop",
        x_calib,
        x_eval,
        preset="loop_50m",
        loop_regime="arloop",
        batch_size=int(args.batch_size),
    )
    h_ouro_s2_cal, h_ouro_s2_ev = _extract_or_load_loop_r4(
        CKPT_OURO_HALT_S2_REL,
        "loop_ouro_halt_s2",
        x_calib,
        x_eval,
        preset="loop_50m",
        loop_regime="ouro_halt",
        batch_size=int(args.batch_size),
    )

    calib_states: dict[str, np.ndarray] = {
        "dense_58m": dense_npz["h_cal"].astype(np.float64),
        "loop_50m_scaled": s50_npz["h_cal_r4"].astype(np.float64),
        "loop_base": base_npz["h_cal"].astype(np.float64),
        "loop_pln": pln_npz["h_cal"].astype(np.float64),
        "loop_arloop": h_arloop_cal,
        "loop_ouro_halt_s2": h_ouro_s2_cal,
        "loop_1m_scaled_pln": s1m_npz["h_cal_r4"].astype(np.float64),
    }
    eval_states: dict[str, np.ndarray] = {
        "dense_58m": dense_npz["h_ev"].astype(np.float64),
        "loop_50m_scaled": s50_npz["h_ev_r4"].astype(np.float64),
        "loop_base": base_npz["h_ev_r4"].astype(np.float64),
        "loop_pln": pln_npz["h_ev_r4"].astype(np.float64),
        "loop_arloop": h_arloop_ev,
        "loop_ouro_halt_s2": h_ouro_s2_ev,
        "loop_1m_scaled_pln": s1m_npz["h_ev_r4"].astype(np.float64),
    }
    dense_out_pol = dense_npz["policy_logits"].astype(np.float64)

    # 3. Fit Unified Platonic Coordinate Frame (O(M) GPA) on 5 core 512-D architectures
    print("[INTERP #49] Fitting Unified Platonic Coordinate Frame (O(M) GPA)...", flush=True)
    t_gpa = time.perf_counter()
    frame = fit_unified_platonic_frame_gpa(
        calib_states,
        core_archs=CORE_ARCH_ORDER,
        max_iter=15,
        tol=1e-6,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    attach_heldout_model_to_unified_frame(
        frame,
        "loop_ouro_halt_s2",
        calib_states["loop_ouro_halt_s2"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    attach_heldout_model_to_unified_frame(
        frame,
        "loop_1m_scaled_pln",
        calib_states["loop_1m_scaled_pln"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    print(
        f"[INTERP #49] GPA converged={frame.gpa_converged} in {frame.gpa_iterations} iters "
        f"({time.perf_counter() - t_gpa:.1f}s), max_ortho_err={frame.max_ortho_err:.3e}",
        flush=True,
    )

    # 4. Evaluate Unified O(M) vs Pairwise O(M^2) vs 3-Seed Haar across all 42 pairs
    align_cache_path = CACHE_DIR / "alignment_report.json"
    if align_cache_path.is_file():
        alignment_report = json.loads(align_cache_path.read_text(encoding="utf-8"))
        print("[INTERP #49] Loaded cached 42-pair alignment audit.", flush=True)
    else:
        print(
            "[INTERP #49] Auditing 42 ordered pairs (Unified O(M) vs Pairwise O(M^2))...",
            flush=True,
        )
        t_al = time.perf_counter()
        alignment_report = evaluate_unified_vs_pairwise_alignment(
            frame,
            calib_states,
            eval_states,
            all_archs=ALL_ARCH_ORDER,
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        _atomic_write_json(align_cache_path, alignment_report)
        print(
            f"[INTERP #49] Alignment audit done in {time.perf_counter() - t_al:.1f}s | "
            f"core R2 unified={alignment_report['aggregates']['core_to_core']['unified_r2_mean']:.4f} "
            f"vs pairwise={alignment_report['aggregates']['core_to_core']['pairwise_r2_mean']:.4f}",
            flush=True,
        )

    # 5. Universal Unified-Frame Linear Probe (zero-shot held-out transfer)
    calib_sf_cp_mover = np.empty(len(calib_fen4s), dtype=np.float64)
    calib_win_prob = np.empty(len(calib_fen4s), dtype=np.float64)
    for i, f4 in enumerate(calib_fen4s):
        turn_white = f4.split()[1] == "w"
        sign = 1.0 if turn_white else -1.0
        cp_m = max(-CP_CLIP, min(CP_CLIP, sign * float(seed_sf_cache[f4])))
        calib_sf_cp_mover[i] = cp_m
        calib_win_prob[i] = float(sf_cp_to_win_prob(cp_m))

    eval_sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in eval_positions], dtype=np.float64)
    eval_win_prob = np.array(
        [float(p["sf_win_prob_mover"]) for p in eval_positions], dtype=np.float64
    )

    probe_report = evaluate_universal_unified_probe(
        frame,
        calib_states,
        eval_states,
        calib_sf_cp_mover=calib_sf_cp_mover,
        eval_sf_cp_mover=eval_sf_cp_mover,
        calib_win_prob=calib_win_prob,
        eval_win_prob=eval_win_prob,
        haar_seeds=DEFAULT_HAAR_SEEDS,
    )
    print(
        "[INTERP #49] Universal probe zero-shot value R2: "
        f"Loop-OuroHalt-S2={probe_report['per_arch']['loop_ouro_halt_s2']['unified_probe']['value_r2']:.4f}, "
        f"Loop-1M-Scaled-PLN={probe_report['per_arch']['loop_1m_scaled_pln']['unified_probe']['value_r2']:.4f}",
        flush=True,
    )

    # 6. Load native reference arms
    dense_native_arm = _load_arm_cache(INTERP33_CACHE_DIR / "arms" / "dense_58m.json")
    if dense_native_arm is None:
        raise FileNotFoundError("Missing cached INTERP #33 dense_58m.json arm")
    s50_native_arm = _load_arm_cache(INTERP39_ARMS_DIR / "loop_50m_scaled_r8.json")
    if s50_native_arm is None:
        raise FileNotFoundError("Missing cached INTERP #39 loop_50m_scaled_r8.json arm")

    # 7. Target A: Multi-Donor Pooled Grafting into Dense-58M L12 (alpha in {0.4, 0.6})
    specs = {s.model_id: s for s in default_checkpoint_specs()}
    print(
        "[INTERP #49] Running Target A multi-donor pooled grafting (Dense-58M L12)...", flush=True
    )
    dense_model = load_checkpoint_from_spec(
        specs["prod_scale_50m"], REPO_ROOT, device="cpu", strict=True
    )
    id_dense_out = _continue_dense_from_l12(dense_model, eval_states["dense_58m"][:8], batch_size=8)
    id_dense_err = float(np.max(np.abs(id_dense_out["policy_logits"] - dense_out_pol[:8])))
    if id_dense_err > 1e-4:
        raise RuntimeError(f"Dense-58M L12 identity graft error too high: {id_dense_err}")

    target_a_arms_by_alpha: dict[float, dict[str, dict[str, Any]]] = {}
    target_a_haar_by_alpha: dict[float, dict[int, dict[str, Any]]] = {}
    h_dense_ev = eval_states["dense_58m"]

    for alpha in POOL_ALPHAS:
        a_f = float(alpha)
        target_a_arms_by_alpha[a_f] = {}
        for cond_name, donors in TARGET_A_DONOR_SETS.items():
            arm_key = f"target_a_{cond_name}_a{a_f:.1f}"
            arm = _load_arm_cache(ARMS_CACHE_DIR / f"{arm_key}.json")
            if arm is None:
                mapped = frame.pool_and_decode(donors, "dense_58m", eval_states)
                h_graft = (1.0 - a_f) * h_dense_ev + a_f * mapped
                out = _continue_dense_from_l12(
                    dense_model, h_graft, inject_layer=12, batch_size=int(args.batch_size)
                )
                arm = _decode_outputs(out, eval_positions)
                _save_arm_cache(arm_key, arm)
            target_a_arms_by_alpha[a_f][cond_name] = arm

        target_a_haar_by_alpha[a_f] = {}
        full_donors_a = TARGET_A_DONOR_SETS["pooled_4_donor"]
        for s in DEFAULT_HAAR_SEEDS:
            arm_key = f"target_a_haar4_s{s}_a{a_f:.1f}"
            arm_h = _load_arm_cache(ARMS_CACHE_DIR / f"{arm_key}.json")
            if arm_h is None:
                mapped_h = frame.pool_and_decode(
                    full_donors_a, "dense_58m", eval_states, haar_seed=int(s)
                )
                h_graft_h = (1.0 - a_f) * h_dense_ev + a_f * mapped_h
                out_h = _continue_dense_from_l12(
                    dense_model, h_graft_h, inject_layer=12, batch_size=int(args.batch_size)
                )
                arm_h = _decode_outputs(out_h, eval_positions)
                _save_arm_cache(arm_key, arm_h)
            target_a_haar_by_alpha[a_f][int(s)] = arm_h
    del dense_model

    # 8. Target B: Multi-Donor Pooled Grafting into loop_50m_scaled r=4 -> r=8
    print(
        "[INTERP #49] Running Target B multi-donor pooled grafting (loop_50m_scaled r=4->r=8)...",
        flush=True,
    )
    s50_model = _load_safetensors_model(
        CKPT_50M_SCALED_REL, preset="loop_50m", loop_regime="ouro_halt"
    )
    e_ev_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, x_eval.shape[0], int(args.batch_size)):
            e_ev_chunks.append(
                s50_model.forward_prelude(x_eval[start : start + int(args.batch_size)])
            )
    e_s50_ev = torch.cat(e_ev_chunks, dim=0)

    # Verify r=4 -> r=8 identity match against native loop_50m_scaled_r8 top-1 moves
    id_s50_out = _continue_loop_from_r4(
        s50_model, e_s50_ev[:8], eval_states["loop_50m_scaled"][:8], batch_size=8
    )
    id_s50_dec = _decode_outputs(id_s50_out, eval_positions[:8])
    id_s50_move_match = float(
        np.mean(
            [
                a == b
                for a, b in zip(
                    id_s50_dec["top1_moves_uci"],
                    s50_native_arm["top1_moves_uci"][:8],
                    strict=True,
                )
            ]
        )
    )
    if id_s50_move_match < 1.0:
        raise RuntimeError(f"loop_50m_scaled r4->r8 identity match failed: {id_s50_move_match}")

    target_b_arms_by_alpha: dict[float, dict[str, dict[str, Any]]] = {}
    target_b_haar_by_alpha: dict[float, dict[int, dict[str, Any]]] = {}
    h_s50_ev = eval_states["loop_50m_scaled"]

    for alpha in POOL_ALPHAS:
        a_f = float(alpha)
        target_b_arms_by_alpha[a_f] = {}
        for cond_name, donors in TARGET_B_DONOR_SETS.items():
            arm_key = f"target_b_{cond_name}_a{a_f:.1f}"
            arm = _load_arm_cache(ARMS_CACHE_DIR / f"{arm_key}.json")
            if arm is None:
                mapped = frame.pool_and_decode(donors, "loop_50m_scaled", eval_states)
                h_graft = (1.0 - a_f) * h_s50_ev + a_f * mapped
                out = _continue_loop_from_r4(
                    s50_model,
                    e_s50_ev,
                    h_graft,
                    inject_r=4,
                    total_loops=8,
                    batch_size=int(args.batch_size),
                )
                arm = _decode_outputs(out, eval_positions)
                _save_arm_cache(arm_key, arm)
            target_b_arms_by_alpha[a_f][cond_name] = arm

        target_b_haar_by_alpha[a_f] = {}
        full_donors_b = TARGET_B_DONOR_SETS["pooled_3_donor"]
        for s in DEFAULT_HAAR_SEEDS:
            arm_key = f"target_b_haar3_s{s}_a{a_f:.1f}"
            arm_h = _load_arm_cache(ARMS_CACHE_DIR / f"{arm_key}.json")
            if arm_h is None:
                mapped_h = frame.pool_and_decode(
                    full_donors_b, "loop_50m_scaled", eval_states, haar_seed=int(s)
                )
                h_graft_h = (1.0 - a_f) * h_s50_ev + a_f * mapped_h
                out_h = _continue_loop_from_r4(
                    s50_model,
                    e_s50_ev,
                    h_graft_h,
                    inject_r=4,
                    total_loops=8,
                    batch_size=int(args.batch_size),
                )
                arm_h = _decode_outputs(out_h, eval_positions)
                _save_arm_cache(arm_key, arm_h)
            target_b_haar_by_alpha[a_f][int(s)] = arm_h
    del s50_model

    # 9. Stockfish 17.1 d=10 evaluation of all unique post-move FEN4s
    all_arms: list[dict[str, Any]] = [dense_native_arm, s50_native_arm]
    for a_dict in target_a_arms_by_alpha.values():
        all_arms.extend(a_dict.values())
    for h_dict in target_a_haar_by_alpha.values():
        all_arms.extend(h_dict.values())
    for a_dict in target_b_arms_by_alpha.values():
        all_arms.extend(a_dict.values())
    for h_dict in target_b_haar_by_alpha.values():
        all_arms.extend(h_dict.values())

    unique_post_fens: dict[str, str] = {}
    for arm in all_arms:
        for k, v in arm["post_fens"].items():
            if k not in unique_post_fens:
                unique_post_fens[k] = v

    newly_eval_count = _evaluate_missing_fens(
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

    # 10. Pure float64 statistical evaluation
    phases = [str(p["phase"]) for p in eval_positions]
    graft_report = evaluate_multi_donor_pooled_grafting_300pos(
        target_a_arms_by_alpha=target_a_arms_by_alpha,
        target_a_haar_by_alpha=target_a_haar_by_alpha,
        target_b_arms_by_alpha=target_b_arms_by_alpha,
        target_b_haar_by_alpha=target_b_haar_by_alpha,
        native_dense_arm=dense_native_arm,
        native_loop50m_scaled_arm=s50_native_arm,
        phases=phases,
        target_win_prob=eval_win_prob,
        sf_cp_mover=eval_sf_cp_mover,
        alphas=POOL_ALPHAS,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    elapsed = float(time.perf_counter() - t_start)
    report: dict[str, Any] = {
        "schema_version": "interp49_v1",
        "repo_root": ".",
        "elapsed_seconds": elapsed,
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "unique_post_move_fen4s": len(unique_post_fens),
            "newly_evaluated_fen4s": int(newly_eval_count),
        },
        "zero_leakage_split": {
            "n_calib": len(calib_fen4s),
            "n_eval": len(eval_fen4s),
            "overlap_count": int(overlap_count),
            "phase_counts_calib": dict(calib_info["phase_counts_calib"]),
            "phase_counts_eval": eval_phase_counts,
            "eval_seed": 32,
            "calib_seed": 33,
        },
        "identity_graft_checks": {
            "dense_58m_l12_identity_max_abs_diff": id_dense_err,
            "loop_50m_scaled_r4_to_r8_identity_move_match": id_s50_move_match,
        },
        "checkpoints": {
            "dense_58m": specs["prod_scale_50m"].relative_path,
            "loop_50m_scaled": CKPT_50M_SCALED_REL,
            "loop_base": specs["prod_loop_50m"].relative_path,
            "loop_pln": specs["prod_loop_50m_pln"].relative_path,
            "loop_arloop": CKPT_ARLOOP_REL,
            "loop_ouro_halt_s2": CKPT_OURO_HALT_S2_REL,
            "loop_1m_scaled_pln": CKPT_1M_SCALED_PLN_REL,
        },
        "unified_vs_pairwise_alignment": alignment_report,
        "multi_donor_pooled_grafting": graft_report,
        "universal_unified_probe": probe_report,
    }

    summary = build_compact_interp49_summary(report)

    verify_no_forbidden_paths(report)
    verify_no_nan_inf(report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)

    _atomic_write_json(OUT_DIR / "interp49_report.json", report)
    _atomic_write_json(OUT_DIR / "interp49_summary.json", summary)
    print(
        f"[INTERP #49] Complete in {elapsed:.1f}s -> {OUT_DIR / 'interp49_summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
