#!/usr/bin/env python3
"""INTERP #40 Local CPU Runner ($0.00): Geometric Verification of Platonic
Distillation (``loop_1m_scaled_pln``) & Breaking the Bidirectional Asymmetry Law
(``loop_50m_scaled -> Dense-58M L12``).

Reuses the exact 250-calibration / 300-evaluation disjoint live MCTS-256 FEN4
split and SF-17.1 ``d=10`` caches from INTERP #33 and INTERP #39 (verifying
``0`` FEN4 overlap and exact cached-state alignment).

Writes zero-devbox-path, zero-NaN reports:
  - ``results/phase26_interp40/interp40_report.json``
  - ``results/phase26_interp40/interp40_summary.json``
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
from chessfm.interp.interp30 import decode_top1_legal_move, fit_and_eval_alignment_pair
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
from chessfm.interp.interp40 import (
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    PART_A_GRAFT_ALPHA,
    PART_B_ALPHAS,
    PART_B_HAAR_ALPHA,
    build_compact_interp40_summary,
    evaluate_part_a_graft,
    evaluate_part_b_reverse_donor,
    summarize_native_arm,
    summarize_part_a_geometry,
    summarize_part_b_reverse_asymmetry,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase26_interp40"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"

INTERP33_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache"
INTERP39_ARMS_DIR = REPO_ROOT / "results" / "phase25_interp39" / "cache" / "arms"

CKPT_1M_SCALED_PLN_REL = "results/phase25_tpu/kaggle_ds_p1b_ckpts/loop_1m_scaled_pln.safetensors"
CKPT_50M_SCALED_REL = "results/phase25_tpu/kaggle_ds_p1b_ckpts/loop_50m_scaled.safetensors"

PLN_PGN_REL_PATHS: tuple[str, ...] = (
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c1/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c2/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c3/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c4/p15_h2h_mcts256_results/h2h_match.pgn",
    "results/phase21_kaggle_cpu/h2h256_pln_r12_vs_dense50m_c5/p15_h2h_mcts256_results/h2h_match.pgn",
)

# Exact seed caches used by INTERP #32/#33 for deterministic 300-eval & 250-calib selection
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
        f"[INTERP #40] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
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
        f"[INTERP #40] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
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


def _extract_or_load_loop_r4_r8(
    model: Any,
    cache_name: str,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    save_r8: bool = False,
    save_e_and_native: bool = False,
    total_loops: int = 8,
    batch_size: int = 64,
    label: str = "",
) -> dict[str, Any]:
    cache_path = CACHE_DIR / f"{cache_name}_states.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        print(f"[INTERP #40] Loaded cached {label or cache_name} states.", flush=True)
        out: dict[str, Any] = {
            "h_cal_r4": data["h_cal_r4"].astype(np.float64),
            "h_ev_r4": data["h_ev_r4"].astype(np.float64),
        }
        if save_r8:
            out["h_cal_r8"] = data["h_cal_r8"].astype(np.float64)
            out["h_ev_r8"] = data["h_ev_r8"].astype(np.float64)
        if save_e_and_native:
            out["e_ev"] = torch.from_numpy(data["e_ev"].astype(np.float32))
            out["native_out"] = {
                "policy_logits": data["policy_logits"].astype(np.float64),
                "wdl_logits": data["wdl_logits"].astype(np.float64),
                "hl_gauss_logits": data["hl_gauss_logits"].astype(np.float64),
            }
        return out

    t0 = time.perf_counter()
    cal_loops = total_loops if save_r8 else 4
    ev_loops = total_loops if (save_r8 or save_e_and_native) else 4

    h_cal_r4_c: list[np.ndarray] = []
    h_cal_r8_c: list[np.ndarray] = []
    h_ev_r4_c: list[np.ndarray] = []
    h_ev_r8_c: list[np.ndarray] = []
    e_ev_c: list[np.ndarray] = []
    pol_c: list[np.ndarray] = []
    wdl_c: list[np.ndarray] = []
    hl_c: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            e = model.forward_prelude(xb)
            h = e
            for loop_i in range(cal_loops):
                h = model.forward_core_step(h, e, loop_idx=loop_i)
                if loop_i + 1 == 4:
                    h_cal_r4_c.append(h.numpy().astype(np.float32))
                if save_r8 and loop_i + 1 == 8:
                    h_cal_r8_c.append(h.numpy().astype(np.float32))

        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            e = model.forward_prelude(xb)
            if save_e_and_native:
                e_ev_c.append(e.numpy().astype(np.float32))
            h = e
            for loop_i in range(ev_loops):
                h = model.forward_core_step(h, e, loop_idx=loop_i)
                if loop_i + 1 == 4:
                    h_ev_r4_c.append(h.numpy().astype(np.float32))
                if save_r8 and loop_i + 1 == 8:
                    h_ev_r8_c.append(h.numpy().astype(np.float32))
            if save_e_and_native:
                out_coda = model.forward_coda(h)
                pol_c.append(out_coda["policy_logits"].numpy().astype(np.float32))
                wdl_c.append(out_coda["wdl_logits"].numpy().astype(np.float32))
                hl_c.append(out_coda["hl_gauss_logits"].numpy().astype(np.float32))

    save_dict: dict[str, np.ndarray] = {
        "h_cal_r4": np.concatenate(h_cal_r4_c, axis=0),
        "h_ev_r4": np.concatenate(h_ev_r4_c, axis=0),
    }
    if save_r8:
        save_dict["h_cal_r8"] = np.concatenate(h_cal_r8_c, axis=0)
        save_dict["h_ev_r8"] = np.concatenate(h_ev_r8_c, axis=0)
    if save_e_and_native:
        save_dict["e_ev"] = np.concatenate(e_ev_c, axis=0)
        save_dict["policy_logits"] = np.concatenate(pol_c, axis=0)
        save_dict["wdl_logits"] = np.concatenate(wdl_c, axis=0)
        save_dict["hl_gauss_logits"] = np.concatenate(hl_c, axis=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **save_dict)
    print(
        f"[INTERP #40] Extracted {label or cache_name} states in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    res: dict[str, Any] = {
        "h_cal_r4": save_dict["h_cal_r4"].astype(np.float64),
        "h_ev_r4": save_dict["h_ev_r4"].astype(np.float64),
    }
    if save_r8:
        res["h_cal_r8"] = save_dict["h_cal_r8"].astype(np.float64)
        res["h_ev_r8"] = save_dict["h_ev_r8"].astype(np.float64)
    if save_e_and_native:
        res["e_ev"] = torch.from_numpy(save_dict["e_ev"])
        res["native_out"] = {
            "policy_logits": save_dict["policy_logits"].astype(np.float64),
            "wdl_logits": save_dict["wdl_logits"].astype(np.float64),
            "hl_gauss_logits": save_dict["hl_gauss_logits"].astype(np.float64),
        }
    return res


def _continue_loop_graft_from_r4(
    loop_model: Any,
    e_eval: torch.Tensor,
    h_donor_eval: np.ndarray,
    h_recip_r4_eval: np.ndarray,
    key: PlatosKeyTransform | None,
    *,
    alpha: float,
    inject_r: int = 4,
    total_loops: int = 8,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Graft ``(1 - alpha) * h_r4 + alpha * T(h_donor)`` and continue loops ``r4 -> r8``."""
    if key is None or float(alpha) == 0.0:
        h_start = h_recip_r4_eval.astype(np.float32)
    else:
        mapped = np.asarray(key.transform(h_donor_eval), dtype=np.float64)
        h_start = ((1.0 - float(alpha)) * h_recip_r4_eval + float(alpha) * mapped).astype(
            np.float32
        )

    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, h_start.shape[0], batch_size):
            end = min(h_start.shape[0], start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            eb = e_eval[start:end]
            for loop_i in range(inject_r, total_loops):
                h = loop_model.forward_core_step(h, eb, loop_idx=loop_i)
            out = loop_model.forward_coda(h)
            pol_chunks.append(out["policy_logits"].numpy().astype(np.float64))
            wdl_chunks.append(out["wdl_logits"].numpy().astype(np.float64))
            hl_chunks.append(out["hl_gauss_logits"].numpy().astype(np.float64))
    return {
        "policy_logits": np.concatenate(pol_chunks, axis=0),
        "wdl_logits": np.concatenate(wdl_chunks, axis=0),
        "hl_gauss_logits": np.concatenate(hl_chunks, axis=0),
    }


def _continue_dense_graft_from_l12(
    dense_model: Any,
    h_donor_eval: np.ndarray,
    h_dense_l12_eval: np.ndarray,
    key: PlatosKeyTransform | None,
    *,
    alpha: float,
    inject_layer: int = 12,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Reverse graft ``(1 - alpha) * h_L12 + alpha * T(h_loop)`` and continue ``L12 -> L16``."""
    if key is None or float(alpha) == 0.0:
        h_start = h_dense_l12_eval.astype(np.float32)
    else:
        mapped = np.asarray(key.transform(h_donor_eval), dtype=np.float64)
        h_start = ((1.0 - float(alpha)) * h_dense_l12_eval + float(alpha) * mapped).astype(
            np.float32
        )

    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []
    n_blocks = len(dense_model.blocks)
    with torch.inference_mode():
        for start in range(0, h_start.shape[0], batch_size):
            end = min(h_start.shape[0], start + batch_size)
            h = torch.from_numpy(h_start[start:end])
            for i in range(inject_layer, n_blocks):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            out = dense_model.heads(dense_model.final_norm(h))
            pol_chunks.append(out["policy_logits"].numpy().astype(np.float64))
            wdl_chunks.append(out["wdl_logits"].numpy().astype(np.float64))
            hl_chunks.append(out["hl_gauss_logits"].numpy().astype(np.float64))
    return {
        "policy_logits": np.concatenate(pol_chunks, axis=0),
        "wdl_logits": np.concatenate(wdl_chunks, axis=0),
        "hl_gauss_logits": np.concatenate(hl_chunks, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #40 local CPU analysis ($0.00).")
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
    parser.add_argument("--seed", type=int, default=40)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #40] Starting | {sf_version} | threads={args.num_threads}", flush=True)

    # 1. Reconstruct exact 300 eval positions (seed=32) & 250 disjoint calib FEN4s (seed=33)
    #    using SEED_SF_CACHE_REL_PATHS ONLY so indices match INTERP #33 cached NPZs exactly.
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
        f"[INTERP #40] Disjoint split verified: n_calib={len(calib_fen4s)}, "
        f"n_eval={len(eval_fen4s)}, overlap={overlap_count}",
        flush=True,
    )

    # Now merge all extra SF-17.1 d=10 caches for maximum cache hits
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

    # 2. Load cached Dense-58M (L12) & prod_loop_50m (r=4) states from INTERP #33
    dense_npz = np.load(INTERP33_CACHE_DIR / "dense_states_and_outputs.npz")
    h_dense_cal = dense_npz["h_cal"].astype(np.float64)
    h_dense_ev = dense_npz["h_ev"].astype(np.float64)
    dense_out_pol = dense_npz["policy_logits"].astype(np.float64)

    base50m_npz = np.load(INTERP33_CACHE_DIR / "base_states_and_native.npz")
    h_prod50m_cal_r4 = base50m_npz["h_cal"].astype(np.float64)
    h_prod50m_ev_r4 = base50m_npz["h_ev_r4"].astype(np.float64)

    # Load cached native decoded arms from INTERP #33 & INTERP #39
    native_arms: dict[str, dict[str, Any]] = {}
    dense_arm = _load_arm_cache(INTERP33_CACHE_DIR / "arms" / "dense_58m.json")
    if dense_arm is None:
        raise FileNotFoundError("Missing cached INTERP #33 dense_58m.json arm")
    native_arms["dense_58m"] = dense_arm

    for arm_name in ("prod_loop_1m_r8", "loop_1m_scaled_pln_r8", "loop_50m_scaled_r8"):
        loaded = _load_arm_cache(INTERP39_ARMS_DIR / f"{arm_name}.json")
        if loaded is None:
            raise FileNotFoundError(f"Missing cached INTERP #39 arm: {arm_name}.json")
        native_arms[arm_name] = loaded

    specs = {s.model_id: s for s in default_checkpoint_specs()}

    # 3. Extract prod_loop_1m (r=4) states
    prod_1m_model = load_checkpoint_from_spec(
        specs["prod_loop_1m"], REPO_ROOT, device="cpu", strict=True
    )
    prod_1m_states = _extract_or_load_loop_r4_r8(
        prod_1m_model,
        "prod_loop_1m",
        x_calib,
        x_eval,
        save_r8=False,
        save_e_and_native=False,
        batch_size=int(args.batch_size),
        label="prod_loop_1m",
    )
    del prod_1m_model

    # 4. Extract loop_1m_scaled_pln (r=4, e_ev, native r=8) & run Part A grafting
    model_1m_pln = _load_safetensors_model(
        CKPT_1M_SCALED_PLN_REL, preset="loop_1m", loop_regime="ouro_halt"
    )
    pln_1m_states = _extract_or_load_loop_r4_r8(
        model_1m_pln,
        "loop_1m_scaled_pln",
        x_calib,
        x_eval,
        save_r8=False,
        save_e_and_native=True,
        total_loops=8,
        batch_size=int(args.batch_size),
        label="loop_1m_scaled_pln",
    )
    id_1m_out = _continue_loop_graft_from_r4(
        model_1m_pln,
        pln_1m_states["e_ev"][:8],
        h_dense_ev[:8],
        pln_1m_states["h_ev_r4"][:8],
        None,
        alpha=0.0,
        inject_r=4,
        total_loops=8,
        batch_size=8,
    )
    id_1m_err = float(
        np.max(
            np.abs(id_1m_out["policy_logits"] - pln_1m_states["native_out"]["policy_logits"][:8])
        )
    )
    if id_1m_err > 1e-4:
        raise RuntimeError(f"loop_1m_scaled_pln identity graft mismatch: {id_1m_err}")

    # 5. Extract loop_50m_scaled (r=4 and r=8) states
    model_50m_scaled = _load_safetensors_model(
        CKPT_50M_SCALED_REL, preset="loop_50m", loop_regime="ouro_halt"
    )
    scaled_50m_states = _extract_or_load_loop_r4_r8(
        model_50m_scaled,
        "loop_50m_scaled",
        x_calib,
        x_eval,
        save_r8=True,
        save_e_and_native=False,
        total_loops=8,
        batch_size=int(args.batch_size),
        label="loop_50m_scaled",
    )
    del model_50m_scaled

    # 6. Part A: Fit all exact orthogonal Procrustes maps (ortho_err < 1e-12)
    print("[INTERP #40] Fitting Part A orthogonal Procrustes maps...", flush=True)
    part_a_alignments: dict[str, dict[str, Any]] = {}
    a_p50_1m_base, _, _ = fit_and_eval_alignment_pair(
        h_prod50m_cal_r4,
        prod_1m_states["h_cal_r4"],
        h_prod50m_ev_r4,
        prod_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["prod_loop_50m_r4_to_prod_loop_1m_r4"] = a_p50_1m_base

    a_p50_1m_pln, _, _ = fit_and_eval_alignment_pair(
        h_prod50m_cal_r4,
        pln_1m_states["h_cal_r4"],
        h_prod50m_ev_r4,
        pln_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["prod_loop_50m_r4_to_loop_1m_scaled_pln_r4"] = a_p50_1m_pln

    a_d58_1m_base, _, _ = fit_and_eval_alignment_pair(
        h_dense_cal,
        prod_1m_states["h_cal_r4"],
        h_dense_ev,
        prod_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["dense_58m_l12_to_prod_loop_1m_r4"] = a_d58_1m_base

    a_d58_1m_pln, pk_d58_to_1m_pln, haar_d58_to_1m_pln = fit_and_eval_alignment_pair(
        h_dense_cal,
        pln_1m_states["h_cal_r4"],
        h_dense_ev,
        pln_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["dense_58m_l12_to_loop_1m_scaled_pln_r4"] = a_d58_1m_pln

    a_s50_1m_pln, _, _ = fit_and_eval_alignment_pair(
        scaled_50m_states["h_cal_r4"],
        pln_1m_states["h_cal_r4"],
        scaled_50m_states["h_ev_r4"],
        pln_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["loop_50m_scaled_r4_to_loop_1m_scaled_pln_r4"] = a_s50_1m_pln

    a_s50_1m_base, _, _ = fit_and_eval_alignment_pair(
        scaled_50m_states["h_cal_r4"],
        prod_1m_states["h_cal_r4"],
        scaled_50m_states["h_ev_r4"],
        prod_1m_states["h_ev_r4"],
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_a_alignments["loop_50m_scaled_r4_to_prod_loop_1m_r4"] = a_s50_1m_base

    # Part A zero-gradient grafting: Dense-58M L12 -> loop_1m_scaled_pln r=4 -> r=8 (alpha=0.6)
    print(
        "[INTERP #40] Running Part A grafting (Dense-58M L12 -> loop_1m_scaled_pln)...", flush=True
    )
    part_a_proc_key = f"part_a_d58_to_1mpln_proc_a{PART_A_GRAFT_ALPHA:.1f}"
    part_a_proc_arm = _load_arm_cache(ARMS_CACHE_DIR / f"{part_a_proc_key}.json")
    if part_a_proc_arm is None:
        out_a = _continue_loop_graft_from_r4(
            model_1m_pln,
            pln_1m_states["e_ev"],
            h_dense_ev,
            pln_1m_states["h_ev_r4"],
            pk_d58_to_1m_pln,
            alpha=PART_A_GRAFT_ALPHA,
            inject_r=4,
            total_loops=8,
            batch_size=int(args.batch_size),
        )
        part_a_proc_arm = _decode_outputs(out_a, eval_positions)
        _save_arm_cache(part_a_proc_key, part_a_proc_arm)

    part_a_haar_arms: dict[int, dict[str, Any]] = {}
    for s, hk in zip(DEFAULT_HAAR_SEEDS, haar_d58_to_1m_pln, strict=True):
        hk_name = f"part_a_d58_to_1mpln_haar_s{s}_a{PART_A_GRAFT_ALPHA:.1f}"
        arm_h = _load_arm_cache(ARMS_CACHE_DIR / f"{hk_name}.json")
        if arm_h is None:
            out_h = _continue_loop_graft_from_r4(
                model_1m_pln,
                pln_1m_states["e_ev"],
                h_dense_ev,
                pln_1m_states["h_ev_r4"],
                hk,
                alpha=PART_A_GRAFT_ALPHA,
                inject_r=4,
                total_loops=8,
                batch_size=int(args.batch_size),
            )
            arm_h = _decode_outputs(out_h, eval_positions)
            _save_arm_cache(hk_name, arm_h)
        part_a_haar_arms[int(s)] = arm_h
    del model_1m_pln

    # 7. Part B: Fit reverse Procrustes maps (Loop -> Dense-58M L12)
    print("[INTERP #40] Fitting Part B reverse orthogonal Procrustes maps...", flush=True)
    part_b_alignments: dict[str, dict[str, Any]] = {}
    b_prod50m_d58, _, _ = fit_and_eval_alignment_pair(
        h_prod50m_cal_r4,
        h_dense_cal,
        h_prod50m_ev_r4,
        h_dense_ev,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_b_alignments["prod_loop_50m_r4_to_dense_58m_l12"] = b_prod50m_d58

    b_s50_r4_d58, pk_s50_r4_to_d58, haar_s50_r4_to_d58 = fit_and_eval_alignment_pair(
        scaled_50m_states["h_cal_r4"],
        h_dense_cal,
        scaled_50m_states["h_ev_r4"],
        h_dense_ev,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_b_alignments["loop_50m_scaled_r4_to_dense_58m_l12"] = b_s50_r4_d58

    b_s50_r8_d58, pk_s50_r8_to_d58, haar_s50_r8_to_d58 = fit_and_eval_alignment_pair(
        scaled_50m_states["h_cal_r8"],
        h_dense_cal,
        scaled_50m_states["h_ev_r8"],
        h_dense_ev,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    part_b_alignments["loop_50m_scaled_r8_to_dense_58m_l12"] = b_s50_r8_d58

    # 8. Part B reverse zero-gradient grafting into Dense-58M L12 (blocks 12..15 -> heads)
    print("[INTERP #40] Loading Dense-58M for Part B L12->L16 reverse grafting...", flush=True)
    dense_model = load_checkpoint_from_spec(
        specs["prod_scale_50m"], REPO_ROOT, device="cpu", strict=True
    )

    # Verify exact cache alignment on first 2 calibration positions & L12->L16 identity graft
    with torch.inference_mode():
        h_chk = dense_model.embedder(x_calib[:2])
        for i in range(12):
            h_chk, _ = dense_model.blocks[i](
                h_chk, shared_smolgen_proj=dense_model.shared_smolgen_proj
            )
    dense_cal_cache_err = float(np.max(np.abs(h_chk.numpy() - h_dense_cal[:2])))
    if dense_cal_cache_err > 1e-3:
        raise RuntimeError(f"Dense-58M calib cache alignment error: {dense_cal_cache_err}")

    id_dense_out = _continue_dense_graft_from_l12(
        dense_model,
        scaled_50m_states["h_ev_r4"][:8],
        h_dense_ev[:8],
        None,
        alpha=0.0,
        inject_layer=12,
        batch_size=8,
    )
    id_dense_err = float(np.max(np.abs(id_dense_out["policy_logits"] - dense_out_pol[:8])))
    if id_dense_err > 1e-4:
        raise RuntimeError(f"Dense-58M L12 identity graft mismatch: {id_dense_err}")

    part_b_r4_proc_arms: dict[float, dict[str, Any]] = {}
    part_b_r4_haar_arms: dict[int, dict[str, Any]] = {}
    part_b_r8_proc_arms: dict[float, dict[str, Any]] = {}
    part_b_r8_haar_arms: dict[int, dict[str, Any]] = {}

    for tap_label, h_don_ev, pk_rev, haar_rev, proc_dict, haar_dict in (
        (
            "r4",
            scaled_50m_states["h_ev_r4"],
            pk_s50_r4_to_d58,
            haar_s50_r4_to_d58,
            part_b_r4_proc_arms,
            part_b_r4_haar_arms,
        ),
        (
            "r8",
            scaled_50m_states["h_ev_r8"],
            pk_s50_r8_to_d58,
            haar_s50_r8_to_d58,
            part_b_r8_proc_arms,
            part_b_r8_haar_arms,
        ),
    ):
        for alpha in PART_B_ALPHAS:
            k_name = f"part_b_s50_{tap_label}_to_d58_proc_a{alpha:.1f}"
            arm = _load_arm_cache(ARMS_CACHE_DIR / f"{k_name}.json")
            if arm is None:
                t_g = time.perf_counter()
                out_g = _continue_dense_graft_from_l12(
                    dense_model,
                    h_don_ev,
                    h_dense_ev,
                    pk_rev,
                    alpha=float(alpha),
                    inject_layer=12,
                    batch_size=int(args.batch_size),
                )
                arm = _decode_outputs(out_g, eval_positions)
                _save_arm_cache(k_name, arm)
                print(
                    f"[INTERP #40] Inferred {k_name} in {time.perf_counter() - t_g:.1f}s.",
                    flush=True,
                )
            proc_dict[float(alpha)] = arm

        for s, hk in zip(DEFAULT_HAAR_SEEDS, haar_rev, strict=True):
            k_name = f"part_b_s50_{tap_label}_to_d58_haar_s{s}_a{PART_B_HAAR_ALPHA:.1f}"
            arm = _load_arm_cache(ARMS_CACHE_DIR / f"{k_name}.json")
            if arm is None:
                t_g = time.perf_counter()
                out_g = _continue_dense_graft_from_l12(
                    dense_model,
                    h_don_ev,
                    h_dense_ev,
                    hk,
                    alpha=float(PART_B_HAAR_ALPHA),
                    inject_layer=12,
                    batch_size=int(args.batch_size),
                )
                arm = _decode_outputs(out_g, eval_positions)
                _save_arm_cache(k_name, arm)
                print(
                    f"[INTERP #40] Inferred {k_name} in {time.perf_counter() - t_g:.1f}s.",
                    flush=True,
                )
            haar_dict[int(s)] = arm
    del dense_model

    # 9. Evaluate any missing unique post-move FEN4s with SF-17.1 d=10
    all_arms_list: list[dict[str, Any]] = [
        *native_arms.values(),
        part_a_proc_arm,
        *part_a_haar_arms.values(),
        *part_b_r4_proc_arms.values(),
        *part_b_r4_haar_arms.values(),
        *part_b_r8_proc_arms.values(),
        *part_b_r8_haar_arms.values(),
    ]
    unique_post_fens: dict[str, str] = {}
    for arm in all_arms_list:
        for pf4, pf_full in arm["post_fens"].items():
            if pf4 not in unique_post_fens:
                unique_post_fens[pf4] = pf_full

    newly_eval_count = _evaluate_missing_fens(
        unique_post_fens,
        sf_cache,
        local_sf_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )

    for arm in all_arms_list:
        _attach_cp_losses(arm, eval_positions, sf_cache)

    # 10. Pure float64 statistical analysis
    phases = [str(p["phase"]) for p in eval_positions]
    target_win_prob = np.array(
        [float(p["sf_win_prob_mover"]) for p in eval_positions], dtype=np.float64
    )
    sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in eval_positions], dtype=np.float64)

    natives_summary = {
        name: summarize_native_arm(
            arm,
            phases=phases,
            target_win_prob=target_win_prob,
            sf_cp_mover=sf_cp_mover,
        )
        for name, arm in native_arms.items()
    }

    part_a_geom = summarize_part_a_geometry(part_a_alignments, ortho_tol=DEFAULT_ORTHO_TOL)
    part_a_graft = evaluate_part_a_graft(
        procrustes_arm=part_a_proc_arm,
        haar_arms_by_seed=part_a_haar_arms,
        native_recip_arm=native_arms["loop_1m_scaled_pln_r8"],
        donor_arm=native_arms["dense_58m"],
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        alpha=PART_A_GRAFT_ALPHA,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    part_b_r4_eval = evaluate_part_b_reverse_donor(
        donor_label="loop_50m_scaled_r4",
        procrustes_arms_by_alpha=part_b_r4_proc_arms,
        haar_arms_by_seed=part_b_r4_haar_arms,
        native_dense_arm=native_arms["dense_58m"],
        donor_native_arm=native_arms["loop_50m_scaled_r8"],
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        haar_alpha=PART_B_HAAR_ALPHA,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 50,
    )
    part_b_r8_eval = evaluate_part_b_reverse_donor(
        donor_label="loop_50m_scaled_r8",
        procrustes_arms_by_alpha=part_b_r8_proc_arms,
        haar_arms_by_seed=part_b_r8_haar_arms,
        native_dense_arm=native_arms["dense_58m"],
        donor_native_arm=native_arms["loop_50m_scaled_r8"],
        phases=phases,
        target_win_prob=target_win_prob,
        sf_cp_mover=sf_cp_mover,
        haar_alpha=PART_B_HAAR_ALPHA,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 80,
    )
    part_b_summary = summarize_part_b_reverse_asymmetry(
        alignments=part_b_alignments,
        donor_r4_eval=part_b_r4_eval,
        donor_r8_eval=part_b_r8_eval,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )

    elapsed = float(time.perf_counter() - t_start)
    report: dict[str, Any] = {
        "schema_version": "interp40_v1",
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
            "dense_58m_calib_cache_max_abs_diff": dense_cal_cache_err,
            "dense_58m_l12_identity_max_abs_diff": id_dense_err,
            "loop_1m_scaled_pln_r4_identity_max_abs_diff": id_1m_err,
        },
        "checkpoints": {
            "loop_1m_scaled_pln": CKPT_1M_SCALED_PLN_REL,
            "loop_50m_scaled": CKPT_50M_SCALED_REL,
            "prod_loop_1m": specs["prod_loop_1m"].relative_path,
            "prod_loop_50m": specs["prod_loop_50m"].relative_path,
            "dense_58m": specs["prod_scale_50m"].relative_path,
        },
        "natives": natives_summary,
        "part_a_platonic_distill_geometry": {
            "geometry": part_a_geom,
            "graft_dense_l12_to_loop1m_pln_r4": part_a_graft,
        },
        "part_b_reverse_asymmetry": part_b_summary,
    }

    summary = build_compact_interp40_summary(report)

    verify_no_forbidden_paths(report)
    verify_no_nan_inf(report)
    verify_no_forbidden_paths(summary)
    verify_no_nan_inf(summary)

    _atomic_write_json(OUT_DIR / "interp40_report.json", report)
    _atomic_write_json(OUT_DIR / "interp40_summary.json", summary)
    print(
        f"[INTERP #40] Complete in {elapsed:.1f}s -> {OUT_DIR / 'interp40_summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
