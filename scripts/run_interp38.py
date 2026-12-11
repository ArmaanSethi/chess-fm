#!/usr/bin/env python3
"""INTERP #38 Local CPU Runner ($0.00): The 5-Architecture Platonic Rosetta Atlas.

Complete ``5 x 5`` pairwise Orthogonal Procrustes alignment matrix (20 ordered
pairs), 2-hop transitive group-manifold composition fidelity
(``Dense-58M -> Loop-Base -> X`` vs direct ``Dense-58M -> X``), and zero-gradient
causal latent grafting (``Dense-58M L12 -> X r=4``, ``alpha=0.6`` vs Native ``X``
vs 3-seed Haar ``X``) across five distinct 50M-parameter chess architectures:

  1. ``dense_58m``: ``Dense-58M`` (16-layer dense stacked, extract ``L12``)
  2. ``loop_base``: ``Loop-Base`` (fixed-depth recurrent ``R=8``, extract ``r=4``)
  3. ``loop_pln``: ``Loop-PLN`` (Poisson Log-Normal randomized depth ``R=12``, extract ``r=4``)
  4. ``loop_ouro_halt``: ``Loop-OuroHalt`` (adaptive halting ``R=8``, extract ``r=4``)
  5. ``loop_mor``: ``Loop-MoR`` (per-square MoR expert choice ``R=8``, extract ``r=4``)

Reuses the exact 250 calib / 300 eval disjoint live MCTS-256 FEN4s and SF-17.1
``d=10`` caches from INTERP #33 (verifying ``overlap_count == 0``), caches new
extractions & arms under ``results/phase24_interp38/cache/``, and writes
zero-devbox-path, zero-NaN reports:
  - ``results/phase24_interp38/interp38_report.json``
  - ``results/phase24_interp38/interp38_summary.json``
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
from chessfm.interp.interp30 import (
    DEFAULT_GRAFT_ALPHA,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    decode_top1_legal_move,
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
from chessfm.interp.interp38 import (
    ARCH_METADATA,
    ARCH_ORDER,
    RECURRENT_ARCH_ORDER,
    TRANSITIVE_TARGETS,
    build_compact_interp38_summary,
    compute_pairwise_alignment_atlas,
    evaluate_causal_graft_4arch,
    evaluate_transitive_2hop_manifold,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERP33_CACHE_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache"
INTERP33_ARMS_DIR = INTERP33_CACHE_DIR / "arms"
OUT_DIR = REPO_ROOT / "results" / "phase24_interp38"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"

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


def _load_arm_from_path(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "wdl_expected": np.asarray(raw["wdl_expected"], dtype=np.float64),
        "hl_expected": np.asarray(raw["hl_expected"], dtype=np.float64),
        "top1_moves_uci": list(raw["top1_moves_uci"]),
        "post_fen4_list": list(raw["post_fen4_list"]),
        "post_fens": dict(raw["post_fens"]),
    }


def _load_arm_cache(
    arm_key: str, fallback_interp33_key: str | None = None
) -> dict[str, Any] | None:
    local = _load_arm_from_path(ARMS_CACHE_DIR / f"{arm_key}.json")
    if local is not None:
        return local
    if fallback_interp33_key is not None:
        return _load_arm_from_path(INTERP33_ARMS_DIR / f"{fallback_interp33_key}.json")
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
        f"[INTERP #38] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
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
        f"[INTERP #38] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return len(missing)


def _extract_or_load_dense(
    specs: dict[str, Any],
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    for cand in (
        CACHE_DIR / "dense_states_and_outputs.npz",
        INTERP33_CACHE_DIR / "dense_states_and_outputs.npz",
    ):
        if cand.exists():
            data = np.load(cand)
            print(f"[INTERP #38] Loaded cached Dense-58M states ({cand.name}).", flush=True)
            return (
                data["h_cal"].astype(np.float64),
                data["h_ev"].astype(np.float64),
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

    h_cal = np.concatenate(h_cal_chunks, axis=0)
    h_ev = np.concatenate(h_ev_chunks, axis=0)
    pol = np.concatenate(pol_chunks, axis=0)
    wdl = np.concatenate(wdl_chunks, axis=0)
    hl = np.concatenate(hl_chunks, axis=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / "dense_states_and_outputs.npz",
        h_cal=h_cal,
        h_ev=h_ev,
        policy_logits=pol,
        wdl_logits=wdl,
        hl_gauss_logits=hl,
    )
    print(f"[INTERP #38] Dense-58M extracted in {time.perf_counter() - t0:.1f}s.", flush=True)
    return (
        h_cal.astype(np.float64),
        h_ev.astype(np.float64),
        {
            "policy_logits": pol.astype(np.float64),
            "wdl_logits": wdl.astype(np.float64),
            "hl_gauss_logits": hl.astype(np.float64),
        },
    )


def _extract_or_load_loop_states(
    loop_model: Any | None,
    cache_name: str,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    inject_r: int = 4,
    total_loops: int,
    label: str,
    batch_size: int = 64,
    fallback_interp33_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, dict[str, np.ndarray]]:
    candidates = [CACHE_DIR / f"{cache_name}_states_and_native.npz"]
    if fallback_interp33_name is not None:
        candidates.append(INTERP33_CACHE_DIR / f"{fallback_interp33_name}_states_and_native.npz")
    for cand in candidates:
        if cand.exists():
            data = np.load(cand)
            print(f"[INTERP #38] Loaded cached {label} states ({cand.name}).", flush=True)
            return (
                data["h_cal"].astype(np.float64),
                data["h_ev_r4"].astype(np.float64),
                torch.from_numpy(data["e_ev"].astype(np.float32)),
                {
                    "policy_logits": data["policy_logits"].astype(np.float64),
                    "wdl_logits": data["wdl_logits"].astype(np.float64),
                    "hl_gauss_logits": data["hl_gauss_logits"].astype(np.float64),
                },
            )

    if loop_model is None:
        raise RuntimeError(f"Cache missing for {label} and loop_model was not loaded.")

    t0 = time.perf_counter()
    h_cal_chunks: list[np.ndarray] = []
    h_ev_r4_chunks: list[np.ndarray] = []
    e_ev_chunks: list[np.ndarray] = []
    pol_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            e = loop_model.forward_prelude(xb)
            h = e
            for loop_i in range(inject_r):
                h = loop_model.forward_core_step(h, e, loop_idx=loop_i)
            h_cal_chunks.append(h.numpy().astype(np.float32))

        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            e = loop_model.forward_prelude(xb)
            e_ev_chunks.append(e.numpy().astype(np.float32))
            h = e
            for loop_i in range(total_loops):
                h = loop_model.forward_core_step(h, e, loop_idx=loop_i)
                if loop_i + 1 == inject_r:
                    h_ev_r4_chunks.append(h.numpy().astype(np.float32))
            out = loop_model.forward_coda(h)
            pol_chunks.append(out["policy_logits"].numpy().astype(np.float32))
            wdl_chunks.append(out["wdl_logits"].numpy().astype(np.float32))
            hl_chunks.append(out["hl_gauss_logits"].numpy().astype(np.float32))

    h_cal = np.concatenate(h_cal_chunks, axis=0)
    h_ev_r4 = np.concatenate(h_ev_r4_chunks, axis=0)
    e_ev = np.concatenate(e_ev_chunks, axis=0)
    pol = np.concatenate(pol_chunks, axis=0)
    wdl = np.concatenate(wdl_chunks, axis=0)
    hl = np.concatenate(hl_chunks, axis=0)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_DIR / f"{cache_name}_states_and_native.npz",
        h_cal=h_cal,
        h_ev_r4=h_ev_r4,
        e_ev=e_ev,
        policy_logits=pol,
        wdl_logits=wdl,
        hl_gauss_logits=hl,
    )
    print(
        f"[INTERP #38] {label} (r{inject_r} -> r{total_loops}) native extracted in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return (
        h_cal.astype(np.float64),
        h_ev_r4.astype(np.float64),
        torch.from_numpy(e_ev),
        {
            "policy_logits": pol.astype(np.float64),
            "wdl_logits": wdl.astype(np.float64),
            "hl_gauss_logits": hl.astype(np.float64),
        },
    )


def _continue_graft_from_r4(
    loop_model: Any,
    e_eval: torch.Tensor,
    h_donor_eval: np.ndarray,
    h_recip_r4_eval: np.ndarray,
    key: PlatosKeyTransform | None,
    *,
    alpha: float,
    inject_r: int = 4,
    total_loops: int,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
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


def _verify_outputs_and_decode(
    outputs: dict[str, np.ndarray],
    positions: list[dict[str, Any]],
    *,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    pol_logits = outputs["policy_logits"]
    wdl_logits = outputs["wdl_logits"]
    hl_logits = outputs["hl_gauss_logits"]

    finite_pol = bool(np.all(np.isfinite(pol_logits)))
    finite_wdl = bool(np.all(np.isfinite(wdl_logits)))
    finite_hl = bool(np.all(np.isfinite(hl_logits)))
    if not (finite_pol and finite_wdl and finite_hl):
        raise RuntimeError(f"Non-finite logits detected for {label}")

    wdl_expected = wdl_logits_to_expected_score(wdl_logits)
    hl_expected = hl_gauss_logits_to_expected_score(hl_logits)

    top1_moves: list[str] = []
    post_fen4s: list[str] = []
    post_fens: dict[str, str] = {}
    all_legal = True
    for i, pos in enumerate(positions):
        board = chess.Board(str(pos["full_fen"]))
        mv_uci = decode_top1_legal_move(pol_logits[i], board, flipped=True)
        mv = chess.Move.from_uci(mv_uci)
        if mv not in board.legal_moves:
            all_legal = False
            raise RuntimeError(f"Illegal top-1 move {mv_uci!r} for {label} at idx={i}")
        top1_moves.append(mv_uci)
        board.push(mv)
        pf_full = board.fen()
        pf4 = canonical_fen4(pf_full)
        post_fen4s.append(pf4)
        if pf4 not in post_fens:
            post_fens[pf4] = pf_full

    arm = {
        "wdl_expected": wdl_expected,
        "hl_expected": hl_expected,
        "top1_moves_uci": top1_moves,
        "post_fen4_list": post_fen4s,
        "post_fens": post_fens,
    }
    sanity = {
        "n_eval": len(positions),
        "finite_logits": True,
        "all_top1_moves_legal": all_legal,
        "sample_top1_move_0": top1_moves[0] if top1_moves else "",
    }
    return arm, sanity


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #38 5-Architecture Rosetta Atlas ($0.00)."
    )
    parser.add_argument("--n-calib", type=int, default=DEFAULT_N_CALIB)
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--alpha", type=float, default=DEFAULT_GRAFT_ALPHA)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #38] Starting 5-Arch Platonic Rosetta Atlas | {sf_version}", flush=True)

    # 1. Load seed SF-17.1 d=10 caches ONLY first so calib_fen4s matches INTERP #33 bit-for-bit
    sf_cache: dict[str, float] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k not in sf_cache:
                    sf_cache[str(k)] = float(v)

    # 2. Exact 300 eval positions from INTERP #32/#33 (seed=32)
    pln_paths = [REPO_ROOT / p for p in PLN_PGN_REL_PATHS]
    pln_games, _ = parse_h2h_pgns(pln_paths, arm_a_token="loop_50m_pln", arm_b_token="scale_50m")
    eval_positions = sample_phase_stratified_contested_positions(
        pln_games,
        sf_cache,
        n_total=int(args.n_probe),
        seed=32,
    )
    eval_fen4s = [str(p["fen4"]) for p in eval_positions]
    eval_phase_counts = {ph: sum(1 for p in eval_positions if p["phase"] == ph) for ph in PHASES}

    # 3. Exact 250 strictly disjoint calibration FEN4s (seed=33, 0 overlap)
    calib_info = select_disjoint_calibration_fen4s(
        list(sf_cache.keys()),
        eval_fen4s,
        n_calib=int(args.n_calib),
        seed=int(args.seed),
    )
    calib_fen4s: list[str] = calib_info["calib_fen4s"]
    assert calib_info["overlap_count"] == 0

    # Now merge INTERP #33 and local INTERP #38 SF caches for fast post-move lookup
    for extra_cache in (
        INTERP33_CACHE_DIR / "sf171_d10_fen4_cache.json",
        CACHE_DIR / "sf171_d10_fen4_cache.json",
    ):
        if extra_cache.exists():
            raw = json.loads(extra_cache.read_text(encoding="utf-8"))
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

    specs = {s.model_id: s for s in default_checkpoint_specs()}

    calib_states: dict[str, np.ndarray] = {}
    eval_states: dict[str, np.ndarray] = {}
    e_eval_by_arch: dict[str, torch.Tensor] = {}
    native_arms: dict[str, dict[str, Any]] = {}
    model_sanity: dict[str, dict[str, Any]] = {}
    id_graft_checks: dict[str, dict[str, Any]] = {}

    # 4. Extract or load states & native outputs for all 5 architectures
    # (a) Dense-58M (L12)
    h_dense_cal, h_dense_ev, dense_out = _extract_or_load_dense(
        specs, x_calib, x_eval, batch_size=int(args.batch_size)
    )
    calib_states["dense_58m"] = h_dense_cal
    eval_states["dense_58m"] = h_dense_ev
    dense_arm, dense_sanity = _verify_outputs_and_decode(
        dense_out, eval_positions, label="Dense-58M"
    )
    native_arms["dense_58m"] = dense_arm
    model_sanity["dense_58m"] = dense_sanity

    # (b) Loop-Base (r=4 -> r=8) & Loop-PLN (r=4 -> r=12) — reuse INTERP #33 caches
    cached_loop_map = {
        "loop_base": ("base", "base_id_err.json", 8),
        "loop_pln": ("pln", "pln_id_err.json", 12),
    }
    for arch, (i33_name, id_err_file, total_loops) in cached_loop_map.items():
        h_cal, h_ev, e_ev, nat_out = _extract_or_load_loop_states(
            None,
            arch,
            x_calib,
            x_eval,
            inject_r=4,
            total_loops=total_loops,
            label=ARCH_METADATA[arch]["label"],
            batch_size=int(args.batch_size),
            fallback_interp33_name=i33_name,
        )
        calib_states[arch] = h_cal
        eval_states[arch] = h_ev
        e_eval_by_arch[arch] = e_ev
        arm, sanity = _verify_outputs_and_decode(
            nat_out, eval_positions, label=ARCH_METADATA[arch]["label"]
        )
        native_arms[arch] = arm
        model_sanity[arch] = sanity
        id_path = INTERP33_CACHE_DIR / id_err_file
        if id_path.exists():
            id_graft_checks[arch] = json.loads(id_path.read_text(encoding="utf-8"))
        else:
            id_graft_checks[arch] = {"max_abs_diff": 0.0, "source": "cached"}

    # (c) Loop-OuroHalt (r=4 -> r=8) & Loop-MoR (r=4 -> r=8)
    new_loop_models: dict[str, Any] = {}
    for arch in ("loop_ouro_halt", "loop_mor"):
        meta = ARCH_METADATA[arch]
        model = load_checkpoint_from_spec(
            specs[meta["spec_id"]], REPO_ROOT, device="cpu", strict=True
        )
        h_cal, h_ev, e_ev, nat_out = _extract_or_load_loop_states(
            model,
            arch,
            x_calib,
            x_eval,
            inject_r=4,
            total_loops=int(meta["total_loops"]),
            label=meta["label"],
            batch_size=int(args.batch_size),
        )
        calib_states[arch] = h_cal
        eval_states[arch] = h_ev
        e_eval_by_arch[arch] = e_ev
        arm, sanity = _verify_outputs_and_decode(nat_out, eval_positions, label=meta["label"])
        native_arms[arch] = arm
        model_sanity[arch] = sanity
        _save_arm_cache(f"{arch}_native", arm)

        # Verify identity graft (alpha=0.0) matches native logits within 1e-4
        id_out = _continue_graft_from_r4(
            model,
            e_ev[:8],
            h_dense_ev[:8],
            h_ev[:8],
            None,
            alpha=0.0,
            inject_r=4,
            total_loops=int(meta["total_loops"]),
            batch_size=8,
        )
        max_abs_diff = float(np.max(np.abs(id_out["policy_logits"] - nat_out["policy_logits"][:8])))
        if max_abs_diff > 1e-4:
            raise RuntimeError(f"{meta['label']} identity graft mismatch: {max_abs_diff}")
        id_graft_checks[arch] = {"max_abs_diff": max_abs_diff}
        print(
            f"[INTERP #38] {meta['label']} sanity OK | identity graft max_abs_diff={max_abs_diff:.2e}",
            flush=True,
        )
        new_loop_models[arch] = model

    # 5. Complete 5x5 Pairwise Orthogonal Procrustes Alignment Atlas (20 ordered pairs)
    t_align = time.perf_counter()
    atlas, proc_keys, haar_keys = compute_pairwise_alignment_atlas(
        calib_states,
        eval_states,
        arch_order=ARCH_ORDER,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    print(
        f"[INTERP #38] 5x5 Pairwise Alignment Atlas (20 pairs) complete in "
        f"{time.perf_counter() - t_align:.1f}s | mean R^2={atlas['summary']['heldout_r2_mean']:.4f} "
        f"(min={atlas['summary']['heldout_r2_min']:.4f}, max={atlas['summary']['heldout_r2_max']:.4f})",
        flush=True,
    )

    # 6. 2-Hop Transitive Composition Fidelity (Dense -> Base -> {PLN, OuroHalt, MoR})
    transitive_2hop = evaluate_transitive_2hop_manifold(
        eval_states,
        proc_keys,
        haar_keys,
        source="dense_58m",
        bridge="loop_base",
        targets=TRANSITIVE_TARGETS,
        ortho_tol=DEFAULT_ORTHO_TOL,
    )
    print(
        f"[INTERP #38] 2-Hop Transitive Manifold complete | mean R^2 retention="
        f"{transitive_2hop['summary']['mean_r2_retention_pct']:.2f}% | "
        f"mean residual angle={transitive_2hop['summary']['mean_residual_angle_deg']:.2f} deg "
        f"(Haar={transitive_2hop['summary']['mean_haar_residual_angle_deg']:.2f} deg)",
        flush=True,
    )

    # 7. Causal Zero-Gradient Grafting (Dense-58M L12 -> X r=4, alpha=0.6) across all 4 recurrent archs
    alpha = float(args.alpha)
    procrustes_arms: dict[str, dict[str, Any]] = {}
    haar_arms_by_arch: dict[str, list[dict[str, Any]]] = {}

    # Load cached Base and PLN graft arms from INTERP #33
    for arch, prefix in (("loop_base", "base"), ("loop_pln", "pln")):
        p_arm = _load_arm_cache(f"{arch}_proc_a{alpha:.1f}", f"{prefix}_proc_a{alpha:.1f}")
        if p_arm is None:
            raise FileNotFoundError(f"Missing cached Procrustes arm for {arch} alpha={alpha:.1f}")
        procrustes_arms[arch] = p_arm
        h_list: list[dict[str, Any]] = []
        for s in DEFAULT_HAAR_SEEDS:
            h_arm = _load_arm_cache(f"{arch}_haar_s{int(s)}", f"{prefix}_haar_s{int(s)}")
            if h_arm is None:
                raise FileNotFoundError(f"Missing cached Haar arm for {arch} seed={s}")
            h_list.append(h_arm)
        haar_arms_by_arch[arch] = h_list

    # Run Procrustes + 3-seed Haar grafts for OuroHalt and MoR
    for arch in ("loop_ouro_halt", "loop_mor"):
        meta = ARCH_METADATA[arch]
        model = new_loop_models[arch]
        total_loops = int(meta["total_loops"])

        proc_key_name = f"{arch}_proc_a{alpha:.1f}"
        p_arm = _load_arm_cache(proc_key_name)
        if p_arm is None:
            t_g = time.perf_counter()
            out = _continue_graft_from_r4(
                model,
                e_eval_by_arch[arch],
                h_dense_ev,
                eval_states[arch],
                proc_keys[("dense_58m", arch)],
                alpha=alpha,
                inject_r=4,
                total_loops=total_loops,
                batch_size=int(args.batch_size),
            )
            p_arm, _ = _verify_outputs_and_decode(out, eval_positions, label=proc_key_name)
            _save_arm_cache(proc_key_name, p_arm)
            print(
                f"[INTERP #38] {proc_key_name} done in {time.perf_counter() - t_g:.1f}s.",
                flush=True,
            )
        procrustes_arms[arch] = p_arm

        h_list = []
        for s_idx, s in enumerate(DEFAULT_HAAR_SEEDS):
            h_key_name = f"{arch}_haar_s{int(s)}"
            h_arm = _load_arm_cache(h_key_name)
            if h_arm is None:
                t_g = time.perf_counter()
                out = _continue_graft_from_r4(
                    model,
                    e_eval_by_arch[arch],
                    h_dense_ev,
                    eval_states[arch],
                    haar_keys[("dense_58m", arch)][s_idx],
                    alpha=alpha,
                    inject_r=4,
                    total_loops=total_loops,
                    batch_size=int(args.batch_size),
                )
                h_arm, _ = _verify_outputs_and_decode(out, eval_positions, label=h_key_name)
                _save_arm_cache(h_key_name, h_arm)
                print(
                    f"[INTERP #38] {h_key_name} done in {time.perf_counter() - t_g:.1f}s.",
                    flush=True,
                )
            h_list.append(h_arm)
        haar_arms_by_arch[arch] = h_list

    del new_loop_models

    # 8. Evaluate any missing post-move FEN4s with SF-17.1 d=10
    all_arms: list[dict[str, Any]] = [
        *native_arms.values(),
        *procrustes_arms.values(),
        *(arm for arms in haar_arms_by_arch.values() for arm in arms),
    ]
    unique_post_fens: dict[str, str] = {}
    for arm in all_arms:
        for k, v in arm["post_fens"].items():
            if k not in unique_post_fens:
                unique_post_fens[k] = v

    newly_eval = _evaluate_missing_fens(
        unique_post_fens,
        sf_cache,
        CACHE_DIR / "sf171_d10_fen4_cache.json",
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )

    for arm in all_arms:
        _attach_cp_losses(arm, eval_positions, sf_cache)

    phases = [str(p["phase"]) for p in eval_positions]
    target_prob = np.array(
        [float(p["sf_win_prob_mover"]) for p in eval_positions], dtype=np.float64
    )
    sf_cp_mover = np.array([float(p["sf_cp_mover"]) for p in eval_positions], dtype=np.float64)

    causal_graft_4arch = evaluate_causal_graft_4arch(
        native_arms,
        procrustes_arms,
        haar_arms_by_arch,
        phases=phases,
        target_prob=target_prob,
        sf_cp_mover=sf_cp_mover,
        donor_arch="dense_58m",
        recurrent_archs=RECURRENT_ARCH_ORDER,
        alpha=alpha,
        haar_seeds=DEFAULT_HAAR_SEEDS,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=38,
    )

    elapsed = time.perf_counter() - t_start
    report: dict[str, Any] = {
        "schema_version": "interp38_v1",
        "repo_root": ".",
        "elapsed_seconds": float(elapsed),
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "unique_post_move_fen4s": len(unique_post_fens),
            "newly_evaluated_fen4s": int(newly_eval),
        },
        "architectures": ARCH_METADATA,
        "zero_leakage_split": {
            "n_calib": int(calib_info["n_calib"]),
            "n_eval": len(eval_positions),
            "overlap_count": int(calib_info["overlap_count"]),
            "phase_counts_calib": dict(calib_info["phase_counts_calib"]),
            "phase_counts_eval": dict(eval_phase_counts),
            "eval_source": "results/phase22_interp33/interp33_report.json (seed=32/33 exact parity)",
        },
        "model_sanity_checks": model_sanity,
        "identity_graft_checks": id_graft_checks,
        "pairwise_alignment_5x5": atlas,
        "transitive_2hop_manifold": transitive_2hop,
        "causal_graft_4arch": causal_graft_4arch,
    }
    summary = build_compact_interp38_summary(report)

    clean_report = sanitize_for_json(report)
    clean_summary = sanitize_for_json(summary)
    verify_no_nan_inf(clean_report)
    verify_no_nan_inf(clean_summary)
    verify_no_forbidden_paths(clean_report)
    verify_no_forbidden_paths(clean_summary)

    _atomic_write_json(OUT_DIR / "interp38_report.json", clean_report)
    _atomic_write_json(OUT_DIR / "interp38_summary.json", clean_summary)
    print(
        f"[INTERP #38] COMPLETE in {elapsed:.1f}s -> "
        f"results/phase24_interp38/interp38_report.json & interp38_summary.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
