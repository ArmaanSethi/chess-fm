#!/usr/bin/env python3
"""INTERP #33 Local CPU Runner ($0.00): Super-Teacher Emergence & Non-Transitivity Closure Test.

Tests whether zero-gradient Plato's Key Procrustes latent grafting
(``Dense-58M L12 -> Loop-50M PLN r4`` continuing to ``r=12``, AND
``Dense-58M L12 -> Loop-50M Base r4`` continuing to ``r=8``) closes or
surpasses ``Dense-58M``'s ``10.70 cp`` 1-node policy advantage on the exact
300 live MCTS-256 contested positions from INTERP #32.

Compares:
  1. Natives: ``Dense-58M``, ``Loop-50M PLN R=12``, ``Loop-50M Base R=8``
  2. Procrustes alpha sweep ``alpha in [0.2, 0.4, 0.6, 0.8, 1.0]`` (PLN & Base)
  3. 3-Seed Haar random orthogonal control at ``alpha=0.6`` (PLN & Base)
  4. Logit-space ensembling baseline ``alpha in [0.5, 0.6]`` (PLN & Base)
  5. Value-head preservation audit (WDL & HL-Gauss Brier scores on all 300 positions)

Caches extracted states and per-arm decoded outputs under
``results/phase22_interp33/cache/`` so runs are 100% resumable and idempotent.

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase22_interp33/interp33_report.json``
  - ``results/phase22_interp33/interp33_summary.json``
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
from chessfm.interp.interp30 import decode_top1_legal_move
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
from chessfm.interp.interp33 import (
    DEFAULT_ALPHAS,
    DEFAULT_HAAR_ALPHA,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_LOGIT_ENSEMBLE_ALPHAS,
    DEFAULT_N_CALIB,
    DEFAULT_ORTHO_TOL,
    blend_logits,
    build_compact_interp33_summary,
    evaluate_recipient_family,
    fit_and_eval_alignment_pair,
    select_disjoint_calibration_fen4s,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase22_interp33"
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


def _load_arm_cache(arm_key: str) -> dict[str, Any] | None:
    path = ARMS_CACHE_DIR / f"{arm_key}.json"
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
        f"[INTERP #33] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
        f"{len(unique_fens) - len(missing)} cached, {len(missing)} to eval (workers={workers})",
        flush=True,
    )
    if not missing:
        return 0
    t0 = time.perf_counter()
    newly_evaluated: dict[str, float] = {}
    if workers <= 1 or len(missing) < 32:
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
        f"[INTERP #33] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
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
    cache_path = CACHE_DIR / "dense_states_and_outputs.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        print("[INTERP #33] Loaded cached Dense-58M states & outputs.", flush=True)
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
        cache_path,
        h_cal=h_cal,
        h_ev=h_ev,
        policy_logits=pol,
        wdl_logits=wdl,
        hl_gauss_logits=hl,
    )
    print(
        f"[INTERP #33] Dense-58M L12 + eval outputs extracted in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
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
    loop_model: Any,
    cache_name: str,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    inject_r: int = 4,
    total_loops: int,
    label: str,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, dict[str, np.ndarray]]:
    cache_path = CACHE_DIR / f"{cache_name}_states_and_native.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        print(f"[INTERP #33] Loaded cached {label} states & native outputs.", flush=True)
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
        cache_path,
        h_cal=h_cal,
        h_ev_r4=h_ev_r4,
        e_ev=e_ev,
        policy_logits=pol,
        wdl_logits=wdl,
        hl_gauss_logits=hl,
    )
    print(
        f"[INTERP #33] {label} (r{inject_r} -> r{total_loops}) native extracted in "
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
    """Graft ``(1 - alpha) * h_r4 + alpha * T(h_donor)`` and continue loops ``r4 -> total_loops``."""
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


def _decode_outputs(
    outputs: dict[str, np.ndarray],
    positions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Decode top-1 legal moves, expected WDL/HL scores, and unique post-move FEN4s."""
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
    parser = argparse.ArgumentParser(description="Run INTERP #33 local CPU analysis ($0.00).")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("all", "pln_proc", "pln_haar", "base_all", "finalize"),
    )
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
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #33] Stage={args.stage} | Stockfish={sf_version}", flush=True)

    # 1. Warm-seed SF 17.1 d=10 cache
    sf_cache: dict[str, float] = {}
    seed_hits_by_file: dict[str, int] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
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

    # 2. Reconstruct exact 300 eval positions from INTERP #32 (seed=32)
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

    # 3. Select 250 strictly disjoint calibration FEN4s (0 overlap)
    calib_info = select_disjoint_calibration_fen4s(
        list(sf_cache.keys()),
        eval_fen4s,
        n_calib=int(args.n_calib),
        seed=int(args.seed),
    )
    calib_fen4s: list[str] = calib_info["calib_fen4s"]
    assert calib_info["overlap_count"] == 0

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

    # 4. Dense-58M states & outputs
    h_dense_cal, h_dense_ev, dense_out = _extract_or_load_dense(
        specs, x_calib, x_eval, batch_size=int(args.batch_size)
    )
    dense_arm = _load_arm_cache("dense_58m")
    if dense_arm is None:
        dense_arm = _decode_outputs(dense_out, eval_positions)
        _save_arm_cache("dense_58m", dense_arm)

    # 5. PLN stages (pln_proc, pln_haar)
    run_pln_proc = args.stage in ("all", "pln_proc")
    run_pln_haar = args.stage in ("all", "pln_haar")
    run_base = args.stage in ("all", "base_all")
    run_finalize = args.stage in ("all", "finalize")

    pln_align_path = CACHE_DIR / "pln_alignment.json"
    pln_id_err_path = CACHE_DIR / "pln_id_err.json"

    if run_pln_proc or run_pln_haar or (run_finalize and not pln_align_path.exists()):
        pln_model = load_checkpoint_from_spec(
            specs["prod_loop_50m_pln"], REPO_ROOT, device="cpu", strict=True
        )
        h_pln_cal, h_pln_ev, e_pln_ev, pln_nat_out = _extract_or_load_loop_states(
            pln_model,
            "pln",
            x_calib,
            x_eval,
            inject_r=4,
            total_loops=12,
            label="Loop-50M PLN",
            batch_size=int(args.batch_size),
        )
        if not pln_id_err_path.exists():
            id_out = _continue_graft_from_r4(
                pln_model,
                e_pln_ev[:8],
                h_dense_ev[:8],
                h_pln_ev[:8],
                None,
                alpha=0.0,
                inject_r=4,
                total_loops=12,
                batch_size=8,
            )
            pln_id_err = float(
                np.max(np.abs(id_out["policy_logits"] - pln_nat_out["policy_logits"][:8]))
            )
            if pln_id_err > 1e-4:
                raise RuntimeError(f"PLN identity graft mismatch: max_abs_diff={pln_id_err}")
            _atomic_write_json(pln_id_err_path, {"max_abs_diff": pln_id_err})

        pln_align, pln_pk, pln_haar_keys = fit_and_eval_alignment_pair(
            h_dense_cal,
            h_pln_cal,
            h_dense_ev,
            h_pln_ev,
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        _atomic_write_json(pln_align_path, pln_align)

        if _load_arm_cache("pln_native") is None:
            _save_arm_cache("pln_native", _decode_outputs(pln_nat_out, eval_positions))

        for alpha in DEFAULT_LOGIT_ENSEMBLE_ALPHAS:
            key_name = f"pln_logit_ens_a{alpha:.1f}"
            if _load_arm_cache(key_name) is None:
                le_out = {
                    "policy_logits": blend_logits(
                        pln_nat_out["policy_logits"], dense_out["policy_logits"], alpha
                    ),
                    "wdl_logits": blend_logits(
                        pln_nat_out["wdl_logits"], dense_out["wdl_logits"], alpha
                    ),
                    "hl_gauss_logits": blend_logits(
                        pln_nat_out["hl_gauss_logits"], dense_out["hl_gauss_logits"], alpha
                    ),
                }
                _save_arm_cache(key_name, _decode_outputs(le_out, eval_positions))

        if run_pln_proc:
            for alpha in DEFAULT_ALPHAS:
                key_name = f"pln_proc_a{alpha:.1f}"
                if _load_arm_cache(key_name) is not None:
                    print(f"[INTERP #33] Cached {key_name}, skipping.", flush=True)
                    continue
                t_a = time.perf_counter()
                out = _continue_graft_from_r4(
                    pln_model,
                    e_pln_ev,
                    h_dense_ev,
                    h_pln_ev,
                    pln_pk,
                    alpha=float(alpha),
                    inject_r=4,
                    total_loops=12,
                    batch_size=int(args.batch_size),
                )
                _save_arm_cache(key_name, _decode_outputs(out, eval_positions))
                print(
                    f"[INTERP #33] {key_name} done in {time.perf_counter() - t_a:.1f}s",
                    flush=True,
                )

        if run_pln_haar:
            for hseed, hkey in zip(DEFAULT_HAAR_SEEDS, pln_haar_keys, strict=True):
                key_name = f"pln_haar_s{hseed}"
                if _load_arm_cache(key_name) is not None:
                    print(f"[INTERP #33] Cached {key_name}, skipping.", flush=True)
                    continue
                t_h = time.perf_counter()
                out = _continue_graft_from_r4(
                    pln_model,
                    e_pln_ev,
                    h_dense_ev,
                    h_pln_ev,
                    hkey,
                    alpha=DEFAULT_HAAR_ALPHA,
                    inject_r=4,
                    total_loops=12,
                    batch_size=int(args.batch_size),
                )
                _save_arm_cache(key_name, _decode_outputs(out, eval_positions))
                print(
                    f"[INTERP #33] {key_name} done in {time.perf_counter() - t_h:.1f}s",
                    flush=True,
                )
        del pln_model, e_pln_ev

    # 6. Base stage (base_all)
    base_align_path = CACHE_DIR / "base_alignment.json"
    base_id_err_path = CACHE_DIR / "base_id_err.json"

    if run_base or (run_finalize and not base_align_path.exists()):
        base_model = load_checkpoint_from_spec(
            specs["prod_loop_50m"], REPO_ROOT, device="cpu", strict=True
        )
        h_base_cal, h_base_ev, e_base_ev, base_nat_out = _extract_or_load_loop_states(
            base_model,
            "base",
            x_calib,
            x_eval,
            inject_r=4,
            total_loops=8,
            label="Loop-50M Base",
            batch_size=int(args.batch_size),
        )
        if not base_id_err_path.exists():
            id_out = _continue_graft_from_r4(
                base_model,
                e_base_ev[:8],
                h_dense_ev[:8],
                h_base_ev[:8],
                None,
                alpha=0.0,
                inject_r=4,
                total_loops=8,
                batch_size=8,
            )
            base_id_err = float(
                np.max(np.abs(id_out["policy_logits"] - base_nat_out["policy_logits"][:8]))
            )
            if base_id_err > 1e-4:
                raise RuntimeError(f"Base identity graft mismatch: max_abs_diff={base_id_err}")
            _atomic_write_json(base_id_err_path, {"max_abs_diff": base_id_err})

        base_align, base_pk, base_haar_keys = fit_and_eval_alignment_pair(
            h_dense_cal,
            h_base_cal,
            h_dense_ev,
            h_base_ev,
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        _atomic_write_json(base_align_path, base_align)

        if _load_arm_cache("base_native") is None:
            _save_arm_cache("base_native", _decode_outputs(base_nat_out, eval_positions))

        for alpha in DEFAULT_LOGIT_ENSEMBLE_ALPHAS:
            key_name = f"base_logit_ens_a{alpha:.1f}"
            if _load_arm_cache(key_name) is None:
                le_out = {
                    "policy_logits": blend_logits(
                        base_nat_out["policy_logits"], dense_out["policy_logits"], alpha
                    ),
                    "wdl_logits": blend_logits(
                        base_nat_out["wdl_logits"], dense_out["wdl_logits"], alpha
                    ),
                    "hl_gauss_logits": blend_logits(
                        base_nat_out["hl_gauss_logits"], dense_out["hl_gauss_logits"], alpha
                    ),
                }
                _save_arm_cache(key_name, _decode_outputs(le_out, eval_positions))

        if run_base:
            for alpha in DEFAULT_ALPHAS:
                key_name = f"base_proc_a{alpha:.1f}"
                if _load_arm_cache(key_name) is not None:
                    print(f"[INTERP #33] Cached {key_name}, skipping.", flush=True)
                    continue
                t_a = time.perf_counter()
                out = _continue_graft_from_r4(
                    base_model,
                    e_base_ev,
                    h_dense_ev,
                    h_base_ev,
                    base_pk,
                    alpha=float(alpha),
                    inject_r=4,
                    total_loops=8,
                    batch_size=int(args.batch_size),
                )
                _save_arm_cache(key_name, _decode_outputs(out, eval_positions))
                print(
                    f"[INTERP #33] {key_name} done in {time.perf_counter() - t_a:.1f}s",
                    flush=True,
                )

            for hseed, hkey in zip(DEFAULT_HAAR_SEEDS, base_haar_keys, strict=True):
                key_name = f"base_haar_s{hseed}"
                if _load_arm_cache(key_name) is not None:
                    print(f"[INTERP #33] Cached {key_name}, skipping.", flush=True)
                    continue
                t_h = time.perf_counter()
                out = _continue_graft_from_r4(
                    base_model,
                    e_base_ev,
                    h_dense_ev,
                    h_base_ev,
                    hkey,
                    alpha=DEFAULT_HAAR_ALPHA,
                    inject_r=4,
                    total_loops=8,
                    batch_size=int(args.batch_size),
                )
                _save_arm_cache(key_name, _decode_outputs(out, eval_positions))
                print(
                    f"[INTERP #33] {key_name} done in {time.perf_counter() - t_h:.1f}s",
                    flush=True,
                )
        del base_model, e_base_ev

    if not run_finalize:
        print(
            f"[INTERP #33] Stage={args.stage} finished in {time.perf_counter() - t_start:.1f}s.",
            flush=True,
        )
        return

    # 7. Finalize: load all cached arms, evaluate missing SF post-move FEN4s, compute statistics
    pln_nat_arm = _load_arm_cache("pln_native")
    base_nat_arm = _load_arm_cache("base_native")
    assert pln_nat_arm is not None and base_nat_arm is not None

    pln_proc_arms = {float(a): _load_arm_cache(f"pln_proc_a{a:.1f}") for a in DEFAULT_ALPHAS}
    pln_haar_arms = {int(s): _load_arm_cache(f"pln_haar_s{s}") for s in DEFAULT_HAAR_SEEDS}
    pln_logit_ens_arms = {
        float(a): _load_arm_cache(f"pln_logit_ens_a{a:.1f}") for a in DEFAULT_LOGIT_ENSEMBLE_ALPHAS
    }
    base_proc_arms = {float(a): _load_arm_cache(f"base_proc_a{a:.1f}") for a in DEFAULT_ALPHAS}
    base_haar_arms = {int(s): _load_arm_cache(f"base_haar_s{s}") for s in DEFAULT_HAAR_SEEDS}
    base_logit_ens_arms = {
        float(a): _load_arm_cache(f"base_logit_ens_a{a:.1f}") for a in DEFAULT_LOGIT_ENSEMBLE_ALPHAS
    }

    all_arms_list: list[dict[str, Any]] = [
        dense_arm,
        pln_nat_arm,
        base_nat_arm,
        *[v for v in pln_proc_arms.values() if v is not None],
        *[v for v in pln_haar_arms.values() if v is not None],
        *[v for v in pln_logit_ens_arms.values() if v is not None],
        *[v for v in base_proc_arms.values() if v is not None],
        *[v for v in base_haar_arms.values() if v is not None],
        *[v for v in base_logit_ens_arms.values() if v is not None],
    ]
    if len(all_arms_list) != 23:
        raise RuntimeError(f"Expected 23 cached arms, found {len(all_arms_list)}")

    post_fens_pool: dict[str, str] = {}
    for arm in all_arms_list:
        post_fens_pool.update(arm["post_fens"])

    n_new_sf_evals = _evaluate_missing_fens(
        post_fens_pool,
        sf_cache,
        local_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )

    for arm in all_arms_list:
        _attach_cp_losses(arm, eval_positions, sf_cache)

    pln_align = json.loads(pln_align_path.read_text(encoding="utf-8"))
    base_align = json.loads(base_align_path.read_text(encoding="utf-8"))
    pln_id_err = float(json.loads(pln_id_err_path.read_text(encoding="utf-8"))["max_abs_diff"])
    base_id_err = float(json.loads(base_id_err_path.read_text(encoding="utf-8"))["max_abs_diff"])

    natives_report = {
        "dense_58m": _summarize_native_arm(dense_arm, eval_positions),
        "loop_50m_pln_r12": _summarize_native_arm(pln_nat_arm, eval_positions),
        "loop_50m_base_r8": _summarize_native_arm(base_nat_arm, eval_positions),
    }

    pln_report = evaluate_recipient_family(
        family_name="Dense-58M L12 -> Loop-50M PLN r4 (continuing r4 -> r12)",
        positions=eval_positions,
        donor_arm=dense_arm,
        native_recip_arm=pln_nat_arm,
        procrustes_arms={k: v for k, v in pln_proc_arms.items() if v is not None},
        haar_seed_arms={k: v for k, v in pln_haar_arms.items() if v is not None},
        logit_ensemble_arms={k: v for k, v in pln_logit_ens_arms.items() if v is not None},
        alignment_summary=pln_align,
        haar_alpha=DEFAULT_HAAR_ALPHA,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    base_report = evaluate_recipient_family(
        family_name="Dense-58M L12 -> Loop-50M Base r4 (continuing r4 -> r8)",
        positions=eval_positions,
        donor_arm=dense_arm,
        native_recip_arm=base_nat_arm,
        procrustes_arms={k: v for k, v in base_proc_arms.items() if v is not None},
        haar_seed_arms={k: v for k, v in base_haar_arms.items() if v is not None},
        logit_ensemble_arms={k: v for k, v in base_logit_ens_arms.items() if v is not None},
        alignment_summary=base_align,
        haar_alpha=DEFAULT_HAAR_ALPHA,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed) + 10000,
    )

    elapsed_total = time.perf_counter() - t_start
    report: dict[str, Any] = {
        "schema_version": "interp33_v1",
        "repo_root": ".",
        "elapsed_seconds": float(elapsed_total),
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "cp_clip": float(CP_CLIP),
            "unique_postmove_fen4s": len(post_fens_pool),
            "newly_evaluated_postmove_fen4s": int(n_new_sf_evals),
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
        },
        "identity_graft_checks": {
            "pln_r4_to_r12_max_abs_logit_diff": float(pln_id_err),
            "base_r4_to_r8_max_abs_logit_diff": float(base_id_err),
        },
        "inputs": {
            "checkpoints": {
                "dense_58m": "checkpoints/prod_scale_50m/scale_50m.safetensors",
                "loop_50m_pln_r12": "checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
                "loop_50m_base_r8": "checkpoints/prod_loop_50m/loop_50m.safetensors",
            },
            "alphas": list(DEFAULT_ALPHAS),
            "haar_alpha": float(DEFAULT_HAAR_ALPHA),
            "haar_seeds": list(DEFAULT_HAAR_SEEDS),
            "logit_ensemble_alphas": list(DEFAULT_LOGIT_ENSEMBLE_ALPHAS),
        },
        "natives": natives_report,
        "pln_r4_to_r12": pln_report,
        "base_r4_to_r8": base_report,
    }
    summary = build_compact_interp33_summary(report)

    report_clean = sanitize_for_json(report)
    summary_clean = sanitize_for_json(summary)
    verify_no_forbidden_paths(report_clean)
    verify_no_forbidden_paths(summary_clean)
    verify_no_nan_inf(report_clean)
    verify_no_nan_inf(summary_clean)

    report_path = OUT_DIR / "interp33_report.json"
    summary_path = OUT_DIR / "interp33_summary.json"
    _atomic_write_json(report_path, report_clean)
    _atomic_write_json(summary_path, summary_clean)

    print(
        f"[INTERP #33] DONE in {elapsed_total:.1f}s -> {report_path.relative_to(REPO_ROOT)}, "
        f"{summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
