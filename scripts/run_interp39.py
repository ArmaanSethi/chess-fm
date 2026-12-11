#!/usr/bin/env python3
"""INTERP #39 Local CPU Runner ($0.00): 8-Chip TPU Priority #1B Platonic
Distillation & Scaled Loop-50M Benchmark + Pooled 400-Game Live Platonic
Safety CB Closure (7,762 Strict-FIDE Games).

Runs on local CPU in <= 6 minutes:
  1. Gate K6 PyTorch <-> JAX parity audit for ``loop_1m_scaled_pln/best.safetensors``
     and ``loop_50m_scaled/best.safetensors`` against ``best_ref_logits.json``.
  2. Head-to-head 1-node SF-17.1 ``d=10`` policy & value probe on the exact 300
     live MCTS-256 contested positions from INTERP #32:
     - ``loop_1m_scaled_pln`` (R=8 & R=12, zero donor at inference) vs ``prod_loop_1m`` (R=8)
     - ``loop_50m_scaled`` (R=8) vs ``prod_loop_50m`` (R=8) & ``Dense-58M``
  3. Pooled 400-game Live Platonic Safety CB forensic closure (200 new Phase 25
     PGNs replayed & JSONL-verified + 200 Phase 24 Safety CB PGNs, pooling
     Platonic-CB vs Entropy-CB across pairs 0..99, verifying 7,762 strict-FIDE
     games with 0 violations).

Writes zero-devbox-path, zero-NaN reports:
  - ``results/phase25_interp39/interp39_report.json``
  - ``results/phase25_interp39/interp39_summary.json``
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
from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp30 import decode_top1_legal_move
from chessfm.interp.interp32 import (
    CP_CLIP,
    canonical_fen4,
    hl_gauss_logits_to_expected_score,
    parse_h2h_pgns,
    sample_phase_stratified_contested_positions,
    wdl_logits_to_expected_score,
)
from chessfm.interp.interp39 import (
    DEFAULT_KL_THRESHOLD,
    analyze_interp39_probe_300,
    analyze_safety_cb_400g_closure,
    build_compact_interp39_summary,
    compute_gate_k6_parity_metrics,
    summarize_tpu_training_and_eval,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase25_interp39"
CACHE_DIR = OUT_DIR / "cache"
ARMS_CACHE_DIR = CACHE_DIR / "arms"

TPU_P1B_DIR = REPO_ROOT / "results" / "phase25_tpu" / "p1b_platonic_distill"
INTERP33_ARMS_DIR = REPO_ROOT / "results" / "phase22_interp33" / "cache" / "arms"

P24_CB_DIR = (
    REPO_ROOT
    / "results"
    / "phase24_kaggle_cpu"
    / "platonic_safety_cb_mcts32_1m"
    / "p24_platonic_safety_cb_mcts32_1m_results"
)
P25_CB_DIR = (
    REPO_ROOT
    / "results"
    / "phase25_kaggle_cpu"
    / "platonic_cb_1m_ext_and_haar"
    / "p25_platonic_cb_1m_ext_and_haar_results"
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
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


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


def _run_gate_k6_audit_for_checkpoint(
    model: torch.nn.Module,
    *,
    checkpoint_rel: str,
    ref_logits_rel: str,
    preset: str,
    loop_regime: str = "ouro_halt",
    kl_threshold: float = DEFAULT_KL_THRESHOLD,
) -> dict[str, Any]:
    ref_path = REPO_ROOT / ref_logits_rel
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference logits not found: {ref_logits_rel}")
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))

    param_count = sum(p.numel() for p in model.parameters())
    weights_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())

    x = torch.tensor(ref_data["input_tensor"], dtype=torch.float32)
    num_loops = int(ref_data["num_loops"])
    with torch.inference_mode():
        out = model(x, num_loops=num_loops)

    pt_outputs = {
        "policy_logits": out["policy_logits"].detach().cpu().float().numpy(),
        "wdl_logits": out["wdl_logits"].detach().cpu().float().numpy(),
        "hl_gauss_logits": (
            out["hl_gauss_logits"].detach().cpu().float().numpy()
            if out.get("hl_gauss_logits") is not None
            else None
        ),
        "mlh": (out["mlh"].detach().cpu().float().numpy() if out.get("mlh") is not None else None),
        "halt_probs": (
            out["halt_probs"].detach().cpu().float().numpy()
            if out.get("halt_probs") is not None
            else None
        ),
    }

    return compute_gate_k6_parity_metrics(
        pt_outputs,
        ref_data,
        checkpoint_rel=checkpoint_rel,
        ref_logits_rel=ref_logits_rel,
        preset=preset,
        loop_regime=loop_regime,
        param_count=param_count,
        weights_finite=weights_finite,
        strict_loaded=True,
        kl_threshold=kl_threshold,
    )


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
        f"[INTERP #39] SF17.1 d={depth}: {len(unique_fens)} unique post-move FEN4s, "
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
        f"[INTERP #39] SF17.1 d={depth} evaluated {len(missing)} FEN4s in "
        f"{time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return len(missing)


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


def _infer_model_arm(
    model: torch.nn.Module,
    x_eval: torch.Tensor,
    positions: list[dict[str, Any]],
    *,
    arm_key: str,
    num_loops: int | None,
    batch_size: int = 64,
) -> dict[str, Any]:
    cached = _load_arm_cache(ARMS_CACHE_DIR / f"{arm_key}.json")
    if cached is not None and len(cached["top1_moves_uci"]) == len(positions):
        print(f"[INTERP #39] Loaded cached arm {arm_key}", flush=True)
        return cached

    t0 = time.perf_counter()
    n = len(positions)
    policy_chunks: list[np.ndarray] = []
    wdl_chunks: list[np.ndarray] = []
    hl_chunks: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            xb = x_eval[start : start + batch_size]
            out = model(xb, num_loops=num_loops) if num_loops is not None else model(xb)
            policy_chunks.append(out["policy_logits"].detach().cpu().float().numpy())
            wdl_chunks.append(out["wdl_logits"].detach().cpu().float().numpy())
            hl_chunks.append(out["hl_gauss_logits"].detach().cpu().float().numpy())

    pol_all = np.concatenate(policy_chunks, axis=0).astype(np.float64)
    wdl_all = np.concatenate(wdl_chunks, axis=0).astype(np.float64)
    hl_all = np.concatenate(hl_chunks, axis=0).astype(np.float64)

    if not (
        np.all(np.isfinite(pol_all))
        and np.all(np.isfinite(wdl_all))
        and np.all(np.isfinite(hl_all))
    ):
        raise RuntimeError(f"Non-finite logits for {arm_key}")

    wdl_expected = wdl_logits_to_expected_score(wdl_all)
    hl_expected = hl_gauss_logits_to_expected_score(hl_all)

    top1_moves: list[str] = []
    post_fen4s: list[str] = []
    post_fens: dict[str, str] = {}
    for i, pos in enumerate(positions):
        board = chess.Board(str(pos["full_fen"]))
        mv_uci = decode_top1_legal_move(pol_all[i], board, flipped=True)
        mv = chess.Move.from_uci(mv_uci)
        if mv not in board.legal_moves:
            raise RuntimeError(f"Illegal top-1 move {mv_uci!r} for {arm_key} at idx={i}")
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
    _save_arm_cache(arm_key, arm)
    print(
        f"[INTERP #39] Inferred arm {arm_key} ({n} pos) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return arm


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
        description="Run INTERP #39: TPU P1B Benchmark + Pooled 400g Platonic Safety CB Closure."
    )
    parser.add_argument("--n-probe", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-hash-mb", type=int, default=32)
    parser.add_argument("--sf-bin", type=str, default=None)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=39)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_version = _detect_sf_version(sf_bin)
    print(f"[INTERP #39] Starting | {sf_version} | threads={args.num_threads}", flush=True)

    # ------------------------------------------------------------------
    # Part 1: TPU P1B Gate K6 PyTorch <-> JAX Parity & Training Summary
    # ------------------------------------------------------------------
    tpu_session = json.loads((TPU_P1B_DIR / "tpu_session_v3_summary.json").read_text("utf-8"))
    eval_1m = json.loads((TPU_P1B_DIR / "eval_loop_1m_scaled_pln.json").read_text("utf-8"))
    eval_50m = json.loads((TPU_P1B_DIR / "eval_loop_50m_scaled.json").read_text("utf-8"))
    tpu_training_summary = summarize_tpu_training_and_eval(tpu_session, eval_1m, eval_50m)

    ckpt_1m_pln_rel = (
        "results/phase25_tpu/p1b_platonic_distill/checkpoints/loop_1m_scaled_pln/best.safetensors"
    )
    ref_1m_pln_rel = "results/phase25_tpu/p1b_platonic_distill/checkpoints/loop_1m_scaled_pln/best_ref_logits.json"
    ckpt_50m_scaled_rel = (
        "results/phase25_tpu/p1b_platonic_distill/checkpoints/loop_50m_scaled/best.safetensors"
    )
    ref_50m_scaled_rel = (
        "results/phase25_tpu/p1b_platonic_distill/checkpoints/loop_50m_scaled/best_ref_logits.json"
    )

    model_1m_pln = _load_safetensors_model(
        ckpt_1m_pln_rel, preset="loop_1m", loop_regime="ouro_halt"
    )
    k6_1m = _run_gate_k6_audit_for_checkpoint(
        model_1m_pln,
        checkpoint_rel=ckpt_1m_pln_rel,
        ref_logits_rel=ref_1m_pln_rel,
        preset="loop_1m",
        loop_regime="ouro_halt",
    )
    assert k6_1m["passed"], f"Gate K6 failed for loop_1m_scaled_pln: {k6_1m}"

    model_50m_scaled = _load_safetensors_model(
        ckpt_50m_scaled_rel, preset="loop_50m", loop_regime="ouro_halt"
    )
    k6_50m = _run_gate_k6_audit_for_checkpoint(
        model_50m_scaled,
        checkpoint_rel=ckpt_50m_scaled_rel,
        ref_logits_rel=ref_50m_scaled_rel,
        preset="loop_50m",
        loop_regime="ouro_halt",
    )
    assert k6_50m["passed"], f"Gate K6 failed for loop_50m_scaled: {k6_50m}"
    print(
        f"[INTERP #39] Gate K6 PASS: loop_1m_scaled_pln max_abs={k6_1m['max_abs_diff']:.3e} "
        f"kl={k6_1m['policy_kl']:.3e} | loop_50m_scaled max_abs={k6_50m['max_abs_diff']:.3e} "
        f"kl={k6_50m['policy_kl']:.3e}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part 2: Exact 300 Live MCTS-256 Contested Positions Probe (INTERP #32)
    # ------------------------------------------------------------------
    sf_cache: dict[str, float] = {}
    for rel in SEED_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k not in sf_cache:
                    sf_cache[str(k)] = float(v)

    pln_paths = [REPO_ROOT / p for p in PLN_PGN_REL_PATHS]
    pln_games, _ = parse_h2h_pgns(pln_paths, arm_a_token="loop_50m_pln", arm_b_token="scale_50m")
    eval_positions = sample_phase_stratified_contested_positions(
        pln_games,
        sf_cache,
        n_total=int(args.n_probe),
        seed=32,
    )
    assert len(eval_positions) == int(args.n_probe)

    for rel in EXTRA_SF_CACHE_REL_PATHS:
        p = REPO_ROOT / rel
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                sf_cache[str(k)] = float(v)

    x_eval = torch.from_numpy(
        np.stack(
            [encode_fen_mode0(str(pos["full_fen"]), flip_if_black=True) for pos in eval_positions],
            axis=0,
        )
    ).float()

    arms: dict[str, dict[str, Any]] = {}

    # New TPU 1M Platonic-distilled + PLN (R=8 and R=12)
    arms["loop_1m_scaled_pln_r8"] = _infer_model_arm(
        model_1m_pln,
        x_eval,
        eval_positions,
        arm_key="loop_1m_scaled_pln_r8",
        num_loops=8,
        batch_size=int(args.batch_size),
    )
    arms["loop_1m_scaled_pln_r12"] = _infer_model_arm(
        model_1m_pln,
        x_eval,
        eval_positions,
        arm_key="loop_1m_scaled_pln_r12",
        num_loops=12,
        batch_size=int(args.batch_size),
    )
    del model_1m_pln

    # New TPU 50M Scaled (R=8)
    arms["loop_50m_scaled_r8"] = _infer_model_arm(
        model_50m_scaled,
        x_eval,
        eval_positions,
        arm_key="loop_50m_scaled_r8",
        num_loops=8,
        batch_size=int(args.batch_size),
    )
    del model_50m_scaled

    # Prior 1M baseline (R=8)
    model_prod_1m = _load_safetensors_model(
        "checkpoints/prod_loop_1m/loop_1m.safetensors",
        preset="loop_1m",
        loop_regime="ouro_halt",
    )
    arms["prod_loop_1m_r8"] = _infer_model_arm(
        model_prod_1m,
        x_eval,
        eval_positions,
        arm_key="prod_loop_1m_r8",
        num_loops=8,
        batch_size=int(args.batch_size),
    )
    del model_prod_1m

    # Reuse exact cached INTERP #33 arms for prod_loop_50m_r8 and dense_58m (or compute if absent)
    cached_prod_50m = _load_arm_cache(INTERP33_ARMS_DIR / "base_native.json")
    if cached_prod_50m is not None and len(cached_prod_50m["top1_moves_uci"]) == len(
        eval_positions
    ):
        arms["prod_loop_50m_r8"] = cached_prod_50m
        print("[INTERP #39] Reused INTERP #33 cached arm prod_loop_50m_r8", flush=True)
    else:
        m_p50 = _load_safetensors_model(
            "checkpoints/prod_loop_50m/loop_50m.safetensors",
            preset="loop_50m",
            loop_regime="ouro_halt",
        )
        arms["prod_loop_50m_r8"] = _infer_model_arm(
            m_p50,
            x_eval,
            eval_positions,
            arm_key="prod_loop_50m_r8",
            num_loops=8,
            batch_size=int(args.batch_size),
        )
        del m_p50

    cached_dense = _load_arm_cache(INTERP33_ARMS_DIR / "dense_58m.json")
    if cached_dense is not None and len(cached_dense["top1_moves_uci"]) == len(eval_positions):
        arms["dense_58m"] = cached_dense
        print("[INTERP #39] Reused INTERP #33 cached arm dense_58m", flush=True)
    else:
        m_dense = _load_safetensors_model(
            "checkpoints/prod_scale_50m/scale_50m.safetensors",
            preset="scale_50m",
            loop_regime="none",
        )
        arms["dense_58m"] = _infer_model_arm(
            m_dense,
            x_eval,
            eval_positions,
            arm_key="dense_58m",
            num_loops=None,
            batch_size=int(args.batch_size),
        )
        del m_dense

    # Evaluate any missing post-move FEN4s with SF-17.1 d=10
    unique_post_fens: dict[str, str] = {}
    for arm in arms.values():
        for fen4, full_fen in arm["post_fens"].items():
            if fen4 not in unique_post_fens:
                unique_post_fens[fen4] = full_fen

    local_sf_cache_path = CACHE_DIR / "sf171_d10_fen4_cache.json"
    new_sf_evals = _evaluate_missing_fens(
        unique_post_fens,
        sf_cache,
        local_sf_cache_path,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
        hash_mb=int(args.sf_hash_mb),
    )

    for arm in arms.values():
        _attach_cp_losses(arm, eval_positions, sf_cache)

    probe_300 = analyze_interp39_probe_300(
        arms,
        eval_positions,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )

    # ------------------------------------------------------------------
    # Part 3: Pooled 400-Game Live Platonic Safety CB Forensic Closure
    # ------------------------------------------------------------------
    p24_summary = json.loads((P24_CB_DIR / "h2h_summary.json").read_text("utf-8"))
    p25_summary = json.loads((P25_CB_DIR / "h2h_summary.json").read_text("utf-8"))
    safety_cb_400g = analyze_safety_cb_400g_closure(
        p24_summary=p24_summary,
        p24_dir=P24_CB_DIR,
        p25_summary=p25_summary,
        p25_dir=P25_CB_DIR,
        seed=20261239,
    )
    assert safety_cb_400g["strict_fide_ledger"]["matches_expected_7762"], (
        f"Strict-FIDE ledger verification failed: {safety_cb_400g['strict_fide_ledger']}"
    )

    report = {
        "schema_version": "interp39_v1",
        "repo_root": ".",
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "stockfish": {
            "version": sf_version,
            "depth": int(args.sf_depth),
            "cp_clip": float(CP_CLIP),
            "new_probe_postmove_evals": int(new_sf_evals),
        },
        "tpu_k6_parity": {
            "loop_1m_scaled_pln": k6_1m,
            "loop_50m_scaled": k6_50m,
        },
        "tpu_training_and_eval": tpu_training_summary,
        "probe_300": probe_300,
        "safety_cb_400g": safety_cb_400g,
    }

    summary = build_compact_interp39_summary(report)

    # Hygiene checks: 0 NaN/Inf, 0 forbidden devbox paths
    verify_no_nan_inf(report)
    verify_no_nan_inf(summary)
    verify_no_forbidden_paths(report)
    verify_no_forbidden_paths(summary)

    report_path = OUT_DIR / "interp39_report.json"
    summary_path = OUT_DIR / "interp39_summary.json"
    _atomic_write_json(report_path, report)
    _atomic_write_json(summary_path, summary)
    print(
        f"[INTERP #39] Done in {time.perf_counter() - t_start:.1f}s -> "
        f"{report_path.relative_to(REPO_ROOT)}, {summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
