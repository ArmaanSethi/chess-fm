#!/usr/bin/env python3
"""INTERP #30 Local CPU Runner ($0.00): Platonic Alignment & Move-Square Geometry of Loop-50M PLN.

Compares ``Loop-50M PLN`` (R=12, ``checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors``)
against baseline ``Loop-50M`` (R=8, ``checkpoints/prod_loop_50m/loop_50m.safetensors``) and
``Dense-58M`` (L12, ``checkpoints/prod_scale_50m/scale_50m.safetensors``) on strictly disjoint
zero-leakage FEN4 splits (``N_calib = 250``, ``N_eval = 200``, verified 0 overlap):

  (A) ``Dense-58M L12 -> Loop-50M PLN`` across ``r in [4, 6, 8, 12]``
  (B) ``Dense-58M L12 -> Loop-50M base`` across ``r in [4, 8]`` (100% paired FEN4s)
  (C) ``Loop-50M base r4 -> Loop-50M PLN r4`` (same-family rotation vs manifold warp)
  (D) INTERP #28/#29 localized ``d_plat_move_sq`` blunder-detection oracle on ``Loop-50M PLN``

Writes sanitized zero-devbox-path, zero-NaN reports:
  - ``results/phase21_interp30/interp30_report.json``
  - ``results/phase21_interp30/interp30_summary.json``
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
from chessfm.interp.interp28 import (
    canonical_move_squares,
    compute_localized_disagreement_batch,
)
from chessfm.interp.interp30 import (
    BASE_DEPTHS,
    DEFAULT_GRAFT_ALPHA,
    DEFAULT_HAAR_SEEDS,
    DEFAULT_N_CALIB,
    DEFAULT_N_EVAL,
    DEFAULT_ORTHO_TOL,
    PLN_DEPTHS,
    build_compact_interp30_summary,
    canonical_fen4,
    compare_pln_vs_base_paired,
    decode_top1_legal_move,
    evaluate_graft_policy_and_cp,
    evaluate_pln_blunder_oracle,
    fit_and_eval_alignment_pair,
    select_disjoint_fen4_splits,
    summarize_haar_graft_controls,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import PlatosKeyTransform

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase21_interp30"
CACHE_DIR = OUT_DIR / "cache"
SF_SEED_CACHE = REPO_ROOT / "results" / "phase20_interp26" / "cache" / "sf171_d10_fen4_cache.json"
CP_CLIP: float = 1000.0


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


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
    raise FileNotFoundError("Stockfish binary not found.")


def _sf_eval_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    """Evaluate ``(fen4, full_fen)`` positions with Stockfish (White POV cp, clipped)."""
    sf_bin, depth, hash_mb, items = args
    eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
    try:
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


def _detect_sf_name(sf_bin: Path) -> str:
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    try:
        return str(eng.id.get("name", "Stockfish"))
    finally:
        eng.quit()


def _eval_missing_sf_fens(
    unique_fens: dict[str, str],
    sf_cache: dict[str, float],
    *,
    sf_bin: Path,
    depth: int = 10,
    workers: int = 2,
    hash_mb: int = 32,
) -> None:
    missing = [(f4, full) for f4, full in unique_fens.items() if f4 not in sf_cache]
    if not missing:
        return
    t0 = time.perf_counter()
    print(
        f"[INTERP #30] Stockfish d={depth}: evaluating {len(missing)} unique post-move FEN4s "
        f"(workers={workers})...",
        flush=True,
    )
    if workers <= 1 or len(missing) <= 32:
        sf_cache.update(_sf_eval_chunk((str(sf_bin), depth, hash_mb, missing)))
    else:
        chunk_size = max(1, (len(missing) + workers - 1) // workers)
        chunks = [
            (str(sf_bin), depth, hash_mb, missing[i : i + chunk_size])
            for i in range(0, len(missing), chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_sf_eval_chunk, chunks):
                sf_cache.update(part)
    print(
        f"[INTERP #30] Stockfish d={depth} done in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )


def _encode_fen4s(fen4s: list[str]) -> torch.Tensor:
    arr = np.stack([encode_fen_mode0(f"{f4} 0 1", flip_if_black=True) for f4 in fen4s], axis=0)
    return torch.from_numpy(arr)


def _extract_dense_l12_and_logits(
    dense_model: Any,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    *,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract Dense-58M L12 states for calib & eval, plus eval policy logits."""
    t0 = time.perf_counter()
    h_cal_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            h = dense_model.embedder(xb)
            for i in range(12):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            h_cal_chunks.append(h.numpy().astype(np.float64))

        h_ev_chunks: list[np.ndarray] = []
        logits_ev_chunks: list[np.ndarray] = []
        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            h = dense_model.embedder(xb)
            for i in range(12):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            h_ev_chunks.append(h.numpy().astype(np.float64))
            for i in range(12, len(dense_model.blocks)):
                h, _ = dense_model.blocks[i](h, shared_smolgen_proj=dense_model.shared_smolgen_proj)
            out = dense_model.heads(dense_model.final_norm(h))
            logits_ev_chunks.append(out["policy_logits"].numpy().astype(np.float64))

    print(
        f"[INTERP #30] Dense-58M L12+eval logits extracted in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return (
        np.concatenate(h_cal_chunks, axis=0),
        np.concatenate(h_ev_chunks, axis=0),
        np.concatenate(logits_ev_chunks, axis=0),
    )


def _extract_loop_states_and_logits(
    loop_model: Any,
    x_calib: torch.Tensor,
    x_eval: torch.Tensor,
    depths: tuple[int, ...],
    *,
    label: str,
    batch_size: int = 64,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Single-pass extraction of hidden states at ``depths`` (calib & eval) + eval native logits."""
    t0 = time.perf_counter()
    max_r = max(depths)
    depth_set = set(depths)
    cal_buf: dict[int, list[np.ndarray]] = {r: [] for r in depths}
    ev_buf: dict[int, list[np.ndarray]] = {r: [] for r in depths}
    logits_buf: dict[int, list[np.ndarray]] = {r: [] for r in depths}

    with torch.inference_mode():
        for start in range(0, x_calib.shape[0], batch_size):
            xb = x_calib[start : start + batch_size]
            e = loop_model.forward_prelude(xb)
            h = e
            for loop_i in range(max_r):
                h = loop_model.forward_core_step(h, e, loop_idx=loop_i)
                r = loop_i + 1
                if r in depth_set:
                    cal_buf[r].append(h.numpy().astype(np.float64))

        for start in range(0, x_eval.shape[0], batch_size):
            xb = x_eval[start : start + batch_size]
            e = loop_model.forward_prelude(xb)
            h = e
            for loop_i in range(max_r):
                h = loop_model.forward_core_step(h, e, loop_idx=loop_i)
                r = loop_i + 1
                if r in depth_set:
                    ev_buf[r].append(h.numpy().astype(np.float64))
                    pol = loop_model.forward_coda(h)["policy_logits"].numpy().astype(np.float64)
                    logits_buf[r].append(pol)

    print(
        f"[INTERP #30] {label} (depths={depths}) extracted in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    return (
        {r: np.concatenate(cal_buf[r], axis=0) for r in depths},
        {r: np.concatenate(ev_buf[r], axis=0) for r in depths},
        {r: np.concatenate(logits_buf[r], axis=0) for r in depths},
    )


def _coda_logits_from_graft(
    recip_model: Any,
    h_donor_eval: np.ndarray,
    h_recip_eval: np.ndarray,
    key: PlatosKeyTransform,
    *,
    alpha: float,
    batch_size: int = 64,
) -> np.ndarray:
    """Apply linear blend ``(1 - alpha) * h_r + alpha * T(h_d)`` and read out policy logits."""
    mapped = np.asarray(key.transform(h_donor_eval), dtype=np.float64)
    h_blend = ((1.0 - float(alpha)) * h_recip_eval + float(alpha) * mapped).astype(np.float32)
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, h_blend.shape[0], batch_size):
            hb = torch.from_numpy(h_blend[start : start + batch_size])
            pol = recip_model.forward_coda(hb)["policy_logits"].numpy().astype(np.float64)
            chunks.append(pol)
    return np.concatenate(chunks, axis=0)


def _decode_moves_batch(fen4s: list[str], logits: np.ndarray) -> list[str]:
    moves: list[str] = []
    for i, f4 in enumerate(fen4s):
        board = chess.Board(f"{f4} 0 1")
        moves.append(decode_top1_legal_move(logits[i], board, flipped=True))
    return moves


def _cp_loss_for_moves(
    fen4s: list[str],
    moves_uci: list[str],
    sf_cache: dict[str, float],
) -> np.ndarray:
    losses = np.empty(len(fen4s), dtype=np.float64)
    for i, (f4, mv) in enumerate(zip(fen4s, moves_uci, strict=True)):
        board = chess.Board(f"{f4} 0 1")
        mover_is_white = board.turn == chess.WHITE
        v_before_w = float(sf_cache[f4])
        board.push(chess.Move.from_uci(mv))
        post_f4 = canonical_fen4(board.fen())
        v_after_w = float(sf_cache[post_f4])
        v_before_m = v_before_w if mover_is_white else -v_before_w
        v_after_m = v_after_w if mover_is_white else -v_after_w
        losses[i] = max(0.0, v_before_m - v_after_m)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #30 local CPU analysis ($0.00).")
    parser.add_argument("--n-calib", type=int, default=DEFAULT_N_CALIB)
    parser.add_argument("--n-eval", type=int, default=DEFAULT_N_EVAL)
    parser.add_argument("--alpha", type=float, default=DEFAULT_GRAFT_ALPHA)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--sf-depth", type=int, default=10)
    parser.add_argument("--sf-workers", type=int, default=2)
    parser.add_argument("--sf-bin", type=str, default=None)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(int(args.num_threads))

    sf_bin = _resolve_sf171_binary(args.sf_bin)
    sf_name = _detect_sf_name(sf_bin)
    print(f"[INTERP #30] Using Stockfish: {sf_name}", flush=True)

    # 1. Load cached SF 17.1 d=10 FEN4 pool and build strictly disjoint splits
    sf_cache: dict[str, float] = json.loads(SF_SEED_CACHE.read_text(encoding="utf-8"))
    local_sf_cache_path = CACHE_DIR / "sf171_d10_postmove_cache.json"
    if local_sf_cache_path.exists():
        sf_cache.update(json.loads(local_sf_cache_path.read_text(encoding="utf-8")))

    split_info = select_disjoint_fen4_splits(
        list(sf_cache.keys()),
        n_calib=int(args.n_calib),
        n_eval=int(args.n_eval),
        seed=int(args.seed),
    )
    calib_fen4s: list[str] = split_info["calib_fen4s"]
    eval_fen4s: list[str] = split_info["eval_fen4s"]
    assert split_info["overlap_count"] == 0
    print(
        f"[INTERP #30] Splits: N_calib={len(calib_fen4s)} ({split_info['phase_counts_calib']}), "
        f"N_eval={len(eval_fen4s)} ({split_info['phase_counts_eval']}), overlap=0",
        flush=True,
    )

    x_calib = _encode_fen4s(calib_fen4s)
    x_eval = _encode_fen4s(eval_fen4s)

    # 2. Load 3 local checkpoints via canonical CheckpointSpec
    specs = {s.model_id: s for s in default_checkpoint_specs()}
    dense_model = load_checkpoint_from_spec(
        specs["prod_scale_50m"], REPO_ROOT, device="cpu", strict=True
    )
    h_dense_cal, h_dense_ev, logits_dense_ev = _extract_dense_l12_and_logits(
        dense_model, x_calib, x_eval, batch_size=int(args.batch_size)
    )
    donor_moves_ev = _decode_moves_batch(eval_fen4s, logits_dense_ev)
    del dense_model

    pln_model = load_checkpoint_from_spec(
        specs["prod_loop_50m_pln"], REPO_ROOT, device="cpu", strict=True
    )
    h_pln_cal, h_pln_ev, logits_pln_nat = _extract_loop_states_and_logits(
        pln_model,
        x_calib,
        x_eval,
        PLN_DEPTHS,
        label="Loop-50M PLN",
        batch_size=int(args.batch_size),
    )

    base_model = load_checkpoint_from_spec(
        specs["prod_loop_50m"], REPO_ROOT, device="cpu", strict=True
    )
    h_base_cal, h_base_ev, logits_base_nat = _extract_loop_states_and_logits(
        base_model,
        x_calib,
        x_eval,
        BASE_DEPTHS,
        label="Loop-50M base",
        batch_size=int(args.batch_size),
    )

    # 3. Fit exact Procrustes (ortho_err < 1e-12) + 3-seed Haar & compute post-graft logits
    t_graft = time.perf_counter()
    pair_artifacts: dict[str, dict[str, Any]] = {}

    def _run_pair(
        pair_key: str,
        h_d_cal: np.ndarray,
        h_r_cal: np.ndarray,
        h_d_ev: np.ndarray,
        h_r_ev: np.ndarray,
        logits_nat: np.ndarray,
        recip_model: Any,
        donor_moves: list[str] | None,
    ) -> dict[str, Any]:
        al_summary, pk, haar_keys = fit_and_eval_alignment_pair(
            h_d_cal,
            h_r_cal,
            h_d_ev,
            h_r_ev,
            haar_seeds=DEFAULT_HAAR_SEEDS,
            ortho_tol=DEFAULT_ORTHO_TOL,
        )
        pk_logits = _coda_logits_from_graft(
            recip_model,
            h_d_ev,
            h_r_ev,
            pk,
            alpha=float(args.alpha),
            batch_size=int(args.batch_size),
        )
        haar_logits_list = [
            _coda_logits_from_graft(
                recip_model,
                h_d_ev,
                h_r_ev,
                hk,
                alpha=float(args.alpha),
                batch_size=int(args.batch_size),
            )
            for hk in haar_keys
        ]
        nat_moves = _decode_moves_batch(eval_fen4s, logits_nat)
        pk_moves = _decode_moves_batch(eval_fen4s, pk_logits)
        haar_moves_list = [_decode_moves_batch(eval_fen4s, hl) for hl in haar_logits_list]

        print(
            f"[INTERP #30] {pair_key:20s}: R2={al_summary['procrustes']['heldout_r2']:.4f} "
            f"cos={al_summary['procrustes']['heldout_cosine']:.4f} "
            f"ortho={al_summary['procrustes']['ortho_err']:.2e} "
            f"(Haar R2={al_summary['haar_control']['heldout_r2_mean']:.4f})",
            flush=True,
        )
        return {
            "alignment": al_summary,
            "pk": pk,
            "haar_keys": haar_keys,
            "logits_nat": logits_nat,
            "pk_logits": pk_logits,
            "haar_logits_list": haar_logits_list,
            "nat_moves": nat_moves,
            "pk_moves": pk_moves,
            "haar_moves_list": haar_moves_list,
            "donor_moves": donor_moves,
        }

    # (A) Dense-58M L12 -> Loop-50M PLN across r in [4, 6, 8, 12]
    for r in PLN_DEPTHS:
        pair_artifacts[f"dense_to_pln_r{r}"] = _run_pair(
            f"dense_to_pln_r{r}",
            h_dense_cal,
            h_pln_cal[r],
            h_dense_ev,
            h_pln_ev[r],
            logits_pln_nat[r],
            pln_model,
            donor_moves_ev,
        )

    # (B) Dense-58M L12 -> Loop-50M base across r in [4, 8]
    for r in BASE_DEPTHS:
        pair_artifacts[f"dense_to_base_r{r}"] = _run_pair(
            f"dense_to_base_r{r}",
            h_dense_cal,
            h_base_cal[r],
            h_dense_ev,
            h_base_ev[r],
            logits_base_nat[r],
            base_model,
            donor_moves_ev,
        )

    # (C) Loop-50M base r4 -> Loop-50M PLN r4
    base_r4_moves = _decode_moves_batch(eval_fen4s, logits_base_nat[4])
    pair_artifacts["base_to_pln_r4"] = _run_pair(
        "base_to_pln_r4",
        h_base_cal[4],
        h_pln_cal[4],
        h_base_ev[4],
        h_pln_ev[4],
        logits_pln_nat[4],
        pln_model,
        base_r4_moves,
    )
    print(
        f"[INTERP #30] All Procrustes + 3-seed Haar grafts computed in {time.perf_counter() - t_graft:.1f}s.",
        flush=True,
    )

    # 4. Collect all unique post-move FEN4s and evaluate with Stockfish 17.1 d=10
    unique_post_fens: dict[str, str] = {}
    for f4 in eval_fen4s:
        unique_post_fens[f4] = f"{f4} 0 1"

    def _register_moves(moves_list: list[str]) -> None:
        for f4, mv in zip(eval_fen4s, moves_list, strict=True):
            b = chess.Board(f"{f4} 0 1")
            b.push(chess.Move.from_uci(mv))
            pf4 = canonical_fen4(b.fen())
            if pf4 not in unique_post_fens:
                unique_post_fens[pf4] = b.fen()

    for art in pair_artifacts.values():
        _register_moves(art["nat_moves"])
        _register_moves(art["pk_moves"])
        for h_moves in art["haar_moves_list"]:
            _register_moves(h_moves)

    pre_keys = set(sf_cache.keys())
    _eval_missing_sf_fens(
        unique_post_fens,
        sf_cache,
        sf_bin=sf_bin,
        depth=int(args.sf_depth),
        workers=int(args.sf_workers),
    )
    newly_evaluated = {k: sf_cache[k] for k in sf_cache if k not in pre_keys}
    if newly_evaluated:
        existing_local = (
            json.loads(local_sf_cache_path.read_text(encoding="utf-8"))
            if local_sf_cache_path.exists()
            else {}
        )
        existing_local.update(newly_evaluated)
        _atomic_write_json(local_sf_cache_path, existing_local)

    # 5. Evaluate post-graft policy KL, top-1 agreement & SF CP delta for all pairs
    def _finalize_pair(
        pair_key: str,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
        art = pair_artifacts[pair_key]
        cp_nat = _cp_loss_for_moves(eval_fen4s, art["nat_moves"], sf_cache)
        cp_pk = _cp_loss_for_moves(eval_fen4s, art["pk_moves"], sf_cache)
        pk_summary, pk_per_pos = evaluate_graft_policy_and_cp(
            eval_fen4s,
            art["logits_nat"],
            art["pk_logits"],
            cp_nat,
            cp_pk,
            native_moves_uci=art["nat_moves"],
            grafted_moves_uci=art["pk_moves"],
            donor_moves_uci=art["donor_moves"],
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
        haar_summaries: list[dict[str, Any]] = []
        haar_per_pos_0: dict[str, np.ndarray] = {}
        for h_idx, (h_logits, h_moves) in enumerate(
            zip(art["haar_logits_list"], art["haar_moves_list"], strict=True)
        ):
            cp_h = _cp_loss_for_moves(eval_fen4s, h_moves, sf_cache)
            hs, hpp = evaluate_graft_policy_and_cp(
                eval_fen4s,
                art["logits_nat"],
                h_logits,
                cp_nat,
                cp_h,
                native_moves_uci=art["nat_moves"],
                grafted_moves_uci=h_moves,
                donor_moves_uci=art["donor_moves"],
                n_boot=int(args.n_boot),
                seed=int(args.seed) + 100 + h_idx,
            )
            hs["seed"] = int(DEFAULT_HAAR_SEEDS[h_idx])
            haar_summaries.append(hs)
            if h_idx == 0:
                haar_per_pos_0 = hpp

        haar_agg = summarize_haar_graft_controls(haar_summaries, pk_summary)
        entry = {
            "alignment": art["alignment"],
            "graft_procrustes": pk_summary,
            "graft_haar": haar_agg,
        }
        return entry, pk_per_pos, haar_per_pos_0

    dense_to_pln_out: dict[str, Any] = {}
    pln_per_pos_by_r: dict[int, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
    for r in PLN_DEPTHS:
        entry, pk_pp, h0_pp = _finalize_pair(f"dense_to_pln_r{r}")
        dense_to_pln_out[f"r{r}"] = entry
        pln_per_pos_by_r[r] = (pk_pp, h0_pp)

    dense_to_base_out: dict[str, Any] = {}
    for r in BASE_DEPTHS:
        entry, _, _ = _finalize_pair(f"dense_to_base_r{r}")
        dense_to_base_out[f"r{r}"] = entry

    base_to_pln_out, _, _ = _finalize_pair("base_to_pln_r4")
    paired_comparison = compare_pln_vs_base_paired(dense_to_pln_out, dense_to_base_out)

    # 6. INTERP #28/#29 localized d_plat_move_sq blunder-detection oracle on Loop-50M PLN
    pln_blunder_oracle: dict[str, Any] = {}
    for r in (4, 8, 12):
        art = pair_artifacts[f"dense_to_pln_r{r}"]
        pk: PlatosKeyTransform = art["pk"]
        hk0: PlatosKeyTransform = art["haar_keys"][0]
        nat_moves = art["nat_moves"]
        cp_nat = _cp_loss_for_moves(eval_fen4s, nat_moves, sf_cache)
        move_sqs = [
            canonical_move_squares(f"{f4} 0 1", mv, flip_if_black=True)
            for f4, mv in zip(eval_fen4s, nat_moves, strict=True)
        ]
        loc_plat = compute_localized_disagreement_batch(
            h_dense_ev,
            h_pln_ev[r],
            mu_donor=pk.mu_donor,
            mu_recipient=pk.mu_recipient,
            rotation=pk.rotation,
            scale=pk.scale,
            move_squares=move_sqs,
            top_k=4,
        )
        loc_haar = compute_localized_disagreement_batch(
            h_dense_ev,
            h_pln_ev[r],
            mu_donor=hk0.mu_donor,
            mu_recipient=hk0.mu_recipient,
            rotation=hk0.rotation,
            scale=hk0.scale,
            move_squares=move_sqs,
            top_k=4,
        )
        pk_pp, h0_pp = pln_per_pos_by_r[r]
        signals = {
            "d_plat_move_sq": loc_plat["d_move_sq"],
            "d_plat_global": loc_plat["d_global"],
            "d_plat_max": loc_plat["d_max"],
            "d_plat_top4": loc_plat["d_top4"],
            "policy_entropy": pk_pp["policy_entropy"],
            "graft_reject_prob": pk_pp["graft_reject_prob"],
            "kl_graft_native": pk_pp["kl_graft_native"],
            "js_graft_native": pk_pp["js_graft_native"],
            "d_haar_move_sq": loc_haar["d_move_sq"],
            "kl_haar_native": h0_pp["kl_graft_native"],
        }
        pln_blunder_oracle[f"r{r}"] = evaluate_pln_blunder_oracle(
            cp_nat,
            signals,
            label=f"loop_50m_pln_r{r}_oracle",
            n_boot=int(args.n_boot),
            seed=int(args.seed) + r,
        )

    runtime_sec = float(time.perf_counter() - t_start)
    report = sanitize_for_json(
        {
            "experiment": (
                "INTERP #30: Platonic Alignment & Move-Square Geometry of "
                "Loop-50M PLN (R=12) vs Baseline Loop-50M (R=8) & Dense-58M"
            ),
            "repo_root": ".",
            "compute_cost_usd": 0.0,
            "runtime_sec": runtime_sec,
            "stockfish_engine": sf_name,
            "stockfish_depth": int(args.sf_depth),
            "checkpoints": {
                "dense_58m": "checkpoints/prod_scale_50m/scale_50m.safetensors",
                "loop_50m_base": "checkpoints/prod_loop_50m/loop_50m.safetensors",
                "loop_50m_pln": "checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors",
            },
            "splits": {
                "n_calib": split_info["n_calib"],
                "n_eval": split_info["n_eval"],
                "overlap_count": split_info["overlap_count"],
                "phase_counts_calib": split_info["phase_counts_calib"],
                "phase_counts_eval": split_info["phase_counts_eval"],
                "pool_valid_unique": split_info["pool_valid_unique"],
                "seed": split_info["seed"],
            },
            "graft_alpha": float(args.alpha),
            "haar_seeds": list(DEFAULT_HAAR_SEEDS),
            "ortho_tol": float(DEFAULT_ORTHO_TOL),
            "dense_to_pln": dense_to_pln_out,
            "dense_to_base": dense_to_base_out,
            "paired_pln_vs_base": paired_comparison,
            "base_to_pln_r4": base_to_pln_out,
            "pln_blunder_oracle": pln_blunder_oracle,
        }
    )
    verify_no_forbidden_paths(report)
    verify_no_nan_inf(report)

    summary = build_compact_interp30_summary(report)
    report_path = OUT_DIR / "interp30_report.json"
    summary_path = OUT_DIR / "interp30_summary.json"
    _atomic_write_json(report_path, report)
    _atomic_write_json(summary_path, summary)
    print(
        f"[INTERP #30] COMPLETE in {runtime_sec:.1f}s -> "
        f"{report_path.relative_to(REPO_ROOT)}, {summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
