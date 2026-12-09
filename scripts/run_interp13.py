#!/usr/bin/env python3
"""INTERP #13 Local CPU Experiment Runner (Part 13A + Part 13B).

Executes the complete Phase 10 INTERP #13 scientific investigation with strict
5-pillar anti-cheating rigor on local 2-vCPU hardware (``torch.set_num_threads(2)``):

- **Disjointness & Geometry Audit:** Programmatically asserts 0 train/calib/eval
  overlap across ``calib_500_seed42``, ``bench200`` (200 positions), and the
  canonical ``N=1,000`` disjoint DeepMind puzzle pool (0/307 train overlap), plus
  Procrustes orthogonality error ``< 1e-12``.
- **Stockfish 17.1 Exact WDL Ground Truth:** Uses ONLY the verified Stockfish 17.1
  binary (``UCI_ShowWDL`` at ``depth=12``, ``Threads=2, Hash=64``) and aborts if
  Stockfish 16 or another binary is detected.
- **Part 13A — Geometric, Zero-Training Composite & Cross-Scale Monitors + Law:**
  Evaluates single-model trajectory curvature/angular jerk, acceleration norm,
  late-loop policy flips, fold-local zero-training ECDF rank composites (0 fitted
  weights, 0 transductive leakage), and dual-model Cross-Scale Platonic
  Disagreement (``||R_{1M->50M} h_1m - h_50m||_2`` on Top-8 tactical squares) on
  BOTH ``bench200`` (``N=200``, exact apples-to-apples CP-loss comparison against
  ``37.135 -> 21.865`` & ``54.55%`` blunder recall) AND ``N=1,000`` disjoint
  puzzle first-move positions (both ``LoopChess-1M`` and ``LoopChess-50M``), plus
  the exact analytical Monitor-Recall Curve reconciling the Phase 5 ``1,200g`` H2H
  triad.
- **Part 13B — Mechanistic Cause of the PLN Search-Regime Crossover:**
  Compares ``Base LoopChess-50M (R=8)``, ``LoopChess-50M-PLN (R=8)``, and
  ``LoopChess-50M-PLN (R=12)`` on BOTH ``bench200`` and ``N=1,000`` disjoint
  puzzles for WDL calibration (3-class Brier, EV Brier, 10-bin ECE, MAE, Spearman
  ``r`` vs Stockfish 17.1 exact WDL & CP) and legal-masked policy breadth/sharpness
  (Top-1/3/5/16 recall vs benchmark target and SF 17.1 best move, entropy,
  normalized entropy, effective branching factor, Top-1 prob, Top-1-Top-2 margin,
  Top-3/5 mass), with exact paired permutation ``p_two``, paired bootstrap 95% CIs,
  and Holm-Bonferroni adjustment across all contrasts.

Outputs:
- ``results/phase10_interp13/interp13a_monitors_and_recall_law.json``
- ``results/phase10_interp13/interp13b_pln_crossover_mechanisms.json``
- ``results/phase10_interp13/interp13_summary.json``
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Politely cap CPU threads on 2-vCPU VM BEFORE importing heavy BLAS/PyTorch kernels
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import chess
import chess.engine
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import CHESSPOS64_DTYPE, decode_chesspos64_record
from chessfm.chess_transformer.move_vocab import (
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.interp13 import (
    adjust_pairwise_contrasts_holm,
    analytical_monitor_recall_curve,
    calibrate_analytical_recall_model,
    compare_models_paired_13b,
    compute_cross_scale_disagreement_monitor,
    compute_policy_breadth_and_sharpness,
    compute_trajectory_curvature_signals,
    compute_wdl_calibration_metrics,
    evaluate_interp13a_monitors,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    CanonicalPuzzlePlies,
    build_canonical_puzzle_plies,
    fit_platos_key,
)

# ---------------------------------------------------------------------------
# Verified Paths & Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase10_interp13"
CACHE_DIR = OUT_DIR / "cache"

BENCH200_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
PUZZLES_CSV = REPO_ROOT / "results" / "phase3_loop1m_scaled" / "deepmind_puzzles.csv"
OVERLAP_JSON = (
    REPO_ROOT
    / "results"
    / "phase2_step1_kaggle"
    / "step1_results"
    / "chesspos64_puzzle_overlap.json"
)
VAL_SHARD = Path("/tmp/val_shard.bin")

CKPT_LOOP_1M = REPO_ROOT / "checkpoints" / "prod_loop_1m" / "loop_1m.safetensors"
CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_50M_PLN = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"

# Verified Stockfish 17.1 binary (NEVER /usr/games/stockfish which is SF 16!)
SF171_BIN = Path(
    os.environ.get(
        "CHESSFM_SF171_BIN",
        str(
            REPO_ROOT
            / "results"
            / "phase5_onnx_parity"
            / "sf171_bin"
            / "extracted"
            / "stockfish"
            / "stockfish-ubuntu-x86-64-avx2"
        ),
    )
)

# Existing verified caches (Phase 4-6)
CACHE_CB_SUMMARY = REPO_ROOT / "results" / "phase4_circuit_breaker" / "circuit_breaker_summary.json"
CACHE_BENCH_1M_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_1m_bench200_r12.npz"
)
CACHE_BENCH_50M_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_50m_bench200_r8.npz"
)
CACHE_BENCH_PLN_R8_NPZ = (
    REPO_ROOT
    / "results"
    / "phase4_interp11_latent_safety"
    / "cache"
    / "loop_50m_pln_bench200_r8.npz"
)
CACHE_BENCH_PLN_R12_NPZ = (
    REPO_ROOT / "results" / "phase4_circuit_breaker" / "cache" / "loop_50m_pln_bench200_r12_r16.npz"
)

CACHE_CAL_1M_R8 = (
    REPO_ROOT / "results" / "phase6_zero_grad_lab" / "cache" / "zg2" / "loop_1m" / "cal_r8.npy"
)
CACHE_CAL_50M_R8 = Path("/tmp/plato_cache/loop_50m/fit_r8.npy")

CACHE_PUZ_1M_DIR = REPO_ROOT / "results" / "phase6_zero_grad_lab" / "cache" / "zg2" / "loop_1m"
CACHE_PUZ_1M_SIGS = (
    REPO_ROOT
    / "results"
    / "phase6_zero_grad_lab"
    / "cache"
    / "zg1_uncertainty"
    / "loop1m_puzzle_signals.npz"
)
CACHE_PUZ_1M_CUM_DELTA = (
    REPO_ROOT
    / "results"
    / "phase5_interp12_dark_tactics"
    / "cache"
    / "loop_1m"
    / "puzzle_cum_delta.npy"
)
CACHE_PUZ_50M_ZG2_DIR = (
    REPO_ROOT / "results" / "phase6_zero_grad_lab" / "cache" / "zg2" / "loop_50m"
)
CACHE_PUZ_50M_P5_DIR = REPO_ROOT / "results" / "phase5_interp12_dark_tactics" / "cache" / "loop_50m"
CACHE_PUZ_50M_WDL = (
    REPO_ROOT / "results" / "phase6_zero_grad_lab" / "cache" / "loop_50m" / "native_wdl_logits.npy"
)


# ---------------------------------------------------------------------------
# Helpers: Board Keys, Disjointness Audit, Encoding, Stockfish 17.1 WDL
# ---------------------------------------------------------------------------


def _norm_fen4(fen: str) -> str:
    """Return canonical 4-field FEN (placement, turn, castling, ep)."""
    parts = fen.strip().split()
    return " ".join(parts[:4])


def _canonical_stm_norm_fen4(board: chess.Board) -> str:
    """Return 4-field FEN from side-to-move POV (mirrored if Black to move)."""
    b = board.mirror() if board.turn == chess.BLACK else board
    return _norm_fen4(b.fen())


def _record_board_key_34b(rec: np.void) -> bytes:
    """Exact 34-byte canonical board key matching ``run_zg1_mind_meld.py``."""
    return (
        bytes(rec["board_nibbles"])
        + bytes([int(rec["meta_flags"]) & 0x1F])
        + bytes([int(rec["ep_square"])])
    )


def _record_to_norm_fen4(rec: np.void) -> str:
    """Reconstruct canonical White-to-move 4-field FEN from a ChessPos64 record."""
    dec = decode_chesspos64_record(rec)
    board = chess.Board.empty()
    board.turn = chess.WHITE
    sq_vals = dec["board_squares"]
    for sq in range(64):
        piece_code = int(sq_vals[sq])
        if piece_code == 0:
            continue
        if 1 <= piece_code <= 6:
            board.set_piece_at(sq, chess.Piece(piece_code, chess.WHITE))
        elif 7 <= piece_code <= 12:
            board.set_piece_at(sq, chess.Piece(piece_code - 6, chess.BLACK))
    own_k, own_q, opp_k, opp_q = dec["castling_rights"]
    castling_bb = chess.BB_EMPTY
    if own_k:
        castling_bb |= chess.BB_H1
    if own_q:
        castling_bb |= chess.BB_A1
    if opp_k:
        castling_bb |= chess.BB_H8
    if opp_q:
        castling_bb |= chess.BB_A8
    board.castling_rights = castling_bb
    board.ep_square = dec["ep_square"]
    board.halfmove_clock = dec["rule50"]
    return _norm_fen4(board.fen())


def uci_to_canonical_idx(uci: str, *, turn_black: bool) -> int:
    """Map UCI move string into canonical 1,968-move vocabulary index."""
    if not uci:
        return -1
    key = flip_move_uci(uci) if turn_black else uci
    return int(MOVE_TO_IDX.get(key, -1))


def load_bench200() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Load ``bench200`` records, encoded board planes ``(200,64,112)``, legal masks, target idx."""
    rows = [
        json.loads(line)
        for line in BENCH200_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 200, f"Expected 200 bench200 rows, got {len(rows)}"
    planes = np.stack([encode_fen_mode0(r["fen"], flip_if_black=True) for r in rows], axis=0)
    masks_list: list[np.ndarray] = []
    target_idx = np.full(len(rows), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        bd = chess.Board(r["fen"])
        flipped = bd.turn == chess.BLACK
        masks_list.append(legal_move_mask(bd, flipped=flipped))
        target_idx[i] = uci_to_canonical_idx(str(r["best_move"]), turn_black=flipped)
    return rows, planes.astype(np.float32), np.stack(masks_list, axis=0), target_idx


def load_disjoint_puzzles_and_audit(
    bench_rows: list[dict[str, Any]],
    *,
    n_puzzles: int = 1000,
    seed: int = 2026,
    n_fit: int = 500,
    calib_seed: int = 42,
) -> tuple[CanonicalPuzzlePlies, np.ndarray, dict[str, Any]]:
    """Load canonical N=1,000 disjoint puzzles & verify 0 train/calib/eval overlap."""
    all_puzzles = load_puzzles_csv(PUZZLES_CSV)
    ov_data = json.loads(OVERLAP_JSON.read_text(encoding="utf-8"))
    overlap_ids = {str(pid) for pid in ov_data.get("overlapping_puzzle_ids", [])}
    disjoint_pool = [p for p in all_puzzles if p.puzzle_id not in overlap_ids]

    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(len(disjoint_pool), size=n_puzzles, replace=False))
    selected = [disjoint_pool[int(i)] for i in chosen_idx]
    train_overlap_in_selected = sum(1 for p in selected if p.puzzle_id in overlap_ids)
    assert train_overlap_in_selected == 0, f"Train leak detected: {train_overlap_in_selected}"

    bundle = build_canonical_puzzle_plies(selected)
    ply1_idx = np.asarray(bundle.puzzle_ply_offsets[:-1], dtype=np.int64)
    assert ply1_idx.size == n_puzzles

    # Reconstruct exact calib_500_seed42 keys from /tmp/val_shard.bin
    mm = np.memmap(VAL_SHARD, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(mm.shape[0])
    cal_rng = np.random.default_rng(calib_seed)
    perm = cal_rng.permutation(n_total)
    fit_keys_34b: set[bytes] = set()
    fit_fens_4: set[str] = set()
    for idx_np in perm:
        rec = mm[int(idx_np)]
        key = _record_board_key_34b(rec)
        if key in fit_keys_34b:
            continue
        fit_keys_34b.add(key)
        fit_fens_4.add(_record_to_norm_fen4(rec))
        if len(fit_keys_34b) >= n_fit:
            break
    del mm

    calib_vs_puz_key34_ov = len(fit_keys_34b & bundle.all_premove_keys_34b)
    assert calib_vs_puz_key34_ov == 0, f"calib vs puzzle overlap: {calib_vs_puz_key34_ov}"

    bench_raw_fens = {_norm_fen4(r["fen"]) for r in bench_rows}
    bench_stm_fens = {_canonical_stm_norm_fen4(chess.Board(r["fen"])) for r in bench_rows}
    puz_ply1_raw_fens = {_norm_fen4(f) for f in bundle.ply1_fens}
    puz_ply1_stm_fens = {_canonical_stm_norm_fen4(chess.Board(f)) for f in bundle.ply1_fens}

    calib_vs_bench_ov = len(fit_fens_4 & (bench_raw_fens | bench_stm_fens))
    bench_vs_puz_ov = len(bench_raw_fens & puz_ply1_raw_fens) + len(
        bench_stm_fens & puz_ply1_stm_fens
    )
    assert calib_vs_bench_ov == 0, f"calib vs bench200 overlap: {calib_vs_bench_ov}"
    assert bench_vs_puz_ov == 0, f"bench200 vs puzzle ply1 overlap: {bench_vs_puz_ov}"

    audit = {
        "n_puzzles_total_pool": len(all_puzzles),
        "n_train_overlap_excluded": len(all_puzzles) - len(disjoint_pool),
        "n_puzzles_selected": n_puzzles,
        "first_puzzle_id": selected[0].puzzle_id,
        "last_puzzle_id": selected[-1].puzzle_id,
        "n_total_plies": int(bundle.board_planes.shape[0]),
        "n_ply1_positions": int(ply1_idx.size),
        "n_calib_procrustes": len(fit_keys_34b),
        "train_overlap_in_selected_puzzles": int(train_overlap_in_selected),
        "calib_vs_puzzle_all_premove_key34_overlap": int(calib_vs_puz_key34_ov),
        "calib_vs_bench200_norm_fen_overlap": int(calib_vs_bench_ov),
        "bench200_vs_puzzle_ply1_norm_fen_overlap": int(bench_vs_puz_ov),
    }
    return bundle, ply1_idx, audit


def run_stockfish171_wdl_ground_truth(
    fens: list[str],
    *,
    cache_path: Path,
    depth: int = 12,
    threads: int = 2,
    hash_mb: int = 64,
) -> dict[str, dict[str, Any]]:
    """Evaluate FENs with verified Stockfish 17.1 ``UCI_ShowWDL`` (cached by FEN)."""
    if not SF171_BIN.exists():
        raise FileNotFoundError(f"Verified Stockfish 17.1 binary missing at {SF171_BIN}")

    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cache = dict(raw.get("positions", {}))

    missing = [f for f in dict.fromkeys(fens) if f not in cache]
    engine = chess.engine.SimpleEngine.popen_uci(str(SF171_BIN))
    try:
        sf_name = str(engine.id.get("name", ""))
        if "17.1" not in sf_name:
            raise RuntimeError(
                f"Expected Stockfish 17.1, got {sf_name!r} from {SF171_BIN} — aborting!"
            )
        if missing:
            engine.configure({"Threads": int(threads), "Hash": int(hash_mb)})
            t0 = time.perf_counter()
            print(
                f"[SF 17.1] Running UCI_ShowWDL depth={depth} on {len(missing)}/{len(set(fens))} "
                f"positions (Threads={threads}, Hash={hash_mb}MB)...",
                flush=True,
            )
            for idx, fen in enumerate(missing, start=1):
                board = chess.Board(fen)
                info = engine.analyse(
                    board,
                    chess.engine.Limit(depth=int(depth)),
                    info=chess.engine.INFO_ALL,
                )
                score_stm = info["score"].pov(board.turn)
                wdl = score_stm.wdl()
                w, d, l_val = int(wdl.wins), int(wdl.draws), int(wdl.losses)
                total = max(w + d + l_val, 1)
                cp_val = score_stm.score(mate_score=10_000)
                pv = info.get("pv", [])
                best_uci = pv[0].uci() if pv else ""
                cache[fen] = {
                    "sf_version": sf_name,
                    "depth": int(depth),
                    "wdl_per_mille": [w, d, l_val],
                    "wdl_probs": [w / total, d / total, l_val / total],
                    "wdl_ev": float((w + 0.5 * d) / total),
                    "cp_stm": float(cp_val if cp_val is not None else 0.0),
                    "is_mate": bool(score_stm.is_mate()),
                    "mate_in": int(score_stm.mate()) if score_stm.is_mate() else None,
                    "best_move_uci": best_uci,
                }
                if idx % 200 == 0 or idx == len(missing):
                    dt = time.perf_counter() - t0
                    rate = dt / idx
                    print(
                        f"  [SF 17.1] {idx}/{len(missing)} done in {dt:.1f}s ({rate * 1000:.1f} ms/pos)",
                        flush=True,
                    )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "sf_version": sf_name,
                        "sf_binary": str(SF171_BIN),
                        "depth": int(depth),
                        "threads": int(threads),
                        "hash_mb": int(hash_mb),
                        "n_positions": len(cache),
                        "positions": cache,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            print(
                f"[SF 17.1] Verified {sf_name}; reusing all {len(set(fens))} cached positions "
                f"from {cache_path}",
                flush=True,
            )
    finally:
        engine.quit()

    return cache


def extract_all_loop_states(
    ckpt_path: Path,
    preset: str,
    planes: np.ndarray,
    *,
    num_loops: int = 8,
    batch_size: int = 32,
    cache_path: Path,
    ref_state_r8: np.ndarray | None = None,
) -> np.ndarray:
    """Extract & cache ``states[1..num_loops]`` of shape ``(N, R, 64, d_model)`` float32."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == planes.shape[0] and arr.shape[1] == num_loops:
            if ref_state_r8 is not None:
                diff = float(
                    np.max(np.abs(arr[:, -1].astype(np.float64) - ref_state_r8.astype(np.float64)))
                )
                assert diff < 1e-3, f"Cached state_r8 mismatch vs reference: max_diff={diff:.3e}"
            print(f"[Cache] Reusing {cache_path} shape={arr.shape}", flush=True)
            return arr

    t0 = time.perf_counter()
    print(
        f"[Forward] Extracting states[1..{num_loops}] for {ckpt_path.name} "
        f"on N={planes.shape[0]} boards (bs={batch_size})...",
        flush=True,
    )
    model = load_chess_transformer_checkpoint(
        str(ckpt_path), preset=preset, looped=True, device="cpu", strict=True
    )
    model.eval()
    n = planes.shape[0]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(planes[start : start + batch_size])
            _, traj = model.forward_trajectory(
                xb, num_loops=num_loops, compute_all_loop_outputs=False
            )
            # traj["states"] has [h_0, h_1, ..., h_R]; take h_1..h_R -> (B, R, 64, D)
            st = torch.stack(traj["states"][1 : num_loops + 1], dim=1).cpu().numpy()
            chunks.append(st.astype(np.float32))
    out = np.concatenate(chunks, axis=0)
    if ref_state_r8 is not None:
        diff = float(
            np.max(np.abs(out[:, -1].astype(np.float64) - ref_state_r8.astype(np.float64)))
        )
        print(f"  [Parity] state_r8 vs prior cache max_abs_diff={diff:.3e}", flush=True)
        assert diff < 1e-3, f"Forward parity failure: max_abs_diff={diff:.3e}"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    print(
        f"  [Forward] Saved {cache_path} ({out.shape}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    del model
    return out


def extract_loop50m_puz1k_codas(
    ply1_idx: np.ndarray,
    *,
    cache_path: Path,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``forward_coda`` on cached ``LoopChess-50M`` ``r=1..8`` states for N=1,000 ply-1 boards.

    Returns ``(policy_logits (1000, 8, 1968), wdl_logits (1000, 8, 3))`` float32.
    """
    if cache_path.exists():
        z = np.load(cache_path)
        print(f"[Cache] Reusing {cache_path} policy={z['policy_logits'].shape}", flush=True)
        return z["policy_logits"], z["wdl_logits"]

    t0 = time.perf_counter()
    print(
        f"[Coda] Running LoopChess-50M forward_coda across r=1..8 on N={ply1_idx.size} "
        "cached ply-1 states...",
        flush=True,
    )
    model = load_chess_transformer_checkpoint(
        str(CKPT_LOOP_50M), preset="loop_50m", looped=True, device="cpu", strict=True
    )
    model.eval()

    n = ply1_idx.size
    pol_all = np.empty((n, 8, 1968), dtype=np.float32)
    wdl_all = np.empty((n, 8, 3), dtype=np.float32)

    state_paths = {
        1: CACHE_PUZ_50M_ZG2_DIR / "puzzle_r1.npy",
        2: CACHE_PUZ_50M_P5_DIR / "puzzle_r2.npy",
        3: CACHE_PUZ_50M_ZG2_DIR / "puzzle_r3.npy",
        4: CACHE_PUZ_50M_P5_DIR / "puzzle_r4.npy",
        5: CACHE_PUZ_50M_ZG2_DIR / "puzzle_r5.npy",
        6: CACHE_PUZ_50M_P5_DIR / "puzzle_r6.npy",
        7: CACHE_PUZ_50M_ZG2_DIR / "puzzle_r7.npy",
        8: CACHE_PUZ_50M_ZG2_DIR / "puzzle_r8.npy",
    }

    with torch.no_grad():
        for r in range(1, 9):
            h_mm = np.load(state_paths[r], mmap_mode="r")
            h_ply1 = np.array(h_mm[ply1_idx], dtype=np.float32, copy=True)
            del h_mm
            for start in range(0, n, batch_size):
                hb = torch.from_numpy(h_ply1[start : start + batch_size])
                out = model.forward_coda(hb)
                pol_all[start : start + batch_size, r - 1] = out["policy_logits"].cpu().numpy()
                wdl_all[start : start + batch_size, r - 1] = out["wdl_logits"].cpu().numpy()

    # Parity verify r=8 against existing Phase 5/6 cached native logits
    ref_pol = np.load(CACHE_PUZ_50M_P5_DIR / "native_policy_logits.npy", mmap_mode="r")[ply1_idx]
    ref_wdl = np.load(CACHE_PUZ_50M_WDL, mmap_mode="r")[ply1_idx]
    pol_diff = float(np.max(np.abs(pol_all[:, 7].astype(np.float64) - ref_pol.astype(np.float64))))
    wdl_diff = float(np.max(np.abs(wdl_all[:, 7].astype(np.float64) - ref_wdl.astype(np.float64))))
    print(
        f"  [Parity] Loop-50M coda r=8 vs prior cache: pol_max_diff={pol_diff:.3e}, "
        f"wdl_max_diff={wdl_diff:.3e}",
        flush=True,
    )
    assert pol_diff < 1e-3 and wdl_diff < 1e-3

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, policy_logits=pol_all, wdl_logits=wdl_all)
    print(f"  [Coda] Saved {cache_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    del model
    return pol_all, wdl_all


def extract_pln_puz1k_r8_r12(
    planes_ply1: np.ndarray,
    *,
    cache_path: Path,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Single-pass ``LoopChess-50M-PLN`` ``R=12`` forward tapping ``r=8`` and ``r=12`` codas."""
    if cache_path.exists():
        z = np.load(cache_path)
        print(f"[Cache] Reusing {cache_path} shape={z['policy_logits_r12'].shape}", flush=True)
        return {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    n = planes_ply1.shape[0]
    print(
        f"[Forward] Single-pass LoopChess-50M-PLN (R=12 tapping r=8 & r=12 codas) on "
        f"N={n} disjoint puzzle ply-1 boards (bs={batch_size})...",
        flush=True,
    )
    model = load_chess_transformer_checkpoint(
        str(CKPT_LOOP_50M_PLN), preset="loop_50m", looped=True, device="cpu", strict=True
    )
    model.eval()

    pol_r8 = np.empty((n, 1968), dtype=np.float32)
    wdl_r8 = np.empty((n, 3), dtype=np.float32)
    pol_r12 = np.empty((n, 1968), dtype=np.float32)
    wdl_r12 = np.empty((n, 3), dtype=np.float32)

    n_batches = (n + batch_size - 1) // batch_size
    with torch.no_grad():
        for b_idx, start in enumerate(range(0, n, batch_size), start=1):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(planes_ply1[start:end])
            out12, traj = model.forward_trajectory(xb, num_loops=12, compute_all_loop_outputs=False)
            out8 = model.forward_coda(traj["states"][8])
            pol_r8[start:end] = out8["policy_logits"].cpu().numpy()
            wdl_r8[start:end] = out8["wdl_logits"].cpu().numpy()
            pol_r12[start:end] = out12["policy_logits"].cpu().numpy()
            wdl_r12[start:end] = out12["wdl_logits"].cpu().numpy()
            if b_idx % 10 == 0 or b_idx == n_batches:
                dt = time.perf_counter() - t0
                eta = (dt / end) * (n - end)
                print(
                    f"  [PLN R=12] batch {b_idx}/{n_batches} ({end}/{n}) "
                    f"elapsed={dt:.1f}s (~{dt / end * 1000:.0f} ms/pos, eta={eta:.0f}s)",
                    flush=True,
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        policy_logits_r8=pol_r8,
        wdl_logits_r8=wdl_r8,
        policy_logits_r12=pol_r12,
        wdl_logits_r12=wdl_r12,
    )
    print(f"  [PLN R=12] Saved {cache_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    del model
    return {
        "policy_logits_r8": pol_r8,
        "wdl_logits_r8": wdl_r8,
        "policy_logits_r12": pol_r12,
        "wdl_logits_r12": wdl_r12,
    }


def _extract_wdl_swing_v8_v1(wdl_logits_seq: np.ndarray) -> np.ndarray:
    """Compute ``|V_8 - V_1|`` from WDL logits sequence of shape ``(N, R>=8, 3)``."""
    sub = wdl_logits_seq[:, [0, 7], :].astype(np.float64)
    shift = sub - np.max(sub, axis=-1, keepdims=True)
    exp_w = np.exp(shift)
    probs = exp_w / np.sum(exp_w, axis=-1, keepdims=True)
    ev = probs[:, :, 0] + 0.5 * probs[:, :, 1]
    return np.ascontiguousarray(np.abs(ev[:, 1] - ev[:, 0]), dtype=np.float64)


def _extract_final_entropy(policy_logits_r8: np.ndarray, legal_masks: np.ndarray) -> np.ndarray:
    """Compute legal-masked Shannon entropy at ``r=8``."""
    logits = policy_logits_r8.astype(np.float64)
    masked = np.where(legal_masks, logits, -np.inf)
    shifted = np.where(legal_masks, masked - np.max(masked, axis=-1, keepdims=True), -np.inf)
    exp_v = np.where(legal_masks, np.exp(shifted), 0.0)
    sum_e = np.sum(exp_v, axis=-1, keepdims=True)
    probs = exp_v / np.maximum(sum_e, 1e-300)
    log_p = np.where(legal_masks, shifted - np.log(np.maximum(sum_e, 1e-300)), 0.0)
    pos = probs > 1e-30
    return np.maximum(-np.sum(np.where(pos, probs * np.where(pos, log_p, 0.0), 0.0), axis=-1), 0.0)


def _pack_sf171_arrays(
    fens: list[str],
    sf_cache: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(sf_wdl_probs (N,3), sf_cp (N,), sf_best_idx (N,))`` in canonical STM vocab."""
    n = len(fens)
    wdl = np.zeros((n, 3), dtype=np.float64)
    cp = np.zeros(n, dtype=np.float64)
    best_idx = np.full(n, -1, dtype=np.int64)
    for i, fen in enumerate(fens):
        entry = sf_cache[fen]
        wdl[i] = entry["wdl_probs"]
        cp[i] = float(entry["cp_stm"])
        bd = chess.Board(fen)
        best_idx[i] = uci_to_canonical_idx(
            str(entry["best_move_uci"]), turn_black=(bd.turn == chess.BLACK)
        )
    return wdl, cp, best_idx


def _strip_per_position(d: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-ready copy without bulky per-position numpy arrays."""
    return {k: v for k, v in d.items() if k != "per_position"}


# ---------------------------------------------------------------------------
# Main Experiment Driver
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #13 (Part 13A & Part 13B) on local CPU."
    )
    parser.add_argument(
        "--sf-depth", type=int, default=12, help="Stockfish 17.1 depth (default 12)"
    )
    parser.add_argument("--n-perm", type=int, default=10_000, help="Paired permutation count")
    parser.add_argument("--n-boot", type=int, default=2_000, help="Bootstrap resample count")
    args = parser.parse_args()

    t_global = time.perf_counter()
    torch.set_num_threads(2)
    assert torch.get_num_threads() == 2, f"Expected 2 torch threads, got {torch.get_num_threads()}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Init] torch.get_num_threads() == {torch.get_num_threads()}", flush=True)

    # 1. Load datasets & assert 0 train/calib/eval overlap
    bench_rows, bench_planes, bench_legal, bench_target_idx = load_bench200()
    bench_fens = [str(r["fen"]) for r in bench_rows]
    puz_bundle, ply1_idx, disjoint_audit = load_disjoint_puzzles_and_audit(bench_rows)
    puz_ply1_fens = list(puz_bundle.ply1_fens)
    puz_ply1_planes = np.asarray(puz_bundle.board_planes[ply1_idx], dtype=np.float32)
    puz_ply1_legal = puz_bundle.legal_masks[ply1_idx]
    puz_ply1_target = puz_bundle.expected_move_idx[ply1_idx]
    puz_ply1_mate_masks = puz_bundle.checkmate_move_masks[ply1_idx]
    print(f"[Audit] Disjointness verified: {json.dumps(disjoint_audit)}", flush=True)

    # 2. Fit strictly disjoint Cross-Scale Procrustes map R_{1M -> 50M} on calib_500_seed42
    cal_1m_r8 = np.load(CACHE_CAL_1M_R8)
    cal_50m_r8 = np.load(CACHE_CAL_50M_R8)
    key_1m_to_50m = fit_platos_key(cal_1m_r8, cal_50m_r8)
    assert key_1m_to_50m.orthogonality_error < 1e-12, (
        f"Orthogonality violation: {key_1m_to_50m.orthogonality_error:.3e}"
    )
    print(
        f"[Procrustes 1M->50M] ortho_err={key_1m_to_50m.orthogonality_error:.3e}, "
        f"fit_r2={key_1m_to_50m.fit_r2:.4f}, fit_cos={key_1m_to_50m.fit_cosine:.4f}",
        flush=True,
    )

    # 3. Load cached bench200 trajectories & compute missing full r=1..8 states for curvature
    b_1m_npz = np.load(CACHE_BENCH_1M_NPZ)
    b_50m_npz = np.load(CACHE_BENCH_50M_NPZ)
    b_pln_r8_npz = np.load(CACHE_BENCH_PLN_R8_NPZ)
    b_pln_r12_npz = np.load(CACHE_BENCH_PLN_R12_NPZ)
    cb_summary = json.loads(CACHE_CB_SUMMARY.read_text(encoding="utf-8"))
    cb_per_pos = cb_summary["per_position_bench200"]
    assert len(cb_per_pos) == 200
    for i in range(200):
        assert cb_per_pos[i]["fen"] == bench_fens[i], f"bench200 ordering mismatch at {i}"

    b_1m_states_r1_8 = extract_all_loop_states(
        CKPT_LOOP_1M,
        "loop_1m",
        bench_planes,
        num_loops=8,
        batch_size=32,
        cache_path=CACHE_DIR / "bench200_loop1m_states_r1_8.npy",
        ref_state_r8=b_1m_npz["state_8"],
    )
    b_50m_states_r1_8 = extract_all_loop_states(
        CKPT_LOOP_50M,
        "loop_50m",
        bench_planes,
        num_loops=8,
        batch_size=32,
        cache_path=CACHE_DIR / "bench200_loop50m_states_r1_8.npy",
        ref_state_r8=b_50m_npz["state_8"],
    )

    # 4. Run verified Stockfish 17.1 UCI_ShowWDL on bench200 (200) + puzzle ply-1 (1,000)
    sf171_cache = run_stockfish171_wdl_ground_truth(
        bench_fens + puz_ply1_fens,
        cache_path=CACHE_DIR / "sf171_wdl_cache.json",
        depth=args.sf_depth,
        threads=2,
        hash_mb=64,
    )
    b_sf_wdl, b_sf_cp, b_sf_best_idx = _pack_sf171_arrays(bench_fens, sf171_cache)
    p_sf_wdl, p_sf_cp, p_sf_best_idx = _pack_sf171_arrays(puz_ply1_fens, sf171_cache)

    # 5. Extract Loop-50M r=1..8 codas on N=1,000 puzzle ply-1 cached states & PLN R=12 single pass
    p_50m_pol_r1_8, p_50m_wdl_r1_8 = extract_loop50m_puz1k_codas(
        ply1_idx, cache_path=CACHE_DIR / "puz1k_loop50m_coda_r1_8.npz", batch_size=32
    )
    p_pln = extract_pln_puz1k_r8_r12(
        puz_ply1_planes, cache_path=CACHE_DIR / "puz1k_loop50m_pln_r8_r12.npz", batch_size=16
    )

    # =======================================================================
    # PART 13A: Geometric, Zero-Training Composite & Cross-Scale Monitors
    # =======================================================================
    print("\n=== Running Part 13A Analysis ===", flush=True)

    # --- 13A.1: bench200 LoopChess-1M (apples-to-apples vs Phase 4 37.135 -> 21.865) ---
    b_fast_cp = np.array([float(r["loop_1m_fast_cp_loss"]) for r in cb_per_pos], dtype=np.float64)
    b_esc_cp = np.array([float(r["loop_1m_mcts16_cp_loss"]) for r in cb_per_pos], dtype=np.float64)
    b_fast_corr = np.array(
        [str(r["loop_1m_fast_uci"]) == str(r["bench_best_uci"]) for r in cb_per_pos], dtype=bool
    )
    b_esc_corr = np.array(
        [str(r["loop_1m_mcts16_uci"]) == str(r["bench_best_uci"]) for r in cb_per_pos], dtype=bool
    )
    b_is_blunder100 = b_fast_cp >= 100.0
    assert int(np.sum(b_is_blunder100)) == 22, (
        f"Expected 22 bench200 blunders >=100cp, got {int(np.sum(b_is_blunder100))}"
    )
    assert abs(float(np.mean(b_fast_cp)) - 37.135) < 1e-6

    b_1m_curv = compute_trajectory_curvature_signals(
        b_1m_states_r1_8,
        b_1m_npz["policy_logits"][:, :8, :],
        bench_legal,
        eval_loop=8,
        late_window=(6, 7, 8),
    )
    b_1m_wdl_swing = _extract_wdl_swing_v8_v1(b_1m_npz["wdl_logits"][:, :8, :])
    b_1m_entropy = _extract_final_entropy(b_1m_npz["policy_logits"][:, 7, :], bench_legal)
    b_1m_xdis = compute_cross_scale_disagreement_monitor(
        b_1m_npz["state_8"],
        b_50m_npz["state_8"],
        key_1m_to_50m,
        b_1m_npz["cum_delta_8"],
        k_squares=8,
    )

    b_1m_monitors: dict[str, np.ndarray] = {
        "wdl_value_swing": b_1m_wdl_swing,
        "final_policy_entropy": b_1m_entropy,
        **b_1m_curv,
        "platonic_disagreement_top8_mean": b_1m_xdis["signals"]["platonic_disagreement_top8_mean"],
        "platonic_disagreement_top8_max": b_1m_xdis["signals"]["platonic_disagreement_top8_max"],
        "platonic_disagreement_all64_mean": b_1m_xdis["signals"][
            "platonic_disagreement_all64_mean"
        ],
    }
    b_1m_composites = {
        "composite_wdl_flip_kl": ("wdl_value_swing", "late_policy_flip_count", "late_policy_kl"),
        "composite_wdl_js": ("wdl_value_swing", "late_policy_js"),
        "composite_wdl_jerk_flip": (
            "wdl_value_swing",
            "angular_jerk_late",
            "late_policy_flip_count",
        ),
        "composite_wdl_plus_platonic_top8": (
            "wdl_value_swing",
            "platonic_disagreement_top8_mean",
        ),
    }
    b_1m_regimes = {
        "platonic_disagreement_top8_mean": "dual_model_cross_scale",
        "platonic_disagreement_top8_max": "dual_model_cross_scale",
        "platonic_disagreement_all64_mean": "dual_model_cross_scale",
        "composite_wdl_plus_platonic_top8": "dual_model_cross_scale",
    }

    res_13a_bench200_1m = evaluate_interp13a_monitors(
        b_1m_monitors,
        is_error=b_is_blunder100,
        composite_specs=b_1m_composites,
        information_regimes=b_1m_regimes,
        fast_cp_losses=b_fast_cp,
        esc_cp_losses=b_esc_cp,
        fast_correct=b_fast_corr,
        esc_correct=b_esc_corr,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=args.n_perm,
        n_bootstrap=args.n_boot,
        seed=42,
    )

    # --- 13A.2: bench200 LoopChess-50M (Base R=8) non-best-move error monitor evaluation ---
    b_50m_top1 = np.argmax(
        np.where(bench_legal, b_50m_npz["policy_logits"][:, 7, :], -np.inf), axis=-1
    )
    b_50m_is_err_sf = b_50m_top1 != b_sf_best_idx
    b_50m_curv = compute_trajectory_curvature_signals(
        b_50m_states_r1_8,
        b_50m_npz["policy_logits"][:, :8, :],
        bench_legal,
        eval_loop=8,
        late_window=(6, 7, 8),
    )
    b_50m_monitors: dict[str, np.ndarray] = {
        "wdl_value_swing": _extract_wdl_swing_v8_v1(b_50m_npz["wdl_logits"][:, :8, :]),
        "final_policy_entropy": _extract_final_entropy(
            b_50m_npz["policy_logits"][:, 7, :], bench_legal
        ),
        **b_50m_curv,
    }
    b_50m_composites = {
        "composite_wdl_flip_kl": ("wdl_value_swing", "late_policy_flip_count", "late_policy_kl"),
        "composite_wdl_js": ("wdl_value_swing", "late_policy_js"),
        "composite_wdl_jerk_flip": (
            "wdl_value_swing",
            "angular_jerk_late",
            "late_policy_flip_count",
        ),
    }
    res_13a_bench200_50m = evaluate_interp13a_monitors(
        b_50m_monitors,
        is_error=b_50m_is_err_sf,
        composite_specs=b_50m_composites,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=args.n_perm,
        n_bootstrap=args.n_boot,
        seed=42,
    )

    # --- 13A.3: N=1,000 Disjoint Puzzles (First Player Move) LoopChess-1M ---
    p_1m_states = np.stack(
        [np.load(CACHE_PUZ_1M_DIR / f"puz_r{r}.npy", mmap_mode="r")[ply1_idx] for r in range(1, 9)],
        axis=1,
    )
    p_1m_logits = np.stack(
        [
            np.load(CACHE_PUZ_1M_DIR / f"nat_logits_r{r}.npy", mmap_mode="r")[ply1_idx]
            for r in range(1, 9)
        ],
        axis=1,
    )
    p_1m_sigs_npz = np.load(CACHE_PUZ_1M_SIGS)
    p_1m_wdl_swing = p_1m_sigs_npz["value_swing_v8_v1"][ply1_idx].astype(np.float64)
    p_1m_cum_delta = np.load(CACHE_PUZ_1M_CUM_DELTA, mmap_mode="r")[ply1_idx].astype(np.float64)
    p_50m_state_r8 = np.load(CACHE_PUZ_50M_ZG2_DIR / "puzzle_r8.npy", mmap_mode="r")[ply1_idx]

    p_1m_top1 = np.argmax(np.where(puz_ply1_legal, p_1m_logits[:, 7, :], -np.inf), axis=-1)
    p_1m_correct = (p_1m_top1 == puz_ply1_target) | puz_ply1_mate_masks[
        np.arange(ply1_idx.size), p_1m_top1
    ]
    p_1m_is_miss = ~p_1m_correct

    p_1m_curv = compute_trajectory_curvature_signals(
        p_1m_states, p_1m_logits, puz_ply1_legal, eval_loop=8, late_window=(6, 7, 8)
    )
    p_1m_entropy = _extract_final_entropy(p_1m_logits[:, 7, :], puz_ply1_legal)
    p_1m_xdis = compute_cross_scale_disagreement_monitor(
        p_1m_states[:, 7],
        p_50m_state_r8,
        key_1m_to_50m,
        p_1m_cum_delta,
        k_squares=8,
    )
    p_1m_monitors: dict[str, np.ndarray] = {
        "wdl_value_swing": p_1m_wdl_swing,
        "final_policy_entropy": p_1m_entropy,
        **p_1m_curv,
        "platonic_disagreement_top8_mean": p_1m_xdis["signals"]["platonic_disagreement_top8_mean"],
        "platonic_disagreement_top8_max": p_1m_xdis["signals"]["platonic_disagreement_top8_max"],
        "platonic_disagreement_all64_mean": p_1m_xdis["signals"][
            "platonic_disagreement_all64_mean"
        ],
    }
    res_13a_puz1k_1m = evaluate_interp13a_monitors(
        p_1m_monitors,
        is_error=p_1m_is_miss,
        composite_specs=b_1m_composites,
        information_regimes=b_1m_regimes,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=args.n_perm,
        n_bootstrap=args.n_boot,
        seed=42,
    )
    del p_1m_states

    # --- 13A.4: N=1,000 Disjoint Puzzles (First Player Move) LoopChess-50M (Base R=8) ---
    p_50m_states = np.stack(
        [
            np.load(
                (CACHE_PUZ_50M_ZG2_DIR if r in (1, 3, 5, 7, 8) else CACHE_PUZ_50M_P5_DIR)
                / f"puzzle_r{r}.npy",
                mmap_mode="r",
            )[ply1_idx]
            for r in range(1, 9)
        ],
        axis=1,
    )
    p_50m_top1 = np.argmax(np.where(puz_ply1_legal, p_50m_pol_r1_8[:, 7, :], -np.inf), axis=-1)
    p_50m_correct = (p_50m_top1 == puz_ply1_target) | puz_ply1_mate_masks[
        np.arange(ply1_idx.size), p_50m_top1
    ]
    p_50m_is_miss = ~p_50m_correct

    p_50m_curv = compute_trajectory_curvature_signals(
        p_50m_states, p_50m_pol_r1_8, puz_ply1_legal, eval_loop=8, late_window=(6, 7, 8)
    )
    del p_50m_states
    p_50m_monitors: dict[str, np.ndarray] = {
        "wdl_value_swing": _extract_wdl_swing_v8_v1(p_50m_wdl_r1_8),
        "final_policy_entropy": _extract_final_entropy(p_50m_pol_r1_8[:, 7, :], puz_ply1_legal),
        **p_50m_curv,
    }
    res_13a_puz1k_50m = evaluate_interp13a_monitors(
        p_50m_monitors,
        is_error=p_50m_is_miss,
        composite_specs=b_50m_composites,
        target_budget=0.30,
        n_folds=5,
        n_random_seeds=20,
        n_permutations=args.n_perm,
        n_bootstrap=args.n_boot,
        seed=42,
    )

    # --- 13A.5: Analytical Monitor-Recall Law (reconciling Phase 5 1,200g H2H) ---
    cal_law = calibrate_analytical_recall_model()
    cp_law = cal_law["calibrated_params"]
    recall_grid = [
        0.0,
        0.10,
        0.20,
        0.30,
        0.316,
        0.40,
        0.50,
        12.0 / 22.0,
        0.60,
        0.65,
        0.70,
        float(cp_law["critical_recall_r_star"]),
        0.80,
        0.85,
        0.90,
        0.95,
        1.00,
    ]
    recall_grid_sorted = sorted({round(r, 6) for r in recall_grid})
    recall_curve_calibrated = analytical_monitor_recall_curve(
        recall_grid_sorted,
        p_esc=0.316,
        plies_per_player=43.0,
        blunder_rate=float(cp_law["b_eff_per_ply"]),
        rescue_q_cb=float(cp_law["q_64_rescue"]),
        rescue_q_ref=float(cp_law["q_16_rescue"]),
        use_discrete_survival=True,
    )
    # Sensitivity grid across plies_per_player in {42, 43, 44, 45}
    plies_sensitivity = {}
    for lp in (42.0, 43.0, 44.0, 45.0):
        c_lp = analytical_monitor_recall_curve(
            [12.0 / 22.0, float(cp_law["critical_recall_r_star"]), 0.85, 0.95],
            p_esc=0.316,
            plies_per_player=lp,
            blunder_rate=float(cp_law["b_eff_per_ply"]),
            rescue_q_cb=float(cp_law["q_64_rescue"]),
            rescue_q_ref=float(cp_law["q_16_rescue"]),
        )
        plies_sensitivity[f"L_{int(lp)}"] = {
            "at_r54_55_vs_rand_elo": c_lp["vs_equal_budget_random"][0]["elo_delta"],
            "at_r54_55_vs_always16_elo": c_lp["vs_always_ref_search"][0]["elo_delta"],
            "at_r_star_vs_always16_elo": c_lp["vs_always_ref_search"][1]["elo_delta"],
            "at_r85_vs_always16_elo": c_lp["vs_always_ref_search"][2]["elo_delta"],
            "at_r95_vs_always16_elo": c_lp["vs_always_ref_search"][3]["elo_delta"],
        }

    interp13a_payload = sanitize_for_json(
        {
            "experiment": "INTERP_13A_monitors_and_recall_law",
            "disjointness_audit": disjoint_audit,
            "procrustes_1m_to_50m": key_1m_to_50m.to_dict(),
            "bench200_loop1m_blunder100_cp_eval": res_13a_bench200_1m,
            "bench200_loop50m_sf171_nonbest_eval": res_13a_bench200_50m,
            "puzzles_1000_ply1_loop1m_miss_eval": res_13a_puz1k_1m,
            "puzzles_1000_ply1_loop50m_miss_eval": res_13a_puz1k_50m,
            "analytical_monitor_recall_law": {
                "phase5_1200g_calibration": cal_law,
                "recall_curve": recall_curve_calibrated,
                "plies_sensitivity": plies_sensitivity,
            },
        }
    )
    out_13a_path = OUT_DIR / "interp13a_monitors_and_recall_law.json"
    out_13a_path.write_text(json.dumps(interp13a_payload, indent=2), encoding="utf-8")
    print(f"[Saved] {out_13a_path}", flush=True)

    # =======================================================================
    # PART 13B: Mechanistic Cause of the PLN Search-Regime Crossover
    # =======================================================================
    print("\n=== Running Part 13B Analysis ===", flush=True)

    def _eval_13b_dataset(
        dataset_name: str,
        models_data: dict[str, tuple[np.ndarray, np.ndarray]],
        legal_masks: np.ndarray,
        target_idx: np.ndarray,
        accepted_masks: np.ndarray | None,
        sf_wdl: np.ndarray,
        sf_cp: np.ndarray,
        sf_best_idx: np.ndarray,
    ) -> dict[str, Any]:
        model_summaries: dict[str, Any] = {}
        combined_per_pos: dict[str, dict[str, np.ndarray]] = {}
        for m_name, (pol_logits, wdl_logits) in models_data.items():
            wdl_res = compute_wdl_calibration_metrics(wdl_logits, sf_wdl, sf_cp, n_bins=10)
            pol_res = compute_policy_breadth_and_sharpness(
                pol_logits,
                legal_masks,
                target_idx,
                accepted_masks=accepted_masks,
                sf_best_idx=sf_best_idx,
                ks=(1, 3, 5, 16),
            )
            model_summaries[m_name] = {
                "wdl_calibration": _strip_per_position(wdl_res),
                "policy_breadth_sharpness": _strip_per_position(pol_res),
            }
            combined_per_pos[m_name] = {
                "brier_wdl_3class": wdl_res["per_position"]["brier_wdl_3class"],
                "brier_expected_score": wdl_res["per_position"]["brier_expected_score"],
                "abs_err_ev": wdl_res["per_position"]["abs_err_ev"],
                "top1_hit_target": pol_res["per_position"]["top1_hit_target"],
                "top3_hit_target": pol_res["per_position"]["top3_hit_target"],
                "top5_hit_target": pol_res["per_position"]["top5_hit_target"],
                "top16_hit_target": pol_res["per_position"]["top16_hit_target"],
                "top1_hit_sf": pol_res["per_position"]["top1_hit_sf"],
                "top3_hit_sf": pol_res["per_position"]["top3_hit_sf"],
                "top5_hit_sf": pol_res["per_position"]["top5_hit_sf"],
                "top16_hit_sf": pol_res["per_position"]["top16_hit_sf"],
                "target_prob": pol_res["per_position"]["target_prob"],
                "sf_best_prob": pol_res["per_position"]["sf_best_prob"],
                "entropy": pol_res["per_position"]["entropy"],
                "norm_entropy": pol_res["per_position"]["norm_entropy"],
                "eff_branching": pol_res["per_position"]["eff_branching"],
                "top1_prob": pol_res["per_position"]["top1_prob"],
                "top1_top2_margin": pol_res["per_position"]["top1_top2_margin"],
                "top3_mass": pol_res["per_position"]["top3_mass"],
                "top5_mass": pol_res["per_position"]["top5_mass"],
            }

        raw_contrasts = {
            "PLN_R12_vs_Base_R8": compare_models_paired_13b(
                combined_per_pos["pln_r12"],
                combined_per_pos["base_r8"],
                n_permutations=args.n_perm,
                n_bootstrap=args.n_boot,
                seed=2026,
            ),
            "PLN_R8_vs_Base_R8": compare_models_paired_13b(
                combined_per_pos["pln_r8"],
                combined_per_pos["base_r8"],
                n_permutations=args.n_perm,
                n_bootstrap=args.n_boot,
                seed=3026,
            ),
            "PLN_R12_vs_PLN_R8": compare_models_paired_13b(
                combined_per_pos["pln_r12"],
                combined_per_pos["pln_r8"],
                n_permutations=args.n_perm,
                n_bootstrap=args.n_boot,
                seed=4026,
            ),
        }
        adj_contrasts = adjust_pairwise_contrasts_holm(raw_contrasts)
        return {
            "dataset": dataset_name,
            "n_positions": int(legal_masks.shape[0]),
            "models": model_summaries,
            "paired_contrasts": adj_contrasts,
        }

    bench_13b = _eval_13b_dataset(
        "bench200",
        {
            "base_r8": (b_50m_npz["policy_logits"][:, 7, :], b_50m_npz["wdl_logits"][:, 7, :]),
            "pln_r8": (b_pln_r8_npz["policy_logits"][:, 7, :], b_pln_r8_npz["wdl_logits"][:, 7, :]),
            "pln_r12": (b_pln_r12_npz["policy_logits_12"], b_pln_r12_npz["wdl_logits_12"]),
        },
        bench_legal,
        bench_target_idx,
        None,
        b_sf_wdl,
        b_sf_cp,
        b_sf_best_idx,
    )

    # Phase breakdown on bench200 (opening / middlegame / endgame)
    bench_phase_breakdown: dict[str, Any] = {}
    for phase in ("opening", "middlegame", "endgame"):
        idx_p = np.array([i for i, r in enumerate(bench_rows) if str(r.get("phase")) == phase])
        if idx_p.size < 5:
            continue
        bench_phase_breakdown[phase] = {
            "n_positions": int(idx_p.size),
            "models": {
                m_name: {
                    "wdl_calibration": _strip_per_position(
                        compute_wdl_calibration_metrics(
                            wdl_l[idx_p], b_sf_wdl[idx_p], b_sf_cp[idx_p]
                        )
                    ),
                    "policy_breadth_sharpness": _strip_per_position(
                        compute_policy_breadth_and_sharpness(
                            pol_l[idx_p],
                            bench_legal[idx_p],
                            bench_target_idx[idx_p],
                            sf_best_idx=b_sf_best_idx[idx_p],
                            ks=(1, 3, 5, 16),
                        )
                    ),
                }
                for m_name, (pol_l, wdl_l) in {
                    "base_r8": (
                        b_50m_npz["policy_logits"][:, 7, :],
                        b_50m_npz["wdl_logits"][:, 7, :],
                    ),
                    "pln_r8": (
                        b_pln_r8_npz["policy_logits"][:, 7, :],
                        b_pln_r8_npz["wdl_logits"][:, 7, :],
                    ),
                    "pln_r12": (b_pln_r12_npz["policy_logits_12"], b_pln_r12_npz["wdl_logits_12"]),
                }.items()
            },
        }

    puz1k_13b = _eval_13b_dataset(
        "disjoint_puzzles_1000_ply1",
        {
            "base_r8": (p_50m_pol_r1_8[:, 7, :], p_50m_wdl_r1_8[:, 7, :]),
            "pln_r8": (p_pln["policy_logits_r8"], p_pln["wdl_logits_r8"]),
            "pln_r12": (p_pln["policy_logits_r12"], p_pln["wdl_logits_r12"]),
        },
        puz_ply1_legal,
        puz_ply1_target,
        puz_ply1_mate_masks,
        p_sf_wdl,
        p_sf_cp,
        p_sf_best_idx,
    )

    interp13b_payload = sanitize_for_json(
        {
            "experiment": "INTERP_13B_pln_search_regime_crossover",
            "disjointness_audit": disjoint_audit,
            "stockfish_ground_truth": {
                "engine_name": next(iter(sf171_cache.values()))["sf_version"],
                "binary_path": str(SF171_BIN),
                "depth": int(args.sf_depth),
                "uci_show_wdl": True,
                "n_bench200": len(bench_fens),
                "n_puzzles_1000_ply1": len(puz_ply1_fens),
            },
            "bench200": bench_13b,
            "bench200_by_phase": bench_phase_breakdown,
            "puzzles_1000_ply1": puz1k_13b,
        }
    )
    out_13b_path = OUT_DIR / "interp13b_pln_crossover_mechanisms.json"
    out_13b_path.write_text(json.dumps(interp13b_payload, indent=2), encoding="utf-8")
    print(f"[Saved] {out_13b_path}", flush=True)

    # =======================================================================
    # Unified Executive Summary JSON
    # =======================================================================
    def _top_monitor_row(res_13a: dict[str, Any], name: str) -> dict[str, Any]:
        m = res_13a["monitors"][name]
        cp_m = m["oof_cv"]["cp_metrics"]
        return {
            "name": name,
            "information_regime": m["information_regime"],
            "oof_recall": m["oof_cv"]["error_recall"],
            "exact_30pct_recall": m["exact_budget"]["error_recall"],
            "oof_achieved_rate": m["oof_cv"]["achieved_escalation_rate"],
            "auroc": m["auroc"]["point"],
            "auroc_ci95": [m["auroc"]["ci95_low"], m["auroc"]["ci95_high"]],
            "oof_cp_loss": cp_m["mean_cp_loss"] if cp_m else None,
            "raw_p_one": m["multiple_testing"]["raw_p_one"],
            "bonferroni_p_one": m["multiple_testing"]["bonferroni_p_one"],
            "holm_p_one": m["multiple_testing"]["holm_p_one"],
        }

    best_single_b200 = res_13a_bench200_1m["rankings"]["single_model_latent"][0]
    best_dual_b200 = res_13a_bench200_1m["rankings"]["dual_model_cross_scale"][0]
    best_single_puz = res_13a_puz1k_1m["rankings"]["single_model_latent"][0]
    best_dual_puz = res_13a_puz1k_1m["rankings"]["dual_model_cross_scale"][0]

    summary_payload = sanitize_for_json(
        {
            "experiment": "INTERP_13_summary",
            "total_elapsed_s": float(time.perf_counter() - t_global),
            "torch_num_threads": int(torch.get_num_threads()),
            "disjointness_audit": disjoint_audit,
            "procrustes_orthogonality_error": float(key_1m_to_50m.orthogonality_error),
            "stockfish_17_1_verified": next(iter(sf171_cache.values()))["sf_version"],
            "part_13a_highlights": {
                "bench200_loop1m_baseline_cp_loss": res_13a_bench200_1m["baseline_cp_loss"],
                "bench200_loop1m_n_blunders_100cp": res_13a_bench200_1m["n_errors"],
                "bench200_loop1m_n_monitors_tested": res_13a_bench200_1m["n_monitors_tested"],
                "bench200_loop1m_wdl_swing_ref": _top_monitor_row(
                    res_13a_bench200_1m, "wdl_value_swing"
                ),
                "bench200_loop1m_best_single_model": _top_monitor_row(
                    res_13a_bench200_1m, best_single_b200
                ),
                "bench200_loop1m_best_dual_model": _top_monitor_row(
                    res_13a_bench200_1m, best_dual_b200
                ),
                "puz1k_loop1m_best_single_model": _top_monitor_row(
                    res_13a_puz1k_1m, best_single_puz
                ),
                "puz1k_loop1m_best_dual_model": _top_monitor_row(res_13a_puz1k_1m, best_dual_puz),
                "puz1k_loop50m_best_single_model": _top_monitor_row(
                    res_13a_puz1k_50m, res_13a_puz1k_50m["rankings"]["single_model_latent"][0]
                ),
                "analytical_recall_law": {
                    "b_eff_per_ply": cp_law["b_eff_per_ply"],
                    "q_16_rescue": cp_law["q_16_rescue"],
                    "q_64_rescue": cp_law["q_64_rescue"],
                    "critical_recall_r_star": cp_law["critical_recall_r_star"],
                    "phase5_triad_fit": cal_law["phase5_triad_fit"],
                },
            },
            "part_13b_highlights": {
                "bench200_pln_r12_vs_base_r8": bench_13b["paired_contrasts"]["PLN_R12_vs_Base_R8"][
                    "metrics"
                ],
                "puz1k_pln_r12_vs_base_r8": puz1k_13b["paired_contrasts"]["PLN_R12_vs_Base_R8"][
                    "metrics"
                ],
                "bench200_wdl_summary": {
                    k: {
                        "brier_wdl_3class": v["wdl_calibration"]["brier_wdl_3class"],
                        "brier_expected_score": v["wdl_calibration"]["brier_expected_score"],
                        "ece": v["wdl_calibration"]["ece"],
                        "mae_expected_score": v["wdl_calibration"]["mae_expected_score"],
                        "spearman_r_wdl": v["wdl_calibration"]["spearman_r_wdl"],
                        "spearman_r_cp_clipped": v["wdl_calibration"]["spearman_r_cp_clipped"],
                        "top1_recall_target": v["policy_breadth_sharpness"]["top1_recall_target"],
                        "top3_recall_target": v["policy_breadth_sharpness"]["top3_recall_target"],
                        "top5_recall_target": v["policy_breadth_sharpness"]["top5_recall_target"],
                        "top16_recall_target": v["policy_breadth_sharpness"]["top16_recall_target"],
                        "top1_recall_sf": v["policy_breadth_sharpness"]["top1_recall_sf"],
                        "top3_recall_sf": v["policy_breadth_sharpness"]["top3_recall_sf"],
                        "top5_recall_sf": v["policy_breadth_sharpness"]["top5_recall_sf"],
                        "entropy_mean": v["policy_breadth_sharpness"]["entropy_mean"],
                        "norm_entropy_mean": v["policy_breadth_sharpness"]["norm_entropy_mean"],
                        "eff_branching_mean": v["policy_breadth_sharpness"]["eff_branching_mean"],
                        "top1_top2_margin_mean": v["policy_breadth_sharpness"][
                            "top1_top2_margin_mean"
                        ],
                    }
                    for k, v in bench_13b["models"].items()
                },
                "puz1k_wdl_summary": {
                    k: {
                        "brier_wdl_3class": v["wdl_calibration"]["brier_wdl_3class"],
                        "brier_expected_score": v["wdl_calibration"]["brier_expected_score"],
                        "ece": v["wdl_calibration"]["ece"],
                        "mae_expected_score": v["wdl_calibration"]["mae_expected_score"],
                        "spearman_r_wdl": v["wdl_calibration"]["spearman_r_wdl"],
                        "spearman_r_cp_clipped": v["wdl_calibration"]["spearman_r_cp_clipped"],
                        "top1_recall_target": v["policy_breadth_sharpness"]["top1_recall_target"],
                        "top3_recall_target": v["policy_breadth_sharpness"]["top3_recall_target"],
                        "top5_recall_target": v["policy_breadth_sharpness"]["top5_recall_target"],
                        "top16_recall_target": v["policy_breadth_sharpness"]["top16_recall_target"],
                        "top1_recall_sf": v["policy_breadth_sharpness"]["top1_recall_sf"],
                        "top3_recall_sf": v["policy_breadth_sharpness"]["top3_recall_sf"],
                        "top5_recall_sf": v["policy_breadth_sharpness"]["top5_recall_sf"],
                        "entropy_mean": v["policy_breadth_sharpness"]["entropy_mean"],
                        "norm_entropy_mean": v["policy_breadth_sharpness"]["norm_entropy_mean"],
                        "eff_branching_mean": v["policy_breadth_sharpness"]["eff_branching_mean"],
                        "top1_top2_margin_mean": v["policy_breadth_sharpness"][
                            "top1_top2_margin_mean"
                        ],
                    }
                    for k, v in puz1k_13b["models"].items()
                },
            },
        }
    )
    out_sum_path = OUT_DIR / "interp13_summary.json"
    out_sum_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Saved {out_sum_path} — total elapsed {time.perf_counter() - t_global:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
