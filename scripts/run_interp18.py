#!/usr/bin/env python3
"""INTERP #18 Local CPU Runner: Zero-Gradient Platonic Transfer Beyond Puzzles.

Executes Phase 15 Milestone M2 (INTERP #18) on local 2-vCPU CPU (``$0.00`` spend,
``OMP/MKL/OPENBLAS_NUM_THREADS=2``, ``torch.set_num_threads(2)``, genuine FP32):

- **Part 18A — Full-Game ``bench200`` (``N=200``, ``nodes=1``, Stockfish 17.1 ``depth=12``):**
  Tests whether closed-form Orthogonal / Semi-Orthogonal Procrustes maps fitted strictly
  on ``N=500`` disjoint puzzle calibration boards (verified ``0 / 200`` canonical 4-field
  FEN overlap, ``||R^T R - I||_F < 1e-12``, calibration-only entropy thresholds) transfer
  beyond tactical puzzles to full-game chess positions across:
  1. Same-scale ``Dense-58M (L12) -> Loop-50M Base (r4)`` at pre-registered ``ZG-1A``
     strengths ``alpha in {0.2, 0.5, 0.9}``, entropy-gated top-25%, and 3-seed Haar controls.
  2. Cross-scale ``Dense-58M (L12) -> Loop-1M (r4)`` (``62.7x`` smaller) SLERP ``alpha=0.4``
     ungated vs calibration-gated top-20%/top-25% (exact ``ZG-1B`` recipe) vs 3-seed Haar.
  3. Feature-space ``Loop-50M PLN (r4) -> Loop-50M Base (r4)`` at ``alpha in {0.5, 1.0}``.

- **Part 18B — High-Power ``N=64`` Paired Gumbel ``MCTS-64`` & Root-Only Platonic MCTS:**
  Doubles ``INTERP #15-#17`` search power (``N=32 -> N=64`` phase-stratified roots strictly
  nesting Phase 13/14's exact ``32`` roots with ``100%`` exact replay parity) across:
  ``loop50m_base_r8``, ``loop50m_pln_r8``, ``loop50m_pln_r12``, ``dense_58m``,
  ``platonic_root_mcts64_a05``, ``platonic_root_mcts64_a09``,
  ``platonic_root_haar_ctrl_a05``, and ``platonic_root_haar_ctrl_a09``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import (
    IDX_TO_MOVE,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.eval.puzzles import load_puzzles_csv
from chessfm.interp.interp14 import canonical_fen4, select_phase_stratified_indices
from chessfm.interp.interp15 import (
    CachedRawModelBackend,
    PyTorchRawLogitBackend,
    canonical_fen5,
    policy_probs_from_raw_logits,
    select_phase_stratified_superset_indices,
)
from chessfm.interp.interp18 import (
    RootOverrideMCTSBackend,
    blend_platonic_states,
    compute_legal_policy_entropy,
    evaluate_interp18a_nodes1,
    evaluate_interp18b_mcts64_n64,
    select_entropy_gate_mask,
    verify_procrustes_map_integrity,
    verify_zero_fen4_overlap,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    extract_layer_states,
    fit_platos_key,
    fit_random_orthogonal_key,
    forward_from_graft,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase15_interp18"
CACHE_DIR = OUT_DIR / "cache"

BENCH200_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
PUZZLES_CSV = REPO_ROOT / "results" / "phase3_loop1m_scaled" / "deepmind_puzzles.csv"
PUZZLE_OVERLAP_JSON = (
    REPO_ROOT
    / "results"
    / "phase2_step1_kaggle"
    / "step1_results"
    / "chesspos64_puzzle_overlap.json"
)

CKPT_DENSE_58M = REPO_ROOT / "checkpoints" / "prod_scale_50m" / "scale_50m.safetensors"
CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_50M_PLN = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"
CKPT_LOOP_1M = REPO_ROOT / "checkpoints" / "prod_loop_1m" / "loop_1m.safetensors"

PHASE4_BASE_NPZ = (
    REPO_ROOT / "results" / "phase4_interp11_latent_safety" / "cache" / "loop_50m_bench200_r8.npz"
)
PHASE4_PLN8_NPZ = (
    REPO_ROOT
    / "results"
    / "phase4_interp11_latent_safety"
    / "cache"
    / "loop_50m_pln_bench200_r8.npz"
)
PHASE10_SF171_WDL_CACHE = (
    REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"
)
PHASE13_CACHE_DIR = REPO_ROOT / "results" / "phase13_interp16" / "cache"
PHASE13_MCTS_STATE = PHASE13_CACHE_DIR / "mcts_results_state.json"
PHASE14_SF_MOVE_CACHE = (
    REPO_ROOT / "results" / "phase14_interp17" / "cache" / "sf171_move_cploss_cache.json"
)

HAAR_SEEDS: tuple[int, int, int] = (101, 202, 303)
CALIB_N = 500
CP_CLIP = 1000.0

REPO_FALLBACK_SF171_BINS: tuple[Path, ...] = (
    REPO_ROOT
    / "results"
    / "phase5_onnx_parity"
    / "sf171_bin"
    / "extracted"
    / "stockfish"
    / "stockfish-ubuntu-x86-64-avx2",
    REPO_ROOT / "bin" / "stockfish-17.1",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(sanitize_for_json(payload), indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _resolve_sf171_binary(cli_sf_bin: str | None) -> Path:
    if cli_sf_bin and cli_sf_bin.strip():
        return Path(cli_sf_bin.strip())
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin:
        return Path(env_bin)
    for cand in REPO_FALLBACK_SF171_BINS:
        if cand.exists():
            return cand
    which = shutil.which("stockfish")
    if which:
        return Path(which)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _open_sf171(sf_bin: Path, *, threads: int = 2, hash_mb: int = 64) -> chess.engine.SimpleEngine:
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    name = str(eng.id.get("name", ""))
    if "17.1" not in name:
        eng.quit()
        raise RuntimeError(f"Expected Stockfish 17.1, got {name!r}")
    eng.configure({"Threads": int(threads), "Hash": int(hash_mb)})
    return eng


def _gumbel_mcts_config(nodes: int = 64) -> MCTSConfig:
    return MCTSConfig(
        nodes=int(nodes),
        search_mode="auto",
        batch_size=16,
        c_puct_init=1.5,
        gumbel_m=16,
        gumbel_noise=False,
        seed=42,
        use_tt=True,
    )


def _load_bench200() -> tuple[list[dict[str, Any]], list[chess.Board], np.ndarray, np.ndarray]:
    rows = [
        json.loads(line)
        for line in BENCH200_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 bench200 rows, got {len(rows)}")
    boards = [chess.Board(r["fen"]) for r in rows]
    planes = np.stack([encode_fen_mode0(r["fen"]) for r in rows], axis=0).astype(np.float32)
    masks = np.stack([legal_move_mask(b) for b in boards], axis=0).astype(bool)
    return rows, boards, planes, masks


def _load_disjoint_calib_boards(
    bench_fens: Sequence[str],
    *,
    n_calib: int = CALIB_N,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, Any]]:
    all_puzzles = load_puzzles_csv(PUZZLES_CSV)
    ov_raw = json.loads(PUZZLE_OVERLAP_JSON.read_text(encoding="utf-8"))
    overlap_ids = set(ov_raw["overlapping_puzzle_ids"])
    bench_fen4 = {canonical_fen4(f) for f in bench_fens}

    # Use puzzles starting AFTER the seed=2026 1K puzzle eval pool (deterministic disjoint slice)
    disjoint_pool = [p for p in all_puzzles if p.puzzle_id not in overlap_ids]
    rng = np.random.default_rng(2026)
    eval_1k_idx = set(int(i) for i in rng.choice(len(disjoint_pool), size=1000, replace=False))

    calib_fens: list[str] = []
    seen_fen4: set[str] = set()
    for idx, puz in enumerate(disjoint_pool):
        if idx in eval_1k_idx:
            continue
        board = chess.Board(puz.fen)
        if puz.moves:
            try:
                board.push_uci(puz.moves[0])
            except ValueError:
                continue
        f4 = canonical_fen4(board.fen())
        if f4 in bench_fen4 or f4 in seen_fen4:
            continue
        seen_fen4.add(f4)
        calib_fens.append(board.fen())
        if len(calib_fens) >= n_calib:
            break

    if len(calib_fens) < n_calib:
        raise RuntimeError(f"Only found {len(calib_fens)} disjoint calibration boards")

    overlap_report = verify_zero_fen4_overlap(calib_fens, bench_fens, raise_on_overlap=True)
    boards = [chess.Board(f) for f in calib_fens]
    planes = np.stack([encode_fen_mode0(f) for f in calib_fens], axis=0).astype(np.float32)
    masks = np.stack([legal_move_mask(b) for b in boards], axis=0).astype(bool)
    return calib_fens, planes, masks, overlap_report


def _decode_top1_legal_uci(
    policy_logits: np.ndarray,
    boards: Sequence[chess.Board],
    legal_masks: np.ndarray,
) -> list[str]:
    masked = np.where(legal_masks, policy_logits.astype(np.float32), -np.inf)
    top_idx = np.argmax(masked, axis=-1)
    moves: list[str] = []
    for i, b in enumerate(boards):
        canon = IDX_TO_MOVE[int(top_idx[i])]
        moves.append(flip_move_uci(canon) if b.turn == chess.BLACK else canon)
    return moves


def _logits_to_probs(policy_logits: np.ndarray, boards: Sequence[chess.Board]) -> np.ndarray:
    return policy_probs_from_raw_logits(policy_logits, boards)


def _wdl_logits_to_probs(wdl_logits: np.ndarray) -> np.ndarray:
    return F.softmax(torch.from_numpy(np.asarray(wdl_logits, dtype=np.float32)), dim=-1).numpy()


def _forward_native_outputs(
    model: torch.nn.Module,
    planes: np.ndarray,
    *,
    num_loops: int | None = None,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    pol_chunks, wdl_chunks, mlh_chunks = [], [], []
    with torch.inference_mode():
        for start in range(0, planes.shape[0], batch_size):
            x = torch.from_numpy(planes[start : start + batch_size]).float()
            out = model(x, num_loops=num_loops) if num_loops is not None else model(x)
            pol_chunks.append(out["policy_logits"].cpu().numpy().astype(np.float32))
            wdl_chunks.append(out["wdl_logits"].cpu().numpy().astype(np.float32))
            mlh_val = out.get("mlh")
            if mlh_val is None:
                mlh_chunks.append(np.full((x.shape[0],), 20.0, dtype=np.float32))
            else:
                mlh_chunks.append(mlh_val.reshape(-1).cpu().numpy().astype(np.float32))
    return {
        "policy_logits": np.concatenate(pol_chunks, axis=0),
        "wdl_logits": np.concatenate(wdl_chunks, axis=0),
        "mlh": np.concatenate(mlh_chunks, axis=0),
    }


def _score_moves_sf171(
    boards: Sequence[chess.Board],
    root_fens: Sequence[str],
    moves_by_cond: dict[str, list[str]],
    sf_root_map: dict[str, dict[str, Any]],
    sf_move_cache_path: Path,
    sf_bin: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    """Score selected moves across conditions using cached + live Stockfish 17.1 depth=12."""
    after_cache: dict[str, dict[str, Any]] = {}
    if PHASE14_SF_MOVE_CACHE.is_file():
        raw14 = json.loads(PHASE14_SF_MOVE_CACHE.read_text(encoding="utf-8"))
        after_cache.update(raw14.get("after_positions", {}))
    seeded_n = len(after_cache)
    if sf_move_cache_path.is_file():
        raw_cur = json.loads(sf_move_cache_path.read_text(encoding="utf-8"))
        after_cache.update(raw_cur.get("after_positions", {}))

    # Collect missing after-positions
    missing: dict[str, chess.Board] = {}
    for cond_moves in moves_by_cond.values():
        for i, mv_uci in enumerate(cond_moves):
            root_info = sf_root_map[root_fens[i]]
            if mv_uci == root_info["best_move_uci"]:
                continue
            b_after = boards[i].copy(stack=False)
            b_after.push_uci(mv_uci)
            key4 = canonical_fen4(b_after.fen())
            if key4 not in after_cache and key4 not in missing:
                missing[key4] = b_after

    newly_scored = 0
    if missing:
        print(f"[SF 17.1] Scoring {len(missing)} new after-positions at depth=12...", flush=True)
        eng = _open_sf171(sf_bin, threads=2, hash_mb=64)
        try:
            for key4, b_after in missing.items():
                if b_after.is_game_over():
                    if b_after.is_checkmate():
                        cp_after = -10000.0
                        is_mate = True
                        mate_in = 0
                    else:
                        cp_after = 0.0
                        is_mate = False
                        mate_in = None
                else:
                    info = eng.analyse(b_after, chess.engine.Limit(depth=12))
                    sc = info["score"].pov(b_after.turn)
                    is_mate = sc.is_mate()
                    mate_in = sc.mate() if is_mate else None
                    cp_after = float(sc.score(mate_score=10000))
                after_cache[key4] = {
                    "sf_version": "Stockfish 17.1",
                    "depth": 12,
                    "cp_after_stm": cp_after,
                    "is_mate": bool(is_mate),
                    "mate_in": mate_in,
                }
                newly_scored += 1
        finally:
            eng.quit()

    _atomic_write_json(
        sf_move_cache_path,
        {
            "sf_version": "Stockfish 17.1",
            "depth": 12,
            "threads": 2,
            "hash_mb": 64,
            "n_after_positions": len(after_cache),
            "after_positions": after_cache,
        },
    )

    cp_losses: dict[str, np.ndarray] = {}
    sf_top1: dict[str, np.ndarray] = {}
    for cond, cond_moves in moves_by_cond.items():
        cps = np.zeros(len(boards), dtype=np.float64)
        top1 = np.zeros(len(boards), dtype=bool)
        for i, mv_uci in enumerate(cond_moves):
            root_info = sf_root_map[root_fens[i]]
            best_cp = float(np.clip(root_info["cp_stm"], -CP_CLIP, CP_CLIP))
            if mv_uci == root_info["best_move_uci"]:
                cps[i] = 0.0
                top1[i] = True
            else:
                b_after = boards[i].copy(stack=False)
                b_after.push_uci(mv_uci)
                key4 = canonical_fen4(b_after.fen())
                entry = after_cache[key4]
                if entry.get("is_mate"):
                    mate_in_val = entry.get("mate_in")
                    cp_played = (
                        -CP_CLIP if (mate_in_val is not None and int(mate_in_val) > 0) else CP_CLIP
                    )
                else:
                    cp_played = float(np.clip(-float(entry["cp_after_stm"]), -CP_CLIP, CP_CLIP))
                cps[i] = max(0.0, best_cp - cp_played)
                top1[i] = False
        cp_losses[cond] = cps
        sf_top1[cond] = top1

    stats = {
        "seeded_from_phase14": int(seeded_n),
        "newly_scored_live": int(newly_scored),
        "total_cached_after_positions": int(len(after_cache)),
    }
    return cp_losses, sf_top1, stats


def _save_transform(prefix: str, tr: PlatosKeyTransform, out: dict[str, np.ndarray]) -> None:
    out[f"{prefix}_mu_donor"] = tr.mu_donor
    out[f"{prefix}_mu_recipient"] = tr.mu_recipient
    out[f"{prefix}_rotation"] = tr.rotation
    out[f"{prefix}_scale"] = np.asarray([tr.scale], dtype=np.float64)
    out[f"{prefix}_sv"] = tr.singular_values
    out[f"{prefix}_meta"] = np.asarray(
        [tr.fit_r2, tr.fit_cosine, tr.orthogonality_error], dtype=np.float64
    )


def _load_transform(prefix: str, z: Any) -> PlatosKeyTransform:
    meta = z[f"{prefix}_meta"]
    return PlatosKeyTransform(
        mu_donor=z[f"{prefix}_mu_donor"],
        mu_recipient=z[f"{prefix}_mu_recipient"],
        rotation=z[f"{prefix}_rotation"],
        scale=float(z[f"{prefix}_scale"][0]),
        singular_values=z[f"{prefix}_sv"],
        fit_r2=float(meta[0]),
        fit_cosine=float(meta[1]),
        orthogonality_error=float(meta[2]),
    )


def run_stage_18a(sf_bin: Path) -> dict[str, Any]:
    """Run calibration Procrustes fitting + Part 18A full-game bench200 N=200 eval."""
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows, bench_boards, bench_planes, bench_masks = _load_bench200()
    bench_fens = [r["fen"] for r in rows]

    sf_root_raw = json.loads(PHASE10_SF171_WDL_CACHE.read_text(encoding="utf-8"))
    sf_root_map = sf_root_raw["positions"]
    sf_wdl_probs = np.asarray([sf_root_map[f]["wdl_probs"] for f in bench_fens], dtype=np.float64)

    calib_fens, calib_planes, calib_masks, overlap_report = _load_disjoint_calib_boards(
        bench_fens, n_calib=CALIB_N
    )
    print(
        f"[18A] Disjoint calib={len(calib_fens)} boards | bench200 overlap="
        f"{overlap_report['n_overlap_fen4']} (PASS)",
        flush=True,
    )

    maps_npz = CACHE_DIR / "procrustes_maps_and_bench_taps.npz"
    maps_meta_json = CACHE_DIR / "procrustes_meta.json"

    if maps_npz.is_file() and maps_meta_json.is_file():
        print("[18A] Loading cached Procrustes maps and bench200 taps...", flush=True)
        z = np.load(maps_npz)
        maps_meta = json.loads(maps_meta_json.read_text(encoding="utf-8"))
    else:
        print(
            "[18A] Loading 4 models sequentially to extract calib & bench200 states...", flush=True
        )
        arrs: dict[str, np.ndarray] = {}

        # 1. Dense-58M
        taps_dense_path = CACHE_DIR / "taps_dense.npz"
        if taps_dense_path.is_file():
            print("[18A] Loaded cached taps_dense.npz", flush=True)
            td = np.load(taps_dense_path)
            c_dense = td["c_dense_L12"]
            arrs["b_dense_L12"] = td["b_dense_L12"]
            arrs["b_dense_pol"] = td["b_dense_pol"]
            arrs["b_dense_wdl"] = td["b_dense_wdl"]
            arrs["b_dense_mlh"] = td["b_dense_mlh"]
        else:
            t_m = time.perf_counter()
            dense_m = load_chess_transformer_checkpoint(
                CKPT_DENSE_58M, preset="scale_50m", looped=False, device="cpu"
            )
            dense_m.eval()
            c_dense = extract_layer_states(
                dense_m, calib_planes, tap_points=["L12"], batch_size=64
            )["L12"]
            b_dense = extract_layer_states(
                dense_m, bench_planes, tap_points=["L12"], batch_size=64
            )["L12"]
            b_dense_nat = _forward_native_outputs(dense_m, bench_planes, batch_size=64)
            dense_dict = {
                "c_dense_L12": c_dense.astype(np.float32),
                "b_dense_L12": b_dense.astype(np.float32),
                "b_dense_pol": b_dense_nat["policy_logits"],
                "b_dense_wdl": b_dense_nat["wdl_logits"],
                "b_dense_mlh": b_dense_nat["mlh"],
            }
            _atomic_save_npz(taps_dense_path, dense_dict)
            arrs["b_dense_L12"] = dense_dict["b_dense_L12"]
            arrs["b_dense_pol"] = dense_dict["b_dense_pol"]
            arrs["b_dense_wdl"] = dense_dict["b_dense_wdl"]
            arrs["b_dense_mlh"] = dense_dict["b_dense_mlh"]
            print(f"[18A] Extracted & cached dense ({time.perf_counter() - t_m:.1f}s)", flush=True)
            del dense_m
            gc.collect()

        # 2. Loop-50M Base R=8
        taps_base_path = CACHE_DIR / "taps_base.npz"
        if taps_base_path.is_file():
            print("[18A] Loaded cached taps_base.npz", flush=True)
            tb = np.load(taps_base_path)
            c_base = tb["c_base_r4"]
            c_base_pol = tb["c_base_pol"]
            arrs["b_base_r4"] = tb["b_base_r4"]
            arrs["b_base_pol"] = tb["b_base_pol"]
            arrs["b_base_wdl"] = tb["b_base_wdl"]
            arrs["b_base_mlh"] = tb["b_base_mlh"]
        else:
            t_m = time.perf_counter()
            base_m = load_chess_transformer_checkpoint(
                CKPT_LOOP_50M, preset="loop_50m", looped=True, loop_regime="ouro_halt", device="cpu"
            )
            base_m.eval()
            c_base = extract_layer_states(base_m, calib_planes, tap_points=["r4"], batch_size=64)[
                "r4"
            ]
            c_base_nat = _forward_native_outputs(base_m, calib_planes, num_loops=8, batch_size=64)
            b_base = extract_layer_states(base_m, bench_planes, tap_points=["r4"], batch_size=64)[
                "r4"
            ]
            b_base_nat = _forward_native_outputs(base_m, bench_planes, num_loops=8, batch_size=64)
            base_dict = {
                "c_base_r4": c_base.astype(np.float32),
                "c_base_pol": c_base_nat["policy_logits"],
                "b_base_r4": b_base.astype(np.float32),
                "b_base_pol": b_base_nat["policy_logits"],
                "b_base_wdl": b_base_nat["wdl_logits"],
                "b_base_mlh": b_base_nat["mlh"],
            }
            _atomic_save_npz(taps_base_path, base_dict)
            c_base_pol = base_dict["c_base_pol"]
            arrs["b_base_r4"] = base_dict["b_base_r4"]
            arrs["b_base_pol"] = base_dict["b_base_pol"]
            arrs["b_base_wdl"] = base_dict["b_base_wdl"]
            arrs["b_base_mlh"] = base_dict["b_base_mlh"]
            print(f"[18A] Extracted & cached base ({time.perf_counter() - t_m:.1f}s)", flush=True)
            del base_m
            gc.collect()
        _, thr_50m_top25, _ = select_entropy_gate_mask(
            c_base_pol, calib_masks, trigger_fraction=0.25
        )

        # 3. Loop-50M PLN R=8
        taps_pln_path = CACHE_DIR / "taps_pln.npz"
        if taps_pln_path.is_file():
            print("[18A] Loaded cached taps_pln.npz", flush=True)
            tp = np.load(taps_pln_path)
            c_pln = tp["c_pln_r4"]
            arrs["b_pln_r4"] = tp["b_pln_r4"]
            arrs["b_pln_pol"] = tp["b_pln_pol"]
            arrs["b_pln_wdl"] = tp["b_pln_wdl"]
            arrs["b_pln_mlh"] = tp["b_pln_mlh"]
        else:
            t_m = time.perf_counter()
            pln_m = load_chess_transformer_checkpoint(
                CKPT_LOOP_50M_PLN,
                preset="loop_50m",
                looped=True,
                loop_regime="ouro_halt",
                device="cpu",
            )
            pln_m.eval()
            c_pln = extract_layer_states(pln_m, calib_planes, tap_points=["r4"], batch_size=64)[
                "r4"
            ]
            b_pln = extract_layer_states(pln_m, bench_planes, tap_points=["r4"], batch_size=64)[
                "r4"
            ]
            b_pln_nat = _forward_native_outputs(pln_m, bench_planes, num_loops=8, batch_size=64)
            pln_dict = {
                "c_pln_r4": c_pln.astype(np.float32),
                "b_pln_r4": b_pln.astype(np.float32),
                "b_pln_pol": b_pln_nat["policy_logits"],
                "b_pln_wdl": b_pln_nat["wdl_logits"],
                "b_pln_mlh": b_pln_nat["mlh"],
            }
            _atomic_save_npz(taps_pln_path, pln_dict)
            arrs["b_pln_r4"] = pln_dict["b_pln_r4"]
            arrs["b_pln_pol"] = pln_dict["b_pln_pol"]
            arrs["b_pln_wdl"] = pln_dict["b_pln_wdl"]
            arrs["b_pln_mlh"] = pln_dict["b_pln_mlh"]
            print(f"[18A] Extracted & cached pln ({time.perf_counter() - t_m:.1f}s)", flush=True)
            del pln_m
            gc.collect()

        # 4. Loop-1M R=8
        taps_1m_path = CACHE_DIR / "taps_loop1m.npz"
        if taps_1m_path.is_file():
            print("[18A] Loaded cached taps_loop1m.npz", flush=True)
            t1 = np.load(taps_1m_path)
            c_1m = t1["c_1m_r4"]
            c_1m_pol = t1["c_1m_pol"]
            arrs["b_1m_r4"] = t1["b_1m_r4"]
            arrs["b_1m_pol"] = t1["b_1m_pol"]
            arrs["b_1m_wdl"] = t1["b_1m_wdl"]
            arrs["b_1m_mlh"] = t1["b_1m_mlh"]
        else:
            t_m = time.perf_counter()
            l1m = load_chess_transformer_checkpoint(
                CKPT_LOOP_1M, preset="loop_1m", looped=True, loop_regime="ouro_halt", device="cpu"
            )
            l1m.eval()
            c_1m = extract_layer_states(l1m, calib_planes, tap_points=["r4"], batch_size=64)["r4"]
            c_1m_nat = _forward_native_outputs(l1m, calib_planes, num_loops=8, batch_size=64)
            b_1m = extract_layer_states(l1m, bench_planes, tap_points=["r4"], batch_size=64)["r4"]
            b_1m_nat = _forward_native_outputs(l1m, bench_planes, num_loops=8, batch_size=64)
            l1m_dict = {
                "c_1m_r4": c_1m.astype(np.float32),
                "c_1m_pol": c_1m_nat["policy_logits"],
                "b_1m_r4": b_1m.astype(np.float32),
                "b_1m_pol": b_1m_nat["policy_logits"],
                "b_1m_wdl": b_1m_nat["wdl_logits"],
                "b_1m_mlh": b_1m_nat["mlh"],
            }
            _atomic_save_npz(taps_1m_path, l1m_dict)
            c_1m_pol = l1m_dict["c_1m_pol"]
            arrs["b_1m_r4"] = l1m_dict["b_1m_r4"]
            arrs["b_1m_pol"] = l1m_dict["b_1m_pol"]
            arrs["b_1m_wdl"] = l1m_dict["b_1m_wdl"]
            arrs["b_1m_mlh"] = l1m_dict["b_1m_mlh"]
            print(f"[18A] Extracted & cached loop1m ({time.perf_counter() - t_m:.1f}s)", flush=True)
            del l1m
            gc.collect()
        _, thr_1m_top20, _ = select_entropy_gate_mask(c_1m_pol, calib_masks, trigger_fraction=0.20)
        _, thr_1m_top25, _ = select_entropy_gate_mask(c_1m_pol, calib_masks, trigger_fraction=0.25)

        # Fit exact float64 Procrustes maps + 3-seed Haar controls
        tr_d2l50 = fit_platos_key(c_dense, c_base)
        tr_d2l1m = fit_platos_key(c_dense, c_1m)
        tr_p2b = fit_platos_key(c_pln, c_base)

        audits = {
            "dense_to_loop50m": verify_procrustes_map_integrity(
                tr_d2l50, label="dense_L12_to_loop50m_r4"
            ),
            "dense_to_loop1m": verify_procrustes_map_integrity(
                tr_d2l1m, label="dense_L12_to_loop1m_r4"
            ),
            "pln_to_base": verify_procrustes_map_integrity(tr_p2b, label="pln_r4_to_base_r4"),
        }
        _save_transform("d2l50", tr_d2l50, arrs)
        _save_transform("d2l1m", tr_d2l1m, arrs)
        _save_transform("p2b", tr_p2b, arrs)

        for s in HAAR_SEEDS:
            h50 = fit_random_orthogonal_key(c_dense, c_base, seed=s)
            h1m = fit_random_orthogonal_key(c_dense, c_1m, seed=s)
            verify_procrustes_map_integrity(h50, label=f"haar50_s{s}")
            verify_procrustes_map_integrity(h1m, label=f"haar1m_s{s}")
            _save_transform(f"haar50_s{s}", h50, arrs)
            _save_transform(f"haar1m_s{s}", h1m, arrs)

        # FP32 parity against Phase 4 caches (shape (200, 8, 1968), loop index -1 = R=8)
        p4_base = np.load(PHASE4_BASE_NPZ)
        p4_pln = np.load(PHASE4_PLN8_NPZ)
        base_prob_diff = float(
            np.max(
                np.abs(
                    _logits_to_probs(arrs["b_base_pol"][:16], bench_boards[:16])
                    - _logits_to_probs(p4_base["policy_logits"][:16, -1, :], bench_boards[:16])
                )
            )
        )
        pln_prob_diff = float(
            np.max(
                np.abs(
                    _logits_to_probs(arrs["b_pln_pol"][:16], bench_boards[:16])
                    - _logits_to_probs(p4_pln["policy_logits"][:16, -1, :], bench_boards[:16])
                )
            )
        )
        assert base_prob_diff <= 1e-4, f"Base FP32 parity failed: {base_prob_diff}"
        assert pln_prob_diff <= 1e-4, f"PLN FP32 parity failed: {pln_prob_diff}"

        maps_meta = {
            "calib_overlap": overlap_report,
            "procrustes_audits": audits,
            "fit_r2": {
                "dense_to_loop50m": float(tr_d2l50.fit_r2),
                "dense_to_loop1m": float(tr_d2l1m.fit_r2),
                "pln_to_base": float(tr_p2b.fit_r2),
            },
            "calib_entropy_thresholds": {
                "loop50m_top25": float(thr_50m_top25),
                "loop1m_top20": float(thr_1m_top20),
                "loop1m_top25": float(thr_1m_top25),
            },
            "fp32_parity": {
                "base_r8_prob_max_abs_diff": base_prob_diff,
                "pln_r8_prob_max_abs_diff": pln_prob_diff,
                "passed": True,
            },
        }
        _atomic_save_npz(maps_npz, arrs)
        _atomic_write_json(maps_meta_json, maps_meta)
        z = np.load(maps_npz)
        print(
            f"[18A] Procrustes fit OK | R^2: d2l50={tr_d2l50.fit_r2:.4f}, "
            f"d2l1m={tr_d2l1m.fit_r2:.4f}, p2b={tr_p2b.fit_r2:.4f} | "
            f"max ortho <= 1e-12 | FP32 parity <= {max(base_prob_diff, pln_prob_diff):.2e}",
            flush=True,
        )

    tr_d2l50 = _load_transform("d2l50", z)
    tr_d2l1m = _load_transform("d2l1m", z)
    tr_p2b = _load_transform("p2b", z)
    haar50 = {s: _load_transform(f"haar50_s{s}", z) for s in HAAR_SEEDS}
    haar1m = {s: _load_transform(f"haar1m_s{s}", z) for s in HAAR_SEEDS}

    b_dense_L12 = z["b_dense_L12"]
    b_base_r4 = z["b_base_r4"]
    b_pln_r4 = z["b_pln_r4"]
    b_1m_r4 = z["b_1m_r4"]

    # Out-of-sample calibration-fit entropy gate masks on bench200
    mask_50m_top25, _, _ = select_entropy_gate_mask(
        z["b_base_pol"],
        bench_masks,
        threshold=maps_meta["calib_entropy_thresholds"]["loop50m_top25"],
    )
    mask_1m_top20, _, _ = select_entropy_gate_mask(
        z["b_1m_pol"],
        bench_masks,
        threshold=maps_meta["calib_entropy_thresholds"]["loop1m_top20"],
    )
    mask_1m_top25, _, _ = select_entropy_gate_mask(
        z["b_1m_pol"],
        bench_masks,
        threshold=maps_meta["calib_entropy_thresholds"]["loop1m_top25"],
    )

    # Run grafted continuations for Loop-50M Base and Loop-1M
    cond_outputs: dict[str, dict[str, np.ndarray]] = {
        "loop50m_base_r8": {
            "policy_logits": z["b_base_pol"],
            "wdl_logits": z["b_base_wdl"],
            "mlh": z["b_base_mlh"],
        },
        "dense_58m": {
            "policy_logits": z["b_dense_pol"],
            "wdl_logits": z["b_dense_wdl"],
            "mlh": z["b_dense_mlh"],
        },
        "loop50m_pln_r8": {
            "policy_logits": z["b_pln_pol"],
            "wdl_logits": z["b_pln_wdl"],
            "mlh": z["b_pln_mlh"],
        },
        "loop1m_base_r8": {
            "policy_logits": z["b_1m_pol"],
            "wdl_logits": z["b_1m_wdl"],
            "mlh": z["b_1m_mlh"],
        },
    }
    trigger_rates: dict[str, float] = {k: 1.0 for k in cond_outputs}

    graft_dir = CACHE_DIR / "grafts"
    graft_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load_graft(
        key: str,
        model_loader: Any,
        h_state: np.ndarray,
    ) -> dict[str, np.ndarray]:
        gpath = graft_dir / f"{key}.npz"
        if gpath.is_file():
            gz = np.load(gpath)
            return {
                "policy_logits": gz["policy_logits"],
                "wdl_logits": gz["wdl_logits"],
                "mlh": gz["mlh"],
            }
        t_g = time.perf_counter()
        model = model_loader()
        out = forward_from_graft(
            model, bench_planes, h_state, inject_at="r4", total_loops=8, device="cpu", batch_size=64
        )
        res_dict = {
            "policy_logits": out["policy_logits"].cpu().numpy().astype(np.float32),
            "wdl_logits": out["wdl_logits"].cpu().numpy().astype(np.float32),
            "mlh": out["mlh"].reshape(-1).cpu().numpy().astype(np.float32)
            if "mlh" in out
            else np.full((bench_planes.shape[0],), 20.0, dtype=np.float32),
        }
        _atomic_save_npz(gpath, res_dict)
        print(f"  [18A] Graft {key} cached ({time.perf_counter() - t_g:.1f}s)", flush=True)
        return res_dict

    # Loop-50M Base grafts
    print("[18A] Running Loop-50M Base r4 Platonic, PLN->Base & 3-seed Haar grafts...", flush=True)
    base_m_box: list[torch.nn.Module | None] = [None]

    def _get_base_m() -> torch.nn.Module:
        if base_m_box[0] is None:
            m = load_chess_transformer_checkpoint(
                CKPT_LOOP_50M, preset="loop_50m", looped=True, loop_regime="ouro_halt", device="cpu"
            )
            m.eval()
            base_m_box[0] = m
        return base_m_box[0]

    # Exact self-graft sanity check (alpha=0.0)
    h_self, _ = blend_platonic_states(b_base_r4, b_dense_L12, tr_d2l50, alpha=0.0, mode="linear")
    self_out = _run_or_load_graft("self_graft_base_a00", _get_base_m, h_self)
    self_graft_diff = float(np.max(np.abs(self_out["policy_logits"] - z["b_base_pol"])))
    assert self_graft_diff <= 1e-4, f"Self-graft identity failed: {self_graft_diff}"

    for cname, don, tr, alpha, gmask in (
        ("platonic_50m_lin_a02", b_dense_L12, tr_d2l50, 0.2, None),
        ("platonic_50m_lin_a05", b_dense_L12, tr_d2l50, 0.5, None),
        ("platonic_50m_lin_a09", b_dense_L12, tr_d2l50, 0.9, None),
        ("platonic_50m_gated_top25_a05", b_dense_L12, tr_d2l50, 0.5, mask_50m_top25),
        ("platonic_50m_gated_top25_a09", b_dense_L12, tr_d2l50, 0.9, mask_50m_top25),
        ("feat_pln_to_base_a05", b_pln_r4, tr_p2b, 0.5, None),
        ("feat_pln_to_base_a10", b_pln_r4, tr_p2b, 1.0, None),
    ):
        h_bl, st = blend_platonic_states(
            b_base_r4, don, tr, alpha=alpha, mode="linear", gate_mask=gmask
        )
        cond_outputs[cname] = _run_or_load_graft(cname, _get_base_m, h_bl)
        trigger_rates[cname] = st["trigger_rate"]

    haar50_seed_outputs: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for alpha, cname in ((0.5, "haar_50m_ctrl_a05"), (0.9, "haar_50m_ctrl_a09")):
        haar50_seed_outputs[cname] = {}
        for s in HAAR_SEEDS:
            h_bl, _ = blend_platonic_states(
                b_base_r4, b_dense_L12, haar50[s], alpha=alpha, mode="linear"
            )
            haar50_seed_outputs[cname][s] = _run_or_load_graft(f"{cname}__s{s}", _get_base_m, h_bl)
    base_m_box[0] = None
    gc.collect()

    # Loop-1M grafts
    print("[18A] Running Loop-1M r4 Cross-Scale SLERP & 3-seed Haar grafts...", flush=True)
    l1m_box: list[torch.nn.Module | None] = [None]

    def _get_l1m() -> torch.nn.Module:
        if l1m_box[0] is None:
            m = load_chess_transformer_checkpoint(
                CKPT_LOOP_1M, preset="loop_1m", looped=True, loop_regime="ouro_halt", device="cpu"
            )
            m.eval()
            l1m_box[0] = m
        return l1m_box[0]

    for cname, gmask in (
        ("platonic_1m_slerp_a04", None),
        ("platonic_1m_gated_top20_a04", mask_1m_top20),
        ("platonic_1m_gated_top25_a04", mask_1m_top25),
    ):
        h_bl, st = blend_platonic_states(
            b_1m_r4, b_dense_L12, tr_d2l1m, alpha=0.4, mode="slerp", gate_mask=gmask
        )
        cond_outputs[cname] = _run_or_load_graft(cname, _get_l1m, h_bl)
        trigger_rates[cname] = st["trigger_rate"]

    haar1m_seed_outputs: dict[int, dict[str, np.ndarray]] = {}
    for s in HAAR_SEEDS:
        h_bl, _ = blend_platonic_states(b_1m_r4, b_dense_L12, haar1m[s], alpha=0.4, mode="slerp")
        haar1m_seed_outputs[s] = _run_or_load_graft(f"haar_1m_ctrl_a04__s{s}", _get_l1m, h_bl)
    l1m_box[0] = None
    gc.collect()

    # Save root overrides for Part 18B (all 200 bench200 roots for platonic a05/a09 & haar seed 101)
    root_ov_arrays: dict[str, np.ndarray] = {}
    for key_ov, out_dict in (
        ("platonic_a05", cond_outputs["platonic_50m_lin_a05"]),
        ("platonic_a09", cond_outputs["platonic_50m_lin_a09"]),
        ("haar_a05", haar50_seed_outputs["haar_50m_ctrl_a05"][HAAR_SEEDS[0]]),
        ("haar_a09", haar50_seed_outputs["haar_50m_ctrl_a09"][HAAR_SEEDS[0]]),
    ):
        root_ov_arrays[f"{key_ov}_pol_probs"] = _logits_to_probs(
            out_dict["policy_logits"], bench_boards
        )
        root_ov_arrays[f"{key_ov}_wdl_probs"] = _wdl_logits_to_probs(out_dict["wdl_logits"])
        root_ov_arrays[f"{key_ov}_mlh"] = out_dict["mlh"]
    _atomic_save_npz(CACHE_DIR / "part18b_root_overrides.npz", root_ov_arrays)

    # Decode moves for all single conditions + individual Haar seeds
    moves_by_key: dict[str, list[str]] = {}
    for cname, od in cond_outputs.items():
        moves_by_key[cname] = _decode_top1_legal_uci(od["policy_logits"], bench_boards, bench_masks)
    for cname, smap in haar50_seed_outputs.items():
        for s, od in smap.items():
            moves_by_key[f"{cname}__s{s}"] = _decode_top1_legal_uci(
                od["policy_logits"], bench_boards, bench_masks
            )
    for s, od in haar1m_seed_outputs.items():
        moves_by_key[f"haar_1m_ctrl_a04__s{s}"] = _decode_top1_legal_uci(
            od["policy_logits"], bench_boards, bench_masks
        )

    sf_move_cache_path = CACHE_DIR / "sf171_move_cploss_cache.json"
    cp_all, top1_all, sf_stats = _score_moves_sf171(
        bench_boards, bench_fens, moves_by_key, sf_root_map, sf_move_cache_path, sf_bin
    )

    # Aggregate 3-seed Haar controls cleanly (mean across 3 seeds per position for paired tests)
    cond_cp: dict[str, np.ndarray] = {}
    cond_top1: dict[str, np.ndarray] = {}
    cond_wdl: dict[str, np.ndarray] = {}
    cond_ent: dict[str, np.ndarray] = {}
    haar_per_seed_summary: dict[str, Any] = {}

    for cname, od in cond_outputs.items():
        cond_cp[cname] = cp_all[cname]
        cond_top1[cname] = top1_all[cname]
        cond_wdl[cname] = _wdl_logits_to_probs(od["wdl_logits"])
        cond_ent[cname] = compute_legal_policy_entropy(od["policy_logits"], bench_masks)

    for cname, smap in (
        ("haar_50m_ctrl_a05", haar50_seed_outputs["haar_50m_ctrl_a05"]),
        ("haar_50m_ctrl_a09", haar50_seed_outputs["haar_50m_ctrl_a09"]),
        ("haar_1m_ctrl_a04", haar1m_seed_outputs),
    ):
        seed_cps = [cp_all[f"{cname}__s{s}"] for s in HAAR_SEEDS]
        seed_top1 = [top1_all[f"{cname}__s{s}"].astype(np.float64) for s in HAAR_SEEDS]
        seed_wdls = [_wdl_logits_to_probs(smap[s]["wdl_logits"]) for s in HAAR_SEEDS]
        seed_ents = [
            compute_legal_policy_entropy(smap[s]["policy_logits"], bench_masks) for s in HAAR_SEEDS
        ]
        cond_cp[cname] = np.mean(seed_cps, axis=0)
        cond_top1[cname] = np.mean(seed_top1, axis=0) >= 0.5
        cond_wdl[cname] = np.mean(seed_wdls, axis=0)
        cond_ent[cname] = np.mean(seed_ents, axis=0)
        trigger_rates[cname] = 1.0
        haar_per_seed_summary[cname] = {
            f"seed_{s}": {
                "mean_cp_loss": float(np.mean(cp_all[f"{cname}__s{s}"])),
                "sf_top1_rate": float(np.mean(top1_all[f"{cname}__s{s}"])),
            }
            for s in HAAR_SEEDS
        }

    eval18a = evaluate_interp18a_nodes1(
        condition_cp_losses=cond_cp,
        condition_sf_top1=cond_top1,
        condition_wdl_probs=cond_wdl,
        sf_wdl_probs=sf_wdl_probs,
        condition_entropies=cond_ent,
        condition_trigger_rates=trigger_rates,
        n_bootstrap=2000,
        n_permutations=10000,
        seed=2026,
    )

    payload_18a = {
        "experiment": "INTERP #18A — Full-Game bench200 (N=200, nodes=1) Zero-Gradient Platonic Transfer",
        "stockfish_oracle": {"sf_version": "Stockfish 17.1", "depth": 12, "cache_stats": sf_stats},
        "calibration_and_verification": {
            **maps_meta,
            "self_graft_identity_max_logit_diff": self_graft_diff,
            "self_graft_passed": True,
        },
        "haar_per_seed_summary": haar_per_seed_summary,
        "results": eval18a,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(OUT_DIR / "interp18a_bench200_platonic_nodes1.json", payload_18a)
    print(f"[18A] COMPLETE in {payload_18a['wall_time_sec']}s!", flush=True)
    for cname in eval18a["condition_order"]:
        c = eval18a["conditions"][cname]
        mv = c["move_metrics"]
        cal = c["wdl_calibration"]
        print(
            f"  {cname:30s} | CP={mv['mean_cp_loss']:6.2f} | "
            f"blund={mv['n_blunders_100cp']:2d} | top1={100 * mv['sf_top1_match_rate']:5.1f}% | "
            f"brier={cal['wdl_brier_3class']:.4f} | trig={100 * c['trigger_rate']:5.1f}%",
            flush=True,
        )
    return payload_18a


def run_stage_18b(sf_bin: Path) -> dict[str, Any]:
    """Run Part 18B High-Power N=64 Paired Gumbel MCTS-64 & Root-Only Platonic MCTS."""
    t0 = time.perf_counter()
    rows, bench_boards, _, _ = _load_bench200()
    bench_fens = [r["fen"] for r in rows]
    phases = [str(r["phase"]) for r in rows]

    idx32 = select_phase_stratified_indices(phases, 32, seed=2026)
    idx64 = select_phase_stratified_superset_indices(phases, idx32, 64, seed=2026)
    idx32_set = set(int(i) for i in idx32)
    assert idx32_set.issubset(set(int(i) for i in idx64)), "Strict N=32 subset failed!"
    nested_mask = np.asarray([int(i) in idx32_set for i in idx64], dtype=bool)
    roots64_boards = [bench_boards[int(i)] for i in idx64]
    roots64_fens = [bench_fens[int(i)] for i in idx64]

    state_path = CACHE_DIR / "mcts64_n64_state.json"
    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {"models": {}, "telemetry": {}}
    )
    cfg = _gumbel_mcts_config(64)

    def _run_mcts_model(
        mname: str,
        backend: Any,
        *,
        preseed_npz: Path | None = None,
        save_npz: Path | None = None,
    ) -> None:
        if isinstance(backend, CachedRawModelBackend):
            if save_npz is not None and save_npz.is_file():
                backend.load_npz(save_npz)
            elif preseed_npz is not None and preseed_npz.is_file():
                backend.load_npz(preseed_npz)
        if mname in state["models"] and len(state["models"][mname]) == 64:
            print(f"[18B] Skipping completed model {mname} (64/64 cached)", flush=True)
            return
        t_m = time.perf_counter()
        existing: dict[str, dict[str, Any]] = {
            str(r["bench200_idx"]): r for r in state["models"].get(mname, [])
        }
        records: list[dict[str, Any]] = []
        for pos_i, (b_idx, board) in enumerate(zip(idx64, roots64_boards, strict=True)):
            key_i = str(int(b_idx))
            if key_i in existing:
                records.append(existing[key_i])
                continue
            res = BatchedMCTSEngine(backend, cfg).search(board)
            records.append(
                {
                    "bench200_idx": int(b_idx),
                    "fen": board.fen(),
                    "selected_move": res.best_move.uci(),
                    "root_wdl": [float(x) for x in res.wdl],
                }
            )
            if (pos_i + 1) % 8 == 0 or (pos_i + 1) == 64:
                state["models"][mname] = records
                if save_npz is not None and isinstance(backend, CachedRawModelBackend):
                    backend.save_npz(save_npz)
                _atomic_write_json(state_path, state)
                print(
                    f"  [18B] {mname}: {pos_i + 1}/64 ({time.perf_counter() - t_m:.1f}s)",
                    flush=True,
                )
        state["models"][mname] = records
        if hasattr(backend, "telemetry"):
            state["telemetry"][mname] = backend.telemetry()
        elif isinstance(backend, CachedRawModelBackend):
            state["telemetry"][mname] = backend.stats()
        if save_npz is not None and isinstance(backend, CachedRawModelBackend):
            backend.save_npz(save_npz)
        _atomic_write_json(state_path, state)

    # 1. Loop-50M Base R=8 (reusing Phase 13 cache + saving expanded 64-root cache for RootOverride!)
    base_cache_npz = CACHE_DIR / "raw_cache_base_r8_n64.npz"
    base_m = load_chess_transformer_checkpoint(
        CKPT_LOOP_50M, preset="loop_50m", looped=True, loop_regime="ouro_halt", device="cpu"
    )
    base_m.eval()
    base_backend = CachedRawModelBackend(
        PyTorchRawLogitBackend(base_m, device="cpu", num_loops=8, amp_dtype="none")
    )
    _run_mcts_model(
        "loop50m_base_r8",
        base_backend,
        preseed_npz=PHASE13_CACHE_DIR / "raw_cache_base_r8.npz",
        save_npz=base_cache_npz,
    )

    # 2. All 4 Root-Only Override models (reusing base_backend cache!)
    ov_npz = np.load(CACHE_DIR / "part18b_root_overrides.npz")
    for mname, prefix in (
        ("platonic_root_mcts64_a05", "platonic_a05"),
        ("platonic_root_mcts64_a09", "platonic_a09"),
        ("platonic_root_haar_ctrl_a05", "haar_a05"),
        ("platonic_root_haar_ctrl_a09", "haar_a09"),
    ):
        root_overrides = {
            canonical_fen5(bench_fens[int(b_idx)]): (
                ov_npz[f"{prefix}_pol_probs"][int(b_idx)],
                ov_npz[f"{prefix}_wdl_probs"][int(b_idx)],
                float(ov_npz[f"{prefix}_mlh"][int(b_idx)]),
            )
            for b_idx in idx64
        }
        wrapped = RootOverrideMCTSBackend(base_backend, root_overrides)
        _run_mcts_model(mname, wrapped)
    base_backend.save_npz(base_cache_npz)
    del base_m, base_backend
    gc.collect()

    # 3. Loop-50M PLN R=8 & R=12
    pln_m = load_chess_transformer_checkpoint(
        CKPT_LOOP_50M_PLN, preset="loop_50m", looped=True, loop_regime="ouro_halt", device="cpu"
    )
    pln_m.eval()
    for mname, r_loops, p13_name in (
        ("loop50m_pln_r8", 8, "raw_cache_pln_r8.npz"),
        ("loop50m_pln_r12", 12, "raw_cache_pln_r12.npz"),
    ):
        pln_backend = CachedRawModelBackend(
            PyTorchRawLogitBackend(pln_m, device="cpu", num_loops=r_loops, amp_dtype="none")
        )
        _run_mcts_model(
            mname,
            pln_backend,
            preseed_npz=PHASE13_CACHE_DIR / p13_name,
            save_npz=CACHE_DIR / f"raw_cache_{mname}_n64.npz",
        )
    del pln_m
    gc.collect()

    # 4. Dense-58M
    dense_m = load_chess_transformer_checkpoint(
        CKPT_DENSE_58M, preset="scale_50m", looped=False, device="cpu"
    )
    dense_m.eval()
    dense_backend = CachedRawModelBackend(
        PyTorchRawLogitBackend(dense_m, device="cpu", num_loops=None, amp_dtype="none")
    )
    _run_mcts_model(
        "dense_58m",
        dense_backend,
        save_npz=CACHE_DIR / "raw_cache_dense_58m_n64.npz",
    )
    del dense_m, dense_backend
    gc.collect()

    # Verify 100% Phase 13 replay parity on nested N=32 roots
    p13_state = json.loads(PHASE13_MCTS_STATE.read_text(encoding="utf-8"))
    p13_decomp = p13_state["mcts64_decomp"]
    parity_checks: dict[str, Any] = {}
    for mname, p13_key in (
        ("loop50m_base_r8", "base_r8"),
        ("loop50m_pln_r8", "pln_r8"),
        ("loop50m_pln_r12", "pln_r12"),
    ):
        ref_map = {int(bi): str(rec["best_move_uci"]) for bi, rec in p13_decomp[p13_key].items()}
        cur_map = {int(r["bench200_idx"]): str(r["selected_move"]) for r in state["models"][mname]}
        matches = sum(1 for bi, mv in ref_map.items() if cur_map.get(bi) == mv)
        parity_checks[mname] = {
            "n_checked": len(ref_map),
            "n_exact_match": matches,
            "passed": len(ref_map) == 32 and matches == 32,
        }
        assert len(ref_map) == 32 and matches == 32, (
            f"Phase 13 replay parity failed for {mname}: {matches}/{len(ref_map)}"
        )

    # Score all 8 models' selected moves on N=64 with verified Stockfish 17.1 depth=12
    sf_root_map = json.loads(PHASE10_SF171_WDL_CACHE.read_text(encoding="utf-8"))["positions"]
    moves_by_model = {
        mname: [str(r["selected_move"]) for r in state["models"][mname]]
        for mname in state["models"]
    }
    cp_map, top1_map, sf_stats = _score_moves_sf171(
        roots64_boards,
        roots64_fens,
        moves_by_model,
        sf_root_map,
        CACHE_DIR / "sf171_move_cploss_cache.json",
        sf_bin,
    )

    scored_records: dict[str, list[dict[str, Any]]] = {}
    for mname in state["models"]:
        scored_records[mname] = [
            {
                **r,
                "cp_loss": float(cp_map[mname][i]),
                "sf_best_match": bool(top1_map[mname][i]),
            }
            for i, r in enumerate(state["models"][mname])
        ]

    eval18b = evaluate_interp18b_mcts64_n64(
        model_records=scored_records,
        nested_n32_mask=nested_mask,
        n_bootstrap=2000,
        n_permutations=10000,
        seed=2026,
    )

    payload_18b = {
        "experiment": "INTERP #18B — High-Power N=64 Paired Gumbel MCTS-64 & Root-Only Platonic MCTS",
        "bench200_indices_n64": [int(i) for i in idx64],
        "nested_n32_indices": [int(i) for i in idx32],
        "strict_subset_passed": True,
        "phase13_replay_parity": parity_checks,
        "stockfish_oracle": {"sf_version": "Stockfish 17.1", "depth": 12, "cache_stats": sf_stats},
        "backend_telemetry": state["telemetry"],
        "results": eval18b,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(OUT_DIR / "interp18b_mcts64_n64_and_platonic_root.json", payload_18b)
    print(f"[18B] COMPLETE in {payload_18b['wall_time_sec']}s!", flush=True)
    for mname in eval18b["ranked_by_mean_cp_loss"]:
        m = eval18b["full_n64"]["models"][mname]
        print(
            f"  {mname:30s} | N=64 CP={m['mean_cp_loss']:6.2f} | "
            f"blund={m['n_blunders_100cp']:2d} | top1={100 * m['sf_top1_match_rate']:5.1f}% | "
            f"gap_closed={m.get('gap_closed_pct_to_dense58m')}",
            flush=True,
        )
    return payload_18b


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #18 local CPU experiment.")
    parser.add_argument("--stage", choices=("all", "18a", "18b"), default="all")
    parser.add_argument("--sf-bin", default=None)
    args = parser.parse_args()

    torch.set_num_threads(2)
    sf_bin = _resolve_sf171_binary(args.sf_bin)
    t_start = time.perf_counter()

    res_18a = None
    res_18b = None
    if args.stage in ("all", "18a"):
        res_18a = run_stage_18a(sf_bin)
    elif (OUT_DIR / "interp18a_bench200_platonic_nodes1.json").is_file():
        res_18a = json.loads(
            (OUT_DIR / "interp18a_bench200_platonic_nodes1.json").read_text(encoding="utf-8")
        )

    if args.stage in ("all", "18b"):
        res_18b = run_stage_18b(sf_bin)
    elif (OUT_DIR / "interp18b_mcts64_n64_and_platonic_root.json").is_file():
        res_18b = json.loads(
            (OUT_DIR / "interp18b_mcts64_n64_and_platonic_root.json").read_text(encoding="utf-8")
        )

    if res_18a is not None and res_18b is not None:
        summary = {
            "experiment": "INTERP #18 — Zero-Gradient Platonic Transfer Beyond Puzzles & High-Power N=64 MCTS-64",
            "compute_cost_usd": 0.0,
            "stockfish_version": "Stockfish 17.1",
            "stockfish_depth": 12,
            "total_wall_time_sec": round(time.perf_counter() - t_start, 2),
            "verification": {
                "calib_overlap_n": res_18a["calibration_and_verification"]["calib_overlap"][
                    "n_overlap_fen4"
                ],
                "procrustes_audits": res_18a["calibration_and_verification"]["procrustes_audits"],
                "fp32_parity": res_18a["calibration_and_verification"]["fp32_parity"],
                "self_graft_identity_max_logit_diff": res_18a["calibration_and_verification"][
                    "self_graft_identity_max_logit_diff"
                ],
                "phase13_mcts64_replay_parity": res_18b["phase13_replay_parity"],
            },
            "part18a_highlights": res_18a["results"],
            "part18b_highlights": res_18b["results"],
            "artifacts": {
                "interp18a": "results/phase15_interp18/interp18a_bench200_platonic_nodes1.json",
                "interp18b": "results/phase15_interp18/interp18b_mcts64_n64_and_platonic_root.json",
                "summary": "results/phase15_interp18/interp18_summary.json",
            },
        }
        _atomic_write_json(OUT_DIR / "interp18_summary.json", summary)
        print("[INTERP #18] Summary written cleanly!", flush=True)


if __name__ == "__main__":
    main()
