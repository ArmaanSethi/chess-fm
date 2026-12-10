#!/usr/bin/env python3
"""INTERP #21 Local CPU Runner: Direct Move-Level Circuit-Breaker PGN Micro-Audit.

Closes NeurIPS Area Chair Gap ``G4`` at ``$0.00`` local CPU compute by directly
micro-auditing the Phase 5 Strict-FIDE Circuit-Breaker H2H PGNs:
  - ``M1_CB64_vs_Rand64`` (``Arm C CB->MCTS-64`` vs ``Arm D Rand->MCTS-64``)
  - ``M2_CB16_vs_Rand16`` (``Arm A CB->MCTS-16`` vs ``Arm B Rand->MCTS-16``)
  - ``M3_CB64_vs_Always16`` (``Arm C CB->MCTS-64`` vs ``Always-MCTS-16``)

Runs exact FP32 ``LoopChess-1M`` (``928K``, ``R=8``) inference and Stockfish 17.1
``depth=10`` (plus ``depth=12`` spot audit and ``MCTS-4`` counterfactuals) on the
pre-registered first ``K`` canonical openings (default ``K=60`` = ``360`` complete
games across all 3 pools, ``100%`` of moves per game, zero cherry-picking) and
writes sanitized JSON reports to ``results/phase17_interp21/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np

from chessfm.interp.interp20 import CP_CLIP, canonical_fen4, verify_no_forbidden_paths
from chessfm.interp.interp21 import (
    PHASE5_MATCH_SPECS,
    TAU_30_PREREG,
    CounterfactualMCTSRow,
    DepthSensitivityRow,
    Loop1MInferenceRow,
    MatchId,
    build_ply_micro_records,
    collect_unique_pre_move_fens,
    collect_unique_sf_fens,
    parse_phase5_cb_pgn_file,
    run_interp21_microaudit,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_LOOP_1M = REPO_ROOT / "checkpoints" / "prod_loop_1m" / "loop_1m.safetensors"
OUT_DIR = REPO_ROOT / "results" / "phase17_interp21"
CACHE_DIR = OUT_DIR / "cache"

SF171_CANDIDATES: tuple[Path, ...] = (
    Path("/tmp/stockfish_17_1/stockfish/stockfish-ubuntu-x86-64-avx2"),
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
    for cand in SF171_CANDIDATES:
        if cand.exists():
            return cand
    found = shutil.which("stockfish")
    if found:
        return Path(found)
    raise FileNotFoundError("Stockfish 17.1 binary not found.")


def _loop1m_worker(
    args: tuple[str, int, list[tuple[str, str]]],
) -> dict[str, list[Any]]:
    """Worker computing exact FP32 LoopChess-1M R=8 (wdl_swing, entropy_r8, m_raw, post_raw)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    from chessfm.chess_transformer.board_encoding import encode_fen_mode0
    from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci
    from chessfm.engine.uci import load_chess_transformer_checkpoint

    ckpt_path, batch_size, items = args
    torch.set_num_threads(1)
    model = load_chess_transformer_checkpoint(ckpt_path, device="cpu", preset="loop_1m")
    model.eval()

    out: dict[str, list[Any]] = {}
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            full_fens = [full_f for _, full_f in chunk]
            boards = [chess.Board(full_f) for full_f in full_fens]
            x = torch.from_numpy(
                np.stack([encode_fen_mode0(full_f) for full_f in full_fens], axis=0)
            ).float()

            e = model.forward_prelude(x)
            h = model.forward_core_step(e, e, loop_idx=0, total_loops=8)
            out1 = model.forward_coda(h)
            for li in range(1, 8):
                h = model.forward_core_step(h, e, loop_idx=li, total_loops=8)
            out8 = model.forward_coda(h)

            w1 = torch.softmax(out1["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
            w8 = torch.softmax(out8["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
            ev1 = w1[:, 0] + 0.5 * w1[:, 1]
            ev8 = w8[:, 0] + 0.5 * w8[:, 1]
            swings = np.abs(ev8 - ev1)
            pol8 = out8["policy_logits"].float().numpy().astype(np.float64)

            for bi, ((fen4, _), bd) in enumerate(zip(chunk, boards, strict=True)):
                is_b = bd.turn == chess.BLACK
                legal_moves = list(bd.legal_moves)
                logits_list: list[float] = []
                best_logit = -1e30
                best_move: chess.Move | None = None
                for mv in legal_moves:
                    u = mv.uci()
                    key = flip_move_uci(u) if is_b else u
                    idx = MOVE_TO_IDX.get(key, -1)
                    val = float(pol8[bi, idx]) if idx >= 0 else -1e9
                    logits_list.append(val)
                    if val > best_logit:
                        best_logit = val
                        best_move = mv
                assert best_move is not None
                l_arr = np.asarray(logits_list, dtype=np.float64)
                l_shift = l_arr - np.max(l_arr)
                exp_l = np.exp(l_shift)
                probs = exp_l / np.maximum(np.sum(exp_l), 1e-300)
                log_p = l_shift - np.log(np.maximum(np.sum(exp_l), 1e-300))
                ent = float(max(0.0, -np.sum(np.where(probs > 1e-30, probs * log_p, 0.0))))

                bd.push(best_move)
                post_f4 = canonical_fen4(bd.fen())
                term_eval: float | None = None
                if bd.is_checkmate():
                    term_eval = -CP_CLIP if bd.turn == chess.WHITE else CP_CLIP
                elif bd.is_stalemate() or bd.is_insufficient_material():
                    term_eval = 0.0

                out[fen4] = [
                    float(swings[bi]),
                    ent,
                    best_move.uci(),
                    post_f4,
                    term_eval,
                ]
    return out


def _evaluate_loop1m_fens(
    unique_pre_fens: dict[str, str],
    cache_path: Path,
    *,
    ckpt_path: Path,
    workers: int,
    batch_size: int = 128,
    checkpoint_batch: int = 4096,
) -> dict[str, Loop1MInferenceRow]:
    raw_cache: dict[str, list[Any]] = {}
    if cache_path.exists():
        raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = [(k, v) for k, v in unique_pre_fens.items() if k not in raw_cache]
    print(
        f"[INTERP #21] LoopChess-1M pre-move FEN4s: {len(unique_pre_fens)} "
        f"(cached={len(unique_pre_fens) - len(missing)}, to_eval={len(missing)})",
        flush=True,
    )
    if missing:
        t0 = time.perf_counter()
        done = 0
        for start in range(0, len(missing), checkpoint_batch):
            batch = missing[start : start + checkpoint_batch]
            if workers <= 1 or len(batch) < 128:
                res = _loop1m_worker((str(ckpt_path), batch_size, batch))
                raw_cache.update(res)
            else:
                n_chunks = workers
                chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
                tasks = [
                    (str(ckpt_path), batch_size, batch[i : i + chunk_size])
                    for i in range(0, len(batch), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for res in ex.map(_loop1m_worker, tasks):
                        raw_cache.update(res)
            done += len(batch)
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (len(missing) - done) / max(rate, 1e-6)
            _atomic_write_json(cache_path, raw_cache)
            print(
                f"[INTERP #21] Loop1M {done}/{len(missing)} "
                f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {
        fen4: Loop1MInferenceRow(
            wdl_swing=float(vals[0]),
            entropy_r8=float(vals[1]),
            m_raw_uci=str(vals[2]),
            post_raw_fen4=str(vals[3]),
            post_raw_terminal_eval_white=(float(vals[4]) if vals[4] is not None else None),
        )
        for fen4, vals in raw_cache.items()
        if fen4 in unique_pre_fens
    }


def _sf_eval_chunk(args: tuple[str, int, int, list[tuple[str, str]]]) -> dict[str, float]:
    """Worker evaluating ``(fen4, full_fen)`` positions with Stockfish 17.1."""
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


def _evaluate_sf_fens(
    unique_fens: dict[str, str],
    cache_path: Path,
    *,
    sf_bin: Path,
    depth: int,
    workers: int,
    hash_mb: int,
    tag: str,
    checkpoint_batch: int = 4000,
) -> dict[str, float]:
    eval_map: dict[str, float] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        eval_map = {str(k): float(v) for k, v in raw.items()}

    missing = [(k, v) for k, v in unique_fens.items() if k not in eval_map]
    print(
        f"[INTERP #21] SF17.1 d={depth} ({tag}): {len(unique_fens)} FEN4s "
        f"(cached={len(unique_fens) - len(missing)}, to_eval={len(missing)})",
        flush=True,
    )
    if not missing:
        return eval_map

    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(missing), checkpoint_batch):
        batch = missing[start : start + checkpoint_batch]
        if workers <= 1 or len(batch) < 32:
            res = _sf_eval_chunk((str(sf_bin), depth, hash_mb, batch))
            eval_map.update(res)
        else:
            n_chunks = max(workers * 4, 8)
            chunk_size = max(1, (len(batch) + n_chunks - 1) // n_chunks)
            tasks = [
                (str(sf_bin), depth, hash_mb, batch[i : i + chunk_size])
                for i in range(0, len(batch), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_sf_eval_chunk, tasks):
                    eval_map.update(res)
        done += len(batch)
        elapsed = time.perf_counter() - t0
        rate = done / max(elapsed, 1e-6)
        eta = (len(missing) - done) / max(rate, 1e-6)
        _atomic_write_json(cache_path, eval_map)
        print(
            f"[INTERP #21] SF17.1 d={depth} ({tag}) {done}/{len(missing)} "
            f"({rate:.1f} pos/s, elapsed={elapsed:.1f}s, eta={eta:.1f}s)",
            flush=True,
        )
    return eval_map


def _mcts4_worker(args: tuple[str, int, list[tuple[str, str]]]) -> dict[str, list[Any]]:
    """Worker running deterministic LoopChess-1M MCTS-4 counterfactuals."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch

    from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig, PyTorchInferenceBackend
    from chessfm.engine.uci import load_chess_transformer_checkpoint

    ckpt_path, seed, items = args
    torch.set_num_threads(1)
    model = load_chess_transformer_checkpoint(ckpt_path, device="cpu", preset="loop_1m")
    model.eval()
    backend = PyTorchInferenceBackend(model, device="cpu", num_loops=8)
    mcts_cfg = MCTSConfig(nodes=4, batch_size=4, gumbel_noise=False, seed=seed)
    engine = BatchedMCTSEngine(backend, mcts_cfg)

    out: dict[str, list[Any]] = {}
    for fen4, full_fen in items:
        bd = chess.Board(full_fen)
        engine.tt.clear()
        res = engine.search(bd)
        mv = res.best_move
        bd.push(mv)
        post_f4 = canonical_fen4(bd.fen())
        term_eval: float | None = None
        if bd.is_checkmate():
            term_eval = -CP_CLIP if bd.turn == chess.WHITE else CP_CLIP
        elif bd.is_stalemate() or bd.is_insufficient_material():
            term_eval = 0.0
        out[fen4] = [mv.uci(), post_f4, term_eval]
    return out


def _run_mcts4_counterfactual_audit(
    records: list[Any],
    eval_d10: dict[str, float],
    *,
    ckpt_path: Path,
    sf_bin: Path,
    sf_d10_cache: Path,
    mcts4_cache: Path,
    workers: int,
    hash_mb: int,
    n_blunders: int = 300,
    n_nonblunders: int = 300,
    blunder_thr_cp: float = 150.0,
    seed: int = 42,
) -> list[CounterfactualMCTSRow]:
    """Run direct MCTS-4 counterfactuals on sampled live blunders + non-blunders."""
    # Deduplicate contested records by pre_fen4 in deterministic order
    seen: set[str] = set()
    bl_pool = []
    nb_pool = []
    for r in records:
        if not r.is_contested or r.pre_fen4 in seen:
            continue
        seen.add(r.pre_fen4)
        if r.cp_loss_raw >= blunder_thr_cp:
            bl_pool.append(r)
        else:
            nb_pool.append(r)

    rng = np.random.default_rng(seed)
    k_bl = min(int(n_blunders), len(bl_pool))
    k_nb = min(int(n_nonblunders), len(nb_pool))
    bl_idx = sorted(rng.choice(len(bl_pool), size=k_bl, replace=False).tolist()) if k_bl > 0 else []
    nb_idx = sorted(rng.choice(len(nb_pool), size=k_nb, replace=False).tolist()) if k_nb > 0 else []
    selected = [bl_pool[i] for i in bl_idx] + [nb_pool[i] for i in nb_idx]

    raw_cache: dict[str, list[Any]] = {}
    if mcts4_cache.exists():
        raw_cache = json.loads(mcts4_cache.read_text(encoding="utf-8"))

    missing = [(r.pre_fen4, f"{r.pre_fen4} 0 1") for r in selected if r.pre_fen4 not in raw_cache]
    print(
        f"[INTERP #21] MCTS-4 counterfactuals: {len(selected)} positions "
        f"(blunders={k_bl}, nonblunders={k_nb}, to_run={len(missing)})",
        flush=True,
    )
    if missing:
        t0 = time.perf_counter()
        if workers <= 1 or len(missing) < 16:
            raw_cache.update(_mcts4_worker((str(ckpt_path), seed, missing)))
        else:
            chunk_size = max(1, (len(missing) + workers - 1) // workers)
            tasks = [
                (str(ckpt_path), seed, missing[i : i + chunk_size])
                for i in range(0, len(missing), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(_mcts4_worker, tasks):
                    raw_cache.update(res)
        _atomic_write_json(mcts4_cache, raw_cache)
        dt = time.perf_counter() - t0
        print(
            f"[INTERP #21] MCTS-4 finished {len(missing)} pos in {dt:.1f}s "
            f"({len(missing) / max(dt, 1e-6):.1f} pos/s)",
            flush=True,
        )

    # Evaluate any new post-MCTS-4 non-terminal FEN4s with SF 17.1 d=10
    extra_sf: dict[str, str] = {}
    for r in selected:
        _, post_f4, term = raw_cache[r.pre_fen4]
        if term is None and post_f4 not in eval_d10:
            extra_sf[post_f4] = f"{post_f4} 0 1"
    if extra_sf:
        eval_d10.update(
            _evaluate_sf_fens(
                extra_sf,
                sf_d10_cache,
                sf_bin=sf_bin,
                depth=10,
                workers=workers,
                hash_mb=hash_mb,
                tag="mcts4_post",
            )
        )

    rows: list[CounterfactualMCTSRow] = []
    for r in selected:
        m_uci, post_f4, term = raw_cache[r.pre_fen4]
        sign = 1.0 if r.mover_color == "white" else -1.0
        post_w = float(term) if term is not None else float(eval_d10[post_f4])
        cp_mcts = float(max(0.0, r.eval_pre_stm - sign * post_w))
        rows.append(
            CounterfactualMCTSRow(
                pre_fen4=r.pre_fen4,
                cb_triggered=r.cb_triggered,
                eval_pre_stm=r.eval_pre_stm,
                cp_loss_raw=r.cp_loss_raw,
                cp_loss_mcts=cp_mcts,
                m_raw_uci=r.m_raw_uci,
                m_mcts_uci=str(m_uci),
            )
        )
    return rows


def _run_depth12_spot_audit(
    records: list[Any],
    loop1m_map: dict[str, Loop1MInferenceRow],
    *,
    sf_bin: Path,
    d12_cache: Path,
    workers: int,
    hash_mb: int,
    n_blunders: int = 100,
    n_nonblunders: int = 100,
    blunder_thr_cp: float = 150.0,
    seed: int = 42,
) -> list[DepthSensitivityRow]:
    """Run Stockfish 17.1 d=12 spot audit on N=200 sampled contested plies."""
    # Prefer searched plies (override or CB/Always-16) so rescue agreement is well-powered
    bl_pool = [r for r in records if r.is_contested and r.cp_loss_raw >= blunder_thr_cp]
    nb_pool = [r for r in records if r.is_contested and r.cp_loss_raw < blunder_thr_cp]
    rng = np.random.default_rng(seed + 7)
    k_bl = min(int(n_blunders), len(bl_pool))
    k_nb = min(int(n_nonblunders), len(nb_pool))
    bl_idx = sorted(rng.choice(len(bl_pool), size=k_bl, replace=False).tolist()) if k_bl > 0 else []
    nb_idx = sorted(rng.choice(len(nb_pool), size=k_nb, replace=False).tolist()) if k_nb > 0 else []
    selected = [bl_pool[i] for i in bl_idx] + [nb_pool[i] for i in nb_idx]

    fens_needed: dict[str, str] = {}
    post_played_info: list[tuple[str, float | None]] = []
    for r in selected:
        fens_needed[r.pre_fen4] = f"{r.pre_fen4} 0 1"
        lrow = loop1m_map[r.pre_fen4]
        if lrow.post_raw_terminal_eval_white is None:
            fens_needed[lrow.post_raw_fen4] = f"{lrow.post_raw_fen4} 0 1"

        bd = chess.Board(f"{r.pre_fen4} 0 1")
        bd.push_uci(r.m_played_uci)
        pp_f4 = canonical_fen4(bd.fen())
        pp_term: float | None = None
        if bd.is_checkmate():
            pp_term = -CP_CLIP if bd.turn == chess.WHITE else CP_CLIP
        elif bd.is_stalemate() or bd.is_insufficient_material():
            pp_term = 0.0
        else:
            fens_needed[pp_f4] = f"{pp_f4} 0 1"
        post_played_info.append((pp_f4, pp_term))

    eval_d12 = _evaluate_sf_fens(
        fens_needed,
        d12_cache,
        sf_bin=sf_bin,
        depth=12,
        workers=workers,
        hash_mb=hash_mb,
        tag="d12_spot",
        checkpoint_batch=1000,
    )

    out_rows: list[DepthSensitivityRow] = []
    for r, (pp_f4, pp_term) in zip(selected, post_played_info, strict=True):
        sign = 1.0 if r.mover_color == "white" else -1.0
        lrow = loop1m_map[r.pre_fen4]
        pre_w = float(eval_d12[r.pre_fen4])
        raw_w = (
            float(lrow.post_raw_terminal_eval_white)
            if lrow.post_raw_terminal_eval_white is not None
            else float(eval_d12[lrow.post_raw_fen4])
        )
        play_w = float(pp_term) if pp_term is not None else float(eval_d12[pp_f4])
        cp_raw_12 = float(max(0.0, sign * (pre_w - raw_w)))
        cp_play_12 = float(max(0.0, sign * (pre_w - play_w)))
        out_rows.append(
            DepthSensitivityRow(
                pre_fen4=r.pre_fen4,
                arm=r.arm,
                cb_triggered=r.cb_triggered,
                cp_loss_raw_d10=r.cp_loss_raw,
                cp_loss_played_d10=r.cp_loss_played,
                cp_loss_raw_d12=cp_raw_12,
                cp_loss_played_d12=cp_play_12,
            )
        )
    return out_rows


def _verify_hmc_boundary_matches(
    sub_games_by_match: dict[MatchId, Any],
    loop1m_map: dict[str, Loop1MInferenceRow],
    *,
    ckpt_path: Path,
    tau_30: float = TAU_30_PREREG,
) -> dict[str, Any]:
    """Verify whether any FEN4-cached non-triggered CB mismatches vanish with exact full FEN (hmc>0)."""
    import chess.pgn
    import torch

    from chessfm.chess_transformer.board_encoding import encode_fen_mode0
    from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci
    from chessfm.engine.uci import load_chess_transformer_checkpoint

    mismatches: list[tuple[str, str]] = []
    for mid, games in sub_games_by_match.items():
        spec = PHASE5_MATCH_SPECS[mid]
        pgn_path = REPO_ROOT / spec.relative_pgn
        allowed_pairs = {g.pair_index for g in games}
        with pgn_path.open("r", encoding="utf-8") as handle:
            while True:
                g = chess.pgn.read_game(handle)
                if g is None:
                    break
                raw_round = str(g.headers.get("Round", "1.1")).split(".", 1)[0]
                pidx = int(raw_round) - 1 if raw_round.isdigit() else 0
                if pidx not in allowed_pairs:
                    continue
                p1_is_w = str(g.headers.get("White", "")).strip() == spec.p1_label
                bd = g.board()
                for mv in g.mainline_moves():
                    if (bd.turn == chess.WHITE) == p1_is_w:
                        f4 = canonical_fen4(bd.fen())
                        lrow = loop1m_map[f4]
                        if lrow.wdl_swing < tau_30 and mv.uci() != lrow.m_raw_uci:
                            mismatches.append((bd.fen(), mv.uci()))
                    bd.push(mv)

    if not mismatches:
        return {
            "fen4_boundary_mismatches": 0,
            "explained_by_exact_full_fen_hmc": 0,
            "unexplained_after_full_fen": 0,
            "exact_full_fen_reproduction_rate": 1.0,
        }

    torch.set_num_threads(2)
    model = load_chess_transformer_checkpoint(str(ckpt_path), device="cpu", preset="loop_1m")
    model.eval()
    now_trig = 0
    now_mraw = 0
    with torch.inference_mode():
        x = torch.from_numpy(
            np.stack([encode_fen_mode0(full_f) for full_f, _ in mismatches], axis=0)
        ).float()
        e = model.forward_prelude(x)
        h = model.forward_core_step(e, e, loop_idx=0, total_loops=8)
        o1 = model.forward_coda(h)
        for li in range(1, 8):
            h = model.forward_core_step(h, e, loop_idx=li, total_loops=8)
        o8 = model.forward_coda(h)
        w1 = torch.softmax(o1["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
        w8 = torch.softmax(o8["wdl_logits"].float(), dim=-1).numpy().astype(np.float64)
        sw_full = np.abs((w8[:, 0] + 0.5 * w8[:, 1]) - (w1[:, 0] + 0.5 * w1[:, 1]))
        p8 = o8["policy_logits"].float().numpy().astype(np.float64)
        for i, (full_f, played_u) in enumerate(mismatches):
            if float(sw_full[i]) >= tau_30:
                now_trig += 1
                continue
            bd = chess.Board(full_f)
            is_b = bd.turn == chess.BLACK
            best_u = max(
                bd.legal_moves,
                key=lambda m: float(
                    p8[i, MOVE_TO_IDX.get(flip_move_uci(m.uci()) if is_b else m.uci(), -1)]
                ),
            ).uci()
            if best_u == played_u:
                now_mraw += 1

    explained = now_trig + now_mraw
    return {
        "fen4_boundary_mismatches": len(mismatches),
        "explained_by_exact_full_fen_hmc": explained,
        "explained_via_hmc_trigger_flip": now_trig,
        "explained_via_hmc_mraw_tiebreak": now_mraw,
        "unexplained_after_full_fen": len(mismatches) - explained,
        "exact_full_fen_reproduction_rate": float(explained / len(mismatches)),
    }


def _build_executive_summary(
    full_report: dict[str, Any],
    *,
    sf_version: str,
    max_openings: int,
    unique_pre_fens: int,
    unique_sf_fens: int,
    wall_time_sec: float,
) -> dict[str, Any]:
    mon150 = full_report["monitor_micro_stats"]["cp_150"]
    mon200 = full_report["monitor_micro_stats"]["cp_200"]
    resc150 = full_report["rescue_micro_stats"]["cp_150"]
    resc200 = full_report["rescue_micro_stats"]["cp_200"]
    m4_150 = full_report["mcts4_counterfactual"].get("cp_150", {})
    m4_200 = full_report["mcts4_counterfactual"].get("cp_200", {})
    zf_net_150 = full_report["zero_fit_competing_risks"]["cp_150_q_net_vs_full_200op"]
    zf_gross_150 = full_report["zero_fit_competing_risks"]["cp_150_q_gross_vs_full_200op"]
    zf_net_200 = full_report["zero_fit_competing_risks"]["cp_200_q_net_vs_full_200op"]
    zf_net_300 = full_report["zero_fit_competing_risks"]["cp_300_q_net_vs_full_200op"]

    return sanitize_for_json(
        {
            "experiment": full_report["experiment"],
            "gap_closed": full_report["gap_closed"],
            "compute_cost_usd": 0.0,
            "stockfish_version": sf_version,
            "stockfish_depth_primary": 10,
            "stockfish_depth_spot_audit": 12,
            "audited_openings_k": int(max_openings),
            "total_openings_full": 200,
            "audited_games_total": int(max_openings) * 6,
            "unique_pre_move_fens_loop1m": int(unique_pre_fens),
            "unique_sf171_d10_fens": int(unique_sf_fens),
            "total_wall_time_sec": round(wall_time_sec, 2),
            "phase5_fidelity_audit": full_report["phase5_fidelity_audit"],
            "subset_representativeness": full_report["subset_representativeness"],
            "headline_micro_metrics_150cp": {
                "b_raw_contested": mon150["b_raw_contested"],
                "b_raw_per_total_ply": mon150["b_raw_contested_per_total_ply"],
                "p_trig_contested": mon150["p_trig_contested"],
                "r_emp": mon150["r_emp"],
                "lift_trig_over_nontrig": mon150["lift_trig_over_nontrig"],
                "lift_vs_random": mon150["lift_vs_random"],
                "fisher_p_two": mon150["fisher_p_two"],
                "auroc_wdl_swing": mon150["auroc_wdl_swing"],
                "auroc_entropy_r8": mon150["auroc_entropy_r8"],
                "q_64_cb_trig_gross": resc150["arms"]["cb64_triggered_pooled"]["q_gross"],
                "q_64_cb_trig_net": resc150["arms"]["cb64_triggered_pooled"]["q_net"],
                "h_64_cb_trig_intro": resc150["arms"]["cb64_triggered_pooled"]["h_intro"],
                "q_64_rand_unbiased_gross": resc150["arms"]["rand64_unbiased_all"]["q_gross"],
                "q_64_rand_unbiased_net": resc150["arms"]["rand64_unbiased_all"]["q_net"],
                "q_16_cb_trig_gross": resc150["arms"]["cb16_triggered_m2"]["q_gross"],
                "q_16_cb_trig_net": resc150["arms"]["cb16_triggered_m2"]["q_net"],
                "q_16_always_all_gross": resc150["arms"]["always16_all"]["q_gross"],
                "q_16_always_all_net": resc150["arms"]["always16_all"]["q_net"],
                "q_16_always_trig_gross": resc150["arms"]["always16_cb_triggered"]["q_gross"],
                "q_16_always_nontrig_gross": resc150["arms"]["always16_cb_nontriggered"]["q_gross"],
                "q_4_counterfactual_gross": (
                    m4_150["overall"]["q_gross"] if m4_150.get("overall") else None
                ),
                "q_4_counterfactual_h_intro": (
                    m4_150["overall"]["h_intro"] if m4_150.get("overall") else None
                ),
                "q_4_counterfactual_net_prevalence_weighted": (
                    m4_150["overall"].get("q_net_prevalence_weighted")
                    if m4_150.get("overall")
                    else None
                ),
                "r_star_micro": resc150["r_star_micro"],
                "asymmetry_tests": resc150["asymmetry_tests"],
                "always16_nontriggered_positional_drift": resc150[
                    "always16_nontriggered_positional_drift"
                ],
                "selection_confounding_diagnostic": mon150["selection_confounding_diagnostic"],
            },
            "headline_micro_metrics_200cp": {
                "b_raw_contested": mon200["b_raw_contested"],
                "b_raw_per_total_ply": mon200["b_raw_contested_per_total_ply"],
                "r_emp": mon200["r_emp"],
                "lift_trig_over_nontrig": mon200["lift_trig_over_nontrig"],
                "fisher_p_two": mon200["fisher_p_two"],
                "q_64_cb_trig_gross": resc200["arms"]["cb64_triggered_pooled"]["q_gross"],
                "q_64_cb_trig_net": resc200["arms"]["cb64_triggered_pooled"]["q_net"],
                "q_16_always_all_gross": resc200["arms"]["always16_all"]["q_gross"],
                "q_16_always_all_net": resc200["arms"]["always16_all"]["q_net"],
                "q_4_counterfactual_gross": (
                    m4_200["overall"]["q_gross"] if m4_200.get("overall") else None
                ),
                "q_4_counterfactual_net_prevalence_weighted": (
                    m4_200["overall"].get("q_net_prevalence_weighted")
                    if m4_200.get("overall")
                    else None
                ),
                "r_star_micro": resc200["r_star_micro"],
            },
            "zero_fit_vs_observed_summary": {
                "cp_150_q_net_vs_full_200op": zf_net_150,
                "cp_150_q_gross_vs_full_200op": zf_gross_150,
                "cp_200_q_net_vs_full_200op": zf_net_200,
                "cp_300_q_net_vs_full_200op": zf_net_300,
                "phase10_interp13a_fitted_comparator": full_report[
                    "phase10_interp13a_fitted_comparator"
                ],
            },
            "depth_sensitivity_d10_vs_d12": full_report["depth_sensitivity_d10_vs_d12"],
            "preregistered_contrasts_holm": full_report["preregistered_contrasts_holm"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run INTERP #21 Live Circuit-Breaker PGN Micro-Audit."
    )
    parser.add_argument("--sf-bin", type=str, default=None, help="Path to Stockfish 17.1 binary.")
    parser.add_argument(
        "--max-openings",
        type=int,
        default=60,
        help="Pre-registered first K canonical openings across all 3 Phase 5 pools (default: 60 = 360 games).",
    )
    parser.add_argument("--workers", type=int, default=2, help="Parallel CPU workers (max 2).")
    parser.add_argument("--hash-mb", type=int, default=64, help="Stockfish hash MB per worker.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples.")
    parser.add_argument("--n-perm", type=int, default=5000, help="Permutation resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    workers = max(1, min(int(args.workers), 2))
    sf_bin = _resolve_sf171_binary(args.sf_bin)
    eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    sf_version = str(eng.id.get("name", ""))
    eng.quit()
    if "17.1" not in sf_version:
        raise RuntimeError(f"Expected Stockfish 17.1, got {sf_version!r}")
    print(
        f"[INTERP #21] Verified engine: {sf_version} | K={args.max_openings}/200 openings "
        f"({args.max_openings * 6} complete games) | workers={workers}",
        flush=True,
    )

    # 1. Parse full 1,200 games & pre-registered K-opening subset
    all_games_by_match: dict[MatchId, Any] = {}
    sub_games_by_match: dict[MatchId, Any] = {}
    for mid, spec in PHASE5_MATCH_SPECS.items():
        pgn_path = REPO_ROOT / spec.relative_pgn
        if not pgn_path.exists():
            raise FileNotFoundError(f"Missing Phase 5 PGN: {pgn_path.name}")
        full_games = parse_phase5_cb_pgn_file(pgn_path, spec=spec, max_openings=None)
        sub_games = [g for g in full_games if g.pair_index < int(args.max_openings)]
        all_games_by_match[mid] = full_games
        sub_games_by_match[mid] = sub_games
        print(
            f"[INTERP #21] {mid:22s}: full={len(full_games)}g, "
            f"audited={len(sub_games)}g ({sum(g.plies for g in sub_games)} plies)",
            flush=True,
        )

    # 2. Exact FP32 LoopChess-1M R=8 inference on all unique pre-move FEN4s
    unique_pre_fens = collect_unique_pre_move_fens(sub_games_by_match)
    loop1m_map = _evaluate_loop1m_fens(
        unique_pre_fens,
        CACHE_DIR / "loop1m_r8_fen4_cache.json",
        ckpt_path=CKPT_LOOP_1M,
        workers=workers,
    )

    # 3. Stockfish 17.1 d=10 on all unique trajectory + counterfactual m_raw FEN4s
    unique_sf_fens = collect_unique_sf_fens(sub_games_by_match, loop1m_map)
    sf_d10_cache = CACHE_DIR / "sf171_d10_fen4_cache.json"
    eval_d10 = _evaluate_sf_fens(
        unique_sf_fens,
        sf_d10_cache,
        sf_bin=sf_bin,
        depth=10,
        workers=workers,
        hash_mb=args.hash_mb,
        tag="main_d10",
    )

    # 4. Build initial micro records for MCTS-4 & d=12 spot sampling
    records, fidelity = build_ply_micro_records(
        sub_games_by_match,
        loop1m_map,
        eval_d10,
        tau_30=TAU_30_PREREG,
    )
    print(
        f"[INTERP #21] Phase 5 fidelity check: exact_reproduction_passed="
        f"{fidelity['exact_reproduction_passed']} "
        f"(nontrig CB exact match={fidelity['nontriggered_cb_exact_matches']}/"
        f"{fidelity['nontriggered_cb_total_plies']})",
        flush=True,
    )

    # 5. Direct MCTS-4 counterfactuals (300 blunders + 300 non-blunders)
    mcts4_rows = _run_mcts4_counterfactual_audit(
        records,
        eval_d10,
        ckpt_path=CKPT_LOOP_1M,
        sf_bin=sf_bin,
        sf_d10_cache=sf_d10_cache,
        mcts4_cache=CACHE_DIR / "mcts4_counterfactual_cache.json",
        workers=workers,
        hash_mb=args.hash_mb,
        n_blunders=300,
        n_nonblunders=300,
        seed=args.seed,
    )

    # 6. Stockfish 17.1 d=12 spot audit (100 blunders + 100 non-blunders)
    depth12_rows = _run_depth12_spot_audit(
        records,
        loop1m_map,
        sf_bin=sf_bin,
        d12_cache=CACHE_DIR / "sf171_d12_spot_cache.json",
        workers=workers,
        hash_mb=args.hash_mb,
        n_blunders=100,
        n_nonblunders=100,
        seed=args.seed,
    )

    # 7. Complete statistical analysis & Holm-Bonferroni suite
    print("[INTERP #21] Running full statistical analysis & zero-fit predictions...", flush=True)
    full_report = run_interp21_microaudit(
        all_games_by_match,
        sub_games_by_match,
        loop1m_map,
        eval_d10,
        mcts4_rows=mcts4_rows,
        depth12_rows=depth12_rows,
        tau_30=TAU_30_PREREG,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
        seed=int(args.seed),
    )
    hmc_check = _verify_hmc_boundary_matches(
        sub_games_by_match,
        loop1m_map,
        ckpt_path=CKPT_LOOP_1M,
        tau_30=TAU_30_PREREG,
    )
    full_report["phase5_fidelity_audit"]["hmc_full_fen_boundary_verification"] = hmc_check
    if hmc_check["unexplained_after_full_fen"] == 0:
        full_report["phase5_fidelity_audit"]["exact_full_fen_reproduction_passed"] = True
    wall_time = time.perf_counter() - t0
    full_report["compute_cost_usd"] = 0.0
    full_report["stockfish_version"] = sf_version
    full_report["audited_openings_k"] = int(args.max_openings)
    full_report["unique_pre_move_fens_loop1m"] = len(unique_pre_fens)
    full_report["unique_sf171_d10_fens"] = len(unique_sf_fens)
    full_report["total_wall_time_sec"] = round(wall_time, 2)

    summary_report = _build_executive_summary(
        full_report,
        sf_version=sf_version,
        max_openings=int(args.max_openings),
        unique_pre_fens=len(unique_pre_fens),
        unique_sf_fens=len(unique_sf_fens),
        wall_time_sec=wall_time,
    )

    for label, obj in (("full", full_report), ("summary", summary_report)):
        bad = verify_no_forbidden_paths(obj)
        if bad:
            raise RuntimeError(f"Forbidden devbox/PII paths in {label} JSON: {bad[:5]}")

    full_path = OUT_DIR / "interp21_cb_microaudit.json"
    summary_path = OUT_DIR / "interp21_summary.json"
    _atomic_write_json(full_path, full_report)
    _atomic_write_json(summary_path, summary_report)
    print(
        f"[INTERP #21] COMPLETE in {wall_time:.1f}s -> {summary_path.relative_to(REPO_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
