#!/usr/bin/env python3
"""Stage D evaluation, Gate K6 parity, E7 loop extrapolation, Stockfish match, and Looped Interp CLI.

Unified, reproducible runner for ChessFM v2 Dense (``ChessTransformer``) and
Looped (``LoopChessTransformer``) checkpoints (``.safetensors`` or ``.pt``):

- **Gate K6 Checkpoint & Parity Check**: ``strict=True`` weight load, parameter
  count & finiteness check, and optional JAX/PyTorch reference-logits parity
  verification (``KL < 1e-5``, ``max_abs_diff``, ``top1_agreement``).
- **E7 Test-Time Loop Extrapolation** (``--run-e7``): evaluates across
  ``R in --loops`` (e.g. ``1,2,4,8,16,32,64``) on an evaluation JSONL dataset,
  reporting legal ``top1_acc``, ``top3_acc``, ``mean_policy_nll``,
  ``mean_wdl_brier``, ``legal_move_rate``, and opening/middlegame/endgame
  phase breakdowns.
- **Looped Mechanistic Interpretability** (``--run-interp``): real-weight
  ``INTERP #5-v2`` (step deltas, cyclic fixed points, quiet vs sharp settling),
  ``INTERP #6-v2`` (Virtual-Unrolling Jacobian Lens, transport regime, sustained
  multi-loop causal intervention), ``INTERP #7a-v2`` (Sylvester oscillation),
  ``INTERP #7b-v2`` (loop logit lens), and ``INTERP #7c-v2`` (MoR per-square
  recursion alignment + cumulative per-square delta heatmap alignment vs
  Stockfish PV squares).
- **Paired Stockfish Match & Bradley-Terry** (``--run-sf-match``): color-balanced
  opening pairs against local Stockfish (``UCI_LimitStrength=true``, ``UCI_Elo``),
  recording W/D/L, pentanomial counts ``(LL, LD, WL_DD, WD, WW)``, paired
  Bradley-Terry Elo CI, and full PGNs.

Usage::

    python scripts/run_v2_eval_and_interp.py \
      --checkpoint checkpoints/loop_50m/latest.safetensors \
      --preset loop_50m --looped --loop-regime ouro_halt \
      --output-dir results/stage_d_loop_50m \
      --eval-data data_generation/eval_benchmark_200.jsonl \
      --loops 1,2,4,8,16,32,64 \
      --run-e7 --run-interp --run-sf-match \
      --sf-games 20 --sf-elo 1500 --device auto
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    _unpack_targets_from_records,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.chess_transformer.move_vocab import (
    MOVE_TO_IDX,
    flip_move_uci,
    legal_move_mask,
)
from chessfm.coach.classifier import win_prob_from_cp
from chessfm.config import STOCKFISH_PATHS
from chessfm.data_generation.phase_sampler import classify_game_phase
from chessfm.engine.mcts import BatchedMCTSEngine, MCTSConfig, PyTorchInferenceBackend
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device
from chessfm.eval.bradley_terry import OpponentMatchResult, estimate_bradley_terry_elo
from chessfm.eval.match_rules import (
    DEFAULT_MATCH_MAX_PLIES,
    is_strict_game_over,
    strict_game_outcome,
    summarize_terminations,
)
from chessfm.interp.jacobian_lens import (
    classify_transport_regime,
    compute_virtual_unrolling_jacobians,
    sustained_multi_loop_intervention,
)
from chessfm.interp.loop_dynamics import (
    analyze_sylvester_oscillation,
    compare_quiet_vs_sharp_settling,
    compute_mor_tactical_alignment,
    compute_step_deltas,
    detect_cyclic_fixed_points,
    loop_logit_lens,
)

# Balanced standard opening positions used for color-paired Stockfish matches
# when no opening positions are available in ``--eval-data``.
DEFAULT_OPENING_FENS: tuple[str, ...] = (
    chess.STARTING_FEN,
    # Ruy Lopez
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    # Sicilian Defense
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    # French Defense
    "rnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    # Queen's Gambit Declined
    "rnbqkbnr/ppp2ppp/4p3/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # Caro-Kann Defense
    "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",
    # Italian Game
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    # King's Indian setup
    "rnbqkb1r/pppppp1p/5np1/8/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 1 4",
    # Slav Defense
    "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",
    # English Opening
    "rnbqkbnr/pppp1ppp/8/4p3/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq - 1 2",
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors, numpy scalars/arrays, and non-finite floats for JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, torch.Tensor):
        return _sanitize_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2) + "\n", encoding="utf-8")
    return path


def parse_loop_list(loops_str: str) -> list[int]:
    """Parse a comma-separated loop list like ``'1,2,4,8,16,32,64'`` into unique positive ints."""
    values: list[int] = []
    for tok in loops_str.split(","):
        cleaned = tok.strip()
        if not cleaned:
            continue
        val = int(cleaned)
        if val < 1:
            raise ValueError(f"Loop count must be >= 1, got {val}")
        if val not in values:
            values.append(val)
    if not values:
        raise ValueError(f"Empty --loops specification: {loops_str!r}")
    return values


def load_eval_positions(
    eval_data_path: str | Path,
    *,
    max_positions: int | None = None,
) -> list[dict[str, Any]]:
    """Load evaluation positions from a JSONL file (e.g. ``eval_benchmark_200.jsonl``)."""
    path = Path(eval_data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            fen = item.get("fen")
            if not fen:
                continue
            board = chess.Board(fen)
            if not any(board.legal_moves):
                continue

            best_move = item.get("best_move")
            top_moves = item.get("top_moves") or []
            if not best_move and top_moves:
                best_move = top_moves[0].get("move") or top_moves[0].get("uci")
            if not best_move:
                continue

            phase = item.get("phase") or classify_game_phase(fen)
            eval_cp = item.get("eval_cp")
            if eval_cp is None and top_moves and "eval_cp" in top_moves[0]:
                eval_cp = top_moves[0]["eval_cp"]

            rows.append(
                {
                    "fen": fen,
                    "phase": str(phase).lower(),
                    "best_move": str(best_move),
                    "top_moves": top_moves,
                    "eval_cp": float(eval_cp) if eval_cp is not None else None,
                }
            )
            if max_positions is not None and len(rows) >= max_positions:
                break

    if not rows:
        raise ValueError(f"No valid evaluation positions found in {path}")
    return rows


def _canonical_move_idx(board: chess.Board, uci: str) -> int | None:
    """Map a board-coordinate UCI move string to canonical vertically-flipped vocab index."""
    key = flip_move_uci(uci) if board.turn == chess.BLACK else uci
    return MOVE_TO_IDX.get(key)


def _extract_pv_square_mask(row: dict[str, Any]) -> np.ndarray:
    """Build a ``(64,)`` binary mask of Stockfish PV squares in canonical model coordinates."""
    board = chess.Board(row["fen"])
    do_flip = board.turn == chess.BLACK
    mask = np.zeros(64, dtype=np.float32)

    pv_moves: list[str] = []
    top_moves = row.get("top_moves") or []
    if top_moves and isinstance(top_moves[0], dict):
        pv_uci = top_moves[0].get("pv_uci") or top_moves[0].get("pv") or []
        if isinstance(pv_uci, list) and pv_uci:
            pv_moves = [str(m) for m in pv_uci]
    if not pv_moves and row.get("best_move"):
        pv_moves = [str(row["best_move"])]

    for uci in pv_moves:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            continue
        for sq in (mv.from_square, mv.to_square):
            canonical_sq = (sq ^ 56) if do_flip else sq
            mask[canonical_sq] = 1.0

    return mask


def _tactical_sharpness_score(row: dict[str, Any]) -> float:
    """Score position tactical sharpness from Stockfish multi-PV eval gap and forcing best move."""
    board = chess.Board(row["fen"])
    top_moves = row.get("top_moves") or []
    cp_gap = 0.0
    if len(top_moves) >= 2:
        c0 = top_moves[0].get("eval_cp")
        c1 = top_moves[1].get("eval_cp")
        if c0 is not None and c1 is not None:
            cp_gap = abs(float(c0) - float(c1))

    forcing_bonus = 0.0
    best_uci = row.get("best_move")
    if best_uci:
        try:
            mv = chess.Move.from_uci(best_uci)
            if mv in board.legal_moves:
                if board.is_capture(mv):
                    forcing_bonus += 50.0
                if board.gives_check(mv):
                    forcing_bonus += 60.0
                if mv.promotion is not None:
                    forcing_bonus += 80.0
        except ValueError:
            pass

    return cp_gap + forcing_bonus


# ---------------------------------------------------------------------------
# 1. Gate K6 Checkpoint Integrity & Reference-Logits Parity Check
# ---------------------------------------------------------------------------


def run_gate_k6_check(
    model: nn.Module,
    *,
    checkpoint_path: str | Path,
    preset: str,
    device: torch.device,
    ref_logits_path: str | Path | None = None,
    kl_threshold: float = 1e-5,
) -> dict[str, Any]:
    """Verify Gate K6 weight integrity and optional JAX/PyTorch reference logits parity."""
    param_count = sum(p.numel() for p in model.parameters())
    non_finite_params = [
        name for name, param in model.named_parameters() if not torch.isfinite(param).all()
    ]
    weights_finite = len(non_finite_params) == 0
    is_looped = bool(getattr(model.config, "is_looped", False))

    report: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "preset": preset,
        "is_looped": is_looped,
        "loop_regime": getattr(model.config, "loop_regime", "none"),
        "strict_loaded": True,
        "param_count": int(param_count),
        "weights_finite": weights_finite,
        "non_finite_param_count": len(non_finite_params),
        "ref_logits_checked": False,
        "kl_threshold": float(kl_threshold),
    }

    was_training = model.training
    model.eval()
    try:
        if ref_logits_path is not None:
            ref_path = Path(ref_logits_path)
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference logits file not found: {ref_path}")
            ref_data = json.loads(ref_path.read_text(encoding="utf-8"))

            if "fens" in ref_data and ref_data["fens"]:
                encoded = np.stack(
                    [encode_fen_mode0(fen, flip_if_black=True) for fen in ref_data["fens"]],
                    axis=0,
                )
                x = torch.from_numpy(encoded).to(device=device, dtype=torch.float32)
            elif "input_tensor" in ref_data and ref_data["input_tensor"] is not None:
                x = torch.tensor(ref_data["input_tensor"], dtype=torch.float32, device=device)
            elif "x" in ref_data and ref_data["x"] is not None:
                x = torch.tensor(ref_data["x"], dtype=torch.float32, device=device)
            elif "seed" in ref_data:
                batch_size = int(ref_data.get("batch_size", len(ref_data["policy_logits"])))
                input_channels = int(getattr(model.config, "input_channels", 112))
                rng_backend = str(
                    ref_data.get("rng_backend", ref_data.get("rng_source", "torch"))
                ).lower()
                if rng_backend == "numpy":
                    x_np = (
                        np.random.default_rng(int(ref_data["seed"]))
                        .standard_normal((batch_size, 64, input_channels))
                        .astype(np.float32)
                    )
                    x = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
                else:
                    gen = torch.Generator(device="cpu").manual_seed(int(ref_data["seed"]))
                    x = torch.randn(
                        (batch_size, 64, input_channels), generator=gen, dtype=torch.float32
                    ).to(device)
            else:
                raise ValueError(
                    "Reference logits JSON must provide one of 'fens', 'input_tensor', 'x', or 'seed'."
                )

            ref_policy = torch.tensor(ref_data["policy_logits"], dtype=torch.float32)
            ref_num_loops = ref_data.get("num_loops")

            with torch.inference_mode():
                if is_looped and ref_num_loops is not None:
                    out = model(x, num_loops=int(ref_num_loops))
                else:
                    out = model(x)
                pt_policy = out["policy_logits"].detach().cpu().float()
                pt_wdl = out["wdl_logits"].detach().cpu().float()
                pt_mlh = out["mlh"].detach().cpu().float()
                pt_hl_gauss = (
                    out["hl_gauss_logits"].detach().cpu().float()
                    if "hl_gauss_logits" in out and out["hl_gauss_logits"] is not None
                    else None
                )
                pt_halt_probs = (
                    out["halt_probs"].detach().cpu().float()
                    if "halt_probs" in out and out["halt_probs"] is not None
                    else None
                )

            policy_diff = float((pt_policy - ref_policy).abs().max().item())
            max_abs_diff = policy_diff

            wdl_diff: float | None = None
            if "wdl_logits" in ref_data and ref_data["wdl_logits"] is not None:
                ref_wdl = torch.tensor(ref_data["wdl_logits"], dtype=torch.float32)
                wdl_diff = float((pt_wdl - ref_wdl).abs().max().item())
                max_abs_diff = max(max_abs_diff, wdl_diff)

            mlh_diff: float | None = None
            if "mlh" in ref_data and ref_data["mlh"] is not None:
                ref_mlh = torch.tensor(ref_data["mlh"], dtype=torch.float32).reshape_as(pt_mlh)
                mlh_diff = float((pt_mlh - ref_mlh).abs().max().item())
                max_abs_diff = max(max_abs_diff, mlh_diff)

            hl_gauss_diff: float | None = None
            if (
                "hl_gauss_logits" in ref_data
                and ref_data["hl_gauss_logits"] is not None
                and pt_hl_gauss is not None
            ):
                ref_hl = torch.tensor(ref_data["hl_gauss_logits"], dtype=torch.float32).reshape_as(
                    pt_hl_gauss
                )
                hl_gauss_diff = float((pt_hl_gauss - ref_hl).abs().max().item())
                max_abs_diff = max(max_abs_diff, hl_gauss_diff)

            halt_probs_diff: float | None = None
            if (
                "halt_probs" in ref_data
                and ref_data["halt_probs"] is not None
                and pt_halt_probs is not None
            ):
                ref_halt = torch.tensor(ref_data["halt_probs"], dtype=torch.float32).reshape_as(
                    pt_halt_probs
                )
                halt_probs_diff = float((pt_halt_probs - ref_halt).abs().max().item())
                max_abs_diff = max(max_abs_diff, halt_probs_diff)

            p_ref = F.softmax(ref_policy.double(), dim=-1).clamp(min=1e-12)
            log_p_pt = F.log_softmax(pt_policy.double(), dim=-1)
            policy_kl = max(
                0.0,
                float((p_ref * (p_ref.log() - log_p_pt)).sum(dim=-1).mean().item()),
            )
            top1_agree = float(
                (pt_policy.argmax(dim=-1) == ref_policy.argmax(dim=-1)).float().mean().item()
            )
            outputs_finite = bool(
                torch.isfinite(pt_policy).all()
                and torch.isfinite(pt_wdl).all()
                and torch.isfinite(pt_mlh).all()
                and (pt_hl_gauss is None or torch.isfinite(pt_hl_gauss).all())
                and (pt_halt_probs is None or torch.isfinite(pt_halt_probs).all())
            )
            passed = (
                weights_finite
                and outputs_finite
                and math.isfinite(policy_kl)
                and policy_kl < kl_threshold
            )

            report.update(
                {
                    "ref_logits_checked": True,
                    "ref_logits_path": str(ref_path),
                    "ref_batch_size": int(x.shape[0]),
                    "ref_num_loops": int(ref_num_loops) if ref_num_loops is not None else None,
                    "outputs_finite": outputs_finite,
                    "policy_kl": policy_kl,
                    "max_abs_diff": max_abs_diff,
                    "policy_max_abs_diff": policy_diff,
                    "wdl_max_abs_diff": wdl_diff,
                    "mlh_max_abs_diff": mlh_diff,
                    "hl_gauss_max_abs_diff": hl_gauss_diff,
                    "halt_probs_max_abs_diff": halt_probs_diff,
                    "top1_agreement": top1_agree,
                    "passed": passed,
                }
            )
        else:
            x_sanity = torch.from_numpy(
                encode_fen_mode0(chess.STARTING_FEN, flip_if_black=True)[None, ...]
            ).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                out = model(x_sanity)
                outputs_finite = bool(
                    torch.isfinite(out["policy_logits"]).all()
                    and torch.isfinite(out["wdl_logits"]).all()
                    and torch.isfinite(out["mlh"]).all()
                )
            report.update(
                {
                    "outputs_finite": outputs_finite,
                    "passed": bool(weights_finite and outputs_finite),
                }
            )
    finally:
        if was_training:
            model.train()

    return report


# ---------------------------------------------------------------------------
# 2. E7 Loop Extrapolation Evaluation
# ---------------------------------------------------------------------------


def run_e7_loop_extrapolation(
    model: nn.Module,
    positions: list[dict[str, Any]],
    *,
    loops: list[int],
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate legal top-1/top-3 accuracy, policy NLL, WDL Brier, and legality across loops."""
    is_looped = bool(getattr(model.config, "is_looped", False))
    eval_loops = list(loops) if is_looped else [1]

    n_pos = len(positions)
    encoded_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    best_indices: list[int] = []
    sf_top3_sets: list[set[int]] = []
    target_evs: list[float | None] = []
    phases: list[str] = []

    for row in positions:
        board = chess.Board(row["fen"])
        best_idx = _canonical_move_idx(board, row["best_move"])
        if best_idx is None:
            continue
        lmask = legal_move_mask(board, flipped=True)
        if not lmask[best_idx]:
            continue

        encoded_list.append(encode_fen_mode0(row["fen"], flip_if_black=True))
        mask_list.append(lmask)
        best_indices.append(best_idx)

        sf_top3: set[int] = {best_idx}
        for tm in (row.get("top_moves") or [])[:3]:
            mv_str = tm.get("move") or tm.get("uci")
            if mv_str:
                idx = _canonical_move_idx(board, str(mv_str))
                if idx is not None and lmask[idx]:
                    sf_top3.add(idx)
        sf_top3_sets.append(sf_top3)

        ev_cp = row.get("eval_cp")
        target_evs.append((win_prob_from_cp(float(ev_cp)) / 100.0) if ev_cp is not None else None)
        phases.append(row["phase"])

    if not encoded_list:
        raise ValueError("No valid positions with legal best_move remained for E7 evaluation.")

    x_all = torch.from_numpy(np.stack(encoded_list, axis=0)).float()
    mask_all = torch.from_numpy(np.stack(mask_list, axis=0)).bool()
    best_t = torch.tensor(best_indices, dtype=torch.long)
    n_valid = len(encoded_list)

    per_loop_results: dict[str, dict[str, Any]] = {}
    was_training = model.training
    model.eval()
    try:
        for r in eval_loops:
            t0 = time.perf_counter()
            top1_hits = np.zeros(n_valid, dtype=np.float64)
            top3_hits = np.zeros(n_valid, dtype=np.float64)
            in_sf_top3_hits = np.zeros(n_valid, dtype=np.float64)
            nll_vals = np.zeros(n_valid, dtype=np.float64)
            legal_argmax_hits = np.zeros(n_valid, dtype=np.float64)
            brier_vals: list[tuple[int, float]] = []

            with torch.inference_mode():
                for start in range(0, n_valid, max(1, batch_size)):
                    end = min(n_valid, start + max(1, batch_size))
                    xb = x_all[start:end].to(device=device)
                    mb = mask_all[start:end].to(device=device)
                    tb = best_t[start:end].to(device=device)

                    out = model(xb, num_loops=r) if is_looped else model(xb)
                    raw_logits = out["policy_logits"].float()

                    unmasked_pred = raw_logits.argmax(dim=-1)
                    is_legal = mb.gather(1, unmasked_pred.unsqueeze(1)).squeeze(1)

                    masked_logits = raw_logits.masked_fill(~mb, -1e9)
                    log_probs = F.log_softmax(masked_logits, dim=-1)
                    nll = -log_probs.gather(1, tb.unsqueeze(1)).squeeze(1)

                    k_top = min(3, masked_logits.shape[-1])
                    topk_idx = masked_logits.topk(k=k_top, dim=-1).indices  # (b, 3)
                    pred_top1 = topk_idx[:, 0]

                    t1 = (pred_top1 == tb).cpu().numpy()
                    t3 = (topk_idx == tb.unsqueeze(1)).any(dim=-1).cpu().numpy()
                    leg = is_legal.cpu().numpy()
                    nll_np = nll.cpu().numpy()
                    pred_top1_np = pred_top1.cpu().numpy()

                    wdl_probs = F.softmax(out["wdl_logits"].float(), dim=-1)
                    pred_ev = (wdl_probs[:, 0] + 0.5 * wdl_probs[:, 1]).cpu().numpy()

                    top1_hits[start:end] = t1
                    top3_hits[start:end] = t3
                    legal_argmax_hits[start:end] = leg
                    nll_vals[start:end] = nll_np

                    for offset, global_idx in enumerate(range(start, end)):
                        if int(pred_top1_np[offset]) in sf_top3_sets[global_idx]:
                            in_sf_top3_hits[global_idx] = 1.0
                        t_ev = target_evs[global_idx]
                        if t_ev is not None:
                            brier_vals.append((global_idx, float((pred_ev[offset] - t_ev) ** 2)))

            elapsed = max(1e-6, time.perf_counter() - t0)
            brier_by_idx = dict(brier_vals)

            # Per-phase breakdown
            phase_indices: dict[str, list[int]] = defaultdict(list)
            for idx, ph in enumerate(phases):
                phase_indices[ph].append(idx)

            by_phase: dict[str, dict[str, Any]] = {}
            for ph, idxs in sorted(phase_indices.items()):
                ph_briers = [brier_by_idx[i] for i in idxs if i in brier_by_idx]
                by_phase[ph] = {
                    "count": len(idxs),
                    "top1_acc": round(float(np.mean(top1_hits[idxs])), 6),
                    "top3_acc": round(float(np.mean(top3_hits[idxs])), 6),
                    "in_sf_top3_acc": round(float(np.mean(in_sf_top3_hits[idxs])), 6),
                    "mean_policy_nll": round(float(np.mean(nll_vals[idxs])), 6),
                    "mean_wdl_brier": (round(float(np.mean(ph_briers)), 6) if ph_briers else None),
                    "legal_move_rate": round(float(np.mean(legal_argmax_hits[idxs])), 6),
                }

            all_briers = [v for _, v in brier_vals]
            per_loop_results[str(r)] = {
                "num_loops": int(r),
                "num_positions": n_valid,
                "top1_acc": round(float(np.mean(top1_hits)), 6),
                "top3_acc": round(float(np.mean(top3_hits)), 6),
                "in_sf_top3_acc": round(float(np.mean(in_sf_top3_hits)), 6),
                "mean_policy_nll": round(float(np.mean(nll_vals)), 6),
                "mean_wdl_brier": (round(float(np.mean(all_briers)), 6) if all_briers else None),
                "legal_move_rate": round(float(np.mean(legal_argmax_hits)), 6),
                "elapsed_sec": round(elapsed, 4),
                "pos_per_sec": round(n_valid / elapsed, 2),
                "by_phase": by_phase,
            }
    finally:
        if was_training:
            model.train()

    return {
        "is_looped": is_looped,
        "loop_regime": getattr(model.config, "loop_regime", "none"),
        "num_input_positions": n_pos,
        "num_evaluated_positions": n_valid,
        "evaluated_loops": eval_loops,
        "wdl_brier_definition": "mean((expected_score_pred - win_prob_from_cp(eval_cp)/100)^2)",
        "results_by_loop": per_loop_results,
    }


def run_e7_val_shard_extrapolation(
    model: nn.Module,
    val_shard_path: str | Path,
    *,
    loops: list[int],
    device: torch.device,
    max_positions: int = 2048,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate policy accuracy/NLL, WDL loss/acc, and mean halting depth on a ChessPos64 shard."""
    shard_path = Path(val_shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"ChessPos64 validation shard not found: {shard_path}")

    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = len(mm)
    n_eval = min(int(max_positions), n_total)
    if n_eval <= 0:
        raise ValueError(f"Validation shard {shard_path} contains no records.")

    records = np.array(mm[:n_eval], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    targets = _unpack_targets_from_records(records)
    board_nibbles = torch.from_numpy(records["board_nibbles"].copy())
    meta_flags = torch.from_numpy(records["meta_flags"].copy())
    ep_square = torch.from_numpy(records["ep_square"].copy())
    rule50 = torch.from_numpy(records["rule50"].copy())
    depths = records["depth_and_src"][:, 0].astype(np.float64)

    is_looped = bool(getattr(model.config, "is_looped", False))
    eval_loops = list(loops) if is_looped else [1]
    per_loop_results: dict[str, dict[str, Any]] = {}

    was_training = model.training
    model.eval()
    try:
        for r in eval_loops:
            t0 = time.perf_counter()
            top1_hits = 0
            top3_hits = 0
            wdl_hits = 0
            policy_nll_sum = 0.0
            wdl_loss_sum = 0.0
            halt_depth_sum = 0.0
            halt_count = 0

            with torch.inference_mode():
                for start in range(0, n_eval, max(1, batch_size)):
                    end = min(n_eval, start + max(1, batch_size))
                    xb = unpack_chesspos64_to_planes_branchless(
                        board_nibbles[start:end].to(device),
                        meta_flags[start:end].to(device),
                        ep_square[start:end].to(device),
                        rule50[start:end].to(device),
                    )
                    tb = targets["target_move"][start:end].to(device)
                    wdl_t = targets["wdl_targets"][start:end].to(device)

                    out = model(xb, num_loops=r) if is_looped else model(xb)
                    policy_logits = out["policy_logits"].float()
                    wdl_logits = out["wdl_logits"].float()

                    policy_nll = F.cross_entropy(policy_logits, tb, reduction="sum")
                    wdl_log_p = F.log_softmax(wdl_logits, dim=-1)
                    wdl_loss = -(wdl_t * wdl_log_p).sum()

                    topk_idx = policy_logits.topk(k=min(3, policy_logits.shape[-1]), dim=-1).indices
                    top1_hits += int((topk_idx[:, 0] == tb).sum().item())
                    top3_hits += int((topk_idx == tb.unsqueeze(1)).any(dim=-1).sum().item())
                    wdl_hits += int(
                        (wdl_logits.argmax(dim=-1) == wdl_t.argmax(dim=-1)).sum().item()
                    )
                    policy_nll_sum += float(policy_nll.item())
                    wdl_loss_sum += float(wdl_loss.item())

                    halt_probs = out.get("halt_probs")
                    if halt_probs is not None:
                        hp = halt_probs.float()
                        steps_vec = torch.arange(
                            1, hp.shape[-1] + 1, device=hp.device, dtype=hp.dtype
                        )
                        exp_r = (hp * steps_vec.unsqueeze(0)).sum(dim=-1)
                        halt_depth_sum += float(exp_r.sum().item())
                        halt_count += int(exp_r.numel())

            elapsed = max(1e-6, time.perf_counter() - t0)
            per_loop_results[str(r)] = {
                "num_loops": int(r),
                "num_positions": n_eval,
                "top1_acc": round(top1_hits / n_eval, 6),
                "top3_acc": round(top3_hits / n_eval, 6),
                "mean_policy_nll": round(policy_nll_sum / n_eval, 6),
                "mean_wdl_loss": round(wdl_loss_sum / n_eval, 6),
                "wdl_acc": round(wdl_hits / n_eval, 6),
                "mean_halt_depth": (round(halt_depth_sum / halt_count, 6) if halt_count else None),
                "elapsed_sec": round(elapsed, 4),
                "pos_per_sec": round(n_eval / elapsed, 2),
            }
    finally:
        if was_training:
            model.train()

    return {
        "val_shard": str(shard_path),
        "is_looped": is_looped,
        "loop_regime": getattr(model.config, "loop_regime", "none"),
        "num_shard_positions": n_total,
        "num_evaluated_positions": n_eval,
        "mean_search_depth": round(float(np.mean(depths)), 3),
        "evaluated_loops": eval_loops,
        "results_by_loop": per_loop_results,
    }


# ---------------------------------------------------------------------------
# 3. Real-Weight Looped Mechanistic Interpretability (INTERP #5/#6/#7a-c-v2)
# ---------------------------------------------------------------------------


def run_loop_interp_v2(
    model: nn.Module,
    positions: list[dict[str, Any]],
    *,
    device: torch.device,
    num_loops: int = 8,
    max_per_group: int = 16,
    jacobian_probes: int = 8,
    jacobian_method: str = "autograd",
    seed: int = 42,
) -> dict[str, Any]:
    """Run real-weight INTERP #5-v2, #6-v2, #7a-v2, #7b-v2, and #7c-v2 diagnostics."""
    is_looped = bool(getattr(model.config, "is_looped", False))
    if not is_looped or not hasattr(model, "forward_trajectory"):
        return {
            "skipped": True,
            "reason": "model_is_not_looped",
        }

    r_interp = max(2, int(num_loops))
    scored = sorted(
        [(idx, _tactical_sharpness_score(row), row) for idx, row in enumerate(positions)],
        key=lambda item: item[1],
    )
    if len(scored) < 2:
        raise ValueError("Looped interpretability requires at least 2 evaluation positions.")

    half = max(1, min(int(max_per_group), len(scored) // 2))
    quiet_rows = [row for _, _, row in scored[:half]]
    sharp_rows = [row for _, _, row in scored[-half:]]
    all_rows = quiet_rows + sharp_rows

    def _encode_rows(rows: list[dict[str, Any]]) -> torch.Tensor:
        arr = np.stack([encode_fen_mode0(r["fen"], flip_if_black=True) for r in rows], axis=0)
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)

    x_quiet = _encode_rows(quiet_rows)
    x_sharp = _encode_rows(sharp_rows)
    x_all = torch.cat([x_quiet, x_sharp], dim=0)

    pv_masks = np.stack([_extract_pv_square_mask(r) for r in all_rows], axis=0)
    target_indices: list[int] = []
    valid_targets = True
    for r in all_rows:
        idx = _canonical_move_idx(chess.Board(r["fen"]), r["best_move"])
        if idx is None:
            valid_targets = False
            break
        target_indices.append(idx)

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            _, traj_quiet = model.forward_trajectory(
                x_quiet, num_loops=r_interp, compute_all_loop_outputs=True
            )
            _, traj_sharp = model.forward_trajectory(
                x_sharp, num_loops=r_interp, compute_all_loop_outputs=True
            )
            _, traj_all = model.forward_trajectory(
                x_all, num_loops=r_interp, compute_all_loop_outputs=True
            )

        # INTERP #5-v2: Step Deltas, Cyclic Fixed Points, Quiet vs Sharp Settling
        deltas_quiet = compute_step_deltas(traj_quiet["states"])
        deltas_sharp = compute_step_deltas(traj_sharp["states"])
        deltas_all = compute_step_deltas(traj_all["states"])

        periods = tuple(p for p in (1, 2, 4) if p <= r_interp)
        fp_quiet = detect_cyclic_fixed_points(traj_quiet["states"], periods=periods)
        fp_sharp = detect_cyclic_fixed_points(traj_sharp["states"], periods=periods)
        fp_all = detect_cyclic_fixed_points(traj_all["states"], periods=periods)

        settling_rel = compare_quiet_vs_sharp_settling(
            deltas_quiet["relative_deltas"], deltas_sharp["relative_deltas"]
        )
        settling_raw = compare_quiet_vs_sharp_settling(
            deltas_quiet["global_deltas"], deltas_sharp["global_deltas"]
        )

        interp_5_v2 = {
            "num_quiet": len(quiet_rows),
            "num_sharp": len(sharp_rows),
            "mean_global_deltas_by_loop": deltas_all["global_deltas"].mean(dim=0).cpu().tolist(),
            "mean_relative_deltas_by_loop": deltas_all["relative_deltas"]
            .mean(dim=0)
            .cpu()
            .tolist(),
            "mean_norm_growth_ratio": float(deltas_all["norm_growth_ratio"].mean().item()),
            "fixed_points_all": {
                "best_period": int(fp_all["best_period"]),
                "best_final_error": float(fp_all["best_final_error"]),
                "is_converged": bool(fp_all["is_converged"]),
                "final_errors": {str(k): float(v) for k, v in fp_all["final_errors"].items()},
            },
            "fixed_points_quiet": {
                "best_period": int(fp_quiet["best_period"]),
                "best_final_error": float(fp_quiet["best_final_error"]),
                "is_converged": bool(fp_quiet["is_converged"]),
            },
            "fixed_points_sharp": {
                "best_period": int(fp_sharp["best_period"]),
                "best_final_error": float(fp_sharp["best_final_error"]),
                "is_converged": bool(fp_sharp["is_converged"]),
            },
            "quiet_vs_sharp_settling_relative": settling_rel,
            "quiet_vs_sharp_settling_raw": settling_raw,
        }

        # INTERP #6-v2: Virtual-Unrolling Jacobian Lens & Sustained Intervention
        jac_loops = min(r_interp, 8)
        jac_batch = x_sharp[: min(4, x_sharp.shape[0])]
        jac_res = compute_virtual_unrolling_jacobians(
            model,
            jac_batch,
            num_loops=jac_loops,
            method=jacobian_method,
            num_probes=jacobian_probes,
            seed=seed,
        )
        transport = classify_transport_regime(jac_res["jacobian_matrix"])
        end_loop = min(2, jac_loops - 1)
        intervention = sustained_multi_loop_intervention(
            model,
            jac_batch,
            intervention_fn=lambda h, _idx: torch.zeros_like(h),
            start_loop=0,
            end_loop=end_loop,
            num_loops=jac_loops,
        )

        interp_6_v2 = {
            "num_loops": jac_loops,
            "batch_size": int(jac_batch.shape[0]),
            "method": jac_res["method"],
            "num_probes": int(jacobian_probes),
            "jacobian_matrix": jac_res["jacobian_matrix"].cpu().tolist(),
            "diagonal_profile": jac_res["diagonal_profile"],
            "effective_transport_horizon": float(jac_res["effective_transport_horizon"]),
            "transport_regime": transport,
            "sustained_intervention": {
                "start_loop": 0,
                "end_loop": end_loop,
                **intervention,
            },
        }

        # INTERP #7a-v2: Sylvester Oscillation Diagnostics
        interp_7a_v2 = analyze_sylvester_oscillation(
            traj_all["states"],
            loop_outputs=traj_all["loop_outputs"],
        )

        # INTERP #7b-v2: Loop Logit Lens
        ll_raw = loop_logit_lens(
            traj_all["loop_outputs"],
            target_move_idx=target_indices if valid_targets else None,
        )
        interp_7b_v2: dict[str, Any] = {
            "num_loops": r_interp,
            "num_positions": len(all_rows),
            "mean_entropies": ll_raw["mean_entropies"],
            "mean_kl_to_final": ll_raw["kl_to_final"].mean(dim=0).cpu().tolist(),
            "mean_r_complete": float(ll_raw["mean_r_complete"]),
            "tactical_reversal_rate": float(ll_raw["tactical_reversal_rate"]),
            "per_loop_accuracy": ll_raw.get("per_loop_accuracy"),
            "mean_r_lock_correct": (
                float(ll_raw["r_lock_correct"].float().mean().item())
                if "r_lock_correct" in ll_raw
                else None
            ),
            "mean_wdl_ev_by_loop": (
                ll_raw["wdl_expected_values"].mean(dim=0).cpu().tolist()
                if "wdl_expected_values" in ll_raw
                else None
            ),
        }

        # INTERP #7c-v2: Per-Square MoR Recursion Alignment & Delta-Heatmap Alignment
        delta_heatmap = deltas_all["per_square_deltas"].sum(dim=1)  # (B, 64)
        delta_align = compute_mor_tactical_alignment(delta_heatmap, pv_masks)
        delta_summary = {
            "source": "per_square_cumulative_deltas",
            "pooled_auroc": delta_align["pooled_auroc"],
            "macro_auroc": delta_align["macro_auroc"],
            "mean_iou": delta_align["mean_iou"],
        }

        mor_summary: dict[str, Any] | None = None
        if traj_all.get("square_recursion_counts") is not None:
            mor_align = compute_mor_tactical_alignment(
                traj_all["square_recursion_counts"], pv_masks
            )
            mor_summary = {
                "source": "mor_square_recursion_counts",
                "pooled_auroc": mor_align["pooled_auroc"],
                "macro_auroc": mor_align["macro_auroc"],
                "mean_iou": mor_align["mean_iou"],
            }

        interp_7c_v2 = {
            "loop_regime": model.config.loop_regime,
            "num_positions": len(all_rows),
            "primary_alignment": mor_summary if mor_summary is not None else delta_summary,
            "mor_recursion_alignment": mor_summary,
            "delta_heatmap_alignment": delta_summary,
        }

        return {
            "skipped": False,
            "loop_regime": model.config.loop_regime,
            "num_loops": r_interp,
            "interp_5_v2": interp_5_v2,
            "interp_6_v2": interp_6_v2,
            "interp_7a_v2": interp_7a_v2,
            "interp_7b_v2": interp_7b_v2,
            "interp_7c_v2": interp_7c_v2,
        }
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# 4. Paired Color-Balanced Stockfish Match & Bradley-Terry Elo
# ---------------------------------------------------------------------------


def _find_stockfish_binary(stockfish_path: str | None = None) -> str:
    """Locate a working Stockfish executable path or raise ``FileNotFoundError``."""
    candidates = [stockfish_path] if stockfish_path is not None else list(STOCKFISH_PATHS)
    for cand in candidates:
        if not cand:
            continue
        try:
            eng = chess.engine.SimpleEngine.popen_uci(cand)
            eng.quit()
            return cand
        except (chess.engine.EngineError, OSError):
            continue
    raise FileNotFoundError(
        f"Stockfish binary not found in {candidates}. Install Stockfish or pass --stockfish-path."
    )


def _select_opening_fens(
    positions: list[dict[str, Any]] | None,
    num_pairs: int,
) -> list[str]:
    """Select ``num_pairs`` opening FENs (preferring opening phase rows, else standard book)."""
    pool: list[str] = []
    if positions:
        for row in positions:
            if row.get("phase") == "opening":
                pool.append(row["fen"])
    if not pool:
        pool = list(DEFAULT_OPENING_FENS)

    return [pool[i % len(pool)] for i in range(num_pairs)]


def _play_single_match_game(
    mcts: BatchedMCTSEngine,
    sf_engine: chess.engine.SimpleEngine,
    *,
    opening_fen: str,
    model_is_white: bool,
    sf_movetime_sec: float,
    max_plies: int,
    model_name: str,
    sf_name: str,
    round_label: str,
    restart_engine: Callable[[], chess.engine.SimpleEngine] | None = None,
    max_engine_restarts: int = 5,
) -> tuple[float, chess.pgn.Game, dict[str, Any]]:
    """Play a single game between ChessFM ``BatchedMCTSEngine`` and Stockfish."""
    board = chess.Board(opening_fen)
    mcts.tt.clear()
    path_hashes: list[int] = []

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = "ChessFM v2 Stage D Paired Match"
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = model_name if model_is_white else sf_name
    pgn_game.headers["Black"] = sf_name if model_is_white else model_name
    if opening_fen != chess.STARTING_FEN:
        pgn_game.setup(board)
    node = pgn_game

    plies = 0
    while not is_strict_game_over(board) and plies < max_plies:
        is_model_turn = (board.turn == chess.WHITE) == model_is_white
        if is_model_turn:
            res = mcts.search(board, path_hashes=path_hashes)
            move = res.best_move
        else:
            restarts = 0
            while True:
                try:
                    sf_res = sf_engine.play(board, chess.engine.Limit(time=sf_movetime_sec))
                    break
                except chess.engine.EngineTerminatedError:
                    if restart_engine is None or restarts >= max_engine_restarts:
                        raise
                    restarts += 1
                    sf_engine = restart_engine()
            move = sf_res.move
            if move is None or move not in board.legal_moves:
                move = next(iter(board.legal_moves))

        path_hashes.append(mcts.tt.board_hash(board))
        board.push(move)
        node = node.add_variation(move)
        plies += 1

    result_str, termination = strict_game_outcome(board)

    pgn_game.headers["Result"] = result_str
    if result_str == "1-0":
        score = 1.0 if model_is_white else 0.0
    elif result_str == "0-1":
        score = 0.0 if model_is_white else 1.0
    else:
        score = 0.5

    record = {
        "round": round_label,
        "opening_fen": opening_fen,
        "model_color": "white" if model_is_white else "black",
        "result": result_str,
        "model_score": score,
        "plies": plies,
        "termination": termination,
    }
    return score, pgn_game, record


def run_stockfish_match(
    model: nn.Module,
    *,
    output_dir: Path,
    device: torch.device,
    sf_games: int = 20,
    sf_elo: int = 1500,
    sf_nodes: int = 1,
    sf_loops: int | None = None,
    sf_movetime_ms: int = 50,
    sf_max_plies: int = DEFAULT_MATCH_MAX_PLIES,
    sf_batch_size: int = 16,
    sf_search_mode: str = "auto",
    sf_gumbel_m: int = 16,
    amp_dtype: str = "none",
    stockfish_path: str | None = None,
    positions: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Play color-balanced paired games against local Stockfish and compute Bradley-Terry Elo."""
    sf_bin = _find_stockfish_binary(stockfish_path)
    num_pairs = max(1, int(sf_games) // 2)
    opening_fens = _select_opening_fens(positions, num_pairs)

    is_looped = bool(getattr(model.config, "is_looped", False))
    eff_loops = (
        sf_loops
        if sf_loops is not None
        else (int(model.config.default_loops) if is_looped else None)
    )
    backend = PyTorchInferenceBackend(
        model,
        device=device,
        num_loops=eff_loops,
        amp_dtype=amp_dtype,
    )
    mcts = BatchedMCTSEngine(
        backend=backend,
        config=MCTSConfig(
            nodes=max(1, int(sf_nodes)),
            batch_size=max(1, int(sf_batch_size)),
            search_mode=sf_search_mode,  # type: ignore[arg-type]
            gumbel_m=max(1, int(sf_gumbel_m)),
            gumbel_noise=False,
            seed=seed,
        ),
    )

    sf_engine = chess.engine.SimpleEngine.popen_uci(sf_bin)
    engine_holder: list[chess.engine.SimpleEngine] = [sf_engine]
    try:
        sf_id = sf_engine.id.get("name", "Stockfish")
        elo_opt = sf_engine.options.get("UCI_Elo")
        clamped_elo = int(sf_elo)
        if elo_opt is not None:
            if elo_opt.min is not None:
                clamped_elo = max(int(elo_opt.min), clamped_elo)
            if elo_opt.max is not None:
                clamped_elo = min(int(elo_opt.max), clamped_elo)

        config_opts: dict[str, Any] = {"Threads": 1, "Hash": 16}
        if "UCI_LimitStrength" in sf_engine.options:
            config_opts["UCI_LimitStrength"] = True
        if "UCI_Elo" in sf_engine.options:
            config_opts["UCI_Elo"] = clamped_elo
        sf_engine.configure(config_opts)

        def _restart_sf_engine() -> chess.engine.SimpleEngine:
            old_eng = engine_holder[0]
            try:
                old_eng.close()
            except (chess.engine.EngineError, OSError):
                pass
            new_eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
            new_eng.configure(config_opts)
            engine_holder[0] = new_eng
            return new_eng

        model_label = f"ChessFM-v2-{model.config.name}" + (
            f"-R{eff_loops}" if eff_loops is not None else ""
        )
        sf_label = f"{sf_id} (Elo {clamped_elo})"
        sf_movetime_sec = max(0.005, float(sf_movetime_ms) / 1000.0)

        wins = 0
        draws = 0
        losses = 0
        white_score = 0.0
        black_score = 0.0
        pentanomial = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
        pgn_games: list[chess.pgn.Game] = []
        game_records: list[dict[str, Any]] = []

        t0 = time.perf_counter()
        for pair_idx, fen in enumerate(opening_fens):
            score_w, pgn_w, rec_w = _play_single_match_game(
                mcts,
                engine_holder[0],
                opening_fen=fen,
                model_is_white=True,
                sf_movetime_sec=sf_movetime_sec,
                max_plies=sf_max_plies,
                model_name=model_label,
                sf_name=sf_label,
                round_label=f"{pair_idx + 1}.1",
                restart_engine=_restart_sf_engine,
            )
            score_b, pgn_b, rec_b = _play_single_match_game(
                mcts,
                engine_holder[0],
                opening_fen=fen,
                model_is_white=False,
                sf_movetime_sec=sf_movetime_sec,
                max_plies=sf_max_plies,
                model_name=model_label,
                sf_name=sf_label,
                round_label=f"{pair_idx + 1}.2",
                restart_engine=_restart_sf_engine,
            )

            pgn_games.extend([pgn_w, pgn_b])
            game_records.extend([rec_w, rec_b])
            white_score += score_w
            black_score += score_b

            for sc in (score_w, score_b):
                if sc == 1.0:
                    wins += 1
                elif sc == 0.5:
                    draws += 1
                else:
                    losses += 1

            pair_sum = score_w + score_b
            if pair_sum == 0.0:
                pentanomial["LL"] += 1
            elif pair_sum == 0.5:
                pentanomial["LD"] += 1
            elif pair_sum == 1.0:
                pentanomial["WL_DD"] += 1
            elif pair_sum == 1.5:
                pentanomial["WD"] += 1
            else:
                pentanomial["WW"] += 1

        elapsed = max(1e-6, time.perf_counter() - t0)
    finally:
        active_eng = engine_holder[0]
        try:
            active_eng.quit()
        except (chess.engine.EngineError, OSError):
            try:
                active_eng.close()
            except (chess.engine.EngineError, OSError):
                pass

    pgn_path = output_dir / "stockfish_match.pgn"
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    with pgn_path.open("w", encoding="utf-8") as fh:
        for game in pgn_games:
            exporter = chess.pgn.FileExporter(fh)
            game.accept(exporter)
            fh.write("\n\n")

    opp_result = OpponentMatchResult.from_pentanomial(
        opponent=f"sf_uci_{clamped_elo}",
        anchor_elo=float(clamped_elo),
        ll=pentanomial["LL"],
        ld=pentanomial["LD"],
        dd_wl=pentanomial["WL_DD"],
        wd=pentanomial["WD"],
        ww=pentanomial["WW"],
    )
    bt_estimate = estimate_bradley_terry_elo([opp_result], n_bootstrap=1000, seed=seed)

    total_games = num_pairs * 2
    termination_counts = summarize_terminations(r["termination"] for r in game_records)
    return {
        "stockfish_binary": sf_bin,
        "stockfish_id": sf_id,
        "requested_sf_elo": int(sf_elo),
        "effective_sf_elo": clamped_elo,
        "sf_max_plies": int(sf_max_plies),
        "strict_fide_termination": True,
        "model_nodes": max(1, int(sf_nodes)),
        "model_batch_size": max(1, int(sf_batch_size)),
        "model_search_mode": sf_search_mode,
        "model_gumbel_m": max(1, int(sf_gumbel_m)),
        "amp_dtype": backend.amp_dtype,
        "model_loops": eff_loops,
        "num_pairs": num_pairs,
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": round(wins + 0.5 * draws, 4),
        "score_rate": round((wins + 0.5 * draws) / total_games, 6),
        "white_score": round(white_score, 4),
        "black_score": round(black_score, 4),
        "pentanomial": pentanomial,
        "termination_counts": termination_counts,
        "bradley_terry": bt_estimate.to_dict(),
        "elapsed_sec": round(elapsed, 3),
        "pgn_path": str(pgn_path),
        "games": game_records,
    }


def run_multi_anchor_stockfish_match(
    model: nn.Module,
    *,
    output_dir: Path,
    device: torch.device,
    sf_elos: list[int],
    sf_games: int = 20,
    sf_nodes: int = 1,
    sf_loops: int | None = None,
    sf_movetime_ms: int = 50,
    sf_max_plies: int = DEFAULT_MATCH_MAX_PLIES,
    sf_batch_size: int = 16,
    sf_search_mode: str = "auto",
    sf_gumbel_m: int = 16,
    amp_dtype: str = "none",
    stockfish_path: str | None = None,
    positions: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Play paired matches across multiple Stockfish UCI_Elo anchors and compute pooled BT Elo."""
    if not sf_elos:
        raise ValueError("sf_elos must contain at least one anchor rating.")
    per_anchor: list[dict[str, Any]] = []
    opp_results: list[OpponentMatchResult] = []
    total_wins = 0
    total_draws = 0
    total_losses = 0
    total_games = 0
    total_white = 0.0
    total_black = 0.0
    pooled_pent = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    pooled_terms: dict[str, int] = {}
    total_elapsed = 0.0

    for idx, elo in enumerate(sf_elos):
        anchor_dir = output_dir / f"sf_elo_{int(elo)}"
        rep = run_stockfish_match(
            model,
            output_dir=anchor_dir,
            device=device,
            sf_games=sf_games,
            sf_elo=int(elo),
            sf_nodes=sf_nodes,
            sf_loops=sf_loops,
            sf_movetime_ms=sf_movetime_ms,
            sf_max_plies=sf_max_plies,
            sf_batch_size=sf_batch_size,
            sf_search_mode=sf_search_mode,
            sf_gumbel_m=sf_gumbel_m,
            amp_dtype=amp_dtype,
            stockfish_path=stockfish_path,
            positions=positions,
            seed=seed + idx,
        )
        _write_json(anchor_dir / "stockfish_match.json", rep)
        per_anchor.append(rep)
        pent = rep["pentanomial"]
        opp_results.append(
            OpponentMatchResult.from_pentanomial(
                opponent=f"sf_uci_{rep['effective_sf_elo']}",
                anchor_elo=float(rep["effective_sf_elo"]),
                ll=int(pent["LL"]),
                ld=int(pent["LD"]),
                dd_wl=int(pent["WL_DD"]),
                wd=int(pent["WD"]),
                ww=int(pent["WW"]),
            )
        )
        total_wins += int(rep["wins"])
        total_draws += int(rep["draws"])
        total_losses += int(rep["losses"])
        total_games += int(rep["total_games"])
        total_white += float(rep["white_score"])
        total_black += float(rep["black_score"])
        total_elapsed += float(rep["elapsed_sec"])
        for k in pooled_pent:
            pooled_pent[k] += int(pent[k])
        for term, cnt in rep.get("termination_counts", {}).items():
            pooled_terms[term] = pooled_terms.get(term, 0) + int(cnt)

    pooled_bt = estimate_bradley_terry_elo(opp_results, n_bootstrap=2000, seed=seed)
    first = per_anchor[0]
    return {
        "stockfish_binary": first["stockfish_binary"],
        "stockfish_id": first["stockfish_id"],
        "requested_sf_elos": [int(e) for e in sf_elos],
        "effective_sf_elos": [int(r["effective_sf_elo"]) for r in per_anchor],
        "effective_sf_elo": int(per_anchor[-1]["effective_sf_elo"]),
        "sf_max_plies": int(sf_max_plies),
        "strict_fide_termination": True,
        "model_nodes": first["model_nodes"],
        "model_batch_size": first.get("model_batch_size", sf_batch_size),
        "model_search_mode": first.get("model_search_mode", sf_search_mode),
        "model_gumbel_m": first.get("model_gumbel_m", sf_gumbel_m),
        "amp_dtype": first.get("amp_dtype", amp_dtype),
        "model_loops": first["model_loops"],
        "total_games": total_games,
        "wins": total_wins,
        "draws": total_draws,
        "losses": total_losses,
        "score": round(total_wins + 0.5 * total_draws, 4),
        "score_rate": round((total_wins + 0.5 * total_draws) / max(1, total_games), 6),
        "white_score": round(total_white, 4),
        "black_score": round(total_black, 4),
        "pentanomial": pooled_pent,
        "termination_counts": dict(sorted(pooled_terms.items())),
        "bradley_terry": pooled_bt.to_dict(),
        "elapsed_sec": round(total_elapsed, 3),
        "pgn_path": str(first["pgn_path"]),
        "per_anchor": [
            {
                "requested_sf_elo": r["requested_sf_elo"],
                "effective_sf_elo": r["effective_sf_elo"],
                "total_games": r["total_games"],
                "wins": r["wins"],
                "draws": r["draws"],
                "losses": r["losses"],
                "score": r["score"],
                "score_rate": r["score_rate"],
                "white_score": r["white_score"],
                "black_score": r["black_score"],
                "pentanomial": r["pentanomial"],
                "termination_counts": r.get("termination_counts", {}),
                "single_anchor_bt": r["bradley_terry"],
                "pgn_path": r["pgn_path"],
            }
            for r in per_anchor
        ],
    }


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChessFM v2 Stage D Evaluation, Gate K6, E7 Loop Extrapolation, SF Match & Looped Interp."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to .safetensors or .pt ChessTransformer checkpoint",
    )
    parser.add_argument(
        "--preset",
        type=str,
        required=True,
        help="ChessTransformer preset name (e.g., loop_50m, scale_50m, loop_tiny_test, tiny_test)",
    )
    parser.add_argument(
        "--looped",
        action="store_true",
        help="Instantiate LoopChessTransformer (auto-enabled for looped presets)",
    )
    parser.add_argument(
        "--loop-regime",
        type=str,
        default=None,
        help="Optional loop regime override (ouro_halt, huginn_dory, mor_expert_choice, uploop_loopres)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for Stage D JSON reports and PGNs",
    )
    parser.add_argument(
        "--eval-data",
        type=Path,
        default=Path("data_generation/eval_benchmark_200.jsonl"),
        help="Evaluation benchmark JSONL file (default: data_generation/eval_benchmark_200.jsonl)",
    )
    parser.add_argument(
        "--loops",
        type=str,
        default="1,2,4,8,16,32,64",
        help="Comma-separated test-time loop counts for E7 extrapolation (default: 1,2,4,8,16,32,64)",
    )
    parser.add_argument("--run-e7", action="store_true", help="Run E7 test-time loop extrapolation")
    parser.add_argument(
        "--run-interp",
        action="store_true",
        help="Run real-weight Looped Mechanistic Interpretability (INTERP #5-v2, #6-v2, #7a-c-v2)",
    )
    parser.add_argument(
        "--run-sf-match",
        action="store_true",
        help="Run paired color-balanced Stockfish match with pentanomial Bradley-Terry Elo",
    )
    parser.add_argument(
        "--sf-games",
        type=int,
        default=20,
        help="Total number of paired Stockfish games (rounded down to even pairs, min 2)",
    )
    parser.add_argument(
        "--sf-elo",
        type=int,
        default=1500,
        help="Stockfish UCI_Elo anchor rating (default: 1500)",
    )
    parser.add_argument(
        "--sf-elos",
        type=str,
        default=None,
        help="Optional comma-separated multi-anchor Stockfish UCI_Elo list (e.g. '1500,1800,2100,2400')",
    )
    parser.add_argument(
        "--val-shard",
        type=Path,
        default=None,
        help="Optional ChessPos64 val_shard.bin for large-N held-out E7 loop extrapolation",
    )
    parser.add_argument(
        "--val-shard-max-positions",
        type=int,
        default=2048,
        help="Max positions to evaluate from --val-shard (default: 2048)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--ref-logits",
        type=Path,
        default=None,
        help="Optional JAX/PyTorch reference logits JSON for Gate K6 KL < 1e-5 parity check",
    )

    # Optional fine-grained controls
    parser.add_argument(
        "--max-eval-positions",
        type=int,
        default=None,
        help="Optional cap on evaluation positions loaded from --eval-data",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size for E7 evaluation (default: 32)",
    )
    parser.add_argument(
        "--interp-loops",
        type=int,
        default=8,
        help="Number of recurrent loops for Looped Mech Interp trajectory (default: 8)",
    )
    parser.add_argument(
        "--interp-max-positions",
        type=int,
        default=16,
        help="Max positions per quiet/sharp group for Looped Mech Interp (default: 16)",
    )
    parser.add_argument(
        "--jacobian-probes",
        type=int,
        default=8,
        help="Number of Hutchinson Rademacher probes for INTERP #6-v2 (default: 8)",
    )
    parser.add_argument(
        "--jacobian-method",
        choices=("autograd", "finite_diff"),
        default="autograd",
        help="Jacobian estimation method for INTERP #6-v2 (default: autograd)",
    )
    parser.add_argument(
        "--sf-loops",
        type=int,
        default=None,
        help="Recurrent loop count R for Stockfish match (defaults to model default_loops)",
    )
    parser.add_argument(
        "--sf-nodes",
        type=int,
        default=1,
        help="MCTS node budget per move during Stockfish match (default: 1 = 0-search)",
    )
    parser.add_argument(
        "--sf-movetime-ms",
        type=int,
        default=50,
        help="Stockfish movetime per move in milliseconds (default: 50)",
    )
    parser.add_argument(
        "--sf-max-plies",
        type=int,
        default=DEFAULT_MATCH_MAX_PLIES,
        help=f"Maximum plies per match game before draw adjudication (default: {DEFAULT_MATCH_MAX_PLIES})",
    )
    parser.add_argument(
        "--sf-batch-size",
        type=int,
        default=16,
        help="MCTS neural evaluation batch size during Stockfish match (default: 16)",
    )
    parser.add_argument(
        "--sf-search-mode",
        choices=("auto", "gumbel", "puct"),
        default="auto",
        help="MCTS search mode during Stockfish match (default: auto)",
    )
    parser.add_argument(
        "--sf-gumbel-m",
        type=int,
        default=16,
        help="Top-m root candidates for Gumbel Sequential Halving during Stockfish match (default: 16)",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("none", "fp16", "bf16"),
        default="none",
        help="Mixed precision autocast dtype on CUDA for Stockfish match inference (default: none)",
    )
    parser.add_argument(
        "--stockfish-path",
        type=str,
        default=None,
        help="Optional explicit path to Stockfish binary",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run requested Stage D evaluation & interpretability stages and write summary JSON."""
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_torch_device(args.device)

    model = load_chess_transformer_checkpoint(
        args.checkpoint,
        preset=args.preset,
        looped=args.looped,
        loop_regime=args.loop_regime,
        device=device,
        strict=True,
    )
    is_looped = bool(getattr(model.config, "is_looped", False))

    artifacts: dict[str, str] = {}

    # Always run Gate K6 checkpoint + optional reference logits check
    gate_k6 = run_gate_k6_check(
        model,
        checkpoint_path=args.checkpoint,
        preset=args.preset,
        device=device,
        ref_logits_path=args.ref_logits,
    )
    gate_k6_path = _write_json(output_dir / "gate_k6_report.json", gate_k6)
    artifacts["gate_k6_report"] = str(gate_k6_path)

    positions: list[dict[str, Any]] | None = None
    if args.run_e7 or args.run_interp or (args.run_sf_match and args.eval_data.is_file()):
        if args.run_e7 or args.run_interp:
            positions = load_eval_positions(
                args.eval_data,
                max_positions=args.max_eval_positions,
            )
        elif args.eval_data.is_file():
            positions = load_eval_positions(
                args.eval_data,
                max_positions=args.max_eval_positions,
            )

    e7_report: dict[str, Any] | None = None
    if args.run_e7:
        assert positions is not None
        loop_counts = parse_loop_list(args.loops)
        e7_report = run_e7_loop_extrapolation(
            model,
            positions,
            loops=loop_counts,
            device=device,
            batch_size=args.batch_size,
        )
        e7_path = _write_json(output_dir / "e7_loop_extrapolation.json", e7_report)
        artifacts["e7_loop_extrapolation"] = str(e7_path)

    e7_val_shard_report: dict[str, Any] | None = None
    if args.val_shard is not None:
        loop_counts = parse_loop_list(args.loops)
        e7_val_shard_report = run_e7_val_shard_extrapolation(
            model,
            args.val_shard,
            loops=loop_counts,
            device=device,
            max_positions=args.val_shard_max_positions,
            batch_size=max(32, args.batch_size),
        )
        e7_vs_path = _write_json(output_dir / "e7_val_shard.json", e7_val_shard_report)
        artifacts["e7_val_shard"] = str(e7_vs_path)

    interp_report: dict[str, Any] | None = None
    if args.run_interp:
        assert positions is not None
        interp_report = run_loop_interp_v2(
            model,
            positions,
            device=device,
            num_loops=args.interp_loops,
            max_per_group=args.interp_max_positions,
            jacobian_probes=args.jacobian_probes,
            jacobian_method=args.jacobian_method,
            seed=args.seed,
        )
        interp_path = _write_json(output_dir / "loop_interp_v2.json", interp_report)
        artifacts["loop_interp_v2"] = str(interp_path)

    sf_report: dict[str, Any] | None = None
    if args.run_sf_match:
        if args.sf_elos:
            sf_elo_list = parse_loop_list(args.sf_elos)
            sf_report = run_multi_anchor_stockfish_match(
                model,
                output_dir=output_dir,
                device=device,
                sf_elos=sf_elo_list,
                sf_games=args.sf_games,
                sf_nodes=args.sf_nodes,
                sf_loops=args.sf_loops,
                sf_movetime_ms=args.sf_movetime_ms,
                sf_max_plies=args.sf_max_plies,
                sf_batch_size=args.sf_batch_size,
                sf_search_mode=args.sf_search_mode,
                sf_gumbel_m=args.sf_gumbel_m,
                amp_dtype=args.amp_dtype,
                stockfish_path=args.stockfish_path,
                positions=positions,
                seed=args.seed,
            )
        else:
            sf_report = run_stockfish_match(
                model,
                output_dir=output_dir,
                device=device,
                sf_games=args.sf_games,
                sf_elo=args.sf_elo,
                sf_nodes=args.sf_nodes,
                sf_loops=args.sf_loops,
                sf_movetime_ms=args.sf_movetime_ms,
                sf_max_plies=args.sf_max_plies,
                sf_batch_size=args.sf_batch_size,
                sf_search_mode=args.sf_search_mode,
                sf_gumbel_m=args.sf_gumbel_m,
                amp_dtype=args.amp_dtype,
                stockfish_path=args.stockfish_path,
                positions=positions,
                seed=args.seed,
            )
        sf_path = _write_json(output_dir / "stockfish_match.json", sf_report)
        artifacts["stockfish_match"] = str(sf_path)
        artifacts["stockfish_match_pgn"] = sf_report["pgn_path"]

    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "preset": args.preset,
        "is_looped": is_looped,
        "loop_regime": getattr(model.config, "loop_regime", "none"),
        "device": str(device),
        "amp_dtype": args.amp_dtype,
        "param_count": gate_k6["param_count"],
        "gate_k6": gate_k6,
        "e7_summary": (
            {
                "num_evaluated_positions": e7_report["num_evaluated_positions"],
                "evaluated_loops": e7_report["evaluated_loops"],
                "top1_by_loop": {k: v["top1_acc"] for k, v in e7_report["results_by_loop"].items()},
                "nll_by_loop": {
                    k: v["mean_policy_nll"] for k, v in e7_report["results_by_loop"].items()
                },
            }
            if e7_report is not None
            else None
        ),
        "e7_val_shard_summary": (
            {
                "num_evaluated_positions": e7_val_shard_report["num_evaluated_positions"],
                "mean_search_depth": e7_val_shard_report["mean_search_depth"],
                "evaluated_loops": e7_val_shard_report["evaluated_loops"],
                "top1_by_loop": {
                    k: v["top1_acc"] for k, v in e7_val_shard_report["results_by_loop"].items()
                },
                "nll_by_loop": {
                    k: v["mean_policy_nll"]
                    for k, v in e7_val_shard_report["results_by_loop"].items()
                },
                "wdl_acc_by_loop": {
                    k: v["wdl_acc"] for k, v in e7_val_shard_report["results_by_loop"].items()
                },
                "halt_depth_by_loop": {
                    k: v["mean_halt_depth"]
                    for k, v in e7_val_shard_report["results_by_loop"].items()
                },
            }
            if e7_val_shard_report is not None
            else None
        ),
        "interp_summary": (
            {
                "skipped": interp_report.get("skipped", False),
                "loop_regime": interp_report.get("loop_regime"),
                "transport_regime": (
                    interp_report["interp_6_v2"]["transport_regime"]["regime"]
                    if not interp_report.get("skipped")
                    else None
                ),
                "mean_r_complete": (
                    interp_report["interp_7b_v2"]["mean_r_complete"]
                    if not interp_report.get("skipped")
                    else None
                ),
                "primary_alignment_pooled_auroc": (
                    interp_report["interp_7c_v2"]["primary_alignment"]["pooled_auroc"]
                    if not interp_report.get("skipped")
                    else None
                ),
            }
            if interp_report is not None
            else None
        ),
        "stockfish_match_summary": (
            {
                "effective_sf_elo": sf_report["effective_sf_elo"],
                "effective_sf_elos": sf_report.get("effective_sf_elos"),
                "sf_max_plies": sf_report.get("sf_max_plies"),
                "strict_fide_termination": sf_report.get("strict_fide_termination", True),
                "total_games": sf_report["total_games"],
                "wins": sf_report["wins"],
                "draws": sf_report["draws"],
                "losses": sf_report["losses"],
                "pentanomial": sf_report["pentanomial"],
                "termination_counts": sf_report.get("termination_counts"),
                "bradley_terry": sf_report["bradley_terry"],
            }
            if sf_report is not None
            else None
        ),
        "artifacts": artifacts,
    }

    summary_path = _write_json(output_dir / "stage_d_summary.json", summary)
    summary["summary_path"] = str(summary_path)
    print(json.dumps(_sanitize_json(summary), indent=2))
    return summary


if __name__ == "__main__":
    main()
