#!/usr/bin/env python3
"""INTERP #28 Local CPU Runner ($0.00): Localized Disagreement & Grafted Policy-Head KL Blunder Oracle.

Evaluates the Localization Hypothesis from INTERP #27 on the EXACT SAME stratified live positions
(500 unique 50M Arm A FEN4s + 400 unique 1M Arm A FEN4s, selected via
``select_stratified_unique_arm_a_records(..., seed=27)``) using cached Stockfish 17.1 d=10 evals
from ``results/phase20_interp26/cache/`` and ``results/phase19_interp25/cache/``.

Computes 10 signals per position for both:
  - 50M: ``Dense-58M L12 -> Loop-50M r4`` (linear blend ``alpha=0.6``, rolled out ``r4..r8 + coda``)
  - 1M:  ``Dense-58M L12 -> Loop-1M r8`` (norm-preserving SLERP ``alpha=0.4``, ``coda``)
plus ``haar_101_rotation`` negative controls, caches per-FEN4 signals to
``results/phase20_interp28/cache/``, and writes sanitized, zero-devbox-path, zero-NaN JSON reports:
  - ``results/phase20_interp28/interp28_report.json``
  - ``results/phase20_interp28/interp28_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    MATCH_1_ID as MATCH1M_1_ID,
)
from chessfm.interp.interp25 import (
    PlatosPlyRecord,
    build_match_ply_records,
    parse_match_pgn_and_telemetry,
)
from chessfm.interp.interp26 import (
    MATCH50M_1_ID,
    build_50m_ply_records,
    parse_50m_match_pgn_and_telemetry,
)
from chessfm.interp.interp27 import (
    apply_procrustes_map,
    select_stratified_unique_arm_a_records,
)
from chessfm.interp.interp28 import (
    build_compact_interp28_summary,
    canonical_move_squares,
    compute_localized_disagreement_batch,
    compute_policy_divergence_metrics,
    run_interp28_analysis,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.zero_grad_lab import slerp_preserve_norm

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase20_interp28"
CACHE_DIR = OUT_DIR / "cache"

RAW_50M_DIR = (
    REPO_ROOT
    / "results"
    / "phase20_kaggle_cpu"
    / "platos_key_50m_h2h"
    / "p17_interp22b_platos_key_50m_h2h_results"
)
RAW_1M_DIR = (
    REPO_ROOT
    / "results"
    / "phase19_kaggle_cpu"
    / "raw_interp22a_platos_key_1m_h2h"
    / "p17_interp22a_platos_key_1m_h2h_results"
)

SF50_CACHE = REPO_ROOT / "results" / "phase20_interp26" / "cache" / "sf171_d10_fen4_cache.json"
R8_50_CACHE = REPO_ROOT / "results" / "phase20_interp26" / "cache" / "loop50m_native_r8_cache.json"
SF1_CACHE = REPO_ROOT / "results" / "phase19_interp25" / "cache" / "sf171_d10_fen4_cache.json"

CKPT_DONOR_50M = REPO_ROOT / "checkpoints" / "prod_scale_50m" / "scale_50m.safetensors"
CKPT_LOOP_50M = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
CKPT_LOOP_1M = REPO_ROOT / "checkpoints" / "prod_loop_1m" / "loop_1m.safetensors"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_for_json(payload), indent=2, allow_nan=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _extract_donor_l12(donor_model: Any, x: Any) -> np.ndarray:
    import torch

    with torch.inference_mode():
        h = donor_model.embedder(x)
        for i in range(12):
            out = donor_model.blocks[i](h)
            h = out[0] if isinstance(out, tuple) else out
    return h.numpy().astype(np.float64)


def _compute_or_load_scale_signals(
    *,
    records: list[PlatosPlyRecord],
    cache_path: Path,
    recipient_kind: str,
    recipient_ckpt: Path,
    graft_loop: int,
    total_loops: int,
    blend_mode: str,
    alpha: float,
    transforms_npz: Path,
    donor_model: Any,
    donor_cache: dict[str, np.ndarray],
    batch_size: int = 16,
    num_threads: int = 2,
) -> dict[str, dict[str, float]]:
    """Compute or load cached localized latent + grafted policy-head signals for ``records``."""
    cache: dict[str, dict[str, float]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            cache[str(k)] = {str(mk): float(mv) for mk, mv in v.items()}

    todo = [rec for rec in records if rec.pre_fen4 not in cache]
    print(
        f"[INTERP #28] Signals ({recipient_kind}, {blend_mode} a={alpha}, r{graft_loop}->r{total_loops}): "
        f"{len(records)} unique FEN4s (cache_hits={len(records) - len(todo)}, to_eval={len(todo)})",
        flush=True,
    )
    if not todo:
        return {rec.pre_fen4: cache[rec.pre_fen4] for rec in records}

    import torch
    from safetensors.torch import load_file

    from chessfm.chess_transformer.board_encoding import encode_fen_mode0
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.looped_model import LoopChessTransformer

    torch.set_num_threads(int(num_threads))
    recip_model = LoopChessTransformer(get_config(recipient_kind))
    recip_model.load_state_dict(load_file(str(recipient_ckpt)))
    recip_model.eval()

    npz = np.load(transforms_npz)
    platos_mu_d = np.asarray(npz["platos_mu_donor"], dtype=np.float64)
    platos_mu_r = np.asarray(npz["platos_mu_recipient"], dtype=np.float64)
    platos_rot = np.asarray(npz["platos_rotation"], dtype=np.float64)
    platos_scale = float(np.asarray(npz["platos_scale"], dtype=np.float64).reshape(-1)[0])

    haar_mu_d = np.asarray(npz["haar_101_mu_donor"], dtype=np.float64)
    haar_mu_r = np.asarray(npz["haar_101_mu_recipient"], dtype=np.float64)
    haar_rot = np.asarray(npz["haar_101_rotation"], dtype=np.float64)
    haar_scale = float(np.asarray(npz["haar_101_scale"], dtype=np.float64).reshape(-1)[0])

    t0 = time.perf_counter()
    done = 0
    for start in range(0, len(todo), batch_size):
        batch_recs = todo[start : start + batch_size]
        bsz = len(batch_recs)
        fens = [f"{r.pre_fen4} 0 1" for r in batch_recs]
        x = torch.from_numpy(np.stack([encode_fen_mode0(f, flip_if_black=True) for f in fens]))

        # Reuse donor L12 states across 50M/1M if a FEN4 overlaps
        missing_idx = [i for i, r in enumerate(batch_recs) if r.pre_fen4 not in donor_cache]
        if missing_idx:
            x_miss = x[missing_idx]
            h_d_miss = _extract_donor_l12(donor_model, x_miss)
            for j, orig_i in enumerate(missing_idx):
                donor_cache[batch_recs[orig_i].pre_fen4] = h_d_miss[j]
        h_d = np.stack([donor_cache[r.pre_fen4] for r in batch_recs], axis=0)

        # Recipient forward pass to graft_loop
        with torch.inference_mode():
            e = recip_model.forward_prelude(x)
            h = e
            for loop_i in range(int(graft_loop)):
                h = recip_model.forward_core_step(h, e, loop_idx=loop_i)
            h_r_np = h.numpy().astype(np.float64)

        # Localized per-square disagreement (Procrustes + Haar)
        move_sqs = [
            canonical_move_squares(f, r.native_move_uci, flip_if_black=True)
            for f, r in zip(fens, batch_recs, strict=True)
        ]
        loc_plat = compute_localized_disagreement_batch(
            h_d,
            h_r_np,
            mu_donor=platos_mu_d,
            mu_recipient=platos_mu_r,
            rotation=platos_rot,
            scale=platos_scale,
            move_squares=move_sqs,
            top_k=4,
        )
        loc_haar = compute_localized_disagreement_batch(
            h_d,
            h_r_np,
            mu_donor=haar_mu_d,
            mu_recipient=haar_mu_r,
            rotation=haar_rot,
            scale=haar_scale,
            move_squares=move_sqs,
            top_k=4,
        )

        # Build blended states for Procrustes and Haar
        mapped_plat = apply_procrustes_map(
            h_d,
            mu_donor=platos_mu_d,
            mu_recipient=platos_mu_r,
            rotation=platos_rot,
            scale=platos_scale,
        )
        mapped_haar = apply_procrustes_map(
            h_d,
            mu_donor=haar_mu_d,
            mu_recipient=haar_mu_r,
            rotation=haar_rot,
            scale=haar_scale,
        )

        if blend_mode == "linear":
            h_plat_np = ((1.0 - alpha) * h_r_np + alpha * mapped_plat).astype(np.float32)
            h_haar_np = ((1.0 - alpha) * h_r_np + alpha * mapped_haar).astype(np.float32)
        elif blend_mode == "slerp":
            h_plat_np, _ = slerp_preserve_norm(
                h_r_np.astype(np.float32), mapped_plat.astype(np.float32), alpha=alpha
            )
            h_haar_np, _ = slerp_preserve_norm(
                h_r_np.astype(np.float32), mapped_haar.astype(np.float32), alpha=alpha
            )
        else:
            raise ValueError(f"Unsupported blend_mode: {blend_mode!r}")

        # Roll out native + Procrustes + Haar in a single stacked batch for BLAS efficiency
        with torch.inference_mode():
            h_stack = torch.cat(
                [h, torch.from_numpy(h_plat_np), torch.from_numpy(h_haar_np)], dim=0
            )
            e_stack = torch.cat([e, e, e], dim=0)
            for loop_i in range(int(graft_loop), int(total_loops)):
                h_stack = recip_model.forward_core_step(h_stack, e_stack, loop_idx=loop_i)
            pol_stack = recip_model.forward_coda(h_stack)["policy_logits"].numpy()

        pol_nat = pol_stack[:bsz]
        pol_plat = pol_stack[bsz : 2 * bsz]
        pol_haar = pol_stack[2 * bsz :]

        for i, rec in enumerate(batch_recs):
            board = chess.Board(fens[i])
            div_plat = compute_policy_divergence_metrics(
                pol_nat[i], pol_plat[i], board, rec.native_move_uci, flipped=True
            )
            div_haar = compute_policy_divergence_metrics(
                pol_nat[i], pol_haar[i], board, rec.native_move_uci, flipped=True
            )
            cache[rec.pre_fen4] = {
                "d_plat_global": float(loc_plat["d_global"][i]),
                "d_plat_max": float(loc_plat["d_max"][i]),
                "d_plat_top4": float(loc_plat["d_top4"][i]),
                "d_plat_move_sq": float(loc_plat["d_move_sq"][i]),
                "d_haar_global": float(loc_haar["d_global"][i]),
                "d_haar_max": float(loc_haar["d_max"][i]),
                "d_haar_top4": float(loc_haar["d_top4"][i]),
                "d_haar_move_sq": float(loc_haar["d_move_sq"][i]),
                "kl_graft_native": float(div_plat["kl_graft_native"]),
                "js_graft_native": float(div_plat["js_graft_native"]),
                "graft_reject_prob": float(div_plat["graft_reject_prob"]),
                "kl_haar_native": float(div_haar["kl_graft_native"]),
                "js_haar_native": float(div_haar["js_graft_native"]),
                "haar_reject_prob": float(div_haar["graft_reject_prob"]),
                "policy_entropy_recomputed": float(div_plat["policy_entropy_recomputed"]),
            }

        done += bsz
        if done % (batch_size * 2) == 0 or done == len(todo):
            _atomic_write_json(cache_path, cache)
            el = time.perf_counter() - t0
            rate = done / max(el, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(
                f"[INTERP #28] {recipient_kind} {done}/{len(todo)} "
                f"({rate:.2f} pos/s, el={el:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {rec.pre_fen4: cache[rec.pre_fen4] for rec in records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #28 ($0.00 local CPU)")
    parser.add_argument("--max-50m", type=int, default=500)
    parser.add_argument("--max-1m", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--sample-seed", type=int, default=27, help="Matches INTERP #27 cohort")
    parser.add_argument("--seed", type=int, default=28)
    args = parser.parse_args()

    t_start = time.perf_counter()

    # 1. Load cached SF 17.1 d=10 & native Loop-50M R=8 policy caches
    sf50 = json.loads(SF50_CACHE.read_text(encoding="utf-8"))
    r8_50 = json.loads(R8_50_CACHE.read_text(encoding="utf-8"))
    sf1 = json.loads(SF1_CACHE.read_text(encoding="utf-8"))

    # 2. Parse Match 1 (Procrustes Arm A) for 50M and 1M
    games_50m, tel_50m, _ = parse_50m_match_pgn_and_telemetry(
        RAW_50M_DIR / "match1_zg1a_linear_a06_vs_native.pgn",
        RAW_50M_DIR / "match1_zg1a_linear_a06_vs_native_plies.jsonl",
        match_id=MATCH50M_1_ID,
    )
    recs_50m, _ = build_50m_ply_records(games_50m, tel_50m, sf50, r8_50, match_id=MATCH50M_1_ID)

    games_1m, tel_1m, _ = parse_match_pgn_and_telemetry(
        RAW_1M_DIR / "match1_zg1b_entropy_slerp_vs_native.pgn",
        RAW_1M_DIR / "match1_zg1b_entropy_slerp_vs_native_plies.jsonl",
        match_id=MATCH1M_1_ID,
    )
    recs_1m, _ = build_match_ply_records(games_1m, tel_1m, sf1, match_id=MATCH1M_1_ID)

    # 3. Exact same proportional phase-stratified unique Arm A cohorts as INTERP #27
    sampled_50m = select_stratified_unique_arm_a_records(
        recs_50m, max_samples=args.max_50m, seed=args.sample_seed
    )
    sampled_1m = select_stratified_unique_arm_a_records(
        recs_1m, max_samples=args.max_1m, seed=args.sample_seed
    )

    cache_50m_path = CACHE_DIR / "localized_signals_50m_cache.json"
    cache_1m_path = CACHE_DIR / "localized_signals_1m_cache.json"

    need_donor = True
    if cache_50m_path.exists() and cache_1m_path.exists():
        c50 = json.loads(cache_50m_path.read_text(encoding="utf-8"))
        c1 = json.loads(cache_1m_path.read_text(encoding="utf-8"))
        if all(r.pre_fen4 in c50 for r in sampled_50m) and all(
            r.pre_fen4 in c1 for r in sampled_1m
        ):
            need_donor = False

    donor_model: Any = None
    if need_donor:
        import torch
        from safetensors.torch import load_file

        from chessfm.chess_transformer.config import get_config
        from chessfm.chess_transformer.model import ChessTransformer

        torch.set_num_threads(int(args.num_threads))
        donor_model = ChessTransformer(get_config("scale_50m"))
        donor_model.load_state_dict(load_file(str(CKPT_DONOR_50M)))
        donor_model.eval()

    donor_cache: dict[str, np.ndarray] = {}
    signals_50m = _compute_or_load_scale_signals(
        records=sampled_50m,
        cache_path=cache_50m_path,
        recipient_kind="loop_50m",
        recipient_ckpt=CKPT_LOOP_50M,
        graft_loop=4,
        total_loops=8,
        blend_mode="linear",
        alpha=0.6,
        transforms_npz=RAW_50M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        donor_cache=donor_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )
    signals_1m = _compute_or_load_scale_signals(
        records=sampled_1m,
        cache_path=cache_1m_path,
        recipient_kind="loop_1m",
        recipient_ckpt=CKPT_LOOP_1M,
        graft_loop=8,
        total_loops=8,
        blend_mode="slerp",
        alpha=0.4,
        transforms_npz=RAW_1M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        donor_cache=donor_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )

    # Parity verification against record policy_entropy & INTERP #27 global d_plat
    ent_diff_50m = max(
        abs(signals_50m[r.pre_fen4]["policy_entropy_recomputed"] - float(r.policy_entropy or 0.0))
        for r in sampled_50m
    )
    ent_diff_1m = max(
        abs(signals_1m[r.pre_fen4]["policy_entropy_recomputed"] - float(r.policy_entropy or 0.0))
        for r in sampled_1m
    )

    graft_config = {
        "scale_50m": {
            "donor": "Dense-58M L12",
            "recipient": "Loop-50M r4 -> r8 + coda",
            "blend_mode": "linear",
            "alpha": 0.6,
            "negative_control": "haar_101_rotation",
        },
        "scale_1m": {
            "donor": "Dense-58M L12",
            "recipient": "Loop-1M r8 + coda",
            "blend_mode": "slerp",
            "alpha": 0.4,
            "negative_control": "haar_101_rotation",
        },
        "parity_checks": {
            "max_abs_entropy_diff_50m": float(ent_diff_50m),
            "max_abs_entropy_diff_1m": float(ent_diff_1m),
        },
    }

    report = run_interp28_analysis(
        sampled_50m_records=sampled_50m,
        sampled_1m_records=sampled_1m,
        signals_50m_by_fen4=signals_50m,
        signals_1m_by_fen4=signals_1m,
        graft_config=graft_config,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    elapsed_sec = time.perf_counter() - t_start
    report["runtime"] = {
        "wall_sec": round(float(elapsed_sec), 2),
        "max_50m": int(args.max_50m),
        "max_1m": int(args.max_1m),
        "n_boot": int(args.n_boot),
        "sample_seed": int(args.sample_seed),
        "seed": int(args.seed),
    }
    summary = build_compact_interp28_summary(report)
    summary["runtime"] = report["runtime"]

    assert not verify_no_forbidden_paths(report), "Forbidden paths found in report"
    assert not verify_no_nan_inf(report), "NaN/Inf found in report"
    assert not verify_no_forbidden_paths(summary), "Forbidden paths found in summary"
    assert not verify_no_nan_inf(summary), "NaN/Inf found in summary"

    report_path = OUT_DIR / "interp28_report.json"
    summary_path = OUT_DIR / "interp28_summary.json"
    _atomic_write_json(report_path, report)
    _atomic_write_json(summary_path, summary)
    print(
        f"[INTERP #28] Done in {elapsed_sec:.1f}s -> {report_path.name}, {summary_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
