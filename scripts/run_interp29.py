#!/usr/bin/env python3
"""INTERP #29 Local CPU Runner ($0.00): Full-Population Out-of-Sample Validation & Mechanistic Decomposition.

Runs strict 5-fold opening-pair-level cross-validation (zero leakage) and Q1..Q4 mechanistic
decomposition of move-square Platonic gating (``d_plat_move_sq``) across the ENTIRE live
Procrustes override populations:
  - 50M Match 1 (``match1_zg1a_linear_a06_vs_native``, all 487 overrides / 50 opening pairs)
  - 1M Match 2 (``match2_random_gated_slerp_vs_native``, all 447 overrides / 50 opening pairs)
  - 1M Match 1 (``match1_zg1b_entropy_slerp_vs_native``, all 599 overrides / 50 opening pairs)

Reuses existing INTERP #28 per-FEN4 cache entries where available, computes remaining unique
override FEN4s on local CPU using only Donor ``Dense-58M L12`` + Recipient up to ``graft_loop``
(``Loop-50M r4`` / ``Loop-1M r8``), and writes sanitized zero-devbox-path, zero-NaN JSON reports:
  - ``results/phase21_interp29/interp29_report.json``
  - ``results/phase21_interp29/interp29_summary.json``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from chessfm.interp.interp24 import verify_no_forbidden_paths, verify_no_nan_inf
from chessfm.interp.interp25 import (
    MATCH_1_ID as MATCH1M_1_ID,
)
from chessfm.interp.interp25 import (
    MATCH_2_ID as MATCH1M_2_ID,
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
from chessfm.interp.interp28 import (
    canonical_move_squares,
    compute_localized_disagreement_batch,
)
from chessfm.interp.interp29 import (
    build_compact_interp29_summary,
    run_interp29_analysis,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase21_interp29"
CACHE_DIR = OUT_DIR / "cache"

INTERP28_CACHE_50M = (
    REPO_ROOT / "results" / "phase20_interp28" / "cache" / "localized_signals_50m_cache.json"
)
INTERP28_CACHE_1M = (
    REPO_ROOT / "results" / "phase20_interp28" / "cache" / "localized_signals_1m_cache.json"
)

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

REQUIRED_SIGNAL_KEYS = (
    "d_plat_global",
    "d_plat_max",
    "d_plat_top4",
    "d_plat_move_sq",
    "d_haar_global",
    "d_haar_max",
    "d_haar_top4",
    "d_haar_move_sq",
)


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


def _dedupe_override_records(records: list[PlatosPlyRecord]) -> list[PlatosPlyRecord]:
    """Return one representative record per unique ``pre_fen4`` (preserving deterministic order)."""
    seen: dict[str, PlatosPlyRecord] = {}
    for rec in records:
        if rec.pre_fen4 not in seen:
            seen[rec.pre_fen4] = rec
    return list(seen.values())


def _load_seed_cache(paths: list[Path]) -> dict[str, dict[str, float]]:
    cache: dict[str, dict[str, float]] = {}
    for p in paths:
        if not p.exists():
            continue
        raw = json.loads(p.read_text(encoding="utf-8"))
        for fen4, vals in raw.items():
            if all(k in vals for k in REQUIRED_SIGNAL_KEYS):
                cache[str(fen4)] = {k: float(vals[k]) for k in REQUIRED_SIGNAL_KEYS}
    return cache


def _compute_or_load_localized_signals(
    *,
    unique_records: list[PlatosPlyRecord],
    cache_path: Path,
    seed_cache_paths: list[Path],
    recipient_kind: str,
    recipient_ckpt: Path,
    graft_loop: int,
    transforms_npz: Path,
    donor_model: Any,
    donor_cache: dict[str, np.ndarray],
    batch_size: int = 16,
    num_threads: int = 2,
) -> dict[str, dict[str, float]]:
    """Compute or load cached localized Procrustes + Haar signals (no coda rollout needed)."""
    cache = _load_seed_cache([*seed_cache_paths, cache_path])
    todo = [rec for rec in unique_records if rec.pre_fen4 not in cache]
    print(
        f"[INTERP #29] Localized signals ({recipient_kind} r{graft_loop}): "
        f"{len(unique_records)} unique FEN4s (cache_hits={len(unique_records) - len(todo)}, to_eval={len(todo)})",
        flush=True,
    )
    if not todo:
        if not cache_path.exists():
            _atomic_write_json(cache_path, {r.pre_fen4: cache[r.pre_fen4] for r in unique_records})
        return {r.pre_fen4: cache[r.pre_fen4] for r in unique_records}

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

        missing_idx = [i for i, r in enumerate(batch_recs) if r.pre_fen4 not in donor_cache]
        if missing_idx:
            h_d_miss = _extract_donor_l12(donor_model, x[missing_idx])
            for j, orig_i in enumerate(missing_idx):
                donor_cache[batch_recs[orig_i].pre_fen4] = h_d_miss[j]
        h_d = np.stack([donor_cache[r.pre_fen4] for r in batch_recs], axis=0)

        with torch.inference_mode():
            e = recip_model.forward_prelude(x)
            h = e
            for loop_i in range(int(graft_loop)):
                h = recip_model.forward_core_step(h, e, loop_idx=loop_i)
            h_r_np = h.numpy().astype(np.float64)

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

        for i, rec in enumerate(batch_recs):
            cache[rec.pre_fen4] = {
                "d_plat_global": float(loc_plat["d_global"][i]),
                "d_plat_max": float(loc_plat["d_max"][i]),
                "d_plat_top4": float(loc_plat["d_top4"][i]),
                "d_plat_move_sq": float(loc_plat["d_move_sq"][i]),
                "d_haar_global": float(loc_haar["d_global"][i]),
                "d_haar_max": float(loc_haar["d_max"][i]),
                "d_haar_top4": float(loc_haar["d_top4"][i]),
                "d_haar_move_sq": float(loc_haar["d_move_sq"][i]),
            }

        done += bsz
        if done % (batch_size * 4) == 0 or done == len(todo):
            _atomic_write_json(cache_path, cache)
            el = time.perf_counter() - t0
            rate = done / max(el, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(
                f"[INTERP #29] {recipient_kind} {done}/{len(todo)} "
                f"({rate:.2f} pos/s, el={el:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {r.pre_fen4: cache[r.pre_fen4] for r in unique_records}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #29 ($0.00 local CPU)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    t_start = time.perf_counter()

    # 1. Load cached SF 17.1 d=10 & Loop-50M native caches
    sf50 = json.loads(SF50_CACHE.read_text(encoding="utf-8"))
    r8_50 = json.loads(R8_50_CACHE.read_text(encoding="utf-8"))
    sf1 = json.loads(SF1_CACHE.read_text(encoding="utf-8"))

    # 2. Parse ALL overrides for 50M M1, 1M M2 (random-gated), and 1M M1 (entropy-gated)
    g50, t50, _ = parse_50m_match_pgn_and_telemetry(
        RAW_50M_DIR / "match1_zg1a_linear_a06_vs_native.pgn",
        RAW_50M_DIR / "match1_zg1a_linear_a06_vs_native_plies.jsonl",
        match_id=MATCH50M_1_ID,
    )
    recs_50m, _ = build_50m_ply_records(g50, t50, sf50, r8_50, match_id=MATCH50M_1_ID)
    ov_50m_m1 = [r for r in recs_50m if r.arm == "grafted" and r.overrode_move]

    g1_m2, t1_m2, _ = parse_match_pgn_and_telemetry(
        RAW_1M_DIR / "match2_random_gated_slerp_vs_native.pgn",
        RAW_1M_DIR / "match2_random_gated_slerp_vs_native_plies.jsonl",
        match_id=MATCH1M_2_ID,
    )
    recs_1m_m2, _ = build_match_ply_records(g1_m2, t1_m2, sf1, match_id=MATCH1M_2_ID)
    ov_1m_m2 = [r for r in recs_1m_m2 if r.arm == "grafted" and r.overrode_move]

    g1_m1, t1_m1, _ = parse_match_pgn_and_telemetry(
        RAW_1M_DIR / "match1_zg1b_entropy_slerp_vs_native.pgn",
        RAW_1M_DIR / "match1_zg1b_entropy_slerp_vs_native_plies.jsonl",
        match_id=MATCH1M_1_ID,
    )
    recs_1m_m1, _ = build_match_ply_records(g1_m1, t1_m1, sf1, match_id=MATCH1M_1_ID)
    ov_1m_m1 = [r for r in recs_1m_m1 if r.arm == "grafted" and r.overrode_move]

    uniq_50m = _dedupe_override_records(ov_50m_m1)
    uniq_1m = _dedupe_override_records([*ov_1m_m2, *ov_1m_m1])

    cache_50m_path = CACHE_DIR / "override_signals_50m_cache.json"
    cache_1m_path = CACHE_DIR / "override_signals_1m_cache.json"

    pre_50m = _load_seed_cache([INTERP28_CACHE_50M, cache_50m_path])
    pre_1m = _load_seed_cache([INTERP28_CACHE_1M, cache_1m_path])
    need_donor = any(r.pre_fen4 not in pre_50m for r in uniq_50m) or any(
        r.pre_fen4 not in pre_1m for r in uniq_1m
    )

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
    signals_50m = _compute_or_load_localized_signals(
        unique_records=uniq_50m,
        cache_path=cache_50m_path,
        seed_cache_paths=[INTERP28_CACHE_50M],
        recipient_kind="loop_50m",
        recipient_ckpt=CKPT_LOOP_50M,
        graft_loop=4,
        transforms_npz=RAW_50M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        donor_cache=donor_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )
    signals_1m = _compute_or_load_localized_signals(
        unique_records=uniq_1m,
        cache_path=cache_1m_path,
        seed_cache_paths=[INTERP28_CACHE_1M],
        recipient_kind="loop_1m",
        recipient_ckpt=CKPT_LOOP_1M,
        graft_loop=8,
        transforms_npz=RAW_1M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        donor_cache=donor_cache,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )

    config_meta = {
        "n_folds": int(args.n_folds),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
        "scale_50m": {
            "donor": "Dense-58M L12",
            "recipient": "Loop-50M r4",
            "negative_control": "haar_101_rotation",
        },
        "scale_1m": {
            "donor": "Dense-58M L12",
            "recipient": "Loop-1M r8",
            "negative_control": "haar_101_rotation",
        },
    }

    report = run_interp29_analysis(
        overrides_50m_m1=ov_50m_m1,
        signals_50m_by_fen4=signals_50m,
        overrides_1m_m2=ov_1m_m2,
        overrides_1m_m1=ov_1m_m1,
        signals_1m_by_fen4=signals_1m,
        config_meta=config_meta,
        n_folds=args.n_folds,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    elapsed_sec = time.perf_counter() - t_start
    report["runtime"] = {
        "wall_sec": round(float(elapsed_sec), 2),
        "n_folds": int(args.n_folds),
        "n_perm": int(args.n_perm),
        "seed": int(args.seed),
    }

    summary = build_compact_interp29_summary(report)
    summary["runtime"] = report["runtime"]

    assert not verify_no_forbidden_paths(report), "Forbidden paths found in report"
    assert not verify_no_nan_inf(report), "NaN/Inf found in report"
    assert not verify_no_forbidden_paths(summary), "Forbidden paths found in summary"
    assert not verify_no_nan_inf(summary), "NaN/Inf found in summary"

    report_path = OUT_DIR / "interp29_report.json"
    summary_path = OUT_DIR / "interp29_summary.json"
    _atomic_write_json(report_path, report)
    _atomic_write_json(summary_path, summary)
    print(
        f"[INTERP #29] Done in {elapsed_sec:.1f}s -> {report_path.name}, {summary_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
