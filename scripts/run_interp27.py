#!/usr/bin/env python3
"""INTERP #27 Local CPU Runner ($0.00): Platonic Latent Disagreement Blunder Oracle & Motif Autopsy.

Computes pre-move Platonic latent disagreement ``d_plat(x)``, ``1 - cos_plat(x)``, and Haar-101
negative control ``d_haar(x)`` between ``Dense-scale_50m (L12)`` and looped recipients
(``LoopChess-50M (r4)`` and ``LoopChess-1M (r8)``) on proportional phase-stratified samples of
unique live Arm A FEN4s, caches results to ``results/phase20_interp27/cache/``, runs the full
3-pillar INTERP #27 analysis (Blunder Oracle 50M & 1M, Deterministic Tactical Motif Autopsy across
all 1,777 50M + 2,050 1M overrides, and Zero-Cost Gating Pareto Frontier), and writes sanitized,
zero-devbox-path, zero-NaN JSON reports:
  - ``results/phase20_interp27/interp27_report.json``
  - ``results/phase20_interp27/interp27_summary.json``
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
    MATCH_3_ID as MATCH1M_3_ID,
)
from chessfm.interp.interp25 import (
    build_match_ply_records,
    parse_match_pgn_and_telemetry,
)
from chessfm.interp.interp26 import (
    MATCH50M_1_ID,
    MATCH50M_2_ID,
    build_50m_ply_records,
    parse_50m_match_pgn_and_telemetry,
)
from chessfm.interp.interp27 import (
    build_compact_interp27_summary,
    compute_latent_disagreement_batch,
    run_interp27_analysis,
    select_stratified_unique_arm_a_records,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "phase20_interp27"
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


def _extract_loop_state(loop_model: Any, x: Any, n_loops: int) -> np.ndarray:
    import torch

    with torch.inference_mode():
        e = loop_model.forward_prelude(x)
        h = e
        for i in range(int(n_loops)):
            h = loop_model.forward_core_step(h, e, loop_idx=i)
    return h.numpy().astype(np.float64)


def _compute_or_load_latent_disagreement(
    *,
    fen4_list: list[str],
    cache_path: Path,
    recipient_kind: str,
    recipient_ckpt: Path,
    recipient_loops: int,
    transforms_npz: Path,
    donor_model: Any,
    batch_size: int = 32,
    num_threads: int = 2,
) -> dict[str, dict[str, float]]:
    """Compute or load cached ``(d_plat, cos_plat, one_minus_cos_plat, d_haar, cos_haar)``."""
    cache: dict[str, dict[str, float]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, v in raw.items():
            cache[str(k)] = {str(mk): float(mv) for mk, mv in v.items()}

    todo = [f4 for f4 in fen4_list if f4 not in cache]
    print(
        f"[INTERP #27] Latent disagreement ({recipient_kind}): "
        f"{len(fen4_list)} unique FEN4s (cache_hits={len(fen4_list) - len(todo)}, to_eval={len(todo)})",
        flush=True,
    )
    if not todo:
        return {f4: cache[f4] for f4 in fen4_list}

    import torch
    from safetensors.torch import load_file

    from chessfm.chess_transformer.board_encoding import encode_fen_mode0
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.looped_model import LoopChessTransformer

    torch.set_num_threads(int(num_threads))
    cfg_r = get_config(recipient_kind)
    recip_model = LoopChessTransformer(cfg_r)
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
        batch_f4 = todo[start : start + batch_size]
        x = torch.from_numpy(
            np.stack([encode_fen_mode0(f"{f4} 0 1", flip_if_black=True) for f4 in batch_f4])
        )
        h_d = _extract_donor_l12(donor_model, x)
        h_r = _extract_loop_state(recip_model, x, recipient_loops)

        d_plat, cos_plat = compute_latent_disagreement_batch(
            h_d,
            h_r,
            mu_donor=platos_mu_d,
            mu_recipient=platos_mu_r,
            rotation=platos_rot,
            scale=platos_scale,
        )
        d_haar, cos_haar = compute_latent_disagreement_batch(
            h_d,
            h_r,
            mu_donor=haar_mu_d,
            mu_recipient=haar_mu_r,
            rotation=haar_rot,
            scale=haar_scale,
        )

        for i, f4 in enumerate(batch_f4):
            cache[f4] = {
                "d_plat": float(d_plat[i]),
                "cos_plat": float(cos_plat[i]),
                "one_minus_cos_plat": float(1.0 - cos_plat[i]),
                "d_haar": float(d_haar[i]),
                "cos_haar": float(cos_haar[i]),
                "one_minus_cos_haar": float(1.0 - cos_haar[i]),
            }

        done += len(batch_f4)
        if done % (batch_size * 2) == 0 or done == len(todo):
            _atomic_write_json(cache_path, cache)
            el = time.perf_counter() - t0
            rate = done / max(el, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(
                f"[INTERP #27] {recipient_kind} {done}/{len(todo)} "
                f"({rate:.2f} pos/s, el={el:.1f}s, eta={eta:.1f}s)",
                flush=True,
            )

    return {f4: cache[f4] for f4 in fen4_list}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run INTERP #27 ($0.00 local CPU)")
    parser.add_argument(
        "--max-50m", type=int, default=500, help="Unique 50M Arm A FEN4s to evaluate"
    )
    parser.add_argument("--max-1m", type=int, default=400, help="Unique 1M Arm A FEN4s to evaluate")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()

    t_start = time.perf_counter()

    # 1. Load cached SF 17.1 d=10 & native Loop-50M R=8 policy caches
    sf50 = json.loads(SF50_CACHE.read_text(encoding="utf-8"))
    r8_50 = json.loads(R8_50_CACHE.read_text(encoding="utf-8"))
    sf1 = json.loads(SF1_CACHE.read_text(encoding="utf-8"))

    # 2. Parse all 50M (200g) & 1M (300g) strict-FIDE matches
    records_50m_by_match: dict[str, list[Any]] = {}
    for mid, pgn_name, jl_name in [
        (
            MATCH50M_1_ID,
            "match1_zg1a_linear_a06_vs_native.pgn",
            "match1_zg1a_linear_a06_vs_native_plies.jsonl",
        ),
        (
            MATCH50M_2_ID,
            "match2_haar_linear_a06_vs_native.pgn",
            "match2_haar_linear_a06_vs_native_plies.jsonl",
        ),
    ]:
        games, tel, _ = parse_50m_match_pgn_and_telemetry(
            RAW_50M_DIR / pgn_name, RAW_50M_DIR / jl_name, match_id=mid
        )
        recs, _ = build_50m_ply_records(games, tel, sf50, r8_50, match_id=mid)
        records_50m_by_match[mid] = recs

    records_1m_by_match: dict[str, list[Any]] = {}
    for mid, pgn_name, jl_name in [
        (
            MATCH1M_1_ID,
            "match1_zg1b_entropy_slerp_vs_native.pgn",
            "match1_zg1b_entropy_slerp_vs_native_plies.jsonl",
        ),
        (
            MATCH1M_2_ID,
            "match2_random_gated_slerp_vs_native.pgn",
            "match2_random_gated_slerp_vs_native_plies.jsonl",
        ),
        (
            MATCH1M_3_ID,
            "match3_haar_entropy_slerp_vs_native.pgn",
            "match3_haar_entropy_slerp_vs_native_plies.jsonl",
        ),
    ]:
        games, tel, _ = parse_match_pgn_and_telemetry(
            RAW_1M_DIR / pgn_name, RAW_1M_DIR / jl_name, match_id=mid
        )
        recs, _ = build_match_ply_records(games, tel, sf1, match_id=mid)
        records_1m_by_match[mid] = recs

    # 3. Deterministic proportional phase-stratified unique Arm A FEN4 sampling
    sampled_50m = select_stratified_unique_arm_a_records(
        records_50m_by_match[MATCH50M_1_ID], max_samples=args.max_50m, seed=args.seed
    )
    sampled_1m = select_stratified_unique_arm_a_records(
        records_1m_by_match[MATCH1M_1_ID], max_samples=args.max_1m, seed=args.seed
    )
    fens_50m = [r.pre_fen4 for r in sampled_50m]
    fens_1m = [r.pre_fen4 for r in sampled_1m]

    cache_50m_path = CACHE_DIR / "latent_disagreement_50m_cache.json"
    cache_1m_path = CACHE_DIR / "latent_disagreement_1m_cache.json"

    need_donor = True
    if cache_50m_path.exists() and cache_1m_path.exists():
        c50 = json.loads(cache_50m_path.read_text(encoding="utf-8"))
        c1 = json.loads(cache_1m_path.read_text(encoding="utf-8"))
        if all(f in c50 for f in fens_50m) and all(f in c1 for f in fens_1m):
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

    latent_50m = _compute_or_load_latent_disagreement(
        fen4_list=fens_50m,
        cache_path=cache_50m_path,
        recipient_kind="loop_50m",
        recipient_ckpt=CKPT_LOOP_50M,
        recipient_loops=4,
        transforms_npz=RAW_50M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )
    latent_1m = _compute_or_load_latent_disagreement(
        fen4_list=fens_1m,
        cache_path=cache_1m_path,
        recipient_kind="loop_1m",
        recipient_ckpt=CKPT_LOOP_1M,
        recipient_loops=8,
        transforms_npz=RAW_1M_DIR / "fitted_transforms.npz",
        donor_model=donor_model,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
    )

    # 4. Run full 3-pillar INTERP #27 analysis
    report = run_interp27_analysis(
        records_50m_by_match=records_50m_by_match,
        records_1m_by_match=records_1m_by_match,
        sampled_50m_records=sampled_50m,
        sampled_1m_records=sampled_1m,
        latent_50m_by_fen4=latent_50m,
        latent_1m_by_fen4=latent_1m,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    elapsed_sec = time.perf_counter() - t_start
    report["runtime"] = {
        "wall_sec": round(float(elapsed_sec), 2),
        "max_50m": int(args.max_50m),
        "max_1m": int(args.max_1m),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
    }
    summary = build_compact_interp27_summary(report)
    summary["runtime"] = report["runtime"]

    assert not verify_no_forbidden_paths(report), "Forbidden paths found in report"
    assert not verify_no_nan_inf(report), "NaN/Inf found in report"
    assert not verify_no_forbidden_paths(summary), "Forbidden paths found in summary"
    assert not verify_no_nan_inf(summary), "NaN/Inf found in summary"

    report_path = OUT_DIR / "interp27_report.json"
    summary_path = OUT_DIR / "interp27_summary.json"
    _atomic_write_json(report_path, report)
    _atomic_write_json(summary_path, summary)
    print(
        f"[INTERP #27] Done in {elapsed_sec:.1f}s -> {report_path.name}, {summary_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
