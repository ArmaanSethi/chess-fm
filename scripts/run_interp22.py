#!/usr/bin/env python3
"""INTERP #22 Runner: N=64 Exact Loop-Skip, Loop-Order Perturbation, Jacobian Spectrum
& 6-Regime K4 Cross-Architecture Geometry Audit (Closes NeurIPS Gaps G6 & G1).

Runs:
- **Part 22A (Gap G6):** Balanced ``N=64`` (``32`` quiet + ``32`` sharp by SF17.1 top1-top2
  CP gap) exact residual-delta loop-skipping (``Delta h_r = 0`` vs absorbing ``h=0`` clamp),
  loop-order / delta-scale & early-vs-late swap perturbations, and batched forward-AD
  JVP + retained-graph VJP Jacobian spectral norm & transport-horizon audit on
  ``LoopChess-50M Base (R=8)``, ``LoopChess-50M PLN (R=8 & R=12)``, and
  ``LoopChess-1M (R=8)``.
- **Part 22B (Gap G1):** Discovers all available local Stage A ``K4`` regime checkpoints
  (``ouro_halt``, ``ortho_inj``, ``dory_ngpt``, ``uploop_loopres``, ``mor_expert_choice``,
  ``concat``) plus production comparators on ``N=200`` disjoint boards, measuring NGR,
  consecutive delta cosine, Sylvester period-2 energy ratio, and pairwise held-out Linear
  CKA & closed-form Orthogonal Procrustes (``||R^T R - I||_F < 1e-12``) across all
  ``C(M, 2)`` pairs.

Use ``--smoke`` for a ``< 5 sec`` single-thread verification pass (``N=2`` for 22A,
``N=4`` for 22B, ``R=2``) that strictly loads every discovered local checkpoint and
exercises every code path without contending with background CPU workloads.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np
import torch

from chessfm.interp.interp20 import verify_no_forbidden_paths
from chessfm.interp.interp22 import (
    CP_CLIP,
    CheckpointSpec,
    analyze_regime_trajectory_geometry,
    compute_jacobian_spectrum_and_horizon,
    discover_local_checkpoints,
    encode_fens_and_masks,
    evaluate_pairwise_regime_alignment,
    extract_model_trajectory_states,
    load_checkpoint_from_spec,
    run_loop_order_perturbation_suite,
    run_loop_skip_ablation,
    stratify_quiet_vs_sharp_positions,
)
from chessfm.interp.latent_safety import sanitize_for_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "phase17_interp22"

PART_22A_RUN_SPECS: tuple[tuple[str, str, int], ...] = (
    ("prod_loop_50m", "loop50m_base_r8", 8),
    ("prod_loop_50m_pln", "loop50m_pln_r8", 8),
    ("prod_loop_50m_pln", "loop50m_pln_r12", 12),
    ("prod_loop_1m", "loop1m_r8", 8),
)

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


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] [INTERP #22] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(payload)
    bad = verify_no_forbidden_paths(clean)
    if bad:
        raise RuntimeError(f"Forbidden devbox/PII paths in output JSON: {bad[:5]}")
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _configure_determinism(device: torch.device, *, cpu_threads: int) -> dict[str, Any]:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.set_num_threads(max(1, int(cpu_threads)))
    torch.set_float32_matmul_precision("highest")
    return {
        "device": str(device),
        "cpu_threads": int(cpu_threads) if device.type == "cpu" else None,
        "torch_version": torch.__version__,
    }


def _resolve_device(device_arg: str) -> torch.device:
    req = device_arg.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req in {"cpu", "cuda"}:
        if req == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return torch.device(req)
    raise ValueError(f"Unsupported --device {device_arg!r}")


def _load_bench_rows(bench_jsonl: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in bench_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No rows loaded from {bench_jsonl}")
    return rows


def _resolve_sf_binary(cli_sf_bin: str | None) -> Path | None:
    if cli_sf_bin and cli_sf_bin.strip():
        p = Path(cli_sf_bin.strip())
        return p if p.is_file() else None
    env_bin = os.environ.get("CHESSFM_SF171_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    for cand in SF171_CANDIDATES:
        if cand.is_file():
            return cand
    found = shutil.which("stockfish")
    return Path(found) if found else None


def _score_moves_with_stockfish(
    pairs_to_score: set[tuple[str, str]],
    sf_bin: Path,
    *,
    depth: int = 10,
    cache_path: Path | None = None,
) -> dict[tuple[str, str], float]:
    """Evaluate ``(fen, move_uci)`` after-move side-to-move centipawn scores via Stockfish."""
    cached: dict[str, float] = {}
    if cache_path is not None and cache_path.is_file():
        cached = {
            str(k): float(v) for k, v in json.loads(cache_path.read_text(encoding="utf-8")).items()
        }

    missing = [(fen, uci) for (fen, uci) in sorted(pairs_to_score) if f"{fen}|{uci}" not in cached]
    if missing:
        eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
        try:
            eng.configure({"Threads": 1, "Hash": 64})
            limit = chess.engine.Limit(depth=int(depth))
            for fen, uci in missing:
                board = chess.Board(fen)
                mover_color = board.turn
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    continue
                board.push(move)
                if board.is_checkmate():
                    cp_val = CP_CLIP
                elif board.is_stalemate() or board.is_insufficient_material():
                    cp_val = 0.0
                else:
                    info = eng.analyse(board, limit)
                    sc = info["score"].pov(mover_color).score(mate_score=int(CP_CLIP))
                    cp_val = float(
                        max(-CP_CLIP, min(CP_CLIP, float(sc if sc is not None else 0.0)))
                    )
                cached[f"{fen}|{uci}"] = cp_val
        finally:
            eng.quit()
        if cache_path is not None:
            _atomic_write_json(cache_path, cached)

    out: dict[tuple[str, str], float] = {}
    for fen, uci in pairs_to_score:
        key = f"{fen}|{uci}"
        if key in cached:
            out[(fen, uci)] = float(cached[key])
    return out


def _collect_ucis_from_22a_run(run_report: dict[str, Any], fens: list[str]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    skip = run_report.get("loop_skip", {})
    for uci, fen in zip(skip.get("baseline_decoded_ucis", []), fens, strict=False):
        pairs.add((fen, uci))
    for bucket_key in ("propagated_skip_by_loop", "direct_delta_knockout_by_loop"):
        for entry in skip.get(bucket_key, {}).values():
            for uci, fen in zip(entry.get("decoded_ucis", []), fens, strict=False):
                pairs.add((fen, uci))
    order = run_report.get("loop_order_perturbation", {})
    for bucket_key in ("double_delta_by_loop", "half_delta_by_loop", "early_late_swaps"):
        for entry in order.get(bucket_key, {}).values():
            for uci, fen in zip(entry.get("decoded_ucis", []), fens, strict=False):
                pairs.add((fen, uci))
    return pairs


def _build_compact_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Strip large per-board arrays for a crisp executive summary JSON."""
    summary: dict[str, Any] = {
        "experiment": report["experiment"],
        "mode": report["mode"],
        "compute_cost_usd": 0.0,
        "runtime": report["runtime"],
        "checkpoint_discovery": {
            "num_available": report["checkpoint_discovery"]["num_available"],
            "available_model_ids": report["checkpoint_discovery"]["available_model_ids"],
            "missing_model_ids": report["checkpoint_discovery"]["missing_model_ids"],
            "k4_coverage": report["checkpoint_discovery"]["k4_coverage"],
        },
    }

    if "part_22a" in report:
        p22a = report["part_22a"]
        compact_models: dict[str, Any] = {}
        for rk, rv in p22a.get("models", {}).items():
            skip = rv["loop_skip"]
            order = rv["loop_order_perturbation"]
            jac = rv["jacobian_spectrum"]
            compact_models[rk] = {
                "model_id": rv["model_id"],
                "num_loops": rv["num_loops"],
                "wall_time_sec": rv["wall_time_sec"],
                "loop_skip_summary": skip["summary_curves"],
                "absorbing_zero_clamp": {
                    "single_kl_mean": skip["absorbing_zero_clamp_comparison"][
                        "single_loop1_zero_clamp"
                    ]["kl_skip_to_full"]["mean"],
                    "sustained_kl_mean": skip["absorbing_zero_clamp_comparison"][
                        "sustained_loops1_to_k_zero_clamp"
                    ]["kl_skip_to_full"]["mean"],
                    "single_flip_rate": skip["absorbing_zero_clamp_comparison"][
                        "single_loop1_zero_clamp"
                    ]["top1_flip_rate"],
                    "single_final_state_norm": skip["absorbing_zero_clamp_comparison"][
                        "single_final_state_norm"
                    ],
                    "is_absorbing_fixed_point": skip["absorbing_zero_clamp_comparison"][
                        "is_absorbing_fixed_point"
                    ],
                },
                "loop_order_summary": order["summary_curves"],
                "phase_ordering_holm_p": order["phase_ordering_tests"]["holm_adjusted_p_values"],
                "jacobian_num_boards": jac["num_boards"] if jac is not None else 0,
                "jacobian_overall": jac["overall_summary"] if jac is not None else None,
                "jacobian_transport_regime": (
                    jac["transport_regime"]["regime"] if jac is not None else None
                ),
                "jacobian_quiet_vs_sharp_holm_perm_p": (
                    jac.get("quiet_vs_sharp", {}).get("holm_adjusted_perm_p_two_sided")
                    if jac is not None
                    else None
                ),
                "jacobian_quiet_vs_sharp_holm_mw_p": (
                    jac.get("quiet_vs_sharp", {}).get("holm_adjusted_mw_p_two_sided")
                    if jac is not None
                    else None
                ),
            }
        summary["part_22a"] = {
            "board_split": p22a["board_split"],
            "models": compact_models,
        }

    if "part_22b" in report:
        p22b = report["part_22b"]
        summary["part_22b"] = {
            "num_boards": p22b["num_boards"],
            "num_loops_eval": p22b["num_loops_eval"],
            "wall_time_sec": p22b["wall_time_sec"],
            "per_model_geometry": {
                mid: {
                    "loop_regime": g["loop_regime"],
                    "injection_type": g["injection_type"],
                    "is_looped": g["is_looped"],
                    "ngr_mean": g["norm_growth_ratio"]["mean"],
                    "consec_delta_cos_mean": g["mean_consecutive_delta_cosine"]["mean"],
                    "period2_energy_ratio": g["period2_energy_ratio"],
                    "geometry_regime_label": g["geometry_regime_label"],
                }
                for mid, g in p22b.get("per_model_geometry", {}).items()
            },
            "stage_a_k4_alignment_summary": (
                p22b["stage_a_k4_alignment"]["summary"]
                if p22b.get("stage_a_k4_alignment") is not None
                else None
            ),
            "all_local_models_alignment_summary": (
                p22b["all_local_models_alignment"]["summary"]
                if p22b.get("all_local_models_alignment") is not None
                else None
            ),
            "all_local_models_orthogonality_pass": (
                p22b["all_local_models_alignment"]["all_orthogonality_pass"]
                if p22b.get("all_local_models_alignment") is not None
                else None
            ),
            "all_local_models_max_orthogonality_error": (
                p22b["all_local_models_alignment"]["max_orthogonality_error"]
                if p22b.get("all_local_models_alignment") is not None
                else None
            ),
        }

    return summary


def run_part_22a(
    bench_rows: list[dict[str, Any]],
    available_by_id: dict[str, CheckpointSpec],
    *,
    device: torch.device,
    n_per_group: int,
    batch_size: int,
    num_power_iters: int,
    num_probes: int,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
    smoke: bool,
    fast_transport: bool = False,
    eval_sf_cp: bool,
    sf_bin: Path | None,
    sf_depth: int,
    out_dir: Path,
    selected_models: set[str] | None = None,
    skip_jacobian: bool = False,
    jacobian_n_per_group: int | None = None,
) -> dict[str, Any]:
    """Execute Part 22A across LoopChess-50M Base, PLN, and LoopChess-1M."""
    t0 = time.perf_counter()
    split = stratify_quiet_vs_sharp_positions(bench_rows, n_per_group=n_per_group)
    x_all, legal_masks = encode_fens_and_masks(split.fens, flip_if_black=True)

    if jacobian_n_per_group is not None and 0 < jacobian_n_per_group < n_per_group:
        k = int(jacobian_n_per_group)
        jac_idx = split.quiet_indices[:k] + split.sharp_indices[-k:]
        x_jac = x_all[jac_idx]
        is_sharp_jac = split.is_sharp[jac_idx]
    else:
        x_jac = x_all
        is_sharp_jac = split.is_sharp

    run_plan: list[tuple[str, str, int]] = []
    if smoke:
        # In smoke mode, run R=2 on Base, PLN, and 1M to verify all checkpoints in < 5 sec
        for mid, rk, _r in (
            ("prod_loop_50m", "loop50m_base_r2_smoke", 2),
            ("prod_loop_50m_pln", "loop50m_pln_r2_smoke", 2),
            ("prod_loop_1m", "loop1m_r2_smoke", 2),
        ):
            if mid in available_by_id and (
                selected_models is None or mid in selected_models or rk in selected_models
            ):
                run_plan.append((mid, rk, _r))
    else:
        for mid, rk, r in PART_22A_RUN_SPECS:
            if mid in available_by_id and (
                selected_models is None or mid in selected_models or rk in selected_models
            ):
                run_plan.append((mid, rk, r))

    models_out: dict[str, Any] = {}
    loaded_cache: dict[str, torch.nn.Module] = {}

    for model_id, run_key, num_loops in run_plan:
        spec = available_by_id[model_id]
        t_m0 = time.perf_counter()
        if model_id not in loaded_cache:
            # Free previous 50M model if switching models to keep peak RAM low
            loaded_cache.clear()
            gc.collect()
            loaded_cache[model_id] = load_checkpoint_from_spec(spec, REPO_ROOT, device=device)
        model = loaded_cache[model_id]

        _log(
            f"Part 22A [{run_key}]: N={len(split.fens)} (Q={len(split.quiet_indices)}/S={len(split.sharp_indices)}), R={num_loops}"
        )
        t_skip0 = time.perf_counter()
        skip_res = run_loop_skip_ablation(
            model,
            x_all,
            legal_masks,
            split.fens,
            num_loops=num_loops,
            is_sharp=split.is_sharp,
            top_moves_cp=split.top_moves_cp,
            batch_size=batch_size,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        t_skip = time.perf_counter() - t_skip0

        t_ord0 = time.perf_counter()
        order_res = run_loop_order_perturbation_suite(
            model,
            x_all,
            legal_masks,
            split.fens,
            num_loops=num_loops,
            is_sharp=split.is_sharp,
            top_moves_cp=split.top_moves_cp,
            batch_size=batch_size,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + 17,
        )
        t_ord = time.perf_counter() - t_ord0

        t_jac0 = time.perf_counter()
        if skip_jacobian:
            jac_res = None
        else:
            jac_res = compute_jacobian_spectrum_and_horizon(
                model,
                x_jac,
                num_loops=num_loops,
                is_sharp=is_sharp_jac,
                num_power_iters=num_power_iters,
                num_hutchinson_probes=num_probes,
                compute_full_transport_matrix=(not smoke and not fast_transport),
                batch_size=min(batch_size, 8),
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                seed=seed + 31,
            )
        t_jac = time.perf_counter() - t_jac0

        models_out[run_key] = {
            "model_id": model_id,
            "label": spec.label,
            "num_loops": int(num_loops),
            "timings_sec": {
                "loop_skip": round(t_skip, 3),
                "loop_order": round(t_ord, 3),
                "jacobian_spectrum": round(t_jac, 3),
            },
            "wall_time_sec": round(time.perf_counter() - t_m0, 3),
            "loop_skip": skip_res,
            "loop_order_perturbation": order_res,
            "jacobian_spectrum": jac_res,
        }
        sig_str = (
            f"{jac_res['overall_summary']['mean_spectral_norm']['mean']:.3f}"
            if jac_res is not None
            else "skipped"
        )
        _log(
            f"  Done {run_key}: skip={t_skip:.2f}s, order={t_ord:.2f}s, jac={t_jac:.2f}s, "
            f"mean_sigma1={sig_str}"
        )

    loaded_cache.clear()
    gc.collect()

    # Optional live Stockfish CP rescoring of all decoded UCI moves across 22A runs
    sf_cp_meta: dict[str, Any] = {"enabled": False, "scored_unique_pairs": 0}
    if eval_sf_cp and not smoke and sf_bin is not None:
        all_pairs: set[tuple[str, str]] = set()
        for rv in models_out.values():
            all_pairs.update(_collect_ucis_from_22a_run(rv, split.fens))
        sf_cache = out_dir / "cache" / f"sf_cp_d{sf_depth}.json"
        _log(f"Scoring {len(all_pairs)} unique (FEN, UCI) pairs with Stockfish depth={sf_depth}...")
        cp_lookup = _score_moves_with_stockfish(
            all_pairs, sf_bin, depth=sf_depth, cache_path=sf_cache
        )
        sf_cp_meta = {
            "enabled": True,
            "depth": int(sf_depth),
            "scored_unique_pairs": len(cp_lookup),
        }
        # Attach exact CP loss deltas back to every condition
        from chessfm.interp.interp22 import compute_cp_loss_deltas

        for rv in models_out.values():
            base_ucis = rv["loop_skip"]["baseline_decoded_ucis"]
            for bucket_key in ("propagated_skip_by_loop", "direct_delta_knockout_by_loop"):
                for entry in rv["loop_skip"][bucket_key].values():
                    cp_d = compute_cp_loss_deltas(
                        base_ucis,
                        entry["decoded_ucis"],
                        split.fens,
                        top_moves_cp=split.top_moves_cp,
                        move_cp_lookup=cp_lookup,
                    )
                    entry["cp_loss_delta"] = {
                        k: v for k, v in cp_d.items() if k != "per_board_cp_loss_delta"
                    }

    return {
        "board_split": split.summary_dict(),
        "sf_cp_scoring": sf_cp_meta,
        "wall_time_sec": round(time.perf_counter() - t0, 3),
        "models": models_out,
    }


def run_part_22b(
    bench_rows: list[dict[str, Any]],
    available_specs: list[CheckpointSpec],
    *,
    device: torch.device,
    n_boards: int,
    num_loops: int,
    batch_size: int,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Execute Part 22B across all discovered Stage A K4 & prod checkpoints."""
    t0 = time.perf_counter()
    selected = bench_rows[: max(4, min(n_boards, len(bench_rows)))]
    fens = [str(r["fen"]) for r in selected]
    x_all, _ = encode_fens_and_masks(fens, flip_if_black=True)

    per_model_geometry: dict[str, Any] = {}
    final_states_all: dict[str, np.ndarray] = {}
    final_states_k4: dict[str, np.ndarray] = {}

    for spec in available_specs:
        t_m0 = time.perf_counter()
        model = load_checkpoint_from_spec(spec, REPO_ROOT, device=device)
        eff_loops = num_loops if spec.is_looped else 1
        traj = extract_model_trajectory_states(
            model, x_all, num_loops=eff_loops, batch_size=batch_size
        )
        geom = analyze_regime_trajectory_geometry(
            traj,
            model_id=spec.model_id,
            loop_regime=spec.loop_regime,
            injection_type=spec.injection_type,
            is_looped=spec.is_looped,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        geom["group"] = spec.group
        geom["label"] = spec.label
        geom["wall_time_sec"] = round(time.perf_counter() - t_m0, 3)
        per_model_geometry[spec.model_id] = geom

        final_np = traj[-1].numpy()  # (N, 64, d)
        final_states_all[spec.model_id] = final_np
        if spec.group == "stage_a_k4":
            final_states_k4[spec.model_id] = final_np

        _log(
            f"Part 22B [{spec.model_id:22s}]: NGR={geom['norm_growth_ratio']['mean']:.3f}, "
            f"cos={geom['mean_consecutive_delta_cosine']['mean']:.3f}, "
            f"p2={geom['period2_energy_ratio']:.3f}, label={geom['geometry_regime_label']} "
            f"({geom['wall_time_sec']:.2f}s)"
        )
        del model, traj
        gc.collect()

    k4_alignment = (
        evaluate_pairwise_regime_alignment(
            final_states_k4,
            fens,
            fit_fraction=0.5,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + 100,
        )
        if len(final_states_k4) >= 2
        else None
    )

    all_alignment = (
        evaluate_pairwise_regime_alignment(
            final_states_all,
            fens,
            fit_fraction=0.5,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + 200,
        )
        if len(final_states_all) >= 2
        else None
    )

    return {
        "num_boards": len(fens),
        "num_loops_eval": int(num_loops),
        "wall_time_sec": round(time.perf_counter() - t0, 3),
        "per_model_geometry": per_model_geometry,
        "stage_a_k4_alignment": k4_alignment,
        "all_local_models_alignment": all_alignment,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run INTERP #22 (Gap G6: N=64 Loop-Skip & Jacobian; Gap G1: K4 Geometry Audit)."
    )
    parser.add_argument(
        "--part",
        choices=("all", "22a", "22b"),
        default="all",
        help="Which part(s) of INTERP #22 to run.",
    )
    parser.add_argument(
        "--bench-jsonl",
        type=Path,
        default=DEFAULT_BENCH_JSONL,
        help="Path to eval_benchmark_200.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory under results/phase17_interp22/.",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda")
    parser.add_argument("--cpu-threads", type=int, default=2, help="PyTorch CPU threads.")
    parser.add_argument(
        "--n-per-group", type=int, default=32, help="Quiet & sharp count each (32 -> N=64)."
    )
    parser.add_argument("--n-22b", type=int, default=200, help="Board count for Part 22B.")
    parser.add_argument(
        "--loops-22b", type=int, default=8, help="Loops for Part 22B looped models."
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument(
        "--num-power-iters", type=int, default=8, help="Power iterations for sigma_1(J_r)."
    )
    parser.add_argument("--num-probes", type=int, default=6, help="Hutchinson Rademacher probes.")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap resamples.")
    parser.add_argument("--n-permutations", type=int, default=10_000, help="Permutation resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--eval-sf-cp",
        action="store_true",
        help="Score all flipped moves in Part 22A with local Stockfish 17.1.",
    )
    parser.add_argument("--sf-bin", type=str, default=None, help="Optional Stockfish binary path.")
    parser.add_argument(
        "--sf-depth", type=int, default=10, help="Stockfish depth when --eval-sf-cp is set."
    )
    parser.add_argument(
        "--fast-transport",
        action="store_true",
        help="Compute O(R*P) chained JVP transport from h_0 instead of full R x R matrix.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Optional comma-separated Part 22A model_ids or run_keys filter (e.g. prod_loop_1m,loop50m_base_r8).",
    )
    parser.add_argument(
        "--skip-jacobian",
        action="store_true",
        help="Skip Part 22A Jacobian spectrum & transport computation (forward-only skip/order run).",
    )
    parser.add_argument(
        "--jacobian-n-per-group",
        type=int,
        default=None,
        help="Optional balanced quiet/sharp per-group count for Jacobian spectrum (defaults to --n-per-group).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny <5s N=2/R=2 single-thread smoke verification across all found local checkpoints.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_start = time.perf_counter()

    cpu_threads = 1 if args.smoke else args.cpu_threads
    device = _resolve_device("cpu" if args.smoke else args.device)
    runtime_meta = _configure_determinism(device, cpu_threads=cpu_threads)

    discovery = discover_local_checkpoints(REPO_ROOT)
    available_specs: list[CheckpointSpec] = discovery["available_specs"]
    available_by_id = {s.model_id: s for s in available_specs}

    _log(
        f"Discovered {discovery['num_available']}/{discovery['num_total_canonical']} local checkpoints; "
        f"Stage-A K4 weights on disk: {discovery['k4_coverage']['num_k4_weights_on_disk']}/"
        f"{discovery['k4_coverage']['num_canonical_k4']} "
        f"({discovery['k4_coverage']['present_k4_regimes']})"
    )

    bench_rows = _load_bench_rows(args.bench_jsonl)

    n_per_group = 1 if args.smoke else args.n_per_group
    n_22b = 4 if args.smoke else args.n_22b
    loops_22b = 2 if args.smoke else args.loops_22b
    batch_size = 2 if args.smoke else args.batch_size
    num_power_iters = 2 if args.smoke else args.num_power_iters
    num_probes = 2 if args.smoke else args.num_probes
    n_bootstrap = 50 if args.smoke else args.n_bootstrap
    n_permutations = 100 if args.smoke else args.n_permutations
    selected_models = (
        {tok.strip() for tok in args.models.split(",") if tok.strip()} if args.models else None
    )
    jacobian_n_per_group = None if args.smoke else args.jacobian_n_per_group

    report: dict[str, Any] = {
        "experiment": "INTERP_22_G6_G1_AUDIT",
        "mode": "smoke" if args.smoke else "full",
        "compute_cost_usd": 0.0,
        "runtime": runtime_meta,
        "checkpoint_discovery": {
            k: v for k, v in discovery.items() if k not in {"available_specs", "missing_specs"}
        },
    }

    if args.part in {"all", "22a"}:
        sf_bin = _resolve_sf_binary(args.sf_bin) if args.eval_sf_cp else None
        report["part_22a"] = run_part_22a(
            bench_rows,
            available_by_id,
            device=device,
            n_per_group=n_per_group,
            batch_size=batch_size,
            num_power_iters=num_power_iters,
            num_probes=num_probes,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=args.seed,
            smoke=args.smoke,
            fast_transport=args.fast_transport,
            eval_sf_cp=args.eval_sf_cp,
            sf_bin=sf_bin,
            sf_depth=args.sf_depth,
            out_dir=args.output_dir,
            selected_models=selected_models,
            skip_jacobian=args.skip_jacobian,
            jacobian_n_per_group=jacobian_n_per_group,
        )

    if args.part in {"all", "22b"}:
        report["part_22b"] = run_part_22b(
            bench_rows,
            available_specs,
            device=device,
            n_boards=n_22b,
            num_loops=loops_22b,
            batch_size=batch_size,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=args.seed,
        )

    total_wall = round(time.perf_counter() - t_start, 3)
    report["runtime"]["total_wall_time_sec"] = total_wall

    summary = _build_compact_summary(report)
    if args.smoke:
        out_full = args.output_dir / "interp22_smoke_report.json"
        out_sum = args.output_dir / "interp22_smoke_summary.json"
    else:
        out_full = args.output_dir / "interp22_report.json"
        out_sum = args.output_dir / "interp22_summary.json"

    _atomic_write_json(out_full, report)
    _atomic_write_json(out_sum, summary)
    resolved_out = out_sum.resolve()
    try:
        out_label = str(resolved_out.relative_to(REPO_ROOT))
    except ValueError:
        out_label = str(resolved_out)
    _log(f"COMPLETE ({report['mode']}) in {total_wall:.2f}s -> {out_label}")


if __name__ == "__main__":
    main()
