#!/usr/bin/env python3
"""INTERP #19 Runner: 48-Head (6L x 8) Recurrent Attention-Head Causal Circuit Localization.

Executes all three stages of INTERP #19 on ``bench200`` (``N=200``, ``R=8`` loops)
for ``LoopChess-50M Base`` vs ``LoopChess-50M PLN`` in strict FP32 (with TF32 disabled
on CUDA for ``<= 1e-4`` CPU/GPU parity):

- **Stage A — Attention Routing Forensics (``Base R=8`` & ``PLN R=8``):**
  Extracts per-loop, per-layer, per-head pre-``o_proj`` activations and exact
  post-softmax ``64x64`` attention weights across all ``48`` core heads (``L0H0..L5H7``)
  and all ``8`` loops (``r=1..8``), scoring five chess-semantic relations
  (``king_safety``, ``attacker_defender``, ``piece_capture``, ``tactical_ray``,
  ``self_square``) plus loop-depth Shannon attention entropy evolution.
- **Stage B — 4 Full 48-Head Causal Intervention Sweeps (``4 x 48 = 192`` passes):**
  1. ``base_zero_ablation``: zero-ablate each head in ``Loop-50M Base R=8``.
  2. ``base_mean_ablation``: dataset-mean-ablate each head in ``Loop-50M Base R=8``.
  3. ``base_patched_from_pln``: patch each head from ``PLN R=8`` -> ``Base R=8``.
  4. ``pln_patched_from_base``: patch each head from ``Base R=8`` -> ``PLN R=8``.
  Saves exact decoded legal top-1 UCI moves, 3-class WDL probabilities, and legal
  policy entropies for every ``(sweep, head)`` into ``interp19_raw_predictions.json``
  so local Stockfish 17.1 ``depth=12`` can score every unique move cleanly.
- **Stage C — Cumulative Top-``k`` Circuit Curves (``k in {1, 2, 4, 8, 12, 16}``):**
  Ranks heads by WDL-Brier impact and by top-1 move-flip rate directly from Stage B
  and evaluates cumulative ``k``-head ablation and ``Base <-> PLN`` patching curves.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.interp.circuit_breaker import paired_bootstrap_mean_diff_ci
from chessfm.interp.interp18 import compute_legal_policy_entropy
from chessfm.interp.interp19 import (
    CHESS_SEMANTIC_ROUTING_METRICS,
    compute_gini_coefficient,
    compute_head_attention_routing_scores,
    decode_legal_top1_and_wdl,
    enumerate_core_heads,
    extract_core_head_outputs,
    format_head_id,
    parse_head_id,
    patch_heads_between_models,
    run_with_head_intervention,
)
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.platos_key import holm_bonferroni_adjust, wilson_proportion_ci
from chessfm.interp.zero_grad_lab import paired_permutation_diff_pvalue

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "phase16_interp19"
DEFAULT_BENCH_JSONL = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"
DEFAULT_BASE_CKPT = REPO_ROOT / "checkpoints" / "prod_loop_50m" / "loop_50m.safetensors"
DEFAULT_PLN_CKPT = REPO_ROOT / "checkpoints" / "prod_loop_50m_pln" / "loop_50m_pln.safetensors"
DEFAULT_SF_WDL_CACHE = REPO_ROOT / "results" / "phase10_interp13" / "cache" / "sf171_wdl_cache.json"
DEFAULT_CUMULATIVE_KS: tuple[int, ...] = (1, 2, 4, 8, 12, 16)
SWEEP_NAMES: tuple[str, ...] = (
    "base_zero_ablation",
    "base_mean_ablation",
    "base_patched_from_pln",
    "pln_patched_from_base",
)


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    text = json.dumps(sanitize_for_json(payload), indent=indent)
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_device(device_arg: str) -> torch.device:
    req = device_arg.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported --device {device_arg!r}; expected auto|cuda|cpu")


def configure_fp32_determinism(device: torch.device, *, cpu_threads: int = 2) -> dict[str, Any]:
    """Enforce strict FP32 matmul (no TF32) for exact CPU/GPU parity."""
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
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)
        if device.type == "cuda"
        else False,
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)
        if device.type == "cuda"
        else False,
        "torch_version": torch.__version__,
    }


def load_bench_positions(
    bench_jsonl: Path,
    *,
    max_positions: int | None = None,
) -> tuple[list[str], list[str]]:
    """Load FENs and phase labels from ``eval_benchmark_200.jsonl``."""
    fens: list[str] = []
    phases: list[str] = []
    for line in bench_jsonl.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        row = json.loads(raw)
        fens.append(str(row["fen"]))
        phases.append(str(row.get("phase", "unknown")))
        if max_positions is not None and len(fens) >= max_positions:
            break
    if not fens:
        raise ValueError(f"No positions loaded from {bench_jsonl}")
    return fens, phases


def encode_positions_and_legal_masks(
    fens: Sequence[str],
    *,
    flip_if_black: bool = True,
) -> tuple[torch.Tensor, np.ndarray]:
    """Encode FENs into ``(N, 64, 112)`` float32 tensor and ``(N, V)`` legal masks."""
    planes = np.stack(
        [encode_fen_mode0(fen, flip_if_black=flip_if_black) for fen in fens],
        axis=0,
    ).astype(np.float32, copy=False)
    masks = np.stack(
        [legal_move_mask(chess.Board(fen), flipped=flip_if_black) for fen in fens],
        axis=0,
    )
    return torch.from_numpy(planes), masks


def load_sf_wdl_probs(
    fens: Sequence[str],
    cache_path: Path | None = None,
    embedded_wdl_map: Mapping[str, Sequence[float]] | None = None,
) -> np.ndarray | None:
    """Resolve ``(N, 3)`` Stockfish 17.1 WDL probabilities aligned with ``fens``."""
    lookup: dict[str, list[float]] = {}
    if embedded_wdl_map is not None:
        for fen, probs in embedded_wdl_map.items():
            lookup[str(fen)] = [float(p) for p in probs]
    elif cache_path is not None and cache_path.is_file():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        positions = data.get("positions", data)
        for fen, entry in positions.items():
            if isinstance(entry, Mapping) and "wdl_probs" in entry:
                lookup[str(fen)] = [float(p) for p in entry["wdl_probs"]]
            elif isinstance(entry, Sequence) and len(entry) == 3:
                lookup[str(fen)] = [float(p) for p in entry]
    else:
        return None

    missing = [fen for fen in fens if fen not in lookup]
    if missing:
        _log(
            f"WARNING: SF17.1 WDL cache missing {len(missing)}/{len(fens)} FENs; disabling WDL-Brier."
        )
        return None
    arr = np.asarray([lookup[fen] for fen in fens], dtype=np.float64)
    if arr.shape != (len(fens), 3):
        raise ValueError(f"Expected SF WDL shape ({len(fens)}, 3), got {arr.shape}")
    return arr


def verify_fp32_parity(
    *,
    model_base: Any,
    model_pln: Any,
    x_cpu: torch.Tensor,
    fens: Sequence[str],
    device: torch.device,
    num_loops: int,
    ref_logits_path: Path | None = None,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify strict FP32 parity for Base & PLN (CUDA vs CPU and optional ``ref_logits.json``)."""
    n_check = min(2, int(x_cpu.shape[0]))
    x_sub_cpu = x_cpu[:n_check].contiguous()
    fens_sub = list(fens[:n_check])
    report: dict[str, Any] = {
        "atol": float(atol),
        "n_boards_checked": n_check,
        "device": str(device),
        "passed": True,
    }

    if ref_logits_path is not None and ref_logits_path.is_file():
        ref = json.loads(ref_logits_path.read_text(encoding="utf-8"))
        x_ref = torch.tensor(ref["input_tensor"], dtype=torch.float32, device=device)
        ref_loops = int(ref.get("num_loops", num_loops))
        with torch.no_grad():
            out_ref = model_base(x_ref, num_loops=ref_loops)
        pol_diff = float(
            np.max(
                np.abs(
                    out_ref["policy_logits"].detach().cpu().numpy()
                    - np.asarray(ref["policy_logits"], dtype=np.float32)
                )
            )
        )
        wdl_diff = float(
            np.max(
                np.abs(
                    out_ref["wdl_logits"].detach().cpu().numpy()
                    - np.asarray(ref["wdl_logits"], dtype=np.float32)
                )
            )
        )
        ref_ok = (pol_diff <= atol) and (wdl_diff <= atol)
        report["base_vs_ref_logits"] = {
            "ref_path": str(ref_logits_path),
            "num_loops": ref_loops,
            "policy_max_abs_diff": pol_diff,
            "wdl_max_abs_diff": wdl_diff,
            "passed": ref_ok,
        }
        if not ref_ok:
            report["passed"] = False
            raise AssertionError(
                f"Base vs ref_logits FP32 parity failed: pol={pol_diff:.3e}, wdl={wdl_diff:.3e}"
            )

    if device.type == "cuda":
        x_sub_gpu = x_sub_cpu.to(device)
        for name, model in (("base_r8", model_base), ("pln_r8", model_pln)):
            with torch.no_grad():
                out_gpu = model(x_sub_gpu, num_loops=num_loops)
            pol_gpu = out_gpu["policy_logits"].detach().cpu().numpy()
            wdl_gpu = out_gpu["wdl_logits"].detach().cpu().numpy()
            moves_gpu, _ = decode_legal_top1_and_wdl(pol_gpu, wdl_gpu, fens_sub, flip_if_black=True)

            model.to("cpu")
            with torch.no_grad():
                out_cpu = model(x_sub_cpu, num_loops=num_loops)
            pol_cpu = out_cpu["policy_logits"].detach().cpu().numpy()
            wdl_cpu = out_cpu["wdl_logits"].detach().cpu().numpy()
            moves_cpu, _ = decode_legal_top1_and_wdl(pol_cpu, wdl_cpu, fens_sub, flip_if_black=True)
            model.to(device)

            pol_diff = float(np.max(np.abs(pol_gpu - pol_cpu)))
            wdl_diff = float(np.max(np.abs(wdl_gpu - wdl_cpu)))
            moves_exact = moves_gpu == moves_cpu
            ok = (pol_diff <= atol) and (wdl_diff <= atol) and moves_exact
            report[f"{name}_cuda_vs_cpu"] = {
                "policy_max_abs_diff": pol_diff,
                "wdl_max_abs_diff": wdl_diff,
                "top1_moves_exact_match": moves_exact,
                "top1_moves": moves_gpu,
                "passed": ok,
            }
            if not ok:
                report["passed"] = False
                raise AssertionError(
                    f"{name} CUDA vs CPU FP32 parity failed: "
                    f"pol={pol_diff:.3e}, wdl={wdl_diff:.3e}, moves_exact={moves_exact}"
                )
        torch.cuda.empty_cache()

    return report


def _round_nested(arr: np.ndarray, decimals: int = 6) -> list[Any]:
    return np.round(arr.astype(np.float64, copy=False), decimals).tolist()


def decode_output_bundle(
    outputs: Mapping[str, torch.Tensor],
    fens: Sequence[str],
    legal_masks: np.ndarray,
    *,
    flip_if_black: bool = True,
) -> dict[str, Any]:
    """Decode legal top-1 UCI moves, 3-class WDL probs, and legal policy entropy."""
    pol = outputs["policy_logits"]
    wdl = outputs["wdl_logits"]
    top1_moves, wdl_probs = decode_legal_top1_and_wdl(pol, wdl, fens, flip_if_black=flip_if_black)
    entropy = compute_legal_policy_entropy(pol, legal_masks)
    return {
        "top1_moves": top1_moves,
        "wdl_probs": wdl_probs,
        "policy_entropy": entropy,
    }


def _pack_raw_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "top1_moves": list(bundle["top1_moves"]),
        "wdl_probs": _round_nested(np.asarray(bundle["wdl_probs"], dtype=np.float64), 6),
        "policy_entropy": _round_nested(np.asarray(bundle["policy_entropy"], dtype=np.float64), 6),
    }


def compute_base_vs_pln_routing_diff(
    base_routing: Mapping[str, Any],
    pln_routing: Mapping[str, Any],
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compare per-head semantic enrichment and attention entropy between PLN and Base."""
    head_ids = list(base_routing["head_order"])
    per_head_diff: dict[str, dict[str, Any]] = {}
    for hid in head_ids:
        bh = base_routing["per_head"][hid]
        ph = pln_routing["per_head"][hid]
        metric_deltas = {
            m: float(ph["semantics"][m]["mean_enrichment"] - bh["semantics"][m]["mean_enrichment"])
            for m in CHESS_SEMANTIC_ROUTING_METRICS
        }
        per_head_diff[hid] = {
            "head_id": hid,
            "layer": bh["layer"],
            "head": bh["head"],
            "base_dominant_role": bh["dominant_semantic_role"],
            "pln_dominant_role": ph["dominant_semantic_role"],
            "role_changed": bh["dominant_semantic_role"] != ph["dominant_semantic_role"],
            "delta_entropy_mean": float(ph["entropy_mean"] - bh["entropy_mean"]),
            "delta_entropy_slope": float(ph["entropy_slope"] - bh["entropy_slope"]),
            "delta_enrichment": metric_deltas,
        }

    k_eff = max(1, min(top_k, len(head_ids)))
    top_shifts: dict[str, list[str]] = {
        "largest_abs_entropy_shift": sorted(
            head_ids, key=lambda h: abs(per_head_diff[h]["delta_entropy_mean"]), reverse=True
        )[:k_eff],
        "most_sharpened_in_pln": sorted(
            head_ids, key=lambda h: per_head_diff[h]["delta_entropy_mean"]
        )[:k_eff],
        "most_broadened_in_pln": sorted(
            head_ids, key=lambda h: per_head_diff[h]["delta_entropy_mean"], reverse=True
        )[:k_eff],
    }
    for m in CHESS_SEMANTIC_ROUTING_METRICS:
        top_shifts[f"pln_gain_{m}"] = sorted(
            head_ids, key=lambda h: per_head_diff[h]["delta_enrichment"][m], reverse=True
        )[:k_eff]

    return sanitize_for_json(
        {
            "n_heads": len(head_ids),
            "n_role_changed": int(sum(1 for h in head_ids if per_head_diff[h]["role_changed"])),
            "mean_delta_entropy": float(
                np.mean([per_head_diff[h]["delta_entropy_mean"] for h in head_ids])
            ),
            "top_shifts": top_shifts,
            "per_head": per_head_diff,
        }
    )


def summarize_baseline_bundle(
    bundle: Mapping[str, Any],
    sf_wdl_probs: np.ndarray | None,
) -> dict[str, Any]:
    """Compute scalar baseline summary metrics (WDL Brier & policy entropy)."""
    wdl = np.asarray(bundle["wdl_probs"], dtype=np.float64)
    ent = np.asarray(bundle["policy_entropy"], dtype=np.float64)
    summary: dict[str, Any] = {
        "n_positions": int(wdl.shape[0]),
        "mean_policy_entropy": float(np.mean(ent)),
        "std_policy_entropy": float(np.std(ent)),
    }
    if sf_wdl_probs is not None:
        brier3 = np.sum((wdl - sf_wdl_probs) ** 2, axis=-1)
        pred_ev = wdl[:, 0] + 0.5 * wdl[:, 1]
        sf_ev = sf_wdl_probs[:, 0] + 0.5 * sf_wdl_probs[:, 1]
        summary["wdl_brier_3class"] = float(np.mean(brier3))
        summary["wdl_brier_ev"] = float(np.mean((pred_ev - sf_ev) ** 2))
        summary["ev_mae"] = float(np.mean(np.abs(pred_ev - sf_ev)))
    return sanitize_for_json(summary)


def summarize_sweep_wdl_and_flips(
    *,
    sweep_name: str,
    baseline_bundle: Mapping[str, Any],
    opposite_bundle: Mapping[str, Any],
    head_bundles: Mapping[str, Mapping[str, Any]],
    sf_wdl_probs: np.ndarray | None,
    routing_summary: Mapping[str, Any] | None = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute per-head flip rates, WDL-Brier paired stats (Holm-adjusted), and Gini sparsity."""
    base_moves = list(baseline_bundle["top1_moves"])
    opp_moves = list(opposite_bundle["top1_moves"])
    base_wdl = np.asarray(baseline_bundle["wdl_probs"], dtype=np.float64)
    base_ent = np.asarray(baseline_bundle["policy_entropy"], dtype=np.float64)
    n_pos = len(base_moves)
    head_ids = list(head_bundles.keys())

    base_brier = (
        np.sum((base_wdl - sf_wdl_probs) ** 2, axis=-1) if sf_wdl_probs is not None else None
    )

    per_head: dict[str, dict[str, Any]] = {}
    brier_pvals: dict[str, float] = {}

    for idx_h, hid in enumerate(head_ids):
        hb = head_bundles[hid]
        h_moves = list(hb["top1_moves"])
        h_wdl = np.asarray(hb["wdl_probs"], dtype=np.float64)
        h_ent = np.asarray(hb["policy_entropy"], dtype=np.float64)

        n_flips = int(sum(1 for hm, bm in zip(h_moves, base_moves, strict=True) if hm != bm))
        flip_rate = float(n_flips / n_pos)
        wilson = wilson_proportion_ci(n_flips, n_pos)
        opp_agree = float(
            sum(1 for hm, om in zip(h_moves, opp_moves, strict=True) if hm == om) / n_pos
        )
        wdl_l1 = float(np.mean(np.sum(np.abs(h_wdl - base_wdl), axis=-1)))

        layer_idx, head_idx = parse_head_id(hid)
        entry: dict[str, Any] = {
            "head_id": hid,
            "layer": layer_idx,
            "head": head_idx,
            "n_flips": n_flips,
            "flip_rate": flip_rate,
            "flip_wilson_ci95_low": float(
                wilson["ci_low"] if wilson["ci_low"] is not None else 0.0
            ),
            "flip_wilson_ci95_high": float(
                wilson["ci_high"] if wilson["ci_high"] is not None else 0.0
            ),
            "opposite_model_agreement_rate": opp_agree,
            "wdl_l1_shift": wdl_l1,
            "mean_policy_entropy": float(np.mean(h_ent)),
            "delta_policy_entropy": float(np.mean(h_ent - base_ent)),
        }

        if base_brier is not None and sf_wdl_probs is not None:
            h_brier = np.sum((h_wdl - sf_wdl_probs) ** 2, axis=-1)
            perm = paired_permutation_diff_pvalue(
                h_brier, base_brier, n_permutations=n_permutations, seed=seed + idx_h * 37
            )
            boot = paired_bootstrap_mean_diff_ci(
                h_brier, base_brier, n_bootstrap=n_bootstrap, seed=seed + idx_h * 37 + 13
            )
            brier_pvals[hid] = float(perm["p_two_sided"])
            entry["wdl_brier"] = {
                "mean_intervened": float(np.mean(h_brier)),
                "mean_baseline": float(np.mean(base_brier)),
                "delta": float(np.mean(h_brier - base_brier)),
                "ci95_low": float(boot["ci_low"]),
                "ci95_high": float(boot["ci_high"]),
                "p_two_sided": float(perm["p_two_sided"]),
                "p_one_sided_greater": float(perm["p_one_sided_greater"]),
                "p_one_sided_less": float(perm["p_one_sided_less"]),
            }

        per_head[hid] = entry

    sig_brier: list[str] = []
    if brier_pvals:
        brier_holm = holm_bonferroni_adjust(brier_pvals)
        for hid in head_ids:
            p_h = float(brier_holm[hid])
            per_head[hid]["wdl_brier"]["p_two_holm"] = p_h
            per_head[hid]["wdl_brier"]["significant_holm"] = bool(p_h < alpha)
            if p_h < alpha:
                sig_brier.append(hid)

    ranked_flip = sorted(
        head_ids,
        key=lambda h: (per_head[h]["flip_rate"], per_head[h]["wdl_l1_shift"]),
        reverse=True,
    )
    ranked_l1 = sorted(head_ids, key=lambda h: per_head[h]["wdl_l1_shift"], reverse=True)
    rankings: dict[str, list[str]] = {
        "by_flip_rate": ranked_flip,
        "by_wdl_l1_shift": ranked_l1,
    }

    flip_vals = np.asarray([per_head[h]["flip_rate"] for h in head_ids], dtype=np.float64)
    k_share = min(8, len(head_ids))
    flip_sum = float(np.sum(flip_vals))
    sparsity: dict[str, Any] = {
        "top_k": k_share,
        "gini_flip_rate": compute_gini_coefficient(flip_vals),
        "topk_share_flip_rate": (
            float(sum(per_head[h]["flip_rate"] for h in ranked_flip[:k_share]) / flip_sum)
            if flip_sum > 1e-15
            else 0.0
        ),
    }

    if brier_pvals:
        ranked_abs_br = sorted(
            head_ids, key=lambda h: abs(per_head[h]["wdl_brier"]["delta"]), reverse=True
        )
        ranked_br_deg = sorted(
            head_ids, key=lambda h: per_head[h]["wdl_brier"]["delta"], reverse=True
        )
        ranked_br_imp = sorted(head_ids, key=lambda h: per_head[h]["wdl_brier"]["delta"])
        rankings["by_abs_brier_delta"] = ranked_abs_br
        rankings["by_brier_degradation"] = ranked_br_deg
        rankings["by_brier_improvement"] = ranked_br_imp

        abs_br_vals = np.asarray(
            [abs(per_head[h]["wdl_brier"]["delta"]) for h in head_ids], dtype=np.float64
        )
        br_sum = float(np.sum(abs_br_vals))
        sparsity["gini_abs_brier_delta"] = compute_gini_coefficient(abs_br_vals)
        sparsity["topk_share_abs_brier_delta"] = (
            float(
                sum(abs(per_head[h]["wdl_brier"]["delta"]) for h in ranked_abs_br[:k_share])
                / br_sum
            )
            if br_sum > 1e-15
            else 0.0
        )

    # Per-layer summary
    layer_buckets: dict[int, list[str]] = {}
    for hid in head_ids:
        layer_buckets.setdefault(int(per_head[hid]["layer"]), []).append(hid)
    per_layer: dict[str, dict[str, Any]] = {}
    for li in sorted(layer_buckets):
        hids = layer_buckets[li]
        layer_entry: dict[str, Any] = {
            "layer": li,
            "n_heads": len(hids),
            "mean_flip_rate": float(np.mean([per_head[h]["flip_rate"] for h in hids])),
            "max_flip_rate": float(np.max([per_head[h]["flip_rate"] for h in hids])),
            "mean_wdl_l1_shift": float(np.mean([per_head[h]["wdl_l1_shift"] for h in hids])),
        }
        if brier_pvals:
            layer_entry["mean_delta_wdl_brier"] = float(
                np.mean([per_head[h]["wdl_brier"]["delta"] for h in hids])
            )
            layer_entry["mean_abs_delta_wdl_brier"] = float(
                np.mean([abs(per_head[h]["wdl_brier"]["delta"]) for h in hids])
            )
            layer_entry["n_significant_brier_holm"] = int(
                sum(1 for h in hids if per_head[h]["wdl_brier"]["significant_holm"])
            )
        per_layer[f"L{li}"] = layer_entry

    # Optional structure-function coupling against attention routing scores
    coupling: dict[str, dict[str, dict[str, float]]] | None = None
    if routing_summary is not None and "per_head" in routing_summary:
        r_per = routing_summary["per_head"]
        shared = [h for h in head_ids if h in r_per]
        if len(shared) >= 3:
            targets: dict[str, list[float]] = {
                "flip_rate": [per_head[h]["flip_rate"] for h in shared],
                "wdl_l1_shift": [per_head[h]["wdl_l1_shift"] for h in shared],
            }
            if brier_pvals:
                targets["abs_delta_wdl_brier"] = [
                    abs(per_head[h]["wdl_brier"]["delta"]) for h in shared
                ]
            feats: dict[str, list[float]] = {
                m: [float(r_per[h]["semantics"][m]["mean_enrichment"]) for h in shared]
                for m in CHESS_SEMANTIC_ROUTING_METRICS
            }
            feats["entropy_mean"] = [float(r_per[h]["entropy_mean"]) for h in shared]
            feats["entropy_slope"] = [float(r_per[h]["entropy_slope"]) for h in shared]
            coupling = {}
            for t_name, t_vals in targets.items():
                coupling[t_name] = {}
                for f_name, f_vals in feats.items():
                    rho, p_val = spearman_rank_correlation(t_vals, f_vals)
                    coupling[t_name][f_name] = {
                        "spearman_rho": float(rho),
                        "p_value": float(p_val),
                    }

    return sanitize_for_json(
        {
            "sweep_name": sweep_name,
            "n_positions": n_pos,
            "n_heads": len(head_ids),
            "rankings": rankings,
            "significant_heads_brier_holm": sig_brier,
            "circuit_sparsity": sparsity,
            "per_layer_summary": per_layer,
            "structure_function_coupling": coupling,
            "per_head": per_head,
        }
    )


def run_interp19_pipeline(
    *,
    base_ckpt: Path,
    pln_ckpt: Path,
    bench_jsonl: Path,
    out_dir: Path,
    device: torch.device,
    batch_size: int = 64,
    num_loops: int = 8,
    sf_wdl_cache: Path | None = None,
    embedded_wdl_map: Mapping[str, Sequence[float]] | None = None,
    ref_logits_path: Path | None = None,
    cumulative_ks: Sequence[int] = DEFAULT_CUMULATIVE_KS,
    max_positions: int | None = None,
    max_heads: int | None = None,
    verify_parity: bool = True,
    cpu_threads: int = 2,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Execute full INTERP #19 (Stages A, B, C) and write all JSON artifacts."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg = configure_fp32_determinism(device, cpu_threads=cpu_threads)
    _log(
        f"Starting INTERP #19 pipeline on {device} (batch_size={batch_size}, "
        f"R={num_loops}, max_positions={max_positions}, max_heads={max_heads})"
    )

    fens, phases = load_bench_positions(bench_jsonl, max_positions=max_positions)
    n_pos = len(fens)
    x_cpu, legal_masks = encode_positions_and_legal_masks(fens, flip_if_black=True)
    sf_wdl_probs = load_sf_wdl_probs(
        fens, cache_path=sf_wdl_cache, embedded_wdl_map=embedded_wdl_map
    )
    _log(
        f"Loaded {n_pos} bench positions from {bench_jsonl.name} "
        f"(sf_wdl_probs={'loaded' if sf_wdl_probs is not None else 'unavailable'})"
    )

    t_load0 = time.perf_counter()
    model_base = load_chess_transformer_checkpoint(
        base_ckpt, preset="loop_50m", looped=True, device=device, strict=True
    )
    model_pln = load_chess_transformer_checkpoint(
        pln_ckpt, preset="loop_50m", looped=True, device=device, strict=True
    )
    model_base.eval()
    model_pln.eval()
    load_sec = time.perf_counter() - t_load0
    _log(f"Loaded Base & PLN Loop-50M checkpoints on {device} in {load_sec:.2f}s")

    # Auto-discover ref_logits.json next to base_ckpt if not explicitly supplied
    resolved_ref = ref_logits_path
    if resolved_ref is None:
        cand = base_ckpt.parent / "ref_logits.json"
        if cand.is_file():
            resolved_ref = cand

    parity_report: dict[str, Any] | None = None
    if verify_parity:
        t_par0 = time.perf_counter()
        parity_report = verify_fp32_parity(
            model_base=model_base,
            model_pln=model_pln,
            x_cpu=x_cpu,
            fens=fens,
            device=device,
            num_loops=num_loops,
            ref_logits_path=resolved_ref,
        )
        _log(f"FP32 parity check PASSED in {time.perf_counter() - t_par0:.2f}s: {parity_report}")

    x_dev = x_cpu.to(device)
    n_core = len(model_base.core_blocks)
    n_heads = int(model_base.config.n_heads)
    all_heads = enumerate_core_heads(n_core, n_heads)
    if max_heads is not None:
        all_heads = all_heads[: max(1, int(max_heads))]
    head_ids = [format_head_id(li, hi) for li, hi in all_heads]

    # ------------------------------------------------------------------
    # Stage A: Attention Routing Forensics (Base R=8 & PLN R=8)
    # ------------------------------------------------------------------
    t_a0 = time.perf_counter()
    _log(f"Stage A: Extracting Base R={num_loops} head outputs + attention weights...")
    base_extracted = extract_core_head_outputs(
        model_base,
        x_dev,
        num_loops=num_loops,
        batch_size=batch_size,
        return_attention_weights=True,
        return_outputs=True,
    )
    base_routing = compute_head_attention_routing_scores(
        base_extracted["attention_weights"],
        fens,
        loops=base_extracted["loops"],
        layers=base_extracted["layers"],
        flip_if_black=True,
        top_k=8,
    )
    # Free 1.2 GiB attention matrix immediately while retaining head_outputs & head_means
    base_extracted["attention_weights"] = None
    gc.collect()

    _log(f"Stage A: Extracting PLN R={num_loops} head outputs + attention weights...")
    pln_extracted = extract_core_head_outputs(
        model_pln,
        x_dev,
        num_loops=num_loops,
        batch_size=batch_size,
        return_attention_weights=True,
        return_outputs=True,
    )
    pln_routing = compute_head_attention_routing_scores(
        pln_extracted["attention_weights"],
        fens,
        loops=pln_extracted["loops"],
        layers=pln_extracted["layers"],
        flip_if_black=True,
        top_k=8,
    )
    pln_extracted["attention_weights"] = None
    gc.collect()

    routing_diff = compute_base_vs_pln_routing_diff(base_routing, pln_routing, top_k=8)
    stage_a_sec = time.perf_counter() - t_a0
    _log(f"Stage A complete in {stage_a_sec:.2f}s (48 heads x {num_loops} loops for Base & PLN)")

    routing_payload = {
        "meta": {
            "n_positions": n_pos,
            "num_loops": num_loops,
            "n_core": n_core,
            "n_heads": n_heads,
            "n_total_heads": n_core * n_heads,
            "stage_a_sec": round(stage_a_sec, 3),
        },
        "base_r8": base_routing,
        "pln_r8": pln_routing,
        "base_vs_pln_diff": routing_diff,
    }
    _atomic_write_json(out_dir / "interp19_routing.json", routing_payload)

    base_bundle = decode_output_bundle(base_extracted["outputs"], fens, legal_masks)
    pln_bundle = decode_output_bundle(pln_extracted["outputs"], fens, legal_masks)
    base_summary = summarize_baseline_bundle(base_bundle, sf_wdl_probs)
    pln_summary = summarize_baseline_bundle(pln_bundle, sf_wdl_probs)
    base_pln_agree = float(
        sum(
            1
            for bm, pm in zip(base_bundle["top1_moves"], pln_bundle["top1_moves"], strict=True)
            if bm == pm
        )
        / n_pos
    )
    _log(
        f"Baselines decoded: Base-vs-PLN top-1 agreement={base_pln_agree:.3f}, "
        f"Base WDL-Brier={base_summary.get('wdl_brier_3class')}, "
        f"PLN WDL-Brier={pln_summary.get('wdl_brier_3class')}"
    )

    # ------------------------------------------------------------------
    # Stage B: 4 Full 48-Head Causal Intervention Sweeps
    # ------------------------------------------------------------------
    t_b0 = time.perf_counter()
    sweep_bundles: dict[str, dict[str, dict[str, Any]]] = {name: {} for name in SWEEP_NAMES}
    sweep_timings: dict[str, float] = {}

    for sweep_name in SWEEP_NAMES:
        t_sw0 = time.perf_counter()
        _log(f"Stage B [{sweep_name}]: Running {len(all_heads)} single-head interventions...")
        for idx_h, (li, hi) in enumerate(all_heads):
            hid = format_head_id(li, hi)
            if sweep_name == "base_zero_ablation":
                res = run_with_head_intervention(
                    model_base,
                    x_dev,
                    heads=[(li, hi)],
                    mode="zero",
                    num_loops=num_loops,
                    batch_size=batch_size,
                )
            elif sweep_name == "base_mean_ablation":
                res = run_with_head_intervention(
                    model_base,
                    x_dev,
                    heads=[(li, hi)],
                    mode="mean",
                    num_loops=num_loops,
                    mean_head_outputs=base_extracted,
                    batch_size=batch_size,
                )
            elif sweep_name == "base_patched_from_pln":
                res = patch_heads_between_models(
                    model_base,
                    model_pln,
                    x_dev,
                    heads=[(li, hi)],
                    num_loops=num_loops,
                    batch_size=batch_size,
                    donor_cache=pln_extracted,
                )
            else:  # pln_patched_from_base
                res = patch_heads_between_models(
                    model_pln,
                    model_base,
                    x_dev,
                    heads=[(li, hi)],
                    num_loops=num_loops,
                    batch_size=batch_size,
                    donor_cache=base_extracted,
                )
            sweep_bundles[sweep_name][hid] = decode_output_bundle(res["outputs"], fens, legal_masks)
            if (idx_h + 1) % 16 == 0 or (idx_h + 1) == len(all_heads):
                _log(
                    f"  [{sweep_name}] {idx_h + 1}/{len(all_heads)} heads "
                    f"({time.perf_counter() - t_sw0:.1f}s)"
                )
        sweep_timings[sweep_name] = round(time.perf_counter() - t_sw0, 3)

    stage_b_sec = time.perf_counter() - t_b0
    _log(f"Stage B complete in {stage_b_sec:.2f}s")

    # Compute Stage B WDL-Brier + flip-rate localization summaries
    stage_b_summaries: dict[str, dict[str, Any]] = {}
    for sweep_name in SWEEP_NAMES:
        is_pln_recipient = sweep_name == "pln_patched_from_base"
        stage_b_summaries[sweep_name] = summarize_sweep_wdl_and_flips(
            sweep_name=sweep_name,
            baseline_bundle=pln_bundle if is_pln_recipient else base_bundle,
            opposite_bundle=base_bundle if is_pln_recipient else pln_bundle,
            head_bundles=sweep_bundles[sweep_name],
            sf_wdl_probs=sf_wdl_probs,
            routing_summary=pln_routing if is_pln_recipient else base_routing,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # Stage C: Cumulative Top-k Circuit Curves (k in {1, 2, 4, 8, 12, 16})
    # ------------------------------------------------------------------
    t_c0 = time.perf_counter()
    valid_ks = sorted({int(k) for k in cumulative_ks if 1 <= int(k) <= len(all_heads)})
    _log(f"Stage C: Running cumulative top-k circuit curves for k={valid_ks}...")

    cumulative_raw: dict[str, dict[str, dict[str, Any]]] = {}
    cumulative_summary: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}

    base_brier_mean = base_summary.get("wdl_brier_3class")
    pln_brier_mean = pln_summary.get("wdl_brier_3class")
    brier_gap_base_minus_pln = (
        float(base_brier_mean - pln_brier_mean)
        if (base_brier_mean is not None and pln_brier_mean is not None)
        else None
    )

    for sweep_name in SWEEP_NAMES:
        sw_sum = stage_b_summaries[sweep_name]
        is_pln_recipient = sweep_name == "pln_patched_from_base"
        ref_bundle = pln_bundle if is_pln_recipient else base_bundle
        opp_bundle = base_bundle if is_pln_recipient else pln_bundle
        ref_moves = list(ref_bundle["top1_moves"])
        opp_moves = list(opp_bundle["top1_moves"])
        ref_brier_mean = pln_brier_mean if is_pln_recipient else base_brier_mean

        # Rank criteria: WDL-Brier (directional!) + pure top-1 move-flip rate
        ranking_lists: dict[str, list[str]] = {
            "by_flip_rate": list(sw_sum["rankings"]["by_flip_rate"]),
        }
        if sf_wdl_probs is not None:
            if sweep_name == "base_patched_from_pln":
                ranking_lists["by_wdl_brier"] = list(sw_sum["rankings"]["by_brier_improvement"])
            else:
                ranking_lists["by_wdl_brier"] = list(sw_sum["rankings"]["by_brier_degradation"])

        cumulative_raw[sweep_name] = {}
        cumulative_summary[sweep_name] = {}

        for rank_name, ordered_hids in ranking_lists.items():
            cumulative_raw[sweep_name][rank_name] = {}
            curve_rows: list[dict[str, Any]] = []

            for k in valid_ks:
                sel_hids = ordered_hids[:k]
                cache_key = (sweep_name, tuple(sorted(sel_hids)))
                if k == 1 and sel_hids[0] in sweep_bundles[sweep_name]:
                    bundle_k = sweep_bundles[sweep_name][sel_hids[0]]
                elif cache_key in eval_cache:
                    bundle_k = eval_cache[cache_key]
                else:
                    sel_pairs = [parse_head_id(hid) for hid in sel_hids]
                    if sweep_name == "base_zero_ablation":
                        res_k = run_with_head_intervention(
                            model_base,
                            x_dev,
                            heads=sel_pairs,
                            mode="zero",
                            num_loops=num_loops,
                            batch_size=batch_size,
                        )
                    elif sweep_name == "base_mean_ablation":
                        res_k = run_with_head_intervention(
                            model_base,
                            x_dev,
                            heads=sel_pairs,
                            mode="mean",
                            num_loops=num_loops,
                            mean_head_outputs=base_extracted,
                            batch_size=batch_size,
                        )
                    elif sweep_name == "base_patched_from_pln":
                        res_k = patch_heads_between_models(
                            model_base,
                            model_pln,
                            x_dev,
                            heads=sel_pairs,
                            num_loops=num_loops,
                            batch_size=batch_size,
                            donor_cache=pln_extracted,
                        )
                    else:
                        res_k = patch_heads_between_models(
                            model_pln,
                            model_base,
                            x_dev,
                            heads=sel_pairs,
                            num_loops=num_loops,
                            batch_size=batch_size,
                            donor_cache=base_extracted,
                        )
                    bundle_k = decode_output_bundle(res_k["outputs"], fens, legal_masks)
                    eval_cache[cache_key] = bundle_k

                cumulative_raw[sweep_name][rank_name][str(k)] = {
                    "k": k,
                    "head_ids": sel_hids,
                    **_pack_raw_bundle(bundle_k),
                }

                k_moves = list(bundle_k["top1_moves"])
                k_wdl = np.asarray(bundle_k["wdl_probs"], dtype=np.float64)
                k_ent = np.asarray(bundle_k["policy_entropy"], dtype=np.float64)
                n_flips = int(sum(1 for a, b in zip(k_moves, ref_moves, strict=True) if a != b))
                opp_agree = float(
                    sum(1 for a, b in zip(k_moves, opp_moves, strict=True) if a == b) / n_pos
                )
                row: dict[str, Any] = {
                    "k": k,
                    "head_ids": sel_hids,
                    "n_flips": n_flips,
                    "flip_rate": float(n_flips / n_pos),
                    "opposite_model_agreement_rate": opp_agree,
                    "mean_policy_entropy": float(np.mean(k_ent)),
                }
                if sf_wdl_probs is not None and ref_brier_mean is not None:
                    k_brier = float(np.mean(np.sum((k_wdl - sf_wdl_probs) ** 2, axis=-1)))
                    delta_br = float(k_brier - ref_brier_mean)
                    row["wdl_brier_3class"] = k_brier
                    row["delta_wdl_brier"] = delta_br
                    if (
                        brier_gap_base_minus_pln is not None
                        and abs(brier_gap_base_minus_pln) > 1e-12
                    ):
                        if sweep_name == "base_patched_from_pln":
                            row["brier_gap_recovery_pct"] = float(
                                (-delta_br / brier_gap_base_minus_pln) * 100.0
                            )
                        elif sweep_name == "pln_patched_from_base":
                            row["brier_gap_erasure_pct"] = float(
                                (delta_br / brier_gap_base_minus_pln) * 100.0
                            )
                curve_rows.append(row)
            cumulative_summary[sweep_name][rank_name] = curve_rows

    stage_c_sec = time.perf_counter() - t_c0
    _log(f"Stage C complete in {stage_c_sec:.2f}s ({len(eval_cache)} unique multi-head passes)")

    # Count exact unique (fen, move_uci) pairs for downstream local SF 17.1 depth=12 scoring
    unique_pairs: set[tuple[str, str]] = set()
    for mv_list in (base_bundle["top1_moves"], pln_bundle["top1_moves"]):
        for fen, uci in zip(fens, mv_list, strict=True):
            unique_pairs.add((fen, uci))
    for sw_map in sweep_bundles.values():
        for hb in sw_map.values():
            for fen, uci in zip(fens, hb["top1_moves"], strict=True):
                unique_pairs.add((fen, uci))
    for rank_map in cumulative_raw.values():
        for k_map in rank_map.values():
            for entry in k_map.values():
                for fen, uci in zip(fens, entry["top1_moves"], strict=True):
                    unique_pairs.add((fen, uci))

    # Write compact raw predictions JSON (compact indent=None keeps file ~4 MB!)
    raw_predictions = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runtime": runtime_cfg,
            "num_loops": num_loops,
            "n_positions": n_pos,
            "n_heads_swept": len(all_heads),
            "head_order": head_ids,
            "sf_wdl_available": sf_wdl_probs is not None,
            "unique_fen_move_pairs": len(unique_pairs),
        },
        "fens": fens,
        "phases": phases,
        "sf_wdl_probs": _round_nested(sf_wdl_probs, 6) if sf_wdl_probs is not None else None,
        "baselines": {
            "base_r8": _pack_raw_bundle(base_bundle),
            "pln_r8": _pack_raw_bundle(pln_bundle),
        },
        "sweeps": {
            sweep_name: {hid: _pack_raw_bundle(sweep_bundles[sweep_name][hid]) for hid in head_ids}
            for sweep_name in SWEEP_NAMES
        },
        "cumulative_topk_curves": cumulative_raw,
    }
    _atomic_write_json(out_dir / "interp19_raw_predictions.json", raw_predictions, indent=None)

    git_sha: str | None = None
    try:
        git_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = None

    total_sec = time.perf_counter() - t_start
    master_output = {
        "meta": {
            "experiment": "INTERP_19_48HEAD_RECURRENT_CIRCUITS",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": git_sha,
            "runtime": runtime_cfg,
            "base_ckpt": str(base_ckpt),
            "pln_ckpt": str(pln_ckpt),
            "bench_jsonl": str(bench_jsonl),
            "n_positions": n_pos,
            "num_loops": num_loops,
            "n_core": n_core,
            "n_heads": n_heads,
            "n_heads_swept": len(all_heads),
            "batch_size": batch_size,
            "cumulative_ks": valid_ks,
            "sf_wdl_available": sf_wdl_probs is not None,
        },
        "parity_check": parity_report,
        "timing": {
            "load_sec": round(load_sec, 3),
            "stage_a_routing_sec": round(stage_a_sec, 3),
            "stage_b_sweeps_sec": round(stage_b_sec, 3),
            "stage_b_by_sweep_sec": sweep_timings,
            "stage_c_cumulative_sec": round(stage_c_sec, 3),
            "total_wall_sec": round(total_sec, 3),
        },
        "baselines": {
            "base_r8": base_summary,
            "pln_r8": pln_summary,
            "base_vs_pln_top1_agreement": base_pln_agree,
            "brier_gap_base_minus_pln": brier_gap_base_minus_pln,
        },
        "stage_a_routing_summary": {
            "base_r8_top_heads_by_metric": base_routing["top_heads_by_metric"],
            "base_r8_loop_entropy_profile": base_routing["loop_entropy_profile"],
            "pln_r8_top_heads_by_metric": pln_routing["top_heads_by_metric"],
            "pln_r8_loop_entropy_profile": pln_routing["loop_entropy_profile"],
            "base_vs_pln_top_shifts": routing_diff["top_shifts"],
            "base_vs_pln_n_role_changed": routing_diff["n_role_changed"],
            "base_vs_pln_mean_delta_entropy": routing_diff["mean_delta_entropy"],
        },
        "stage_b_sweeps_summary": stage_b_summaries,
        "stage_c_cumulative_summary": cumulative_summary,
        "unique_move_inventory": {
            "total_unique_fen_move_pairs": len(unique_pairs),
            "raw_predictions_file": "interp19_raw_predictions.json",
            "routing_file": "interp19_routing.json",
        },
    }
    _atomic_write_json(out_dir / "interp19_t4_outputs.json", master_output, indent=2)
    _log(
        f"INTERP #19 DONE in {total_sec:.1f}s! "
        f"Unique (fen, move) pairs={len(unique_pairs)}. "
        f"Outputs written to {out_dir}"
    )
    return master_output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="INTERP #19: 48-Head (6L x 8) Recurrent Attention-Head Causal Circuit Runner"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Execution device (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for forward passes (default: 64).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for INTERP #19 JSON artifacts.",
    )
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=DEFAULT_BASE_CKPT,
        help="Path to LoopChess-50M Base safetensors checkpoint.",
    )
    parser.add_argument(
        "--pln-ckpt",
        type=Path,
        default=DEFAULT_PLN_CKPT,
        help="Path to LoopChess-50M PLN safetensors checkpoint.",
    )
    parser.add_argument(
        "--bench-jsonl",
        type=Path,
        default=DEFAULT_BENCH_JSONL,
        help="Path to eval_benchmark_200.jsonl.",
    )
    parser.add_argument(
        "--sf-wdl-cache",
        type=Path,
        default=DEFAULT_SF_WDL_CACHE,
        help="Optional Stockfish 17.1 WDL cache JSON for exact WDL-Brier localization.",
    )
    parser.add_argument(
        "--ref-logits",
        type=Path,
        default=None,
        help="Optional ref_logits.json path for Base FP32 parity verification.",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=8,
        help="Number of recurrent loops R (default: 8).",
    )
    parser.add_argument(
        "--cumulative-ks",
        type=str,
        default="1,2,4,8,12,16",
        help="Comma-separated k values for Stage C cumulative top-k circuit curves.",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional cap on positions for fast local dry-run verification.",
    )
    parser.add_argument(
        "--max-heads",
        type=int,
        default=None,
        help="Optional cap on heads swept for fast local dry-run verification.",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip pre-flight FP32 parity check.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="CPU thread count when running on CPU (default: 2).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Paired bootstrap resamples for WDL-Brier 95%% CIs (default: 2000).",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=10000,
        help="Paired permutation resamples for WDL-Brier p-values (default: 10000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Deterministic RNG seed (default: 2026).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ks = tuple(int(tok.strip()) for tok in args.cumulative_ks.split(",") if tok.strip())
    device = _resolve_device(args.device)
    run_interp19_pipeline(
        base_ckpt=args.base_ckpt,
        pln_ckpt=args.pln_ckpt,
        bench_jsonl=args.bench_jsonl,
        out_dir=args.out_dir,
        device=device,
        batch_size=args.batch_size,
        num_loops=args.num_loops,
        sf_wdl_cache=args.sf_wdl_cache,
        ref_logits_path=args.ref_logits,
        cumulative_ks=ks,
        max_positions=args.max_positions,
        max_heads=args.max_heads,
        verify_parity=not args.skip_parity,
        cpu_threads=args.threads,
        n_bootstrap=args.n_bootstrap,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
