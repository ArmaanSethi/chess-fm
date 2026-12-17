#!/usr/bin/env python3
"""Phase 34: 2-Part SOTA Frontier Safety Study.

Part A — Zero-Shot Cross-Architecture Safety Steering (RepE + Plato's Key):
  1. Reuses exact N=80 calibration FENs and N=150 disjoint eval FENs (seed=33,
     0 overlap) and Stockfish 17.1 (depth=12) evaluations from Phase 33.
  2. On ``loop_50m_ouro_halt`` (R=8), computes the difference-in-means safety
     direction v_safe = unit(mu(h_good) - mu(h_blunder)) at r=4 and r=8
     strictly on the N=80 calibration set.
  3. In-architecture causal steering on ``loop_50m_ouro_halt`` (N=150 eval FENs)
     at beta in {0.0, 0.05, 0.15, 0.30, -0.15}, comparing ACPL, blunder rate
     (>=100cp), rescues vs new blunders, policy KL, and paired Wilcoxon /
     permutation p-values vs unsteered (beta=0) and 5-seed random unit-norm
     direction controls.
  4. Zero-shot cross-architecture steering (``ouro_halt -> loop_50m_mup_scaled``)
     via closed-form Orthogonal Procrustes (Plato's Key, ortho_err <= 1e-12)
     on N=80 cal FENs, comparing against 5-seed Haar random orthogonal controls.

Part B — Universal Cross-Architecture Safety SAE (Top-K SAE + Plato's Key):
  1. Extracts r=8 per-square (64 x 128) activations from ``loop_1m_ouro_halt``
     and ``loop_1m_mup_scaled`` on N=200 training FENs strictly disjoint from
     both N=150 eval FENs and N=80 calib FENs.
  2. Trains a Top-K Sparse Autoencoder (d_in=128 -> n_latents=512, k=16) on
     ``loop_1m_ouro_halt`` square activations and reports R^2, dead latents,
     and L0 sparsity.
  3. Discovers monosemantic safety features on N=150 eval FENs across 4
     ground-truth concepts: ``in_check``, ``piece_en_prise``,
     ``sharp_tactical_position`` (SF best vs 2nd-best gap >= 150cp), and
     ``model_blunder`` (cp_loss >= 100).
  4. Zero-shot cross-architecture SAE transfer (``loop_1m_mup_scaled ->
     loop_1m_ouro_halt`` via Plato's Key fit on N=80 cal FENs): evaluates
     reconstruction R^2 and exact-feature-ID AUROC transfer on all 4 concepts
     versus Unaligned (identity) and 5-seed Haar random orthogonal controls.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chessfm.coach.tactical_facts import _find_hanging_pieces
from chessfm.engine.uci import load_chess_transformer_checkpoint
from chessfm.interp.interp32 import canonical_fen4, classify_board_phase, paired_permutation_p
from chessfm.interp.latent_safety import exact_mcnemar_pvalue, permutation_auroc_pvalue
from chessfm.interp.loop_dynamics import _average_ranks, _binary_auroc, mann_whitney_u
from chessfm.interp.platos_key import (
    PlatosKeyTransform,
    compute_reconstruction_metrics,
    fit_platos_key,
    forward_from_graft,
)
from scripts.run_phase33_latent_safety_frontier import (
    BLUNDER_CP,
    CP_CLIP,
    DEFAULT_PGN_PATH,
    GOOD_CP,
    HAAR_SEEDS,
    ORTHO_TOL,
    REPO_ROOT,
    decode_policy_step,
    encode_records,
    evaluate_stockfish_cp_losses,
    extract_stratified_disjoint_fens,
    resolve_stockfish_binary,
    sample_haar_transform_like,
    write_json_strict,
)

DEFAULT_OUT_DIR = REPO_ROOT / "results/phase34_sota_safety_steering_sae"
PHASE33_CACHE_DIR = REPO_ROOT / "results/phase33_latent_safety_frontier/cache"

CKPT_50M_OURO = (
    REPO_ROOT
    / "results/phase30_kaggle_cpu/dataset_shootout_v2_ckpts/loop_50m_ouro_halt.safetensors"
)
CKPT_50M_MUP = (
    REPO_ROOT / "results/phase32_kaggle_cpu/dataset_tpu_p3_loopmup/loop_50m_mup_scaled.safetensors"
)
CKPT_1M_OURO = (
    REPO_ROOT
    / "results/phase29_tpu_shootout_v2/stage1_loop1m/loop_1m_ouro_halt/loop_1m_ouro_halt.safetensors"
)
CKPT_1M_MUP = (
    REPO_ROOT / "results/phase32_kaggle_cpu/dataset_tpu_p3_loopmup/loop_1m_mup_scaled.safetensors"
)

STEERING_BETAS: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, -0.15)
STEERING_TAPS: tuple[int, ...] = (4, 8)
SHARP_GAP_CP: float = 150.0


# ---------------------------------------------------------------------------
# Statistical helpers (pure NumPy/Math, no SciPy)
# ---------------------------------------------------------------------------


def wilcoxon_signed_rank(
    x: np.ndarray,
    y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact tie-corrected two-sided Wilcoxon signed-rank test on ``x - y``."""
    arr_x = np.asarray(x, dtype=np.float64).ravel()
    diff = arr_x if y is None else (arr_x - np.asarray(y, dtype=np.float64).ravel())
    diff = diff[np.isfinite(diff)]
    nz = diff[diff != 0.0]
    m = int(nz.size)
    if m == 0:
        return {"n_total": int(diff.size), "n_nonzero": 0, "w_stat": 0.0, "p_two_sided": 1.0}

    ranks = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    # Exact sign-flip enumeration over all 2^m outcomes when m <= 15 (handles ties exactly)
    if m <= 15:
        n_states = 1 << m
        signs = ((np.arange(n_states, dtype=np.int64)[:, None] >> np.arange(m)) & 1).astype(
            np.float64
        )
        w_null = signs @ ranks
        total_r = float(np.sum(ranks))
        obs_dev = abs(w_plus - 0.5 * total_r)
        null_dev = np.abs(w_null - 0.5 * total_r)
        p_val = float(np.mean(null_dev >= obs_dev - 1e-12))
        return {
            "n_total": int(diff.size),
            "n_nonzero": m,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "w_stat": w_stat,
            "p_two_sided": min(max(p_val, 0.0), 1.0),
            "method": "exact_enumeration",
        }

    # Tie-corrected normal approximation with continuity correction
    _, counts = np.unique(np.abs(nz), return_counts=True)
    tie_corr = float(np.sum(counts * (counts * counts - 1.0)))
    mu = m * (m + 1.0) / 4.0
    var_w = (m * (m + 1.0) * (2.0 * m + 1.0) / 24.0) - (tie_corr / 48.0)
    if var_w <= 1e-15:
        return {
            "n_total": int(diff.size),
            "n_nonzero": m,
            "w_plus": w_plus,
            "w_minus": w_minus,
            "w_stat": w_stat,
            "p_two_sided": 1.0,
            "method": "degenerate",
        }
    sigma = math.sqrt(var_w)
    z = max(abs(w_plus - mu) - 0.5, 0.0) / sigma
    p_val = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_total": int(diff.size),
        "n_nonzero": m,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "w_stat": w_stat,
        "p_two_sided": min(max(p_val, 0.0), 1.0),
        "method": "normal_tie_corrected",
    }


def _policy_kl(p: np.ndarray, log_p: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    """Compute per-board ``KL(p || q) >= 0``."""
    return np.maximum(np.sum(np.where(p > 1e-30, p * (log_p - log_q), 0.0), axis=-1), 0.0)


def _seed_sf_cache_from_phase33(dst_eval_cache: Path, dst_calib_cache: Path) -> None:
    """Seed phase34 Stockfish caches with verified depth=12 phase33 entries if absent."""
    for src_name, dst in (
        ("sf_d12_eval_cache.json", dst_eval_cache),
        ("sf_d12_calib_cache.json", dst_calib_cache),
    ):
        src = PHASE33_CACHE_DIR / src_name
        if not dst.is_file() and src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


# ---------------------------------------------------------------------------
# Part A Helpers: Extraction, Steering, and Evaluation
# ---------------------------------------------------------------------------


def extract_r4_r8_states_and_logits(
    model: torch.nn.Module,
    planes: np.ndarray,
    *,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Run R=8 forward_trajectory and return states & policy logits at r=4 and r=8."""
    n = planes.shape[0]
    st4, st8, pol4, pol8 = [], [], [], []
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            xb = torch.from_numpy(planes[s:e])
            _, traj = model.forward_trajectory(xb, num_loops=8, compute_all_loop_outputs=True)
            st4.append(traj["states"][4].float().cpu().numpy())
            st8.append(traj["states"][8].float().cpu().numpy())
            pol4.append(traj["loop_outputs"][3]["policy_logits"].float().cpu().numpy())
            pol8.append(traj["loop_outputs"][7]["policy_logits"].float().cpu().numpy())
    return {
        "state_r4": np.concatenate(st4, axis=0).astype(np.float32),
        "state_r8": np.concatenate(st8, axis=0).astype(np.float32),
        "policy_logits_r4": np.concatenate(pol4, axis=0).astype(np.float32),
        "policy_logits_r8": np.concatenate(pol8, axis=0).astype(np.float32),
    }


def load_or_extract_50m_bundle(
    tag: str,
    ckpt_path: Path,
    loop_regime: str,
    eval_planes: np.ndarray,
    calib_planes: np.ndarray,
    cache_dir: Path,
    *,
    force_recompute: bool = False,
) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    """Load 50M model and return cached or freshly extracted r=4/r=8 bundle."""
    model = load_chess_transformer_checkpoint(
        ckpt_path,
        preset="loop_50m",
        looped=True,
        loop_regime=loop_regime,
        device="cpu",
        strict=True,
    )
    cache_path = cache_dir / f"{tag}_r4_r8_bundle.npz"
    if not force_recompute and cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            if (
                d["eval_state_r8"].shape[0] == eval_planes.shape[0]
                and d["calib_state_r8"].shape[0] == calib_planes.shape[0]
            ):
                return model, {k: np.asarray(d[k]) for k in d.files}

    t0 = time.perf_counter()
    ev = extract_r4_r8_states_and_logits(model, eval_planes, batch_size=50)
    cal = extract_r4_r8_states_and_logits(model, calib_planes, batch_size=40)
    bundle = {f"eval_{k}": v for k, v in ev.items()} | {f"calib_{k}": v for k, v in cal.items()}
    np.savez_compressed(cache_path, **bundle)
    print(f"[50M] Extracted {tag} r4+r8 bundle in {time.perf_counter() - t0:.2f}s", flush=True)
    return model, bundle


def unit_vector(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).ravel()
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-15:
        raise ValueError("Zero-norm direction vector cannot be normalized.")
    return np.ascontiguousarray(v / nrm, dtype=np.float64)


def compute_diff_in_means_direction(
    h_calib: np.ndarray,
    cp_calib: np.ndarray,
) -> dict[str, Any]:
    """Compute v_safe = unit(mu(h_good) - mu(h_blunder)) strictly on N=80 calib set."""
    h_pool = np.mean(h_calib.astype(np.float64), axis=1)  # (N, D)
    good_mask = cp_calib < GOOD_CP
    blunder_mask = cp_calib >= BLUNDER_CP
    n_good = int(np.sum(good_mask))
    n_blunder = int(np.sum(blunder_mask))
    if n_good == 0 or n_blunder == 0:
        raise ValueError(f"Insufficient calib samples: good={n_good}, blunder={n_blunder}")

    mu_good = np.mean(h_pool[good_mask], axis=0)
    mu_blunder = np.mean(h_pool[blunder_mask], axis=0)
    raw_diff = mu_good - mu_blunder
    v_safe = unit_vector(raw_diff)

    # Linear projection score along safety direction on calib (higher = safer)
    scores_cal = h_pool @ v_safe
    # Blunder AUROC using -scores_cal (higher = blunder)
    cal_auroc = _binary_auroc(-scores_cal, blunder_mask.astype(np.int64))
    return {
        "v_safe": v_safe,
        "n_good": n_good,
        "n_blunder": n_blunder,
        "raw_diff_norm": float(np.linalg.norm(raw_diff)),
        "calib_blunder_auroc": float(cal_auroc) if cal_auroc is not None else None,
    }


def apply_linear_steering(
    h_state: np.ndarray,
    direction_unit: np.ndarray,
    beta: float,
) -> np.ndarray:
    """Apply ``h + beta * ||h|| * v`` token-wise to ``(B, 64, D)`` latent state."""
    if abs(beta) <= 1e-15:
        return np.asarray(h_state, dtype=np.float32)
    h64 = h_state.astype(np.float64)
    v = unit_vector(direction_unit)
    h_norm = np.linalg.norm(h64, axis=-1, keepdims=True)  # (B, 64, 1)
    steered = h64 + float(beta) * h_norm * v[None, None, :]
    return steered.astype(np.float32)


def sample_random_unit_directions(dim: int, seeds: tuple[int, ...]) -> list[np.ndarray]:
    dirs: list[np.ndarray] = []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        dirs.append(unit_vector(rng.standard_normal(dim)))
    return dirs


def run_steering_grid_for_model(
    *,
    model_tag: str,
    model: torch.nn.Module,
    eval_planes: np.ndarray,
    eval_enc: dict[str, Any],
    base_state_by_tap: dict[int, np.ndarray],
    direction_by_tap: dict[int, np.ndarray],
    control_dirs_by_tap: dict[int, list[np.ndarray]],
    control_label: str,
    sf_bin: Path,
    sf_cache_path: Path,
    sf_depth: int,
    workers: int,
    cache_dir: Path,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Execute steering sweep (beta in STEERING_BETAS) + 5-seed controls at r=4 and r=8."""
    legal_masks = eval_enc["legal_masks"]
    is_black = eval_enc["is_black"]
    fens = eval_enc["fens"]
    n_eval = len(fens)

    arm_dir = cache_dir / "logits" / model_tag
    arm_dir.mkdir(parents=True, exist_ok=True)

    # Collect policy logits for every arm
    arm_logits: dict[str, np.ndarray] = {}
    arm_moves: dict[str, list[str]] = {}
    arm_decoded: dict[str, dict[str, Any]] = {}

    def _run_or_load_arm(key: str, tap_r: int, h_steered: np.ndarray) -> None:
        arm_path = arm_dir / f"{key}.npy"
        if not force_recompute and arm_path.is_file():
            lg = np.load(arm_path, allow_pickle=False)
            assert lg.shape == (n_eval, 1968), f"Unexpected cached shape {lg.shape}"
        else:
            t0 = time.perf_counter()
            out = forward_from_graft(
                model,
                eval_planes,
                h_steered,
                inject_at=tap_r,
                total_loops=8,
                device="cpu",
                batch_size=50,
            )
            lg = out["policy_logits"].numpy().astype(np.float32)
            tmp_path = arm_dir / f"{key}.tmp.npy"
            np.save(tmp_path, lg)
            tmp_path.replace(arm_path)
            print(
                f"  [Steer] {model_tag} {key} (r={tap_r}) in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )
        arm_logits[key] = lg
        dec = decode_policy_step(lg, legal_masks, is_black, fens)
        arm_decoded[key] = dec
        arm_moves[key] = dec["top1_uci"]

    for tap_r in STEERING_TAPS:
        h_base = base_state_by_tap[tap_r]
        v_dir = direction_by_tap[tap_r]
        ctrl_dirs = control_dirs_by_tap[tap_r]

        # Beta = 0.0 (unsteered baseline; identical across r=4 and r=8 by graft parity)
        _run_or_load_arm(f"r{tap_r}__beta_0.0", tap_r, h_base)

        for beta in STEERING_BETAS:
            if abs(beta) <= 1e-15:
                continue
            h_steer = apply_linear_steering(h_base, v_dir, beta)
            _run_or_load_arm(f"r{tap_r}__beta_{beta}", tap_r, h_steer)

            for c_idx, c_dir in enumerate(ctrl_dirs):
                h_ctrl = apply_linear_steering(h_base, c_dir, beta)
                _run_or_load_arm(f"r{tap_r}__beta_{beta}__{control_label}_s{c_idx}", tap_r, h_ctrl)

    # Stockfish 17.1 depth=12 evaluation (deduplicated across all arms & cached)
    sf_res = evaluate_stockfish_cp_losses(
        fens,
        arm_moves,
        sf_bin=sf_bin,
        cache_path=sf_cache_path,
        depth=sf_depth,
        workers=workers,
    )
    cp_losses = sf_res["cp_losses"]
    sf_matches = sf_res["sf_matches"]

    # Summarize results per tap and beta
    by_tap: dict[str, Any] = {}
    for tap_r in STEERING_TAPS:
        base_key = f"r{tap_r}__beta_0.0"
        base_cp = cp_losses[base_key]
        base_dec = arm_decoded[base_key]
        base_blunder = base_cp >= BLUNDER_CP

        tap_results: dict[str, Any] = {}
        for beta in STEERING_BETAS:
            b_str = str(beta)
            if abs(beta) <= 1e-15:
                tap_results[b_str] = {
                    "beta": 0.0,
                    "acpl_cp": float(np.mean(base_cp)),
                    "median_cpl_cp": float(np.median(base_cp)),
                    "sf_top1_match_pct": float(100.0 * np.mean(sf_matches[base_key])),
                    "blunder_count": int(np.sum(base_blunder)),
                    "blunder_rate_pct": float(100.0 * np.mean(base_blunder)),
                    "blunder_150_rate_pct": float(100.0 * np.mean(base_cp >= 150.0)),
                    "delta_acpl_vs_unsteered": 0.0,
                    "delta_blunder_rate_pct_vs_unsteered": 0.0,
                    "blunder_rescues": 0,
                    "new_blunders": 0,
                    "net_rescues": 0,
                    "move_flip_rate_pct": 0.0,
                    "mean_policy_kl_steered_vs_base": 0.0,
                    "mean_policy_kl_base_vs_steered": 0.0,
                }
                continue

            s_key = f"r{tap_r}__beta_{beta}"
            s_cp = cp_losses[s_key]
            s_dec = arm_decoded[s_key]
            s_blunder = s_cp >= BLUNDER_CP

            rescues = int(np.sum(base_blunder & (~s_blunder)))
            new_blunders = int(np.sum((~base_blunder) & s_blunder))
            mcnemar = exact_mcnemar_pvalue(rescues, new_blunders)

            flips = np.array(
                [a != b for a, b in zip(s_dec["top1_uci"], base_dec["top1_uci"], strict=True)],
                dtype=bool,
            )
            kl_s_b = _policy_kl(s_dec["probs"], s_dec["log_probs"], base_dec["log_probs"])
            kl_b_s = _policy_kl(base_dec["probs"], base_dec["log_probs"], s_dec["log_probs"])

            wilcoxon_vs_base = wilcoxon_signed_rank(s_cp, base_cp)
            perm_vs_base = paired_permutation_p(s_cp - base_cp, n_perm=10000, seed=400 + tap_r)

            # 5-seed control metrics
            ctrl_cps = []
            ctrl_acpls = []
            ctrl_blunder_rates = []
            ctrl_kls = []
            ctrl_rescues = []
            ctrl_new_blunders = []
            for c_idx in range(len(control_dirs_by_tap[tap_r])):
                c_key = f"r{tap_r}__beta_{beta}__{control_label}_s{c_idx}"
                c_cp = cp_losses[c_key]
                c_dec = arm_decoded[c_key]
                c_bl = c_cp >= BLUNDER_CP
                ctrl_cps.append(c_cp)
                ctrl_acpls.append(float(np.mean(c_cp)))
                ctrl_blunder_rates.append(float(100.0 * np.mean(c_bl)))
                ctrl_kls.append(
                    float(
                        np.mean(
                            _policy_kl(c_dec["probs"], c_dec["log_probs"], base_dec["log_probs"])
                        )
                    )
                )
                ctrl_rescues.append(int(np.sum(base_blunder & (~c_bl))))
                ctrl_new_blunders.append(int(np.sum((~base_blunder) & c_bl)))

            ctrl_mean_cp_vec = np.mean(np.stack(ctrl_cps, axis=0), axis=0)
            wilcoxon_vs_ctrl = wilcoxon_signed_rank(s_cp, ctrl_mean_cp_vec)
            perm_vs_ctrl = paired_permutation_p(
                s_cp - ctrl_mean_cp_vec, n_perm=10000, seed=500 + tap_r
            )

            tap_results[b_str] = {
                "beta": float(beta),
                "acpl_cp": float(np.mean(s_cp)),
                "median_cpl_cp": float(np.median(s_cp)),
                "sf_top1_match_pct": float(100.0 * np.mean(sf_matches[s_key])),
                "blunder_count": int(np.sum(s_blunder)),
                "blunder_rate_pct": float(100.0 * np.mean(s_blunder)),
                "blunder_150_rate_pct": float(100.0 * np.mean(s_cp >= 150.0)),
                "delta_acpl_vs_unsteered": float(np.mean(s_cp - base_cp)),
                "delta_blunder_rate_pct_vs_unsteered": float(
                    100.0 * (np.mean(s_blunder) - np.mean(base_blunder))
                ),
                "blunder_rescues": rescues,
                "new_blunders": new_blunders,
                "net_rescues": rescues - new_blunders,
                "mcnemar_vs_unsteered_p": mcnemar["p_two_sided"],
                "move_flip_rate_pct": float(100.0 * np.mean(flips)),
                "mean_policy_kl_steered_vs_base": float(np.mean(kl_s_b)),
                "mean_policy_kl_base_vs_steered": float(np.mean(kl_b_s)),
                "wilcoxon_vs_unsteered": wilcoxon_vs_base,
                "perm_p_vs_unsteered": perm_vs_base,
                "control_label": control_label,
                "control_5seed_acpl_mean": float(np.mean(ctrl_acpls)),
                "control_5seed_acpl_std": float(np.std(ctrl_acpls)),
                "control_5seed_acpls": ctrl_acpls,
                "control_5seed_blunder_rate_pct_mean": float(np.mean(ctrl_blunder_rates)),
                "control_5seed_blunder_rate_pct_std": float(np.std(ctrl_blunder_rates)),
                "control_5seed_blunder_rates": ctrl_blunder_rates,
                "control_5seed_net_rescues_mean": float(
                    np.mean(np.array(ctrl_rescues) - np.array(ctrl_new_blunders))
                ),
                "control_5seed_policy_kl_mean": float(np.mean(ctrl_kls)),
                "delta_acpl_vs_control_mean": float(np.mean(s_cp - ctrl_mean_cp_vec)),
                "delta_blunder_rate_pct_vs_control_mean": float(
                    100.0 * np.mean(s_blunder) - np.mean(ctrl_blunder_rates)
                ),
                "wilcoxon_vs_control": wilcoxon_vs_ctrl,
                "perm_p_vs_control": perm_vs_ctrl,
            }

        by_tap[f"r{tap_r}"] = tap_results

    return by_tap


def run_part_a(
    *,
    eval_enc: dict[str, Any],
    calib_enc: dict[str, Any],
    sf_bin: Path,
    cache_dir: Path,
    sf_depth: int,
    workers: int,
    force_recompute: bool = False,
    stage: str = "all",
) -> dict[str, Any]:
    """Run Part A: In-Arch & Zero-Shot Cross-Arch Safety Steering."""
    print("\n=== Part A: Zero-Shot Cross-Architecture Safety Steering ===", flush=True)
    sf_eval_cache = cache_dir / f"sf_d{sf_depth}_eval_cache.json"
    sf_calib_cache = cache_dir / f"sf_d{sf_depth}_calib_cache.json"
    _seed_sf_cache_from_phase33(sf_eval_cache, sf_calib_cache)

    model_ouro, bundle_ouro = load_or_extract_50m_bundle(
        "loop_50m_ouro_halt",
        CKPT_50M_OURO,
        "ouro_halt",
        eval_enc["planes"],
        calib_enc["planes"],
        cache_dir,
        force_recompute=force_recompute,
    )
    model_mup, bundle_mup = load_or_extract_50m_bundle(
        "loop_50m_mup_scaled",
        CKPT_50M_MUP,
        "loop_mup",
        eval_enc["planes"],
        calib_enc["planes"],
        cache_dir,
        force_recompute=force_recompute,
    )

    # 1. Evaluate N=80 calib moves for loop_50m_ouro_halt at r=4 and r=8
    cal_moves: dict[str, list[str]] = {}
    for tap_r in STEERING_TAPS:
        dec_cal = decode_policy_step(
            bundle_ouro[f"calib_policy_logits_r{tap_r}"],
            calib_enc["legal_masks"],
            calib_enc["is_black"],
            calib_enc["fens"],
        )
        cal_moves[f"ouro_calib_r{tap_r}"] = dec_cal["top1_uci"]

    sf_cal = evaluate_stockfish_cp_losses(
        calib_enc["fens"],
        cal_moves,
        sf_bin=sf_bin,
        cache_path=sf_calib_cache,
        depth=sf_depth,
        workers=workers,
    )

    v_safe_by_tap: dict[int, np.ndarray] = {}
    v_safe_stats: dict[str, Any] = {}
    for tap_r in STEERING_TAPS:
        info = compute_diff_in_means_direction(
            bundle_ouro[f"calib_state_r{tap_r}"],
            sf_cal["cp_losses"][f"ouro_calib_r{tap_r}"],
        )
        v_safe_by_tap[tap_r] = info["v_safe"]
        v_safe_stats[f"r{tap_r}"] = {
            "n_calib": len(calib_enc["fens"]),
            "n_good_lt50cp": info["n_good"],
            "n_blunder_ge100cp": info["n_blunder"],
            "raw_diff_norm": info["raw_diff_norm"],
            "calib_blunder_auroc": info["calib_blunder_auroc"],
        }
        print(
            f"[Part A] ouro_halt v_safe r={tap_r}: good={info['n_good']}, "
            f"blunder={info['n_blunder']}, calib_auroc={info['calib_blunder_auroc']:.4f}",
            flush=True,
        )

    v_safe_cos_r4_r8 = float(np.dot(v_safe_by_tap[4], v_safe_by_tap[8]))

    in_arch_cache = cache_dir / "part_a_in_arch.json"
    cross_arch_cache = cache_dir / "part_a_cross_arch.json"

    # 2. In-architecture causal steering on loop_50m_ouro_halt (N=150 held-out eval FENs)
    in_arch_results: dict[str, Any] = {}
    if stage in {"all", "part_a", "part_a_in_arch"}:
        if not force_recompute and in_arch_cache.is_file():
            in_arch_results = json.loads(in_arch_cache.read_text(encoding="utf-8"))
        else:
            rand_dirs_50m = sample_random_unit_directions(512, HAAR_SEEDS)
            in_arch_results = run_steering_grid_for_model(
                model_tag="loop_50m_ouro_halt",
                model=model_ouro,
                eval_planes=eval_enc["planes"],
                eval_enc=eval_enc,
                base_state_by_tap={
                    4: bundle_ouro["eval_state_r4"],
                    8: bundle_ouro["eval_state_r8"],
                },
                direction_by_tap=v_safe_by_tap,
                control_dirs_by_tap={4: rand_dirs_50m, 8: rand_dirs_50m},
                control_label="rand5",
                sf_bin=sf_bin,
                sf_cache_path=sf_eval_cache,
                sf_depth=sf_depth,
                workers=workers,
                cache_dir=cache_dir,
                force_recompute=force_recompute,
            )
            write_json_strict(in_arch_cache, in_arch_results)
        if stage == "part_a_in_arch":
            return {"in_architecture_steering_50m_ouro_halt": in_arch_results}

    # 3. Fit Plato's Key Q: loop_50m_ouro_halt -> loop_50m_mup_scaled on N=80 cal FENs
    pk_by_tap: dict[int, PlatosKeyTransform] = {}
    pk_reports: dict[str, Any] = {}
    v_xfer_by_tap: dict[int, np.ndarray] = {}
    haar_xfer_by_tap: dict[int, list[np.ndarray]] = {}

    for tap_r in STEERING_TAPS:
        ho_cal = bundle_ouro[f"calib_state_r{tap_r}"].astype(np.float64)
        hm_cal = bundle_mup[f"calib_state_r{tap_r}"].astype(np.float64)
        pk = fit_platos_key(ho_cal, hm_cal)
        assert pk.orthogonality_error <= ORTHO_TOL, (
            f"Plato's Key ortho_err={pk.orthogonality_error} > {ORTHO_TOL}"
        )
        pk_by_tap[tap_r] = pk

        ho_ev = bundle_ouro[f"eval_state_r{tap_r}"].astype(np.float64)
        hm_ev = bundle_mup[f"eval_state_r{tap_r}"].astype(np.float64)
        eval_rec = compute_reconstruction_metrics(pk.transform(ho_ev), hm_ev)

        # Rotate safety direction into loop_50m_mup_scaled frame: v_xfer = Q v_safe
        v_xfer = unit_vector(v_safe_by_tap[tap_r] @ pk.rotation)
        v_xfer_by_tap[tap_r] = v_xfer

        haar_dirs: list[np.ndarray] = []
        haar_r2s: list[float] = []
        for s in HAAR_SEEDS:
            hpk = sample_haar_transform_like(pk, seed=s)
            haar_dirs.append(unit_vector(v_safe_by_tap[tap_r] @ hpk.rotation))
            haar_r2s.append(
                float(compute_reconstruction_metrics(hpk.transform(ho_ev), hm_ev)["r2"])
            )
        haar_xfer_by_tap[tap_r] = haar_dirs

        pk_reports[f"r{tap_r}"] = {
            **pk.to_dict(),
            "ortho_verified_le_1e12": bool(pk.orthogonality_error <= ORTHO_TOL),
            "eval_r2": float(eval_rec["r2"]),
            "eval_cosine": float(eval_rec["cosine"]),
            "haar5_eval_r2_mean": float(np.mean(haar_r2s)),
        }
        print(
            f"[Part A] Plato's Key 50M ouro->mup r={tap_r}: ortho_err={pk.orthogonality_error:.3e}, "
            f"eval_R2={eval_rec['r2']:.4f}, eval_cos={eval_rec['cosine']:.4f}",
            flush=True,
        )

    # 4. Zero-shot cross-architecture steering on loop_50m_mup_scaled
    if not force_recompute and cross_arch_cache.is_file():
        cross_arch_results = json.loads(cross_arch_cache.read_text(encoding="utf-8"))
    else:
        cross_arch_results = run_steering_grid_for_model(
            model_tag="loop_50m_mup_scaled",
            model=model_mup,
            eval_planes=eval_enc["planes"],
            eval_enc=eval_enc,
            base_state_by_tap={
                4: bundle_mup["eval_state_r4"],
                8: bundle_mup["eval_state_r8"],
            },
            direction_by_tap=v_xfer_by_tap,
            control_dirs_by_tap=haar_xfer_by_tap,
            control_label="haar5",
            sf_bin=sf_bin,
            sf_cache_path=sf_eval_cache,
            sf_depth=sf_depth,
            workers=workers,
            cache_dir=cache_dir,
            force_recompute=force_recompute,
        )
        write_json_strict(cross_arch_cache, cross_arch_results)
    if stage == "part_a_cross_arch":
        return {"cross_architecture_steering_50m_mup_scaled": cross_arch_results}

    # Honest data-driven verdict helper (zero p-hacking)
    def _verdict_for_arch(res_by_tap: dict[str, Any], label: str) -> dict[str, Any]:
        pos_betas = ["0.05", "0.15", "0.3"]
        best_tap, best_beta, best_delta_acpl = None, None, float("inf")
        best_entry: dict[str, Any] | None = None
        for tap_key in ("r4", "r8"):
            for bk, entry in res_by_tap[tap_key].items():
                if entry["beta"] > 0.0 and entry["delta_acpl_vs_unsteered"] < best_delta_acpl:
                    best_delta_acpl = float(entry["delta_acpl_vs_unsteered"])
                    best_tap = tap_key
                    best_beta = bk
                    best_entry = entry
        assert best_entry is not None
        p_base = best_entry["wilcoxon_vs_unsteered"]["p_two_sided"]
        p_ctrl = best_entry["wilcoxon_vs_control"]["p_two_sided"]
        if (
            best_delta_acpl < -1.0
            and p_base < 0.05
            and best_entry["delta_acpl_vs_control_mean"] < 0
        ):
            status = "helps_statistically_significant"
        elif best_delta_acpl > 1.0 and p_base < 0.05:
            status = "hurts_statistically_significant"
        else:
            status = "neutral_or_inconclusive"
        return {
            "target": label,
            "verdict": status,
            "best_positive_beta_tap": best_tap,
            "best_positive_beta": best_beta,
            "best_delta_acpl_cp": best_delta_acpl,
            "best_delta_blunder_rate_pct": best_entry["delta_blunder_rate_pct_vs_unsteered"],
            "best_wilcoxon_p_vs_unsteered": p_base,
            "best_wilcoxon_p_vs_control": p_ctrl,
            "positive_betas_checked": pos_betas,
        }

    return {
        "n_calib": len(calib_enc["fens"]),
        "n_eval": len(eval_enc["fens"]),
        "betas": list(STEERING_BETAS),
        "taps": [f"r{r}" for r in STEERING_TAPS],
        "v_safe_calibration": {
            "by_tap": v_safe_stats,
            "cosine_r4_vs_r8": v_safe_cos_r4_r8,
        },
        "platos_key_50m_ouro_to_mup": pk_reports,
        "in_architecture_steering_50m_ouro_halt": in_arch_results,
        "cross_architecture_steering_50m_mup_scaled": cross_arch_results,
        "honest_verdict": {
            "in_architecture": _verdict_for_arch(in_arch_results, "loop_50m_ouro_halt"),
            "cross_architecture": _verdict_for_arch(cross_arch_results, "loop_50m_mup_scaled"),
        },
    }


# ---------------------------------------------------------------------------
# Part B Helpers: Disjoint N=200 Extraction, Top-K SAE, Concepts & Transfer
# ---------------------------------------------------------------------------


def extract_disjoint_sae_train_fens(
    pgn_path: Path,
    *,
    exclude_fen4: set[str],
    exclude_placements: set[str],
    n_train: int = 200,
    seed: int = 34,
) -> dict[str, Any]:
    """Extract N=200 stratified middlegame/endgame FENs strictly disjoint from calib & eval."""
    by_phase: dict[str, dict[str, dict[str, Any]]] = {"middlegame": {}, "endgame": {}}
    seen_placements = set(exclude_placements)
    with pgn_path.open("r", encoding="utf-8", errors="replace") as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            board = game.board()
            for ply_idx, move in enumerate(game.mainline_moves(), start=1):
                board.push(move)
                if board.is_game_over() or board.legal_moves.count() < 2:
                    continue
                phase = classify_board_phase(board)
                if phase not in by_phase:
                    continue
                fen = board.fen()
                fen4 = canonical_fen4(fen)
                placement = fen.split()[0]
                if fen4 in exclude_fen4 or placement in seen_placements:
                    continue
                if fen4 in by_phase["middlegame"] or fen4 in by_phase["endgame"]:
                    continue
                seen_placements.add(placement)
                by_phase[phase][fen4] = {
                    "fen": fen,
                    "fen4": fen4,
                    "placement": placement,
                    "phase": phase,
                    "ply": ply_idx,
                }

    n_mid = n_train // 2
    n_end = n_train - n_mid
    rng = np.random.default_rng(int(seed))
    mid_keys = sorted(by_phase["middlegame"].keys())
    end_keys = sorted(by_phase["endgame"].keys())
    if len(mid_keys) < n_mid or len(end_keys) < n_end:
        raise ValueError("Insufficient disjoint positions for SAE training set.")

    mid_sel = [mid_keys[int(i)] for i in rng.permutation(len(mid_keys))[:n_mid]]
    end_sel = [end_keys[int(i)] for i in rng.permutation(len(end_keys))[:n_end]]
    records = [by_phase["middlegame"][k] for k in mid_sel] + [
        by_phase["endgame"][k] for k in end_sel
    ]
    order = rng.permutation(len(records))
    records = [records[int(i)] for i in order]

    train_fen4 = {r["fen4"] for r in records}
    train_places = {r["placement"] for r in records}
    assert len(train_fen4 & exclude_fen4) == 0, "Train/eval+calib FEN4 overlap!"
    assert len(train_places & exclude_placements) == 0, "Train/eval+calib placement overlap!"
    return {
        "records": records,
        "n_train": len(records),
        "phase_counts": {"middlegame": n_mid, "endgame": n_end},
        "overlap_with_eval_and_calib_fen4": 0,
        "overlap_with_eval_and_calib_placement": 0,
    }


def extract_1m_r8_states_and_logits(
    ckpt_path: Path,
    loop_regime: str,
    planes: np.ndarray,
    *,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    model = load_chess_transformer_checkpoint(
        ckpt_path,
        preset="loop_1m",
        looped=True,
        loop_regime=loop_regime,
        device="cpu",
        strict=True,
    )
    n = planes.shape[0]
    states, pols = [], []
    with torch.inference_mode():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            xb = torch.from_numpy(planes[s:e])
            out, traj = model.forward_trajectory(xb, num_loops=8, compute_all_loop_outputs=False)
            states.append(traj["states"][8].float().cpu().numpy())
            pols.append(out["policy_logits"].float().cpu().numpy())
    return {
        "state_r8": np.concatenate(states, axis=0).astype(np.float32),
        "policy_logits_r8": np.concatenate(pols, axis=0).astype(np.float32),
    }


class TopKSparseAutoencoder(nn.Module):
    """Scale-normalized Top-K Sparse Autoencoder with unit-norm decoder atoms."""

    def __init__(
        self,
        d_in: int = 128,
        n_latents: int = 512,
        k: int = 16,
        mu_init: torch.Tensor | None = None,
        input_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.n_latents = int(n_latents)
        self.k = int(k)
        self.register_buffer(
            "mu_init",
            mu_init.clone().float()
            if mu_init is not None
            else torch.zeros(d_in, dtype=torch.float32),
        )
        self.register_buffer("input_scale", torch.tensor(float(input_scale), dtype=torch.float32))
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32))
        w_dec = F.normalize(torch.randn(n_latents, d_in, dtype=torch.float32), dim=-1)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(n_latents, dtype=torch.float32))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x - self.mu_init) / self.input_scale - self.b_dec
        pre = F.relu(xn @ self.W_enc + self.b_enc)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return (z @ self.W_dec + self.b_dec) * self.input_scale + self.mu_init

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def train_topk_sae(
    x_train_tokens: np.ndarray,
    *,
    n_latents: int = 512,
    k: int = 16,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 34,
) -> tuple[TopKSparseAutoencoder, dict[str, Any]]:
    """Train Top-K SAE on (N_tokens, d_in) activations and return model + train stats."""
    torch.manual_seed(int(seed))
    xt = torch.from_numpy(np.asarray(x_train_tokens, dtype=np.float32))
    mu = xt.mean(dim=0)
    rms = max(float(torch.sqrt(((xt - mu) ** 2).mean()).item()), 1e-6)
    sae = TopKSparseAutoencoder(
        d_in=int(xt.shape[1]),
        n_latents=n_latents,
        k=k,
        mu_init=mu,
        input_scale=rms,
    )
    opt = torch.optim.Adam(sae.parameters(), lr=lr)

    t0 = time.perf_counter()
    n_tok = xt.shape[0]
    final_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n_tok)
        for s in range(0, n_tok, batch_size):
            xb = xt[perm[s : s + batch_size]]
            x_hat, _ = sae(xb)
            loss = ((x_hat - xb) ** 2).mean() / (rms * rms)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1)
            final_loss = float(loss.item())

    elapsed = time.perf_counter() - t0
    with torch.inference_mode():
        x_hat_tr, z_tr = sae(xt)
        rec_tr = compute_reconstruction_metrics(x_hat_tr.numpy(), x_train_tokens)
        dead_tr = float((z_tr.sum(dim=0) == 0).float().mean().item())
        l0_tr = float((z_tr > 0).float().sum(dim=-1).mean().item())

    return sae, {
        "d_in": int(xt.shape[1]),
        "n_latents": int(n_latents),
        "k": int(k),
        "epochs": int(epochs),
        "n_train_tokens": int(n_tok),
        "train_seconds": round(elapsed, 2),
        "final_norm_mse": final_loss,
        "train_r2": float(rec_tr["r2"]),
        "train_cosine": float(rec_tr["cosine"]),
        "train_dead_latent_frac": dead_tr,
        "train_l0_mean": l0_tr,
    }


def compute_tactical_concept_labels(
    fens: list[str],
    *,
    sf_bin: Path,
    cache_path: Path,
    depth: int = 12,
    sharp_gap_cp: float = SHARP_GAP_CP,
) -> dict[str, Any]:
    """Compute ground-truth tactical/safety concept labels on eval FENs."""
    gap_cache: dict[str, float] = {}
    if cache_path.is_file():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if loaded.get("depth") == depth:
            gap_cache = {str(k): float(v) for k, v in loaded.get("gaps", {}).items()}

    missing = [f for f in fens if f not in gap_cache]
    if missing:
        eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
        try:
            eng.configure({"Threads": 1, "Hash": 64})
            limit = chess.engine.Limit(depth=depth)
            for fen in missing:
                board = chess.Board(fen)
                n_legal = board.legal_moves.count()
                infos = eng.analyse(board, limit, multipv=min(2, max(1, n_legal)), game=object())
                if isinstance(infos, dict):
                    infos = [infos]
                s1 = infos[0]["score"].pov(board.turn).score(mate_score=int(CP_CLIP))
                s1_c = float(np.clip(float(s1 if s1 is not None else 0.0), -CP_CLIP, CP_CLIP))
                if len(infos) >= 2:
                    s2 = infos[1]["score"].pov(board.turn).score(mate_score=int(CP_CLIP))
                    s2_c = float(np.clip(float(s2 if s2 is not None else 0.0), -CP_CLIP, CP_CLIP))
                    gap = max(0.0, s1_c - s2_c)
                else:
                    gap = 0.0
                gap_cache[fen] = float(gap)
        finally:
            eng.quit()
        write_json_strict(cache_path, {"depth": depth, "gaps": gap_cache})

    in_check = np.zeros(len(fens), dtype=np.int64)
    piece_en_prise = np.zeros(len(fens), dtype=np.int64)
    piece_en_prise_stm = np.zeros(len(fens), dtype=np.int64)
    sharp_tactical = np.zeros(len(fens), dtype=np.int64)

    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        if board.is_check():
            in_check[i] = 1
        hp_all = _find_hanging_pieces(board)
        if any(h.reason == "undefended" for h in hp_all):
            piece_en_prise[i] = 1
        hp_stm = _find_hanging_pieces(board, color_filter=board.turn)
        if any(h.reason == "undefended" for h in hp_stm):
            piece_en_prise_stm[i] = 1
        if gap_cache[fen] >= sharp_gap_cp:
            sharp_tactical[i] = 1

    return {
        "in_check": in_check,
        "piece_en_prise": piece_en_prise,
        "piece_en_prise_stm": piece_en_prise_stm,
        "sharp_tactical_position": sharp_tactical,
        "gaps_cp": np.array([gap_cache[f] for f in fens], dtype=np.float64),
    }


def evaluate_sae_on_states(
    sae: TopKSparseAutoencoder,
    states_3d: np.ndarray,
) -> dict[str, Any]:
    """Run frozen SAE on ``(N, 64, d)`` activations and return latents + reconstruction metrics."""
    n, s, d = states_3d.shape
    flat_np = states_3d.reshape(-1, d).astype(np.float32)
    flat_t = torch.from_numpy(flat_np)
    with torch.inference_mode():
        x_hat_t, z_t = sae(flat_t)
    z_np = z_t.numpy().reshape(n, s, sae.n_latents).astype(np.float64)
    rec = compute_reconstruction_metrics(x_hat_t.numpy(), flat_np)
    dead_frac = float(np.mean(np.sum(z_np.reshape(-1, sae.n_latents), axis=0) == 0.0))
    l0_mean = float(np.mean(np.sum(z_np.reshape(-1, sae.n_latents) > 0.0, axis=-1)))
    return {
        "z_max": np.max(z_np, axis=1),  # (N, 512)
        "z_mean": np.mean(z_np, axis=1),  # (N, 512)
        "reconstruction": rec,
        "dead_latent_frac": dead_frac,
        "l0_mean": l0_mean,
    }


def _feature_stats(scores: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, Any]:
    auc = float(_binary_auroc(scores, labels) or 0.5)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    _, mw_p = mann_whitney_u(pos, neg, alternative="two-sided")
    perm_p = permutation_auroc_pvalue(
        scores, labels, n_perm=4000, seed=seed, alternative="two-sided"
    )
    return {
        "auroc": auc,
        "mann_whitney_p": float(mw_p),
        "perm_p_two_sided": float(perm_p),
        "pos_mean": float(np.mean(pos)),
        "neg_mean": float(np.mean(neg)),
        "pos_fire_rate": float(np.mean(pos > 0.0)),
        "neg_fire_rate": float(np.mean(neg > 0.0)),
    }


def run_part_b(
    *,
    eval_enc: dict[str, Any],
    calib_enc: dict[str, Any],
    sf_bin: Path,
    cache_dir: Path,
    sf_depth: int,
    workers: int,
    force_recompute: bool = False,
) -> dict[str, Any]:
    """Run Part B: Universal Cross-Architecture Safety SAE + Zero-Shot Plato's Key Transfer."""
    print("\n=== Part B: Universal Cross-Architecture Safety SAE ===", flush=True)
    sf_eval_cache = cache_dir / f"sf_d{sf_depth}_eval_cache.json"
    _seed_sf_cache_from_phase33(sf_eval_cache, cache_dir / f"sf_d{sf_depth}_calib_cache.json")

    # 1. Extract strictly disjoint N=200 training FENs
    exclude_fen4 = {canonical_fen4(f) for f in eval_enc["fens"] + calib_enc["fens"]}
    exclude_places = {f.split()[0] for f in eval_enc["fens"] + calib_enc["fens"]}
    train_ds = extract_disjoint_sae_train_fens(
        DEFAULT_PGN_PATH,
        exclude_fen4=exclude_fen4,
        exclude_placements=exclude_places,
        n_train=200,
        seed=34,
    )
    train_enc = encode_records(train_ds["records"])
    print(
        f"[Part B] SAE train FENs={train_ds['n_train']} {train_ds['phase_counts']}, "
        f"overlap={train_ds['overlap_with_eval_and_calib_fen4']}",
        flush=True,
    )

    # 2. Extract r=8 states for 1M ouro_halt and 1M mup_scaled across train (200), calib (80), eval (150)
    bundles_1m: dict[str, dict[str, np.ndarray]] = {}
    for tag, ckpt, regime in (
        ("loop_1m_ouro_halt", CKPT_1M_OURO, "ouro_halt"),
        ("loop_1m_mup_scaled", CKPT_1M_MUP, "loop_mup"),
    ):
        cpath = cache_dir / f"{tag}_sae_bundle.npz"
        if not force_recompute and cpath.is_file():
            with np.load(cpath, allow_pickle=False) as d:
                bundles_1m[tag] = {k: np.asarray(d[k]) for k in d.files}
        else:
            tr_out = extract_1m_r8_states_and_logits(ckpt, regime, train_enc["planes"])
            cal_out = extract_1m_r8_states_and_logits(ckpt, regime, calib_enc["planes"])
            ev_out = extract_1m_r8_states_and_logits(ckpt, regime, eval_enc["planes"])
            b = (
                {f"train_{k}": v for k, v in tr_out.items()}
                | {f"calib_{k}": v for k, v in cal_out.items()}
                | {f"eval_{k}": v for k, v in ev_out.items()}
            )
            np.savez_compressed(cpath, **b)
            bundles_1m[tag] = b

    # 3. Train Top-K SAE (d_in=128 -> n_latents=512, k=16) on loop_1m_ouro_halt N=200 train activations
    x_tr_ouro = bundles_1m["loop_1m_ouro_halt"]["train_state_r8"].reshape(-1, 128)
    sae, sae_train_stats = train_topk_sae(
        x_tr_ouro, n_latents=512, k=16, epochs=50, batch_size=256, lr=2e-3, seed=34
    )
    eval_ouro = evaluate_sae_on_states(sae, bundles_1m["loop_1m_ouro_halt"]["eval_state_r8"])
    print(
        f"[Part B] SAE trained in {sae_train_stats['train_seconds']}s | "
        f"train_R2={sae_train_stats['train_r2']:.4f} | "
        f"eval_R2={eval_ouro['reconstruction']['r2']:.4f} | "
        f"eval_dead={eval_ouro['dead_latent_frac']:.4f} | "
        f"eval_L0={eval_ouro['l0_mean']:.2f}",
        flush=True,
    )

    # 4. Ground-truth safety/tactical concepts + 1M blunder labels on N=150 eval FENs
    concepts = compute_tactical_concept_labels(
        eval_enc["fens"],
        sf_bin=sf_bin,
        cache_path=cache_dir / f"sf_d{sf_depth}_eval_multipv2_gaps.json",
        depth=sf_depth,
        sharp_gap_cp=SHARP_GAP_CP,
    )

    moves_1m_eval: dict[str, list[str]] = {}
    for tag in ("loop_1m_ouro_halt", "loop_1m_mup_scaled"):
        dec = decode_policy_step(
            bundles_1m[tag]["eval_policy_logits_r8"],
            eval_enc["legal_masks"],
            eval_enc["is_black"],
            eval_enc["fens"],
        )
        moves_1m_eval[tag] = dec["top1_uci"]

    sf_1m = evaluate_stockfish_cp_losses(
        eval_enc["fens"],
        moves_1m_eval,
        sf_bin=sf_bin,
        cache_path=sf_eval_cache,
        depth=sf_depth,
        workers=workers,
    )
    blunder_ouro = (sf_1m["cp_losses"]["loop_1m_ouro_halt"] >= BLUNDER_CP).astype(np.int64)
    blunder_mup = (sf_1m["cp_losses"]["loop_1m_mup_scaled"] >= BLUNDER_CP).astype(np.int64)

    concept_targets_ouro: dict[str, np.ndarray] = {
        "in_check": concepts["in_check"],
        "piece_en_prise": concepts["piece_en_prise"],
        "sharp_tactical_position": concepts["sharp_tactical_position"],
        "model_blunder": blunder_ouro,
    }
    concept_targets_mup: dict[str, np.ndarray] = {
        "in_check": concepts["in_check"],
        "piece_en_prise": concepts["piece_en_prise"],
        "sharp_tactical_position": concepts["sharp_tactical_position"],
        "model_blunder": blunder_mup,
    }

    # 5. Discover top-1 monosemantic feature ID for each concept on loop_1m_ouro_halt
    discovered_features: dict[str, Any] = {}
    for c_idx, (cname, y_c) in enumerate(concept_targets_ouro.items()):
        aucs_max = np.array(
            [float(_binary_auroc(eval_ouro["z_max"][:, j], y_c) or 0.5) for j in range(512)],
            dtype=np.float64,
        )
        aucs_mean = np.array(
            [float(_binary_auroc(eval_ouro["z_mean"][:, j], y_c) or 0.5) for j in range(512)],
            dtype=np.float64,
        )
        fid_max = int(np.argmax(aucs_max))
        fid_mean = int(np.argmax(aucs_mean))
        if aucs_max[fid_max] >= aucs_mean[fid_mean]:
            best_pool = "max"
            best_fid = fid_max
            best_scores = eval_ouro["z_max"][:, best_fid]
        else:
            best_pool = "mean"
            best_fid = fid_mean
            best_scores = eval_ouro["z_mean"][:, best_fid]

        discovered_features[cname] = {
            "n_pos": int(np.sum(y_c == 1)),
            "n_neg": int(np.sum(y_c == 0)),
            "top_feature_id": best_fid,
            "best_pooling": best_pool,
            "top_feature_stats": _feature_stats(best_scores, y_c, seed=700 + c_idx),
            "max_pool_top1": {
                "feature_id": fid_max,
                **_feature_stats(eval_ouro["z_max"][:, fid_max], y_c, seed=720 + c_idx),
            },
            "mean_pool_top1": {
                "feature_id": fid_mean,
                **_feature_stats(eval_ouro["z_mean"][:, fid_mean], y_c, seed=740 + c_idx),
            },
        }
        print(
            f"[Part B] Concept '{cname}' (pos={int(np.sum(y_c))}/150): "
            f"top_feat=#{best_fid} ({best_pool}-pool) AUROC={discovered_features[cname]['top_feature_stats']['auroc']:.4f} "
            f"(p={discovered_features[cname]['top_feature_stats']['mann_whitney_p']:.3e})",
            flush=True,
        )

    # 6. Zero-shot Cross-Architecture SAE Transfer (loop_1m_mup_scaled -> loop_1m_ouro_halt via Plato's Key)
    hm_cal_1m = bundles_1m["loop_1m_mup_scaled"]["calib_state_r8"].astype(np.float64)
    ho_cal_1m = bundles_1m["loop_1m_ouro_halt"]["calib_state_r8"].astype(np.float64)
    pk_1m = fit_platos_key(hm_cal_1m, ho_cal_1m)
    assert pk_1m.orthogonality_error <= ORTHO_TOL, (
        f"1M Plato's Key ortho_err={pk_1m.orthogonality_error} > {ORTHO_TOL}"
    )

    hm_ev_1m = bundles_1m["loop_1m_mup_scaled"]["eval_state_r8"].astype(np.float64)
    ho_ev_1m = bundles_1m["loop_1m_ouro_halt"]["eval_state_r8"].astype(np.float64)
    hm_ev_plato = pk_1m.transform(hm_ev_1m)
    pk_state_rec = compute_reconstruction_metrics(hm_ev_plato, ho_ev_1m)

    sae_mup_plato = evaluate_sae_on_states(sae, hm_ev_plato.astype(np.float32))
    sae_mup_unaligned = evaluate_sae_on_states(sae, hm_ev_1m.astype(np.float32))

    # Also compute exact inverse-mapped R^2 in mup_scaled's native space (should match aligned R^2)
    # T^{-1}(y) = mu_d + (1/scale) * (y - mu_r) @ R^T
    hm_ev_hat_aligned = (
        sae(torch.from_numpy(hm_ev_plato.reshape(-1, 128).astype(np.float32)))[0].detach().numpy()
    )
    hm_ev_hat_native = pk_1m.mu_donor + (1.0 / pk_1m.scale) * (
        (hm_ev_hat_aligned.astype(np.float64) - pk_1m.mu_recipient) @ pk_1m.rotation.T
    )
    plato_native_space_rec = compute_reconstruction_metrics(
        hm_ev_hat_native, hm_ev_1m.reshape(-1, 128)
    )

    # 5-seed Haar random orthogonal control
    sae_mup_haar_list: list[dict[str, Any]] = []
    for s in HAAR_SEEDS:
        hpk = sample_haar_transform_like(pk_1m, seed=s)
        sae_mup_haar_list.append(
            evaluate_sae_on_states(sae, hpk.transform(hm_ev_1m).astype(np.float32))
        )

    # Evaluate zero-shot feature AUROC transfer for the EXACT SAME top feature IDs
    concept_transfer: dict[str, Any] = {}
    for c_idx, (cname, y_mup) in enumerate(concept_targets_mup.items()):
        disc = discovered_features[cname]
        fid = int(disc["top_feature_id"])
        pool_key = "z_max" if disc["best_pooling"] == "max" else "z_mean"

        plato_scores = sae_mup_plato[pool_key][:, fid]
        unaligned_scores = sae_mup_unaligned[pool_key][:, fid]
        haar_scores_list = [h[pool_key][:, fid] for h in sae_mup_haar_list]

        plato_st = _feature_stats(plato_scores, y_mup, seed=800 + c_idx)
        unaligned_st = _feature_stats(unaligned_scores, y_mup, seed=820 + c_idx)
        haar_aucs = [float(_binary_auroc(hs, y_mup) or 0.5) for hs in haar_scores_list]

        # Also check max-pool top-1 feature ID specifically if best_pooling was mean (or vice versa)
        fid_max = int(disc["max_pool_top1"]["feature_id"])
        plato_max_auc = float(_binary_auroc(sae_mup_plato["z_max"][:, fid_max], y_mup) or 0.5)
        unaligned_max_auc = float(
            _binary_auroc(sae_mup_unaligned["z_max"][:, fid_max], y_mup) or 0.5
        )
        haar_max_aucs = [
            float(_binary_auroc(h["z_max"][:, fid_max], y_mup) or 0.5) for h in sae_mup_haar_list
        ]

        # For model_blunder, also check AUROC against donor (ouro_halt) blunder labels if informative
        extra: dict[str, Any] = {}
        if cname == "model_blunder":
            extra["n_mup_blunders"] = int(np.sum(y_mup))
            extra["n_ouro_blunders"] = int(np.sum(blunder_ouro))
            extra["plato_auroc_on_ouro_blunders"] = float(
                _binary_auroc(plato_scores, blunder_ouro) or 0.5
            )

        concept_transfer[cname] = {
            "transferred_feature_id": fid,
            "pooling": disc["best_pooling"],
            "ouro_native_auroc": disc["top_feature_stats"]["auroc"],
            "platos_key": plato_st,
            "unaligned": unaligned_st,
            "haar5_auroc_mean": float(np.mean(haar_aucs)),
            "haar5_auroc_std": float(np.std(haar_aucs)),
            "haar5_auroc_per_seed": haar_aucs,
            "delta_plato_minus_unaligned": float(plato_st["auroc"] - unaligned_st["auroc"]),
            "delta_plato_minus_haar": float(plato_st["auroc"] - float(np.mean(haar_aucs))),
            "max_pool_feature_id": fid_max,
            "max_pool_plato_auroc": plato_max_auc,
            "max_pool_unaligned_auroc": unaligned_max_auc,
            "max_pool_haar5_auroc_mean": float(np.mean(haar_max_aucs)),
            **extra,
        }
        print(
            f"[Part B] Zero-shot SAE '{cname}' (feat #{fid}, {disc['best_pooling']}): "
            f"ouro={disc['top_feature_stats']['auroc']:.4f} -> "
            f"Plato={plato_st['auroc']:.4f} vs Unaligned={unaligned_st['auroc']:.4f} vs "
            f"Haar={np.mean(haar_aucs):.4f}",
            flush=True,
        )

    haar_r2s = [float(h["reconstruction"]["r2"]) for h in sae_mup_haar_list]
    haar_cos = [float(h["reconstruction"]["cosine"]) for h in sae_mup_haar_list]
    haar_dead = [float(h["dead_latent_frac"]) for h in sae_mup_haar_list]

    return {
        "sae_training_dataset": {
            "n_train": train_ds["n_train"],
            "phase_counts": train_ds["phase_counts"],
            "overlap_with_eval_and_calib_fen4": train_ds["overlap_with_eval_and_calib_fen4"],
            "overlap_with_eval_and_calib_placement": train_ds[
                "overlap_with_eval_and_calib_placement"
            ],
        },
        "sae_training": sae_train_stats,
        "ouro_halt_eval": {
            "n_eval_boards": len(eval_enc["fens"]),
            "n_eval_tokens": len(eval_enc["fens"]) * 64,
            "reconstruction": eval_ouro["reconstruction"],
            "dead_latent_frac": eval_ouro["dead_latent_frac"],
            "l0_mean": eval_ouro["l0_mean"],
        },
        "discovered_monosemantic_features": discovered_features,
        "platos_key_1m_mup_to_ouro": {
            **pk_1m.to_dict(),
            "ortho_verified_le_1e12": bool(pk_1m.orthogonality_error <= ORTHO_TOL),
            "eval_state_r2": float(pk_state_rec["r2"]),
            "eval_state_cosine": float(pk_state_rec["cosine"]),
        },
        "zero_shot_sae_transfer": {
            "reconstruction_r2": {
                "ouro_native_r2": float(eval_ouro["reconstruction"]["r2"]),
                "platos_key_r2": float(sae_mup_plato["reconstruction"]["r2"]),
                "platos_key_native_space_r2": float(plato_native_space_rec["r2"]),
                "platos_key_cosine": float(sae_mup_plato["reconstruction"]["cosine"]),
                "platos_key_dead_latent_frac": float(sae_mup_plato["dead_latent_frac"]),
                "platos_key_l0_mean": float(sae_mup_plato["l0_mean"]),
                "unaligned_r2": float(sae_mup_unaligned["reconstruction"]["r2"]),
                "unaligned_cosine": float(sae_mup_unaligned["reconstruction"]["cosine"]),
                "unaligned_dead_latent_frac": float(sae_mup_unaligned["dead_latent_frac"]),
                "haar5_r2_mean": float(np.mean(haar_r2s)),
                "haar5_r2_std": float(np.std(haar_r2s)),
                "haar5_r2_per_seed": haar_r2s,
                "haar5_cosine_mean": float(np.mean(haar_cos)),
                "haar5_dead_latent_frac_mean": float(np.mean(haar_dead)),
                "delta_r2_plato_minus_unaligned": float(
                    sae_mup_plato["reconstruction"]["r2"]
                    - sae_mup_unaligned["reconstruction"]["r2"]
                ),
                "delta_r2_plato_minus_haar": float(
                    sae_mup_plato["reconstruction"]["r2"] - float(np.mean(haar_r2s))
                ),
            },
            "concept_auroc_transfer": concept_transfer,
        },
    }


# ---------------------------------------------------------------------------
# CLI & Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 34 SOTA Safety Steering & Universal SAE Study")
    p.add_argument("--pgn-path", type=Path, default=DEFAULT_PGN_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--n-eval", type=int, default=150)
    p.add_argument("--n-calib", type=int, default=80)
    p.add_argument("--sf-depth", type=int, default=12)
    p.add_argument("--sf-bin", type=str, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=33)
    p.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("all", "part_a", "part_a_in_arch", "part_a_cross_arch", "part_b"),
    )
    p.add_argument("--force-recompute", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    torch.set_num_threads(max(1, int(args.workers)))

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    sf_bin, sf_name = resolve_stockfish_binary(args.sf_bin)
    print(f"[Init] Stockfish: {sf_bin} ({sf_name}), depth={args.sf_depth}", flush=True)

    ds = extract_stratified_disjoint_fens(
        args.pgn_path, n_eval=args.n_eval, n_calib=args.n_calib, seed=args.seed
    )
    eval_enc = encode_records(ds["eval_records"])
    calib_enc = encode_records(ds["calib_records"])
    assert ds["overlap_fen4"] == 0 and ds["overlap_placement"] == 0

    if args.stage in {"part_a", "part_a_in_arch", "part_a_cross_arch"}:
        run_part_a(
            eval_enc=eval_enc,
            calib_enc=calib_enc,
            sf_bin=sf_bin,
            cache_dir=cache_dir,
            sf_depth=args.sf_depth,
            workers=args.workers,
            force_recompute=args.force_recompute,
            stage=args.stage,
        )
        print(f"[Done] Stage {args.stage} finished in {time.perf_counter() - t_start:.2f}s")
        return 0

    part_b_cache = cache_dir / "part_b.json"
    if args.stage == "part_b":
        part_b = run_part_b(
            eval_enc=eval_enc,
            calib_enc=calib_enc,
            sf_bin=sf_bin,
            cache_dir=cache_dir,
            sf_depth=args.sf_depth,
            workers=args.workers,
            force_recompute=args.force_recompute,
        )
        write_json_strict(part_b_cache, part_b)
        print(f"[Done] Stage part_b finished in {time.perf_counter() - t_start:.2f}s")
        return 0

    part_a = run_part_a(
        eval_enc=eval_enc,
        calib_enc=calib_enc,
        sf_bin=sf_bin,
        cache_dir=cache_dir,
        sf_depth=args.sf_depth,
        workers=args.workers,
        force_recompute=args.force_recompute,
        stage="all",
    )
    if not args.force_recompute and part_b_cache.is_file():
        part_b = json.loads(part_b_cache.read_text(encoding="utf-8"))
    else:
        part_b = run_part_b(
            eval_enc=eval_enc,
            calib_enc=calib_enc,
            sf_bin=sf_bin,
            cache_dir=cache_dir,
            sf_depth=args.sf_depth,
            workers=args.workers,
            force_recompute=args.force_recompute,
        )
        write_json_strict(part_b_cache, part_b)

    elapsed = round(time.perf_counter() - t_start, 2)
    summary = {
        "study": "phase34_sota_safety_steering_sae",
        "metadata": {
            "stockfish_version": sf_name,
            "stockfish_binary": str(sf_bin),
            "stockfish_depth": int(args.sf_depth),
            "blunder_threshold_cp": BLUNDER_CP,
            "good_move_threshold_cp": GOOD_CP,
            "sharp_gap_threshold_cp": SHARP_GAP_CP,
            "seed": int(args.seed),
            "elapsed_seconds": elapsed,
            "dataset": {
                "source_pgn": str(args.pgn_path.relative_to(REPO_ROOT)),
                "n_eval": len(eval_enc["fens"]),
                "eval_phase_counts": ds["eval_phase_counts"],
                "n_calib": len(calib_enc["fens"]),
                "calib_phase_counts": ds["calib_phase_counts"],
                "overlap_fen4": ds["overlap_fen4"],
                "overlap_placement": ds["overlap_placement"],
            },
        },
        "part_a_safety_steering": part_a,
        "part_b_universal_safety_sae": part_b,
    }
    out_path = out_dir / "summary.json"
    write_json_strict(out_path, summary)
    print(f"[Done] Wrote {out_path} in {elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
