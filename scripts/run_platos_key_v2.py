#!/usr/bin/env python3
"""Reproducible CPU CLI runner for INTERP #9b-v2 (3A) & INTERP #9c-v2 (3B).

Executes two strictly ``$0.00`` CPU-only Chess *Plato's Key* follow-up studies
using the verified Phase 1/2 checkpoints (Dense 58M ``scale_50m``,
``LoopChess-50M``, and ``LoopChess-1M``):

- **3A (`INTERP #9b-v2` — 3-Model Transitive Composition):**
  Composes ``Dense 58M -> LoopChess-50M -> LoopChess-1M`` via a single closed-form
  semi-orthogonal matrix ``R_chain = R_1 @ R_2`` (zero middle-model inference)
  across 14 representative ``(L_dense, r_mid, r_1m)`` triples, comparing against
  direct ``R_direct``, composed/direct Ridge controls, and a Haar-uniform random
  orthogonal control — plus a **Disjoint-Fit Hub Check** where ``Dense 58M`` and
  ``LoopChess-1M`` share zero calibration boards.

- **3B (`INTERP #9c-v2` — Localized Square-Selective PV-Square Surgery):**
  Grafts ONLY the Top-8 (`12.5%`) unsupervised cumulative loop-delta PV squares
  from Donor Board B into Recipient Board A via genuine (non-equivariant)
  ``forward_from_graft`` across 3 model pairs (4 tap configs: Cross-Scale
  ``LoopChess-50M r6 -> LoopChess-1M {r4, r8}``, Same-Scale Reverse
  ``LoopChess-50M r8 -> Dense 58M L12``, and Same-Scale Forward
  ``Dense 58M L12 -> LoopChess-50M r6``), comparing against 5-seed Random-8
  (``mean +- std`` + one-sided Mann-Whitney U p-value), Bottom-8 quiet negative
  control, All-64, and Self-Swap ceilings (both Counterfactual ``B -> A`` and
  Same-Board ``A -> A``).

Usage::

    venv/bin/python scripts/run_platos_key_v2.py \\
      --val-shard /tmp/val_shard_plato.bin \\
      --cache-dir /tmp/plato_cache \\
      --n-fit 500 --n-test 200 --seed 42 \\
      --batch-size 32 --threads 2 --device cpu \\
      --run-3a --run-3b \\
      --output-dir results/phase3_platos_key_v2
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chessfm.chess_transformer.data import CHESSPOS64_DTYPE
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device
from chessfm.interp.platos_key import (
    compose_platos_keys,
    compose_ridge_maps,
    compute_per_square_loop_delta,
    evaluate_localized_surgery,
    evaluate_transitive_composition,
    extract_layer_states,
    extract_native_outputs,
    fit_platos_key,
    fit_random_orthogonal_key,
    fit_ridge_map,
    format_tap_key,
    forward_from_graft,
    is_looped_model,
    select_topk_squares,
)

# 14 representative (L_dense, r_mid, r_1m) triples spanning early/mid/late depth
TRIPLES_3A: tuple[tuple[str, str, str], ...] = (
    ("L4", "r2", "r4"),
    ("L4", "r2", "r8"),
    ("L8", "r2", "r4"),
    ("L8", "r2", "r8"),
    ("L8", "r4", "r4"),
    ("L8", "r4", "r8"),
    ("L12", "r2", "r4"),
    ("L12", "r2", "r8"),
    ("L12", "r4", "r4"),
    ("L12", "r4", "r8"),
    ("L12", "r6", "r4"),
    ("L12", "r6", "r8"),
    ("L12", "r8", "r8"),
    ("L14", "r6", "r8"),
)


def _load_v1_runner_helpers() -> Any:
    """Import canonical split/JSON helpers from sibling ``scripts/run_platos_key.py``."""
    v1_path = Path(__file__).resolve().with_name("run_platos_key.py")
    spec = importlib.util.spec_from_file_location("_chessfm_run_platos_key_v1", v1_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load helper module at {v1_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_no_nans(obj: Any, path: str = "root") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_no_nans(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_check_no_nans(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        bad.append(f"{path}={obj}")
    return bad


def _get_canonical_splits(
    v1_mod: Any,
    val_shard_path: str | Path,
    *,
    n_fit: int,
    n_test: int,
    seed: int,
) -> dict[str, Any]:
    """Match Phase 2's canonical ``(2000, 500)`` deduplicated split sliced to ``[:n_fit], [:n_test]``."""
    shard = Path(val_shard_path)
    mm = np.memmap(shard, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(mm.shape[0])
    del mm

    base_fit = max(2000, n_fit)
    base_test = max(500, n_test)
    if n_total >= base_fit + base_test:
        splits = v1_mod.load_val_shard_splits(shard, n_fit=base_fit, n_test=base_test, seed=seed)
        splits["fit_planes"] = splits["fit_planes"][:n_fit].contiguous()
        splits["test_planes"] = splits["test_planes"][:n_test].contiguous()
        splits["test_best_move_idx"] = splits["test_best_move_idx"][:n_test].contiguous()
        splits["test_wdl_targets"] = splits["test_wdl_targets"][:n_test].contiguous()
        splits["test_legal_masks"] = splits["test_legal_masks"][:n_test].copy()
        splits["n_fit"] = int(n_fit)
        splits["n_test"] = int(n_test)
        splits["canonical_parent_split"] = {"base_fit": base_fit, "base_test": base_test}
        return splits

    splits = v1_mod.load_val_shard_splits(shard, n_fit=n_fit, n_test=n_test, seed=seed)
    splits["canonical_parent_split"] = {"base_fit": n_fit, "base_test": n_test}
    return splits


def _compute_legal_top1_acc(
    policy_logits: torch.Tensor,
    best_move_idx: torch.Tensor,
    legal_masks: np.ndarray,
) -> float:
    lg = policy_logits.detach().to(device="cpu", dtype=torch.float64)
    mask_t = torch.from_numpy(np.asarray(legal_masks, dtype=bool))
    has_any = mask_t.any(dim=-1, keepdim=True)
    eff = torch.where(has_any, mask_t, torch.ones_like(mask_t))
    masked = lg.masked_fill(~eff, -1e9)
    preds = masked.argmax(dim=-1)
    return float((preds == best_move_idx.cpu().long()).double().mean().item())


def _try_load_cached_bundle(
    cache_dir: Path,
    *,
    required_fit_taps: list[str],
    required_test_taps: list[str],
    n_fit: int,
    n_test: int,
    seed: int,
    load_native: bool = True,
) -> dict[str, Any] | None:
    """Read-only loader for a cached state directory; returns None if missing or mismatched."""
    meta_path = cache_dir / "meta.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        int(meta.get("n_fit", -1)) != n_fit
        or int(meta.get("n_test", -1)) != n_test
        or int(meta.get("seed", -1)) != seed
    ):
        return None

    fit_states: dict[str, np.ndarray] = {}
    for tk in required_fit_taps:
        fp = cache_dir / f"fit_{tk}.npy"
        if not fp.is_file():
            return None
        arr = np.load(fp)
        if arr.shape[0] != n_fit:
            return None
        fit_states[tk] = np.ascontiguousarray(arr, dtype=np.float32)

    test_states: dict[str, np.ndarray] = {}
    for tk in required_test_taps:
        fp = cache_dir / f"test_{tk}.npy"
        if not fp.is_file():
            return None
        arr = np.load(fp)
        if arr.shape[0] != n_test:
            return None
        test_states[tk] = np.ascontiguousarray(arr, dtype=np.float32)

    native_outputs: dict[str, torch.Tensor] = {}
    if load_native:
        pol_path = cache_dir / "test_native_policy_logits.npy"
        if not pol_path.is_file():
            return None
        pol = np.load(pol_path)
        if pol.shape[0] != n_test:
            return None
        native_outputs["policy_logits"] = torch.from_numpy(
            np.ascontiguousarray(pol, dtype=np.float32)
        )
        wdl_path = cache_dir / "test_native_wdl_logits.npy"
        if wdl_path.is_file():
            wdl = np.load(wdl_path)
            if wdl.shape[0] == n_test:
                native_outputs["wdl_logits"] = torch.from_numpy(
                    np.ascontiguousarray(wdl, dtype=np.float32)
                )

    return {
        "meta": meta,
        "fit_states": fit_states,
        "test_states": test_states,
        "native_outputs": native_outputs,
        "source_dir": str(cache_dir),
    }


def _extract_and_cache_bundle(
    model: torch.nn.Module,
    *,
    tag: str,
    ckpt_path: str,
    preset: str,
    fit_planes: torch.Tensor | None,
    test_planes: torch.Tensor,
    fit_taps: list[int],
    test_taps: list[int],
    n_fit: int,
    n_test: int,
    seed: int,
    device: torch.device,
    batch_size: int,
    out_dir: Path,
    extract_native: bool = True,
    verify_taps: list[str] | None = None,
) -> dict[str, Any]:
    """Extract hidden states & optional native outputs and cache cleanly under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    looped = is_looped_model(model)
    total_loops = (
        max(int(model.config.default_loops), max(fit_taps + test_taps)) if looped else None
    )

    t0 = time.perf_counter()
    fit_states: dict[str, np.ndarray] = {}
    if fit_planes is not None and fit_taps:
        print(
            f"[extract:{tag}] Extracting fit ({fit_planes.shape[0]} boards, taps={fit_taps})...",
            flush=True,
        )
        fit_states = extract_layer_states(
            model,
            fit_planes,
            tap_points=fit_taps,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        for tk, arr in fit_states.items():
            np.save(out_dir / f"fit_{tk}.npy", arr.astype(np.float32, copy=False))

    test_states: dict[str, np.ndarray] = {}
    if test_taps:
        print(
            f"[extract:{tag}] Extracting test ({test_planes.shape[0]} boards, taps={test_taps})...",
            flush=True,
        )
        test_states = extract_layer_states(
            model,
            test_planes,
            tap_points=test_taps,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        for tk, arr in test_states.items():
            np.save(out_dir / f"test_{tk}.npy", arr.astype(np.float32, copy=False))

    native_outputs: dict[str, torch.Tensor] = {}
    identity_diffs: dict[str, float] = {}
    if extract_native:
        native_outputs = extract_native_outputs(
            model,
            test_planes,
            num_loops=total_loops,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        np.save(
            out_dir / "test_native_policy_logits.npy",
            native_outputs["policy_logits"].numpy().astype(np.float32, copy=False),
        )
        if "wdl_logits" in native_outputs:
            np.save(
                out_dir / "test_native_wdl_logits.npy",
                native_outputs["wdl_logits"].numpy().astype(np.float32, copy=False),
            )

        n_chk = min(4, int(test_planes.shape[0]))
        check_keys = verify_taps if verify_taps is not None else list(test_states.keys())
        for tk in check_keys:
            if tk not in test_states:
                continue
            g_out = forward_from_graft(
                model,
                test_planes[:n_chk],
                test_states[tk][:n_chk],
                inject_at=tk,
                total_loops=total_loops,
                device=device,
                batch_size=min(batch_size, n_chk),
                amp_dtype="none",
            )
            diff = float(
                (g_out["policy_logits"] - native_outputs["policy_logits"][:n_chk])
                .abs()
                .max()
                .item()
            )
            identity_diffs[tk] = diff

    elapsed = time.perf_counter() - t0
    meta = {
        "tag": tag,
        "checkpoint": ckpt_path,
        "preset": preset,
        "is_looped": looped,
        "d_model": int(model.config.d_model),
        "total_loops": total_loops,
        "fit_taps": [format_tap_key(t, looped=looped) for t in fit_taps],
        "test_taps": [format_tap_key(t, looped=looped) for t in test_taps],
        "n_fit": int(n_fit),
        "n_test": int(n_test),
        "seed": int(seed),
        "identity_graft_max_abs_diff_by_tap": identity_diffs,
        "extract_elapsed_sec": round(elapsed, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[extract:{tag}] Done in {elapsed:.1f}s -> {out_dir}", flush=True)
    return {
        "meta": meta,
        "fit_states": fit_states,
        "test_states": test_states,
        "native_outputs": native_outputs,
        "source_dir": str(out_dir),
    }


def _load_or_extract_bundle(
    *,
    tag: str,
    ckpt_path: str,
    preset: str,
    looped: bool,
    loop_regime: str | None,
    fit_taps: list[int],
    test_taps: list[int],
    splits: dict[str, Any],
    readonly_cache_root: Path | None,
    work_cache_root: Path,
    device: torch.device,
    batch_size: int,
    extract_native: bool = True,
    verify_taps: list[str] | None = None,
    model_cache: dict[str, torch.nn.Module] | None = None,
) -> dict[str, Any]:
    req_fit = [format_tap_key(t, looped=looped) for t in fit_taps]
    req_test = [format_tap_key(t, looped=looped) for t in test_taps]
    n_fit = int(splits["n_fit"])
    n_test = int(splits["n_test"])
    seed = int(splits["seed"])

    candidate_dirs: list[Path] = []
    if readonly_cache_root is not None:
        candidate_dirs.append(readonly_cache_root / tag)
    candidate_dirs.append(work_cache_root / tag)

    for cdir in candidate_dirs:
        loaded = _try_load_cached_bundle(
            cdir,
            required_fit_taps=req_fit,
            required_test_taps=req_test,
            n_fit=n_fit,
            n_test=n_test,
            seed=seed,
            load_native=extract_native,
        )
        if loaded is not None:
            print(f"[cache:{tag}] Reused verified cache from {cdir}", flush=True)
            return loaded

    if model_cache is not None and tag in model_cache:
        model = model_cache[tag]
    else:
        model = load_chess_transformer_checkpoint(
            ckpt_path,
            preset=preset,
            looped=looped,
            loop_regime=loop_regime,
            device=device,
        )
        if model_cache is not None:
            model_cache[tag] = model

    return _extract_and_cache_bundle(
        model,
        tag=tag,
        ckpt_path=ckpt_path,
        preset=preset,
        fit_planes=splits["fit_planes"] if fit_taps else None,
        test_planes=splits["test_planes"],
        fit_taps=fit_taps,
        test_taps=test_taps,
        n_fit=n_fit,
        n_test=n_test,
        seed=seed,
        device=device,
        batch_size=batch_size,
        out_dir=work_cache_root / tag,
        extract_native=extract_native,
        verify_taps=verify_taps,
    )


def run_experiment_3a(
    *,
    splits: dict[str, Any],
    scale50m_bundle: dict[str, Any],
    loop50m_bundle: dict[str, Any],
    loop1m_bundle: dict[str, Any],
    loop1m_model: torch.nn.Module,
    ridge_lambda: float,
    seed: int,
    device: torch.device,
    batch_size: int,
    v1_mod: Any,
    output_path: Path,
) -> dict[str, Any]:
    """Execute INTERP #9b-v2: 3-Model Transitive Composition (14 triples + Disjoint-Fit Hub Check)."""
    t0 = time.perf_counter()
    print("\n=== Running 3A (INTERP #9b-v2): 3-Model Transitive Composition ===", flush=True)

    test_planes = splits["test_planes"]
    test_best_moves = splits["test_best_move_idx"]
    test_legal_masks = splits["test_legal_masks"]
    test_wdl = splits["test_wdl_targets"]
    n_fit = int(splits["n_fit"])

    triples_results: dict[str, Any] = {}
    best_chain_cf_key: str | None = None
    best_chain_cf_val = -1.0
    best_chain_top1_key: str | None = None
    best_chain_top1_val = -1.0
    best_retention_cf_key: str | None = None
    best_retention_cf_val = -1.0

    for l_dense, r_mid, r_1m in TRIPLES_3A:
        triple_name = f"{l_dense}_to_{r_mid}_to_{r_1m}"
        t_trip = time.perf_counter()

        x_a_fit = scale50m_bundle["fit_states"][l_dense]
        x_a_test = scale50m_bundle["test_states"][l_dense]
        x_b_fit = loop50m_bundle["fit_states"][r_mid]
        x_c_fit = loop1m_bundle["fit_states"][r_1m]
        x_c_test = loop1m_bundle["test_states"][r_1m]

        k1 = fit_platos_key(x_a_fit, x_b_fit)
        k2 = fit_platos_key(x_b_fit, x_c_fit)
        k_chain = compose_platos_keys(k1, k2, X_donor=x_a_fit, X_recipient=x_c_fit)
        k_direct = fit_platos_key(x_a_fit, x_c_fit)

        r1 = fit_ridge_map(x_a_fit, x_b_fit, ridge_lambda=ridge_lambda)
        r2 = fit_ridge_map(x_b_fit, x_c_fit, ridge_lambda=ridge_lambda)
        r_chain = compose_ridge_maps(r1, r2, X_donor=x_a_fit, X_recipient=x_c_fit)
        r_direct = fit_ridge_map(x_a_fit, x_c_fit, ridge_lambda=ridge_lambda)

        k_rand = fit_random_orthogonal_key(x_a_fit, x_c_fit, seed=seed, match_norm=True)

        # Verify exact algebraic composition parity on held-out test states
        x_test_64 = x_a_test.astype(np.float64, copy=False)
        parity_f64 = float(
            np.max(np.abs(k_chain.transform(x_test_64) - k2.transform(k1.transform(x_test_64))))
        )
        parity_f32 = float(
            np.max(np.abs(k_chain.transform(x_a_test) - k2.transform(k1.transform(x_a_test))))
        )
        if k_chain.orthogonality_error >= 1e-12:
            raise RuntimeError(
                f"Semi-orthogonality check failed on {triple_name}: {k_chain.orthogonality_error}"
            )
        if parity_f64 >= 1e-10:
            raise RuntimeError(f"Float64 composition parity failed on {triple_name}: {parity_f64}")

        eval_res = evaluate_transitive_composition(
            loop1m_model,
            test_planes,
            x_a_test,
            x_c_test,
            k_chain,
            k_direct,
            inject_at=r_1m,
            best_move_idx=test_best_moves,
            donor_native_outputs=scale50m_bundle["native_outputs"],
            recipient_native_outputs=loop1m_bundle["native_outputs"],
            legal_masks=test_legal_masks,
            wdl_targets=test_wdl,
            composed_ridge=r_chain,
            direct_ridge=r_direct,
            random_key=k_rand,
            total_loops=8,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        eval_res["triple"] = {"dense_tap": l_dense, "mid_loop_tap": r_mid, "target_1m_tap": r_1m}
        eval_res["hop_transforms"] = {
            "hop1_dense_to_loop50m": k1.to_dict(),
            "hop2_loop50m_to_loop1m": k2.to_dict(),
        }
        eval_res["algebraic_verification"] = {
            "chain_orthogonality_error": float(k_chain.orthogonality_error),
            "max_abs_diff_vs_sequential_f64": parity_f64,
            "max_abs_diff_vs_sequential_f32": parity_f32,
        }
        eval_res["elapsed_sec"] = round(time.perf_counter() - t_trip, 2)
        triples_results[triple_name] = eval_res

        c_top1 = eval_res["composed"]["full_board"]["grafted_top1_acc"]
        d_top1 = eval_res["direct"]["full_board"]["grafted_top1_acc"]
        c_cf = eval_res["composed"]["counterfactual_swap"]["legal_on_B_matches_donor_B"]
        d_cf = eval_res["direct"]["counterfactual_swap"]["legal_on_B_matches_donor_B"]
        ret_cf = eval_res["comparison"]["cf_b_retention_pct"]
        ret_top1 = eval_res["comparison"]["top1_retention_pct"]
        rand_cf = eval_res["random_orthogonal_control"]["counterfactual_swap"][
            "legal_on_B_matches_donor_B"
        ]

        if c_cf > best_chain_cf_val:
            best_chain_cf_val = c_cf
            best_chain_cf_key = triple_name
        if c_top1 > best_chain_top1_val:
            best_chain_top1_val = c_top1
            best_chain_top1_key = triple_name
        if ret_cf is not None and ret_cf > best_retention_cf_val:
            best_retention_cf_val = ret_cf
            best_retention_cf_key = triple_name

        print(
            f"  [{triple_name:14s}] Chain top1={c_top1:.3f} (Dir={d_top1:.3f}, ret={ret_top1:.1f}%) | "
            f"CF_B={c_cf:.3f} (Dir={d_cf:.3f}, ret={ret_cf:.1f}%, Rand={rand_cf:.3f}) | "
            f"ortho={k_chain.orthogonality_error:.1e} ({eval_res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    # Bonus Disjoint-Fit Hub Check: fit A->B on [0:half], B->C on [half:n_fit]
    half = n_fit // 2
    disjoint_targets = []
    if best_chain_cf_key is not None:
        disjoint_targets.append(best_chain_cf_key)
    if "L12_to_r6_to_r8" not in disjoint_targets:
        disjoint_targets.append("L12_to_r6_to_r8")

    disjoint_hub_checks: dict[str, Any] = {}
    for triple_name in disjoint_targets:
        l_dense, r_mid, r_1m = (
            triples_results[triple_name]["triple"]["dense_tap"],
            triples_results[triple_name]["triple"]["mid_loop_tap"],
            triples_results[triple_name]["triple"]["target_1m_tap"],
        )
        x_a_fit = scale50m_bundle["fit_states"][l_dense]
        x_a_test = scale50m_bundle["test_states"][l_dense]
        x_b_fit = loop50m_bundle["fit_states"][r_mid]
        x_c_fit = loop1m_bundle["fit_states"][r_1m]
        x_c_test = loop1m_bundle["test_states"][r_1m]

        k1_d = fit_platos_key(x_a_fit[:half], x_b_fit[:half])
        k2_d = fit_platos_key(x_b_fit[half:n_fit], x_c_fit[half:n_fit])
        k_chain_d = compose_platos_keys(k1_d, k2_d, X_donor=x_a_fit, X_recipient=x_c_fit)
        k_direct_full = fit_platos_key(x_a_fit, x_c_fit)
        k_direct_half = fit_platos_key(x_a_fit[:half], x_c_fit[:half])

        r1_d = fit_ridge_map(x_a_fit[:half], x_b_fit[:half], ridge_lambda=ridge_lambda)
        r2_d = fit_ridge_map(x_b_fit[half:n_fit], x_c_fit[half:n_fit], ridge_lambda=ridge_lambda)
        r_chain_d = compose_ridge_maps(r1_d, r2_d, X_donor=x_a_fit, X_recipient=x_c_fit)
        r_direct_full = fit_ridge_map(x_a_fit, x_c_fit, ridge_lambda=ridge_lambda)
        k_rand = fit_random_orthogonal_key(x_a_fit, x_c_fit, seed=seed, match_norm=True)

        x_test_64 = x_a_test.astype(np.float64, copy=False)
        parity_f64 = float(
            np.max(
                np.abs(k_chain_d.transform(x_test_64) - k2_d.transform(k1_d.transform(x_test_64)))
            )
        )
        mu_hub_diff = float(np.linalg.norm(k1_d.mu_recipient - k2_d.mu_donor))

        vs_full = evaluate_transitive_composition(
            loop1m_model,
            test_planes,
            x_a_test,
            x_c_test,
            k_chain_d,
            k_direct_full,
            inject_at=r_1m,
            best_move_idx=test_best_moves,
            donor_native_outputs=scale50m_bundle["native_outputs"],
            recipient_native_outputs=loop1m_bundle["native_outputs"],
            legal_masks=test_legal_masks,
            wdl_targets=test_wdl,
            composed_ridge=r_chain_d,
            direct_ridge=r_direct_full,
            random_key=k_rand,
            total_loops=8,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        vs_half = evaluate_transitive_composition(
            loop1m_model,
            test_planes,
            x_a_test,
            x_c_test,
            k_chain_d,
            k_direct_half,
            inject_at=r_1m,
            best_move_idx=test_best_moves,
            donor_native_outputs=scale50m_bundle["native_outputs"],
            recipient_native_outputs=loop1m_bundle["native_outputs"],
            legal_masks=test_legal_masks,
            wdl_targets=test_wdl,
            total_loops=8,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        disjoint_hub_checks[triple_name] = {
            "hop1_fit_slice": [0, half],
            "hop2_fit_slice": [half, n_fit],
            "shared_calibration_boards": 0,
            "mu_hub_offset_l2": mu_hub_diff,
            "chain_orthogonality_error": float(k_chain_d.orthogonality_error),
            "max_abs_diff_vs_sequential_f64": parity_f64,
            "vs_direct_full_500": vs_full,
            "vs_direct_half_250": vs_half,
        }
        print(
            f"  [DISJOINT HUB {triple_name}] shared=0, ||mu_B1-mu_B2||={mu_hub_diff:.4f}, "
            f"Chain top1={vs_full['composed']['full_board']['grafted_top1_acc']:.3f} "
            f"(ret vs 500={vs_full['comparison']['top1_retention_pct']:.1f}%, "
            f"ret vs 250={vs_half['comparison']['top1_retention_pct']:.1f}%), "
            f"CF_B={vs_full['composed']['counterfactual_swap']['legal_on_B_matches_donor_B']:.3f} "
            f"(ret vs 500={vs_full['comparison']['cf_b_retention_pct']:.1f}%)",
            flush=True,
        )

    report = {
        "experiment": "interp_9b_v2_platos_key_transitive_composition",
        "chain_models": {
            "model_a_donor": {"name": "scale_50m", "d_model": 512, "is_looped": False},
            "model_b_hub": {"name": "loop_50m", "d_model": 512, "is_looped": True},
            "model_c_recipient": {"name": "loop_1m", "d_model": 128, "is_looped": True},
        },
        "dataset": {
            "shard_path": splits["shard_path"],
            "n_fit": int(splits["n_fit"]),
            "n_test": int(splits["n_test"]),
            "seed": int(splits["seed"]),
            "canonical_parent_split": splits["canonical_parent_split"],
            "verified_fit_test_board_overlap": 0,
        },
        "ridge_lambda": float(ridge_lambda),
        "num_triples": len(triples_results),
        "summary": {
            "best_triple_by_chain_cf_b": best_chain_cf_key,
            "best_chain_cf_b": best_chain_cf_val,
            "best_triple_by_chain_top1": best_chain_top1_key,
            "best_chain_top1": best_chain_top1_val,
            "best_triple_by_cf_b_retention_pct": best_retention_cf_key,
            "best_cf_b_retention_pct": best_retention_cf_val,
        },
        "triples": triples_results,
        "disjoint_fit_hub_checks": disjoint_hub_checks,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    sanitized = v1_mod._sanitize_json(report)
    bad = _check_no_nans(sanitized)
    if bad:
        raise RuntimeError(f"Non-finite values in 3A report: {bad[:5]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(sanitized, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"[3A] Saved verified report to {output_path} ({report['total_elapsed_sec']:.1f}s)",
        flush=True,
    )
    return sanitized


def run_experiment_3b(
    *,
    splits: dict[str, Any],
    scale50m_bundle: dict[str, Any],
    loop50m_bundle: dict[str, Any],
    loop50m_traj_bundle: dict[str, Any],
    loop1m_bundle: dict[str, Any],
    scale50m_ckpt: str,
    loop50m_ckpt: str,
    loop1m_model: torch.nn.Module,
    k_squares: int,
    random_seeds: tuple[int, ...],
    device: torch.device,
    batch_size: int,
    v1_mod: Any,
    output_path: Path,
) -> dict[str, Any]:
    """Execute INTERP #9c-v2: Localized Square-Selective PV-Square Surgery across 3 model pairs."""
    t0 = time.perf_counter()
    print("\n=== Running 3B (INTERP #9c-v2): Localized PV-Square Surgery ===", flush=True)

    test_planes = splits["test_planes"]
    test_best_moves = splits["test_best_move_idx"]
    test_legal_masks = splits["test_legal_masks"]
    test_wdl = splits["test_wdl_targets"]

    # Exact INTERP #7c-v2 cumulative 1-step per-square loop-delta heatmaps (r0..r8)
    loop50m_r0_r8 = [loop50m_traj_bundle["test_states"][f"r{r}"] for r in range(9)]
    loop1m_r0_r8 = [loop1m_bundle["test_states"][f"r{r}"] for r in range(9)]
    loop50m_delta_scores = compute_per_square_loop_delta(
        loop50m_r0_r8, mode="cumulative_step_delta"
    )
    loop1m_delta_scores = compute_per_square_loop_delta(loop1m_r0_r8, mode="cumulative_step_delta")

    # Cross-check exact alignment between loop50m_r0_r8["r8"] and cached loop50m["r8"]
    r8_alignment_diff = float(
        np.max(
            np.abs(loop50m_traj_bundle["test_states"]["r8"] - loop50m_bundle["test_states"]["r8"])
        )
    )
    print(
        f"  [heatmap] LoopChess-50M r0..r8 vs cached r8 max_abs_diff = {r8_alignment_diff:.2e}",
        flush=True,
    )

    # Measure unsupervised Top-k overlap between LoopChess-50M and LoopChess-1M heatmaps
    _, mask_50m = select_topk_squares(loop50m_delta_scores, k=k_squares, largest=True)
    _, mask_1m = select_topk_squares(loop1m_delta_scores, k=k_squares, largest=True)
    heatmap_top_k_overlap = float(np.mean(np.sum(mask_50m & mask_1m, axis=-1) / float(k_squares)))
    print(
        f"  [heatmap] Top-{k_squares} overlap between LoopChess-50M & LoopChess-1M = "
        f"{100.0 * heatmap_top_k_overlap:.1f}% (random chance = {100.0 * k_squares / 64.0:.1f}%)",
        flush=True,
    )

    pairs_results: dict[str, Any] = {}

    def _log_pair_summary(name: str, res: dict[str, Any], elapsed_s: float) -> None:
        cf = res["counterfactual"]
        top = cf["top_k_pv"]
        rnd = cf["random_k"]["mean"]
        rnd_std = cf["random_k"]["std"]
        bot = cf["bottom_k"]
        a64 = cf["all_64"]
        ss_k = cf["self_swap_top_k"]
        st = cf["localization_summary"]["statistical_tests"]
        cov = top["pv_from_to_coverage"]
        print(
            f"  [{name}] ({elapsed_s:.1f}s)\n"
            f"    CF_B:  Top-{k_squares}={top['legal_on_B_matches_donor_B']:.3f} vs "
            f"Rand-{k_squares}={rnd['legal_on_B_matches_donor_B']:.3f}+-{rnd_std['legal_on_B_matches_donor_B']:.3f} vs "
            f"Bot-{k_squares}={bot['legal_on_B_matches_donor_B']:.3f} | "
            f"All-64={a64['legal_on_B_matches_donor_B']:.3f} | SelfTop-{k_squares}={ss_k['legal_on_B_matches_recipient_B']:.3f}\n"
            f"    Flip:  Top-{k_squares}={top['legal_on_A_flipped_from_recipient_A']:.3f} vs "
            f"Rand-{k_squares}={rnd['legal_on_A_flipped_from_recipient_A']:.3f} vs "
            f"Bot-{k_squares}={bot['legal_on_A_flipped_from_recipient_A']:.3f}\n"
            f"    dProb: Top-{k_squares}={top['delta_prob_donor_B_top1_on_B']:+.4f} vs "
            f"Rand-{k_squares}={rnd['delta_prob_donor_B_top1_on_B']:+.4f} "
            f"(MWU p={st['top_k_vs_random_k_delta_prob_mwu']['p_value']:.2e}) | "
            f"dKL: Top-{k_squares}={top['kl_reduction_vs_recipient_A']:+.4f} vs "
            f"Rand-{k_squares}={rnd['kl_reduction_vs_recipient_A']:+.4f} "
            f"(MWU p={st['top_k_vs_random_k_kl_reduction_mwu']['p_value']:.2e})\n"
            f"    PV Cov (Donor B): from={cov['donor_top1_from_sq_in_mask_rate']:.3f}, "
            f"to={cov['donor_top1_to_sq_in_mask_rate']:.3f}, "
            f"either={cov['donor_top1_either_sq_in_mask_rate']:.3f}, "
            f"both={cov['donor_top1_both_sq_in_mask_rate']:.3f}",
            flush=True,
        )

    # Pair 1a & 1b: Cross-Scale LoopChess-50M r6 -> LoopChess-1M {r4, r8}
    for r_target in ("r4", "r8"):
        name = f"cross_scale_loop50m_r6_to_loop1m_{r_target}"
        tp = time.perf_counter()
        pk = fit_platos_key(
            loop50m_bundle["fit_states"]["r6"], loop1m_bundle["fit_states"][r_target]
        )
        res = evaluate_localized_surgery(
            loop1m_model,
            test_planes,
            loop50m_bundle["test_states"]["r6"],
            loop1m_bundle["test_states"][r_target],
            pk,
            loop50m_delta_scores,
            inject_at=r_target,
            best_move_idx=test_best_moves,
            donor_native_outputs=loop50m_bundle["native_outputs"],
            recipient_native_outputs=loop1m_bundle["native_outputs"],
            k_squares=k_squares,
            random_seeds=random_seeds,
            include_bottom_k=True,
            include_same_board=True,
            legal_masks=test_legal_masks,
            wdl_targets=test_wdl,
            total_loops=8,
            device=device,
            batch_size=batch_size,
            amp_dtype="none",
        )
        elapsed_p = round(time.perf_counter() - tp, 2)
        res["pair_meta"] = {
            "donor_model": "loop_50m",
            "donor_tap": "r6",
            "recipient_model": "loop_1m",
            "recipient_tap": r_target,
            "heatmap_source": "loop_50m_r0_to_r8_cumulative_step_delta",
            "elapsed_sec": elapsed_p,
        }
        pairs_results[name] = res
        _log_pair_summary(name, res, elapsed_p)

    # Pair 2: Same-Scale Reverse LoopChess-50M r8 -> Dense 58M L12
    scale50m_model = load_chess_transformer_checkpoint(
        scale50m_ckpt,
        preset="scale_50m",
        looped=False,
        device=device,
    )
    name = "same_scale_reverse_loop50m_r8_to_scale50m_L12"
    tp = time.perf_counter()
    pk_rev = fit_platos_key(
        loop50m_bundle["fit_states"]["r8"], scale50m_bundle["fit_states"]["L12"]
    )
    res_rev = evaluate_localized_surgery(
        scale50m_model,
        test_planes,
        loop50m_bundle["test_states"]["r8"],
        scale50m_bundle["test_states"]["L12"],
        pk_rev,
        loop50m_delta_scores,
        inject_at="L12",
        best_move_idx=test_best_moves,
        donor_native_outputs=loop50m_bundle["native_outputs"],
        recipient_native_outputs=scale50m_bundle["native_outputs"],
        k_squares=k_squares,
        random_seeds=random_seeds,
        include_bottom_k=True,
        include_same_board=True,
        legal_masks=test_legal_masks,
        wdl_targets=test_wdl,
        device=device,
        batch_size=batch_size,
        amp_dtype="none",
    )
    elapsed_p = round(time.perf_counter() - tp, 2)
    res_rev["pair_meta"] = {
        "donor_model": "loop_50m",
        "donor_tap": "r8",
        "recipient_model": "scale_50m",
        "recipient_tap": "L12",
        "heatmap_source": "loop_50m_r0_to_r8_cumulative_step_delta",
        "elapsed_sec": elapsed_p,
    }
    pairs_results[name] = res_rev
    _log_pair_summary(name, res_rev, elapsed_p)
    del scale50m_model
    gc.collect()

    # Pair 3: Same-Scale Forward Dense 58M L12 -> LoopChess-50M r6
    loop50m_model = load_chess_transformer_checkpoint(
        loop50m_ckpt,
        preset="loop_50m",
        looped=True,
        loop_regime="ouro_halt",
        device=device,
    )
    name = "same_scale_forward_scale50m_L12_to_loop50m_r6"
    tp = time.perf_counter()
    pk_fwd = fit_platos_key(
        scale50m_bundle["fit_states"]["L12"], loop50m_bundle["fit_states"]["r6"]
    )
    res_fwd = evaluate_localized_surgery(
        loop50m_model,
        test_planes,
        scale50m_bundle["test_states"]["L12"],
        loop50m_bundle["test_states"]["r6"],
        pk_fwd,
        loop50m_delta_scores,
        inject_at="r6",
        best_move_idx=test_best_moves,
        donor_native_outputs=scale50m_bundle["native_outputs"],
        recipient_native_outputs=loop50m_bundle["native_outputs"],
        k_squares=k_squares,
        random_seeds=random_seeds,
        include_bottom_k=True,
        include_same_board=True,
        legal_masks=test_legal_masks,
        wdl_targets=test_wdl,
        total_loops=8,
        device=device,
        batch_size=batch_size,
        amp_dtype="none",
    )
    elapsed_p = round(time.perf_counter() - tp, 2)
    res_fwd["pair_meta"] = {
        "donor_model": "scale_50m",
        "donor_tap": "L12",
        "recipient_model": "loop_50m",
        "recipient_tap": "r6",
        "heatmap_source": "loop_50m_r0_to_r8_cumulative_step_delta",
        "elapsed_sec": elapsed_p,
    }
    pairs_results[name] = res_fwd
    _log_pair_summary(name, res_fwd, elapsed_p)
    del loop50m_model
    gc.collect()

    report = {
        "experiment": "interp_9c_v2_platos_key_localized_pv_square_surgery",
        "dataset": {
            "shard_path": splits["shard_path"],
            "n_fit": int(splits["n_fit"]),
            "n_test": int(splits["n_test"]),
            "seed": int(splits["seed"]),
            "canonical_parent_split": splits["canonical_parent_split"],
            "verified_fit_test_board_overlap": 0,
        },
        "config": {
            "k_squares": int(k_squares),
            "fraction_of_board": float(k_squares / 64.0),
            "random_seeds": [int(s) for s in random_seeds],
            "heatmap_mode": "cumulative_step_delta",
            "loop50m_r0_r8_vs_cached_r8_max_abs_diff": r8_alignment_diff,
            "loop50m_vs_loop1m_top_k_overlap": heatmap_top_k_overlap,
        },
        "num_pairs": len(pairs_results),
        "pairs": pairs_results,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    sanitized = v1_mod._sanitize_json(report)
    bad = _check_no_nans(sanitized)
    if bad:
        raise RuntimeError(f"Non-finite values in 3B report: {bad[:5]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(sanitized, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"[3B] Saved verified report to {output_path} ({report['total_elapsed_sec']:.1f}s)",
        flush=True,
    )
    return sanitized


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run INTERP #9b-v2 (3A Transitive Composition) & #9c-v2 (3B Localized PV-Square Surgery)."
    )
    p.add_argument("--val-shard", type=str, default="/tmp/val_shard_plato.bin")
    p.add_argument(
        "--cache-dir",
        type=str,
        default="/tmp/plato_cache",
        help="Read-only Phase 2 state cache directory (never written to).",
    )
    p.add_argument(
        "--work-cache-dir",
        type=str,
        default=None,
        help="Writable cache directory for newly extracted states (default: <output-dir>/cache).",
    )
    p.add_argument(
        "--scale50m-ckpt",
        type=str,
        default="checkpoints/prod_scale_50m/scale_50m.safetensors",
    )
    p.add_argument(
        "--loop50m-ckpt",
        type=str,
        default="checkpoints/prod_loop_50m/loop_50m.safetensors",
    )
    p.add_argument(
        "--loop1m-ckpt",
        type=str,
        default="checkpoints/prod_loop_1m/loop_1m.safetensors",
    )
    p.add_argument("--n-fit", type=int, default=500)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--ridge-lambda", type=float, default=1e-2)
    p.add_argument("--k-squares", type=int, default=8)
    p.add_argument("--random-seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--run-3a", action="store_true")
    p.add_argument("--run-3b", action="store_true")
    p.add_argument("--output-dir", type=str, default="results/phase3_platos_key_v2")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_3a = args.run_3a or (not args.run_3a and not args.run_3b)
    run_3b = args.run_3b or (not args.run_3a and not args.run_3b)

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = resolve_torch_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    readonly_cache = Path(args.cache_dir) if args.cache_dir else None
    work_cache = Path(args.work_cache_dir) if args.work_cache_dir else (out_dir / "cache")
    work_cache.mkdir(parents=True, exist_ok=True)

    random_seeds = tuple(int(tok.strip()) for tok in args.random_seeds.split(",") if tok.strip())
    if not random_seeds:
        raise ValueError(f"Empty --random-seeds: {args.random_seeds!r}")

    v1_mod = _load_v1_runner_helpers()
    print(
        f"[setup] Loading canonical splits from {args.val_shard} "
        f"(n_fit={args.n_fit}, n_test={args.n_test}, seed={args.seed})...",
        flush=True,
    )
    splits = _get_canonical_splits(
        v1_mod,
        args.val_shard,
        n_fit=args.n_fit,
        n_test=args.n_test,
        seed=args.seed,
    )

    model_cache: dict[str, torch.nn.Module] = {}

    scale50m_bundle = _load_or_extract_bundle(
        tag="scale_50m",
        ckpt_path=args.scale50m_ckpt,
        preset="scale_50m",
        looped=False,
        loop_regime=None,
        fit_taps=[4, 8, 12, 14],
        test_taps=[4, 8, 12, 14],
        splits=splits,
        readonly_cache_root=readonly_cache,
        work_cache_root=work_cache,
        device=device,
        batch_size=args.batch_size,
        extract_native=True,
        model_cache=model_cache,
    )
    loop50m_bundle = _load_or_extract_bundle(
        tag="loop_50m",
        ckpt_path=args.loop50m_ckpt,
        preset="loop_50m",
        looped=True,
        loop_regime="ouro_halt",
        fit_taps=[2, 4, 6, 8],
        test_taps=[2, 4, 6, 8],
        splits=splits,
        readonly_cache_root=readonly_cache,
        work_cache_root=work_cache,
        device=device,
        batch_size=args.batch_size,
        extract_native=True,
        model_cache=model_cache,
    )

    # Sanity check cached native accuracies against canonical splits
    scale50m_acc = _compute_legal_top1_acc(
        scale50m_bundle["native_outputs"]["policy_logits"],
        splits["test_best_move_idx"],
        splits["test_legal_masks"],
    )
    loop50m_acc = _compute_legal_top1_acc(
        loop50m_bundle["native_outputs"]["policy_logits"],
        splits["test_best_move_idx"],
        splits["test_legal_masks"],
    )
    print(
        f"[verify] Native test top-1 alignment check: scale_50m={scale50m_acc:.4f}, "
        f"loop_50m={loop50m_acc:.4f}",
        flush=True,
    )

    # Load LoopChess-1M and extract/reuse its r0..r8 fit & test states
    loop1m_model = load_chess_transformer_checkpoint(
        args.loop1m_ckpt,
        preset="loop_1m",
        looped=True,
        loop_regime="ouro_halt",
        device=device,
    )
    model_cache["loop_1m"] = loop1m_model
    loop1m_bundle = _load_or_extract_bundle(
        tag="loop_1m",
        ckpt_path=args.loop1m_ckpt,
        preset="loop_1m",
        looped=True,
        loop_regime="ouro_halt",
        fit_taps=[4, 8],
        test_taps=list(range(9)),
        splits=splits,
        readonly_cache_root=None,
        work_cache_root=work_cache,
        device=device,
        batch_size=args.batch_size,
        extract_native=True,
        verify_taps=["r4", "r8"],
        model_cache=model_cache,
    )
    loop1m_acc = _compute_legal_top1_acc(
        loop1m_bundle["native_outputs"]["policy_logits"],
        splits["test_best_move_idx"],
        splits["test_legal_masks"],
    )
    print(f"[verify] Native test top-1: loop_1m={loop1m_acc:.4f}", flush=True)

    if run_3a:
        run_experiment_3a(
            splits=splits,
            scale50m_bundle=scale50m_bundle,
            loop50m_bundle=loop50m_bundle,
            loop1m_bundle=loop1m_bundle,
            loop1m_model=loop1m_model,
            ridge_lambda=args.ridge_lambda,
            seed=args.seed,
            device=device,
            batch_size=args.batch_size,
            v1_mod=v1_mod,
            output_path=out_dir / "platos_key_3a_transitive.json",
        )

    if run_3b:
        loop50m_traj_bundle = _load_or_extract_bundle(
            tag="loop_50m_r0_r8",
            ckpt_path=args.loop50m_ckpt,
            preset="loop_50m",
            looped=True,
            loop_regime="ouro_halt",
            fit_taps=[],
            test_taps=list(range(9)),
            splits=splits,
            readonly_cache_root=None,
            work_cache_root=work_cache,
            device=device,
            batch_size=args.batch_size,
            extract_native=False,
        )
        run_experiment_3b(
            splits=splits,
            scale50m_bundle=scale50m_bundle,
            loop50m_bundle=loop50m_bundle,
            loop50m_traj_bundle=loop50m_traj_bundle,
            loop1m_bundle=loop1m_bundle,
            scale50m_ckpt=args.scale50m_ckpt,
            loop50m_ckpt=args.loop50m_ckpt,
            loop1m_model=loop1m_model,
            k_squares=args.k_squares,
            random_seeds=random_seeds,
            device=device,
            batch_size=args.batch_size,
            v1_mod=v1_mod,
            output_path=out_dir / "platos_key_3b_localized.json",
        )


if __name__ == "__main__":
    main()
