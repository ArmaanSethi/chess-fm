#!/usr/bin/env python3
"""CLI runner for INTERP #9-v2: Chess "Plato's Key" Representation Transplantation.

Extracts 64-square hidden states from a donor and recipient ChessFM v2 model
(dense ``ChessTransformer`` and/or looped ``LoopChessTransformer``, same-scale
or cross-scale) on disjoint board-deduplicated fit and test splits of a real
``ChessPos64`` validation shard, fits closed-form thin-SVD Orthogonal /
Semi-Orthogonal Procrustes + global scale (``PlatosKeyTransform``, zero
gradient descent) plus optional unconstrained Ridge control, and evaluates:

1. Identity-graft exactness sanity check on both models (``max_abs_diff < 1e-5``).
2. Full-board graft (``Donor(A) -> Recipient(A)``): legal & raw top-1 Stockfish
   accuracy, ``delta_top1_acc``, donor/recipient top-1 agreement, policy KL,
   WDL accuracy/agreement, and test-set ``R^2`` / cosine similarity.
3. Counterfactual board swap (``Donor(B) -> Recipient(A)`` where ``B = roll(A, 1)``)
   vs. Recipient Self-Swap Ceiling (``Recipient(B) -> Recipient(A)``).
4. Optional ``--bidirectional`` reverse direction (``Recipient -> Donor``).

Usage::

    python scripts/run_platos_key.py \\
      --donor-ckpt checkpoints/prod_scale_50m/latest.safetensors \\
      --donor-preset scale_50m --donor-taps 4,8,12,14,15,16 \\
      --recipient-ckpt checkpoints/prod_loop_50m/latest.safetensors \\
      --recipient-preset loop_50m --recipient-looped --recipient-taps 1,2,4,6,8 \\
      --val-shard data/val_shard.bin --n-fit 2000 --n-test 500 \\
      --include-ridge-control --bidirectional \\
      --output results/platos_key_scale50m_loop50m.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn

from chessfm.chess_transformer.data import (
    CHESSPOS64_DTYPE,
    _unpack_nibbles_np,
    _unpack_targets_from_records,
    unpack_chesspos64_to_planes_branchless,
)
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.uci import load_chess_transformer_checkpoint, resolve_torch_device
from chessfm.interp.platos_key import (
    evaluate_transplantation,
    extract_layer_states,
    extract_native_outputs,
    fit_platos_key,
    fit_ridge_map,
    format_tap_key,
    forward_from_graft,
    is_looped_model,
    parse_tap_index,
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert tensors, numpy values, paths, and non-finite floats for JSON."""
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


def parse_tap_list(taps_str: str) -> list[int]:
    """Parse a comma-separated tap specification like ``'4,8,12,16'`` or ``'L4,L8'``."""
    taps: list[int] = []
    for raw in taps_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        idx = parse_tap_index(tok)
        if idx not in taps:
            taps.append(idx)
    if not taps:
        raise ValueError(f"Empty tap list: {taps_str!r}")
    return taps


def canonical_board_from_record(record: np.void | np.ndarray) -> chess.Board:
    """Reconstruct canonical STM-plays-upward ``chess.Board`` from one ``ChessPos64`` record."""
    row = record[0] if isinstance(record, np.ndarray) else record
    squares = _unpack_nibbles_np(row["board_nibbles"])
    board = chess.Board.empty()
    board.turn = chess.WHITE

    for sq_idx in range(64):
        code = int(squares[sq_idx])
        if 1 <= code <= 6:
            board.set_piece_at(sq_idx, chess.Piece(code, chess.WHITE))
        elif 7 <= code <= 12:
            board.set_piece_at(sq_idx, chess.Piece(code - 6, chess.BLACK))

    meta = int(row["meta_flags"])
    castling_bb = chess.BB_EMPTY
    if meta & (1 << 0):
        castling_bb |= chess.BB_H1
    if meta & (1 << 1):
        castling_bb |= chess.BB_A1
    if meta & (1 << 2):
        castling_bb |= chess.BB_H8
    if meta & (1 << 3):
        castling_bb |= chess.BB_A8
    board.castling_rights = castling_bb

    ep_raw = int(row["ep_square"])
    board.ep_square = ep_raw if ep_raw < 64 else None
    board.halfmove_clock = int(row["rule50"])
    return board


def reconstruct_canonical_legal_masks(records: np.ndarray) -> np.ndarray:
    """Build exact ``(N, 1968)`` boolean legal move masks for ``ChessPos64`` records."""
    n = int(records.shape[0])
    masks = np.zeros((n, 1968), dtype=bool)
    for i in range(n):
        board = canonical_board_from_record(records[i])
        masks[i] = legal_move_mask(board, flipped=False)
    return masks


def _record_board_key(record: np.void) -> bytes:
    """Canonical 34-byte board key (``board_nibbles[32] + (meta_flags[1] & 0x1F) + ep_square[1]``)."""
    return (
        bytes(record["board_nibbles"])
        + bytes([int(record["meta_flags"]) & 0x1F])
        + bytes([int(record["ep_square"])])
    )


def load_val_shard_splits(
    val_shard_path: str | Path,
    *,
    n_fit: int = 2000,
    n_test: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Load disjoint, board-deduplicated fit and test splits from a ``ChessPos64`` shard.

    Guarantees zero canonical board-key overlap between fit and test positions.
    """
    if n_fit < 1 or n_test < 1:
        raise ValueError(f"n_fit and n_test must be >= 1, got n_fit={n_fit}, n_test={n_test}")

    shard_path = Path(val_shard_path)
    if not shard_path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {shard_path}")

    mm = np.memmap(shard_path, dtype=CHESSPOS64_DTYPE, mode="r")
    n_total = int(mm.shape[0])
    if n_total < n_fit + n_test:
        del mm
        raise ValueError(
            f"Validation shard {shard_path} has {n_total} records, fewer than "
            f"n_fit ({n_fit}) + n_test ({n_test}) = {n_fit + n_test}"
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)

    fit_indices: list[int] = []
    test_indices: list[int] = []
    seen_keys: set[bytes] = set()
    needed = n_fit + n_test

    for idx_np in perm:
        idx = int(idx_np)
        key = _record_board_key(mm[idx])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if len(fit_indices) < n_fit:
            fit_indices.append(idx)
        else:
            test_indices.append(idx)
        if len(fit_indices) + len(test_indices) >= needed:
            break

    if len(fit_indices) < n_fit or len(test_indices) < n_test:
        del mm
        raise ValueError(
            f"Shard {shard_path} has only {len(seen_keys)} unique canonical positions; "
            f"need {needed} ({n_fit} fit + {n_test} test)."
        )

    fit_records = np.array(mm[fit_indices], dtype=CHESSPOS64_DTYPE, copy=True)
    test_records = np.array(mm[test_indices], dtype=CHESSPOS64_DTYPE, copy=True)
    del mm

    def _unpack_planes(recs: np.ndarray) -> torch.Tensor:
        return unpack_chesspos64_to_planes_branchless(
            torch.from_numpy(recs["board_nibbles"].copy()),
            torch.from_numpy(recs["meta_flags"].copy()),
            torch.from_numpy(recs["ep_square"].copy()),
            torch.from_numpy(recs["rule50"].copy()),
        )

    fit_planes = _unpack_planes(fit_records)
    test_planes = _unpack_planes(test_records)
    test_targets = _unpack_targets_from_records(test_records)
    test_legal_masks = reconstruct_canonical_legal_masks(test_records)

    return {
        "shard_path": str(shard_path),
        "shard_total_records": n_total,
        "n_fit": n_fit,
        "n_test": n_test,
        "seed": seed,
        "fit_planes": fit_planes,
        "test_planes": test_planes,
        "test_best_move_idx": test_targets["target_move"],
        "test_wdl_targets": test_targets["wdl_targets"],
        "test_legal_masks": test_legal_masks,
    }


def _verify_model_identity_graft(
    model: nn.Module,
    sample_planes: torch.Tensor,
    tap_states: dict[str, np.ndarray],
    native_outputs: dict[str, torch.Tensor],
    *,
    total_loops: int | None,
    device: torch.device,
    batch_size: int,
    amp_dtype: str,
) -> dict[str, float]:
    """Check identity graft ``max_abs_diff`` on a small slice for every tap point."""
    n_check = min(4, int(sample_planes.shape[0]))
    x_sub = sample_planes[:n_check]
    native_sub = native_outputs["policy_logits"][:n_check].detach().cpu().float()
    diffs: dict[str, float] = {}
    for tap_key, states in tap_states.items():
        graft_out = forward_from_graft(
            model,
            x_sub,
            states[:n_check],
            inject_at=tap_key,
            total_loops=total_loops,
            device=device,
            batch_size=min(batch_size, n_check),
            amp_dtype=amp_dtype,
        )
        max_diff = float((graft_out["policy_logits"] - native_sub).abs().max().item())
        diffs[tap_key] = max_diff
    return diffs


def run_direction_grid(
    *,
    direction_name: str,
    donor_states_fit: dict[str, np.ndarray],
    donor_states_test: dict[str, np.ndarray],
    donor_native_outputs: dict[str, torch.Tensor],
    recipient_model: nn.Module,
    recipient_states_fit: dict[str, np.ndarray],
    recipient_states_test: dict[str, np.ndarray],
    recipient_native_outputs: dict[str, torch.Tensor],
    recipient_total_loops: int | None,
    test_planes: torch.Tensor,
    test_best_move_idx: torch.Tensor,
    test_legal_masks: np.ndarray,
    test_wdl_targets: torch.Tensor,
    include_ridge_control: bool,
    ridge_lambda: float,
    device: torch.device,
    batch_size: int,
    amp_dtype: str,
) -> dict[str, Any]:
    """Fit Plato's Key (and optional Ridge control) across all ``(donor_tap, recipient_tap)`` pairs."""
    pairs: dict[str, Any] = {}
    best_top1_key: str | None = None
    best_top1_val = -1.0
    best_cf_key: str | None = None
    best_cf_val = -1.0
    best_r2_key: str | None = None
    best_r2_val = -float("inf")

    for d_key, d_fit in donor_states_fit.items():
        d_test = donor_states_test[d_key]
        for r_key, r_fit in recipient_states_fit.items():
            r_test = recipient_states_test[r_key]
            pair_name = f"{d_key}_to_{r_key}"

            t0 = time.perf_counter()
            pk = fit_platos_key(d_fit, r_fit)
            ridge = (
                fit_ridge_map(d_fit, r_fit, ridge_lambda=ridge_lambda)
                if include_ridge_control
                else None
            )
            fit_sec = time.perf_counter() - t0

            eval_res = evaluate_transplantation(
                recipient_model,
                test_planes,
                d_test,
                r_test,
                pk,
                inject_at=r_key,
                best_move_idx=test_best_move_idx,
                donor_native_outputs=donor_native_outputs,
                recipient_native_outputs=recipient_native_outputs,
                legal_masks=test_legal_masks,
                wdl_targets=test_wdl_targets,
                ridge_control=ridge,
                total_loops=recipient_total_loops,
                device=device,
                batch_size=batch_size,
                amp_dtype=amp_dtype,
            )
            eval_res["donor_tap"] = d_key
            eval_res["recipient_tap"] = r_key
            eval_res["fit_elapsed_sec"] = round(fit_sec, 4)
            pairs[pair_name] = eval_res

            fb = eval_res["platos_key"]["full_board"]
            cf = eval_res["platos_key"]["counterfactual_swap"]
            if fb["grafted_top1_acc"] > best_top1_val:
                best_top1_val = fb["grafted_top1_acc"]
                best_top1_key = pair_name
            if fb["test_r2"] > best_r2_val:
                best_r2_val = fb["test_r2"]
                best_r2_key = pair_name
            cf_frac = cf.get("causal_transport_fraction_donor_B") if isinstance(cf, dict) else None
            if cf_frac is not None and cf_frac > best_cf_val:
                best_cf_val = cf_frac
                best_cf_key = pair_name

    return {
        "direction": direction_name,
        "num_pairs": len(pairs),
        "summary": {
            "best_pair_by_top1_acc": best_top1_key,
            "best_grafted_top1_acc": best_top1_val if best_top1_key is not None else None,
            "best_pair_by_counterfactual_transport": best_cf_key,
            "best_counterfactual_transport_donor_B": (
                best_cf_val if best_cf_key is not None else None
            ),
            "best_pair_by_test_r2": best_r2_key,
            "best_test_r2": best_r2_val if best_r2_key is not None else None,
        },
        "pairs": pairs,
    }


def _resolve_model_total_loops(
    model: nn.Module,
    taps: list[int],
    explicit_loops: int | None,
) -> int | None:
    if not is_looped_model(model):
        return None
    if explicit_loops is not None:
        return int(explicit_loops)
    return max(int(model.config.default_loops), max(taps))


def run_platos_key_experiment(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full INTERP #9-v2 Plato's Key experiment from parsed CLI arguments."""
    t_start = time.perf_counter()
    device = resolve_torch_device(args.device)
    donor_taps = parse_tap_list(args.donor_taps)
    recipient_taps = parse_tap_list(args.recipient_taps)

    donor_model = load_chess_transformer_checkpoint(
        args.donor_ckpt,
        preset=args.donor_preset,
        looped=args.donor_looped,
        loop_regime=args.donor_loop_regime,
        device=device,
    )
    recipient_model = load_chess_transformer_checkpoint(
        args.recipient_ckpt,
        preset=args.recipient_preset,
        looped=args.recipient_looped,
        loop_regime=args.recipient_loop_regime,
        device=device,
    )

    donor_loops = _resolve_model_total_loops(donor_model, donor_taps, args.donor_loops)
    recipient_loops = _resolve_model_total_loops(
        recipient_model, recipient_taps, args.recipient_loops
    )

    splits = load_val_shard_splits(
        args.val_shard,
        n_fit=args.n_fit,
        n_test=args.n_test,
        seed=args.seed,
    )
    fit_planes = splits["fit_planes"]
    test_planes = splits["test_planes"]

    donor_fit = extract_layer_states(
        donor_model,
        fit_planes,
        tap_points=donor_taps,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )
    donor_test = extract_layer_states(
        donor_model,
        test_planes,
        tap_points=donor_taps,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )
    donor_native = extract_native_outputs(
        donor_model,
        test_planes,
        num_loops=donor_loops,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )

    recip_fit = extract_layer_states(
        recipient_model,
        fit_planes,
        tap_points=recipient_taps,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )
    recip_test = extract_layer_states(
        recipient_model,
        test_planes,
        tap_points=recipient_taps,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )
    recip_native = extract_native_outputs(
        recipient_model,
        test_planes,
        num_loops=recipient_loops,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )

    identity_check: dict[str, Any] = {
        "recipient_max_abs_diff_by_tap": _verify_model_identity_graft(
            recipient_model,
            test_planes,
            recip_test,
            recip_native,
            total_loops=recipient_loops,
            device=device,
            batch_size=args.batch_size,
            amp_dtype=args.amp_dtype,
        )
    }
    if args.bidirectional:
        identity_check["donor_max_abs_diff_by_tap"] = _verify_model_identity_graft(
            donor_model,
            test_planes,
            donor_test,
            donor_native,
            total_loops=donor_loops,
            device=device,
            batch_size=args.batch_size,
            amp_dtype=args.amp_dtype,
        )

    forward_grid = run_direction_grid(
        direction_name="donor_to_recipient",
        donor_states_fit=donor_fit,
        donor_states_test=donor_test,
        donor_native_outputs=donor_native,
        recipient_model=recipient_model,
        recipient_states_fit=recip_fit,
        recipient_states_test=recip_test,
        recipient_native_outputs=recip_native,
        recipient_total_loops=recipient_loops,
        test_planes=test_planes,
        test_best_move_idx=splits["test_best_move_idx"],
        test_legal_masks=splits["test_legal_masks"],
        test_wdl_targets=splits["test_wdl_targets"],
        include_ridge_control=args.include_ridge_control,
        ridge_lambda=args.ridge_lambda,
        device=device,
        batch_size=args.batch_size,
        amp_dtype=args.amp_dtype,
    )

    report: dict[str, Any] = {
        "experiment": "interp_9_v2_platos_key",
        "device": str(device),
        "amp_dtype": args.amp_dtype,
        "include_ridge_control": bool(args.include_ridge_control),
        "ridge_lambda": float(args.ridge_lambda) if args.include_ridge_control else None,
        "bidirectional": bool(args.bidirectional),
        "donor": {
            "checkpoint": str(args.donor_ckpt),
            "preset": args.donor_preset,
            "is_looped": is_looped_model(donor_model),
            "loop_regime": getattr(donor_model.config, "loop_regime", "none"),
            "d_model": int(donor_model.config.d_model),
            "total_loops": donor_loops,
            "taps": [format_tap_key(t, looped=is_looped_model(donor_model)) for t in donor_taps],
        },
        "recipient": {
            "checkpoint": str(args.recipient_ckpt),
            "preset": args.recipient_preset,
            "is_looped": is_looped_model(recipient_model),
            "loop_regime": getattr(recipient_model.config, "loop_regime", "none"),
            "d_model": int(recipient_model.config.d_model),
            "total_loops": recipient_loops,
            "taps": [
                format_tap_key(t, looped=is_looped_model(recipient_model)) for t in recipient_taps
            ],
        },
        "dataset": {
            "val_shard": splits["shard_path"],
            "shard_total_records": splits["shard_total_records"],
            "n_fit": splits["n_fit"],
            "n_test": splits["n_test"],
            "seed": splits["seed"],
        },
        "identity_graft_verification": identity_check,
        "forward": forward_grid,
    }

    if args.bidirectional:
        report["reverse"] = run_direction_grid(
            direction_name="recipient_to_donor",
            donor_states_fit=recip_fit,
            donor_states_test=recip_test,
            donor_native_outputs=recip_native,
            recipient_model=donor_model,
            recipient_states_fit=donor_fit,
            recipient_states_test=donor_test,
            recipient_native_outputs=donor_native,
            recipient_total_loops=donor_loops,
            test_planes=test_planes,
            test_best_move_idx=splits["test_best_move_idx"],
            test_legal_masks=splits["test_legal_masks"],
            test_wdl_targets=splits["test_wdl_targets"],
            include_ridge_control=args.include_ridge_control,
            ridge_lambda=args.ridge_lambda,
            device=device,
            batch_size=args.batch_size,
            amp_dtype=args.amp_dtype,
        )

    report["total_elapsed_sec"] = round(time.perf_counter() - t_start, 4)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_sanitize_json(report), indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="INTERP #9-v2: Chess Plato's Key cross-architecture & cross-scale transplantation"
    )
    parser.add_argument("--donor-ckpt", type=str, required=True, help="Path to donor checkpoint")
    parser.add_argument("--donor-preset", type=str, required=True, help="Donor config preset name")
    parser.add_argument(
        "--donor-looped",
        action="store_true",
        help="Instantiate donor as LoopChessTransformer (auto-enabled for looped presets)",
    )
    parser.add_argument("--donor-loop-regime", type=str, default=None, help="Donor loop regime")
    parser.add_argument("--donor-loops", type=int, default=None, help="Donor total eval loops R")
    parser.add_argument(
        "--donor-taps",
        type=str,
        default="4,8,12,14,15,16",
        help="Comma-separated donor tap layers or loops (default: 4,8,12,14,15,16)",
    )

    parser.add_argument(
        "--recipient-ckpt", type=str, required=True, help="Path to recipient checkpoint"
    )
    parser.add_argument(
        "--recipient-preset", type=str, required=True, help="Recipient config preset name"
    )
    parser.add_argument(
        "--recipient-looped",
        action="store_true",
        help="Instantiate recipient as LoopChessTransformer (auto-enabled for looped presets)",
    )
    parser.add_argument(
        "--recipient-loop-regime", type=str, default=None, help="Recipient loop regime"
    )
    parser.add_argument(
        "--recipient-loops", type=int, default=None, help="Recipient total eval/graft loops R"
    )
    parser.add_argument(
        "--recipient-taps",
        type=str,
        default="1,2,4,6,8",
        help="Comma-separated recipient tap layers or loops (default: 1,2,4,6,8)",
    )

    parser.add_argument(
        "--val-shard",
        type=str,
        required=True,
        help="Path to ChessPos64 validation shard (val_shard.bin)",
    )
    parser.add_argument(
        "--n-fit", type=int, default=2000, help="Disjoint fit boards (default 2000)"
    )
    parser.add_argument(
        "--n-test", type=int, default=500, help="Disjoint test boards (default 500)"
    )
    parser.add_argument("--seed", type=int, default=42, help="Split permutation RNG seed")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda, mps)")
    parser.add_argument(
        "--amp-dtype",
        choices=("none", "fp16", "bf16"),
        default="none",
        help="Optional autocast dtype during extraction/grafting",
    )
    parser.add_argument(
        "--include-ridge-control",
        action="store_true",
        help="Also evaluate unconstrained closed-form Ridge regression baseline control",
    )
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=1e-2,
        help="L2 penalty for Ridge control (default: 1e-2)",
    )
    parser.add_argument(
        "--bidirectional",
        action="store_true",
        help="Run both Donor -> Recipient and Recipient -> Donor directions",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for JSON evaluation report",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = run_platos_key_experiment(args)
    fwd_sum = report["forward"]["summary"]
    print(
        f"[Plato's Key] Done in {report['total_elapsed_sec']}s | "
        f"forward best top1={fwd_sum['best_grafted_top1_acc']} "
        f"({fwd_sum['best_pair_by_top1_acc']}) | saved -> {args.output}"
    )


if __name__ == "__main__":
    main()
