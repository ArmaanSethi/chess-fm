"""Export real-weight LoopChess trajectories to `web/data/loopchess_demos.json`.

Loads a genuine trained `.safetensors` LoopChess checkpoint (default:
`checkpoints/prod_loop_50m/loop_50m.safetensors`, `loop_50m`, `ouro_halt`),
runs `forward_trajectory(..., num_loops=16, compute_all_loop_outputs=True)` on
6 curated chess positions covering quiet openings, genuine multi-loop tactical
reversals, forced mate-in-2, Black-to-move canonical unflip (`sq ^ 56`), and
king-and-pawn endgames, and serializes a compact JSON (~60-85 KB, zero weights)
consumed by `web/loopchess.html` for instant offline exploration.

Usage:
    venv/bin/python scripts/export_loopchess_demos.py \\
        --checkpoint checkpoints/prod_loop_50m/loop_50m.safetensors \\
        --output web/data/loopchess_demos.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chess
import torch
from safetensors.torch import load_file

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci, vocab_sha256
from chessfm.interp.loop_dynamics import compute_step_deltas

SCHEMA_VERSION = "1.0"

CURATED_POSITIONS: tuple[dict[str, str], ...] = (
    {
        "id": "opera_mate_in_2",
        "title": "Morphy's Opera Game (Mate in 2)",
        "category": "Mate in 2",
        "fen": "4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 1 16",
        "description": (
            "White to move: Paul Morphy's classic queen sacrifice Qb8+!! forcing Nxb8 Rd8#. "
            "Compare quiet early-loop moves against deeper latent loops discovering Qb8+."
        ),
    },
    {
        "id": "fried_liver_reversal",
        "title": "Fried Liver Tactical Reversal",
        "category": "Tactical Reversal",
        "fen": "r1bqkb1r/ppp2ppp/2n5/3np1N1/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 6",
        "description": (
            "White to move: Two Knights Defense sharp sacrifice position. "
            "Compare Loop 1's immediate capture against deeper latent loops discovering Nxf7!!."
        ),
    },
    {
        "id": "legals_knight_strike",
        "title": "Double-Knight Pin & Check",
        "category": "Pin / Fork",
        "fen": "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 10",
        "description": (
            "White to move: Both knights converge on Black's uncastled king. "
            "Inspect how latent focus concentrates on f6, e7, and the e8 king."
        ),
    },
    {
        "id": "black_counter_qxg5",
        "title": "Black Counterattack (sq^56 Unflip)",
        "category": "Black to Move",
        "fen": "r2qk2r/ppp2ppp/2n5/3np1B1/2B5/2N2Q2/PPP2PPP/R3K2R b KQkq - 1 9",
        "description": (
            "Black to move: Exercises vertical board canonicalization (sq ^ 56 unflip) and "
            "White-POV WDL swap as Black rejects Nxc3 at R=1 in favor of Qxg5!."
        ),
    },
    {
        "id": "italian_quiet_opening",
        "title": "Italian Game (Quiet Opening)",
        "category": "Quiet Opening",
        "fen": "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
        "description": (
            "White to move: Classical Giuoco Pianissimo. Compare steady positional "
            "convergence and smoother halting against sharp tactical lines."
        ),
    },
    {
        "id": "endgame_tempo_check",
        "title": "King & Pawn Endgame Tempo",
        "category": "Endgame",
        "fen": "8/2p5/8/1P3k2/8/5K2/6P1/8 w - - 0 45",
        "description": (
            "White to move: Pawn endgame calculation testing MLH (moves-left) estimation "
            "and multi-loop refinement from Ke3 to the tempo-gaining check g4+."
        ),
    },
)


def _round_list(values: list[float], digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def _decode_top_legal_moves(
    board: chess.Board,
    policy_logits: torch.Tensor,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact legal-move masked softmax and return `(top_moves, policy_entropy)`."""
    is_black = board.turn == chess.BLACK
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return [], 0.0

    indices = []
    for mv in legal_moves:
        uci = mv.uci()
        canon_uci = flip_move_uci(uci) if is_black else uci
        indices.append(MOVE_TO_IDX[canon_uci])

    logits_sel = policy_logits[indices].float()
    probs = torch.softmax(logits_sel, dim=-1)
    entropy = float(-(probs * probs.clamp(min=1e-12).log()).sum().item())

    scored = []
    for mv, prob_val, logit_val in zip(
        legal_moves, probs.tolist(), logits_sel.tolist(), strict=True
    ):
        scored.append(
            {
                "uci": mv.uci(),
                "san": board.san(mv),
                "prob": round(float(prob_val), 5),
                "logit": round(float(logit_val), 4),
            }
        )
    scored.sort(key=lambda item: (-item["prob"], item["uci"]))
    return scored[:top_k], round(entropy, 5)


def _decode_wdl(
    wdl_logits: torch.Tensor, is_black: bool
) -> tuple[dict[str, float], dict[str, float]]:
    """Decode `[W, D, L]` STM logits into both STM and White-POV dicts."""
    probs = torch.softmax(wdl_logits.float(), dim=-1).tolist()
    stm_w, stm_d, stm_l = float(probs[0]), float(probs[1]), float(probs[2])
    stm = {
        "win": round(stm_w, 5),
        "draw": round(stm_d, 5),
        "loss": round(stm_l, 5),
        "expectedScore": round(stm_w + 0.5 * stm_d, 5),
    }
    white_w = stm_l if is_black else stm_w
    white_l = stm_w if is_black else stm_l
    white = {
        "win": round(white_w, 5),
        "draw": round(stm_d, 5),
        "loss": round(white_l, 5),
        "expectedScore": round(white_w + 0.5 * stm_d, 5),
    }
    return stm, white


def _unflip_squares_to_board(canon_64: list[float], is_black: bool, digits: int = 2) -> list[float]:
    """Map canonical 64-square values back to real board coordinates (`sq_board = sq ^ 56`)."""
    if not is_black:
        return _round_list(canon_64, digits)
    board_vals = [0.0] * 64
    for sq_canon, val in enumerate(canon_64):
        board_vals[sq_canon ^ 56] = round(float(val), digits)
    return board_vals


def _compute_position_trajectory(
    model: LoopChessTransformer,
    spec: dict[str, str],
    *,
    num_loops: int = 16,
    top_k: int = 5,
    square_digits: int = 1,
) -> dict[str, Any]:
    """Run real PyTorch `forward_trajectory` on one curated position."""
    fen = spec["fen"]
    board = chess.Board(fen)
    if board.is_game_over():
        raise ValueError(f"Position {spec['id']!r} is already game over: {fen}")
    is_black = board.turn == chess.BLACK

    x = torch.from_numpy(encode_fen_mode0(fen, flip_if_black=True)).unsqueeze(0)
    with torch.no_grad():
        _, traj = model.forward_trajectory(
            x,
            num_loops=num_loops,
            compute_all_loop_outputs=True,
        )
        step_deltas = compute_step_deltas(traj["states"])
        per_sq_deltas = step_deltas["per_square_deltas"][0]  # (R, 64) canonical
        global_deltas = step_deltas["global_deltas"][0].tolist()
        relative_deltas = step_deltas["relative_deltas"][0].tolist()

        # Extract per-step hazards directly from LearnedHaltingGate
        hazards: list[float] = []
        if model.halting_gate is not None:
            for state in traj["states"][1:]:
                h_step, _ = model.halting_gate(state)
                hazards.append(float(h_step.reshape(-1)[0].item()))
            halt_probs = traj["halt_probs"][0].float().tolist()
            survival_probs = traj["survival_probs"][0].float().tolist()
            halting_source = "ouro_halt_gate"
        else:
            hazards = [0.0] * num_loops
            halt_probs = [0.0] * (num_loops - 1) + [1.0]
            survival_probs = [1.0] * (num_loops - 1) + [0.0]
            halting_source = "none"

    halt_sum = sum(halt_probs)
    if abs(halt_sum - 1.0) > 1e-4:
        raise RuntimeError(f"Halting distribution sum mismatch ({halt_sum}) on {spec['id']}")
    expected_depth = sum((r + 1) * p for r, p in enumerate(halt_probs))

    running_cum_board = [0.0] * 64
    loops: list[dict[str, Any]] = []
    for r_idx in range(num_loops):
        out_r = traj["loop_outputs"][r_idx]
        top_moves, policy_entropy = _decode_top_legal_moves(
            board, out_r["policy_logits"][0], top_k=top_k
        )
        wdl_stm, wdl_white = _decode_wdl(out_r["wdl_logits"][0], is_black=is_black)
        mlh_raw = float(out_r["mlh"][0].reshape(-1)[0].item())
        mlh_plies = round(max(0.0, math.expm1(mlh_raw)), 2)

        sq_delta_board = _unflip_squares_to_board(
            per_sq_deltas[r_idx].tolist(), is_black=is_black, digits=square_digits
        )
        for sq_b in range(64):
            running_cum_board[sq_b] = round(
                running_cum_board[sq_b] + sq_delta_board[sq_b], square_digits
            )

        loops.append(
            {
                "r": r_idx + 1,
                "topMoves": top_moves,
                "policyEntropy": policy_entropy,
                "wdlStm": wdl_stm,
                "wdlWhite": wdl_white,
                "mlhPlies": mlh_plies,
                "haltHazard": round(hazards[r_idx], 6),
                "haltProb": round(halt_probs[r_idx], 6),
                "survivalProb": round(survival_probs[r_idx], 6),
                "globalDelta": round(float(global_deltas[r_idx]), 4),
                "relativeDelta": round(float(relative_deltas[r_idx]), 5),
                "squareDeltas": sq_delta_board,
                "cumSquareDeltas": list(running_cum_board),
            }
        )

    reversals = []
    for i in range(1, len(loops)):
        prev_uci = loops[i - 1]["topMoves"][0]["uci"]
        curr_uci = loops[i]["topMoves"][0]["uci"]
        if prev_uci != curr_uci:
            reversals.append(
                {
                    "fromLoop": loops[i - 1]["r"],
                    "toLoop": loops[i]["r"],
                    "fromUci": prev_uci,
                    "fromSan": loops[i - 1]["topMoves"][0]["san"],
                    "toUci": curr_uci,
                    "toSan": loops[i]["topMoves"][0]["san"],
                }
            )

    final_uci = loops[-1]["topMoves"][0]["uci"]
    first_commit_loop = loops[-1]["r"]
    for i in range(len(loops) - 1, -1, -1):
        if loops[i]["topMoves"][0]["uci"] == final_uci:
            first_commit_loop = loops[i]["r"]
        else:
            break

    return {
        "id": spec["id"],
        "title": spec["title"],
        "category": spec["category"],
        "description": spec["description"],
        "fen": fen,
        "sideToMove": "b" if is_black else "w",
        "numLoops": num_loops,
        "haltingSource": halting_source,
        "expectedDepth": round(expected_depth, 4),
        "argmaxChanged": len(reversals) > 0,
        "firstCommitLoop": first_commit_loop,
        "reversals": reversals,
        "loops": loops,
    }


def _load_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _default_model_name(preset: str) -> str:
    if preset == "loop_1m":
        return "LoopChess-1M"
    if preset == "loop_50m":
        return "LoopChess-50M"
    return preset


def export_demos(
    checkpoint_path: Path,
    *,
    preset: str = "loop_50m",
    model_name: str | None = None,
    num_loops: int = 16,
    top_k: int = 5,
    square_digits: int = 1,
    report_path: Path | None = None,
    bt_summary_path: Path | None = None,
    interp_summary_path: Path | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load real PyTorch weights and build a single-model `loopchess_demos.json` payload."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    cfg = get_config(preset)
    model = LoopChessTransformer(cfg)
    state_dict = load_file(str(checkpoint_path))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())

    report = _load_optional_json(report_path)
    bt_summary = _load_optional_json(bt_summary_path)
    interp_summary = _load_optional_json(interp_summary_path)

    model_meta: dict[str, Any] = {
        "name": model_name or _default_model_name(preset),
        "preset": preset,
        "checkpoint": str(checkpoint_path),
        "loop_regime": cfg.loop_regime,
        "bias_type": cfg.bias_type,
        "d_model": cfg.d_model,
        "n_prelude": cfg.n_prelude,
        "n_core": cfg.n_core,
        "n_coda": cfg.n_coda,
        "default_loops": cfg.default_loops,
        "max_loops": cfg.max_loops,
        "param_count": param_count,
        "vocab_sha256": vocab_sha256(),
    }
    if report:
        model_meta["val_top1_pct"] = round(float(report.get("final_val_top1", 0.0)) * 100.0, 2)
        model_meta["positions_seen"] = int(report.get("positions_seen", 0))

    bt_entry: dict[str, Any] | None = None
    if bt_summary:
        if preset == "loop_50m" and "four_anchor_80g" in bt_summary:
            bt_entry = bt_summary.get("four_anchor_80g", {}).get("loop_chess_50m_r8")
        elif "nodes1_r8_bt" in bt_summary:
            bt_entry = bt_summary.get("nodes1_r8_bt")
    if bt_entry and bt_entry.get("elo") is not None:
        model_meta["zero_search_bt_elo"] = round(float(bt_entry["elo"]), 2)
        model_meta["zero_search_bt_ci"] = [
            round(float(bt_entry["ci_low"]), 2),
            round(float(bt_entry["ci_high"]), 2),
        ]
    if bt_summary and bt_summary.get("mcts16_r8_bt"):
        m16 = bt_summary["mcts16_r8_bt"]
        model_meta["mcts16_bt_elo"] = round(float(m16["elo"]), 2)
        model_meta["mcts16_bt_ci"] = [
            round(float(m16["ci_low"]), 2),
            round(float(m16["ci_high"]), 2),
        ]

    if interp_summary and interp_summary.get("interp_summary"):
        isum = interp_summary["interp_summary"]
        if isum.get("primary_alignment_pooled_auroc") is not None:
            model_meta["pv_square_pooled_auroc"] = round(
                float(isum["primary_alignment_pooled_auroc"]), 4
            )
        if isum.get("mean_r_complete") is not None:
            model_meta["mean_r_complete"] = round(float(isum["mean_r_complete"]), 4)

    if extra_meta:
        model_meta.update(extra_meta)

    positions = [
        _compute_position_trajectory(
            model,
            spec,
            num_loops=num_loops,
            top_k=top_k,
            square_digits=square_digits,
        )
        for spec in CURATED_POSITIONS
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "real_pytorch_weights",
        "model": model_meta,
        "num_loops": num_loops,
        "positions": positions,
    }


def _re_round_positions(
    positions: list[dict[str, Any]], square_digits: int
) -> list[dict[str, Any]]:
    """Normalize curated descriptions and square delta precision on precomputed trajectories."""
    desc_by_id = {spec["id"]: spec["description"] for spec in CURATED_POSITIONS}
    out: list[dict[str, Any]] = []
    for pos in positions:
        pos_copy = dict(pos)
        if pos_copy.get("id") in desc_by_id:
            pos_copy["description"] = desc_by_id[pos_copy["id"]]
        loops_out = []
        for lp in pos_copy["loops"]:
            lp_copy = dict(lp)
            lp_copy["squareDeltas"] = _round_list(lp["squareDeltas"], square_digits)
            lp_copy["cumSquareDeltas"] = _round_list(lp["cumSquareDeltas"], square_digits)
            loops_out.append(lp_copy)
        pos_copy["loops"] = loops_out
        out.append(pos_copy)
    return out


def export_multi_model_demos(
    *,
    base_50m_ckpt: Path = Path("checkpoints/prod_loop_50m/loop_50m.safetensors"),
    pln_50m_ckpt: Path = Path("checkpoints/prod_loop_50m_pln/loop_50m_pln.safetensors"),
    loop_1m_ckpt: Path = Path("checkpoints/prod_loop_1m/loop_1m.safetensors"),
    base_50m_report: Path | None = Path("checkpoints/prod_loop_50m/report.json"),
    base_50m_bt: Path | None = Path("results/stage_d/benchmarks/stage_d_bt_summary.json"),
    base_50m_interp: Path | None = Path(
        "results/stage_d/interp/prod_loop_50m/stage_d_summary.json"
    ),
    pln_50m_prebuilt: Path | None = Path(
        "results/phase2_pln_r8/demos/loopchess_50m_pln_demos.json"
    ),
    loop_1m_eval: Path | None = Path("results/phase2_loop1m/eval/loop1m_eval_summary.json"),
    loop_1m_bt: Path | None = Path("results/phase2_loop1m/sf_cpu/loop1m_sf_bt_summary.json"),
    num_loops: int = 16,
    top_k: int = 5,
    square_digits: int = 1,
) -> dict[str, Any]:
    """Assemble backward-compatible multi-model real-weight demos (50M, 50M-PLN, 1M)."""
    # 1. Primary model: LoopChess-50M (Base R_train=8)
    base_payload = export_demos(
        checkpoint_path=base_50m_ckpt,
        preset="loop_50m",
        model_name="LoopChess-50M",
        num_loops=num_loops,
        top_k=top_k,
        square_digits=square_digits,
        report_path=base_50m_report,
        bt_summary_path=base_50m_bt,
        interp_summary_path=base_50m_interp,
        extra_meta={"horizon_sampling": "fixed", "mean_train_loops": 8.0},
    )

    # 2. LoopChess-50M-PLN (Randomized Horizon R in [4..16])
    pln_prebuilt = _load_optional_json(pln_50m_prebuilt)
    if (
        pln_prebuilt is not None
        and int(pln_prebuilt.get("num_loops", -1)) == num_loops
        and isinstance(pln_prebuilt.get("positions"), list)
        and len(pln_prebuilt["positions"]) == len(CURATED_POSITIONS)
    ):
        pln_model_meta = dict(pln_prebuilt["model"])
        pln_model_meta["name"] = "LoopChess-50M-PLN"
        pln_model_meta["preset"] = "loop_50m"
        pln_model_meta["checkpoint"] = str(pln_50m_ckpt)
        pln_model_meta["vocab_sha256"] = vocab_sha256()
        pln_positions = _re_round_positions(pln_prebuilt["positions"], square_digits)
    else:
        pln_payload = export_demos(
            checkpoint_path=pln_50m_ckpt,
            preset="loop_50m",
            model_name="LoopChess-50M-PLN",
            num_loops=num_loops,
            top_k=top_k,
            square_digits=square_digits,
            extra_meta={
                "horizon_sampling": "pln",
                "recommended_tactical_loops": 12,
                "deepmind_10k_r12_pct": 74.69,
            },
        )
        pln_model_meta = pln_payload["model"]
        pln_positions = pln_payload["positions"]

    # 3. LoopChess-1M (928,291 params, 25.40M clean positions, 0% puzzle overlap)
    eval_1m = _load_optional_json(loop_1m_eval)
    extra_1m: dict[str, Any] = {
        "horizon_sampling": "fixed",
        "mean_train_loops": 8.0,
        "positions_seen": 25395200,
    }
    if eval_1m:
        val_100k = eval_1m.get("val_100k_r8") or {}
        if val_100k.get("top1_acc") is not None:
            extra_1m["val_top1_pct"] = round(float(val_100k["top1_acc"]) * 100.0, 2)
        puzzles = eval_1m.get("puzzles_accuracy_by_loop") or {}
        if puzzles.get("8") is not None:
            extra_1m["deepmind_10k_r8_pct"] = round(float(puzzles["8"]) * 100.0, 2)
        interp16 = eval_1m.get("interp_r16_highlights") or {}
        if interp16.get("pv_macro_auroc") is not None:
            extra_1m["pv_square_macro_auroc"] = round(float(interp16["pv_macro_auroc"]), 4)
        if interp16.get("pv_pooled_auroc") is not None:
            extra_1m["pv_square_pooled_auroc"] = round(float(interp16["pv_pooled_auroc"]), 4)
        if interp16.get("mean_r_complete") is not None:
            extra_1m["mean_r_complete"] = round(float(interp16["mean_r_complete"]), 4)

    loop_1m_payload = export_demos(
        checkpoint_path=loop_1m_ckpt,
        preset="loop_1m",
        model_name="LoopChess-1M",
        num_loops=num_loops,
        top_k=top_k,
        square_digits=square_digits,
        bt_summary_path=loop_1m_bt,
        extra_meta=extra_1m,
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "real_pytorch_weights",
        "model": base_payload["model"],
        "num_loops": num_loops,
        "positions": base_payload["positions"],
        "models": {
            "loop_50m": {
                "model": base_payload["model"],
                "positions": base_payload["positions"],
            },
            "loop_50m_pln": {
                "model": pln_model_meta,
                "positions": pln_positions,
            },
            "loop_1m": {
                "model": loop_1m_payload["model"],
                "positions": loop_1m_payload["positions"],
            },
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export genuine LoopChess R=1..16 trajectories to web/data/loopchess_demos.json."
    )
    parser.add_argument(
        "--multi-model",
        action="store_true",
        help="Export all three real-weight models (LoopChess-50M, LoopChess-50M-PLN, LoopChess-1M).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/prod_loop_50m/loop_50m.safetensors"),
        help="Path to trained LoopChess .safetensors checkpoint (single-model mode).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="loop_50m",
        help="Model config preset name (default: loop_50m).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional display name override for single-model export.",
    )
    parser.add_argument(
        "--num-loops",
        type=int,
        default=16,
        help="Number of recurrent loops R to trace per demo position (default: 16).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top legal moves to export per loop (default: 5).",
    )
    parser.add_argument(
        "--square-digits",
        type=int,
        default=1,
        help="Decimal precision for 64-square delta heatmaps (default: 1).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("checkpoints/prod_loop_50m/report.json"),
        help="Optional training report.json for verified model metadata.",
    )
    parser.add_argument(
        "--bt-summary",
        type=Path,
        default=Path("results/stage_d/benchmarks/stage_d_bt_summary.json"),
        help="Optional Bradley-Terry Elo summary JSON.",
    )
    parser.add_argument(
        "--interp-summary",
        type=Path,
        default=Path("results/stage_d/interp/prod_loop_50m/stage_d_summary.json"),
        help="Optional mechanistic interpretability summary JSON.",
    )
    parser.add_argument(
        "--loop1m-bt-summary",
        type=Path,
        default=Path("results/phase2_loop1m/sf_cpu/loop1m_sf_bt_summary.json"),
        help="LoopChess-1M Stockfish Bradley-Terry Elo summary JSON (multi-model mode).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("web/data/loopchess_demos.json"),
        help="Output path for generated demo JSON.",
    )
    return parser.parse_args(argv)


def _print_positions_summary(label: str, positions: list[dict[str, Any]]) -> None:
    print(f"Model: {label} ({len(positions)} positions)")
    for pos in positions:
        r1 = pos["loops"][0]["topMoves"][0]["san"]
        r8 = pos["loops"][min(7, len(pos["loops"]) - 1)]["topMoves"][0]["san"]
        r_end = pos["loops"][-1]["topMoves"][0]["san"]
        print(
            f"  - {pos['id']:22s} ({pos['sideToMove']}) E[R]={pos['expectedDepth']:.2f} "
            f"R1={r1:6s} R8={r8:6s} R{pos['numLoops']}={r_end:6s} "
            f"reversals={len(pos['reversals'])}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(1)
    if args.multi_model:
        payload = export_multi_model_demos(
            num_loops=args.num_loops,
            top_k=args.top_k,
            square_digits=args.square_digits,
            loop_1m_bt=args.loop1m_bt_summary,
        )
    else:
        payload = export_demos(
            checkpoint_path=args.checkpoint,
            preset=args.preset,
            model_name=args.model_name,
            num_loops=args.num_loops,
            top_k=args.top_k,
            square_digits=args.square_digits,
            report_path=args.report,
            bt_summary_path=args.bt_summary,
            interp_summary_path=args.interp_summary,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, separators=(",", ":"))
    args.output.write_text(serialized + "\n", encoding="utf-8")
    size_kb = len(serialized.encode("utf-8")) / 1024.0
    if "models" in payload:
        print(
            f"Exported {len(payload['models'])} real-weight models "
            f"(R=1..{payload['num_loops']}) to {args.output} ({size_kb:.1f} KB)"
        )
        for key, entry in payload["models"].items():
            _print_positions_summary(f"{key} ({entry['model']['name']})", entry["positions"])
    else:
        print(
            f"Exported {len(payload['positions'])} real-weight positions "
            f"(R=1..{payload['num_loops']}) to {args.output} ({size_kb:.1f} KB)"
        )
        _print_positions_summary(payload["model"]["name"], payload["positions"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
