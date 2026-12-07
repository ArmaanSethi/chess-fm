"""UCI protocol engine handler and CoachOrchestrator analyzer adapter.

Provides:
- :class:`UCIEngine` with deterministic :meth:`handle_command` and
  :meth:`run_stdio_loop` implementing standard UCI options and commands.
- :func:`make_coach_analyzer_fn` adapting :class:`UCIEngine` or
  :class:`BatchedMCTSEngine` to ``CoachOrchestrator.analyzer_fn(fen, depth)``.
- :func:`main` console entry point (``chessfm-uci``).
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

import chess
import torch
import torch.nn as nn

from chessfm.coach.classifier import win_prob_from_cp
from chessfm.engine.mcts import (
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
    UniformHeuristicBackend,
)
from chessfm.engine.syzygy import SyzygyProber
from chessfm.engine.tt import TranspositionTable

logger = logging.getLogger(__name__)


def _sanitize_wdl_per_mille(wdl: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert ``(W, D, L)`` probabilities to safe per-mille integers summing to 1000.

    Falls back to uniform neutral ``(333, 334, 333)`` if any entry is non-finite or
    if all clamped entries sum to zero, preventing ``ValueError`` in the UCI loop.
    """
    w, d, l_prob = wdl
    if not (math.isfinite(w) and math.isfinite(d) and math.isfinite(l_prob)):
        logger.warning("Non-finite WDL %r from MCTS search; falling back to neutral WDL.", wdl)
        return (333, 334, 333)

    w_c = max(0.0, float(w))
    d_c = max(0.0, float(d))
    l_c = max(0.0, float(l_prob))
    total = w_c + d_c + l_c
    if total <= 0.0:
        return (333, 334, 333)

    inv = 1.0 / total
    w_pm = min(1000, max(0, int(round(w_c * inv * 1000.0))))
    d_pm = min(1000 - w_pm, max(0, int(round(d_c * inv * 1000.0))))
    l_pm = max(0, 1000 - w_pm - d_pm)
    return (w_pm, d_pm, l_pm)


def _sanitize_finite_int(
    value: float,
    *,
    default: int = 0,
    min_val: int | None = None,
    max_val: int | None = None,
    field_name: str = "value",
) -> int:
    """Round a float to ``int``, returning ``default`` if non-finite."""
    if not math.isfinite(value):
        logger.warning("Non-finite %s %r from MCTS search; using %d.", field_name, value, default)
        return default
    rounded = int(round(value))
    if min_val is not None:
        rounded = max(min_val, rounded)
    if max_val is not None:
        rounded = min(max_val, rounded)
    return rounded


class UCIEngine:
    """UCI protocol frontend for :class:`BatchedMCTSEngine`."""

    ENGINE_NAME: str = "ChessFM v2 Engine"
    ENGINE_AUTHOR: str = "ChessFM Team"

    def __init__(
        self,
        mcts: BatchedMCTSEngine | None = None,
        *,
        backend: BatchInferenceBackend | None = None,
        config: MCTSConfig | None = None,
    ) -> None:
        if mcts is not None:
            self.mcts = mcts
        else:
            self.mcts = BatchedMCTSEngine(
                backend=backend if backend is not None else UniformHeuristicBackend(),
                config=config if config is not None else MCTSConfig(),
            )

        self.board: chess.Board = chess.Board()
        self.move_history: list[chess.Move] = []
        self.path_hashes: list[int] = []
        self.stopped: bool = False
        self.quit_requested: bool = False

        self.options: dict[str, Any] = {
            "Hash": 64,
            "Threads": 1,
            "SyzygyPath": "",
            "BatchSize": self.mcts.config.batch_size,
            "Nodes": self.mcts.config.nodes,
            "Contempt": self.mcts.config.contempt,
            "SearchMode": self.mcts.config.search_mode,
            "Loops": getattr(self.mcts.backend, "num_loops", 8) or 8,
        }

    def _option_declarations(self) -> list[str]:
        return [
            f"option name Hash type spin default {self.options['Hash']} min 1 max 16384",
            f"option name Threads type spin default {self.options['Threads']} min 1 max 128",
            "option name SyzygyPath type string default <empty>",
            f"option name BatchSize type spin default {self.options['BatchSize']} min 1 max 256",
            f"option name Nodes type spin default {self.options['Nodes']} min 1 max 1000000",
            "option name Contempt type spin default 0 min -100 max 100",
            f"option name SearchMode type combo default {self.options['SearchMode']} var auto var gumbel var puct",
            f"option name Loops type spin default {self.options['Loops']} min 1 max 64",
        ]

    def _handle_setoption(self, tokens: list[str]) -> None:
        # Format: setoption name <Name...> [value <Value...>]
        lower = [t.lower() for t in tokens]
        if "name" not in lower:
            return
        name_idx = lower.index("name") + 1
        if "value" in lower[name_idx:]:
            val_idx = lower.index("value", name_idx)
            opt_name = " ".join(tokens[name_idx:val_idx]).strip()
            opt_val = " ".join(tokens[val_idx + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[name_idx:]).strip()
            opt_val = ""

        key = opt_name.lower()
        if key == "hash":
            hash_mb = max(1, int(opt_val))
            self.options["Hash"] = hash_mb
            self.mcts.tt = TranspositionTable.from_hash_mb(hash_mb)
        elif key == "threads":
            self.options["Threads"] = max(1, int(opt_val))
        elif key == "syzygypath":
            cleaned = "" if opt_val in ("", "<empty>") else opt_val
            self.options["SyzygyPath"] = cleaned
            self.mcts.syzygy.close()
            self.mcts.syzygy = SyzygyProber(cleaned or None)
        elif key == "batchsize":
            bs = max(1, int(opt_val))
            self.options["BatchSize"] = bs
            self.mcts.config.batch_size = bs
        elif key == "nodes":
            nodes = max(1, int(opt_val))
            self.options["Nodes"] = nodes
            self.mcts.config.nodes = nodes
        elif key == "contempt":
            # Accept either [-100, 100] centipawn-style spin or [-1.0, 1.0] float
            raw = float(opt_val)
            contempt = raw / 100.0 if abs(raw) > 1.0 else raw
            contempt = max(-1.0, min(1.0, contempt))
            self.options["Contempt"] = contempt
            self.mcts.config.contempt = contempt
        elif key == "searchmode":
            mode = opt_val.lower()
            if mode in ("auto", "gumbel", "puct"):
                self.options["SearchMode"] = mode
                self.mcts.config.search_mode = mode  # type: ignore[assignment]
        elif key == "loops":
            loops = max(1, min(64, int(opt_val)))
            self.options["Loops"] = loops
            if isinstance(self.mcts.backend, PyTorchInferenceBackend):
                self.mcts.backend.num_loops = loops

    def _handle_position(self, tokens: list[str]) -> None:
        if len(tokens) < 2:
            return
        idx = 1
        if tokens[idx] == "startpos":
            board = chess.Board()
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_parts: list[str] = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            board = chess.Board(" ".join(fen_parts))
        else:
            return

        history: list[chess.Move] = []
        path_hashes: list[int] = []
        if idx < len(tokens) and tokens[idx] == "moves":
            for move_uci in tokens[idx + 1 :]:
                move = chess.Move.from_uci(move_uci)
                if move in board.legal_moves:
                    path_hashes.append(TranspositionTable.board_hash(board))
                    board.push(move)
                    history.append(move)
                else:
                    break

        self.board = board
        self.move_history = history
        self.path_hashes = path_hashes

    def _resolve_go_nodes(self, tokens: list[str]) -> int:
        params: dict[str, int] = {}
        i = 1
        while i < len(tokens):
            key = tokens[i].lower()
            if key in {"nodes", "movetime", "wtime", "btime", "winc", "binc", "movestogo", "depth"}:
                if i + 1 < len(tokens):
                    try:
                        params[key] = int(tokens[i + 1])
                    except ValueError:
                        pass
                    i += 2
                    continue
            i += 1

        if "nodes" in params:
            return max(1, params["nodes"])

        default_nodes = int(self.options["Nodes"])
        if "depth" in params:
            return max(1, min(4096, params["depth"] * 16))

        if "movetime" in params:
            # Conservative CPU-safe node scaling from movetime (ms)
            return max(1, min(4096, max(default_nodes, params["movetime"] // 5)))

        clock_key = "wtime" if self.board.turn == chess.WHITE else "btime"
        inc_key = "winc" if self.board.turn == chess.WHITE else "binc"
        if clock_key in params:
            rem_ms = max(10, params[clock_key])
            inc_ms = max(0, params.get(inc_key, 0))
            mtg = max(1, params.get("movestogo", 30))
            alloc_ms = (rem_ms // mtg) + (inc_ms // 2)
            return max(1, min(4096, max(default_nodes, alloc_ms // 10)))

        return max(1, default_nodes)

    def _handle_go(self, tokens: list[str]) -> list[str]:
        self.stopped = False
        if self.board.is_game_over() or not any(self.board.legal_moves):
            return ["bestmove 0000"]

        budget = self._resolve_go_nodes(tokens)
        result = self.mcts.search(
            self.board,
            nodes=budget,
            path_hashes=self.path_hashes,
        )

        w_pm, d_pm, l_pm = _sanitize_wdl_per_mille(result.wdl)
        pv_str = " ".join(m.uci() for m in result.pv)
        depth = max(1, len(result.pv))
        score_cp_int = _sanitize_finite_int(
            result.score_cp,
            default=0,
            min_val=-10_000,
            max_val=10_000,
            field_name="score_cp",
        )
        nps_int = _sanitize_finite_int(
            result.nps,
            default=0,
            min_val=0,
            field_name="nps",
        )

        info_line = (
            f"info depth {depth} seldepth {depth} nodes {result.nodes} "
            f"nps {nps_int} score cp {score_cp_int} "
            f"wdl {w_pm} {d_pm} {l_pm} pv {pv_str}"
        )
        return [info_line, f"bestmove {result.best_move.uci()}"]

    def handle_command(self, line: str) -> list[str]:
        """Process a single UCI command line and return emitted response lines."""
        stripped = line.strip()
        if not stripped:
            return []
        tokens = stripped.split()
        cmd = tokens[0].lower()

        if cmd == "uci":
            return [
                f"id name {self.ENGINE_NAME}",
                f"id author {self.ENGINE_AUTHOR}",
                *self._option_declarations(),
                "uciok",
            ]
        if cmd == "isready":
            return ["readyok"]
        if cmd == "setoption":
            self._handle_setoption(tokens)
            return []
        if cmd == "ucinewgame":
            self.mcts.tt.clear()
            self.board = chess.Board()
            self.move_history = []
            self.path_hashes = []
            return []
        if cmd == "position":
            self._handle_position(tokens)
            return []
        if cmd == "go":
            return self._handle_go(tokens)
        if cmd == "stop":
            self.stopped = True
            return []
        if cmd == "quit":
            self.quit_requested = True
            return []
        return []

    def run_stdio_loop(
        self,
        inp: TextIO | None = None,
        out: TextIO | None = None,
    ) -> None:
        """Run the interactive UCI stdin/stdout loop until ``quit`` or EOF."""
        stream_in = inp if inp is not None else sys.stdin
        stream_out = out if out is not None else sys.stdout
        for raw_line in stream_in:
            responses = self.handle_command(raw_line)
            for resp in responses:
                stream_out.write(resp + "\n")
            if responses:
                stream_out.flush()
            if self.quit_requested:
                break

    def analyse(
        self,
        board: chess.Board,
        *,
        nodes: int | None = None,
        multipv: int = 3,
    ) -> list[dict[str, Any]]:
        """Analyse ``board`` and return top ``multipv`` candidate move summaries."""
        if board.is_game_over() or not any(board.legal_moves):
            return []
        res = self.mcts.search(board, nodes=nodes or int(self.options["Nodes"]))
        return res.top_moves[: max(1, int(multipv))]


def make_coach_analyzer_fn(
    engine_or_mcts: UCIEngine | BatchedMCTSEngine,
    *,
    default_nodes: int = 64,
    source: str = "chessfm_engine",
) -> Callable[[str, int], dict[str, Any]]:
    """Wrap a :class:`UCIEngine` or :class:`BatchedMCTSEngine` as ``CoachOrchestrator.analyzer_fn``.

    Returns a callable ``(fen: str, depth: int) -> dict[str, Any]`` matching the
    exact grounding schema expected by ``CoachOrchestrator.analyze_position``:
    ``source``, ``best_move``, ``best_san``, ``eval_cp`` (mover perspective),
    ``win_prob`` (``0.0..100.0``), ``pv``, and ``top_moves``.
    """
    mcts = engine_or_mcts.mcts if isinstance(engine_or_mcts, UCIEngine) else engine_or_mcts

    def _analyzer(fen: str, depth: int = 12) -> dict[str, Any]:
        board = chess.Board(fen)
        if board.is_game_over() or not any(board.legal_moves):
            if board.is_checkmate():
                eval_cp = -10_000.0
                win_prob = 0.0
            else:
                eval_cp = 0.0
                win_prob = 50.0
            return {
                "source": source,
                "best_move": None,
                "best_san": None,
                "eval_cp": eval_cp,
                "win_prob": win_prob,
                "pv": [],
                "top_moves": [],
            }

        nodes = max(default_nodes, max(1, int(depth)) * 8)
        result = mcts.search(board, nodes=nodes)
        best_uci = result.best_move.uci()
        best_san = board.san(result.best_move)
        eval_cp = round(float(result.score_cp), 1)
        win_prob = round(win_prob_from_cp(eval_cp), 2)
        pv = [m.uci() for m in result.pv]
        top_moves = [
            {
                "uci": entry["uci"],
                "san": entry["san"],
                "cp": float(entry["cp"]),
                "pv": list(entry["pv"]),
            }
            for entry in result.top_moves[:3]
        ]

        return {
            "source": source,
            "best_move": best_uci,
            "best_san": best_san,
            "eval_cp": eval_cp,
            "win_prob": win_prob,
            "pv": pv,
            "top_moves": top_moves,
        }

    return _analyzer


def resolve_torch_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA, MPS, or CPU, otherwise return ``torch.device(device)``."""
    if isinstance(device, torch.device):
        return device
    if str(device).lower() == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip ``_orig_mod.`` prefix emitted by ``torch.compile`` checkpoints if present."""
    if not any(k.startswith("_orig_mod.") for k in state_dict):
        return state_dict
    return {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }


def load_chess_transformer_checkpoint(
    checkpoint_path: str | Path,
    preset: str,
    looped: bool = False,
    loop_regime: str | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> nn.Module:
    """Load a ``ChessTransformer`` or ``LoopChessTransformer`` from ``.safetensors`` or ``.pt``.

    Supports:
    - Flat ``.safetensors`` state dicts (from PyTorch or JAX ``export_flax_to_safetensors``).
    - ``.pt`` / ``.pth`` Gate K3 checkpoints containing ``{"model_state_dict": ...}``,
      ``{"state_dict": ...}``, or raw state dicts.
    """
    from chessfm.chess_transformer.config import get_config
    from chessfm.chess_transformer.looped_model import LoopChessTransformer
    from chessfm.chess_transformer.model import ChessTransformer

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg = get_config(preset)
    if loop_regime is not None:
        cfg = replace(cfg, loop_regime=loop_regime)
    if looped and not cfg.is_looped:
        cfg = replace(cfg, loop_regime="ouro_halt")

    model: nn.Module = LoopChessTransformer(cfg) if cfg.is_looped else ChessTransformer(cfg)

    if ckpt_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(ckpt_path), device="cpu")
    else:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise ValueError(
                f"Expected checkpoint dict or state_dict in {ckpt_path}, got {type(payload).__name__}"
            )
        if "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
            state_dict = payload["model_state_dict"]
        elif "state_dict" in payload and isinstance(payload["state_dict"], dict):
            state_dict = payload["state_dict"]
        else:
            state_dict = payload

    state_dict = _strip_orig_mod_prefix(state_dict)
    model.load_state_dict(state_dict, strict=strict)

    target_device = resolve_torch_device(device)
    model.to(target_device)
    model.eval()
    return model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ChessFM v2 UCI Engine")
    parser.add_argument("--nodes", type=int, default=64, help="Default MCTS node budget")
    parser.add_argument("--batch-size", type=int, default=16, help="MCTS evaluation batch size")
    parser.add_argument(
        "--search-mode",
        choices=("auto", "gumbel", "puct"),
        default="auto",
        help="Search algorithm mode",
    )
    parser.add_argument("--syzygy-path", type=str, default=None, help="Path to Syzygy tablebases")
    parser.add_argument("--hash-mb", type=int, default=64, help="Transposition table size in MB")
    parser.add_argument("--contempt", type=float, default=0.0, help="Draw contempt in [-1, 1]")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .safetensors or .pt ChessTransformer checkpoint",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="loop_50m",
        help="ChessTransformer configuration preset name (default: loop_50m)",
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
        "--loops",
        type=int,
        default=None,
        help="Recurrent loop count R for LoopChessTransformer inference",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device (auto, cpu, cuda, mps)",
    )
    parser.add_argument(
        "--no-gumbel-noise",
        action="store_true",
        help="Disable Gumbel root noise for deterministic MCTS selection",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("none", "fp16", "bf16"),
        default="none",
        help="Mixed precision autocast dtype on CUDA (none, fp16, bf16; default: none)",
    )
    parser.add_argument(
        "--gumbel-m",
        type=int,
        default=16,
        help="Top-m root candidates for Gumbel Sequential Halving (default: 16)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Console entry point for ``chessfm-uci``."""
    args = parse_args(argv)
    cfg = MCTSConfig(
        nodes=args.nodes,
        batch_size=args.batch_size,
        search_mode=args.search_mode,
        contempt=args.contempt,
        gumbel_m=max(1, args.gumbel_m),
        gumbel_noise=not args.no_gumbel_noise,
    )
    backend: BatchInferenceBackend
    if args.checkpoint is not None:
        target_device = resolve_torch_device(args.device)
        model = load_chess_transformer_checkpoint(
            args.checkpoint,
            preset=args.preset,
            looped=args.looped,
            loop_regime=args.loop_regime,
            device=target_device,
        )
        backend = PyTorchInferenceBackend(
            model,
            device=target_device,
            num_loops=args.loops,
            amp_dtype=args.amp_dtype,
        )
    else:
        backend = UniformHeuristicBackend()

    mcts = BatchedMCTSEngine(
        backend=backend,
        config=cfg,
        tt=TranspositionTable.from_hash_mb(args.hash_mb),
        syzygy=SyzygyProber(args.syzygy_path),
    )
    engine = UCIEngine(mcts=mcts)
    engine.run_stdio_loop()


if __name__ == "__main__":
    main()
