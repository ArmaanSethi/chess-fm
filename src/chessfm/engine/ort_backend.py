"""ONNX Runtime CPU inference backend for split ``LoopChess`` ONNX bundles.

Implements :class:`chessfm.engine.mcts.BatchInferenceBackend` so exported
split ONNX bundles (``prelude.onnx``, ``core_step.onnx``, ``coda.onnx``, plus
optional ``halt_gate.onnx``) plug directly into :class:`BatchedMCTSEngine`
and strict-FIDE Stockfish / head-to-head match harnesses.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.move_vocab import legal_move_mask
from chessfm.engine.mcts import VOCAB_SIZE


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax returning ``float32``."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    denom = np.sum(exps, axis=-1, keepdims=True)
    return (exps / np.where(denom > 0.0, denom, 1.0)).astype(np.float32)


def _masked_softmax(logits: np.ndarray, legal_mask: np.ndarray) -> np.ndarray:
    """Numerically stable legal-masked policy softmax guarding terminal boards."""
    arr = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    has_legal = np.any(mask, axis=-1, keepdims=True)
    masked = np.where(mask, arr, -1e9)
    row_max = np.max(masked, axis=-1, keepdims=True)
    exps = np.where(mask, np.exp(masked - row_max), 0.0)
    denom = np.sum(exps, axis=-1, keepdims=True)
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    probs = np.where(has_legal & (denom > 0.0), exps / safe_denom, 0.0)
    return probs.astype(np.float32)


class ORTInferenceBackend:
    """Batched ONNX Runtime backend for split ``LoopChess`` ONNX bundles.

    Conforms to :class:`chessfm.engine.mcts.BatchInferenceBackend` and executes
    ``prelude.onnx`` -> ``R`` steps of ``core_step.onnx`` -> ``coda.onnx`` with
    single-threaded CPU options by default so multi-process match runners avoid
    CPU oversubscription.
    """

    def __init__(
        self,
        onnx_dir: str | Path,
        *,
        num_loops: int = 8,
        providers: Sequence[str] | None = None,
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
    ) -> None:
        if int(num_loops) < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")

        import onnxruntime as ort

        self.onnx_dir = Path(onnx_dir)
        self.num_loops = int(num_loops)
        self.providers = list(providers) if providers is not None else ["CPUExecutionProvider"]

        prelude_path = self.onnx_dir / "prelude.onnx"
        core_path = self.onnx_dir / "core_step.onnx"
        coda_path = self.onnx_dir / "coda.onnx"
        halt_path = self.onnx_dir / "halt_gate.onnx"

        for req_path in (prelude_path, core_path, coda_path):
            if not req_path.is_file():
                raise FileNotFoundError(f"Missing required split ONNX graph: {req_path}")

        def _create_session(model_path: Path) -> Any:
            if hasattr(ort, "SessionOptions"):
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = int(intra_op_num_threads)
                opts.inter_op_num_threads = int(inter_op_num_threads)
                return ort.InferenceSession(
                    str(model_path), sess_options=opts, providers=self.providers
                )
            return ort.InferenceSession(str(model_path), providers=self.providers)

        self._sess_prelude = _create_session(prelude_path)
        self._sess_core = _create_session(core_path)
        self._sess_coda = _create_session(coda_path)
        self._sess_halt = _create_session(halt_path) if halt_path.is_file() else None

        if hasattr(self._sess_core, "get_inputs"):
            core_inputs = {inp.name for inp in self._sess_core.get_inputs()}
            self._core_uses_e = "e" in core_inputs
        else:
            self._core_uses_e = True

    @property
    def has_halt_gate(self) -> bool:
        """Return True if an optional ``halt_gate.onnx`` session is loaded."""
        return self._sess_halt is not None

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a batch of ``chess.Board`` instances via split ORT sessions.

        Returns:
            ``(policy_probs [B, 1968], wdl [B, 3], mlh [B])`` in ``float32``,
            matching :class:`PyTorchInferenceBackend` conventions exactly.
        """
        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, VOCAB_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        x_np = np.stack(
            [encode_fen_mode0(b.fen(), flip_if_black=True) for b in boards], axis=0
        ).astype(np.float32)
        masks = np.stack([legal_move_mask(b, flipped=True) for b in boards], axis=0)

        e_np = self._sess_prelude.run(["e"], {"board_planes": x_np})[0]
        h_np = e_np
        for _ in range(self.num_loops):
            feed: dict[str, np.ndarray] = {"h_prev": h_np}
            if self._core_uses_e:
                feed["e"] = e_np
            h_np = self._sess_core.run(["h_next"], feed)[0]

        policy_logits_np, wdl_logits_np, mlh_np = self._sess_coda.run(
            ["policy_logits", "wdl_logits", "mlh"], {"h_final": h_np}
        )

        policy_probs = _masked_softmax(policy_logits_np, masks)
        wdl_probs = _stable_softmax(wdl_logits_np)
        raw_mlh = np.asarray(mlh_np, dtype=np.float32).reshape(batch_size)
        mlh_plies = np.clip(np.expm1(np.clip(raw_mlh, 0.0, 6.0)), 0.0, 200.0).astype(np.float32)

        return policy_probs, wdl_probs, mlh_plies
