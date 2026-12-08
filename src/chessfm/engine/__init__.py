"""ChessFM v2 Hybrid MCTS Engine, UCI Protocol, Match Evaluation, and ONNX Export."""

from __future__ import annotations

from chessfm.engine.export_onnx import (
    HAS_ONNX,
    HAS_ORT,
    CodaExportWrapper,
    CoreStepExportWrapper,
    DenseExportWrapper,
    PreludeExportWrapper,
    estimate_quantized_size,
    export_dense_onnx,
    export_looped_split_onnx,
    verify_split_equivalence,
)
from chessfm.engine.match_eval import (
    FastchessConfig,
    build_fastchess_cmd,
    compute_pentanomial_llr,
    compute_sprt_bounds,
    parse_fastchess_output,
)
from chessfm.engine.mcts import (
    VOCAB_SIZE,
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
    SearchResult,
    UniformHeuristicBackend,
    wdl_to_cp,
    wdl_to_value,
)
from chessfm.engine.ort_backend import ORTInferenceBackend
from chessfm.engine.syzygy import SyzygyProber
from chessfm.engine.tt import DRAW_WDL, TranspositionTable, TTEntry
from chessfm.engine.uci import UCIEngine, make_coach_analyzer_fn

__all__ = [
    "BatchInferenceBackend",
    "BatchedMCTSEngine",
    "CodaExportWrapper",
    "CoreStepExportWrapper",
    "DRAW_WDL",
    "DenseExportWrapper",
    "FastchessConfig",
    "HAS_ONNX",
    "HAS_ORT",
    "MCTSConfig",
    "ORTInferenceBackend",
    "PreludeExportWrapper",
    "PyTorchInferenceBackend",
    "SearchResult",
    "SyzygyProber",
    "TTEntry",
    "TranspositionTable",
    "UCIEngine",
    "UniformHeuristicBackend",
    "VOCAB_SIZE",
    "build_fastchess_cmd",
    "compute_pentanomial_llr",
    "compute_sprt_bounds",
    "estimate_quantized_size",
    "export_dense_onnx",
    "export_looped_split_onnx",
    "make_coach_analyzer_fn",
    "parse_fastchess_output",
    "verify_split_equivalence",
    "wdl_to_cp",
    "wdl_to_value",
]
