"""ChessFM v2 Track P5-C — Selective Mixed-Precision WebGPU ONNX Parity & Strict-FIDE Elo Eval.

Runs 100% locally on CPU ($0.00 Modal spend, OMP_NUM_THREADS=1 polite sharing):

1. Exports selective mixed-precision ONNX bundles from ``checkpoints/prod_loop_1m/loop_1m.safetensors``:
   - ``q8_core_q4_coda`` (Sub-1 MiB inverse-looped champion: q8 pre/core, q4 HQQ coda, INT32 gather)
   - ``q8f16_selective`` (Lossless-parity champion: FP16 embedder/heads, q8 blocks, INT32 gather)
   - ``q8f16`` (Uniform weight-only 8-bit MatMulNBits + INT32 gather)
   - ``q8_core_q4_coda_pre_ffn`` (Bonus micro-ablation: also 4-bit HQQ on ``prelude_blocks.0.ffn``)
2. Benchmarks all bundles (plus existing ``fp16`` & ``q4f16`` baselines) on all 200 real boards
   of ``data_generation/eval_benchmark_200.jsonl`` (and explicit ``[:40]`` subset) at ``R=8``,
   plus loop sweep ``R in {1, 4, 8, 12}``, recording exact bytes, KiB, MiB, decimal MB, and latency.
3. Fetches and verifies official Stockfish 17.1 (``id name Stockfish 17.1``, never SF 16).
4. Runs 300+ strict-FIDE 400-ply games (``chessfm.eval.match_rules``, 0 ``claim_draw=True``,
   exact 50/50 White/Black color balance, full PGN output):
   - Match A (160g): ``q8_core_q4_coda`` vs Stockfish 17.1 ``[1800, 2000, 2200, 2400]`` (20 pairs/anchor)
   - Match B (100g): ``q8_core_q4_coda`` ONNX vs FP32 PyTorch ``LoopChess-1M`` (50 openings x 2 colors)
   - Match C (40g): Naive ``799.5 KiB q4f16`` RTN Control vs Stockfish 17.1 ``[2000, 2200]`` (10 pairs/anchor)
   - Bonus Match D (100g, optional): ``q8f16_selective`` ONNX vs FP32 PyTorch ``LoopChess-1M``
5. Runs a move-by-move forensic PGN audit across all played games and writes
   ``onnx_parity_summary.json``, ``onnx_elo_summary.json``, and ``forensic_pgn_audit.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

# Share 2-vCPU VM politely before importing torch/numpy/onnxruntime
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import chess  # noqa: E402
import chess.engine  # noqa: E402
import chess.pgn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from chessfm.engine.export_onnx import (  # noqa: E402
    _compact_onnx_file_gather_indices,
    _convert_onnx_fp16,
    _find_sensitive_matmul_nodes,
    _quantize_onnx_nbits,
    _total_onnx_size_bytes,
    export_looped_split_onnx,
    verify_onnx_ort_parity,
    verify_split_equivalence,
)
from chessfm.engine.mcts import (  # noqa: E402
    BatchedMCTSEngine,
    BatchInferenceBackend,
    MCTSConfig,
    PyTorchInferenceBackend,
)
from chessfm.engine.ort_backend import ORTInferenceBackend  # noqa: E402
from chessfm.engine.uci import load_chess_transformer_checkpoint  # noqa: E402
from chessfm.eval.bradley_terry import (  # noqa: E402
    OpponentMatchResult,
    estimate_bradley_terry_elo,
)
from chessfm.eval.match_rules import (  # noqa: E402
    DEFAULT_MATCH_MAX_PLIES,
    is_strict_game_over,
    strict_game_outcome,
    summarize_terminations,
)

SF171_URLS: tuple[str, ...] = (
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_17.1/stockfish-ubuntu-x86-64-avx2.tar",
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_17.1/stockfish-ubuntu-x86-64-sse41-popcnt.tar",
    "https://github.com/official-stockfish/Stockfish/releases/download/"
    "sf_17.1/stockfish-ubuntu-x86-64.tar",
)

DEFAULT_SF171_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "06f993b0-552a-4dc1-b3fa-da9dfbc4c4fb/scratch/sf171_bin"
)
FP32_BASELINE_MATCH_JSON = (
    REPO_ROOT / "results/phase3_clean_eval/loop_1m_p2_nodes1_r8/stockfish_match.json"
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_size_metrics(n_bytes: int) -> dict[str, Any]:
    """Return honest exact bytes, binary KiB/MiB, and decimal KB/MB."""
    return {
        "bytes": int(n_bytes),
        "kib": round(n_bytes / 1024.0, 2),
        "mib": round(n_bytes / (1024.0 * 1024.0), 4),
        "kb_decimal": round(n_bytes / 1000.0, 2),
        "mb_decimal": round(n_bytes / 1_000_000.0, 4),
        "under_1_mib_binary": bool(n_bytes < 1024 * 1024),
        "under_1_mb_decimal": bool(n_bytes < 1_000_000),
    }


def measure_bundle_sizes(bundle_dir: Path) -> dict[str, Any]:
    graphs: dict[str, Any] = {}
    total = 0
    for name in ("prelude.onnx", "core_step.onnx", "coda.onnx", "halt_gate.onnx"):
        p = bundle_dir / name
        if p.is_file():
            sz = _total_onnx_size_bytes(p)
            graphs[p.stem] = {"file": name, **format_size_metrics(sz)}
            total += sz
    return {"total": format_size_metrics(total), "graphs": graphs}


def verify_strict_fide_rules() -> int:
    """Self-test strict-FIDE 400-ply rules (mate-in-1 beats claimable repetition)."""
    assert DEFAULT_MATCH_MAX_PLIES == 400, f"Expected 400, got {DEFAULT_MATCH_MAX_PLIES}"
    board = chess.Board("8/8/6p1/p7/P2q4/5k2/8/5K2 w - - 0 77")
    for uci in ("f1e1", "d4d8", "e1f1", "d8d4", "f1e1", "d4d7", "e1f1"):
        board.push_uci(uci)
    assert not is_strict_game_over(board), "Strict-FIDE self-test failed!"
    board.push_uci("d7d1")
    assert strict_game_outcome(board) == ("0-1", "checkmate")
    return int(DEFAULT_MATCH_MAX_PLIES)


def probe_stockfish_binary(sf_bin: Path) -> tuple[str, list[str]]:
    proc = subprocess.run(
        [str(sf_bin)],
        input="uci\nquit\n",
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    id_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.startswith("id ")]
    sf_name = next(
        (ln[len("id name ") :] for ln in id_lines if ln.startswith("id name ")),
        "Stockfish",
    )
    return sf_name, id_lines


def ensure_stockfish_17_1(sf_root: Path) -> tuple[Path, str, list[str]]:
    """Fetch/verify official Stockfish 17.1 binary inside ``sf_root`` (never SF 16)."""
    sf_root.mkdir(parents=True, exist_ok=True)
    existing = [
        p
        for p in sf_root.rglob("*")
        if p.is_file()
        and "stockfish" in p.name.lower()
        and not p.name.endswith((".txt", ".md", ".tar"))
    ]
    for cand in sorted(existing, key=lambda p: p.stat().st_size, reverse=True):
        try:
            cand.chmod(cand.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            sf_name, id_lines = probe_stockfish_binary(cand)
            if "17.1" in sf_name:
                log(f"Using cached verified Stockfish 17.1 at {cand}: {id_lines}")
                return cand, sf_name, id_lines
        except Exception:
            continue

    sf_tar = sf_root / "stockfish_17_1.tar"
    extract_dir = sf_root / "extracted"
    for url in SF171_URLS:
        try:
            if extract_dir.exists():
                shutil.rmtree(extract_dir)
            extract_dir.mkdir(parents=True, exist_ok=True)
            log(f"Downloading Stockfish 17.1 from {url}")
            urllib.request.urlretrieve(url, str(sf_tar))
            with tarfile.open(sf_tar, "r:*") as tf:
                tf.extractall(extract_dir)
            candidates = [
                p
                for p in extract_dir.rglob("*")
                if p.is_file()
                and "stockfish" in p.name.lower()
                and not p.name.endswith((".txt", ".md", ".tar"))
            ]
            if not candidates:
                continue
            sf_bin = max(candidates, key=lambda p: p.stat().st_size)
            sf_bin.chmod(sf_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            sf_name, id_lines = probe_stockfish_binary(sf_bin)
            if "17.1" not in sf_name:
                raise RuntimeError(f"Expected Stockfish 17.1, got {sf_name!r}")
            log(f"Verified Stockfish 17.1 at {sf_bin}: {id_lines}")
            if sf_tar.is_file():
                sf_tar.unlink()
            return sf_bin, sf_name, id_lines
        except Exception as exc:
            log(f"Stockfish candidate {url} failed ({type(exc).__name__}: {exc}); trying next...")
    raise RuntimeError("Failed to download and verify Stockfish 17.1 from GitHub releases.")


def load_eval_rows(eval_jsonl: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in eval_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def select_opening_fens(rows: list[dict[str, Any]], num_pairs: int) -> list[str]:
    openings: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if row.get("phase") == "opening" and "fen" in row:
            fen = str(row["fen"])
            if fen not in seen:
                seen.add(fen)
                openings.append(fen)
    if len(openings) < num_pairs:
        raise ValueError(f"Requested {num_pairs} unique opening FENs, found only {len(openings)}")
    return openings[:num_pairs]


def export_bonus_prelude_ffn_ablation(
    model: torch.nn.Module,
    base_q8_core_q4_coda_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Bonus micro-ablation: quantize ONLY prelude_blocks.0.ffn.{w_gate,w_up,w_down} to 4-bit HQQ.

    Keeps /embedder/proj/MatMul and /prelude_blocks.0/{qkv_proj,o_proj}/MatMul in 8-bit
    asymmetric MatMulNBits(block_size=128), core_step in 8-bit, coda in 4-bit HQQ,
    halt_gate in FP16, plus lossless INT32 Gather compaction.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Export clean FP32 prelude to out_dir then apply selective 2-pass quantization
    fp32_tmp_dir = out_dir / "_fp32_tmp"
    export_looped_split_onnx(model, fp32_tmp_dir, opset=17, quant="fp32", max_loops=64)

    pre_src = fp32_tmp_dir / "prelude.onnx"
    pre_fp16 = out_dir / "prelude.fp16.tmp.onnx"
    pre_q8_partial = out_dir / "prelude.q8partial.tmp.onnx"
    pre_dst = out_dir / "prelude.onnx"

    assert _convert_onnx_fp16(pre_src, pre_fp16), "FP16 prepass failed on prelude"
    ffn_nodes = _find_sensitive_matmul_nodes(
        pre_fp16,
        patterns=(
            "/prelude_blocks.0/ffn/w_gate/",
            "/prelude_blocks.0/ffn/w_up/",
            "/prelude_blocks.0/ffn/w_down/",
        ),
    )
    assert len(ffn_nodes) == 3, f"Expected 3 prelude FFN MatMuls, found {ffn_nodes}"

    # Pass 1: 8-bit asymmetric on embedder + prelude attention (exclude FFN linears)
    _quantize_onnx_nbits(
        pre_fp16,
        pre_q8_partial,
        bits=8,
        block_size=128,
        is_symmetric=False,
        accuracy_level=4,
        algo="default",
        nodes_to_exclude=ffn_nodes,
    )
    # Pass 2: 4-bit HQQ on remaining FP16 MatMuls (the 3 prelude FFN linears)
    _quantize_onnx_nbits(
        pre_q8_partial,
        pre_dst,
        bits=4,
        block_size=32,
        is_symmetric=False,
        accuracy_level=4,
        algo="hqq",
    )
    saved_pre = _compact_onnx_file_gather_indices(pre_dst)

    # Copy core_step, coda, halt_gate from q8_core_q4_coda
    for fname in ("core_step.onnx", "coda.onnx", "halt_gate.onnx"):
        shutil.copy2(base_q8_core_q4_coda_dir / fname, out_dir / fname)

    # Cleanup temp files
    shutil.rmtree(fp32_tmp_dir, ignore_errors=True)
    for tmpf in (pre_fp16, pre_q8_partial):
        if tmpf.is_file():
            tmpf.unlink()

    base_manifest = json.loads(
        (base_q8_core_q4_coda_dir / "webgpu_manifest.json").read_text(encoding="utf-8")
    )
    sizes = measure_bundle_sizes(out_dir)
    base_manifest["quant"] = "q8_core_q4_coda_pre_ffn"
    base_manifest["quant_applied"] = "q8_core_q4_coda_pre_ffn"
    base_manifest["min_ort_version"] = "1.22.0"
    base_manifest["graphs"]["prelude"]["quant_applied"] = "q8f16_q4hqq_ffn"
    base_manifest["graphs"]["prelude"]["actual_size_bytes"] = sizes["graphs"]["prelude"]["bytes"]
    base_manifest["graphs"]["prelude"]["actual_size_mb"] = sizes["graphs"]["prelude"]["mib"]
    base_manifest["graphs"]["prelude"]["gather_index_bytes_saved"] = saved_pre
    base_manifest["actual_size_bytes"] = sizes["total"]["bytes"]
    base_manifest["actual_size_mb"] = sizes["total"]["mib"]
    base_manifest["manifest_path"] = str(out_dir / "webgpu_manifest.json")
    write_json_atomic(out_dir / "webgpu_manifest.json", base_manifest)
    return {
        "ffn_nodes_q4_hqq": ffn_nodes,
        "prelude_gather_bytes_saved": saved_pre,
        "sizes": sizes,
    }


def benchmark_backend_latency(
    backend: BatchInferenceBackend,
    boards: list[chess.Board],
    *,
    warmup: int = 3,
    b1_iters: int = 20,
    b16_iters: int = 6,
) -> dict[str, float]:
    b1_board = [boards[0]]
    b16_boards = boards[:16]
    for _ in range(warmup):
        backend.evaluate_batch(b1_board)

    t0 = time.perf_counter()
    for i in range(b1_iters):
        backend.evaluate_batch([boards[i % len(boards)]])
    dt_b1 = (time.perf_counter() - t0) / b1_iters

    for _ in range(2):
        backend.evaluate_batch(b16_boards)
    t1 = time.perf_counter()
    for _ in range(b16_iters):
        backend.evaluate_batch(b16_boards)
    dt_b16 = (time.perf_counter() - t1) / b16_iters

    return {
        "batch1_ms_per_board": round(dt_b1 * 1000.0, 2),
        "batch16_ms_total": round(dt_b16 * 1000.0, 2),
        "batch16_ms_per_board": round((dt_b16 / 16.0) * 1000.0, 2),
    }


def run_export_and_parity_stage(
    *,
    checkpoint: Path,
    eval_jsonl: Path,
    existing_onnx_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    log("=== STAGE 1: Export & 200-Board Real Parity Matrix ===")
    torch.set_num_threads(1)
    model = load_chess_transformer_checkpoint(
        checkpoint, preset="loop_1m", looped=True, device=torch.device("cpu"), strict=True
    )
    model.eval()
    ckpt_sha = sha256_file(checkpoint)
    param_count = int(model.parameter_count())
    log(f"Loaded LoopChess-1M ({param_count:,} params, SHA-256={ckpt_sha[:16]}...)")

    split_equiv = verify_split_equivalence(model, num_loops=8, atol=1e-5, batch_size=2, seed=42)
    assert split_equiv["passed"], f"PyTorch split equivalence failed: {split_equiv}"

    onnx_root = out_dir / "onnx"
    onnx_root.mkdir(parents=True, exist_ok=True)

    exported_dirs: dict[str, Path] = {}
    export_manifests: dict[str, Any] = {}
    for quant_mode in ("q8_core_q4_coda", "q8f16_selective", "q8f16"):
        b_dir = onnx_root / quant_mode
        log(f"Exporting {quant_mode} -> {b_dir}")
        t0 = time.perf_counter()
        man = export_looped_split_onnx(
            model,
            b_dir,
            opset=17,
            quant=quant_mode,
            max_loops=64,
            dry_run=False,
        )
        dt = time.perf_counter() - t0
        assert man["exported"] is True
        assert man.get("min_ort_version") == "1.22.0"
        exported_dirs[quant_mode] = b_dir
        export_manifests[quant_mode] = {
            "quant_applied": man["quant_applied"],
            "min_ort_version": man.get("min_ort_version"),
            "gather_index_bytes_saved": man.get("gather_index_bytes_saved", 0),
            "export_sec": round(dt, 2),
        }

    # Bonus micro-ablation: quantize ONLY prelude_blocks.0.ffn.{w_gate,w_up,w_down} to 4-bit HQQ
    bonus_dir = onnx_root / "q8_core_q4_coda_pre_ffn"
    log(f"Exporting bonus micro-ablation q8_core_q4_coda_pre_ffn -> {bonus_dir}")
    bonus_meta = export_bonus_prelude_ffn_ablation(
        model, exported_dirs["q8_core_q4_coda"], bonus_dir
    )
    exported_dirs["q8_core_q4_coda_pre_ffn"] = bonus_dir
    export_manifests["q8_core_q4_coda_pre_ffn"] = {
        "quant_applied": "q8_core_q4_coda_pre_ffn",
        "min_ort_version": "1.22.0",
        "ffn_nodes_q4_hqq": bonus_meta["ffn_nodes_q4_hqq"],
    }

    rows = load_eval_rows(eval_jsonl)
    fens_200 = [str(r["fen"]) for r in rows]
    fens_40 = fens_200[:40]
    boards_sample = [chess.Board(f) for f in fens_200[:32]]

    all_bundles: dict[str, Path] = {}
    if (existing_onnx_dir / "fp16" / "prelude.onnx").is_file():
        all_bundles["existing_fp16"] = existing_onnx_dir / "fp16"
    if (existing_onnx_dir / "q4f16" / "prelude.onnx").is_file():
        all_bundles["existing_q4f16"] = existing_onnx_dir / "q4f16"
    all_bundles.update(exported_dirs)

    bundle_reports: dict[str, Any] = {}
    for name, b_dir in all_bundles.items():
        sizes = measure_bundle_sizes(b_dir)
        log(
            f"Evaluating parity for {name} "
            f"({sizes['total']['bytes']:,} B = {sizes['total']['kib']:.2f} KiB = "
            f"{sizes['total']['mib']:.4f} MiB = {sizes['total']['mb_decimal']:.4f} MB dec)..."
        )
        p200_r8 = verify_onnx_ort_parity(
            model, b_dir, num_loops=8, is_looped=True, fens=fens_200, eval_batch_size=32
        )
        p40_r8 = verify_onnx_ort_parity(
            model, b_dir, num_loops=8, is_looped=True, fens=fens_40, eval_batch_size=40
        )

        entry: dict[str, Any] = {
            "bundle_dir": str(b_dir),
            "export_meta": export_manifests.get(name),
            "sizes": sizes,
            "parity_200_r8": p200_r8,
            "parity_first40_r8": p40_r8,
        }

        if name in ("q8_core_q4_coda", "q8f16_selective", "existing_q4f16"):
            loop_sweep: dict[str, Any] = {}
            for r_val in (1, 4, 8, 12):
                if r_val == 8:
                    loop_sweep["R8"] = p200_r8
                else:
                    loop_sweep[f"R{r_val}"] = verify_onnx_ort_parity(
                        model,
                        b_dir,
                        num_loops=r_val,
                        is_looped=True,
                        fens=fens_200,
                        eval_batch_size=32,
                    )
            entry["loop_sweep_200"] = loop_sweep

        if name in ("q8_core_q4_coda", "q8f16_selective", "existing_q4f16", "existing_fp16"):
            ort_be = ORTInferenceBackend(b_dir, num_loops=8, intra_op_num_threads=1)
            entry["cpu_latency_r8"] = benchmark_backend_latency(ort_be, boards_sample)

        bundle_reports[name] = entry
        log(
            f"  [{name}] 200b R=8: top1={p200_r8['top1_hits']}/200 ({p200_r8['top1_agreement'] * 100:.1f}%), "
            f"legal_top1={p200_r8['legal_top1_hits']}/200 ({p200_r8['legal_top1_agreement'] * 100:.1f}%), "
            f"meanKL={p200_r8['mean_policy_kl']:.6f}, maxKL={p200_r8['max_policy_kl']:.5f}, "
            f"maxWDL={p200_r8['max_wdl_diff']:.4f}, maxHalt={p200_r8['max_halt_diff']}"
        )

    pt_be = PyTorchInferenceBackend(model, device="cpu", num_loops=8)
    pt_latency = benchmark_backend_latency(pt_be, boards_sample)

    import onnx
    import onnxruntime as ort

    summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": ckpt_sha,
        "param_count": param_count,
        "eval_jsonl": str(eval_jsonl),
        "num_eval_boards": len(fens_200),
        "versions": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "torch": torch.__version__,
            "chess": chess.__version__,
        },
        "pytorch_split_equivalence_r8": split_equiv,
        "pytorch_cpu_latency_r8": pt_latency,
        "bundles": bundle_reports,
    }
    write_json_atomic(out_dir / "onnx_parity_summary.json", summary)
    log(f"Saved parity summary -> {out_dir / 'onnx_parity_summary.json'}")
    return summary


def _safe_quit_engine(engine: Any) -> None:
    if engine is None:
        return
    try:
        engine.quit()
    except Exception:
        try:
            engine.close()
        except Exception:
            pass


def _pentanomial_bucket(score_w: float, score_b: float) -> str:
    pair_sum = score_w + score_b
    if pair_sum == 0.0:
        return "LL"
    if pair_sum == 0.5:
        return "LD"
    if pair_sum == 1.0:
        return "WL_DD"
    if pair_sum == 1.5:
        return "WD"
    return "WW"


def _paired_sign_and_permutation_tests(
    pair_diffs: list[float],
    *,
    n_perm: int = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact binomial sign test and Monte-Carlo paired sign-flip permutation p-values.

    ``pair_diffs`` contains ``score_A(pair) - score_B(pair)`` (or for H2H,
    ``(score_w + score_b) - 1.0`` in ``[-1.0, +1.0]``).
    """
    arr = np.asarray(pair_diffs, dtype=np.float64)
    n_pairs = int(arr.size)
    obs_mean = float(arr.mean()) if n_pairs > 0 else 0.0
    pos = int(np.sum(arr > 0.0))
    neg = int(np.sum(arr < 0.0))
    ties = int(np.sum(arr == 0.0))
    n_nonzero = pos + neg

    # Exact two-sided binomial sign test on non-zero pairs
    if n_nonzero == 0:
        sign_p_two = 1.0
        sign_p_one_pos = 0.5
    else:
        k_min = min(pos, neg)
        tail = sum(math.comb(n_nonzero, k) for k in range(k_min + 1)) / (2**n_nonzero)
        sign_p_two = min(1.0, 2.0 * tail)
        sign_p_one_pos = sum(math.comb(n_nonzero, k) for k in range(pos, n_nonzero + 1)) / (
            2**n_nonzero
        )

    # Exact enumeration if n_nonzero <= 16, else Monte-Carlo sign-flip permutation
    nonzero = arr[arr != 0.0]
    obs_sum = float(arr.sum())
    if n_nonzero == 0:
        perm_p_two = 1.0
        perm_p_one_pos = 0.5
        perm_method = "exact_zero_diff"
    elif n_nonzero <= 16:
        n_total = 1 << n_nonzero
        bits = ((np.arange(n_total)[:, None] >> np.arange(n_nonzero)) & 1) * 2 - 1
        sums = bits @ nonzero
        perm_p_two = float(np.mean(np.abs(sums) >= abs(obs_sum) - 1e-12))
        perm_p_one_pos = float(np.mean(sums >= obs_sum - 1e-12))
        perm_method = f"exact_{n_total}"
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_nonzero))
        sums = signs @ nonzero
        perm_p_two = float((np.sum(np.abs(sums) >= abs(obs_sum) - 1e-12) + 1) / (n_perm + 1))
        perm_p_one_pos = float((np.sum(sums >= obs_sum - 1e-12) + 1) / (n_perm + 1))
        perm_method = f"monte_carlo_{n_perm}"

    return {
        "n_pairs": n_pairs,
        "positive_pairs": pos,
        "negative_pairs": neg,
        "tied_pairs": ties,
        "mean_pair_diff": round(obs_mean, 6),
        "sum_pair_diff": round(obs_sum, 4),
        "sign_test_p_two_sided": round(sign_p_two, 6),
        "sign_test_p_one_sided_pos": round(sign_p_one_pos, 6),
        "perm_p_two_sided": round(perm_p_two, 6),
        "perm_p_one_sided_pos": round(perm_p_one_pos, 6),
        "perm_method": perm_method,
    }


def play_single_sf_game(
    mcts: BatchedMCTSEngine,
    sf_engine: chess.engine.SimpleEngine,
    *,
    opening_fen: str,
    model_is_white: bool,
    sf_movetime_sec: float,
    max_plies: int,
    model_name: str,
    sf_name: str,
    round_label: str,
    event_name: str,
    restart_engine: Any,
) -> tuple[float, chess.pgn.Game, dict[str, Any]]:
    board = chess.Board(opening_fen)
    mcts.tt.clear()
    path_hashes: list[int] = []

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = event_name
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = model_name if model_is_white else sf_name
    pgn_game.headers["Black"] = sf_name if model_is_white else model_name
    if opening_fen != chess.STARTING_FEN:
        pgn_game.setup(board)
    node = pgn_game

    plies = 0
    while not is_strict_game_over(board) and plies < max_plies:
        is_model_turn = (board.turn == chess.WHITE) == model_is_white
        if is_model_turn:
            res = mcts.search(board, path_hashes=path_hashes)
            move = res.best_move
            assert move in board.legal_moves, f"Illegal model move {move} in {board.fen()}"
        else:
            restarts = 0
            while True:
                try:
                    sf_res = sf_engine.play(board, chess.engine.Limit(time=sf_movetime_sec))
                    break
                except chess.engine.EngineTerminatedError:
                    if restarts >= 5:
                        raise
                    restarts += 1
                    sf_engine = restart_engine()
            move = sf_res.move
            assert move is not None and move in board.legal_moves, (
                f"Illegal Stockfish move {move} in {board.fen()}"
            )

        path_hashes.append(mcts.tt.board_hash(board))
        board.push(move)
        node = node.add_variation(move)
        plies += 1

    result_str, termination = strict_game_outcome(board)
    pgn_game.headers["Result"] = result_str
    if result_str == "1-0":
        score = 1.0 if model_is_white else 0.0
    elif result_str == "0-1":
        score = 0.0 if model_is_white else 1.0
    else:
        score = 0.5

    record = {
        "round": round_label,
        "opening_fen": opening_fen,
        "model_color": "white" if model_is_white else "black",
        "result": result_str,
        "model_score": score,
        "plies": plies,
        "termination": termination,
    }
    return score, pgn_game, record


def run_sf_anchor_match(
    *,
    backend: BatchInferenceBackend,
    sf_bin: Path,
    sf_elo: int,
    openings: list[str],
    out_dir: Path,
    model_name: str,
    event_name: str,
    sf_movetime_ms: int = 50,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stockfish_match.json"
    pgn_path = out_dir / "stockfish_match.pgn"
    expected_games = len(openings) * 2
    if not force and json_path.is_file() and pgn_path.is_file():
        cached = json.loads(json_path.read_text(encoding="utf-8"))
        if cached.get("total_games") == expected_games:
            log(f"Loaded cached anchor match ({expected_games}g) from {json_path}")
            return cached

    mcts = BatchedMCTSEngine(
        backend=backend,
        config=MCTSConfig(
            nodes=1,
            batch_size=16,
            search_mode="auto",
            gumbel_m=16,
            gumbel_noise=False,
            seed=seed,
        ),
    )

    sf_engine = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
    engine_holder = [sf_engine]
    try:
        sf_id = sf_engine.id.get("name", "Stockfish")
        assert "17.1" in sf_id, f"Expected Stockfish 17.1, got {sf_id!r}"
        config_opts: dict[str, Any] = {
            "Threads": 1,
            "Hash": 16,
            "UCI_LimitStrength": True,
            "UCI_Elo": int(sf_elo),
        }
        sf_engine.configure(config_opts)

        def _restart() -> chess.engine.SimpleEngine:
            _safe_quit_engine(engine_holder[0])
            new_eng = chess.engine.SimpleEngine.popen_uci(str(sf_bin))
            new_eng.configure(config_opts)
            engine_holder[0] = new_eng
            return new_eng

        sf_label = f"{sf_id} (Elo {int(sf_elo)})"
        sf_movetime_sec = max(0.005, float(sf_movetime_ms) / 1000.0)

        wins = draws = losses = 0
        white_score = black_score = 0.0
        pentanomial = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
        pgn_games: list[chess.pgn.Game] = []
        records: list[dict[str, Any]] = []
        pair_scores: list[float] = []

        t0 = time.perf_counter()
        for pair_idx, fen in enumerate(openings):
            score_w, pgn_w, rec_w = play_single_sf_game(
                mcts,
                engine_holder[0],
                opening_fen=fen,
                model_is_white=True,
                sf_movetime_sec=sf_movetime_sec,
                max_plies=DEFAULT_MATCH_MAX_PLIES,
                model_name=model_name,
                sf_name=sf_label,
                round_label=f"{pair_idx + 1}.1",
                event_name=event_name,
                restart_engine=_restart,
            )
            score_b, pgn_b, rec_b = play_single_sf_game(
                mcts,
                engine_holder[0],
                opening_fen=fen,
                model_is_white=False,
                sf_movetime_sec=sf_movetime_sec,
                max_plies=DEFAULT_MATCH_MAX_PLIES,
                model_name=model_name,
                sf_name=sf_label,
                round_label=f"{pair_idx + 1}.2",
                event_name=event_name,
                restart_engine=_restart,
            )

            pgn_games.extend([pgn_w, pgn_b])
            records.extend([rec_w, rec_b])
            white_score += score_w
            black_score += score_b
            pair_scores.append(score_w + score_b)
            pentanomial[_pentanomial_bucket(score_w, score_b)] += 1
            for s in (score_w, score_b):
                if s == 1.0:
                    wins += 1
                elif s == 0.5:
                    draws += 1
                else:
                    losses += 1

        elapsed = time.perf_counter() - t0
        pgn_text = "\n\n".join(str(g) for g in pgn_games) + "\n"
        pgn_path.write_text(pgn_text, encoding="utf-8")

        opp = OpponentMatchResult.from_pentanomial(
            opponent=f"sf_uci_{sf_elo}",
            anchor_elo=float(sf_elo),
            ll=pentanomial["LL"],
            ld=pentanomial["LD"],
            dd_wl=pentanomial["WL_DD"],
            wd=pentanomial["WD"],
            ww=pentanomial["WW"],
        )
        bt = estimate_bradley_terry_elo([opp], n_bootstrap=1000, ci_level=0.95, seed=seed).to_dict()
        total_games = wins + draws + losses
        total_score = wins + 0.5 * draws
        summary = {
            "model_name": model_name,
            "stockfish_id": sf_id,
            "stockfish_binary": str(sf_bin),
            "sf_elo": int(sf_elo),
            "sf_movetime_ms": int(sf_movetime_ms),
            "sf_max_plies": DEFAULT_MATCH_MAX_PLIES,
            "strict_fide_termination": True,
            "total_games": total_games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": total_score,
            "score_rate": round(total_score / max(1, total_games), 6),
            "white_score": white_score,
            "black_score": black_score,
            "pentanomial": pentanomial,
            "pair_scores": pair_scores,
            "termination_counts": summarize_terminations(r["termination"] for r in records),
            "single_anchor_bt": bt,
            "elapsed_sec": round(elapsed, 2),
            "pgn_path": str(pgn_path),
            "games": records,
        }
        write_json_atomic(json_path, summary)
        log(
            f"  [{model_name} vs SF17.1 {sf_elo}] {total_games}g: {wins}W-{draws}D-{losses}L "
            f"({summary['score_rate'] * 100:.1f}%) pent={pentanomial} wall={elapsed:.1f}s"
        )
        return summary
    finally:
        _safe_quit_engine(engine_holder[0])


def play_single_h2h_game(
    mcts_a: BatchedMCTSEngine,
    mcts_b: BatchedMCTSEngine,
    *,
    opening_fen: str,
    a_is_white: bool,
    max_plies: int,
    name_a: str,
    name_b: str,
    round_label: str,
    event_name: str,
) -> tuple[float, chess.pgn.Game, dict[str, Any]]:
    board = chess.Board(opening_fen)
    mcts_a.tt.clear()
    mcts_b.tt.clear()
    path_hashes: list[int] = []

    pgn_game = chess.pgn.Game()
    pgn_game.headers["Event"] = event_name
    pgn_game.headers["Round"] = round_label
    pgn_game.headers["White"] = name_a if a_is_white else name_b
    pgn_game.headers["Black"] = name_b if a_is_white else name_a
    if opening_fen != chess.STARTING_FEN:
        pgn_game.setup(board)
    node = pgn_game

    plies = 0
    while not is_strict_game_over(board) and plies < max_plies:
        is_a_turn = (board.turn == chess.WHITE) == a_is_white
        engine = mcts_a if is_a_turn else mcts_b
        res = engine.search(board, path_hashes=path_hashes)
        move = res.best_move
        assert move in board.legal_moves, f"Illegal move {move} in {board.fen()}"
        path_hashes.append(mcts_a.tt.board_hash(board))
        board.push(move)
        node = node.add_variation(move)
        plies += 1

    result_str, termination = strict_game_outcome(board)
    pgn_game.headers["Result"] = result_str
    if result_str == "1-0":
        score_a = 1.0 if a_is_white else 0.0
    elif result_str == "0-1":
        score_a = 0.0 if a_is_white else 1.0
    else:
        score_a = 0.5

    record = {
        "round": round_label,
        "opening_fen": opening_fen,
        "player_a_color": "white" if a_is_white else "black",
        "result": result_str,
        "player_a_score": score_a,
        "plies": plies,
        "termination": termination,
    }
    return score_a, pgn_game, record


def run_direct_h2h_match(
    *,
    backend_a: BatchInferenceBackend,
    backend_b: BatchInferenceBackend,
    name_a: str,
    name_b: str,
    openings: list[str],
    out_dir: Path,
    event_name: str,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "h2h_match.json"
    pgn_path = out_dir / "h2h_match.pgn"
    expected_games = len(openings) * 2
    if not force and json_path.is_file() and pgn_path.is_file():
        cached = json.loads(json_path.read_text(encoding="utf-8"))
        if cached.get("total_games") == expected_games:
            log(f"Loaded cached H2H match ({expected_games}g) from {json_path}")
            return cached

    cfg = MCTSConfig(
        nodes=1,
        batch_size=16,
        search_mode="auto",
        gumbel_m=16,
        gumbel_noise=False,
        seed=seed,
    )
    mcts_a = BatchedMCTSEngine(backend=backend_a, config=cfg)
    mcts_b = BatchedMCTSEngine(backend=backend_b, config=cfg)

    wins = draws = losses = 0
    white_score = black_score = 0.0
    pentanomial = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    pair_diffs: list[float] = []
    pgn_games: list[chess.pgn.Game] = []
    records: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for pair_idx, fen in enumerate(openings):
        score_w, pgn_w, rec_w = play_single_h2h_game(
            mcts_a,
            mcts_b,
            opening_fen=fen,
            a_is_white=True,
            max_plies=DEFAULT_MATCH_MAX_PLIES,
            name_a=name_a,
            name_b=name_b,
            round_label=f"{pair_idx + 1}.1",
            event_name=event_name,
        )
        score_b, pgn_b, rec_b = play_single_h2h_game(
            mcts_a,
            mcts_b,
            opening_fen=fen,
            a_is_white=False,
            max_plies=DEFAULT_MATCH_MAX_PLIES,
            name_a=name_a,
            name_b=name_b,
            round_label=f"{pair_idx + 1}.2",
            event_name=event_name,
        )
        pgn_games.extend([pgn_w, pgn_b])
        records.extend([rec_w, rec_b])
        white_score += score_w
        black_score += score_b
        pair_diffs.append((score_w + score_b) - 1.0)
        pentanomial[_pentanomial_bucket(score_w, score_b)] += 1
        for s in (score_w, score_b):
            if s == 1.0:
                wins += 1
            elif s == 0.5:
                draws += 1
            else:
                losses += 1
        if (pair_idx + 1) % 10 == 0 or (pair_idx + 1) == len(openings):
            log(
                f"  [{name_a} vs {name_b}] pair {pair_idx + 1}/{len(openings)}: "
                f"{wins}W-{draws}D-{losses}L ({(wins + 0.5 * draws) / (2 * (pair_idx + 1)) * 100:.1f}%)"
            )

    elapsed = time.perf_counter() - t0
    pgn_path.write_text("\n\n".join(str(g) for g in pgn_games) + "\n", encoding="utf-8")

    # Anchor opponent B at 0.0 -> estimated BT Elo is exact direct Delta-Elo (A - B)!
    opp = OpponentMatchResult.from_pentanomial(
        opponent=name_b,
        anchor_elo=0.0,
        ll=pentanomial["LL"],
        ld=pentanomial["LD"],
        dd_wl=pentanomial["WL_DD"],
        wd=pentanomial["WD"],
        ww=pentanomial["WW"],
    )
    delta_bt = estimate_bradley_terry_elo(
        [opp], n_bootstrap=2000, ci_level=0.95, seed=seed
    ).to_dict()
    paired_stats = _paired_sign_and_permutation_tests(pair_diffs, n_perm=100_000, seed=seed)

    total_games = wins + draws + losses
    total_score = wins + 0.5 * draws
    summary = {
        "player_a": name_a,
        "player_b": name_b,
        "strict_fide_termination": True,
        "sf_max_plies": DEFAULT_MATCH_MAX_PLIES,
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": total_score,
        "score_rate": round(total_score / max(1, total_games), 6),
        "white_score": white_score,
        "black_score": black_score,
        "pentanomial": pentanomial,
        "pair_diffs": pair_diffs,
        "termination_counts": summarize_terminations(r["termination"] for r in records),
        "delta_elo_bt": delta_bt,
        "paired_tests": paired_stats,
        "elapsed_sec": round(elapsed, 2),
        "pgn_path": str(pgn_path),
        "games": records,
    }
    write_json_atomic(json_path, summary)
    log(
        f"DONE H2H [{name_a} vs {name_b}] {total_games}g: {wins}W-{draws}D-{losses}L "
        f"({summary['score_rate'] * 100:.1f}%) -> DeltaElo={delta_bt['elo']:+.2f} "
        f"[{delta_bt['ci_low']:+.2f}, {delta_bt['ci_high']:+.2f}], "
        f"p_perm_two={paired_stats['perm_p_two_sided']:.4f}, wall={elapsed:.1f}s"
    )
    return summary


def pool_sf_ladder(
    per_anchor: list[dict[str, Any]],
    *,
    label: str,
    seed: int = 42,
) -> dict[str, Any]:
    opp_results: list[OpponentMatchResult] = []
    wins = draws = losses = total_games = 0
    white_score = black_score = 0.0
    pooled_pent = {"LL": 0, "LD": 0, "WL_DD": 0, "WD": 0, "WW": 0}
    pooled_terms: dict[str, int] = {}
    total_elapsed = 0.0

    for r in per_anchor:
        elo = int(r["sf_elo"])
        pent = r["pentanomial"]
        opp_results.append(
            OpponentMatchResult.from_pentanomial(
                opponent=f"sf_uci_{elo}",
                anchor_elo=float(elo),
                ll=int(pent["LL"]),
                ld=int(pent["LD"]),
                dd_wl=int(pent["WL_DD"]),
                wd=int(pent["WD"]),
                ww=int(pent["WW"]),
            )
        )
        wins += int(r["wins"])
        draws += int(r["draws"])
        losses += int(r["losses"])
        total_games += int(r["total_games"])
        white_score += float(r["white_score"])
        black_score += float(r["black_score"])
        total_elapsed += float(r["elapsed_sec"])
        for k in pooled_pent:
            pooled_pent[k] += int(pent[k])
        for term, cnt in r["termination_counts"].items():
            pooled_terms[term] = pooled_terms.get(term, 0) + int(cnt)

    bt = estimate_bradley_terry_elo(
        opp_results, n_bootstrap=2000, ci_level=0.95, seed=seed
    ).to_dict()
    total_score = wins + 0.5 * draws
    return {
        "label": label,
        "anchors": [int(r["sf_elo"]) for r in per_anchor],
        "strict_fide_termination": True,
        "sf_max_plies": DEFAULT_MATCH_MAX_PLIES,
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": total_score,
        "score_rate": round(total_score / max(1, total_games), 6),
        "white_score": white_score,
        "black_score": black_score,
        "pentanomial": pooled_pent,
        "termination_counts": dict(sorted(pooled_terms.items())),
        "bradley_terry": bt,
        "elapsed_sec": round(total_elapsed, 2),
        "per_anchor": [{k: v for k, v in r.items() if k != "games"} for r in per_anchor],
    }


def run_forensic_pgn_audit(out_dir: Path) -> dict[str, Any]:
    """Replay every PGN under ``out_dir`` move-by-move under strict-FIDE 400-ply rules."""
    total_games = 0
    total_plies = 0
    illegal_moves = 0
    forced_twofold_draws = 0
    forced_hm99_draws = 0
    result_mismatches = 0
    color_balance_mismatches = 0
    sf16_headers_found = 0
    all_terms: list[str] = []
    per_file: list[dict[str, Any]] = []
    stockfish_headers: set[str] = set()

    for pgn_path in sorted(out_dir.rglob("*.pgn")):
        file_games = 0
        white_players: dict[str, int] = {}
        black_players: dict[str, int] = {}
        with pgn_path.open("r", encoding="utf-8") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                total_games += 1
                file_games += 1
                w_hdr = str(game.headers.get("White", ""))
                b_hdr = str(game.headers.get("Black", ""))
                white_players[w_hdr] = white_players.get(w_hdr, 0) + 1
                black_players[b_hdr] = black_players.get(b_hdr, 0) + 1
                for hdr in (w_hdr, b_hdr):
                    if "Stockfish" in hdr:
                        stockfish_headers.add(hdr)
                        if "16" in hdr and "17.1" not in hdr:
                            sf16_headers_found += 1

                board = game.board()
                plies = 0
                for move in game.mainline_moves():
                    if move not in board.legal_moves:
                        illegal_moves += 1
                        break
                    board.push(move)
                    plies += 1
                total_plies += plies

                res_str, term = strict_game_outcome(board)
                all_terms.append(term)
                if game.headers.get("Result") != res_str:
                    result_mismatches += 1
                if (
                    plies < DEFAULT_MATCH_MAX_PLIES
                    and board.can_claim_threefold_repetition()
                    and not board.is_repetition(3)
                    and game.headers.get("Result") == "1/2-1/2"
                ):
                    forced_twofold_draws += 1
                if (
                    plies < DEFAULT_MATCH_MAX_PLIES
                    and board.can_claim_fifty_moves()
                    and not board.is_fifty_moves()
                    and game.headers.get("Result") == "1/2-1/2"
                ):
                    forced_hm99_draws += 1

        # Exact 50/50 color balance: every player appears equally often as White and Black in each PGN
        balanced = white_players == black_players and file_games > 0 and file_games % 2 == 0
        if not balanced:
            color_balance_mismatches += 1
        per_file.append(
            {
                "pgn_path": str(pgn_path.relative_to(out_dir)),
                "games": file_games,
                "white_players": white_players,
                "black_players": black_players,
                "color_balanced_50_50": balanced,
            }
        )

    passed = (
        total_games > 0
        and illegal_moves == 0
        and forced_twofold_draws == 0
        and forced_hm99_draws == 0
        and result_mismatches == 0
        and color_balance_mismatches == 0
        and sf16_headers_found == 0
    )
    audit = {
        "passed": passed,
        "total_pgn_files": len(per_file),
        "total_games": total_games,
        "total_plies": total_plies,
        "illegal_moves": illegal_moves,
        "forced_twofold_draws": forced_twofold_draws,
        "forced_hm99_draws": forced_hm99_draws,
        "result_mismatches": result_mismatches,
        "color_balance_mismatches": color_balance_mismatches,
        "sf16_headers_found": sf16_headers_found,
        "stockfish_headers": sorted(stockfish_headers),
        "termination_counts": summarize_terminations(all_terms),
        "per_file": per_file,
    }
    write_json_atomic(out_dir / "forensic_pgn_audit.json", audit)
    log(
        f"FORENSIC PGN AUDIT: passed={passed} games={total_games} plies={total_plies} "
        f"illegal={illegal_moves} forced_2fold={forced_twofold_draws} "
        f"forced_hm99={forced_hm99_draws} result_mismatch={result_mismatches} "
        f"color_mismatch={color_balance_mismatches} sf16={sf16_headers_found}"
    )
    return audit


def run_matches_stage(
    *,
    checkpoint: Path,
    eval_jsonl: Path,
    existing_onnx_dir: Path,
    out_dir: Path,
    sf171_dir: Path,
    sf_movetime_ms: int = 50,
    seed: int = 42,
    run_bonus_selective_h2h: bool = True,
    force: bool = False,
    only_stage: str | None = None,
) -> dict[str, Any]:
    log(
        f"=== STAGE 2/3 ({only_stage or 'matches'}): Stockfish 17.1 & Strict-FIDE 400-Ply Matches ==="
    )
    verify_strict_fide_rules()
    sf_bin, sf_name, sf_id_lines = ensure_stockfish_17_1(sf171_dir)
    torch.set_num_threads(1)

    rows = load_eval_rows(eval_jsonl)
    openings_20 = select_opening_fens(rows, 20)
    openings_50 = select_opening_fens(rows, 50)
    openings_10 = openings_20[:10]

    q8c4_dir = out_dir / "onnx" / "q8_core_q4_coda"
    q8sel_dir = out_dir / "onnx" / "q8f16_selective"
    q4_rtn_dir = existing_onnx_dir / "q4f16"

    run_a = only_stage in (None, "match_a", "summarize")
    run_b = only_stage in (None, "match_b", "summarize")
    run_c = only_stage in (None, "match_c", "summarize")
    run_d = (only_stage == "match_d") or (
        only_stage in (None, "summarize") and run_bonus_selective_h2h
    )

    match_a_anchors: list[dict[str, Any]] = []
    if run_a:
        log("--- Match A (160g): q8_core_q4_coda vs Stockfish 17.1 [1800, 2000, 2200, 2400] ---")
        ort_q8c4 = ORTInferenceBackend(q8c4_dir, num_loops=8, intra_op_num_threads=1)
        for elo in (1800, 2000, 2200, 2400):
            res_anchor = run_sf_anchor_match(
                backend=ort_q8c4,
                sf_bin=sf_bin,
                sf_elo=elo,
                openings=openings_20,
                out_dir=out_dir / "match_a_q8_core_q4_coda_sf171" / f"sf_elo_{elo}",
                model_name="ChessFM-v2-loop_1m-q8_core_q4_coda-R8",
                event_name="ChessFM v2 Track P5-C Strict-FIDE ONNX Match A",
                sf_movetime_ms=sf_movetime_ms,
                seed=seed,
                force=force,
            )
            match_a_anchors.append(res_anchor)
        if only_stage == "match_a":
            pooled_a = pool_sf_ladder(
                match_a_anchors, label="q8_core_q4_coda_sf171_160g", seed=seed
            )
            log(
                f"Match A pooled 160g BT Elo: {pooled_a['bradley_terry']['elo']:.2f} "
                f"[{pooled_a['bradley_terry']['ci_low']:.2f}, "
                f"{pooled_a['bradley_terry']['ci_high']:.2f}]"
            )
            return pooled_a

    pt_fp32: PyTorchInferenceBackend | None = None

    def _get_pt_fp32() -> PyTorchInferenceBackend:
        nonlocal pt_fp32
        if pt_fp32 is None:
            model_fp32 = load_chess_transformer_checkpoint(
                checkpoint, preset="loop_1m", looped=True, device=torch.device("cpu"), strict=True
            )
            model_fp32.eval()
            pt_fp32 = PyTorchInferenceBackend(model_fp32, device="cpu", num_loops=8)
        return pt_fp32

    match_b_h2h: dict[str, Any] | None = None
    if run_b:
        log("--- Match B (100g): Direct H2H q8_core_q4_coda ONNX vs FP32 PyTorch ---")
        ort_q8c4_b = ORTInferenceBackend(q8c4_dir, num_loops=8, intra_op_num_threads=1)
        match_b_h2h = run_direct_h2h_match(
            backend_a=ort_q8c4_b,
            backend_b=_get_pt_fp32(),
            name_a="ChessFM-v2-loop_1m-q8_core_q4_coda-R8",
            name_b="ChessFM-v2-loop_1m-FP32-R8",
            openings=openings_50,
            out_dir=out_dir / "match_b_q8_core_q4_coda_vs_fp32_h2h",
            event_name="ChessFM v2 Track P5-C Direct H2H ONNX vs FP32",
            seed=seed,
            force=force,
        )
        if only_stage == "match_b":
            return {k: v for k, v in match_b_h2h.items() if k != "games"}

    match_c_anchors: list[dict[str, Any]] = []
    if run_c:
        log("--- Match C (40g): Naive 799.5 KiB q4f16 RTN Control vs SF 17.1 [2000, 2200] ---")
        ort_q4_rtn = ORTInferenceBackend(q4_rtn_dir, num_loops=8, intra_op_num_threads=1)
        for elo in (2000, 2200):
            res_ctrl = run_sf_anchor_match(
                backend=ort_q4_rtn,
                sf_bin=sf_bin,
                sf_elo=elo,
                openings=openings_10,
                out_dir=out_dir / "match_c_naive_q4f16_rtn_control" / f"sf_elo_{elo}",
                model_name="ChessFM-v2-loop_1m-naive_q4f16_rtn-R8",
                event_name="ChessFM v2 Track P5-C Naive RTN Control Match C",
                sf_movetime_ms=sf_movetime_ms,
                seed=seed,
                force=force,
            )
            match_c_anchors.append(res_ctrl)
        if only_stage == "match_c":
            pooled_c = pool_sf_ladder(
                match_c_anchors, label="naive_q4f16_rtn_control_40g", seed=seed
            )
            log(
                f"Match C pooled 40g BT Elo: {pooled_c['bradley_terry']['elo']:.2f} "
                f"[{pooled_c['bradley_terry']['ci_low']:.2f}, "
                f"{pooled_c['bradley_terry']['ci_high']:.2f}]"
            )
            return pooled_c

    match_d_h2h: dict[str, Any] | None = None
    if run_d:
        log("--- Bonus Match D (100g): Direct H2H q8f16_selective ONNX vs FP32 PyTorch ---")
        ort_q8sel = ORTInferenceBackend(q8sel_dir, num_loops=8, intra_op_num_threads=1)
        match_d_h2h = run_direct_h2h_match(
            backend_a=ort_q8sel,
            backend_b=_get_pt_fp32(),
            name_a="ChessFM-v2-loop_1m-q8f16_selective-R8",
            name_b="ChessFM-v2-loop_1m-FP32-R8",
            openings=openings_50,
            out_dir=out_dir / "match_d_bonus_q8f16_selective_vs_fp32_h2h",
            event_name="ChessFM v2 Track P5-C Bonus Direct H2H q8f16_selective vs FP32",
            seed=seed,
            force=force,
        )
        if only_stage == "match_d":
            return {k: v for k, v in match_d_h2h.items() if k != "games"}

    match_a_pooled = pool_sf_ladder(match_a_anchors, label="q8_core_q4_coda_sf171_160g", seed=seed)
    match_c_pooled = pool_sf_ladder(match_c_anchors, label="naive_q4f16_rtn_control_40g", seed=seed)

    # Compare Match A against FP32 baseline (2103.03 [2042.30, 2169.95], SE=33.00)
    fp32_comparison: dict[str, Any] | None = None
    if FP32_BASELINE_MATCH_JSON.is_file():
        fp32_base = json.loads(FP32_BASELINE_MATCH_JSON.read_text(encoding="utf-8"))
        fp32_bt = fp32_base["bradley_terry"]
        q8_bt = match_a_pooled["bradley_terry"]
        diff = float(q8_bt["elo"]) - float(fp32_bt["elo"])
        se_comb = math.hypot(float(q8_bt["std_error"]), float(fp32_bt["std_error"]))
        z_stat = diff / se_comb if se_comb > 0 else 0.0
        p_two = math.erfc(abs(z_stat) / math.sqrt(2.0))
        fp32_comparison = {
            "fp32_baseline_path": str(FP32_BASELINE_MATCH_JSON.relative_to(REPO_ROOT)),
            "fp32_elo": fp32_bt["elo"],
            "fp32_ci": [fp32_bt["ci_low"], fp32_bt["ci_high"]],
            "fp32_se": fp32_bt["std_error"],
            "q8_core_q4_coda_elo": q8_bt["elo"],
            "q8_core_q4_coda_ci": [q8_bt["ci_low"], q8_bt["ci_high"]],
            "q8_core_q4_coda_se": q8_bt["std_error"],
            "delta_elo": round(diff, 2),
            "combined_se": round(se_comb, 2),
            "wald_z": round(z_stat, 4),
            "wald_p_two_sided": round(p_two, 6),
        }

    # Exact matched-opening comparison: Match A (first 10 pairs at 2000 & 2200) vs Match C (40g)
    match_a_by_elo = {int(r["sf_elo"]): r for r in match_a_anchors}
    matched_pair_diffs: list[float] = []
    match_a_sub_score = 0.0
    match_c_sub_score = 0.0
    for c_res in match_c_anchors:
        elo = int(c_res["sf_elo"])
        a_pairs = match_a_by_elo[elo]["pair_scores"][:10]
        c_pairs = c_res["pair_scores"][:10]
        match_a_sub_score += sum(a_pairs)
        match_c_sub_score += sum(c_pairs)
        for sa, sc in zip(a_pairs, c_pairs, strict=True):
            matched_pair_diffs.append(float(sa) - float(sc))

    match_a_vs_c_matched = {
        "anchors": [2000, 2200],
        "matched_pairs": len(matched_pair_diffs),
        "matched_games_per_arm": len(matched_pair_diffs) * 2,
        "q8_core_q4_coda_score": match_a_sub_score,
        "q8_core_q4_coda_score_rate": round(match_a_sub_score / (2 * len(matched_pair_diffs)), 6),
        "naive_q4f16_rtn_score": match_c_sub_score,
        "naive_q4f16_rtn_score_rate": round(match_c_sub_score / (2 * len(matched_pair_diffs)), 6),
        "score_diff": round(match_a_sub_score - match_c_sub_score, 4),
        "paired_tests": _paired_sign_and_permutation_tests(
            matched_pair_diffs, n_perm=100_000, seed=seed
        ),
    }
    qa_bt = match_a_pooled["bradley_terry"]
    qc_bt = match_c_pooled["bradley_terry"]
    elo_gain_vs_rtn = float(qa_bt["elo"]) - float(qc_bt["elo"])
    se_gain = math.hypot(float(qa_bt["std_error"]), float(qc_bt["std_error"]))
    z_gain = elo_gain_vs_rtn / se_gain if se_gain > 0 else 0.0
    match_a_vs_c_matched["bt_elo_delta_a_minus_c"] = round(elo_gain_vs_rtn, 2)
    match_a_vs_c_matched["bt_combined_se"] = round(se_gain, 2)
    match_a_vs_c_matched["bt_wald_z"] = round(z_gain, 4)
    match_a_vs_c_matched["bt_wald_p_two_sided"] = round(math.erfc(abs(z_gain) / math.sqrt(2.0)), 6)

    audit = run_forensic_pgn_audit(out_dir)

    elo_summary = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stockfish_id": sf_name,
        "stockfish_id_lines": sf_id_lines,
        "stockfish_binary": str(sf_bin),
        "strict_fide_max_plies": DEFAULT_MATCH_MAX_PLIES,
        "match_a_q8_core_q4_coda_sf171_160g": match_a_pooled,
        "match_a_vs_fp32_sf171_baseline": fp32_comparison,
        "match_b_q8_core_q4_coda_vs_fp32_h2h_100g": (
            {k: v for k, v in match_b_h2h.items() if k != "games"}
            if match_b_h2h is not None
            else None
        ),
        "match_c_naive_q4f16_rtn_control_40g": match_c_pooled,
        "match_a_vs_match_c_matched_40g": match_a_vs_c_matched,
        "match_d_bonus_q8f16_selective_vs_fp32_h2h_100g": (
            {k: v for k, v in match_d_h2h.items() if k != "games"}
            if match_d_h2h is not None
            else None
        ),
        "forensic_pgn_audit": audit,
    }
    write_json_atomic(out_dir / "onnx_elo_summary.json", elo_summary)
    log(f"Saved Elo summary -> {out_dir / 'onnx_elo_summary.json'}")
    return elo_summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Track P5-C ONNX selective mixed-precision export, parity, and strict-FIDE Elo eval."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/prod_loop_1m/loop_1m.safetensors",
    )
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=REPO_ROOT / "data_generation/eval_benchmark_200.jsonl",
    )
    parser.add_argument(
        "--existing-onnx-dir",
        type=Path,
        default=REPO_ROOT / "results/phase2_loop1m/onnx",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/phase5_onnx_parity",
    )
    parser.add_argument(
        "--sf171-dir",
        type=Path,
        default=DEFAULT_SF171_DIR,
    )
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "export",
            "matches",
            "match_a",
            "match_b",
            "match_c",
            "match_d",
            "summarize",
            "audit",
        ),
        default="all",
    )
    parser.add_argument("--sf-movetime-ms", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-bonus-selective-h2h",
        action="store_true",
        help="Skip optional bonus 100g Direct H2H for q8f16_selective vs FP32",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run cached matches instead of resuming",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "export"):
        run_export_and_parity_stage(
            checkpoint=args.checkpoint,
            eval_jsonl=args.eval_jsonl,
            existing_onnx_dir=args.existing_onnx_dir,
            out_dir=args.out_dir,
        )
    if args.stage in ("all", "matches", "match_a", "match_b", "match_c", "match_d", "summarize"):
        only = None if args.stage in ("all", "matches") else args.stage
        run_matches_stage(
            checkpoint=args.checkpoint,
            eval_jsonl=args.eval_jsonl,
            existing_onnx_dir=args.existing_onnx_dir,
            out_dir=args.out_dir,
            sf171_dir=args.sf171_dir,
            sf_movetime_ms=args.sf_movetime_ms,
            seed=args.seed,
            run_bonus_selective_h2h=not args.skip_bonus_selective_h2h,
            force=args.force,
            only_stage=only,
        )
    if args.stage == "audit":
        run_forensic_pgn_audit(args.out_dir)


if __name__ == "__main__":
    main()
