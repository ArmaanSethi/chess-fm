"""Unit and repository-traceability tests for INTERP #23 (src/chessfm/interp/interp23.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chessfm.interp.interp23 import (
    TRACKED_LOCALIZATION_FIELDS,
    TRACKED_METRIC_FIELDS,
    build_interp23_summary,
    build_track_comparison_row,
    compute_efficiency_ratios,
    compute_mar50_from_cp_losses,
    compute_pln_r12_bench200_cp_losses,
    extract_harmonized_rows_from_repo,
    make_derived_ref,
    make_doc_ref,
    make_raw_ref,
    make_unmeasured_ref,
    parse_benchmarks_md_section32,
    parse_nominal_param_string,
    render_markdown_comparison_table,
    resolve_json_key_path,
    validate_traceability_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Traceability Helpers & Parsers
# ---------------------------------------------------------------------------


def test_ref_builders_and_validation_errors() -> None:
    raw = make_raw_ref("a.json", "x.y", scale=100.0, note="pct")
    assert raw == {
        "source_type": "raw_json",
        "path": "a.json",
        "key": "x.y",
        "scale": 100.0,
        "note": "pct",
    }

    raw_plain = make_raw_ref("a.json", "x")
    assert "scale" not in raw_plain and "note" not in raw_plain

    derived = make_derived_ref([raw_plain], formula="x * 2", note="doubled")
    assert derived["source_type"] == "derived_from_raw_json"
    assert derived["formula"] == "x * 2"
    assert len(derived["parent_refs"]) == 1

    with pytest.raises(ValueError, match="parent_refs must be non-empty"):
        make_derived_ref([], formula="empty")

    doc = make_doc_ref("docs/BENCHMARKS.md", "§3.2", note="archived")
    assert doc["source_type"] == "audited_doc_table" and doc["note"] == "archived"

    unm = make_unmeasured_ref("not_applicable", note="non-looped")
    assert unm["source_type"] == "not_applicable" and unm["path"] is None

    with pytest.raises(ValueError, match="Unmeasured status"):
        make_unmeasured_ref("raw_json")


def test_resolve_json_key_path_and_errors() -> None:
    payload = {
        "a": {"b": [{"c": 42}, {"c": 99}]},
        "scalar": "hello",
    }
    assert resolve_json_key_path(payload, "a.b[1].c") == 99
    assert resolve_json_key_path(payload, "scalar") == "hello"

    with pytest.raises(ValueError):
        resolve_json_key_path(payload, "")
    with pytest.raises(KeyError, match="Invalid segment"):
        resolve_json_key_path(payload, "a.b[abc]")
    with pytest.raises(KeyError, match="not found"):
        resolve_json_key_path(payload, "a.missing")
    with pytest.raises(KeyError, match="not indexable"):
        resolve_json_key_path(payload, "scalar[0]")
    with pytest.raises(KeyError, match="out of range"):
        resolve_json_key_path(payload, "a.b[5].c")


def test_parse_nominal_param_string() -> None:
    assert parse_nominal_param_string(928291) == 928291
    assert parse_nominal_param_string(40821387.2) == 40821387
    assert parse_nominal_param_string("4B") == 4_000_000_000
    assert parse_nominal_param_string("58.18M") == 58_180_000
    assert parse_nominal_param_string("928K") == 928_000
    assert parse_nominal_param_string("1234") == 1234

    with pytest.raises(ValueError):
        parse_nominal_param_string(True)
    with pytest.raises(ValueError):
        parse_nominal_param_string("not-a-number")


def test_parse_benchmarks_md_section32() -> None:
    sample_md = """
| Configuration | Legal Rate | Format | ACPL | MAR | WDL | Exact | Wall-Clock (L4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Think OFF · `strict`** | `12.0%` (24/200) | `0.0%` | `594.71` | `16.67%` | `15.43%` | `0.0%` | `1,757.01s` |
| **Think OFF · `constrained`** | `100.0%` (200/200) | `0.0%` | `451.79` | `21.00%` | `18.88%` | `5.5%` | `77.12s` |
| **Think ON · `constrained`** | **`100.0%`** | **`100.0%`** | **`325.88`** | **`22.00%`** | `19.61%` | **`7.0%`** | `520.28s` |
"""
    parsed = parse_benchmarks_md_section32(sample_md)
    assert set(parsed.keys()) == {
        "think_off_strict",
        "think_off_constrained",
        "think_on_constrained",
    }
    assert parsed["think_off_strict"]["acpl_cp"] == pytest.approx(594.71)
    assert parsed["think_off_constrained"]["latency_ms_per_move"] == pytest.approx(385.6)
    assert parsed["think_on_constrained"]["latency_ms_per_move"] == pytest.approx(2601.4)

    bad_md = "| **Think OFF · `strict`** | `—` | `0%` | `1` | `2` | `3` | `4` | `5` |"
    with pytest.raises(ValueError, match="Could not parse float"):
        parse_benchmarks_md_section32(bad_md)


def test_compute_mar50_and_pln_r12_cp_losses() -> None:
    assert compute_mar50_from_cp_losses([0.0, 25.0, 50.0, 50.1, 200.0]) == pytest.approx(60.0)
    with pytest.raises(ValueError, match="non-empty"):
        compute_mar50_from_cp_losses([])

    # Synthetic 4-position test: best move, normal move, checkmate, stalemate
    fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",  # best move match
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",  # normal move
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",  # d1d8 checkmate
        "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",  # f7g7 checkmate vs f7f6 stalemate -> let's use f7g6 stalemate
    ]
    # Position 3: White Kf6, Qg7 vs Black Kh8 -> Qg7-g6 leaves Kh8 stalemated? Wait: Kh8 has g8!
    # Clean stalemate: White Ka6, Qb6 vs Black Ka8 -> Qa6? Use White Kf6, Qe6 vs Black Kh8 -> Qe6-f7? No, Kh8 has h7.
    # Classic stalemate: White Kf7, Qg6 vs Black Kh8 -> already h8 has no legal moves if Black to move;
    # Make White play Qf6-g6 with Black Kh8 and White Kf7: fen = "7k/5K2/5Q2/8/8/8/8/8 w - - 0 1", move f6g6 -> stalemate!
    fens[3] = "7k/5K2/5Q2/8/8/8/8/8 w - - 0 1"

    preds = {
        "0": {"best_move_uci": "e2e4"},
        "1": {"best_move_uci": "e7e5"},
        "2": {"best_move_uci": "d1d8"},
        "3": {"best_move_uci": "f6g6"},
    }
    sf_root = {
        fens[0]: {"best_move_uci": "e2e4", "cp_stm": 30.0},
        fens[1]: {"best_move_uci": "c7c5", "cp_stm": 20.0},
        fens[2]: {"best_move_uci": "d1d7", "cp_stm": 900.0},
        fens[3]: {"best_move_uci": "f6g7", "cp_stm": 1000.0},
    }
    # After 1. e4 e5, fen4 is rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -
    sf_after = {
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -": {"cp_after_stm": 45.0},
    }
    losses = compute_pln_r12_bench200_cp_losses(fens, preds, sf_root, sf_after)
    assert losses == pytest.approx([0.0, 65.0, 0.0, 1000.0])


# ---------------------------------------------------------------------------
# Core Row Builder, Efficiency Ratios & Traceability Validator
# ---------------------------------------------------------------------------


def _sample_ref_and_cand_rows() -> tuple[dict, dict]:
    ref_row = build_track_comparison_row(
        row_id="ref_t1",
        track="track1_explicit_cot",
        model_family="Qwen3-4B",
        checkpoint_label="Ref E3b",
        reasoning_mode="explicit_cot_think_on",
        decoding_mode="constrained",
        metrics={
            "param_count": 4_000_000_000,
            "decode_only_gflops_lower_bound": 500.0,
            "acpl_cp": 374.0,
            "constrained_acpl_cp": 360.0,
            "elo_nodes1": 340.0,
        },
        localization={
            "localized_fraction_pct": 0.5,
            "causal_effect_pct": 12.0,
            "cot_sabotage_flip_pct": 100.0,
        },
        traceability={
            "param_count": make_raw_ref("x.json", "p"),
            "decode_only_gflops_lower_bound": make_raw_ref("x.json", "lb"),
            "acpl_cp": make_raw_ref("x.json", "a"),
            "constrained_acpl_cp": make_raw_ref("x.json", "ca"),
            "elo_nodes1": make_raw_ref("x.json", "e"),
            "localization.localized_fraction_pct": make_raw_ref("x.json", "lf"),
            "localization.causal_effect_pct": make_raw_ref("x.json", "ce"),
            "localization.cot_sabotage_flip_pct": make_raw_ref("x.json", "sab"),
        },
    )
    cand_row = build_track_comparison_row(
        row_id="cand_t2",
        track="track2_silent_latent",
        model_family="LoopChess-1M",
        checkpoint_label="Cand Loop-1M",
        reasoning_mode="silent_latent_recurrence",
        decoding_mode="legal_masked",
        loops_r=8,
        mcts_nodes=1,
        metrics={
            "param_count": 1_000_000,
            "flops_per_move_gflops": 0.5,
            "acpl_cp": 36.0,
            "elo_nodes1": 2100.0,
            "elo_mcts256": 2700.0,
            "elo_nodes1_ci95": [2040.0, 2160.0],
        },
        localization={
            "localized_fraction_pct": 12.5,
            "causal_effect_pct": 85.0,
        },
        traceability={
            "param_count": make_raw_ref("y.json", "p"),
            "flops_per_move_gflops": make_raw_ref("y.json", "f"),
            "acpl_cp": make_raw_ref("y.json", "a"),
            "elo_nodes1": make_raw_ref("y.json", "e1"),
            "elo_mcts256": make_raw_ref("y.json", "e256"),
            "localization.localized_fraction_pct": make_raw_ref("y.json", "lf"),
            "localization.causal_effect_pct": make_raw_ref("y.json", "ce"),
        },
    )
    return ref_row, cand_row


def test_build_track_comparison_row_validation() -> None:
    ref_row, cand_row = _sample_ref_and_cand_rows()
    assert set(TRACKED_METRIC_FIELDS).issubset(ref_row["metrics"].keys())
    assert set(TRACKED_LOCALIZATION_FIELDS).issubset(cand_row["localization"].keys())
    assert cand_row["metrics"]["elo_nodes1_ci95"] == [2040.0, 2160.0]

    with pytest.raises(ValueError, match="row_id"):
        build_track_comparison_row(
            row_id=" ",
            track="track1_explicit_cot",
            model_family="m",
            checkpoint_label="c",
            reasoning_mode="r",
            decoding_mode="d",
        )
    with pytest.raises(ValueError, match="track must be one of"):
        build_track_comparison_row(
            row_id="bad_track",
            track="track3",
            model_family="m",
            checkpoint_label="c",
            reasoning_mode="r",
            decoding_mode="d",
        )
    with pytest.raises(ValueError, match="requires an explicit traceability entry"):
        build_track_comparison_row(
            row_id="missing_metric_trace",
            track="track1_explicit_cot",
            model_family="m",
            checkpoint_label="c",
            reasoning_mode="r",
            decoding_mode="d",
            metrics={"param_count": 100},
        )
    with pytest.raises(ValueError, match="localization field"):
        build_track_comparison_row(
            row_id="missing_loc_trace",
            track="track2_silent_latent",
            model_family="m",
            checkpoint_label="c",
            reasoning_mode="r",
            decoding_mode="d",
            localization={"pv_macro_auroc": 0.75},
        )


def test_compute_efficiency_ratios_complete_and_sparse() -> None:
    ref_row, cand_row = _sample_ref_and_cand_rows()
    ratios = compute_efficiency_ratios(ref_row, cand_row, baseline_acpl_cp=460.0)
    assert ratios["param_compression_ratio"] == pytest.approx(4000.0)
    assert ratios["flops_per_move_ratio_measured"] is None
    assert ratios["flops_per_move_ratio_decode_lower_bound"] == pytest.approx(1000.0)
    assert ratios["elo_per_m_params_reference"] == pytest.approx(0.085)
    assert ratios["elo_per_m_params_candidate"] == pytest.approx(2100.0)
    assert ratios["elo_per_m_params_ratio"] == pytest.approx(2100.0 / 0.085, rel=1e-3)
    assert ratios["elo_mcts256_per_m_params_candidate"] == pytest.approx(2700.0)
    assert ratios["acpl_improvement_cp_ref_minus_cand"] == pytest.approx(324.0)
    assert ratios["acpl_improvement_per_log10_param_candidate"] == pytest.approx(
        (460.0 - 36.0) / 6.0, rel=1e-4
    )
    assert ratios["localization_sparsity_reference"]["concentration_index"] == pytest.approx(24.0)
    assert ratios["localization_sparsity_candidate"]["concentration_index"] == pytest.approx(6.8)
    assert ratios["localization_sparsity_candidate"]["sparsity_complement"] == pytest.approx(0.875)

    # Track 2 vs Track 2 with measured FLOPs
    cand2 = build_track_comparison_row(
        row_id="cand_t2_b",
        track="track2_silent_latent",
        model_family="LoopChess-50M",
        checkpoint_label="Loop-50M",
        reasoning_mode="silent_latent_recurrence",
        decoding_mode="legal_masked",
        metrics={"param_count": 40_000_000, "flops_per_move_gflops": 20.0},
        traceability={
            "param_count": make_raw_ref("z.json", "p"),
            "flops_per_move_gflops": make_raw_ref("z.json", "f"),
        },
    )
    t2_ratios = compute_efficiency_ratios(cand2, cand_row)
    assert t2_ratios["flops_per_move_ratio_measured"] == pytest.approx(40.0)
    assert t2_ratios["elo_per_m_params_reference"] is None
    assert t2_ratios["localization_sparsity_reference"]["concentration_index"] is None


def test_validate_traceability_manifest_on_disk_pass_and_failure_modes(tmp_path: Path) -> None:
    (tmp_path / "data.json").write_text(
        json.dumps({"params": "4B", "rate": 0.75, "bad_str": "abc", "n": 10}),
        encoding="utf-8",
    )
    (tmp_path / "BENCH.md").write_text("# Bench\n", encoding="utf-8")

    good_row = build_track_comparison_row(
        row_id="good",
        track="track1_explicit_cot",
        model_family="M",
        checkpoint_label="C",
        reasoning_mode="r",
        decoding_mode="d",
        metrics={
            "param_count": 4_000_000_000,
            "legal_rate_pct": 75.0,
            "acpl_cp": 20.0,
            "latency_ms_per_move": 12.5,
        },
        traceability={
            "param_count": make_raw_ref("data.json", "params"),
            "legal_rate_pct": make_raw_ref("data.json", "rate", scale=100.0),
            "acpl_cp": make_derived_ref([make_raw_ref("data.json", "n")], formula="n * 2"),
            "latency_ms_per_move": make_doc_ref("BENCH.md", "§1"),
            "elo_mcts256": make_unmeasured_ref("not_applicable", note="N/A"),
        },
    )
    rep = validate_traceability_manifest([good_row], repo_root=tmp_path, verify_on_disk=True)
    assert rep["passed"] is True
    assert rep["raw_json_cells"] == 2
    assert rep["derived_cells"] == 1
    assert rep["audited_doc_cells"] == 1
    assert rep["not_applicable_cells"] == 1
    assert rep["verified_on_disk_refs"] == 4

    # Structural-only validation without disk access
    rep_nodisk = validate_traceability_manifest([good_row], verify_on_disk=False)
    assert rep_nodisk["passed"] is True and rep_nodisk["verified_on_disk_refs"] == 0

    # Inject multiple traceability failure modes to test every branch
    bad_row = json.loads(json.dumps(good_row))
    bad_row["row_id"] = "bad"
    bad_row["metrics"]["legal_rate_pct"] = 99.0  # mismatch vs 75.0
    bad_row["metrics"]["bundle_mib"] = 1.0
    bad_row["traceability"]["bundle_mib"] = make_raw_ref("data.json", "bad_str")  # non-numeric
    bad_row["metrics"]["puzzle_elo"] = 1500.0
    bad_row["traceability"]["puzzle_elo"] = make_raw_ref("missing.json", "k")  # missing file
    bad_row["metrics"]["puzzle_solve_pct"] = 50.0
    bad_row["traceability"]["puzzle_solve_pct"] = {
        "source_type": "raw_json",
        "path": "",
        "key": "k",
    }
    bad_row["metrics"]["mar_50cp_pct"] = 50.0
    bad_row["traceability"]["mar_50cp_pct"] = {
        "source_type": "raw_json",
        "path": "data.json",
        "key": "",
    }
    bad_row["metrics"]["exact_best_move_pct"] = 10.0
    bad_row["traceability"]["exact_best_move_pct"] = {
        "source_type": "derived_from_raw_json",
        "parent_refs": [],
    }
    bad_row["metrics"]["blunder_rate_100cp_pct"] = 5.0
    bad_row["traceability"]["blunder_rate_100cp_pct"] = {
        "source_type": "derived_from_raw_json",
        "parent_refs": [{"source_type": "audited_doc_table", "path": "BENCH.md", "key": "§1"}],
    }
    bad_row["metrics"]["wdl_brier_3class"] = 0.3
    bad_row["traceability"]["wdl_brier_3class"] = {
        "source_type": "audited_doc_table",
        "path": "NOPE.md",
        "key": "x",
    }
    bad_row["metrics"]["elo_nodes1"] = 1200.0
    bad_row["traceability"]["elo_nodes1"] = {
        "source_type": "audited_doc_table",
        "path": "",
        "key": "",
    }
    bad_row["metrics"]["flops_per_move_gflops"] = 1.2
    bad_row["traceability"]["flops_per_move_gflops"] = make_unmeasured_ref("not_measured")
    bad_row["traceability"]["analytical_gflops_per_move"] = make_raw_ref(
        "data.json", "n"
    )  # None with raw_json
    bad_row["traceability"]["constrained_acpl_cp"] = {"source_type": "bogus"}
    del bad_row["traceability"]["constrained_legal_rate_pct"]

    bad_rep = validate_traceability_manifest([bad_row], repo_root=tmp_path, verify_on_disk=True)
    assert bad_rep["passed"] is False
    assert bad_rep["error_count"] >= 12


@pytest.mark.skipif(
    not (
        REPO_ROOT / "results" / "phase15_interp18" / "interp18a_bench200_platonic_nodes1.json"
    ).is_file(),
    reason="Requires local gitignored results/ artifacts (not tracked in CI)",
)
def test_end_to_end_repo_ingestion_traceability_and_summary() -> None:
    rows, loc_synth = extract_harmonized_rows_from_repo(REPO_ROOT)
    assert len(rows) == 16

    trace_rep = validate_traceability_manifest(
        rows, repo_root=REPO_ROOT, verify_on_disk=True, tol=1e-3
    )
    assert trace_rep["passed"] is True, f"Traceability errors: {trace_rep['errors']}"
    assert trace_rep["raw_json_cells"] >= 100
    assert trace_rep["not_measured_cells"] > 0

    by_id = {r["row_id"]: r for r in rows}

    # Verify genuinely unmeasured v0 row is openly null
    v0 = by_id["t1_qwen25_3b_v0"]
    assert v0["metrics"]["param_count"] is None
    assert v0["metrics"]["acpl_cp"] is None
    assert v0["traceability"]["acpl_cp"]["source_type"] == "not_measured"

    # Verify key Track 1 numbers directly traced from web/data/blog_data.json
    e3b = by_id["t1_qwen3_4b_e3b_sharp_wdl"]
    assert e3b["metrics"]["legal_rate_pct"] == pytest.approx(76.5)
    assert e3b["metrics"]["constrained_acpl_cp"] == pytest.approx(361.94)
    assert e3b["metrics"]["elo_nodes1"] == pytest.approx(338.74)
    assert e3b["localization"]["cot_sabotage_flip_pct"] == pytest.approx(100.0)
    assert e3b["localization"]["localized_fraction_pct"] == pytest.approx(0.434, abs=1e-3)

    # Verify key Track 2 numbers on eval_benchmark_200.jsonl (SF 17.1 d=12)
    l1m = by_id["t2_loopchess_1m_fp32_r8"]
    assert l1m["metrics"]["param_count"] == 928291
    assert l1m["metrics"]["acpl_cp"] == pytest.approx(36.5)
    assert l1m["metrics"]["mar_50cp_pct"] == pytest.approx(85.0)
    assert l1m["metrics"]["elo_nodes1"] == pytest.approx(2103.03)
    assert l1m["metrics"]["elo_mcts256"] == pytest.approx(2694.37)

    l50 = by_id["t2_loopchess_50m_base_r8"]
    assert l50["metrics"]["param_count"] == 40821387
    assert l50["metrics"]["acpl_cp"] == pytest.approx(20.11)
    assert l50["metrics"]["mar_50cp_pct"] == pytest.approx(89.5)
    assert l50["metrics"]["elo_nodes1"] == pytest.approx(2291.21)
    assert l50["metrics"]["elo_mcts256"] == pytest.approx(2940.33)
    assert l50["localization"]["core_head_top8_cp_share_pct"] == pytest.approx(59.5214, abs=1e-3)
    assert l50["localization"]["core_head_top8_brier_share_pct"] == pytest.approx(65.9115, abs=1e-3)
    assert l50["localization"]["platonic_k4_gain_capture_pct"] == pytest.approx(66.67)

    pln12 = by_id["t2_loopchess_50m_pln_r12"]
    assert pln12["metrics"]["acpl_cp"] == pytest.approx(23.705)
    assert pln12["metrics"]["mar_50cp_pct"] == pytest.approx(85.5)
    assert pln12["localization"]["causal_effect_pct"] == pytest.approx(95.3488, abs=1e-3)

    dense = by_id["t2_dense_scale_50m"]
    assert dense["metrics"]["param_count"] == 58184842
    assert dense["metrics"]["acpl_cp"] == pytest.approx(28.235)
    assert dense["metrics"]["mar_50cp_pct"] == pytest.approx(87.0)
    assert dense["metrics"]["elo_nodes1"] == pytest.approx(2401.14)
    assert dense["metrics"]["elo_mcts256"] == pytest.approx(2892.18)

    # Pairwise ratios + summary + markdown rendering
    baseline_acpl = by_id["t1_qwen3_4b_base_think_off"]["metrics"]["constrained_acpl_cp"]
    pairwise = [
        compute_efficiency_ratios(e3b, l1m, baseline_acpl_cp=baseline_acpl),
        compute_efficiency_ratios(e3b, l50, baseline_acpl_cp=baseline_acpl),
        compute_efficiency_ratios(
            by_id["t1_qwen3_4b_e0_grpo_s2_think_on"], l50, baseline_acpl_cp=baseline_acpl
        ),
        compute_efficiency_ratios(l50, dense, baseline_acpl_cp=baseline_acpl),
    ]
    summary = build_interp23_summary(
        rows,
        pairwise,
        trace_rep,
        localization_synthesis=loc_synth,
        metadata={"test": True},
    )
    assert summary["traceability_audit"]["passed"] is True
    assert summary["row_counts"]["track1_explicit_cot"] == 7
    assert summary["row_counts"]["track2_silent_latent"] == 9
    assert summary["headline_comparisons"]["e3b_vs_loop1m"][
        "param_compression_ratio"
    ] == pytest.approx(4_000_000_000 / 928291, rel=1e-3)
    assert (
        summary["test_time_scaling_contrast"]["track1_think_off_to_on_bench200"][
            "strict_legal_delta_pp"
        ]
        == 20.0
    )
    assert (
        summary["test_time_scaling_contrast"]["track2_loop50m_r1_to_r8"][
            "bench200_sf16_top1_delta_pp"
        ]
        == 27.5
    )

    md = render_markdown_comparison_table(rows)
    assert "| Track | Model / Checkpoint |" in md
    assert "LoopChess-50M Base (40.82M, R=8, 52L eff.)" in md
    assert "Qwen2.5-3B-Instruct v0 (unmeasured legacy default)" in md
