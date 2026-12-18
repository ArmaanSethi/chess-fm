"""Comprehensive CPU unit tests for Option A extensions and cloud/TPU runners.

Covers:
1. ``chessfm.data_generation.phase_sampler`` — vertical flip, horizontal mirror,
   canonical symmetry leakage keys, and symmetry-aware ``verify_zero_leakage``.
2. ``chessfm.eval.bradley_terry`` — ``HIGH_ELO_ANCHOR_RATINGS``, preservation of
   ``DEFAULT_ANCHOR_RATINGS``, ``OpponentMatchResult.from_pentanomial``, and
   paired-cluster bootstrap variance reduction in ``estimate_bradley_terry_elo``.
3. ``scripts/kaggle_tpu_train.py`` — disk budget checks, TPU v5e-8 wall-time
   estimation, JAX train/export command builders, CLI parsing, and dry-run.
4. ``scripts/modal_train.py`` — AST verification plus stubbed execution of
   free-tier Starter helpers, ``build_pretrain_cmd``, ``pretrain_image``, and
   v2 task routing.
5. ``pyproject.toml`` — ``chessfm-uci`` script, optional extras (``pretrain``,
   ``engine``, ``tpu``), and ``fail_under = 80`` coverage gate.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest

from chessfm.data_generation.phase_sampler import (
    canonical_leakage_keys,
    horizontal_mirror_fen,
    normalize_board_fen,
    verify_zero_leakage,
    vertical_flip_fen,
)
from chessfm.eval.bradley_terry import (
    DEFAULT_ANCHOR_RATINGS,
    HIGH_ELO_ANCHOR_RATINGS,
    OpponentMatchResult,
    estimate_bradley_terry_elo,
    solve_bradley_terry_elo,
)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script_module(name: str, filename: str) -> types.ModuleType:
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kaggle_tpu_train = _load_script_module("kaggle_tpu_train_opt_a", "kaggle_tpu_train.py")


# ---------------------------------------------------------------------------
# 1. phase_sampler.py — symmetry transforms & leakage detection
# ---------------------------------------------------------------------------

SAMPLE_FENS = [
    # Standard starting position (all castling rights, no ep)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    # After 1. e4 with en-passant on rank 3
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    # Asymmetric castling rights + en-passant on rank 6
    "r3k2r/pppq1ppp/2np1n2/3Pp3/2B1P3/2N2N2/PPP2PPP/R2QK2R w Kq e6 1 9",
    # No castling rights, asymmetric middlegame
    "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 4 14",
    # Endgame with no castling rights, en-passant on a-file
    "8/5pk1/6p1/pP6/8/6P1/5PK1/3R3r w - a6 0 40",
]


class TestVerticalFlipFen:
    @pytest.mark.parametrize("fen", SAMPLE_FENS)
    def test_involution_and_matches_python_chess_mirror_oracle(self, fen: str) -> None:
        flipped = vertical_flip_fen(fen)
        assert vertical_flip_fen(flipped) == fen

        # Authoritative oracle: python-chess Board.mirror()
        oracle_board = chess.Board(fen).mirror()
        assert flipped == oracle_board.fen(en_passant="fen")

    def test_piece_case_color_castling_and_ep_swaps(self) -> None:
        # White to move, castling Kq -> Black to move, castling Qk (canonical KQkq order)
        fen = "r3k2r/8/8/3Pp3/8/8/8/R3K2R w Kq e6 3 17"
        flipped = vertical_flip_fen(fen)
        assert flipped == "r3k2r/8/8/8/3pP3/8/8/R3K2R b Qk e3 3 17"

        # Pure white castling KQ <-> pure black castling kq
        fen_kq = "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"
        assert vertical_flip_fen(fen_kq) == "r3k2r/8/8/8/8/8/8/4K3 b kq - 0 1"

        # 4-field FEN without move counters stays 4-field
        fen_4 = "4k3/8/8/8/4P3/8/8/4K3 b - e3"
        assert vertical_flip_fen(fen_4) == "4k3/8/8/4p3/8/8/8/4K3 w - e6"

    @pytest.mark.parametrize(
        ("bad_fen", "match"),
        [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq", "at least 4 fields"),
            ("8/8/8/8/8/8/8 w - - 0 1", "8 ranks"),
            ("8/8/8/8/8/8/8/8 x - - 0 1", "active color"),
            ("8/8/8/8/8/8/8/8 w - z3 0 1", "en-passant"),
            ("8/8/8/8/8/8/8/8 w - e9 0 1", "en-passant"),
            ("8/8/8/8/8/8/8/8 w - e 0 1", "en-passant"),
        ],
    )
    def test_invalid_fen_raises_value_error(self, bad_fen: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            vertical_flip_fen(bad_fen)


class TestHorizontalMirrorFen:
    @pytest.mark.parametrize("fen", SAMPLE_FENS)
    def test_involution(self, fen: str) -> None:
        mirrored = horizontal_mirror_fen(fen)
        assert horizontal_mirror_fen(mirrored) == fen

    def test_file_mirroring_ranks_and_all_ep_files(self) -> None:
        fen = "2rq1rk1/pp1bppbp/8/8/8/8/PPPQ2PP/2KR1B1R b - - 4 14"
        mirrored = horizontal_mirror_fen(fen)
        assert mirrored == "1kr1qr2/pbppb1pp/8/8/8/8/PP2QPPP/R1B1RK2 b - - 4 14"

        # Verify all 8 en-passant files mirror across a<->h, b<->g, c<->f, d<->e
        pairs = [("a", "h"), ("b", "g"), ("c", "f"), ("d", "e")]
        for f1, f2 in pairs:
            src = f"8/8/8/8/8/8/8/8 w - {f1}6 0 1"
            dst = f"8/8/8/8/8/8/8/8 w - {f2}6 0 1"
            assert horizontal_mirror_fen(src) == dst
            assert horizontal_mirror_fen(dst) == src

        # 4-field FEN stays 4-field
        fen_4 = "r3k3/8/8/8/8/8/8/4K2R w - a3"
        assert horizontal_mirror_fen(fen_4) == "3k3r/8/8/8/8/8/8/R2K4 w - h3"

    @pytest.mark.parametrize(
        ("bad_fen", "match"),
        [
            ("8/8/8/8/8/8/8/8 w -", "at least 4 fields"),
            ("8/8/8/8/8/8/8 w - - 0 1", "8 ranks"),
            ("8/8/8/8/8/8/8/8 w - i3 0 1", "en-passant"),
            ("8/8/8/8/8/8/8/8 w - a0 0 1", "en-passant"),
            ("8/8/8/8/8/8/8/8 w - a 0 1", "en-passant"),
        ],
    )
    def test_invalid_fen_raises_value_error(self, bad_fen: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            horizontal_mirror_fen(bad_fen)


class TestCanonicalLeakageKeysAndZeroLeakage:
    def test_canonical_leakage_keys_size_with_and_without_castling(self) -> None:
        # With castling rights -> 2 keys (base + vertical flip)
        with_castling = "r3k2r/pppq1ppp/2np1n2/3Pp3/2B1P3/2N2N2/PPP2PPP/R2QK2R w Kq e6 1 9"
        keys_castling = canonical_leakage_keys(with_castling)
        base_c = normalize_board_fen(with_castling)
        assert keys_castling == {base_c, vertical_flip_fen(base_c)}
        assert len(keys_castling) == 2

        # Without castling rights ("-") -> 4 keys for horizontally asymmetric position
        no_castling = "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 4 14"
        keys_no_castling = canonical_leakage_keys(no_castling)
        base_nc = normalize_board_fen(no_castling)
        vflip_nc = vertical_flip_fen(base_nc)
        assert keys_no_castling == {
            base_nc,
            vflip_nc,
            horizontal_mirror_fen(base_nc),
            horizontal_mirror_fen(vflip_nc),
        }
        assert len(keys_no_castling) == 4

        # Orbit closure: every member of the orbit generates the exact same key set
        for member in keys_no_castling:
            assert canonical_leakage_keys(member) == keys_no_castling

        # Move-counter invariance
        assert canonical_leakage_keys(no_castling.replace("4 14", "99 120")) == keys_no_castling

    def test_verify_zero_leakage_include_symmetries_false_vs_true(self) -> None:
        train_fen_castling = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        train_fen_nocastle = "2rq1rk1/pp1bppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R b - - 4 14"
        val_only_fen = "8/5pk1/6p1/8/8/6P1/5PK1/3R3r w - - 0 40"

        vflip_leak = vertical_flip_fen(train_fen_castling)
        hmirror_leak = horizontal_mirror_fen(train_fen_nocastle)
        both_leak = horizontal_mirror_fen(vertical_flip_fen(val_only_fen))

        # Default include_symmetries=False does NOT flag symmetry-transformed leaks
        report_exact = verify_zero_leakage(
            [train_fen_castling, train_fen_nocastle],
            [vflip_leak, val_only_fen],
            [hmirror_leak, both_leak],
            strict=True,
            include_symmetries=False,
        )
        assert report_exact["zero_leakage"] is True
        assert report_exact["total_overlap"] == 0

        # include_symmetries=True catches vertical flip (train/val), horizontal mirror
        # (train/test), and combined vertical+horizontal mirror (val/test).
        report_sym = verify_zero_leakage(
            [train_fen_castling, train_fen_nocastle],
            [vflip_leak, val_only_fen],
            [hmirror_leak, both_leak],
            strict=False,
            include_symmetries=True,
        )
        assert report_sym["zero_leakage"] is False
        assert report_sym["overlap_counts"] == {"train_val": 1, "train_test": 1, "val_test": 1}
        assert report_sym["total_overlap"] == 3

        # strict=True raises ValueError when symmetric leak is present
        with pytest.raises(ValueError, match="Position leakage detected"):
            verify_zero_leakage(
                [train_fen_castling],
                [vflip_leak],
                [],
                strict=True,
                include_symmetries=True,
            )

    def test_horizontal_mirror_not_flagged_when_castling_rights_exist(self) -> None:
        fen = "r3k2r/pppq1ppp/2np1n2/3Pp3/2B1P3/2N2N2/PPP2PPP/R2QK2R w Kq - 1 9"
        hmirrored = horizontal_mirror_fen(fen)
        report = verify_zero_leakage([fen], [hmirrored], [], strict=True, include_symmetries=True)
        assert report["zero_leakage"] is True
        assert report["total_overlap"] == 0


# ---------------------------------------------------------------------------
# 2. bradley_terry.py — high-Elo anchors & pentanomial paired bootstrap
# ---------------------------------------------------------------------------


class TestBradleyTerryOptionAExtensions:
    def test_high_elo_anchors_and_default_anchors_preserved(self) -> None:
        assert DEFAULT_ANCHOR_RATINGS == {
            "random": 200.0,
            "sf_skill_0": 800.0,
            "sf_skill_1": 950.0,
            "maia_1100": 1100.0,
            "sf_uci_1320": 1320.0,
        }
        assert HIGH_ELO_ANCHOR_RATINGS == {
            "sf19_uci_2000": 2000.0,
            "sf19_uci_2300": 2300.0,
            "sf19_uci_2545": 2545.0,
            "sf19_uci_2700": 2700.0,
            "sf19_uci_2850": 2850.0,
            "sf19_uci_3000": 3000.0,
            "sf19_uci_3190": 3190.0,
            "lc0_bt4_1node": 2950.0,
        }
        assert set(DEFAULT_ANCHOR_RATINGS).isdisjoint(set(HIGH_ELO_ANCHOR_RATINGS))

    def test_from_pentanomial_counts_scores_and_pair_outcomes(self) -> None:
        ll, ld, dd_wl, wd, ww = 3, 5, 12, 7, 4
        n_pairs = ll + ld + dd_wl + wd + ww
        res = OpponentMatchResult.from_pentanomial(
            "sf19_uci_2545",
            HIGH_ELO_ANCHOR_RATINGS["sf19_uci_2545"],
            ll=ll,
            ld=ld,
            dd_wl=dd_wl,
            wd=wd,
            ww=ww,
        )
        expected_score = 0.0 * ll + 0.5 * ld + 1.0 * dd_wl + 1.5 * wd + 2.0 * ww
        assert res.games == 2 * n_pairs
        assert res.score == pytest.approx(expected_score)
        assert res.score_rate == pytest.approx(expected_score / (2 * n_pairs))
        assert res.pair_outcomes is not None
        assert len(res.pair_outcomes) == n_pairs
        assert sum(res.pair_outcomes) == pytest.approx(expected_score)
        assert res.pair_outcomes.count(0.0) == ll
        assert res.pair_outcomes.count(0.5) == ld
        assert res.pair_outcomes.count(1.0) == dd_wl
        assert res.pair_outcomes.count(1.5) == wd
        assert res.pair_outcomes.count(2.0) == ww

        # Zero-pair edge case
        empty = OpponentMatchResult.from_pentanomial("sf19_uci_2000", 2000.0, 0, 0, 0, 0, 0)
        assert empty.games == 0
        assert empty.score == 0.0
        assert empty.pair_outcomes == ()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"ll": -1, "ld": 0, "dd_wl": 0, "wd": 0, "ww": 0},
            {"ll": 0, "ld": -2, "dd_wl": 0, "wd": 0, "ww": 0},
            {"ll": 0, "ld": 0, "dd_wl": -1, "wd": 0, "ww": 0},
            {"ll": 0, "ld": 0, "dd_wl": 0, "wd": -3, "ww": 0},
            {"ll": 0, "ld": 0, "dd_wl": 0, "wd": 0, "ww": -1},
            {"ll": True, "ld": 0, "dd_wl": 0, "wd": 0, "ww": 0},
            {"ll": 1.5, "ld": 0, "dd_wl": 0, "wd": 0, "ww": 0},
        ],
    )
    def test_from_pentanomial_validation_errors(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="non-negative integer"):
            OpponentMatchResult.from_pentanomial("sf19_uci_2545", 2545.0, **kwargs)

    @pytest.mark.parametrize("bad_pair", [(-0.5,), (2.5,), (float("nan"),), (float("inf"),)])
    def test_pair_outcomes_range_validation(self, bad_pair: tuple[float, ...]) -> None:
        with pytest.raises(ValueError, match=r"\[0\.0, 2\.0\]"):
            OpponentMatchResult("opp", 2500.0, (0.5, 0.5), pair_outcomes=bad_pair)

    def test_pentanomial_paired_bootstrap_tighter_ci_and_reproducibility(self) -> None:
        # 100 balanced pairs (every pair scores 1.0, e.g. 1-1 W+L on sharp openings):
        # paired-cluster bootstrap has zero variance across pairs -> std_error == 0.0.
        penta_balanced = [
            OpponentMatchResult.from_pentanomial(
                "sf19_uci_2545", 2545.0, ll=0, ld=0, dd_wl=100, wd=0, ww=0
            )
        ]
        iid_wl = [
            OpponentMatchResult.from_wdl("sf19_uci_2545", 2545.0, wins=100, draws=0, losses=100)
        ]

        # Identical point-estimate MLE
        elo_p, _, _ = solve_bradley_terry_elo(penta_balanced)
        elo_w, _, _ = solve_bradley_terry_elo(iid_wl)
        assert elo_p == pytest.approx(2545.0, abs=1e-6)
        assert elo_w == pytest.approx(2545.0, abs=1e-6)

        est_penta = estimate_bradley_terry_elo(penta_balanced, n_bootstrap=300, seed=7)
        est_iid = estimate_bradley_terry_elo(iid_wl, n_bootstrap=300, seed=7)
        assert est_penta.std_error == pytest.approx(0.0, abs=1e-9)
        assert est_penta.ci_low == pytest.approx(2545.0, abs=1e-6)
        assert est_penta.ci_high == pytest.approx(2545.0, abs=1e-6)
        assert est_iid.std_error > 10.0
        assert (est_penta.ci_high - est_penta.ci_low) < (est_iid.ci_high - est_iid.ci_low)

        # All-WW boundary regularization under paired-cluster bootstrap
        all_ww = [
            OpponentMatchResult.from_pentanomial(
                "sf19_uci_2000", 2000.0, ll=0, ld=0, dd_wl=0, wd=0, ww=10
            )
        ]
        est_ww = estimate_bradley_terry_elo(all_ww, n_bootstrap=50, seed=11)
        assert est_ww.regularized is True
        assert est_ww.bound_type == "lower"
        assert est_ww.elo > 2000.0

        # Multi-opponent high-Elo pentanomial pool: reproducibility with seed
        pool = [
            OpponentMatchResult.from_pentanomial(
                "sf19_uci_2300", HIGH_ELO_ANCHOR_RATINGS["sf19_uci_2300"], 1, 3, 10, 14, 22
            ),
            OpponentMatchResult.from_pentanomial(
                "sf19_uci_2545", HIGH_ELO_ANCHOR_RATINGS["sf19_uci_2545"], 4, 8, 22, 10, 6
            ),
            OpponentMatchResult.from_pentanomial(
                "sf19_uci_2700", HIGH_ELO_ANCHOR_RATINGS["sf19_uci_2700"], 14, 15, 15, 4, 2
            ),
        ]
        est_a = estimate_bradley_terry_elo(pool, n_bootstrap=250, seed=42)
        est_b = estimate_bradley_terry_elo(pool, n_bootstrap=250, seed=42)
        est_c = estimate_bradley_terry_elo(pool, n_bootstrap=250, seed=99)
        assert est_a == est_b
        assert est_a.elo == pytest.approx(est_c.elo)
        assert est_a.ci_low < est_a.elo < est_a.ci_high
        assert est_a.std_error > 0.0
        assert est_a.total_games == 300


# ---------------------------------------------------------------------------
# 3. scripts/kaggle_tpu_train.py
# ---------------------------------------------------------------------------


class TestKaggleTpuTrain:
    def test_check_kaggle_disk_budget(self, tmp_path: Path) -> None:
        missing_dir = tmp_path / "does_not_exist" / "nested"
        info_missing = kaggle_tpu_train.check_kaggle_disk_budget(missing_dir)
        assert info_missing["used_gb"] == 0.0
        assert info_missing["max_gb"] == pytest.approx(18.0)
        assert info_missing["within_budget"] is True
        assert info_missing["free_gb"] >= 0.0

        ckpt_dir = tmp_path / "ckpts"
        ckpt_dir.mkdir()
        (ckpt_dir / "weights.bin").write_bytes(b"\x00" * 4096)
        info_ok = kaggle_tpu_train.check_kaggle_disk_budget(ckpt_dir, max_gb=1.0)
        assert info_ok["within_budget"] is True
        assert info_ok["output_dir"] == str(ckpt_dir)

        # Tiny max_gb forces over-budget detection
        info_over = kaggle_tpu_train.check_kaggle_disk_budget(ckpt_dir, max_gb=1e-9)
        assert info_over["within_budget"] is False

        with pytest.raises(ValueError, match="max_gb must be positive"):
            kaggle_tpu_train.check_kaggle_disk_budget(ckpt_dir, max_gb=0.0)

    @pytest.mark.parametrize(
        ("preset", "positions", "expected_gflops", "expected_mfu"),
        [
            ("scale_50m", 520_000_000, 20.928, 0.40),
            ("loop_50m", 1_000_000_000, 50.10, 0.40),
            ("scale_150m", 1_000_000_000, 62.784, 0.45),
            ("loop_tiny_test", 10_000_000, 0.50, 0.25),
        ],
    )
    def test_estimate_tpu_v5e8_wall_hours(
        self,
        preset: str,
        positions: int,
        expected_gflops: float,
        expected_mfu: float,
    ) -> None:
        hours = kaggle_tpu_train.estimate_tpu_v5e8_wall_hours(preset, positions)
        expected = (positions * expected_gflops) / (1576.0 * expected_mfu * 1000.0) / 3600.0
        assert hours == pytest.approx(expected, rel=1e-9)

    def test_estimate_tpu_v5e8_wall_hours_edge_and_errors(self) -> None:
        assert kaggle_tpu_train.estimate_tpu_v5e8_wall_hours("scale_50m", 0) == 0.0
        with pytest.raises(ValueError, match="Unknown preset"):
            kaggle_tpu_train.estimate_tpu_v5e8_wall_hours("invalid_preset", 1000)
        with pytest.raises(ValueError, match="non-negative"):
            kaggle_tpu_train.estimate_tpu_v5e8_wall_hours("loop_50m", -1)

    def test_build_jax_train_cmd_and_validation(self) -> None:
        cmd = kaggle_tpu_train.build_jax_train_cmd(
            preset="loop_50m",
            r2_base_url="https://example.r2.dev/chesspos64",
            num_shards=8,
            steps=5000,
            batch_size=512,
            output_dir="/kaggle/working/ckpts",
            session_budget_hours=8.0,
            python_bin="python3",
        )
        assert cmd[:3] == ["python3", "-m", "chessfm.chess_transformer.jax_tpu.train_jax"]
        assert cmd[cmd.index("--preset") + 1] == "loop_50m"
        assert cmd[cmd.index("--num-shards") + 1] == "8"
        assert cmd[cmd.index("--steps") + 1] == "5000"
        assert cmd[cmd.index("--batch-size") + 1] == "512"
        assert cmd[cmd.index("--output-dir") + 1] == "/kaggle/working/ckpts"
        assert cmd[cmd.index("--session-budget-hours") + 1] == "8.0"
        assert cmd[cmd.index("--r2-base-url") + 1] == "https://example.r2.dev/chesspos64"

        cmd_no_r2 = kaggle_tpu_train.build_jax_train_cmd(preset="scale_50m", python_bin="python3")
        assert "--r2-base-url" not in cmd_no_r2

        with pytest.raises(ValueError, match="Unknown preset"):
            kaggle_tpu_train.build_jax_train_cmd(preset="nope")
        with pytest.raises(ValueError, match="num_shards"):
            kaggle_tpu_train.build_jax_train_cmd(num_shards=0)
        with pytest.raises(ValueError, match="steps"):
            kaggle_tpu_train.build_jax_train_cmd(steps=0)
        with pytest.raises(ValueError, match="batch_size"):
            kaggle_tpu_train.build_jax_train_cmd(batch_size=-4)
        with pytest.raises(ValueError, match="session_budget_hours"):
            kaggle_tpu_train.build_jax_train_cmd(session_budget_hours=0.0)

    def test_build_export_cmd(self) -> None:
        cmd_default = kaggle_tpu_train.build_export_cmd(
            preset="loop_50m",
            checkpoint_dir="/kaggle/working/checkpoints",
            python_bin="python3",
        )
        assert cmd_default[:3] == ["python3", "-m", "chessfm.chess_transformer.jax_tpu.train_jax"]
        assert cmd_default[cmd_default.index("--export-safetensors") + 1] == (
            "/kaggle/working/checkpoints/loop_50m.safetensors"
        )

        cmd_custom = kaggle_tpu_train.build_export_cmd(
            preset="scale_150m",
            checkpoint_dir="/tmp/ckpts",
            output_path="/tmp/out/custom.safetensors",
            python_bin="python3",
        )
        assert (
            cmd_custom[cmd_custom.index("--export-safetensors") + 1]
            == "/tmp/out/custom.safetensors"
        )

        with pytest.raises(ValueError, match="Unknown preset"):
            kaggle_tpu_train.build_export_cmd(preset="bad")

    def test_parse_args_and_main_dry_run(self, capsys: pytest.CaptureFixture[str]) -> None:
        defaults = kaggle_tpu_train.parse_args([])
        assert defaults.preset == "scale_50m"
        assert defaults.num_shards == 16
        assert defaults.steps == 10000
        assert defaults.batch_size == 1024
        assert defaults.output_dir == "/kaggle/working/checkpoints"
        assert defaults.session_budget_hours == pytest.approx(8.5)
        assert defaults.export_safetensors is False
        assert defaults.dry_run is False

        parsed = kaggle_tpu_train.parse_args(
            ["--preset", "loop_50m", "--export-safetensors", "--dry-run", "--steps", "200"]
        )
        assert parsed.preset == "loop_50m"
        assert parsed.export_safetensors is True
        assert parsed.dry_run is True
        assert parsed.steps == 200

        kaggle_tpu_train.main(["--preset", "loop_50m", "--dry-run"])
        out = capsys.readouterr().out
        assert "preset=loop_50m" in out
        assert "chessfm.chess_transformer.jax_tpu.train_jax" in out
        assert "--export-safetensors" not in out

        kaggle_tpu_train.main(["--preset", "loop_50m", "--export-safetensors", "--dry-run"])
        out_export = capsys.readouterr().out
        assert "--export-safetensors" in out_export
        assert "loop_50m.safetensors" in out_export

    def test_main_raises_when_over_disk_budget_non_dry_run(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            kaggle_tpu_train,
            "check_kaggle_disk_budget",
            lambda _out, max_gb=18.0: {
                "output_dir": str(tmp_path),
                "used_gb": 19.5,
                "max_gb": max_gb,
                "within_budget": False,
                "free_gb": 0.5,
            },
        )
        with pytest.raises(RuntimeError, match="exceeds Kaggle budget"):
            kaggle_tpu_train.main(["--preset", "scale_50m", "--output-dir", str(tmp_path)])


# ---------------------------------------------------------------------------
# 4. scripts/modal_train.py — AST & stubbed helper/routing checks
# ---------------------------------------------------------------------------


def _make_modal_stub() -> types.ModuleType:
    """Create a minimal in-memory ``modal`` stub for CPU testing of modal_train.py."""
    stub = types.ModuleType("modal")

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **_kwargs: Any) -> _FakeImage:
            return cls()

        def apt_install(self, *_args: Any, **_kwargs: Any) -> _FakeImage:
            return self

        def env(self, *_args: Any, **_kwargs: Any) -> _FakeImage:
            return self

        def pip_install(self, *_args: Any, **_kwargs: Any) -> _FakeImage:
            return self

        def run_commands(self, *_args: Any, **_kwargs: Any) -> _FakeImage:
            return self

        def add_local_dir(self, *_args: Any, **_kwargs: Any) -> _FakeImage:
            return self

    class _FakeSecret:
        @classmethod
        def from_dict(cls, data: dict[str, str]) -> dict[str, str]:
            return dict(data)

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str, **_kwargs: Any) -> _FakeVolume:
            inst = cls()
            inst.name = name
            return inst

        def commit(self) -> None:
            pass

    class _FakeRemoteFn:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.__name__ = fn.__name__

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

        def remote(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

    class _FakeApp:
        def __init__(self, name: str, **_kwargs: Any) -> None:
            self.name = name

        def function(self, **_kwargs: Any) -> Any:
            return lambda fn: _FakeRemoteFn(fn)

        def local_entrypoint(self, **_kwargs: Any) -> Any:
            return lambda fn: fn

    stub.Image = _FakeImage  # type: ignore[attr-defined]
    stub.Secret = _FakeSecret  # type: ignore[attr-defined]
    stub.Volume = _FakeVolume  # type: ignore[attr-defined]
    stub.App = _FakeApp  # type: ignore[attr-defined]
    return stub


class TestModalTrainOptionA:
    def _parse_modal_source(self) -> tuple[str, ast.Module]:
        source = (SCRIPTS_DIR / "modal_train.py").read_text(encoding="utf-8")
        tree = ast.parse(source, filename="scripts/modal_train.py")
        return source, tree

    def test_ast_contains_option_a_symbols_tasks_and_pretrain_image(self) -> None:
        source, tree = self._parse_modal_source()
        fn_defs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        for expected_fn in (
            "estimate_modal_free_tier_hours",
            "build_pretrain_cmd",
            "_exec_pretrain",
            "run_pretrain_l4",
            "run_pretrain_h100",
        ):
            assert expected_fn in fn_defs, f"Missing {expected_fn} in scripts/modal_train.py"

        # main() accepts --preset
        main_args = {arg.arg for arg in fn_defs["main"].args.args}
        assert "preset" in main_args

        # Module-level assignments include constants & pretrain_image
        assigned_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned_names.add(target.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assigned_names.add(node.target.id)

        for sym in (
            "MODAL_FREE_TIER_MONTHLY_USD",
            "MODAL_GPU_HOURLY_USD",
            "VALID_TASKS",
            "pretrain_image",
        ):
            assert sym in assigned_names, f"Missing module symbol {sym}"

        # String literals include new v2 tasks and pretrain_image packages
        strings = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        for literal in (
            "pretrain-chessformer",
            "pretrain-loopchess",
            "k5-speed-probe",
            "chessfm.chess_transformer.train",
            "safetensors>=0.4.0",
            "numpy>=1.26.0",
        ):
            assert literal in strings
        assert "pretrain_image" in source

    def test_pure_helpers_and_routing_with_stubbed_modal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "modal", _make_modal_stub())
        modal_mod = _load_script_module("modal_train_option_a_stubbed", "modal_train.py")

        assert modal_mod.MODAL_FREE_TIER_MONTHLY_USD == pytest.approx(30.0)
        assert modal_mod.MODAL_GPU_HOURLY_USD == {"l4": 1.12, "a100": 3.13, "h100": 4.58}
        for task in ("pretrain-chessformer", "pretrain-loopchess", "k5-speed-probe"):
            assert task in modal_mod.VALID_TASKS

        assert modal_mod.estimate_modal_free_tier_hours("l4") == pytest.approx(30.0 / 1.12)
        assert modal_mod.estimate_modal_free_tier_hours(" A100 ") == pytest.approx(30.0 / 3.13)
        assert modal_mod.estimate_modal_free_tier_hours("h100", 45.8) == pytest.approx(10.0)
        assert modal_mod.estimate_modal_free_tier_hours("l4", 0.0) == 0.0

        with pytest.raises(ValueError, match="Unknown Modal GPU tier"):
            modal_mod.estimate_modal_free_tier_hours("t4")
        with pytest.raises(ValueError, match="non-negative"):
            modal_mod.estimate_modal_free_tier_hours("l4", -5.0)

        # build_pretrain_cmd
        cmd = modal_mod.build_pretrain_cmd(
            preset="loop_50m",
            data_dir="/vol/data/chesspos64",
            output_dir="/vol/checkpoints/loop",
            steps=250,
            batch_size=128,
            lr=1e-3,
            looped=True,
            speed_probe=True,
            python_bin="python",
        )
        assert cmd[:3] == ["python", "-m", "chessfm.chess_transformer.train"]
        assert cmd[cmd.index("--preset") + 1] == "loop_50m"
        assert cmd[cmd.index("--steps") + 1] == "250"
        assert cmd[cmd.index("--batch-size") + 1] == "128"
        assert math.isclose(float(cmd[cmd.index("--lr") + 1]), 1e-3)
        assert "--looped" in cmd
        assert "--speed-probe" in cmd

        cmd_dense = modal_mod.build_pretrain_cmd(python_bin="python")
        assert "--looped" not in cmd_dense
        assert "--speed-probe" not in cmd_dense

        # Cross-parser contract: every v2 Modal pretrain task command parses cleanly in train.py
        from chessfm.chess_transformer import train as pt_train
        from chessfm.chess_transformer.jax_tpu import train_jax

        for task_kwargs in (
            {"preset": "scale_50m", "steps": 50, "batch_size": 256, "looped": False},
            {"preset": "loop_50m", "steps": 100, "batch_size": 512, "looped": True},
            {
                "preset": "scale_30m",
                "steps": 10,
                "batch_size": 64,
                "lr": 3e-4,
                "speed_probe": True,
            },
        ):
            built = modal_mod.build_pretrain_cmd(**task_kwargs, python_bin="python")
            parsed = pt_train.parse_args(built[3:])
            assert parsed.preset == task_kwargs["preset"]
            assert parsed.total_steps == task_kwargs["steps"]
            assert parsed.batch_size == task_kwargs["batch_size"]
            assert parsed.looped_mode is bool(task_kwargs.get("looped", False))
            assert parsed.speed_probe is bool(task_kwargs.get("speed_probe", False))

        # Cross-parser contract: Kaggle TPU train & export commands parse cleanly in train_jax.py
        jax_cmd = kaggle_tpu_train.build_jax_train_cmd(
            preset="scale_50m",
            r2_base_url="https://example.r2.dev/v2_156m",
            num_shards=16,
            steps=100,
            batch_size=1024,
            output_dir="/kaggle/working/checkpoints",
            session_budget_hours=8.5,
            python_bin="python3",
        )
        parsed_jax = train_jax.parse_args(jax_cmd[3:])
        assert parsed_jax.preset == "scale_50m"
        assert parsed_jax.total_steps == 100
        assert parsed_jax.global_batch_size == 1024
        assert parsed_jax.session_budget_hours == pytest.approx(8.5)
        assert len(parsed_jax.shard_urls) == 16
        assert parsed_jax.shard_urls[0] == "https://example.r2.dev/v2_156m/shard_000.bin"

        export_cmd = kaggle_tpu_train.build_export_cmd(
            preset="loop_50m",
            checkpoint_dir="/kaggle/working/checkpoints",
            python_bin="python3",
        )
        parsed_export = train_jax.parse_args(export_cmd[3:])
        assert parsed_export.preset == "loop_50m"
        assert (
            parsed_export.export_safetensors == "/kaggle/working/checkpoints/loop_50m.safetensors"
        )

        with pytest.raises(ValueError, match="steps"):
            modal_mod.build_pretrain_cmd(steps=0)
        with pytest.raises(ValueError, match="batch_size"):
            modal_mod.build_pretrain_cmd(batch_size=0)
        with pytest.raises(ValueError, match="lr"):
            modal_mod.build_pretrain_cmd(lr=0.0)

        # Verify main() routing for L4 and H100 pretrain tasks + A100 rejection
        captured: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            modal_mod.run_pretrain_l4,
            "remote",
            lambda **kw: captured.append(("l4", kw)) or "/vol/checkpoints/out_l4",
        )
        monkeypatch.setattr(
            modal_mod.run_pretrain_h100,
            "remote",
            lambda **kw: captured.append(("h100", kw)) or "/vol/checkpoints/out_h100",
        )

        modal_mod.main(task="pretrain-chessformer", gpu="l4", steps=50)
        modal_mod.main(task="pretrain-loopchess", gpu="h100", steps=100)
        modal_mod.main(task="k5-speed-probe", gpu="h100", steps=10)

        assert captured[0][0] == "l4"
        assert captured[0][1]["preset"] == "scale_50m"
        assert captured[0][1]["looped"] is False
        assert captured[0][1]["speed_probe"] is False
        assert captured[0][1]["batch_size"] == 256

        assert captured[1][0] == "h100"
        assert captured[1][1]["preset"] == "loop_50m"
        assert captured[1][1]["looped"] is True
        assert captured[1][1]["speed_probe"] is False
        assert captured[1][1]["batch_size"] == 512

        assert captured[2][0] == "h100"
        assert captured[2][1]["speed_probe"] is True
        assert captured[2][1]["looped"] is False

        with pytest.raises(ValueError, match="--gpu a100 is only supported"):
            modal_mod.main(task="pretrain-chessformer", gpu="a100")


# ---------------------------------------------------------------------------
# 5. pyproject.toml — scripts, extras, and coverage gate
# ---------------------------------------------------------------------------


class TestPyprojectOptionAConfig:
    def test_scripts_optional_extras_and_coverage_gate(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        # Console scripts: chessfm-uci added and all 9 existing scripts preserved
        scripts = data["project"]["scripts"]
        assert scripts["chessfm-uci"] == "chessfm.engine.uci:main"
        for existing in (
            "chessfm-convert",
            "chessfm-generate-data",
            "chessfm-distill-teacher",
            "chessfm-fetch-fens",
            "chessfm-train-sft",
            "chessfm-train-grpo",
            "chessfm-evaluate",
            "chessfm-coach",
            "chessfm-eval-suite",
        ):
            assert existing in scripts

        # Optional extras: [pretrain], [engine], [tpu]
        extras = data["project"]["optional-dependencies"]
        assert any(dep.startswith("safetensors") for dep in extras["pretrain"])
        assert any(dep.startswith("numpy") for dep in extras["pretrain"])
        assert any(dep.startswith("onnx>=") or dep == "onnx" for dep in extras["engine"])
        assert any(dep.startswith("onnxruntime") for dep in extras["engine"])
        assert any(dep.startswith("jax[tpu]") for dep in extras["tpu"])
        assert any(dep.startswith("flax") for dep in extras["tpu"])
        assert any(dep.startswith("optax") for dep in extras["tpu"])
        assert any(dep.startswith("safetensors") for dep in extras["tpu"])

        # Coverage gate preserved at fail_under = 80
        assert data["tool"]["coverage"]["report"]["fail_under"] == 80
        omit_list = data["tool"]["coverage"]["run"]["omit"]
        assert "*/chessfm/chess_transformer/train.py" in omit_list
        assert "*/chessfm/chess_transformer/jax_tpu/train_jax.py" in omit_list


class TestPackLichessShardsAndKaggleDataDir:
    def test_fast_encode_matches_reference_and_packs_gate_d2_shard(self, tmp_path: Path) -> None:
        pack_mod = _load_script_module(
            "pack_lichess_shards", REPO_ROOT / "scripts" / "pack_lichess_shards.py"
        )
        from chessfm.chess_transformer.data import (
            CHESSPOS64_DTYPE,
            encode_position_to_chesspos64,
            validate_shard,
        )

        rows = [
            {
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "line": "e2e4 e7e5 g1f3 b8c6",
                "depth": 22,
                "knodes": 1000,
                "cp": 35,
                "mate": None,
            },
            # Duplicate FEN with higher depth should win
            {
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "line": "d2d4 d7d5 c2c4",
                "depth": 38,
                "knodes": 5000,
                "cp": 42,
                "mate": None,
            },
            # Black to move with mate score
            {
                "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                "line": "c7c5 g1f3 d7d6",
                "depth": 30,
                "knodes": 2000,
                "cp": None,
                "mate": -3,
            },
        ]

        # Direct bit-exact parity on board/meta/ep/target/pv vs python-chess oracle
        out = np.zeros(1, dtype=CHESSPOS64_DTYPE)
        assert pack_mod.fast_encode_lichess_row(rows[2], out, 0) is True
        ref = encode_position_to_chesspos64(
            rows[2]["fen"], "c7c5", cp_eval=-10000, pv_moves=["g1f3", "d7d6"], depth=30
        )
        assert np.array_equal(out["board_nibbles"][0], ref["board_nibbles"][0])
        assert int(out["meta_flags"][0]) == int(ref["meta_flags"][0])
        assert int(out["ep_square"][0]) == int(ref["ep_square"][0])
        assert int(out["target_move"][0]) == int(ref["target_move"][0])
        assert np.array_equal(out["pv_moves"][0], ref["pv_moves"][0])
        assert (
            int(out["cp_eval"][0]) == 10000
        )  # Black to move, mate=-3 -> White losing -> Black +10000

        summary = pack_mod.pack_rows_to_shards(
            rows, tmp_path, max_positions=10, shard_size=10, min_depth=10
        )
        assert summary["all_valid"] is True
        assert summary["total_positions"] == 2
        assert summary["num_shards"] == 1
        assert validate_shard(tmp_path / "shard_000.bin")["valid"] is True

        cmd = pack_mod.upload_to_kaggle_dataset(
            tmp_path, "example-user/chessfm-chesspos64-156m", dry_run=True
        )
        assert cmd[:3] == ["kaggle", "datasets", "create"]
        assert (tmp_path / "dataset-metadata.json").is_file()

    def test_kaggle_tpu_runner_data_dir_and_looped(self) -> None:
        mod = _load_script_module(
            "kaggle_tpu_train_dd", REPO_ROOT / "scripts" / "kaggle_tpu_train.py"
        )
        cmd = mod.build_jax_train_cmd(
            preset="loop_50m",
            data_dir="/kaggle/input/chessfm-chesspos64-156m",
            steps=488000,
            batch_size=2048,
            checkpoint_path="/kaggle/input/prev/latest.safetensors",
        )
        assert "--data-dir" in cmd
        assert "/kaggle/input/chessfm-chesspos64-156m" in cmd
        assert "--looped" in cmd
        assert "--checkpoint-path" in cmd

    def test_modal_pack_shards_cmd_builder(self) -> None:
        pytest.importorskip("modal")
        modal_mod = _load_script_module(
            "modal_train_pack", REPO_ROOT / "scripts" / "modal_train.py"
        )
        assert "pack-shards" in modal_mod.VALID_TASKS
        cmd = modal_mod.build_pack_shards_cmd(
            output_dir="/vol/data/chesspos64",
            max_positions=156_000_000,
            shard_size=1_000_000,
            parquet_start=0,
            parquet_end=4,
            kaggle_dataset="example-user/chessfm-chesspos64-156m",
            upload_kaggle=True,
        )
        assert "scripts/pack_lichess_shards.py" in cmd
        assert "--upload-kaggle" in cmd
        assert "--parquet-end" in cmd
        assert "4" in cmd
        with pytest.raises(ValueError, match="kaggle_dataset"):
            modal_mod.build_pack_shards_cmd(upload_kaggle=True, kaggle_dataset="")

    def test_parallel_parquet_packer_parity_single_validate_cleanup_quota_and_val_shard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fixes B2-B6: parallel row-group pack matches fast_encode bit-for-bit, validates once, cleans temp files, balances quota, and packs val_shard.bin."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        from chessfm.chess_transformer import data as data_mod
        from chessfm.chess_transformer.data import CHESSPOS64_DTYPE, validate_shard

        monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
        import importlib

        pack_mod = importlib.import_module("pack_lichess_shards")

        # Build 2 synthetic multi-row-group Parquet files + 1 held-out validation Parquet file
        fens_a = [
            # Duplicate FEN: higher depth=35 must win over depth=20
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "e2e4 e7e5",
                20,
                100,
                30,
                None,
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "d2d4 d7d5",
                35,
                900,
                40,
                None,
            ),
            # Below min_depth=10 -> must be filtered out in C++
            ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", 8, 50, 10, None),
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                "c7c5 g1f3",
                28,
                800,
                None,
                -3,
            ),
        ]
        fens_b = [
            (
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
                "g1f3 d7d6",
                24,
                500,
                25,
                None,
            ),
            (
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                "d7d6 d2d4",
                26,
                600,
                -15,
                None,
            ),
            (
                "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",
                "d2d4 c5d4",
                30,
                700,
                35,
                None,
            ),
            (
                "rnbqkbnr/pp2pppp/3p4/8/3pP3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 4",
                "f3d4 g8f6",
                32,
                900,
                45,
                None,
            ),
        ]
        # Held-out val file includes an exact vertical-flip duplicate to verify Gate D1 dedup
        fens_val = [
            ("8/5pk1/6p1/8/3K4/8/5P2/8 w - - 0 40", "d4d5 g7f6", 25, 400, 15, None),
            # Vertical flip of the exact position above (colors swapped, ranks mirrored) -> must dedup
            ("8/5p2/8/3k4/8/6P1/5PK1/8 b - - 0 40", "d5d4 g2f3", 22, 300, -15, None),
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e4 e8d7", 30, 600, 120, None),
        ]

        def _write_multi_rg_parquet(path: Path, rows: list[tuple[Any, ...]]) -> Path:
            schema = pa.schema(
                [
                    ("fen", pa.string()),
                    ("line", pa.string()),
                    ("depth", pa.uint8()),
                    ("knodes", pa.int32()),
                    ("cp", pa.int16()),
                    ("mate", pa.int8()),
                ]
            )
            with pq.ParquetWriter(str(path), schema) as writer:
                mid = max(1, len(rows) // 2)
                for chunk in (rows[:mid], rows[mid:]):
                    if not chunk:
                        continue
                    cols = list(zip(*chunk, strict=True))
                    tbl = pa.table(
                        {
                            "fen": pa.array(cols[0], type=pa.string()),
                            "line": pa.array(cols[1], type=pa.string()),
                            "depth": pa.array(cols[2], type=pa.uint8()),
                            "knodes": pa.array(cols[3], type=pa.int32()),
                            "cp": pa.array(cols[4], type=pa.int16()),
                            "mate": pa.array(cols[5], type=pa.int8()),
                        }
                    )
                    writer.write_table(tbl)
            return path

        pq_a = _write_multi_rg_parquet(tmp_path / "data_0000.parquet", fens_a)
        pq_b = _write_multi_rg_parquet(tmp_path / "data_0001.parquet", fens_b)
        pq_val = _write_multi_rg_parquet(tmp_path / "data_0019.parquet", fens_val)

        # Spy on validate_shard to verify Fix B4 (exactly 1 validate_shard call per shard!)
        validate_calls = 0
        orig_validate = data_mod.validate_shard

        def _counting_validate(path: Any) -> dict[str, Any]:
            nonlocal validate_calls
            validate_calls += 1
            return orig_validate(path)

        monkeypatch.setattr(data_mod, "validate_shard", _counting_validate)

        # Also test ephemeral cleanup via a simulated cache copy + downloader
        cache_dir = tmp_path / "pq_cache"
        cache_dir.mkdir()
        downloaded_copies: list[Path] = []

        def _fake_download(src_path: str) -> str:
            dst = cache_dir / Path(src_path).name
            dst.write_bytes(Path(src_path).read_bytes())
            downloaded_copies.append(dst)
            return str(dst)

        # File A yields only 2 unique rows while uniform quota is ceil(6/2)=3 -> remainder carries to File B (4 rows)!
        out_dir = tmp_path / "packed_parallel"
        summary = pack_mod.pack_parquet_files_parallel(
            [str(pq_a), str(pq_b)],
            out_dir,
            max_positions=6,
            shard_size=4,
            min_depth=10,
            workers=2,
            uniform_per_file=True,
            cleanup_parquet=True,
            cache_dir=str(cache_dir),
            downloader=_fake_download,
        )
        assert summary["all_valid"] is True
        assert summary["total_positions"] == 6
        assert summary["num_shards"] == 2
        assert summary["workers"] == 2
        # Fix B4: 2 shards -> validate_shard called EXACTLY twice (once inside write_shard_atomic per shard)
        assert validate_calls == 2
        # Fix B3: zero leftover temp Parquet files in cache_dir
        assert all(not p.exists() for p in downloaded_copies)

        # Bit-exact parity against single-threaded fast_encode_lichess_row
        packed_0 = np.fromfile(out_dir / "shard_000.bin", dtype=CHESSPOS64_DTYPE)
        packed_1 = np.fromfile(out_dir / "shard_001.bin", dtype=CHESSPOS64_DTYPE)
        packed_all = np.concatenate([packed_0, packed_1])
        expected_rows = [
            {
                "fen": fens_a[1][0],
                "line": fens_a[1][1],
                "depth": fens_a[1][2],
                "cp": fens_a[1][4],
                "mate": fens_a[1][5],
            },
            {
                "fen": fens_a[3][0],
                "line": fens_a[3][1],
                "depth": fens_a[3][2],
                "cp": fens_a[3][4],
                "mate": fens_a[3][5],
            },
            *[{"fen": r[0], "line": r[1], "depth": r[2], "cp": r[4], "mate": r[5]} for r in fens_b],
        ]
        ref_arr = np.zeros(len(expected_rows), dtype=CHESSPOS64_DTYPE)
        for i, row in enumerate(expected_rows):
            assert pack_mod.fast_encode_lichess_row(row, ref_arr, i) is True
        assert packed_all.tobytes() == ref_arr.tobytes()

        # Fix B6: held-out val_shard.bin deduplicates symmetry mirrors -> 2 unique positions
        val_dir = tmp_path / "val_out"
        val_manifest = pack_mod.pack_val_shard_from_parquet(
            pq_val, val_dir, val_positions=10, min_depth=10
        )
        assert val_manifest["valid"] is True
        assert val_manifest["num_records"] == 2
        assert validate_shard(val_dir / "val_shard.bin")["valid"] is True

    def test_modal_stage_ab_d_hardening_secrets_and_cli_contracts(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Fixes A4, B1, and Stage A/B/D Modal runners: images, secrets without leaking, CLI contracts."""
        source = (REPO_ROOT / "scripts" / "modal_train.py").read_text(encoding="utf-8")
        assert '"build-essential"' in source
        assert '"kaggle>=2.0.0"' in source
        assert '"onnxconverter-common"' in source
        assert "cpu=4.0" in source and "memory=16384" in source
        assert "cpu=8.0" in source and "memory=32768" in source

        monkeypatch.setitem(sys.modules, "modal", _make_modal_stub())
        modal_mod = _load_script_module("modal_train_stage_abd", "modal_train.py")

        # Fix B1: KAGGLE_API_TOKEN loads from fallback token file without printing token value
        fake_token_file = tmp_path / "access_token"
        secret_val = "KGAT_FAKE_TEST_TOKEN_DO_NOT_LOG"
        fake_token_file.write_text(f"{secret_val}\n", encoding="utf-8")
        secrets = modal_mod._build_runtime_secret_dict(env={}, kaggle_token_path=fake_token_file)
        assert secrets["KAGGLE_API_TOKEN"] == secret_val
        assert secrets["WANDB_DISABLED"] == "true"
        captured_io = capsys.readouterr()
        assert secret_val not in captured_io.out
        assert secret_val not in captured_io.err

        # Cross-parser contract: all new train.py flags from build_pretrain_cmd parse cleanly
        from chessfm.chess_transformer import train as pt_train

        pretrain_cmd = modal_mod.build_pretrain_cmd(
            preset="loop_50m",
            steps=200,
            batch_size=512,
            lr=3e-4,
            looped=True,
            speed_probe=True,
            compile_model=True,
            compile_mode="max-autotune-no-cudagraphs",
            optimizer="normuon",
            lr_muon=0.02,
            bias_type="smolgen_gab",
            loop_regime="huginn_dory",
            injection_type="dory_ngpt",
            num_loops=4,
            warmup_steps=10,
            cooldown_steps=20,
            val_dir="/vol/data/chesspos64_val",
            val_every=50,
            log_every=10,
            save_every=100,
            seed=123,
            precision="bf16",
            resume="/vol/checkpoints/step_0000100.pt",
            report_out="/vol/checkpoints/k5/speed_probe_report.json",
            warmup_probe_steps=15,
            export_safetensors="/vol/checkpoints/loop_50m.safetensors",
            python_bin="python",
        )
        parsed_pt = pt_train.parse_args(pretrain_cmd[3:])
        assert parsed_pt.compile_model is True
        assert parsed_pt.compile_mode == "max-autotune-no-cudagraphs"
        assert parsed_pt.optimizer == "normuon"
        assert parsed_pt.bias_type == "smolgen_gab"
        assert parsed_pt.loop_regime == "huginn_dory"
        assert parsed_pt.injection_type == "dory_ngpt"
        assert parsed_pt.num_loops == 4
        assert parsed_pt.val_dir == "/vol/data/chesspos64_val"
        assert parsed_pt.val_every == 50
        assert parsed_pt.resume == "/vol/checkpoints/step_0000100.pt"
        assert parsed_pt.report_out == "/vol/checkpoints/k5/speed_probe_report.json"
        assert parsed_pt.warmup_probe_steps == 15
        assert parsed_pt.export_safetensors == "/vol/checkpoints/loop_50m.safetensors"

        # Cross-parser contract: all new pack_lichess_shards.py flags parse cleanly
        pack_mod = _load_script_module(
            "pack_lichess_shards_cli", REPO_ROOT / "scripts" / "pack_lichess_shards.py"
        )
        pack_cmd = modal_mod.build_pack_shards_cmd(
            output_dir="/vol/data/chesspos64",
            max_positions=156_000_000,
            shard_size=1_000_000,
            workers=14,
            cache_dir="/tmp/pq_cache",
            cleanup_parquet=True,
            uniform_per_file=True,
            val_positions=100_000,
            val_dir="/vol/data/chesspos64_val",
            python_bin="python",
        )
        parsed_pack = pack_mod.parse_args(pack_cmd[2:])
        assert parsed_pack.workers == 14
        assert parsed_pack.cache_dir == "/tmp/pq_cache"
        assert parsed_pack.cleanup_parquet is True
        assert parsed_pack.uniform_per_file is True
        assert parsed_pack.val_positions == 100_000
        assert parsed_pack.val_dir == "/vol/data/chesspos64_val"

        # Stage D command builders match PROJECT.md Interface Contracts
        onnx_cmd = modal_mod.build_export_chessformer_onnx_cmd(
            checkpoint="/vol/checkpoints/loop_50m.safetensors",
            output_dir="/vol/exports/loop_50m_onnx",
            preset="loop_50m",
            looped=True,
            loop_regime="ouro_halt",
            quant="q4f16",
            verify_ort=True,
            report_out="/vol/exports/loop_50m_onnx/report.json",
            python_bin="python",
        )
        assert onnx_cmd[:3] == ["python", "-m", "chessfm.engine.export_onnx"]
        assert "--quant" in onnx_cmd and "q4f16" in onnx_cmd
        assert "--verify-ort" in onnx_cmd

        eval_cmd = modal_mod.build_v2_eval_interp_cmd(
            checkpoint="/vol/checkpoints/loop_50m.safetensors",
            output_dir="/vol/results/v2_eval",
            preset="loop_50m",
            looped=True,
            loop_regime="ouro_halt",
            loops="1,2,4,8,16,32,64",
            run_e7=True,
            run_interp=True,
            run_sf_match=True,
            sf_games=20,
            sf_elo=1500,
            python_bin="python",
        )
        assert eval_cmd[:2] == ["python", "scripts/run_v2_eval_and_interp.py"]
        assert (
            "--run-e7" in eval_cmd and "--run-interp" in eval_cmd and "--run-sf-match" in eval_cmd
        )

        # Routing verification for new tasks in main()
        routed: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            modal_mod.run_pretrain_batch_h100,
            "remote",
            lambda **kw: routed.append(("batch_h100", kw)) or [{"status": "ok"}],
        )
        monkeypatch.setattr(
            modal_mod.run_upload_kaggle,
            "remote",
            lambda **kw: routed.append(("upload_kaggle", kw)) or "ok",
        )
        monkeypatch.setattr(
            modal_mod.run_export_chessformer_onnx,
            "remote",
            lambda **kw: routed.append(("export_cf_onnx", kw)) or "/vol/exports/cf",
        )
        monkeypatch.setattr(
            modal_mod.run_v2_eval_interp_l4,
            "remote",
            lambda **kw: routed.append(("v2_eval_interp", kw)) or "/vol/results/v2",
        )

        modal_mod.main(task="pretrain-batch", gpu="h100", jobs_json='[["--speed-probe"]]')
        modal_mod.main(
            task="upload-kaggle",
            kaggle_dataset="example-user/chessfm-chesspos64-156m",
            dry_run=True,
        )
        modal_mod.main(
            task="export-chessformer-onnx",
            model="/vol/checkpoints/loop_50m.safetensors",
            preset="loop_50m",
            looped=True,
        )
        modal_mod.main(
            task="v2-eval-interp",
            model="/vol/checkpoints/loop_50m.safetensors",
            preset="loop_50m",
            looped=True,
        )
        assert [r[0] for r in routed] == [
            "batch_h100",
            "upload_kaggle",
            "export_cf_onnx",
            "v2_eval_interp",
        ]

    def test_packer_early_stop_prefetch_cleanup_and_local_val_guards(self, tmp_path: Path) -> None:
        """Early max_positions exit cleans prefetched Parquet; local-parquets+cleanup+val works."""
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")

        pack_mod = _load_script_module(
            "pack_lichess_shards_cleanup_guards", "pack_lichess_shards.py"
        )

        rows_0 = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "e2e4 e7e5 g1f3",
                20,
                1000,
                30,
                None,
            ),
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
                "e7e5 g1f3 b8c6",
                22,
                1200,
                -20,
                None,
            ),
            (
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
                "g1f3 b8c6 f1b5",
                24,
                1400,
                25,
                None,
            ),
        ]
        rows_1 = [
            (
                "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
                "f1b5 a7a6 b5a4",
                25,
                1500,
                35,
                None,
            ),
            (
                "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
                "b5a4 g8f6 e1g1",
                26,
                1600,
                40,
                None,
            ),
        ]

        def _write_pq(path: Path, rows: list[tuple[Any, ...]]) -> None:
            table = pa.table(
                {
                    "fen": [r[0] for r in rows],
                    "line": [r[1] for r in rows],
                    "depth": pa.array([r[2] for r in rows], type=pa.int32()),
                    "knodes": pa.array([r[3] for r in rows], type=pa.int64()),
                    "cp": pa.array([r[4] for r in rows], type=pa.int32()),
                    "mate": pa.array([r[5] for r in rows], type=pa.int32()),
                }
            )
            pq.write_table(table, path)

        src_0 = tmp_path / "src_0.parquet"
        src_1 = tmp_path / "src_1.parquet"
        src_2 = tmp_path / "src_2.parquet"
        _write_pq(src_0, rows_0)
        _write_pq(src_1, rows_1)
        _write_pq(src_2, rows_1)

        # 1. Early exit on max_positions=2 must clean up eagerly prefetched src_1 copy
        cache_dir = tmp_path / "dl_cache"
        cache_dir.mkdir()
        downloaded: list[Path] = []

        def _fake_dl(src: str) -> str:
            dst = cache_dir / Path(src).name
            dst.write_bytes(Path(src).read_bytes())
            downloaded.append(dst)
            return str(dst)

        out_early = tmp_path / "out_early"
        summary = pack_mod.pack_parquet_files_parallel(
            [str(src_0), str(src_1), str(src_2)],
            out_early,
            max_positions=2,
            shard_size=10,
            min_depth=10,
            workers=1,
            uniform_per_file=False,
            cleanup_parquet=True,
            cache_dir=str(cache_dir),
            downloader=_fake_dl,
        )
        assert summary["total_positions"] == 2
        assert list(cache_dir.glob("*.parquet")) == []
        assert all(not p.exists() for p in downloaded)

        # 2. Single --local-parquets + --cleanup-parquet + --val-positions must not crash or leak
        single_pq = tmp_path / "single_local.parquet"
        single_pq.write_bytes(src_0.read_bytes())
        out_single = tmp_path / "out_single"
        val_single = tmp_path / "val_single"
        res_single = pack_mod.main(
            [
                "--local-parquets",
                str(single_pq),
                "--output-dir",
                str(out_single),
                "--max-positions",
                "3",
                "--shard-size",
                "10",
                "--workers",
                "1",
                "--cleanup-parquet",
                "--val-positions",
                "2",
                "--val-dir",
                str(val_single),
            ]
        )
        assert res_single["total_positions"] == 3
        assert res_single["val_manifest"]["valid"] is True
        assert (val_single / "val_shard.bin").is_file()
        assert not single_pq.exists()

        # 3. Multi --local-parquets + --cleanup-parquet + --val-positions cleans BOTH train & val
        multi_a = tmp_path / "multi_a.parquet"
        multi_b = tmp_path / "multi_b.parquet"
        multi_a.write_bytes(src_0.read_bytes())
        multi_b.write_bytes(src_1.read_bytes())
        out_multi = tmp_path / "out_multi"
        val_multi = tmp_path / "val_multi"
        res_multi = pack_mod.main(
            [
                "--local-parquets",
                str(multi_a),
                str(multi_b),
                "--output-dir",
                str(out_multi),
                "--max-positions",
                "3",
                "--shard-size",
                "10",
                "--workers",
                "1",
                "--cleanup-parquet",
                "--val-positions",
                "2",
                "--val-dir",
                str(val_multi),
            ]
        )
        assert res_multi["total_positions"] == 3
        assert res_multi["val_manifest"]["valid"] is True
        assert (val_multi / "val_shard.bin").is_file()
        assert not multi_a.exists()
        assert not multi_b.exists()

    def test_start_shard_resume_aggregates_manifests_and_modal_cmd(self, tmp_path: Path) -> None:
        """Resuming with --start-shard writes new shard indices and aggregates prior manifests."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        pytest.importorskip("modal")
        pack_mod = _load_script_module("pack_lichess_shards_resume_test", "pack_lichess_shards.py")
        modal_mod = _load_script_module("modal_train_resume_test", "modal_train.py")

        cmd = modal_mod.build_pack_shards_cmd(
            output_dir="/vol/data/chesspos64",
            max_positions=27_000_000,
            shard_size=1_000_000,
            parquet_start=16,
            parquet_end=19,
            start_shard=129,
        )
        assert "--start-shard" in cmd
        assert cmd[cmd.index("--start-shard") + 1] == "129"

        rows = [
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "c7c5 g1f3",
                20,
                1000,
                20,
                None,
            ),
            (
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                "g1f3 d7d6",
                20,
                1000,
                25,
                None,
            ),
            (
                "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                "d7d6 d2d4",
                20,
                1000,
                15,
                None,
            ),
            (
                "rnbqkbnr/pp2pppp/3p4/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",
                "d2d4 c5d4",
                20,
                1000,
                30,
                None,
            ),
        ]
        pq_path = tmp_path / "resume_src.parquet"
        cols = list(zip(*rows, strict=True))
        tbl = pa.table(
            {
                "fen": pa.array(cols[0], type=pa.string()),
                "line": pa.array(cols[1], type=pa.string()),
                "depth": pa.array(cols[2], type=pa.uint8()),
                "knodes": pa.array(cols[3], type=pa.int32()),
                "cp": pa.array(cols[4], type=pa.int16()),
                "mate": pa.array(cols[5], type=pa.int8()),
            }
        )
        pq.write_table(tbl, str(pq_path))

        out_dir = tmp_path / "resume_out"
        s1 = pack_mod.main(
            [
                "--local-parquets",
                str(pq_path),
                "--output-dir",
                str(out_dir),
                "--max-positions",
                "2",
                "--shard-size",
                "2",
                "--workers",
                "1",
            ]
        )
        assert s1["num_shards"] == 1
        assert (out_dir / "shard_000.bin").is_file()

        s2 = pack_mod.main(
            [
                "--local-parquets",
                str(pq_path),
                "--output-dir",
                str(out_dir),
                "--max-positions",
                "2",
                "--shard-size",
                "2",
                "--start-shard",
                "1",
                "--workers",
                "1",
            ]
        )
        assert (out_dir / "shard_001.bin").is_file()
        assert s2["run_shards"] == 1
        assert s2["run_positions"] == 2
        assert s2["num_shards"] == 2
        assert s2["total_positions"] == 4
        assert s2["total_bytes"] == 4 * 64
        assert s2["all_valid"] is True


class TestStageDEnhancements:
    def test_e7_val_shard_extrapolation_dense_and_looped(self, tmp_path: Path) -> None:
        import torch

        from chessfm.chess_transformer.config import PRESETS
        from chessfm.chess_transformer.data import encode_position_to_chesspos64
        from chessfm.chess_transformer.looped_model import LoopChessTransformer
        from chessfm.chess_transformer.model import ChessTransformer

        eval_mod = _load_script_module("run_v2_eval_stage_d_test", "run_v2_eval_and_interp.py")

        recs = np.concatenate(
            [
                encode_position_to_chesspos64(
                    chess.STARTING_FEN,
                    "e2e4",
                    cp_eval=25,
                    wdl=(0.45, 0.35, 0.20),
                    depth=40,
                ),
                encode_position_to_chesspos64(
                    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                    "c7c5",
                    cp_eval=15,
                    wdl=(0.40, 0.35, 0.25),
                    depth=44,
                ),
            ]
        )
        shard_path = tmp_path / "val_shard.bin"
        recs.tofile(shard_path)

        dense_model = ChessTransformer(PRESETS["tiny_test"]).eval()
        dense_res = eval_mod.run_e7_val_shard_extrapolation(
            dense_model,
            shard_path,
            loops=[1, 2],
            device=torch.device("cpu"),
            max_positions=2,
            batch_size=2,
        )
        assert dense_res["num_evaluated_positions"] == 2
        assert dense_res["evaluated_loops"] == [1]
        assert dense_res["mean_search_depth"] == pytest.approx(42.0)
        assert dense_res["results_by_loop"]["1"]["mean_halt_depth"] is None

        loop_model = LoopChessTransformer(PRESETS["loop_tiny_test"]).eval()
        loop_res = eval_mod.run_e7_val_shard_extrapolation(
            loop_model,
            shard_path,
            loops=[1, 2, 4],
            device=torch.device("cpu"),
            max_positions=2,
            batch_size=2,
        )
        assert loop_res["evaluated_loops"] == [1, 2, 4]
        for r_key in ("1", "2", "4"):
            row = loop_res["results_by_loop"][r_key]
            assert 0.0 <= row["top1_acc"] <= 1.0
            assert row["mean_policy_nll"] > 0.0
            assert row["mean_halt_depth"] is not None
            assert 1.0 <= row["mean_halt_depth"] <= int(r_key)

    def test_multi_anchor_stockfish_match_pools_pentanomial_bt(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torch

        from chessfm.chess_transformer.config import PRESETS
        from chessfm.chess_transformer.model import ChessTransformer

        eval_mod = _load_script_module("run_v2_eval_sf_multi_test", "run_v2_eval_and_interp.py")

        def _fake_sf_match(model: Any, **kwargs: Any) -> dict[str, Any]:
            elo = int(kwargs["sf_elo"])
            out_dir = Path(kwargs["output_dir"])
            out_dir.mkdir(parents=True, exist_ok=True)
            pgn_path = out_dir / "stockfish_match.pgn"
            pgn_path.write_text("", encoding="utf-8")
            if elo == 1500:
                pent = {"LL": 0, "LD": 1, "WL_DD": 2, "WD": 3, "WW": 4}
                w, d, losses = 13, 4, 3
            else:
                pent = {"LL": 4, "LD": 3, "WL_DD": 2, "WD": 1, "WW": 0}
                w, d, losses = 3, 4, 13
            return {
                "stockfish_binary": "/usr/games/stockfish",
                "stockfish_id": "Stockfish 16",
                "requested_sf_elo": elo,
                "effective_sf_elo": elo,
                "model_nodes": 1,
                "model_loops": None,
                "num_pairs": 10,
                "total_games": 20,
                "wins": w,
                "draws": d,
                "losses": losses,
                "score": w + 0.5 * d,
                "score_rate": (w + 0.5 * d) / 20.0,
                "white_score": (w + 0.5 * d) / 2.0,
                "black_score": (w + 0.5 * d) / 2.0,
                "pentanomial": pent,
                "bradley_terry": {"elo": float(elo), "ci_low": elo - 50.0, "ci_high": elo + 50.0},
                "elapsed_sec": 1.0,
                "pgn_path": str(pgn_path),
                "games": [],
            }

        monkeypatch.setattr(eval_mod, "run_stockfish_match", _fake_sf_match)
        model = ChessTransformer(PRESETS["tiny_test"]).eval()
        pooled = eval_mod.run_multi_anchor_stockfish_match(
            model,
            output_dir=tmp_path,
            device=torch.device("cpu"),
            sf_elos=[1500, 2100],
            sf_games=20,
        )
        assert pooled["total_games"] == 40
        assert pooled["effective_sf_elos"] == [1500, 2100]
        assert len(pooled["per_anchor"]) == 2
        assert 1700.0 <= pooled["bradley_terry"]["elo"] <= 1900.0

    def test_modal_v2_eval_batch_and_gcp_script_dry_run(self) -> None:
        import subprocess

        pytest.importorskip("modal")
        modal_mod = _load_script_module("modal_train_stage_d_test", "modal_train.py")
        assert "v2-eval-batch" in modal_mod.VALID_TASKS

        gcp_script = SCRIPTS_DIR / "gcp_fastchess_eval.sh"
        assert gcp_script.is_file()
        proc = subprocess.run(
            ["bash", str(gcp_script), "--dry-run"],
            env={
                "PATH": "/usr/bin:/bin",
                "GCP_PROJECT": "example-project",
                "CHECKPOINT_URI": "gs://example-bucket/loop_50m.safetensors",
            },
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--provisioning-model=SPOT" in proc.stdout
        assert "--project=example-project" in proc.stdout
