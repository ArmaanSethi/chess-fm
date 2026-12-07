"""Unit and end-to-end CPU tests for scripts/run_v2_eval_and_interp.py."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess
import chess.engine
import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from chessfm.chess_transformer.board_encoding import encode_fen_mode0
from chessfm.chess_transformer.config import PRESETS
from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_v2_eval_and_interp.py"
EVAL_BENCHMARK_200 = REPO_ROOT / "data_generation" / "eval_benchmark_200.jsonl"


def _load_stage_d_module():
    spec = importlib.util.spec_from_file_location("run_v2_eval_and_interp", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage_d = _load_stage_d_module()


def _save_loop_checkpoint(
    tmp_path: Path, *, loop_regime: str = "ouro_halt", fmt: str = "safetensors", seed: int = 7
) -> tuple[Path, LoopChessTransformer]:
    torch.manual_seed(seed)
    cfg = replace(PRESETS["loop_tiny_test"], loop_regime=loop_regime)
    model = LoopChessTransformer(cfg).eval()
    if fmt == "safetensors":
        ckpt = tmp_path / f"loop_{loop_regime}.safetensors"
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(ckpt))
    else:
        ckpt = tmp_path / f"loop_{loop_regime}.pt"
        torch.save({"step": 10, "model_state_dict": model.state_dict()}, ckpt)
    return ckpt, model


def _save_dense_checkpoint(tmp_path: Path, *, seed: int = 11) -> tuple[Path, ChessTransformer]:
    torch.manual_seed(seed)
    model = ChessTransformer(PRESETS["tiny_test"]).eval()
    ckpt = tmp_path / "dense_tiny.safetensors"
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(ckpt))
    return ckpt, model


class TestStageDHelpersAndCLI:
    def test_parse_args_and_loop_list(self, tmp_path: Path) -> None:
        args = stage_d.parse_args(
            [
                "--checkpoint",
                str(tmp_path / "m.safetensors"),
                "--preset",
                "loop_50m",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--output-dir",
                str(tmp_path / "out"),
                "--eval-data",
                str(EVAL_BENCHMARK_200),
                "--loops",
                "1,2,4,8,16,32,64",
                "--run-e7",
                "--run-interp",
                "--run-sf-match",
                "--sf-games",
                "20",
                "--sf-elo",
                "1500",
                "--device",
                "cpu",
                "--ref-logits",
                str(tmp_path / "ref.json"),
            ]
        )
        assert args.preset == "loop_50m"
        assert args.looped is True
        assert args.loop_regime == "ouro_halt"
        assert args.run_e7 is True
        assert args.run_interp is True
        assert args.run_sf_match is True
        assert args.sf_games == 20
        assert args.sf_elo == 1500
        assert args.device == "cpu"

        assert stage_d.parse_loop_list("1, 2, 4, 2, 8") == [1, 2, 4, 8]
        with pytest.raises(ValueError, match=">= 1"):
            stage_d.parse_loop_list("0,2")
        with pytest.raises(ValueError, match="Empty"):
            stage_d.parse_loop_list(" , ")


class TestGateK6Parity:
    def test_gate_k6_with_matching_and_perturbed_ref_logits(self, tmp_path: Path) -> None:
        ckpt, model = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt", fmt="safetensors")
        fens = [
            chess.STARTING_FEN,
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        ]
        x = torch.from_numpy(
            torch.stack(
                [torch.from_numpy(encode_fen_mode0(f, flip_if_black=True)) for f in fens], dim=0
            ).numpy()
        ).float()

        with torch.inference_mode():
            out = model(x, num_loops=4)

        ref_ok = tmp_path / "ref_ok.json"
        ref_ok.write_text(
            json.dumps(
                {
                    "fens": fens,
                    "num_loops": 4,
                    "policy_logits": out["policy_logits"].tolist(),
                    "wdl_logits": out["wdl_logits"].tolist(),
                    "mlh": out["mlh"].tolist(),
                }
            ),
            encoding="utf-8",
        )

        res_ok = stage_d.run_gate_k6_check(
            model,
            checkpoint_path=ckpt,
            preset="loop_tiny_test",
            device=torch.device("cpu"),
            ref_logits_path=ref_ok,
        )
        assert res_ok["passed"] is True
        assert res_ok["ref_logits_checked"] is True
        assert res_ok["weights_finite"] is True
        assert res_ok["policy_kl"] < 1e-5
        assert res_ok["max_abs_diff"] < 1e-5
        assert res_ok["top1_agreement"] == 1.0

        # Perturbed logits fail Gate K6
        ref_bad = tmp_path / "ref_bad.json"
        bad_logits = (out["policy_logits"] + 5.0 * torch.randn_like(out["policy_logits"])).tolist()
        ref_bad.write_text(
            json.dumps({"fens": fens, "num_loops": 4, "policy_logits": bad_logits}),
            encoding="utf-8",
        )
        res_bad = stage_d.run_gate_k6_check(
            model,
            checkpoint_path=ckpt,
            preset="loop_tiny_test",
            device=torch.device("cpu"),
            ref_logits_path=ref_bad,
        )
        assert res_bad["passed"] is False
        assert res_bad["policy_kl"] >= 1e-5

    def test_gate_k6_jax_export_ref_logits_schema_with_input_tensor_and_numpy_seed(
        self, tmp_path: Path
    ) -> None:
        """Cross-stage contract: train_jax._export_ref_logits schema passes run_gate_k6_check."""
        ckpt, model = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt", fmt="safetensors")
        cfg = model.config
        x_np = (
            np.random.default_rng(2026)
            .standard_normal((2, 64, cfg.input_channels))
            .astype(np.float32)
        )
        with torch.inference_mode():
            out = model(torch.from_numpy(x_np), num_loops=int(cfg.default_loops))

        # 1. Full _export_ref_logits payload (with input_tensor + rng_backend + all heads)
        full_payload = {
            "seed": 2026,
            "rng_backend": "numpy",
            "preset": cfg.name,
            "looped": True,
            "loop_regime": cfg.loop_regime,
            "num_loops": int(cfg.default_loops),
            "input_shape": list(x_np.shape),
            "input_tensor": x_np.tolist(),
            "policy_logits": out["policy_logits"].numpy().astype(np.float32).tolist(),
            "wdl_logits": out["wdl_logits"].numpy().astype(np.float32).tolist(),
            "hl_gauss_logits": out["hl_gauss_logits"].numpy().astype(np.float32).tolist(),
            "mlh": out["mlh"].numpy().astype(np.float32).tolist(),
            "halt_probs": out["halt_probs"].numpy().astype(np.float32).tolist(),
        }
        ref_with_tensor = tmp_path / "ref_jax_with_tensor.json"
        ref_with_tensor.write_text(json.dumps(full_payload), encoding="utf-8")

        res_tensor = stage_d.run_gate_k6_check(
            model,
            checkpoint_path=ckpt,
            preset="loop_tiny_test",
            device=torch.device("cpu"),
            ref_logits_path=ref_with_tensor,
        )
        assert res_tensor["passed"] is True
        assert res_tensor["policy_kl"] < 1e-5
        assert res_tensor["max_abs_diff"] < 1e-5
        assert res_tensor["hl_gauss_max_abs_diff"] is not None
        assert res_tensor["hl_gauss_max_abs_diff"] < 1e-5
        assert res_tensor["halt_probs_max_abs_diff"] is not None
        assert res_tensor["halt_probs_max_abs_diff"] < 1e-5
        assert res_tensor["mlh_max_abs_diff"] is not None
        assert res_tensor["mlh_max_abs_diff"] < 1e-5
        assert res_tensor["top1_agreement"] == 1.0

        # 2. Seed-only payload with rng_backend="numpy" (no input_tensor)
        seed_only_payload = {k: v for k, v in full_payload.items() if k != "input_tensor"}
        ref_seed_only = tmp_path / "ref_jax_seed_only.json"
        ref_seed_only.write_text(json.dumps(seed_only_payload), encoding="utf-8")

        res_seed = stage_d.run_gate_k6_check(
            model,
            checkpoint_path=ckpt,
            preset="loop_tiny_test",
            device=torch.device("cpu"),
            ref_logits_path=ref_seed_only,
        )
        assert res_seed["passed"] is True
        assert res_seed["policy_kl"] < 1e-5
        assert res_seed["max_abs_diff"] < 1e-5
        assert res_seed["hl_gauss_max_abs_diff"] is not None
        assert res_seed["hl_gauss_max_abs_diff"] < 1e-5
        assert res_seed["halt_probs_max_abs_diff"] is not None
        assert res_seed["halt_probs_max_abs_diff"] < 1e-5
        assert res_seed["top1_agreement"] == 1.0


class TestE7AndLoopedInterpEndToEnd:
    def test_e7_and_interp_on_loop_tiny_ouro_and_mor(self, tmp_path: Path) -> None:
        # 1. Ouro checkpoint (.safetensors) full E7 + Interp CLI
        ckpt_ouro, _ = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt", fmt="safetensors")
        out_ouro = tmp_path / "out_ouro"
        summary_ouro = stage_d.main(
            [
                "--checkpoint",
                str(ckpt_ouro),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "ouro_halt",
                "--output-dir",
                str(out_ouro),
                "--eval-data",
                str(EVAL_BENCHMARK_200),
                "--max-eval-positions",
                "12",
                "--loops",
                "1,2,4",
                "--interp-loops",
                "4",
                "--interp-max-positions",
                "4",
                "--jacobian-probes",
                "2",
                "--run-e7",
                "--run-interp",
                "--device",
                "cpu",
            ]
        )

        assert summary_ouro["gate_k6"]["passed"] is True
        assert (out_ouro / "gate_k6_report.json").is_file()
        assert (out_ouro / "e7_loop_extrapolation.json").is_file()
        assert (out_ouro / "loop_interp_v2.json").is_file()
        assert (out_ouro / "stage_d_summary.json").is_file()

        e7 = json.loads((out_ouro / "e7_loop_extrapolation.json").read_text(encoding="utf-8"))
        assert e7["evaluated_loops"] == [1, 2, 4]
        assert e7["num_evaluated_positions"] == 12
        for r_key in ("1", "2", "4"):
            row = e7["results_by_loop"][r_key]
            assert 0.0 <= row["top1_acc"] <= 1.0
            assert 0.0 <= row["top3_acc"] <= 1.0
            assert 0.0 <= row["legal_move_rate"] <= 1.0
            assert row["mean_policy_nll"] > 0.0
            assert 0.0 <= row["mean_wdl_brier"] <= 1.0
            assert len(row["by_phase"]) >= 1

        interp = json.loads((out_ouro / "loop_interp_v2.json").read_text(encoding="utf-8"))
        assert interp["skipped"] is False
        assert "interp_5_v2" in interp
        assert "interp_6_v2" in interp
        assert "interp_7a_v2" in interp
        assert "interp_7b_v2" in interp
        assert "interp_7c_v2" in interp
        assert interp["interp_6_v2"]["transport_regime"]["regime"] in (
            "huginn_sliding_transport",
            "ouro_workspace_reconstruction",
        )
        assert interp["interp_7c_v2"]["mor_recursion_alignment"] is None
        assert (
            interp["interp_7c_v2"]["primary_alignment"]["source"] == "per_square_cumulative_deltas"
        )
        assert 0.0 <= interp["interp_7c_v2"]["primary_alignment"]["pooled_auroc"] <= 1.0

        # 2. MoR checkpoint (.pt) runs square_recursion_counts alignment directly
        ckpt_mor, _ = _save_loop_checkpoint(tmp_path, loop_regime="mor_expert_choice", fmt="pt")
        out_mor = tmp_path / "out_mor"
        stage_d.main(
            [
                "--checkpoint",
                str(ckpt_mor),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--loop-regime",
                "mor_expert_choice",
                "--output-dir",
                str(out_mor),
                "--eval-data",
                str(EVAL_BENCHMARK_200),
                "--max-eval-positions",
                "8",
                "--interp-loops",
                "4",
                "--interp-max-positions",
                "3",
                "--jacobian-probes",
                "2",
                "--run-interp",
                "--device",
                "cpu",
            ]
        )
        interp_mor = json.loads((out_mor / "loop_interp_v2.json").read_text(encoding="utf-8"))
        assert interp_mor["interp_7c_v2"]["mor_recursion_alignment"] is not None
        assert (
            interp_mor["interp_7c_v2"]["primary_alignment"]["source"]
            == "mor_square_recursion_counts"
        )

    def test_dense_checkpoint_e7_and_interp_skip(self, tmp_path: Path) -> None:
        ckpt_dense, _ = _save_dense_checkpoint(tmp_path)
        out_dense = tmp_path / "out_dense"
        summary = stage_d.main(
            [
                "--checkpoint",
                str(ckpt_dense),
                "--preset",
                "tiny_test",
                "--output-dir",
                str(out_dense),
                "--eval-data",
                str(EVAL_BENCHMARK_200),
                "--max-eval-positions",
                "6",
                "--loops",
                "1,2,4",
                "--run-e7",
                "--run-interp",
                "--device",
                "cpu",
            ]
        )
        assert summary["is_looped"] is False
        assert summary["e7_summary"]["evaluated_loops"] == [1]
        assert summary["interp_summary"]["skipped"] is True


class TestStockfishMatchRunner:
    def test_paired_stockfish_match_mocked_engine_pentanomial_and_pgn(self, tmp_path: Path) -> None:
        _, model = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt")
        out_dir = tmp_path / "sf_mock"

        mock_engine = MagicMock()
        mock_engine.id = {"name": "Stockfish Mock 16"}
        elo_opt = MagicMock()
        elo_opt.min = 1320
        elo_opt.max = 3190
        mock_engine.options = {"UCI_LimitStrength": MagicMock(), "UCI_Elo": elo_opt}

        def _play_first_legal(board: chess.Board, limit: chess.engine.Limit):
            mv = next(iter(board.legal_moves))
            return chess.engine.PlayResult(move=mv, ponder=None)

        mock_engine.play.side_effect = _play_first_legal

        with (
            patch.object(stage_d, "_find_stockfish_binary", return_value="/usr/games/stockfish"),
            patch("chess.engine.SimpleEngine.popen_uci", return_value=mock_engine),
        ):
            report = stage_d.run_stockfish_match(
                model,
                output_dir=out_dir,
                device=torch.device("cpu"),
                sf_games=4,
                sf_elo=1500,
                sf_nodes=1,
                sf_loops=2,
                sf_movetime_ms=10,
                sf_max_plies=8,
                seed=42,
            )

        assert report["total_games"] == 4
        assert report["num_pairs"] == 2
        assert report["effective_sf_elo"] == 1500
        assert report["wins"] + report["draws"] + report["losses"] == 4
        assert sum(report["pentanomial"].values()) == 2
        assert "elo" in report["bradley_terry"]
        assert "ci_low" in report["bradley_terry"]
        assert Path(report["pgn_path"]).is_file()
        assert mock_engine.quit.called

    def test_stockfish_match_preserves_primary_exception_when_quit_fails(
        self, tmp_path: Path
    ) -> None:
        """Primary exception during a match must not be masked by sf_engine.quit() failing."""
        _, model = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt")
        mock_engine = MagicMock()
        mock_engine.quit.side_effect = chess.engine.EngineTerminatedError("engine event loop dead")

        with (
            patch.object(stage_d, "_find_stockfish_binary", return_value="/fake/stockfish"),
            patch.object(chess.engine.SimpleEngine, "popen_uci", return_value=mock_engine),
            patch.object(
                stage_d,
                "_play_single_match_game",
                side_effect=chess.engine.EngineTerminatedError("simulated stockfish crash"),
            ),
            pytest.raises(chess.engine.EngineTerminatedError, match="simulated stockfish crash"),
        ):
            stage_d.run_stockfish_match(
                model,
                stockfish_path="/fake/stockfish",
                output_dir=tmp_path / "sf_crash",
                device=torch.device("cpu"),
                sf_games=2,
                sf_elo=1500,
                sf_nodes=1,
                sf_loops=2,
                sf_movetime_ms=50,
                sf_max_plies=8,
                seed=42,
            )

        assert mock_engine.quit.called
        assert mock_engine.close.called

    def test_paired_stockfish_match_live_smoke(self, tmp_path: Path) -> None:
        try:
            sf_bin = stage_d._find_stockfish_binary()
        except FileNotFoundError:
            pytest.skip("Local Stockfish binary not installed")

        ckpt, _ = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt")
        out_dir = tmp_path / "sf_live"
        summary = stage_d.main(
            [
                "--checkpoint",
                str(ckpt),
                "--preset",
                "loop_tiny_test",
                "--looped",
                "--output-dir",
                str(out_dir),
                "--run-sf-match",
                "--sf-games",
                "2",
                "--sf-elo",
                "1350",
                "--sf-loops",
                "2",
                "--sf-nodes",
                "1",
                "--sf-movetime-ms",
                "50",
                "--sf-max-plies",
                "16",
                "--stockfish-path",
                sf_bin,
                "--device",
                "cpu",
            ]
        )
        sf_summary = summary["stockfish_match_summary"]
        assert sf_summary["total_games"] == 2
        assert sum(sf_summary["pentanomial"].values()) == 1
        assert sf_summary["strict_fide_termination"] is True
        assert sf_summary["sf_max_plies"] == 16
        assert sum(sf_summary["termination_counts"].values()) == 2
        assert (out_dir / "stockfish_match.json").is_file()
        assert (out_dir / "stockfish_match.pgn").is_file()

    def test_play_single_match_game_delivers_mate_instead_of_twofold_draw(self) -> None:
        """_play_single_match_game must let Stockfish deliver Qd7-d1# instead of drawing on 2-fold."""
        start_fen = "8/8/6p1/p7/P2q4/5k2/8/5K2 w - - 0 77"
        white_moves = iter(["f1e1", "e1f1", "f1e1", "e1f1"])
        black_moves = iter(["d4d8", "d8d4", "d4d7", "d7d1"])

        mock_mcts = MagicMock()
        mock_mcts.tt.board_hash.side_effect = lambda b: hash(b.board_fen())
        mock_mcts.search.side_effect = lambda b, path_hashes=None: MagicMock(
            best_move=chess.Move.from_uci(next(white_moves))
        )

        mock_sf = MagicMock()
        mock_sf.play.side_effect = lambda b, limit: chess.engine.PlayResult(
            move=chess.Move.from_uci(next(black_moves)),
            ponder=None,
        )

        score, pgn_game, record = stage_d._play_single_match_game(
            mock_mcts,
            mock_sf,
            opening_fen=start_fen,
            model_is_white=True,
            sf_movetime_sec=0.01,
            max_plies=400,
            model_name="ChessFM-Mock",
            sf_name="Stockfish-Mock",
            round_label="2.1",
        )
        assert score == 0.0
        assert record["result"] == "0-1"
        assert record["termination"] == "checkmate"
        assert record["plies"] == 8
        assert pgn_game.headers["Result"] == "0-1"

    def test_stockfish_match_defaults_and_termination_counts(self, tmp_path: Path) -> None:
        """Default --sf-max-plies must be 400 and multi-anchor reports must include termination_counts."""
        args = stage_d.parse_args(
            [
                "--checkpoint",
                "dummy.safetensors",
                "--preset",
                "loop_tiny_test",
                "--output-dir",
                str(tmp_path),
            ]
        )
        assert args.sf_max_plies == 400

        _, model = _save_loop_checkpoint(tmp_path, loop_regime="ouro_halt")
        mock_engine = MagicMock()
        mock_engine.id = {"name": "Stockfish Mock 17.1"}
        elo_opt = MagicMock()
        elo_opt.min = 1320
        elo_opt.max = 3190
        mock_engine.options = {"UCI_LimitStrength": MagicMock(), "UCI_Elo": elo_opt}
        mock_engine.play.side_effect = lambda board, limit: chess.engine.PlayResult(
            move=next(iter(board.legal_moves)), ponder=None
        )

        with (
            patch.object(stage_d, "_find_stockfish_binary", return_value="/fake/sf17"),
            patch("chess.engine.SimpleEngine.popen_uci", return_value=mock_engine),
        ):
            report = stage_d.run_multi_anchor_stockfish_match(
                model,
                output_dir=tmp_path / "sf_multi_mock",
                device=torch.device("cpu"),
                sf_elos=[1800, 2000],
                sf_games=2,
                sf_nodes=1,
                sf_loops=2,
                sf_movetime_ms=10,
                sf_max_plies=6,
                seed=42,
            )

        assert report["sf_max_plies"] == 6
        assert report["strict_fide_termination"] is True
        assert sum(report["termination_counts"].values()) == report["total_games"] == 4
        assert all(
            sum(anchor["termination_counts"].values()) == anchor["total_games"]
            for anchor in report["per_anchor"]
        )
