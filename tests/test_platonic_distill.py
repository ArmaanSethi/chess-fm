"""Unit & autograd parity tests for Priority #1 Platonic Distillation (platonic_distill.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from chessfm.chess_transformer.config import get_config
from chessfm.chess_transformer.data import encode_position_to_chesspos64, write_shard_atomic
from chessfm.chess_transformer.jax_tpu import train_jax
from chessfm.chess_transformer.jax_tpu.platonic_distill import (
    PlatonicAlignmentMap,
    compute_platonic_distill_loss_jax,
    compute_semi_orthogonality_error,
    fit_platonic_trajectory_map,
    fit_procrustes_single_loop,
    load_platonic_map,
    platonic_map_to_jax_arrays,
    project_student_trajectory_np,
    sample_disjoint_calibration_records,
    save_platonic_map,
    verify_disjoint_calibration_records,
)
from chessfm.chess_transformer.jax_tpu.platonic_distill import (
    parse_args as platonic_parse_args,
)
from chessfm.chess_transformer.looped_model import LoopChessTransformer

# ---------------------------------------------------------------------------
# PyTorch-backed autograd adapter for exercising compute_platonic_distill_loss_jax
# ---------------------------------------------------------------------------


def _make_torch_jax_shim() -> tuple[Any, Any]:
    """Return a minimal ``(jax, jnp)`` pair backed by real PyTorch autograd tensors."""

    class _TorchArr:
        def __init__(self, t: torch.Tensor) -> None:
            self.t = t

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.t.shape)

        @property
        def dtype(self) -> torch.dtype:
            return self.t.dtype

        def astype(self, dtype: Any) -> _TorchArr:
            return _TorchArr(self.t.to(dtype))

        def __getitem__(self, idx: Any) -> _TorchArr:
            if isinstance(idx, _TorchArr):
                idx = idx.t
            return _TorchArr(self.t[idx])

        def __add__(self, o: Any) -> _TorchArr:
            return _TorchArr(self.t + (o.t if isinstance(o, _TorchArr) else o))

        def __radd__(self, o: Any) -> _TorchArr:
            return _TorchArr((o.t if isinstance(o, _TorchArr) else o) + self.t)

        def __sub__(self, o: Any) -> _TorchArr:
            return _TorchArr(self.t - (o.t if isinstance(o, _TorchArr) else o))

        def __mul__(self, o: Any) -> _TorchArr:
            return _TorchArr(self.t * (o.t if isinstance(o, _TorchArr) else o))

        def __rmul__(self, o: Any) -> _TorchArr:
            return _TorchArr((o.t if isinstance(o, _TorchArr) else o) * self.t)

        def __truediv__(self, o: Any) -> _TorchArr:
            return _TorchArr(self.t / (o.t if isinstance(o, _TorchArr) else o))

        def __lt__(self, o: Any) -> _TorchArr:
            return _TorchArr(self.t < (o.t if isinstance(o, _TorchArr) else o))

    def _u(x: Any) -> Any:
        return x.t if isinstance(x, _TorchArr) else x

    class _TJnp:
        float32 = torch.float32
        bfloat16 = torch.bfloat16
        int32 = torch.int32

        @staticmethod
        def asarray(x: Any, dtype: Any = None) -> _TorchArr:
            if isinstance(x, _TorchArr):
                return _TorchArr(x.t.to(dtype) if dtype is not None else x.t)
            if isinstance(x, torch.Tensor):
                return _TorchArr(x.to(dtype) if dtype is not None else x)
            return _TorchArr(torch.as_tensor(x, dtype=dtype))

        @staticmethod
        def arange(*args: Any, dtype: Any = None) -> _TorchArr:
            return _TorchArr(torch.arange(*args, dtype=dtype))

        @staticmethod
        def clip(x: Any, lo: Any, hi: Any) -> _TorchArr:
            return _TorchArr(torch.clamp(_u(x), min=lo, max=hi))

        @staticmethod
        def square(x: Any) -> _TorchArr:
            t = _u(x)
            return _TorchArr(t * t)

        @staticmethod
        def sqrt(x: Any) -> _TorchArr:
            return _TorchArr(torch.sqrt(_u(x)))

        @staticmethod
        def exp(x: Any) -> _TorchArr:
            return _TorchArr(torch.exp(_u(x)))

        @staticmethod
        def mean(x: Any, axis: Any = None, keepdims: bool = False) -> _TorchArr:
            t = _u(x)
            return _TorchArr(t.mean() if axis is None else t.mean(dim=axis, keepdim=keepdims))

        @staticmethod
        def sum(x: Any, axis: Any = None, keepdims: bool = False) -> _TorchArr:
            t = _u(x)
            return _TorchArr(t.sum() if axis is None else t.sum(dim=axis, keepdim=keepdims))

        @staticmethod
        def maximum(a: Any, b: Any) -> _TorchArr:
            ta = _u(a)
            tb = _u(b)
            if not isinstance(ta, torch.Tensor):
                ta = torch.as_tensor(ta, dtype=tb.dtype)
            if not isinstance(tb, torch.Tensor):
                tb = torch.as_tensor(tb, dtype=ta.dtype)
            return _TorchArr(torch.maximum(ta, tb))

        @staticmethod
        def where(cond: Any, a: Any, b: Any) -> _TorchArr:
            c = _u(cond)
            ta = _u(a)
            tb = _u(b)
            if not isinstance(ta, torch.Tensor):
                ta = torch.as_tensor(ta, dtype=tb.dtype)
            if not isinstance(tb, torch.Tensor):
                tb = torch.as_tensor(tb, dtype=ta.dtype)
            return _TorchArr(torch.where(c, ta, tb))

        @staticmethod
        def einsum(eq: str, *ops: Any) -> _TorchArr:
            return _TorchArr(torch.einsum(eq, *(_u(o) for o in ops)))

    class _TJax:
        class lax:
            @staticmethod
            def stop_gradient(x: Any) -> Any:
                return _TorchArr(x.t.detach()) if isinstance(x, _TorchArr) else x

        class nn:
            @staticmethod
            def log_softmax(x: Any, axis: int = -1) -> _TorchArr:
                return _TorchArr(F.log_softmax(_u(x), dim=axis))

    return _TJax(), _TJnp()


# ---------------------------------------------------------------------------
# 1. Closed-Form Semi-Orthogonal Procrustes & .npz Serialization
# ---------------------------------------------------------------------------


def test_procrustes_semi_orthogonality_and_exact_subspace_recovery() -> None:
    """Verify ||R R^T - I||_F < 1e-12 and exact recovery for LoopChess-1M -> LoopChess-50M dims."""
    rng = np.random.default_rng(2026)
    r_align, bsz, seq, d_s, d_t = 4, 8, 64, 96, 512

    # Construct true semi-orthogonal embedding Q_true (d_s x d_t) with Q_true @ Q_true.T = I_{d_s}
    rand_mat = rng.standard_normal((d_t, d_s))
    q_col, _ = np.linalg.qr(rand_mat, mode="reduced")  # (d_t, d_s), q_col.T @ q_col = I
    r_true = q_col.T  # (d_s, d_t), r_true @ r_true.T = I_{d_s}
    assert compute_semi_orthogonality_error(r_true) < 1e-12

    true_scales = np.array([1.25, 0.85, 2.10, 1.50], dtype=np.float64)
    student_traj = rng.standard_normal((r_align, bsz, seq, d_s))
    teacher_traj = np.empty((r_align, bsz, seq, d_t), dtype=np.float64)
    for r in range(r_align):
        shift_t = rng.standard_normal((1, 1, d_t)) * 0.5
        teacher_traj[r] = (student_traj[r] @ r_true) * true_scales[r] + shift_t

    amap = fit_platonic_trajectory_map(
        student_traj,
        teacher_traj,
        metadata={"student_preset": "loop_1m", "teacher_preset": "loop_50m"},
    )
    assert amap.r_align == r_align
    assert amap.d_student == d_s
    assert amap.d_teacher == d_t
    assert amap.max_orthogonality_error < 1e-12
    for r in range(r_align):
        gram = amap.rotations[r] @ amap.rotations[r].T
        err = float(np.linalg.norm(gram - np.eye(d_s), ord="fro"))
        assert err < 1e-12, f"Loop {r} semi-orthogonality error {err:.3e} >= 1e-12"
        assert abs(amap.scales[r] - true_scales[r]) < 1e-9
        assert amap.fit_r2[r] > 0.999999
        assert amap.fit_cosine[r] > 0.999999

    proj = project_student_trajectory_np(student_traj, amap)
    assert proj.shape == teacher_traj.shape
    assert float(np.max(np.abs(proj - teacher_traj))) < 1e-10


def test_procrustes_wide_to_narrow_and_shared_map_and_torch_input() -> None:
    """Verify d_s > d_t semi-orthogonality (R^T R = I), shared_map=True, and duck-typed torch input."""
    rng = np.random.default_rng(7)
    s_traj = [
        torch.from_numpy(rng.standard_normal((4, 64, 64)).astype(np.float32)) for _ in range(3)
    ]
    t_traj = [
        torch.from_numpy(rng.standard_normal((4, 64, 32)).astype(np.float32)) for _ in range(3)
    ]

    amap = fit_platonic_trajectory_map(s_traj, t_traj, shared_map=True)
    assert amap.r_align == 3
    assert amap.d_student == 64
    assert amap.d_teacher == 32
    assert amap.max_orthogonality_error < 1e-12
    assert np.allclose(amap.rotations[0], amap.rotations[1])
    assert np.allclose(amap.rotations[1], amap.rotations[2])
    assert amap.metadata["shared_map"] is True

    # Also test single-loop fit directly
    rot, scale, mu_s, mu_t, r2, cos, ortho = fit_procrustes_single_loop(s_traj[0], t_traj[0])
    assert rot.shape == (64, 32)
    assert scale > 0.0
    assert mu_s.shape == (64,)
    assert mu_t.shape == (32,)
    assert ortho < 1e-12
    assert np.isfinite(r2) and np.isfinite(cos)


def test_save_load_platonic_map_roundtrip_and_corruption_guard(tmp_path: Path) -> None:
    """Verify atomic platonic_map.npz save/load roundtrip and strict orthogonality guard on load."""
    rng = np.random.default_rng(123)
    s_traj = rng.standard_normal((3, 4, 64, 32))
    t_traj = rng.standard_normal((3, 4, 64, 64))
    amap = fit_platonic_trajectory_map(
        s_traj,
        t_traj,
        metadata={"n_calibration": 4, "val_overlap": 0, "puzzle_overlap": 0},
    )
    out_file = tmp_path / "platonic_map.npz"
    saved = save_platonic_map(amap, out_file)
    assert saved == out_file and out_file.is_file()

    loaded = load_platonic_map(out_file)
    assert loaded.max_orthogonality_error < 1e-12
    assert np.array_equal(loaded.rotations, amap.rotations)
    assert np.array_equal(loaded.scales, amap.scales)
    assert np.array_equal(loaded.mu_student, amap.mu_student)
    assert np.array_equal(loaded.mu_teacher, amap.mu_teacher)
    assert loaded.metadata == amap.metadata
    summary = loaded.to_summary_dict()
    assert summary["r_align"] == 3 and summary["d_student"] == 32 and summary["d_teacher"] == 64

    # Corrupt rotation matrix -> load_platonic_map MUST reject it
    corrupt_path = tmp_path / "corrupt.npz"
    np.savez(
        corrupt_path,
        rotations=amap.rotations * 2.5,
        scales=amap.scales,
        mu_student=amap.mu_student,
        mu_teacher=amap.mu_teacher,
    )
    with pytest.raises(ValueError, match="semi-orthogonality"):
        load_platonic_map(corrupt_path)

    with pytest.raises(FileNotFoundError):
        load_platonic_map(tmp_path / "does_not_exist.npz")


def test_platonic_validation_errors() -> None:
    """Verify strict error handling for bad shapes, NaNs, and invalid arguments."""
    rng = np.random.default_rng(1)
    good_s = rng.standard_normal((16, 8))
    good_t = rng.standard_normal((16, 12))
    bad_nan = good_s.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        fit_procrustes_single_loop(bad_nan, good_t)
    with pytest.raises(ValueError, match="Sample count mismatch"):
        fit_procrustes_single_loop(good_s[:8], good_t)
    with pytest.raises(ValueError, match="2D"):
        fit_procrustes_single_loop(rng.standard_normal((8,)), good_t)
    with pytest.raises(ValueError, match="2D"):
        compute_semi_orthogonality_error(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        fit_platonic_trajectory_map([], [])
    with pytest.raises(ValueError, match="loop count mismatch"):
        fit_platonic_trajectory_map(rng.standard_normal((2, 8, 8)), rng.standard_normal((3, 8, 12)))
    with pytest.raises(ValueError, match="strictly positive"):
        PlatonicAlignmentMap(
            rotations=np.eye(4)[None],
            scales=np.array([-1.0]),
            mu_student=np.zeros((1, 4)),
            mu_teacher=np.zeros((1, 4)),
            fit_r2=np.zeros((1,)),
            fit_cosine=np.zeros((1,)),
            orthogonality_errors=np.zeros((1,)),
            metadata={},
        )


# ---------------------------------------------------------------------------
# 2. BF16-Safe JAX Platonic Loss: Zero Teacher/Map Grads & Active-Loop Masking
# ---------------------------------------------------------------------------


def test_compute_platonic_distill_loss_autograd_stop_grad_and_pln_masking() -> None:
    """Verify finite student grads, EXACT ZERO teacher/map grads, exact PLN active_loops masking, and KL."""
    jax_shim, jnp_shim = _make_torch_jax_shim()
    rng = np.random.default_rng(99)
    r_max, bsz, seq, d_s, d_t, vocab = 6, 3, 64, 32, 64, 128

    s_np = rng.standard_normal((r_max, bsz, seq, d_s)).astype(np.float32)
    t_np = rng.standard_normal((r_max, bsz, seq, d_t)).astype(np.float32)
    amap = fit_platonic_trajectory_map(s_np, t_np)

    # Create autograd-tracked tensors for student, teacher, AND frozen map to prove stop_gradient!
    s_states_t = torch.tensor(s_np + 0.3, dtype=torch.float32, requires_grad=True)
    t_states_t = torch.tensor(t_np, dtype=torch.float32, requires_grad=True)
    s_logits_t = torch.tensor(
        rng.standard_normal((bsz, vocab)), dtype=torch.float32, requires_grad=True
    )
    t_logits_t = torch.tensor(
        rng.standard_normal((bsz, vocab)), dtype=torch.float32, requires_grad=True
    )

    rot_t = torch.tensor(amap.rotations, dtype=torch.float32, requires_grad=True)
    scale_t = torch.tensor(amap.scales, dtype=torch.float32, requires_grad=True)
    mu_s_t = torch.tensor(amap.mu_student, dtype=torch.float32, requires_grad=True)
    mu_t_t = torch.tensor(amap.mu_teacher, dtype=torch.float32, requires_grad=True)

    plat_arrays = {
        "rotations": jnp_shim.asarray(rot_t),
        "scales": jnp_shim.asarray(scale_t),
        "mu_student": jnp_shim.asarray(mu_s_t),
        "mu_teacher": jnp_shim.asarray(mu_t_t),
    }

    # Test PLN masking across active_loops in (1, 3, 4, 6)
    for act_r in (1, 3, 4, 6):
        for t in (s_states_t, t_states_t, s_logits_t, t_logits_t, rot_t, scale_t, mu_s_t, mu_t_t):
            t.grad = None

        l_plat, l_kl, metrics = compute_platonic_distill_loss_jax(
            jnp_shim.asarray(s_states_t),
            jnp_shim.asarray(t_states_t),
            plat_arrays,
            jax=jax_shim,
            jnp=jnp_shim,
            student_policy_logits=jnp_shim.asarray(s_logits_t),
            teacher_policy_logits=jnp_shim.asarray(t_logits_t),
            active_loops=jnp_shim.asarray(torch.tensor(act_r, dtype=torch.int32)),
            kl_temperature=2.0,
        )
        # Compare masked loss against unmasked loss computed strictly on [:act_r]
        l_plat_ref, l_kl_ref, _ = compute_platonic_distill_loss_jax(
            jnp_shim.asarray(s_states_t[:act_r].detach()),
            jnp_shim.asarray(t_states_t[:act_r].detach()),
            {k: jnp_shim.asarray(v.t[:act_r].detach()) for k, v in plat_arrays.items()},
            jax=jax_shim,
            jnp=jnp_shim,
            student_policy_logits=jnp_shim.asarray(s_logits_t.detach()),
            teacher_policy_logits=jnp_shim.asarray(t_logits_t.detach()),
            active_loops=None,
            kl_temperature=2.0,
        )
        assert abs(float(l_plat.t.item()) - float(l_plat_ref.t.item())) < 1e-6
        assert abs(float(l_kl.t.item()) - float(l_kl_ref.t.item())) < 1e-6
        assert np.isfinite(float(metrics["platonic_cosine"].t.item()))

        # Verify analytical KL formula T^2 * KL(softmax(z_T/T) || softmax(z_S/T))
        t_p = F.softmax(t_logits_t.detach() / 2.0, dim=-1)
        t_lp = F.log_softmax(t_logits_t.detach() / 2.0, dim=-1)
        s_lp = F.log_softmax(s_logits_t.detach() / 2.0, dim=-1)
        expected_kl = float(((t_p * (t_lp - s_lp)).sum(dim=-1).mean() * 4.0).item())
        assert abs(float(l_kl.t.item()) - expected_kl) < 1e-5

        total = l_plat.t + 0.1 * l_kl.t
        total.backward()

        # 1. Student receives finite, non-zero grads on active loops and EXACT 0.0 on inactive loops!
        assert s_states_t.grad is not None and torch.isfinite(s_states_t.grad).all()
        assert s_logits_t.grad is not None and torch.isfinite(s_logits_t.grad).all()
        assert float(s_logits_t.grad.abs().max().item()) > 1e-6
        for r in range(r_max):
            g_max = float(s_states_t.grad[r].abs().max().item())
            if r < act_r:
                assert g_max > 1e-6, f"Active loop {r} < {act_r} received zero gradient!"
            else:
                assert g_max == 0.0, f"Inactive loop {r} >= {act_r} leaked gradient {g_max}!"

        # 2. EXACT ZERO gradient flow into frozen teacher & frozen Procrustes map!
        for name, frozen_t in (
            ("teacher_states", t_states_t),
            ("teacher_logits", t_logits_t),
            ("rotations", rot_t),
            ("scales", scale_t),
            ("mu_student", mu_s_t),
            ("mu_teacher", mu_t_t),
        ):
            assert frozen_t.grad is None or float(frozen_t.grad.abs().max().item()) == 0.0, (
                f"Frozen tensor {name} received non-zero gradient!"
            )

    # Also test platonic_map_to_jax_arrays helper + KL-disabled path
    arrs_np = platonic_map_to_jax_arrays(amap, np, dtype=np.float32)
    assert arrs_np["rotations"].dtype == np.float32
    l_p_only, l_kl_zero, _ = compute_platonic_distill_loss_jax(
        jnp_shim.asarray(s_states_t.detach()),
        jnp_shim.asarray(t_states_t.detach()),
        plat_arrays,
        jax=jax_shim,
        jnp=jnp_shim,
    )
    assert float(l_p_only.t.item()) >= 0.0
    assert float(l_kl_zero.t.item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Disjoint Calibration & 0.00% DeepMind Puzzle Exclusion Compatibility
# ---------------------------------------------------------------------------


def _make_distinct_chess_records(n: int) -> tuple[np.ndarray, list[str]]:
    """Generate ``n`` distinct legal ChessPos64 records + their FENs."""
    board = chess.Board()
    records = []
    fens: list[str] = []
    seen_fens: set[str] = set()
    queue_boards = [board.copy()]
    while len(records) < n and queue_boards:
        cur = queue_boards.pop(0)
        fen = cur.fen()
        if fen in seen_fens:
            continue
        seen_fens.add(fen)
        legal = list(cur.legal_moves)
        if not legal:
            continue
        best_uci = legal[0].uci()
        records.append(encode_position_to_chesspos64(fen, best_uci, cp_eval=15, depth=12))
        fens.append(fen)
        for mv in legal[:4]:
            nxt = cur.copy()
            nxt.push(mv)
            if len(queue_boards) < n * 4:
                queue_boards.append(nxt)
    return (
        np.ascontiguousarray(np.concatenate(records, axis=0), dtype=train_jax.CHESSPOS64_DTYPE),
        fens,
    )


def test_disjoint_calibration_0pct_val_and_puzzle_overlap(tmp_path: Path) -> None:
    """Verify calibration sampling enforces strict 0.00% overlap with val_shard & DeepMind puzzles."""
    all_recs, _ = _make_distinct_chess_records(60)
    train_recs = all_recs[:50]
    val_recs = all_recs[50:60]

    # Build genuine Lichess puzzle rows whose post-setup-move board is present in train shard
    puzzles_csv = tmp_path / "puzzles.csv"
    root = chess.Board()
    root_moves = list(root.legal_moves)[:5]
    puz_rows = [
        "PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags"
    ]
    for i, mv in enumerate(root_moves):
        b_after = root.copy()
        b_after.push(mv)
        reply = next(iter(b_after.legal_moves)).uci()
        puz_rows.append(
            f"puz{i:04d},{root.fen()},{mv.uci()} {reply},1500,50,90,100,middlegame,https://x,A00"
        )
    puzzles_csv.write_text("\n".join(puz_rows) + "\n", encoding="utf-8")

    # Inject those 5 post-setup puzzle positions AND 3 val records into the train shard
    extra_puz_recs = []
    for mv in root_moves:
        b_after = root.copy()
        b_after.push(mv)
        best = next(iter(b_after.legal_moves)).uci()
        extra_puz_recs.append(
            encode_position_to_chesspos64(b_after.fen(), best, cp_eval=0, depth=12)
        )
    extra_puz_arr = np.ascontiguousarray(
        np.concatenate(extra_puz_recs, axis=0), dtype=train_jax.CHESSPOS64_DTYPE
    )
    train_with_leaks = np.concatenate([train_recs, extra_puz_arr, val_recs[:3]])

    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    write_shard_atomic(train_with_leaks, data_dir / "shard_000.bin")
    val_path = data_dir / "val_shard.bin"
    write_shard_atomic(val_recs, val_path)

    calib_recs, audit = sample_disjoint_calibration_records(
        data_dir=data_dir,
        n_boards=20,
        val_dir=val_path,
        exclude_puzzles_csv=puzzles_csv,
        seed=42,
    )
    assert len(calib_recs) == 20
    assert audit["val_overlap"] == 0
    assert audit["puzzle_overlap"] == 0
    assert audit["excluded_records_dropped"] >= 5

    # Explicitly test verify_disjoint_calibration_records rejects contaminated calibration sets
    with pytest.raises(ValueError, match="NOT strictly disjoint"):
        verify_disjoint_calibration_records(
            np.concatenate([calib_recs[:5], val_recs[:1]]),
            val_records=val_recs,
        )
    with pytest.raises(ValueError, match="NOT strictly disjoint"):
        verify_disjoint_calibration_records(
            extra_puz_arr,
            exclude_puzzles_csv=puzzles_csv,
        )


# ---------------------------------------------------------------------------
# 4. CLI, Config Backward Compatibility & Zero-Torch Import Isolation
# ---------------------------------------------------------------------------


def test_train_jax_platonic_cli_and_config_validation() -> None:
    """Verify opt-in Platonic CLI flags and 100% backward-compatible defaults."""
    default_args = train_jax.parse_args([])
    assert default_args.platonic_teacher_ckpt is None
    assert default_args.platonic_map_path is None
    assert default_args.platonic_weight == 0.0
    assert default_args.platonic_kl_weight == 0.0

    args = train_jax.parse_args(
        [
            "--preset",
            "loop_1m",
            "--looped",
            "--platonic-teacher-preset",
            "loop_50m",
            "--platonic-teacher-ckpt",
            "/tmp/teacher.safetensors",
            "--platonic-map",
            "/tmp/platonic_map.npz",
            "--platonic-kl-weight",
            "0.1",
            "--platonic-kl-temperature",
            "2.5",
        ]
    )
    cfg = train_jax.JAXTrainConfig(
        model_preset=args.preset,
        looped_mode=args.looped_mode,
        platonic_teacher_preset=args.platonic_teacher_preset,
        platonic_teacher_ckpt=args.platonic_teacher_ckpt,
        platonic_map_path=args.platonic_map_path,
        platonic_weight=args.platonic_weight,
        platonic_kl_weight=args.platonic_kl_weight,
        platonic_kl_temperature=args.platonic_kl_temperature,
    )
    assert cfg.platonic_teacher_preset == "loop_50m"
    assert cfg.platonic_kl_weight == 0.1
    assert cfg.platonic_kl_temperature == 2.5

    # Auto-default platonic_weight=0.25 when both paths given and both weights are 0
    cfg_auto = train_jax.JAXTrainConfig(
        platonic_teacher_ckpt="/tmp/teacher.safetensors",
        platonic_map_path="/tmp/platonic_map.npz",
    )
    assert cfg_auto.platonic_weight == 0.25

    # Paired argument validation
    with pytest.raises(ValueError, match="both be specified together"):
        train_jax.JAXTrainConfig(platonic_teacher_ckpt="/tmp/teacher.safetensors")
    with pytest.raises(ValueError, match="both be specified together"):
        train_jax.JAXTrainConfig(platonic_map_path="/tmp/platonic_map.npz")
    with pytest.raises(ValueError, match="non-negative"):
        train_jax.JAXTrainConfig(platonic_weight=-0.1)
    with pytest.raises(ValueError, match="positive"):
        train_jax.JAXTrainConfig(platonic_kl_temperature=0.0)

    # Also verify platonic_distill CLI parser
    p_args = platonic_parse_args(
        [
            "--student-preset",
            "loop_1m",
            "--student-ckpt",
            "/tmp/s.safetensors",
            "--teacher-preset",
            "loop_50m",
            "--teacher-ckpt",
            "/tmp/t.safetensors",
            "--data-dir",
            "/tmp/shards",
            "--output",
            "/tmp/map.npz",
            "--n-boards",
            "1024",
            "--r-align",
            "8",
        ]
    )
    assert p_args.n_boards == 1024 and p_args.r_align == 8


def test_platonic_distill_zero_torch_import_isolation() -> None:
    """Importing platonic_distill MUST NOT import torch (TPU clean-room guarantee)."""
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import chessfm.chess_transformer.jax_tpu.platonic_distill as pd; "
                "assert 'torch' not in sys.modules, 'torch leaked!'; "
                "print('OK', pd.compute_semi_orthogonality_error.__name__)"
            ),
        ],
        text=True,
    )
    assert "OK compute_semi_orthogonality_error" in out


def test_pytorch_student_teacher_trajectory_procrustes_alignment() -> None:
    """End-to-end CPU check: extract LoopChess student/teacher trajectories and align < 1e-12."""
    torch.manual_seed(42)
    s_cfg = get_config(
        "loop_tiny_test", d_model=32, n_heads=4, d_ff=64, bias_type="gab", default_loops=4
    )
    t_cfg = get_config(
        "loop_tiny_test", d_model=64, n_heads=4, d_ff=128, bias_type="gab", default_loops=4
    )
    student = LoopChessTransformer(s_cfg).eval()
    teacher = LoopChessTransformer(t_cfg).eval()

    x = torch.randn(4, 64, 112)
    with torch.no_grad():
        _, s_traj = student.forward_trajectory(x, num_loops=4)
        _, t_traj = teacher.forward_trajectory(x, num_loops=4)

    amap = fit_platonic_trajectory_map(s_traj["states"][1:], t_traj["states"][1:])
    assert amap.r_align == 4
    assert amap.d_student == 32
    assert amap.d_teacher == 64
    assert amap.max_orthogonality_error < 1e-12


def test_calibrate_platonic_map_jax_end_to_end_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise calibrate_platonic_map_jax end-to-end on real shards & .safetensors on CPU."""
    from chessfm.chess_transformer.jax_tpu.platonic_distill import calibrate_platonic_map_jax

    all_recs, _ = _make_distinct_chess_records(32)
    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    write_shard_atomic(all_recs[:24], data_dir / "shard_000.bin")
    val_path = data_dir / "val_shard.bin"
    write_shard_atomic(all_recs[24:], val_path)

    s_ckpt = tmp_path / "student.safetensors"
    t_ckpt = tmp_path / "teacher.safetensors"
    train_jax.export_flax_to_safetensors(
        {"params": {"w": np.ones((2, 2), dtype=np.float32)}}, s_ckpt
    )
    train_jax.export_flax_to_safetensors(
        {"params": {"w": np.ones((2, 2), dtype=np.float32)}}, t_ckpt
    )

    class _FakeModel:
        def __init__(self, d_model: int, scan_loops: int) -> None:
            self.d_model = d_model
            self.scan_loops = scan_loops

        def init(self, _rng: Any, _x: Any) -> dict[str, Any]:
            return {"params": {"w": np.ones((2, 2), dtype=np.float32)}}

        def apply(self, _p: Any, x: Any, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            bsz = x.shape[0]
            rng = np.random.default_rng(self.d_model + bsz)
            states = rng.standard_normal((self.scan_loops, bsz, 64, self.d_model)).astype(
                np.float32
            )
            return {"loop_states": states}

    class _FakeJax:
        class random:
            @staticmethod
            def PRNGKey(seed: int) -> int:
                return seed

        @staticmethod
        def jit(fn: Any) -> Any:
            return fn

        @staticmethod
        def device_get(x: Any) -> Any:
            return x

    class _FakeJnp:
        float32 = np.float32
        bfloat16 = np.float32
        int32 = np.int32

        @staticmethod
        def zeros(shape: Any, dtype: Any = np.float32) -> np.ndarray:
            return np.zeros(shape, dtype=dtype)

        @staticmethod
        def asarray(val: Any, dtype: Any = None) -> np.ndarray:
            return np.asarray(val, dtype=dtype)

    def _fake_build(cfg: Any, **kwargs: Any) -> _FakeModel:
        return _FakeModel(d_model=cfg.d_model, scan_loops=int(kwargs.get("scan_loops") or 4))

    def _fake_unpack(nibbles: Any, *_args: Any, **_kwargs: Any) -> np.ndarray:
        return np.zeros((len(nibbles), 64, 112), dtype=np.float32)

    monkeypatch.setattr(
        train_jax, "_require_jax_stack", lambda: (_FakeJax(), _FakeJnp(), None, None)
    )
    monkeypatch.setattr(train_jax, "build_flax_chess_transformer", _fake_build)
    monkeypatch.setattr(train_jax, "unpack_chesspos64_jax", _fake_unpack)

    out_npz = tmp_path / "calibrated_map.npz"
    amap = calibrate_platonic_map_jax(
        student_preset="loop_tiny_test",
        student_ckpt=s_ckpt,
        teacher_preset="loop_1m",
        teacher_ckpt=t_ckpt,
        data_dir=data_dir,
        val_dir=val_path,
        output_path=out_npz,
        n_boards=12,
        batch_size=6,
        r_align=4,
        seed=9,
    )
    assert out_npz.is_file()
    assert amap.r_align == 4
    assert amap.d_student == 64 and amap.d_teacher == 128
    assert amap.max_orthogonality_error < 1e-12
    assert amap.metadata["val_overlap"] == 0
    assert amap.metadata["puzzle_overlap"] == 0
    reloaded = load_platonic_map(out_npz)
    assert reloaded.max_orthogonality_error < 1e-12
