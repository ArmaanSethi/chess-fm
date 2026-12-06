"""Unit tests for Track A-Loop Looped Chess Transformer (looped_model.py)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from chessfm.chess_transformer.config import ChessTransformerConfig, get_config
from chessfm.chess_transformer.looped_model import (
    LoopChessTransformer,
    LoopInputInjector,
    compute_ouro_loss,
    sample_pln_loops,
    upcycle_dense_to_loop,
)
from chessfm.chess_transformer.model import ChessTransformer


def _tiny_loop_config(**overrides) -> ChessTransformerConfig:
    """Return a fast CPU-friendly looped config for deterministic tests."""
    defaults = {
        "name": "test_loop_tiny",
        "n_layers": 4,
        "d_model": 32,
        "n_heads": 4,
        "d_ff": 64,
        "input_channels": 16,
        "smolgen_c_h": 4,
        "smolgen_d_g": 16,
        "smolgen_d_p": 16,
        "num_policy_moves": 64,
        "hl_gauss_bins": 16,
        "pv_horizon": 2,
        "loop_regime": "ouro_halt",
        "n_prelude": 1,
        "n_core": 2,
        "n_coda": 1,
        "default_loops": 4,
        "max_loops": 16,
        "bptt_k": 2,
        "mor_schedule": (64, 32, 16, 8),
    }
    defaults.update(overrides)
    return ChessTransformerConfig(**defaults)


def _dummy_board(batch_size: int = 2, channels: int = 16, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((batch_size, 64, channels), generator=gen)


# ---------------------------------------------------------------------------
# sample_pln_loops
# ---------------------------------------------------------------------------


def test_sample_pln_loops_bounds_and_determinism():
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    draws1 = [
        sample_pln_loops(mean_loops=6.0, sigma=0.5, min_loops=2, max_loops=12, generator=g1)
        for _ in range(50)
    ]
    draws2 = [sample_pln_loops(mean_loops=6.0, sigma=0.5, min_loops=2, max_loops=12, generator=g2)]
    draws2.extend(
        sample_pln_loops(mean_loops=6.0, sigma=0.5, min_loops=2, max_loops=12, generator=g2)
        for _ in range(49)
    )
    assert draws1 == draws2
    assert all(2 <= r <= 12 for r in draws1)
    assert 3.0 < (sum(draws1) / len(draws1)) < 9.5

    # sigma=0.0 degenerates cleanly to pure Poisson clamped to [min, max]
    g3 = torch.Generator().manual_seed(7)
    r_zero_sigma = sample_pln_loops(
        mean_loops=4.0, sigma=0.0, min_loops=1, max_loops=10, generator=g3
    )
    assert 1 <= r_zero_sigma <= 10


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mean_loops": 0.0}, "mean_loops"),
        ({"mean_loops": -2.0}, "mean_loops"),
        ({"sigma": -0.1}, "sigma"),
        ({"min_loops": 0, "max_loops": 4}, "Invalid loop bounds"),
        ({"min_loops": 5, "max_loops": 3}, "Invalid loop bounds"),
    ],
)
def test_sample_pln_loops_validation(kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        sample_pln_loops(**kwargs)


# ---------------------------------------------------------------------------
# compute_ouro_loss
# ---------------------------------------------------------------------------


def test_compute_ouro_loss_entropy_regularization_and_gradients():
    # Exact analytical check with uniform halting distribution over R=4 loops
    loop_losses = [
        torch.tensor([1.0, 2.0], requires_grad=True),
        torch.tensor([2.0, 4.0], requires_grad=True),
        torch.tensor([3.0, 6.0], requires_grad=True),
        torch.tensor([4.0, 8.0], requires_grad=True),
    ]
    halt_probs = torch.full((2, 4), 0.25, requires_grad=True)
    beta = 0.05

    total_loss, metrics = compute_ouro_loss(loop_losses, halt_probs, beta=beta)
    # Expected loss: batch0 avg = 2.5, batch1 avg = 5.0 -> mean = 3.75
    expected_entropy = math.log(4.0)
    assert pytest.approx(float(metrics["expected_loss"]), abs=1e-5) == 3.75
    assert pytest.approx(float(metrics["entropy"]), abs=1e-5) == expected_entropy
    assert pytest.approx(float(metrics["reg_term"]), abs=1e-5) == -beta * expected_entropy
    assert pytest.approx(float(metrics["mean_loops"]), abs=1e-5) == 2.5
    assert pytest.approx(float(total_loss.item()), abs=1e-5) == 3.75 - beta * expected_entropy

    total_loss.backward()
    assert halt_probs.grad is not None
    assert all(loss_t.grad is not None for loss_t in loop_losses)


def test_compute_ouro_loss_1d_tensor_and_prior_kl():
    # 1D loop_losses (R,) broadcast across batch, plus KL to prior_probs
    losses_1d = torch.tensor([4.0, 2.0, 1.0])
    halt_probs = torch.tensor([[0.2, 0.5, 0.3], [0.2, 0.5, 0.3]])
    prior_1d = torch.tensor([0.2, 0.5, 0.3])

    total_same, metrics_same = compute_ouro_loss(
        losses_1d, halt_probs, beta=0.1, prior_probs=prior_1d
    )
    assert pytest.approx(float(metrics_same["reg_term"]), abs=1e-6) == 0.0
    assert pytest.approx(float(total_same.item()), abs=1e-5) == 0.2 * 4.0 + 0.5 * 2.0 + 0.3 * 1.0

    # Different 2D prior yields strictly positive KL regularization term
    prior_2d = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]])
    total_diff, metrics_diff = compute_ouro_loss(
        losses_1d.unsqueeze(0).expand(2, 3), halt_probs, beta=0.1, prior_probs=prior_2d
    )
    assert float(metrics_diff["reg_term"]) > 0.0
    assert float(total_diff.item()) > float(metrics_diff["expected_loss"])


def test_compute_ouro_loss_validation_errors():
    halt = torch.full((2, 3), 1.0 / 3.0)
    with pytest.raises(ValueError, match="non-empty"):
        compute_ouro_loss([], halt)
    with pytest.raises(ValueError, match="shape"):
        compute_ouro_loss(torch.ones(3), torch.ones(3))
    with pytest.raises(ValueError, match="length"):
        compute_ouro_loss(torch.ones(4), halt)
    with pytest.raises(ValueError, match="shape"):
        compute_ouro_loss(torch.ones(3, 3), halt)
    with pytest.raises(ValueError, match="1D or 2D"):
        compute_ouro_loss(torch.ones(2, 3, 1), halt)


# ---------------------------------------------------------------------------
# LoopInputInjector
# ---------------------------------------------------------------------------


def test_loop_input_injector_all_variants():
    torch.manual_seed(0)
    h = torch.randn(2, 64, 32, requires_grad=True)
    e = torch.randn(2, 64, 32, requires_grad=True)

    # 1. concat
    inj_concat = LoopInputInjector(32, "concat")
    out_c = inj_concat(h, e)
    assert out_c.shape == (2, 64, 32)
    out_c.sum().backward()
    assert h.grad is not None and e.grad is not None

    # 2. ortho_inj: parallel e produces zero orthogonal component => out == h
    inj_ortho = LoopInputInjector(32, "ortho_inj")
    h_det = h.detach()
    out_parallel = inj_ortho(h_det, 3.5 * h_det)
    assert torch.allclose(out_parallel, h_det, atol=1e-5)
    out_general = inj_ortho(h_det, e.detach())
    assert out_general.shape == (2, 64, 32)
    assert not torch.allclose(out_general, h_det)

    # 3. dory_ngpt: outputs lie on the unit hypersphere (||out||_2 == 1)
    inj_dory = LoopInputInjector(32, "dory_ngpt")
    out_dory = inj_dory(h_det, e.detach())
    assert out_dory.shape == (2, 64, 32)
    norms = out_dory.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Invalid injection type
    with pytest.raises(ValueError, match="Unsupported injection_type"):
        LoopInputInjector(32, "invalid_mode")


# ---------------------------------------------------------------------------
# Core API: prelude / core_step / coda / trajectory / extrapolation
# ---------------------------------------------------------------------------


def test_loop_model_split_methods_and_extrapolation():
    torch.manual_seed(42)
    cfg = _tiny_loop_config(loop_regime="none", bias_type="bias64", default_loops=4)
    model = LoopChessTransformer(cfg).eval()
    assert model.shared_smolgen_proj is None
    x = _dummy_board(batch_size=2, channels=16, seed=1)

    with torch.no_grad():
        # Manual prelude -> core_step x R -> coda matches forward(x, num_loops=R)
        e = model.forward_prelude(x)
        h = e
        for r in range(3):
            h = model.forward_core_step(h, e, loop_idx=r)
        manual_out = model.forward_coda(h)
        direct_out = model(x, num_loops=3)
        assert torch.allclose(manual_out["policy_logits"], direct_out["policy_logits"], atol=1e-5)
        assert torch.allclose(manual_out["wdl_logits"], direct_out["wdl_logits"], atol=1e-5)

        # Test-time loop extrapolation across R = 1, 2, 4, 8
        for r_test in (1, 2, 4, 8):
            out_r, traj_r = model.forward_trajectory(
                x, num_loops=r_test, compute_all_loop_outputs=True
            )
            assert traj_r["num_loops"] == r_test
            assert len(traj_r["states"]) == r_test + 1
            assert len(traj_r["loop_outputs"]) == r_test
            assert out_r["policy_logits"].shape == (2, 64)
            assert torch.isfinite(out_r["policy_logits"]).all()

    with pytest.raises(ValueError, match="num_loops must be >= 1"):
        model(x, num_loops=0)


# ---------------------------------------------------------------------------
# Regime 1: ouro_halt
# ---------------------------------------------------------------------------


def test_regime_ouro_halt_forward_backward_and_fallback_gate():
    torch.manual_seed(10)
    cfg = _tiny_loop_config(loop_regime="ouro_halt", default_loops=4)
    model = LoopChessTransformer(cfg).train()
    x = _dummy_board(batch_size=2, channels=16, seed=2)

    out, traj = model.forward_trajectory(x, num_loops=4)
    assert traj["num_loops"] == 4
    assert len(traj["states"]) == 5
    assert len(traj["loop_outputs"]) == 4
    assert traj["halt_probs"] is not None
    assert traj["survival_probs"] is not None
    assert "halt_probs" in out
    assert out["halt_probs"].shape == (2, 4)
    assert torch.allclose(out["halt_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)

    # Compute Ouro loss across all 4 loops and backpropagate
    targets = torch.tensor([3, 7], dtype=torch.long)
    per_loop_ce = [
        nn.functional.cross_entropy(lo["policy_logits"], targets, reduction="none")
        for lo in traj["loop_outputs"]
    ]
    loss, metrics = compute_ouro_loss(per_loop_ce, out["halt_probs"], beta=0.01)
    assert torch.isfinite(loss)
    assert 1.0 <= float(metrics["mean_loops"]) <= 4.0
    loss.backward()

    assert model.halting_gate is not None
    gate_grads = [p.grad for p in model.halting_gate.parameters() if p.grad is not None]
    assert len(gate_grads) > 0

    # Exercise per-step fallback path in _compute_halting_distribution
    class _PerStepHazardGate(nn.Module):
        def forward(self, state: torch.Tensor) -> torch.Tensor:
            if state.ndim != 3:
                raise ValueError("Expects 3D (B, 64, d)")
            return torch.sigmoid(state.mean(dim=(1, 2)))

    model.halting_gate = _PerStepHazardGate()
    with torch.no_grad():
        hp, surv = model._compute_halting_distribution(traj["states"][1:])
    assert hp.shape == (2, 4)
    assert surv.shape == (2, 4)
    assert torch.allclose(hp.sum(dim=-1), torch.ones(2), atol=1e-5)


# ---------------------------------------------------------------------------
# Regime 2: huginn_dory (all 3 injectors + PLN sampling + truncated BPTT)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("injection_type", ["concat", "ortho_inj", "dory_ngpt"])
def test_regime_huginn_dory_all_injectors(injection_type: str):
    torch.manual_seed(20)
    cfg = _tiny_loop_config(
        loop_regime="huginn_dory",
        injection_type=injection_type,
        default_loops=3,
        bptt_k=2,
    )
    model = LoopChessTransformer(cfg).train()
    x = _dummy_board(batch_size=2, channels=16, seed=3)

    out, traj = model.forward_trajectory(x, num_loops=3)
    assert out["policy_logits"].shape == (2, 64)
    assert torch.isfinite(out["policy_logits"]).all()
    assert len(traj["loop_outputs"]) == 1  # only final coda when compute_all_loop_outputs=False
    assert traj["halt_probs"] is None

    loss = out["policy_logits"].pow(2).mean()
    loss.backward()
    assert model.input_injector is not None
    assert any(p.grad is not None for p in model.input_injector.parameters())


def test_regime_huginn_dory_pln_sampling_and_truncated_bptt():
    torch.manual_seed(30)
    cfg = _tiny_loop_config(
        loop_regime="huginn_dory",
        injection_type="concat",
        default_loops=4,
        max_loops=8,
        bptt_k=2,
    )
    model = LoopChessTransformer(cfg)
    x = _dummy_board(batch_size=2, channels=16, seed=4)

    # Eval mode with num_loops=None uses exact default_loops
    model.eval()
    _, traj_eval = model.forward_trajectory(x, num_loops=None)
    assert traj_eval["num_loops"] == 4

    # Train mode with num_loops=None invokes sample_pln_loops within [1, max_loops]
    model.train()
    _, traj_train = model.forward_trajectory(x, num_loops=None)
    assert 1 <= traj_train["num_loops"] <= cfg.max_loops

    # Truncated BPTT verification: R=5, bptt_k=2 => detach_before=3
    # Loops 0, 1, 2 run under torch.no_grad() and states[3] is detached;
    # loops 3, 4 retain autograd graph.
    out_trunc, traj_trunc = model.forward_trajectory(x, num_loops=5)
    states = traj_trunc["states"]
    assert len(states) == 6
    assert states[0].requires_grad is True  # prelude output e
    assert states[1].requires_grad is False
    assert states[2].requires_grad is False
    assert states[3].requires_grad is False  # detached boundary
    assert states[4].requires_grad is True
    assert states[5].requires_grad is True

    # Contrast with full BPTT (bptt_k >= R): all intermediate states retain grad
    cfg_full = _tiny_loop_config(
        loop_regime="huginn_dory",
        injection_type="concat",
        default_loops=4,
        bptt_k=5,
    )
    model_full = LoopChessTransformer(cfg_full).train()
    _, traj_full = model_full.forward_trajectory(x, num_loops=5)
    assert all(s.requires_grad for s in traj_full["states"])


# ---------------------------------------------------------------------------
# Regime 3: mor_expert_choice
# ---------------------------------------------------------------------------


def test_regime_mor_expert_choice_static_gather_scatter_and_invariants():
    torch.manual_seed(40)
    schedule = (64, 32, 16, 8)
    cfg = _tiny_loop_config(
        loop_regime="mor_expert_choice",
        default_loops=4,
        mor_schedule=schedule,
    )
    model = LoopChessTransformer(cfg).train()
    x = _dummy_board(batch_size=2, channels=16, seed=5)

    out, traj = model.forward_trajectory(x, num_loops=4)
    mor_masks = traj["mor_masks"]
    mor_scores = traj["mor_scores"]
    counts = traj["square_recursion_counts"]

    assert mor_masks is not None and len(mor_masks) == 4
    assert mor_scores is not None and len(mor_scores) == 4
    assert counts is not None and counts.shape == (2, 64)

    # Every loop step selects exact static k_r squares per board
    for r, k_r in enumerate(schedule):
        mask_r = mor_masks[r]
        scores_r = mor_scores[r]
        assert mask_r.shape == (2, 64)
        assert scores_r.shape == (2, 64)
        assert torch.allclose(mask_r.sum(dim=-1), torch.full((2,), float(k_r)))
        assert ((scores_r > 0.0) & (scores_r < 1.0)).all()

    # Total square_recursion_counts matches sum of schedule capacities
    assert torch.allclose(counts.sum(dim=-1), torch.full((2,), float(sum(schedule))))

    # Unselected squares in a k_r < 64 step MUST remain bit-for-bit unchanged
    states = traj["states"]
    for r in (1, 2, 3):  # k_r = 32, 16, 8 < 64
        unselected = mor_masks[r] == 0.0
        diff = (states[r + 1] - states[r]).abs().max(dim=-1).values
        assert torch.all(diff[unselected] == 0.0)

    # Backward pass updates mor_router
    loss = out["policy_logits"].pow(2).mean()
    loss.backward()
    assert model.mor_router is not None
    assert model.mor_router.weight.grad is not None

    # Extrapolation beyond len(mor_schedule) clamps to final k_r=8
    with torch.no_grad():
        _, traj_ext = model.forward_trajectory(x, num_loops=6)
        assert len(traj_ext["mor_masks"]) == 6
        assert torch.allclose(traj_ext["mor_masks"][5].sum(dim=-1), torch.full((2,), 8.0))

    # Empty schedule fallback in _mor_capacity returns seq_len (64)
    model.config.mor_schedule = ()
    assert model._mor_capacity(0) == 64


def test_mor_expert_choice_active_indices_bias_indexing():
    from chessfm.chess_transformer.smolgen import (
        GeometricAttentionBias,
        SmolgenBias,
        StaticBias64,
    )

    torch.manual_seed(41)
    n_heads = 4
    active_idx = torch.tensor([[63, 56, 7, 0], [35, 28, 12, 4]], dtype=torch.long)  # (B=2, k_r=4)

    # 1. GeometricAttentionBias gathers (active_idx[i], active_idx[j]) from full (64, 64) table
    gab = GeometricAttentionBias(n_heads)
    with torch.no_grad():
        gab.rel_table.copy_(torch.randn_like(gab.rel_table))
    full_gab = gab(seq_len=64)  # (1, H, 64, 64)
    sub_gab = gab(seq_len=4, active_indices=active_idx)  # (B, H, 4, 4)
    assert sub_gab.shape == (2, n_heads, 4, 4)
    for b in range(2):
        idx = active_idx[b]
        expected = full_gab[0, :, idx][:, :, idx]
        assert torch.allclose(sub_gab[b], expected, atol=1e-6)
    # Confirm it differs from naive [:4, :4] prefix slice
    assert not torch.allclose(sub_gab[0], full_gab[0, :, :4, :4])

    # 2. StaticBias64 gathers exact active square pairs
    sb = StaticBias64(n_heads)
    with torch.no_grad():
        sb.bias.copy_(torch.randn_like(sb.bias))
    full_sb = sb(seq_len=64)
    sub_sb = sb(seq_len=4, active_indices=active_idx)
    assert sub_sb.shape == (2, n_heads, 4, 4)
    for b in range(2):
        idx = active_idx[b]
        assert torch.allclose(sub_sb[b], full_sb[0, :, idx][:, :, idx], atol=1e-6)

    # 3. SmolgenBias scatters active tokens to true square positions and gathers (idx, idx)
    d_model = 16
    smol = SmolgenBias(d_model=d_model, n_heads=n_heads, c_h=4, d_g=16, d_p=16, seq_len=64)
    shared_proj = torch.nn.Linear(16, 64 * 64, bias=False)
    h_active = torch.randn(2, 4, d_model)
    # Build equivalent sparse 64-square board with h_active placed at active_idx
    h_full = torch.zeros(2, 64, d_model)
    h_full.scatter_(1, active_idx.unsqueeze(-1).expand(-1, -1, d_model), h_active)
    bias_from_full = smol(h_full, shared_proj)  # (2, H, 64, 64)
    bias_from_active = smol(h_active, shared_proj, active_indices=active_idx)  # (2, H, 4, 4)
    assert bias_from_active.shape == (2, n_heads, 4, 4)
    for b in range(2):
        idx = active_idx[b]
        assert torch.allclose(bias_from_active[b], bias_from_full[b, :, idx][:, :, idx], atol=1e-5)

    # 4. End-to-end LoopChessTransformer with mor_expert_choice + smolgen_gab runs cleanly
    cfg = _tiny_loop_config(
        loop_regime="mor_expert_choice",
        default_loops=3,
        mor_schedule=(64, 16, 8),
        bias_type="smolgen_gab",
    )
    model = LoopChessTransformer(cfg).eval()
    x = _dummy_board(batch_size=2, channels=16, seed=9)
    with torch.no_grad():
        out = model(x, num_loops=3)
    assert torch.isfinite(out["policy_logits"]).all()


# ---------------------------------------------------------------------------
# Regime 4: uploop_loopres & upcycle_dense_to_loop
# ---------------------------------------------------------------------------


def test_regime_uploop_loopres_and_upcycle_dense_to_loop():
    torch.manual_seed(50)
    dense_cfg = ChessTransformerConfig(
        name="dense_4l",
        n_layers=4,
        d_model=32,
        n_heads=4,
        d_ff=64,
        input_channels=16,
        smolgen_c_h=4,
        smolgen_d_g=16,
        smolgen_d_p=16,
        num_policy_moves=64,
        hl_gauss_bins=16,
        pv_horizon=2,
    )
    dense_model = ChessTransformer(dense_cfg).eval()
    loop_model = upcycle_dense_to_loop(dense_model).eval()

    assert loop_model.config.loop_regime == "uploop_loopres"
    assert len(loop_model.prelude_blocks) == 1
    assert len(loop_model.core_blocks) == 2
    assert len(loop_model.coda_blocks) == 1
    assert loop_model.loop_res_scales is not None
    assert loop_model.loop_embed is not None
    assert torch.allclose(loop_model.loop_res_scales, torch.ones_like(loop_model.loop_res_scales))
    assert torch.allclose(
        loop_model.loop_embed.weight, torch.zeros_like(loop_model.loop_embed.weight)
    )

    # Exact weight transfer verification across all modules
    for k, v in dense_model.embedder.state_dict().items():
        assert torch.equal(v, loop_model.embedder.state_dict()[k])
    for k, v in dense_model.final_norm.state_dict().items():
        assert torch.equal(v, loop_model.final_norm.state_dict()[k])
    for k, v in dense_model.heads.state_dict().items():
        assert torch.equal(v, loop_model.heads.state_dict()[k])
    assert dense_model.shared_smolgen_proj is not None
    assert loop_model.shared_smolgen_proj is not None
    for k, v in dense_model.shared_smolgen_proj.state_dict().items():
        assert torch.equal(v, loop_model.shared_smolgen_proj.state_dict()[k])
    for k, v in dense_model.blocks[0].state_dict().items():
        assert torch.equal(v, loop_model.prelude_blocks[0].state_dict()[k])
    for k, v in dense_model.blocks[1].state_dict().items():
        assert torch.equal(v, loop_model.core_blocks[0].state_dict()[k])
    for k, v in dense_model.blocks[2].state_dict().items():
        assert torch.equal(v, loop_model.core_blocks[1].state_dict()[k])
    for k, v in dense_model.blocks[3].state_dict().items():
        assert torch.equal(v, loop_model.coda_blocks[0].state_dict()[k])

    # Mathematical invariant: with loop_res_scales=1 and loop_embed=0, R=1 matches dense_model exactly
    x = _dummy_board(batch_size=2, channels=16, seed=6)
    with torch.no_grad():
        dense_out = dense_model(x)
        loop_out_1 = loop_model(x, num_loops=1)
        assert torch.allclose(dense_out["policy_logits"], loop_out_1["policy_logits"], atol=1e-5)
        assert torch.allclose(dense_out["wdl_logits"], loop_out_1["wdl_logits"], atol=1e-5)

        # Extrapolating beyond max_loops clamps loop_idx safely
        loop_out_ext = loop_model(x, num_loops=2)
        assert torch.isfinite(loop_out_ext["policy_logits"]).all()


@pytest.mark.parametrize(
    ("n_layers", "exp_p", "exp_k", "exp_c"),
    [
        (1, 0, 1, 0),
        (2, 1, 1, 0),
        (3, 1, 2, 0),
        (8, 2, 4, 2),
    ],
)
def test_upcycle_dense_to_loop_depth_splits(n_layers: int, exp_p: int, exp_k: int, exp_c: int):
    cfg = get_config(
        "tiny_test",
        n_layers=n_layers,
        d_model=32,
        n_heads=4,
        d_ff=64,
        input_channels=16,
        num_policy_moves=32,
    )
    dense = ChessTransformer(cfg).eval()
    looped = upcycle_dense_to_loop(dense).eval()
    assert len(looped.prelude_blocks) == exp_p
    assert len(looped.core_blocks) == exp_k
    assert len(looped.coda_blocks) == exp_c

    x = _dummy_board(batch_size=1, channels=16, seed=7)
    with torch.no_grad():
        out = looped(x, num_loops=2)
    assert out["policy_logits"].shape == (1, 32)
    assert torch.isfinite(out["policy_logits"]).all()


# ---------------------------------------------------------------------------
# Stage A Regression Tests (Fixes A2, A3, A5, A8, A10)
# ---------------------------------------------------------------------------


def test_rmsnorm_and_chess_block_preserve_bf16_under_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix A2: RMSNorm under BF16 autocast returns bf16 and keeps q/k/v in bf16 into SDPA."""
    from chessfm.chess_transformer import model as model_mod
    from chessfm.chess_transformer.model import ChessBlock
    from chessfm.chess_transformer.smolgen import RMSNorm, attention_with_bias

    norm = RMSNorm(32)
    x_bf16 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y = norm(x_bf16)
    assert y.dtype == torch.bfloat16

    seen_dtypes: list[tuple[torch.dtype, torch.dtype, torch.dtype]] = []

    def _spy_attn(q, k, v, *args, **kwargs):
        seen_dtypes.append((q.dtype, k.dtype, v.dtype))
        return attention_with_bias(q, k, v, *args, **kwargs)

    monkeypatch.setattr(model_mod, "attention_with_bias", _spy_attn)
    cfg = _tiny_loop_config(loop_regime="none")
    block = ChessBlock(cfg)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        h_out, _ = block(torch.randn(2, 64, cfg.d_model, dtype=torch.bfloat16))
    assert seen_dtypes == [(torch.bfloat16, torch.bfloat16, torch.bfloat16)]
    assert h_out.dtype == torch.bfloat16


def test_ouro_halt_train_step_produces_nonzero_halting_gate_gradients() -> None:
    """Fix A3: train_step uses Ouro deep per-loop supervision so halting_gate.proj trains."""
    from chessfm.chess_transformer.heads import ChessMultiTaskLoss
    from chessfm.chess_transformer.train import train_step

    torch.manual_seed(101)
    cfg = _tiny_loop_config(loop_regime="ouro_halt", default_loops=3, num_policy_moves=64)
    model = LoopChessTransformer(cfg).train()
    loss_fn = ChessMultiTaskLoss(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = _dummy_board(batch_size=2, channels=cfg.input_channels, seed=11)
    targets = {
        "target_move": torch.tensor([1, 5], dtype=torch.long),
        "wdl_targets": torch.tensor([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]], dtype=torch.float32),
        "win_prob_01": torch.tensor([0.65, 0.45], dtype=torch.float32),
        "mlh_plies": torch.tensor([24, 30], dtype=torch.long),
        "pv_moves": torch.tensor([[2, 3], [4, 5]], dtype=torch.long),
    }

    assert model.halting_gate is not None
    w_before = model.halting_gate.proj.weight.detach().clone()
    metrics = train_step(model, (x, targets), loss_fn, opt, precision="fp32")

    assert math.isfinite(metrics["loss"])
    assert "ouro_expected_loss" in metrics
    assert "ouro_entropy" in metrics
    assert "ouro_mean_loops" in metrics
    assert model.halting_gate.proj.weight.grad is not None
    assert float(model.halting_gate.proj.weight.grad.abs().sum().item()) > 0.0
    assert not torch.equal(model.halting_gate.proj.weight.detach(), w_before)


def test_looped_model_emits_per_block_layer_max_attn_logits_and_qk_clip_clips_core_coda() -> None:
    """Fix A8: LoopChessTransformer emits layer_max_attn_logits across prelude+core+coda."""
    from chessfm.chess_transformer.train import _maybe_apply_qk_clip

    torch.manual_seed(102)
    cfg = _tiny_loop_config(
        loop_regime="ouro_halt",
        n_prelude=1,
        n_core=2,
        n_coda=1,
        default_loops=3,
    )
    model = LoopChessTransformer(cfg).eval()
    x = _dummy_board(batch_size=2, channels=cfg.input_channels, seed=12)

    with torch.no_grad():
        out, traj = model.forward_trajectory(x, num_loops=3)
    expected_blocks = cfg.n_prelude + cfg.n_core + cfg.n_coda
    assert "layer_max_attn_logits" in out
    assert out["layer_max_attn_logits"].shape == (expected_blocks,)
    assert torch.allclose(out["max_attn_logit"], out["layer_max_attn_logits"].amax(), atol=0.0)
    assert torch.equal(traj["layer_max_attn_logits"], out["layer_max_attn_logits"])

    # Clip ONLY core block 1 (index 2) and coda block 0 (index 3); leave prelude 0 & core 0 untouched
    prelude0_before = model.prelude_blocks[0].qkv_proj.weight.detach().clone()
    core0_before = model.core_blocks[0].qkv_proj.weight.detach().clone()
    core1_before = model.core_blocks[1].qkv_proj.weight.detach().clone()
    coda0_before = model.coda_blocks[0].qkv_proj.weight.detach().clone()

    fake_out = {
        "layer_max_attn_logits": torch.tensor([10.0, 20.0, 200.0, 400.0]),
        "max_attn_logit": torch.tensor(400.0),
    }
    max_val = _maybe_apply_qk_clip(model, fake_out, qk_clip_tau=100.0)
    assert max_val == pytest.approx(400.0)

    assert torch.equal(model.prelude_blocks[0].qkv_proj.weight, prelude0_before)
    assert torch.equal(model.core_blocks[0].qkv_proj.weight, core0_before)

    qk_rows = (2 * core1_before.shape[0]) // 3
    assert torch.allclose(
        model.core_blocks[1].qkv_proj.weight[:qk_rows],
        core1_before[:qk_rows] * math.sqrt(100.0 / 200.0),
        atol=1e-6,
    )
    assert torch.equal(model.core_blocks[1].qkv_proj.weight[qk_rows:], core1_before[qk_rows:])
    assert torch.allclose(
        model.coda_blocks[0].qkv_proj.weight[:qk_rows],
        coda0_before[:qk_rows] * math.sqrt(100.0 / 400.0),
        atol=1e-6,
    )
    assert torch.equal(model.coda_blocks[0].qkv_proj.weight[qk_rows:], coda0_before[qk_rows:])


@pytest.mark.parametrize("injection_type", ["concat", "ortho_inj", "dory_ngpt"])
def test_huginn_dory_explicit_num_loops_traces_with_zero_dynamo_breaks(
    injection_type: str,
) -> None:
    """Fix A5: Passing explicit num_loops to huginn_dory yields 0 torch._dynamo graph breaks."""
    cfg = _tiny_loop_config(
        loop_regime="huginn_dory",
        injection_type=injection_type,
        default_loops=3,
        bptt_k=2,
    )
    model = LoopChessTransformer(cfg).train()
    x = _dummy_board(batch_size=2, channels=cfg.input_channels, seed=13)

    explanation = torch._dynamo.explain(model)(x, num_loops=3)
    assert explanation.graph_break_count == 0


def test_mor_expert_choice_bf16_autocast_scatter_add_safety() -> None:
    """Fix A10: mor_expert_choice casts gated_delta to h.dtype under BF16 autocast."""
    cfg = _tiny_loop_config(
        loop_regime="mor_expert_choice",
        default_loops=3,
        mor_schedule=(64, 16, 8),
    )
    model = LoopChessTransformer(cfg).train()
    x = _dummy_board(batch_size=2, channels=cfg.input_channels, seed=14)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, num_loops=3)
    assert torch.isfinite(out["policy_logits"]).all()
    out["policy_logits"].float().pow(2).mean().backward()
    assert model.mor_router is not None and model.mor_router.weight.grad is not None


# ---------------------------------------------------------------------------
# Phase 2 Tests: loop_1m (< 940K params), fp32_embed_and_heads, ouro_halt eval coda-skip
# ---------------------------------------------------------------------------


def test_loop_1m_preset_exact_param_count_and_fp32_heads_under_bf16_autocast() -> None:
    """Verify loop_1m exact parameter count (928,291 < 940,000), pure GAB, and FP32 heads."""
    torch.manual_seed(2026)
    cfg = get_config("loop_1m")
    assert cfg.bias_type == "gab"
    assert cfg.policy_head_type == "lc0_attn"
    assert cfg.policy_head_dim == 128
    assert cfg.value_compress_dim == 4
    assert cfg.value_trunk_dim == 64
    assert cfg.fp32_embed_and_heads is True
    assert cfg.loop_regime == "ouro_halt"
    assert (cfg.n_prelude, cfg.n_core, cfg.n_coda) == (1, 3, 1)

    model = LoopChessTransformer(cfg)
    assert model.shared_smolgen_proj is None
    assert model.parameter_count() == 928_291
    assert model.parameter_count() < 940_000
    assert len(list(model.parameters())) == 73

    x = torch.randn(2, 64, 112, dtype=torch.float32)
    model.eval()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, num_loops=4)
    for key in ("policy_logits", "hl_gauss_logits", "wdl_logits", "mlh", "pv_logits", "halt_probs"):
        assert out[key].dtype == torch.float32, f"{key} had dtype {out[key].dtype}"
        assert torch.isfinite(out[key]).all(), f"{key} had non-finite values"

    # Also verify non-autocast bfloat16 input upcasts cleanly to FP32 heads
    with torch.no_grad():
        out_bf16_in = model(x.to(torch.bfloat16), num_loops=2)
    assert out_bf16_in["policy_logits"].dtype == torch.float32
    assert out_bf16_in["halt_probs"].dtype == torch.float32

    # Training pass under BF16 autocast produces finite gradients everywhere
    model.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_tr = model(x, num_loops=3, return_loop_outputs=True)
    assert len(out_tr["loop_outputs"]) == 3
    loss = (
        out_tr["policy_logits"].pow(2).mean()
        + out_tr["wdl_logits"].pow(2).mean()
        + out_tr["hl_gauss_logits"].pow(2).mean()
        + out_tr["mlh"].pow(2).mean()
        + out_tr["pv_logits"].pow(2).mean()
        + out_tr["halt_probs"].pow(2).mean()
    )
    loss.backward()
    assert model.embedder.proj.weight.grad is not None
    assert torch.isfinite(model.embedder.proj.weight.grad).all()
    assert model.halting_gate is not None
    assert model.halting_gate.proj.weight.grad is not None


def test_ouro_halt_eval_coda_skip_exact_numerical_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In eval() mode, ouro_halt skips intermediate coda passes with exact numerical parity."""
    torch.manual_seed(77)
    cfg = _tiny_loop_config(loop_regime="ouro_halt", default_loops=6)
    model = LoopChessTransformer(cfg).eval()
    x = _dummy_board(batch_size=2, channels=cfg.input_channels, seed=19)

    coda_calls = 0
    orig_coda = model._forward_coda_with_logits

    def _counting_coda(h: torch.Tensor):
        nonlocal coda_calls
        coda_calls += 1
        return orig_coda(h)

    monkeypatch.setattr(model, "_forward_coda_with_logits", _counting_coda)

    with torch.inference_mode():
        # 1. Eval without compute_all_loop_outputs -> runs coda ONCE (not 6 times)
        out_fast, traj_fast = model.forward_trajectory(x, num_loops=6)
        assert coda_calls == 1
        assert len(traj_fast["loop_outputs"]) == 1
        assert len(traj_fast["states"]) == 7

        # 2. Eval with compute_all_loop_outputs=True -> runs coda 6 times (e.g. logit lens)
        coda_calls = 0
        out_full, traj_full = model.forward_trajectory(
            x, num_loops=6, compute_all_loop_outputs=True
        )
        assert coda_calls == 6
        assert len(traj_full["loop_outputs"]) == 6

    # Bit-exact parity across all outputs and halting probabilities
    for key in ("policy_logits", "wdl_logits", "hl_gauss_logits", "mlh", "pv_logits", "halt_probs"):
        max_diff = float((out_fast[key] - out_full[key]).abs().max().item())
        assert max_diff == 0.0, f"{key} max_diff={max_diff}"

    # 3. Train mode still runs coda at every loop for Ouro deep supervision
    model.train()
    coda_calls = 0
    _, traj_train = model.forward_trajectory(x, num_loops=6)
    assert coda_calls == 6
    assert len(traj_train["loop_outputs"]) == 6
