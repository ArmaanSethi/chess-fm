"""INTERP #19: Recurrent Attention-Head & Circuit Localization for Looped Chess Transformers.

Provides pure, weight-preserving mechanistic interpretability primitives for the
recurrent core attention heads of :class:`LoopChessTransformer` (e.g. ``6L x 8 = 48``
heads in ``core_blocks.0..5`` across loops ``r = 1..8`` on ``loop_50m``):

1. **Hook-Based Per-Head Extraction** (:func:`extract_core_head_outputs`,
   :func:`get_head_output`):
   Captures per-loop, per-layer, per-head pre-``o_proj`` attention outputs of shape
   ``(N, 64, d_head)``, dataset mean activations, and optional exact post-softmax
   attention matrices ``(N, 64, 64)`` via read-only PyTorch forward pre-hooks without
   modifying model parameters or leaving dangling hooks.
2. **Causal Head Interventions & Cross-Model Patching**
   (:func:`run_with_head_intervention`, :func:`patch_heads_between_models`):
   Supports ``zero`` ablation, dataset ``mean`` ablation, and cross-model
   ``Base <-> PLN`` single-head or top-k head ``patch`` interventions across any
   subset of 1-indexed recurrent loops ``r = 1..R`` with continuous blending
   ``alpha in [0, 1]`` and zero weight mutation.
3. **Chess-Semantic Attention Routing Forensics**
   (:func:`build_chess_semantic_masks`, :func:`compute_head_attention_routing_scores`):
   Evaluates every ``(layer, head)`` on five perspective-canonicalized 64x64 chess
   relations (``king_safety``, ``attacker_defender``, ``piece_capture``,
   ``tactical_ray``, ``self_square``) via both active-row attention mass and
   uniform-baseline enrichment ratio, alongside per-loop Shannon attention entropy
   and loop-depth sharpening slopes.
4. **Statistical Head Localization & Circuit Sparsity**
   (:func:`evaluate_interp19_head_localization`, :func:`select_top_k_heads`):
   Computes per-head causal CP-loss impact, 3-class WDL Brier impact, legal top-1
   move flip rate (with Wilson 95% CI and flip-conditional CP-loss delta), paired
   permutation two-sided/one-sided p-values, 2,000-resample paired bootstrap 95% CIs,
   Holm-Bonferroni multiplicity adjustment across all tested heads, Gini circuit
   concentration, per-layer summaries, and optional Spearman structure-function
   coupling against attention routing scores.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import chess
import numpy as np
import torch

from chessfm.chess_transformer.looped_model import LoopChessTransformer
from chessfm.chess_transformer.model import ChessBlock
from chessfm.chess_transformer.move_vocab import IDX_TO_MOVE, legal_move_mask, unflip_move
from chessfm.interp.circuit_breaker import paired_bootstrap_mean_diff_ci
from chessfm.interp.interp14 import compute_move_cp_loss_metrics
from chessfm.interp.latent_safety import sanitize_for_json
from chessfm.interp.loop_dynamics import spearman_rank_correlation
from chessfm.interp.platos_key import holm_bonferroni_adjust, wilson_proportion_ci
from chessfm.interp.zero_grad_lab import paired_permutation_diff_pvalue

CHESS_SEMANTIC_ROUTING_METRICS: tuple[str, ...] = (
    "king_safety",
    "attacker_defender",
    "piece_capture",
    "tactical_ray",
    "self_square",
)

VALID_INTERVENTION_MODES: frozenset[str] = frozenset({"zero", "mean", "patch"})

_HEAD_ID_RE = re.compile(r"^L(\d+)H(\d+)$")

_BISHOP_DIRS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_ROOK_DIRS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))
_QUEEN_DIRS: tuple[tuple[int, int], ...] = _BISHOP_DIRS + _ROOK_DIRS


# ---------------------------------------------------------------------------
# Head Identifier & Indexing Utilities
# ---------------------------------------------------------------------------


def format_head_id(layer_idx: int, head_idx: int) -> str:
    """Format a canonical 0-indexed ``(layer_idx, head_idx)`` identifier ``L{l}H{h}``."""
    if layer_idx < 0 or head_idx < 0:
        raise ValueError(
            f"layer_idx and head_idx must be non-negative, got ({layer_idx}, {head_idx})"
        )
    return f"L{int(layer_idx)}H{int(head_idx)}"


def parse_head_id(head_id: str) -> tuple[int, int]:
    """Parse a canonical ``L{layer}H{head}`` string into ``(layer_idx, head_idx)``."""
    match = _HEAD_ID_RE.match(head_id.strip())
    if match is None:
        raise ValueError(f"Invalid head_id {head_id!r}; expected format 'L<layer>H<head>'")
    return int(match.group(1)), int(match.group(2))


def enumerate_core_heads(n_core: int, n_heads: int) -> list[tuple[int, int]]:
    """Return all ``(layer_idx, head_idx)`` pairs in canonical row-major order."""
    if n_core < 1 or n_heads < 1:
        raise ValueError(f"n_core and n_heads must be >= 1, got ({n_core}, {n_heads})")
    return [(layer_idx, head_idx) for layer_idx in range(n_core) for head_idx in range(n_heads)]


def get_head_output(
    extracted: Mapping[str, Any],
    *,
    loop: int,
    layer: int,
    head: int,
) -> torch.Tensor:
    """Return the ``(N, 64, d_head)`` activation tensor for a specific ``(loop, layer, head)``."""
    loops = tuple(int(r) for r in extracted["loops"])
    layers = tuple(int(layer_i) for layer_i in extracted["layers"])
    n_heads = int(extracted["n_heads"])
    if loop not in loops:
        raise KeyError(f"Loop {loop} not in extracted loops {loops}")
    if layer not in layers:
        raise KeyError(f"Layer {layer} not in extracted layers {layers}")
    if not (0 <= head < n_heads):
        raise IndexError(f"Head {head} out of range [0, {n_heads})")
    r_pos = loops.index(loop)
    l_pos = layers.index(layer)
    return extracted["head_outputs"][r_pos, l_pos, head]


# ---------------------------------------------------------------------------
# Internal Validation, Attention Math & Output Collation Helpers
# ---------------------------------------------------------------------------


def _validate_loop_model_and_input(
    model: LoopChessTransformer,
    x: torch.Tensor,
    num_loops: int | None,
) -> tuple[int, int, int, int, int]:
    if not hasattr(model, "core_blocks") or len(model.core_blocks) < 1:
        raise ValueError("model must expose a non-empty core_blocks ModuleList")
    if x.ndim != 3 or x.shape[0] < 1:
        raise ValueError(f"x must have shape (N, S, C) with N >= 1, got {tuple(x.shape)}")
    r_total = int(model.config.default_loops if num_loops is None else num_loops)
    if r_total < 1:
        raise ValueError(f"num_loops must be >= 1, got {r_total}")
    n_core = len(model.core_blocks)
    n_heads = int(model.config.n_heads)
    d_head = int(model.config.d_head)
    return r_total, n_core, n_heads, d_head, int(x.shape[0])


def _resolve_selected_layers(layers: Sequence[int] | None, n_core: int) -> tuple[int, ...]:
    if layers is None:
        return tuple(range(n_core))
    out: list[int] = []
    seen: set[int] = set()
    for layer_idx in layers:
        li = int(layer_idx)
        if not (0 <= li < n_core):
            raise ValueError(f"layer_idx {li} out of range [0, {n_core})")
        if li not in seen:
            seen.add(li)
            out.append(li)
    if not out:
        raise ValueError("layers must be non-empty when specified")
    return tuple(out)


def _resolve_selected_loops(loops: Sequence[int] | None, r_total: int) -> tuple[int, ...]:
    if loops is None:
        return tuple(range(1, r_total + 1))
    out: list[int] = []
    seen: set[int] = set()
    for loop_r in loops:
        ri = int(loop_r)
        if not (1 <= ri <= r_total):
            raise ValueError(f"loops are 1-indexed in [1, {r_total}], got {ri}")
        if ri not in seen:
            seen.add(ri)
            out.append(ri)
    if not out:
        raise ValueError("loops must be non-empty when specified")
    return tuple(out)


def _compute_block_attention_probs(
    block: ChessBlock,
    x: torch.Tensor,
    *,
    shared_smolgen_proj: torch.nn.Linear | None = None,
    active_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact post-softmax attention weights ``(B, H, S, S)`` for ``ChessBlock``."""
    batch_size, seq_len, _ = x.shape
    h = block.norm1(x)
    qkv = block.qkv_proj(h).reshape(batch_size, seq_len, 3, block.n_heads, block.d_head)
    q, k, _ = qkv.unbind(dim=2)
    q = q.transpose(1, 2)  # (B, H, S, d_h)
    k = k.transpose(1, 2)

    if block.q_norm is not None:
        q = block.q_norm(q)
    if block.k_norm is not None:
        k = block.k_norm(k)

    bias = block._compute_bias(
        h,
        shared_smolgen_proj=shared_smolgen_proj,
        active_indices=active_indices,
    )
    scale = 1.0 / math.sqrt(block.d_head)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    if bias is not None:
        scores = scores + bias.float()
    return torch.softmax(scores, dim=-1)


def _collate_output_dicts(
    batch_outputs: Sequence[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Concatenate per-batch model output dicts onto CPU, aggregating scalar max-logits."""
    if not batch_outputs:
        return {}
    keys = list(batch_outputs[0].keys())
    collated: dict[str, torch.Tensor] = {}
    for key in keys:
        vals = [b[key].detach().cpu() for b in batch_outputs if key in b]
        if not vals:
            continue
        if key == "max_attn_logit":
            collated[key] = torch.stack(vals).amax()
        elif key == "layer_max_attn_logits":
            acc = vals[0].clone()
            for v in vals[1:]:
                acc = torch.maximum(acc, v)
            collated[key] = acc
        else:
            collated[key] = torch.cat(vals, dim=0)
    return collated


def _resolve_batch_size(batch_size: int | None, n_samples: int) -> int:
    if batch_size is None:
        return n_samples
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    return min(bs, n_samples)


# ---------------------------------------------------------------------------
# 1. Core Attention-Head Activation & Attention-Pattern Extraction
# ---------------------------------------------------------------------------


def extract_core_head_outputs(
    model: LoopChessTransformer,
    x: torch.Tensor,
    *,
    num_loops: int | None = None,
    layers: Sequence[int] | None = None,
    loops: Sequence[int] | None = None,
    batch_size: int | None = None,
    return_attention_weights: bool = False,
    return_outputs: bool = True,
    return_loop_outputs: bool = False,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Extract per-loop, per-layer, per-head ``(N, 64, d_head)`` core attention outputs.

    Hooks ``core_blocks[l].o_proj`` via a read-only ``forward_pre_hook`` so model
    parameters are never modified and all hooks are guaranteed to be removed even
    if an exception occurs.

    Args:
        model: Target :class:`LoopChessTransformer` (caller should place in ``eval()``).
        x: Input board planes of shape ``(N, 64, C_in)``.
        num_loops: Total recurrent loops ``R`` to execute (defaults to ``config.default_loops``).
        layers: Optional 0-indexed subset of core layers in ``[0, n_core)``.
        loops: Optional 1-indexed subset of loops in ``[1, R]`` to record.
        batch_size: Optional mini-batch size for CPU/RAM-bounded extraction.
        return_attention_weights: If ``True``, also compute and return exact post-softmax
            attention matrices of shape ``(R_sel, L_sel, H, N, S, S)``.
        return_outputs: If ``True``, include collated final model outputs dict.
        return_loop_outputs: If ``True``, include collated per-loop outputs list.
        dtype: Storage dtype on CPU for extracted head tensors (default ``float32``).

    Returns:
        Dictionary containing:
        - ``"head_outputs"``: ``Tensor`` of shape ``(R_sel, L_sel, H, N, S, d_head)``.
          Indexing ``head_outputs[r_pos, l_pos, h]`` yields ``(N, S, d_head)``.
        - ``"head_means"``: ``Tensor`` of shape ``(R_sel, L_sel, H, S, d_head)``
          (dataset mean over ``N``, directly usable for ``mode="mean"`` ablation).
        - ``"attention_weights"``: ``Tensor`` of shape ``(R_sel, L_sel, H, N, S, S)``
          if ``return_attention_weights=True`` else ``None``.
        - ``"outputs"`` / ``"loop_outputs"`` and shape/index metadata.
    """
    r_total, n_core, n_heads, d_head, n_samples = _validate_loop_model_and_input(
        model, x, num_loops
    )
    selected_layers = _resolve_selected_layers(layers, n_core)
    selected_loops = _resolve_selected_loops(loops, r_total)
    loop_set = set(selected_loops)
    step_bs = _resolve_batch_size(batch_size, n_samples)

    head_chunks: dict[tuple[int, int], list[torch.Tensor]] = {
        (r, l_idx): [] for r in selected_loops for l_idx in selected_layers
    }
    attn_chunks: dict[tuple[int, int], list[torch.Tensor]] = (
        {(r, l_idx): [] for r in selected_loops for l_idx in selected_layers}
        if return_attention_weights
        else {}
    )
    final_output_batches: list[dict[str, torch.Tensor]] = []
    loop_output_batches: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(r_total)]

    oproj_counts: dict[int, int] = {l_idx: 0 for l_idx in selected_layers}
    block_counts: dict[int, int] = {l_idx: 0 for l_idx in selected_layers}
    handles: list[Any] = []

    def _make_oproj_hook(layer_idx: int) -> Any:
        def _hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> None:
            oproj_counts[layer_idx] += 1
            cur_r = oproj_counts[layer_idx]
            if cur_r not in loop_set:
                return
            inp = args[0]
            b_cur, s_cur, _ = inp.shape
            per_head = (
                inp.detach()
                .reshape(b_cur, s_cur, n_heads, d_head)
                .permute(2, 0, 1, 3)  # (H, B_cur, S, d_head)
                .to(device="cpu", dtype=dtype)
                .contiguous()
            )
            head_chunks[(cur_r, layer_idx)].append(per_head)

        return _hook

    def _make_attn_hook(layer_idx: int) -> Any:
        def _hook(
            module: torch.nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> None:
            block_counts[layer_idx] += 1
            cur_r = block_counts[layer_idx]
            if cur_r not in loop_set:
                return
            assert isinstance(module, ChessBlock)
            x_in = args[0]
            shared_proj = kwargs.get("shared_smolgen_proj", args[1] if len(args) > 1 else None)
            active_idx = kwargs.get("active_indices", args[2] if len(args) > 2 else None)
            probs = _compute_block_attention_probs(
                module,
                x_in,
                shared_smolgen_proj=shared_proj,
                active_indices=active_idx,
            )  # (B_cur, H, S, S)
            attn_chunks[(cur_r, layer_idx)].append(
                probs.detach()
                .permute(1, 0, 2, 3)  # (H, B_cur, S, S)
                .to(device="cpu", dtype=dtype)
                .contiguous()
            )

        return _hook

    try:
        for l_idx in selected_layers:
            block = model.core_blocks[l_idx]
            handles.append(block.o_proj.register_forward_pre_hook(_make_oproj_hook(l_idx)))
            if return_attention_weights:
                handles.append(
                    block.register_forward_pre_hook(_make_attn_hook(l_idx), with_kwargs=True)
                )

        with torch.no_grad():
            for start in range(0, n_samples, step_bs):
                for l_idx in selected_layers:
                    oproj_counts[l_idx] = 0
                    block_counts[l_idx] = 0
                xb = x[start : start + step_bs]
                out, traj = model.forward_trajectory(
                    xb,
                    num_loops=r_total,
                    compute_all_loop_outputs=return_loop_outputs,
                )
                if return_outputs:
                    final_output_batches.append(out)
                if return_loop_outputs:
                    for r_i, loop_out in enumerate(traj["loop_outputs"]):
                        loop_output_batches[r_i].append(loop_out)
    finally:
        for handle in handles:
            handle.remove()

    # Assemble (R_sel, L_sel, H, N, S, d_head)
    head_rows: list[torch.Tensor] = []
    for r in selected_loops:
        layer_rows = [
            torch.cat(head_chunks[(r, l_idx)], dim=1)  # (H, N, S, d_head)
            for l_idx in selected_layers
        ]
        head_rows.append(torch.stack(layer_rows, dim=0))  # (L_sel, H, N, S, d_head)
    head_outputs = torch.stack(head_rows, dim=0).contiguous()
    head_means = head_outputs.float().mean(dim=3).to(dtype).contiguous()

    attention_weights: torch.Tensor | None = None
    if return_attention_weights:
        attn_rows: list[torch.Tensor] = []
        for r in selected_loops:
            a_layer_rows = [
                torch.cat(attn_chunks[(r, l_idx)], dim=1)  # (H, N, S, S)
                for l_idx in selected_layers
            ]
            attn_rows.append(torch.stack(a_layer_rows, dim=0))
        attention_weights = torch.stack(attn_rows, dim=0).contiguous()

    collated_outputs = _collate_output_dicts(final_output_batches) if return_outputs else None
    collated_loops = (
        [_collate_output_dicts(b_list) for b_list in loop_output_batches]
        if return_loop_outputs
        else None
    )

    return {
        "head_outputs": head_outputs,
        "head_means": head_means,
        "attention_weights": attention_weights,
        "outputs": collated_outputs,
        "loop_outputs": collated_loops,
        "num_loops": r_total,
        "loops": selected_loops,
        "layers": selected_layers,
        "n_core": n_core,
        "n_heads": n_heads,
        "d_head": d_head,
        "n_samples": n_samples,
        "seq_len": int(head_outputs.shape[4]),
    }


# ---------------------------------------------------------------------------
# 2. Causal Head Interventions (Zero, Mean, Cross-Model Base <-> PLN Patching)
# ---------------------------------------------------------------------------


def _resolve_mean_target(
    mean_head_outputs: torch.Tensor | Mapping[Any, Any],
    *,
    loop_r: int,
    layer_idx: int,
    head_idx: int,
) -> torch.Tensor:
    """Resolve a ``(S, d_head)`` mean activation tensor for ``(loop_r, layer_idx, head_idx)``."""
    if isinstance(mean_head_outputs, Mapping):
        if "head_means" in mean_head_outputs and "loops" in mean_head_outputs:
            loops = tuple(int(r) for r in mean_head_outputs["loops"])
            layers = tuple(int(l_i) for l_i in mean_head_outputs["layers"])
            if loop_r not in loops or layer_idx not in layers:
                raise KeyError(
                    f"mean_head_outputs cache missing (loop={loop_r}, layer={layer_idx}); "
                    f"available loops={loops}, layers={layers}"
                )
            t = mean_head_outputs["head_means"][
                loops.index(loop_r), layers.index(layer_idx), head_idx
            ]
        elif (loop_r, layer_idx, head_idx) in mean_head_outputs:
            t = mean_head_outputs[(loop_r, layer_idx, head_idx)]
        else:
            raise KeyError(f"mean_head_outputs mapping missing key {(loop_r, layer_idx, head_idx)}")
    elif isinstance(mean_head_outputs, torch.Tensor):
        if mean_head_outputs.ndim == 5:
            # (R, L, H, S, d_head)
            t = mean_head_outputs[loop_r - 1, layer_idx, head_idx]
        elif mean_head_outputs.ndim == 4:
            # Loop-invariant (L, H, S, d_head)
            t = mean_head_outputs[layer_idx, head_idx]
        else:
            raise ValueError(
                f"mean_head_outputs tensor must be 4D or 5D, got shape {tuple(mean_head_outputs.shape)}"
            )
    else:
        raise TypeError(f"Unsupported mean_head_outputs type: {type(mean_head_outputs).__name__}")

    if t.ndim == 3 and t.shape[0] == 1:
        t = t.squeeze(0)
    if t.ndim != 2:
        raise ValueError(f"Resolved mean tensor must have shape (S, d_head), got {tuple(t.shape)}")
    return t


def _resolve_donor_target(
    donor_head_outputs: torch.Tensor | Mapping[Any, Any],
    *,
    loop_r: int,
    layer_idx: int,
    head_idx: int,
    batch_start: int,
    batch_end: int,
    expected_n: int,
) -> torch.Tensor:
    """Resolve a ``(B_cur, S, d_head)`` donor activation slice for cross-model head patching."""
    if isinstance(donor_head_outputs, Mapping):
        if "head_outputs" in donor_head_outputs and "loops" in donor_head_outputs:
            loops = tuple(int(r) for r in donor_head_outputs["loops"])
            layers = tuple(int(l_i) for l_i in donor_head_outputs["layers"])
            if loop_r not in loops or layer_idx not in layers:
                raise KeyError(
                    f"donor_head_outputs cache missing (loop={loop_r}, layer={layer_idx}); "
                    f"available loops={loops}, layers={layers}"
                )
            full = donor_head_outputs["head_outputs"][
                loops.index(loop_r), layers.index(layer_idx), head_idx
            ]
        elif (loop_r, layer_idx, head_idx) in donor_head_outputs:
            full = donor_head_outputs[(loop_r, layer_idx, head_idx)]
        else:
            raise KeyError(
                f"donor_head_outputs mapping missing key {(loop_r, layer_idx, head_idx)}"
            )
    elif isinstance(donor_head_outputs, torch.Tensor):
        if donor_head_outputs.ndim != 6:
            raise ValueError(
                "donor_head_outputs tensor must have shape (R, L, H, N, S, d_head), "
                f"got {tuple(donor_head_outputs.shape)}"
            )
        full = donor_head_outputs[loop_r - 1, layer_idx, head_idx]
    else:
        raise TypeError(f"Unsupported donor_head_outputs type: {type(donor_head_outputs).__name__}")

    if full.ndim != 3 or full.shape[0] != expected_n:
        raise ValueError(
            f"Resolved donor tensor must have shape ({expected_n}, S, d_head), "
            f"got {tuple(full.shape)}"
        )
    return full[batch_start:batch_end]


def run_with_head_intervention(
    model: LoopChessTransformer,
    x: torch.Tensor,
    *,
    heads: Sequence[tuple[int, int]],
    mode: Literal["zero", "mean", "patch"] = "zero",
    loops: Sequence[int] | None = None,
    num_loops: int | None = None,
    mean_head_outputs: torch.Tensor | Mapping[Any, Any] | None = None,
    donor_head_outputs: torch.Tensor | Mapping[Any, Any] | None = None,
    alpha: float = 1.0,
    batch_size: int | None = None,
    return_loop_outputs: bool = False,
) -> dict[str, Any]:
    """Run ``model`` under a weight-preserving causal head intervention.

    Intercepts ``core_blocks[l].o_proj`` inputs via a temporary ``forward_pre_hook``
    on only the intervened layers, modifying strictly the target ``(layer, head)``
    slices on the specified 1-indexed loops ``loops`` without mutating model weights.

    Supports three intervention modes:
    - ``"zero"``: scales head output by ``(1 - alpha)`` (exact zero at ``alpha=1.0``).
    - ``"mean"``: blends head output toward dataset mean ``mean_head_outputs``.
    - ``"patch"``: cross-model ``Base <-> PLN`` single-head or top-k head patching
      toward ``donor_head_outputs`` (accepts output dict from
      :func:`extract_core_head_outputs`, a 6D tensor, or a ``(loop, layer, head)`` map).

    Args:
        model: Recipient :class:`LoopChessTransformer`.
        x: Input board planes ``(N, 64, C_in)``.
        heads: Non-empty sequence of ``(layer_idx, head_idx)`` pairs to intervene on.
        mode: One of ``"zero"``, ``"mean"``, or ``"patch"``.
        loops: Optional 1-indexed loops in ``[1, R]`` to intervene on (default: all).
        num_loops: Total loops ``R`` to execute (defaults to ``config.default_loops``).
        mean_head_outputs: Required when ``mode == "mean"``.
        donor_head_outputs: Required when ``mode == "patch"``.
        alpha: Blend strength in ``[0.0, 1.0]`` (``0.0`` = exact identity, ``1.0`` = full).
        batch_size: Optional mini-batch size.
        return_loop_outputs: If ``True``, also return collated per-loop outputs.

    Returns:
        Dictionary with ``"outputs"``, ``"loop_outputs"``, and ``"intervention"`` metadata.
    """
    r_total, n_core, n_heads, d_head, n_samples = _validate_loop_model_and_input(
        model, x, num_loops
    )
    if mode not in VALID_INTERVENTION_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_INTERVENTION_MODES)}, got {mode!r}")
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha!r}")
    if not heads:
        raise ValueError("heads must be a non-empty sequence of (layer_idx, head_idx) pairs")
    if mode == "mean" and mean_head_outputs is None:
        raise ValueError("mean_head_outputs is required when mode == 'mean'")
    if mode == "patch" and donor_head_outputs is None:
        raise ValueError("donor_head_outputs is required when mode == 'patch'")

    selected_loops = _resolve_selected_loops(loops, r_total)
    loop_set = set(selected_loops)

    # Validate & group target heads by layer_idx preserving order.
    canonical_heads: list[tuple[int, int]] = []
    seen_heads: set[tuple[int, int]] = set()
    heads_by_layer: dict[int, list[int]] = {}
    for layer_idx, head_idx in heads:
        li, hi = int(layer_idx), int(head_idx)
        if not (0 <= li < n_core):
            raise ValueError(f"layer_idx {li} out of range [0, {n_core})")
        if not (0 <= hi < n_heads):
            raise ValueError(f"head_idx {hi} out of range [0, {n_heads})")
        if (li, hi) not in seen_heads:
            seen_heads.add((li, hi))
            canonical_heads.append((li, hi))
            heads_by_layer.setdefault(li, []).append(hi)

    alpha_f = float(alpha)
    step_bs = _resolve_batch_size(batch_size, n_samples)

    layer_counts: dict[int, int] = {l_idx: 0 for l_idx in heads_by_layer}
    batch_bounds: list[int] = [0, 0]  # mutable [start, end] shared with hooks
    handles: list[Any] = []
    final_output_batches: list[dict[str, torch.Tensor]] = []
    loop_output_batches: list[list[dict[str, torch.Tensor]]] = [[] for _ in range(r_total)]

    def _make_patch_hook(layer_idx: int, target_heads: list[int]) -> Any:
        def _hook(_module: torch.nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
            layer_counts[layer_idx] += 1
            cur_r = layer_counts[layer_idx]
            if cur_r not in loop_set or alpha_f == 0.0:
                return None

            inp = args[0]
            b_cur, s_cur, d_model = inp.shape
            patched = inp.clone().reshape(b_cur, s_cur, n_heads, d_head)
            b_start, b_end = batch_bounds

            for hi in target_heads:
                orig_slice = patched[:, :, hi, :]
                if mode == "zero":
                    if alpha_f == 1.0:
                        patched[:, :, hi, :] = 0.0
                    else:
                        patched[:, :, hi, :] = orig_slice * (1.0 - alpha_f)
                elif mode == "mean":
                    assert mean_head_outputs is not None
                    mean_t = _resolve_mean_target(
                        mean_head_outputs,
                        loop_r=cur_r,
                        layer_idx=layer_idx,
                        head_idx=hi,
                    )
                    if mean_t.shape != (s_cur, d_head):
                        raise ValueError(
                            f"Mean target shape {tuple(mean_t.shape)} != expected {(s_cur, d_head)}"
                        )
                    target = mean_t.to(device=inp.device, dtype=inp.dtype).unsqueeze(0)
                    patched[:, :, hi, :] = (
                        target
                        if alpha_f == 1.0
                        else (1.0 - alpha_f) * orig_slice + alpha_f * target
                    )
                else:  # mode == "patch"
                    assert donor_head_outputs is not None
                    donor_t = _resolve_donor_target(
                        donor_head_outputs,
                        loop_r=cur_r,
                        layer_idx=layer_idx,
                        head_idx=hi,
                        batch_start=b_start,
                        batch_end=b_end,
                        expected_n=n_samples,
                    )
                    if donor_t.shape != (b_cur, s_cur, d_head):
                        raise ValueError(
                            f"Donor slice shape {tuple(donor_t.shape)} != expected "
                            f"{(b_cur, s_cur, d_head)}"
                        )
                    target = donor_t.to(device=inp.device, dtype=inp.dtype)
                    patched[:, :, hi, :] = (
                        target
                        if alpha_f == 1.0
                        else (1.0 - alpha_f) * orig_slice + alpha_f * target
                    )

            new_inp = patched.reshape(b_cur, s_cur, d_model)
            return (new_inp, *args[1:])

        return _hook

    try:
        for l_idx, target_heads in heads_by_layer.items():
            handles.append(
                model.core_blocks[l_idx].o_proj.register_forward_pre_hook(
                    _make_patch_hook(l_idx, target_heads)
                )
            )

        with torch.no_grad():
            for start in range(0, n_samples, step_bs):
                end = min(start + step_bs, n_samples)
                batch_bounds[0] = start
                batch_bounds[1] = end
                for l_idx in heads_by_layer:
                    layer_counts[l_idx] = 0
                xb = x[start:end]
                out, traj = model.forward_trajectory(
                    xb,
                    num_loops=r_total,
                    compute_all_loop_outputs=return_loop_outputs,
                )
                final_output_batches.append(out)
                if return_loop_outputs:
                    for r_i, loop_out in enumerate(traj["loop_outputs"]):
                        loop_output_batches[r_i].append(loop_out)
    finally:
        for handle in handles:
            handle.remove()

    return {
        "outputs": _collate_output_dicts(final_output_batches),
        "loop_outputs": (
            [_collate_output_dicts(b_list) for b_list in loop_output_batches]
            if return_loop_outputs
            else None
        ),
        "intervention": {
            "mode": mode,
            "heads": canonical_heads,
            "head_ids": [format_head_id(li, hi) for li, hi in canonical_heads],
            "loops": selected_loops,
            "num_loops": r_total,
            "alpha": alpha_f,
            "n_samples": n_samples,
        },
    }


def patch_heads_between_models(
    recipient_model: LoopChessTransformer,
    donor_model: LoopChessTransformer,
    x: torch.Tensor,
    *,
    heads: Sequence[tuple[int, int]],
    loops: Sequence[int] | None = None,
    num_loops: int | None = None,
    alpha: float = 1.0,
    batch_size: int | None = None,
    donor_cache: Mapping[str, Any] | None = None,
    return_loop_outputs: bool = False,
) -> dict[str, Any]:
    """Patch selected ``(layer, head)`` activations from ``donor_model`` into ``recipient_model``.

    Designed for bidirectional ``Base <-> PLN`` single-head and top-k head causal
    patching. When scanning all 48 heads, pass a precomputed ``donor_cache`` from
    :func:`extract_core_head_outputs` so the donor forward pass runs only once.
    """
    if donor_cache is None:
        unique_layers = sorted({int(li) for li, _ in heads})
        donor_cache = extract_core_head_outputs(
            donor_model,
            x,
            num_loops=num_loops,
            layers=unique_layers,
            loops=loops,
            batch_size=batch_size,
            return_attention_weights=False,
            return_outputs=False,
        )
    return run_with_head_intervention(
        recipient_model,
        x,
        heads=heads,
        mode="patch",
        loops=loops,
        num_loops=num_loops,
        donor_head_outputs=donor_cache,
        alpha=alpha,
        batch_size=batch_size,
        return_loop_outputs=return_loop_outputs,
    )


def decode_legal_top1_and_wdl(
    policy_logits: torch.Tensor | np.ndarray,
    wdl_logits: torch.Tensor | np.ndarray,
    fens: Sequence[str],
    *,
    flip_if_black: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Decode legal top-1 UCI moves and 3-class WDL probabilities ``(N, 3)`` from raw logits."""
    pol = (
        policy_logits.detach().cpu().numpy()
        if isinstance(policy_logits, torch.Tensor)
        else np.asarray(policy_logits)
    ).astype(np.float64, copy=False)
    wdl = (
        wdl_logits.detach().cpu().numpy()
        if isinstance(wdl_logits, torch.Tensor)
        else np.asarray(wdl_logits)
    ).astype(np.float64, copy=False)

    n = len(fens)
    if n == 0:
        raise ValueError("fens must be non-empty")
    if pol.ndim != 2 or pol.shape[0] != n:
        raise ValueError(f"policy_logits must have shape ({n}, V), got {pol.shape}")
    if wdl.shape != (n, 3):
        raise ValueError(f"wdl_logits must have shape ({n}, 3), got {wdl.shape}")

    shifted = wdl - np.max(wdl, axis=-1, keepdims=True)
    exp_wdl = np.exp(shifted)
    wdl_probs = exp_wdl / np.sum(exp_wdl, axis=-1, keepdims=True)

    top1_moves: list[str] = []
    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        lmask = legal_move_mask(board, flipped=flip_if_black)
        if not np.any(lmask):
            raise ValueError(f"Position {i} ({fen!r}) has no legal moves")
        masked = np.where(lmask, pol[i], -np.inf)
        best_idx = int(np.argmax(masked))
        canon_uci = IDX_TO_MOVE[best_idx]
        is_black = flip_if_black and (board.turn == chess.BLACK)
        top1_moves.append(unflip_move(canon_uci, is_black))

    return top1_moves, wdl_probs


# ---------------------------------------------------------------------------
# 3. Chess-Semantic Attention Routing Scores & Loop-Depth Entropy
# ---------------------------------------------------------------------------


def _king_ring_squares(king_sq: int) -> list[int]:
    kr, kf = divmod(king_sq, 8)
    ring: list[int] = []
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            nr, nf = kr + dr, kf + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                ring.append(nr * 8 + nf)
    return ring


def _sliding_ray_targets(
    board: chess.Board, sq: int, dirs: tuple[tuple[int, int], ...]
) -> list[int]:
    """Return direct-ray squares up to first blocker plus x-ray/pin second occupied square."""
    r0, f0 = divmod(sq, 8)
    targets: list[int] = []
    for dr, df in dirs:
        blockers = 0
        for step in range(1, 8):
            r, f = r0 + dr * step, f0 + df * step
            if not (0 <= r < 8 and 0 <= f < 8):
                break
            dst = r * 8 + f
            occ = board.piece_at(dst) is not None
            if blockers == 0:
                targets.append(dst)
                if occ:
                    blockers = 1
            else:
                if occ:
                    targets.append(dst)
                    break
    return targets


def build_chess_semantic_masks(
    fens: Sequence[str],
    *,
    flip_if_black: bool = True,
) -> dict[str, np.ndarray]:
    """Build perspective-aligned ``(N, 64, 64)`` boolean masks for five chess relations.

    Token indices match :func:`chessfm.chess_transformer.board_encoding.encode_fen_mode0`:
    when ``flip_if_black=True`` and Black is to move, every square ``sq`` is mapped
    to ``sq ^ 56`` (vertical rank flip).

    Mask semantics (``M[i, q, k] == True`` means query square ``q`` attending to
    key square ``k`` aligns with that chess relation):
    - ``"king_safety"``: King <-> king-ring shelter squares and enemy pieces attacking
      either king or its immediate 8-square ring (excluding diagonal ``q == k``).
    - ``"attacker_defender"``: Piece-to-piece attack or defense links between occupied
      squares (both directions, excluding ``q == k``).
    - ``"piece_capture"``: Legal capture ``from_sq <-> to_sq`` pairs.
    - ``"tactical_ray"``: Sliding-piece (B/R/Q) direct rays up to first blocker plus
      x-ray / pin / skewer connections to a second occupied piece on the same ray.
    - ``"self_square"``: Identity diagonal ``q == k`` (per-square residual retention).
    """
    n = len(fens)
    if n == 0:
        raise ValueError("fens must be non-empty")

    masks: dict[str, np.ndarray] = {
        name: np.zeros((n, 64, 64), dtype=bool) for name in CHESS_SEMANTIC_ROUTING_METRICS
    }
    diag = np.eye(64, dtype=bool)

    for idx, fen in enumerate(fens):
        board = chess.Board(fen)
        do_flip = flip_if_black and (board.turn == chess.BLACK)

        def _tok(sq: int, flip: bool = do_flip) -> int:
            return (sq ^ 56) if flip else sq

        # 1. Self-square retention
        masks["self_square"][idx] = diag

        # 2. King safety (king <-> ring + attackers of king ring <-> king)
        ks_mask = masks["king_safety"][idx]
        for color in (chess.WHITE, chess.BLACK):
            k_sq = board.king(color)
            if k_sq is None:
                continue
            k_tok = _tok(k_sq)
            ring = _king_ring_squares(k_sq)
            for r_sq in ring:
                if r_sq == k_sq:
                    continue
                r_tok = _tok(r_sq)
                ks_mask[k_tok, r_tok] = True
                ks_mask[r_tok, k_tok] = True
            enemy = not color
            ring_attackers: set[int] = set()
            for r_sq in ring:
                for att_sq in board.attackers(enemy, r_sq):
                    ring_attackers.add(att_sq)
            for att_sq in ring_attackers:
                att_tok = _tok(att_sq)
                if att_tok != k_tok:
                    ks_mask[att_tok, k_tok] = True
                    ks_mask[k_tok, att_tok] = True

        # 3. Attacker-defender (occupied piece -> occupied attacked/defended piece)
        ad_mask = masks["attacker_defender"][idx]
        piece_map = board.piece_map()
        occupied = set(piece_map.keys())
        for sq_from in occupied:
            f_tok = _tok(sq_from)
            for sq_to in board.attacks(sq_from):
                if sq_to in occupied and sq_to != sq_from:
                    t_tok = _tok(sq_to)
                    ad_mask[f_tok, t_tok] = True
                    ad_mask[t_tok, f_tok] = True

        # 4. Legal piece captures
        cap_mask = masks["piece_capture"][idx]
        for move in board.legal_moves:
            if board.is_capture(move):
                f_tok = _tok(move.from_square)
                t_tok = _tok(move.to_square)
                if f_tok != t_tok:
                    cap_mask[f_tok, t_tok] = True
                    cap_mask[t_tok, f_tok] = True

        # 5. Tactical sliding rays (direct + pin/skewer x-ray)
        ray_mask = masks["tactical_ray"][idx]
        for sq_s, piece in piece_map.items():
            if piece.piece_type == chess.BISHOP:
                dirs = _BISHOP_DIRS
            elif piece.piece_type == chess.ROOK:
                dirs = _ROOK_DIRS
            elif piece.piece_type == chess.QUEEN:
                dirs = _QUEEN_DIRS
            else:
                continue
            s_tok = _tok(sq_s)
            for sq_t in _sliding_ray_targets(board, sq_s, dirs):
                if sq_t != sq_s:
                    t_tok = _tok(sq_t)
                    ray_mask[s_tok, t_tok] = True
                    ray_mask[t_tok, s_tok] = True

    return masks


def compute_head_attention_routing_scores(
    attention_weights: torch.Tensor | np.ndarray,
    fens: Sequence[str],
    *,
    loops: Sequence[int] | None = None,
    layers: Sequence[int] | None = None,
    flip_if_black: bool = True,
    top_k: int = 5,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Score every ``(layer, head)`` on chess-semantic attention alignment & loop entropy.

    Args:
        attention_weights: Post-softmax attention weights of shape
            ``(R_sel, L_sel, H, N, 64, 64)`` (e.g. from
            :func:`extract_core_head_outputs` with ``return_attention_weights=True``).
        fens: Sequence of ``N`` board FEN strings matching axis 3 of ``attention_weights``.
        loops: Optional 1-indexed loop labels of length ``R_sel`` (default ``1..R_sel``).
        layers: Optional 0-indexed layer labels of length ``L_sel`` (default ``0..L_sel-1``).
        flip_if_black: Match vertical rank flip canonicalization for Black-to-move boards.
        top_k: Number of top heads to surface per metric in ``top_heads_by_metric``.
        eps: Numerical floor for Shannon entropy logarithms.

    Returns:
        JSON-sanitized dictionary containing per-head routing scores (active-row
        attention mass, uniform-baseline enrichment ratio, per-loop breakdown,
        dominant semantic role), per-head attention entropy across loops (mean, std,
        slope, late-minus-early), per-loop aggregate entropy profile, and top-k
        specialist head leaderboards.
    """
    attn = (
        attention_weights.detach().cpu().numpy()
        if isinstance(attention_weights, torch.Tensor)
        else np.asarray(attention_weights)
    ).astype(np.float64, copy=False)

    if attn.ndim != 6 or attn.shape[4:] != (64, 64):
        raise ValueError(
            f"attention_weights must have shape (R, L, H, N, 64, 64), got {tuple(attn.shape)}"
        )
    r_sel, l_sel, n_heads, n_samples, _, _ = attn.shape
    if len(fens) != n_samples:
        raise ValueError(f"len(fens)={len(fens)} does not match N={n_samples}")

    loop_labels = tuple(range(1, r_sel + 1)) if loops is None else tuple(int(r) for r in loops)
    layer_labels = tuple(range(l_sel)) if layers is None else tuple(int(li) for li in layers)
    if len(loop_labels) != r_sel:
        raise ValueError(f"len(loops)={len(loop_labels)} != R_sel={r_sel}")
    if len(layer_labels) != l_sel:
        raise ValueError(f"len(layers)={len(layer_labels)} != L_sel={l_sel}")

    masks = build_chess_semantic_masks(fens, flip_if_black=flip_if_black)

    # Precompute per-board active-row counts & uniform-baseline expected mass per metric.
    mask_stats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for metric in CHESS_SEMANTIC_ROUTING_METRICS:
        m_bool = masks[metric]  # (N, 64, 64)
        m_float = m_bool.astype(np.float64)
        row_counts = m_bool.sum(axis=-1)  # (N, 64)
        active_rows = (row_counts > 0).sum(axis=-1)  # (N,)
        active_boards = active_rows > 0  # (N,)
        # Under uniform attention (1/64 per key), mean mass across active rows is:
        # sum_{q,k} M[q,k] / (64 * active_rows)
        total_pairs = row_counts.sum(axis=-1).astype(np.float64)
        expected_uniform = np.where(
            active_boards,
            total_pairs / np.maximum(64.0 * active_rows.astype(np.float64), 1.0),
            0.0,
        )
        mask_stats[metric] = (
            m_float,
            active_rows.astype(np.float64),
            active_boards,
            expected_uniform,
        )

    # Compute Shannon entropy per (R, L, H, N): mean over the 64 query rows.
    clipped = np.clip(attn, eps, 1.0)
    ent_per_pos = -np.sum(attn * np.log(clipped), axis=-1).mean(axis=-1)  # (R, L, H, N)
    ent_by_rlh = ent_per_pos.mean(axis=-1)  # (R, L, H)

    loop_x = np.asarray(loop_labels, dtype=np.float64)
    loop_x_c = loop_x - float(np.mean(loop_x))
    loop_x_var = float(np.sum(loop_x_c * loop_x_c))

    per_head: dict[str, dict[str, Any]] = {}
    head_order: list[str] = []

    for l_pos, layer_idx in enumerate(layer_labels):
        for head_idx in range(n_heads):
            head_id = format_head_id(layer_idx, head_idx)
            head_order.append(head_id)
            h_attn = attn[:, l_pos, head_idx]  # (R, N, 64, 64)

            semantic_scores: dict[str, dict[str, Any]] = {}
            for metric in CHESS_SEMANTIC_ROUTING_METRICS:
                m_float, active_rows, active_boards, expected_uniform = mask_stats[metric]
                n_active = int(np.sum(active_boards))
                # Raw masked mass summed over (q, k) -> shape (R, N)
                raw_sum = np.einsum("rnqk,nqk->rn", h_attn, m_float)
                mass_by_loop: dict[str, float] = {}
                enrich_by_loop: dict[str, float] = {}
                loop_masses: list[float] = []
                loop_enriches: list[float] = []

                if n_active > 0:
                    denom_rows = active_rows[active_boards]  # (N_act,)
                    exp_act = expected_uniform[active_boards]  # (N_act,)
                    for r_pos, r_label in enumerate(loop_labels):
                        per_board_mass = raw_sum[r_pos, active_boards] / denom_rows
                        per_board_enrich = per_board_mass / np.maximum(exp_act, eps)
                        m_val = float(np.mean(per_board_mass))
                        e_val = float(np.mean(per_board_enrich))
                        mass_by_loop[str(r_label)] = m_val
                        enrich_by_loop[str(r_label)] = e_val
                        loop_masses.append(m_val)
                        loop_enriches.append(e_val)
                    mean_mass = float(np.mean(loop_masses))
                    mean_enrich = float(np.mean(loop_enriches))
                else:
                    for r_label in loop_labels:
                        mass_by_loop[str(r_label)] = 0.0
                        enrich_by_loop[str(r_label)] = 0.0
                    mean_mass = 0.0
                    mean_enrich = 0.0

                semantic_scores[metric] = {
                    "mean_mass": mean_mass,
                    "mean_enrichment": mean_enrich,
                    "mass_by_loop": mass_by_loop,
                    "enrichment_by_loop": enrich_by_loop,
                    "n_active_boards": n_active,
                }

            dominant_role = max(
                CHESS_SEMANTIC_ROUTING_METRICS,
                key=lambda m: semantic_scores[m]["mean_enrichment"],
            )

            h_ent_loops = ent_by_rlh[:, l_pos, head_idx]  # (R,)
            ent_by_loop = {
                str(r_label): float(h_ent_loops[r_pos]) for r_pos, r_label in enumerate(loop_labels)
            }
            if r_sel >= 2 and loop_x_var > 0.0:
                ent_slope = float(
                    np.sum(loop_x_c * (h_ent_loops - np.mean(h_ent_loops))) / loop_x_var
                )
                half = max(1, r_sel // 2)
                late_minus_early = float(np.mean(h_ent_loops[-half:]) - np.mean(h_ent_loops[:half]))
            else:
                ent_slope = 0.0
                late_minus_early = 0.0

            per_head[head_id] = {
                "head_id": head_id,
                "layer": layer_idx,
                "head": head_idx,
                "semantics": semantic_scores,
                "dominant_semantic_role": dominant_role,
                "entropy_mean": float(np.mean(h_ent_loops)),
                "entropy_std": float(np.std(h_ent_loops)),
                "entropy_by_loop": ent_by_loop,
                "entropy_slope": ent_slope,
                "entropy_late_minus_early": late_minus_early,
            }

    k_eff = max(1, min(int(top_k), len(head_order)))
    top_heads_by_metric: dict[str, list[str]] = {}
    for metric in CHESS_SEMANTIC_ROUTING_METRICS:
        ranked = sorted(
            head_order,
            key=lambda hid: per_head[hid]["semantics"][metric]["mean_enrichment"],
            reverse=True,
        )
        top_heads_by_metric[metric] = ranked[:k_eff]

    top_heads_by_metric["sharpest_entropy"] = sorted(
        head_order, key=lambda hid: per_head[hid]["entropy_mean"]
    )[:k_eff]
    top_heads_by_metric["broadest_entropy"] = sorted(
        head_order, key=lambda hid: per_head[hid]["entropy_mean"], reverse=True
    )[:k_eff]

    loop_entropy_profile: dict[str, dict[str, Any]] = {}
    for r_pos, r_label in enumerate(loop_labels):
        layer_means = {
            f"L{layer_idx}": float(np.mean(ent_by_rlh[r_pos, l_pos]))
            for l_pos, layer_idx in enumerate(layer_labels)
        }
        loop_entropy_profile[str(r_label)] = {
            "mean_entropy": float(np.mean(ent_by_rlh[r_pos])),
            "std_entropy": float(np.std(ent_by_rlh[r_pos])),
            "by_layer": layer_means,
        }

    return sanitize_for_json(
        {
            "n_samples": n_samples,
            "loops": list(loop_labels),
            "layers": list(layer_labels),
            "n_heads": n_heads,
            "n_total_heads": len(head_order),
            "flip_if_black": bool(flip_if_black),
            "head_order": head_order,
            "per_head": per_head,
            "top_heads_by_metric": top_heads_by_metric,
            "loop_entropy_profile": loop_entropy_profile,
        }
    )


# ---------------------------------------------------------------------------
# 4. Statistical Head Localization & Circuit Sparsity Evaluator
# ---------------------------------------------------------------------------


def compute_gini_coefficient(values: Sequence[float] | np.ndarray) -> float:
    """Compute exact Gini concentration index in ``[0, 1]`` for non-negative magnitudes."""
    arr = np.abs(np.asarray(values, dtype=np.float64).ravel())
    if arr.size == 0:
        return 0.0
    total = float(np.sum(arr))
    if total <= 1e-15:
        return 0.0
    sorted_vals = np.sort(arr)
    n = sorted_vals.size
    indices = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(indices * sorted_vals)) / (n * total) - (n + 1.0) / n)
    return float(np.clip(gini, 0.0, 1.0))


def _paired_impact_stats(
    intervened: np.ndarray,
    baseline: np.ndarray,
    *,
    n_bootstrap: int,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    perm = paired_permutation_diff_pvalue(
        intervened,
        baseline,
        n_permutations=n_permutations,
        seed=seed,
    )
    boot = paired_bootstrap_mean_diff_ci(
        intervened,
        baseline,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    diff = intervened - baseline
    return {
        "mean_intervened": float(np.mean(intervened)),
        "mean_baseline": float(np.mean(baseline)),
        "delta": float(np.mean(diff)),
        "std_delta": float(np.std(diff)),
        "ci95_low": float(boot["ci_low"]),
        "ci95_high": float(boot["ci_high"]),
        "p_two_sided": float(perm["p_two_sided"]),
        "p_one_sided_greater": float(perm["p_one_sided_greater"]),
        "p_one_sided_less": float(perm["p_one_sided_less"]),
        "exact_perm": bool(perm["exact"]),
        "n_nonzero": int(perm["n_nonzero"]),
    }


def evaluate_interp19_head_localization(
    *,
    baseline_cp_losses: Sequence[float] | np.ndarray,
    baseline_wdl_probs: np.ndarray,
    baseline_top1_moves: Sequence[str],
    sf_wdl_probs: np.ndarray,
    head_cp_losses: Mapping[str, Sequence[float] | np.ndarray],
    head_wdl_probs: Mapping[str, np.ndarray],
    head_top1_moves: Mapping[str, Sequence[str]],
    baseline_sf_top1: Sequence[bool] | np.ndarray | None = None,
    head_sf_top1: Mapping[str, Sequence[bool] | np.ndarray] | None = None,
    routing_summary: Mapping[str, Any] | None = None,
    n_bootstrap: int = 2000,
    n_permutations: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
    top_k: int = 10,
) -> dict[str, Any]:
    """Evaluate per-head causal CP-loss, WDL Brier, and top-1 flip impacts with Holm-Bonferroni.

    Designed for full 48-head (``6L x 8``) recurrent core localization scans (ablation
    or cross-model ``Base <-> PLN`` patching). All deltas follow the convention
    ``intervened - baseline``:
    - Under ablation, ``delta_cp_loss > 0`` marks an essential head whose removal
      degrades move quality.
    - Under ``Base <- PLN`` head patching, ``delta_cp_loss < 0`` marks a beneficial
      head whose transfer improves ``Base`` toward ``PLN``.

    Args:
        baseline_cp_losses: Per-position CP losses ``(N,)`` for the unperturbed model.
        baseline_wdl_probs: Per-position 3-class WDL probabilities ``(N, 3)``.
        baseline_top1_moves: Length-``N`` sequence of baseline legal top-1 UCI moves.
        sf_wdl_probs: Stockfish ground-truth 3-class WDL probabilities ``(N, 3)``.
        head_cp_losses: Mapping ``head_id -> (N,)`` CP losses under each head intervention.
        head_wdl_probs: Mapping ``head_id -> (N, 3)`` WDL probabilities per head.
        head_top1_moves: Mapping ``head_id -> list[str]`` top-1 UCI moves per head.
        baseline_sf_top1: Optional boolean array ``(N,)`` marking Stockfish top-1 match.
        head_sf_top1: Optional mapping ``head_id -> (N,)`` Stockfish top-1 matches.
        routing_summary: Optional output of :func:`compute_head_attention_routing_scores`
            to compute Spearman structure-function coupling across heads.
        n_bootstrap: Paired bootstrap resamples for 95% CIs (default ``2000``).
        n_permutations: Paired sign-flip permutations for p-values (default ``10000``).
        seed: Deterministic RNG seed.
        alpha: Family-wise significance level for Holm-Bonferroni flags (default ``0.05``).
        top_k: Number of top heads included in concentration / summary leaderboards.

    Returns:
        JSON-sanitized localization report with baseline summary, per-head causal stats
        (with Holm-Bonferroni ``p_two_holm``), rankings, Gini sparsity & top-k share,
        per-layer breakdown, and optional structure-function Spearman correlations.
    """
    base_cp = np.asarray(baseline_cp_losses, dtype=np.float64).ravel()
    n_pos = int(base_cp.size)
    if n_pos == 0:
        raise ValueError("baseline_cp_losses must be non-empty")

    base_wdl = np.asarray(baseline_wdl_probs, dtype=np.float64)
    sf_wdl = np.asarray(sf_wdl_probs, dtype=np.float64)
    if base_wdl.shape != (n_pos, 3) or sf_wdl.shape != (n_pos, 3):
        raise ValueError(
            f"baseline_wdl_probs and sf_wdl_probs must have shape ({n_pos}, 3), "
            f"got {base_wdl.shape} and {sf_wdl.shape}"
        )
    base_moves = [str(m) for m in baseline_top1_moves]
    if len(base_moves) != n_pos:
        raise ValueError(f"baseline_top1_moves length {len(base_moves)} != N={n_pos}")

    head_ids = list(head_cp_losses.keys())
    if not head_ids:
        raise ValueError("head_cp_losses must be non-empty")
    if set(head_wdl_probs.keys()) != set(head_ids) or set(head_top1_moves.keys()) != set(head_ids):
        raise ValueError("head_cp_losses, head_wdl_probs, and head_top1_moves keys must match")

    base_top1_bool = (
        np.asarray(baseline_sf_top1, dtype=bool).ravel()
        if baseline_sf_top1 is not None
        else (base_cp <= 0.0)
    )
    if base_top1_bool.shape[0] != n_pos:
        raise ValueError(f"baseline_sf_top1 length {base_top1_bool.shape[0]} != N={n_pos}")

    base_brier = np.sum((base_wdl - sf_wdl) ** 2, axis=-1)
    base_ev = base_wdl[:, 0] + 0.5 * base_wdl[:, 1]
    sf_ev = sf_wdl[:, 0] + 0.5 * sf_wdl[:, 1]
    baseline_summary = {
        "move_metrics": compute_move_cp_loss_metrics(base_cp, base_top1_bool),
        "wdl_brier_3class": float(np.mean(base_brier)),
        "wdl_brier_ev": float(np.mean((base_ev - sf_ev) ** 2)),
        "ev_mae": float(np.mean(np.abs(base_ev - sf_ev))),
    }

    per_head: dict[str, dict[str, Any]] = {}
    cp_pvals: dict[str, float] = {}
    brier_pvals: dict[str, float] = {}
    base_blunder = (base_cp >= 100.0).astype(np.float64)

    for idx_h, head_id in enumerate(head_ids):
        h_cp = np.asarray(head_cp_losses[head_id], dtype=np.float64).ravel()
        h_wdl = np.asarray(head_wdl_probs[head_id], dtype=np.float64)
        h_moves = [str(m) for m in head_top1_moves[head_id]]
        if h_cp.shape[0] != n_pos or h_wdl.shape != (n_pos, 3) or len(h_moves) != n_pos:
            raise ValueError(f"Head {head_id!r} arrays do not match N={n_pos}")

        if head_sf_top1 is not None and head_id in head_sf_top1:
            h_top1_bool = np.asarray(head_sf_top1[head_id], dtype=bool).ravel()
            if h_top1_bool.shape[0] != n_pos:
                raise ValueError(f"head_sf_top1[{head_id!r}] length != N={n_pos}")
        else:
            h_top1_bool = h_cp <= 0.0

        h_brier = np.sum((h_wdl - sf_wdl) ** 2, axis=-1)
        h_blunder = (h_cp >= 100.0).astype(np.float64)

        cp_stats = _paired_impact_stats(
            h_cp,
            base_cp,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + idx_h * 37,
        )
        brier_stats = _paired_impact_stats(
            h_brier,
            base_brier,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed + idx_h * 37 + 13,
        )
        cp_pvals[head_id] = cp_stats["p_two_sided"]
        brier_pvals[head_id] = brier_stats["p_two_sided"]

        flip_mask = np.asarray(
            [hm != bm for hm, bm in zip(h_moves, base_moves, strict=True)], dtype=bool
        )
        n_flips = int(np.sum(flip_mask))
        flip_rate = float(n_flips / n_pos)
        wilson = wilson_proportion_ci(n_flips, n_pos)
        flip_ci_lo = float(wilson["ci_low"] if wilson["ci_low"] is not None else 0.0)
        flip_ci_hi = float(wilson["ci_high"] if wilson["ci_high"] is not None else 0.0)
        if n_flips > 0:
            flip_deltas = h_cp[flip_mask] - base_cp[flip_mask]
            mean_delta_on_flips = float(np.mean(flip_deltas))
            n_improved_flips = int(np.sum(flip_deltas < 0.0))
            n_degraded_flips = int(np.sum(flip_deltas > 0.0))
        else:
            mean_delta_on_flips = 0.0
            n_improved_flips = 0
            n_degraded_flips = 0

        parsed_layer: int | None = None
        parsed_head: int | None = None
        try:
            parsed_layer, parsed_head = parse_head_id(head_id)
        except ValueError:
            pass

        per_head[head_id] = {
            "head_id": head_id,
            "layer": parsed_layer,
            "head": parsed_head,
            "move_metrics": compute_move_cp_loss_metrics(h_cp, h_top1_bool),
            "cp_loss": cp_stats,
            "wdl_brier": brier_stats,
            "delta_blunder_rate_100cp": float(np.mean(h_blunder - base_blunder)),
            "top1_flip": {
                "n_flips": n_flips,
                "n_positions": n_pos,
                "flip_rate": flip_rate,
                "wilson_ci95_low": float(flip_ci_lo),
                "wilson_ci95_high": float(flip_ci_hi),
                "mean_delta_cp_on_flips": mean_delta_on_flips,
                "n_improved_flips": n_improved_flips,
                "n_degraded_flips": n_degraded_flips,
            },
        }

    # Holm-Bonferroni correction across all tested heads (e.g. 48 heads).
    cp_holm = holm_bonferroni_adjust(cp_pvals)
    brier_holm = holm_bonferroni_adjust(brier_pvals)
    sig_cp: list[str] = []
    sig_brier: list[str] = []
    for head_id in head_ids:
        p_cp_h = float(cp_holm[head_id])
        p_br_h = float(brier_holm[head_id])
        per_head[head_id]["cp_loss"]["p_two_holm"] = p_cp_h
        per_head[head_id]["cp_loss"]["significant_holm"] = bool(p_cp_h < alpha)
        per_head[head_id]["wdl_brier"]["p_two_holm"] = p_br_h
        per_head[head_id]["wdl_brier"]["significant_holm"] = bool(p_br_h < alpha)
        if p_cp_h < alpha:
            sig_cp.append(head_id)
        if p_br_h < alpha:
            sig_brier.append(head_id)

    ranked_abs_cp = sorted(
        head_ids, key=lambda h: abs(per_head[h]["cp_loss"]["delta"]), reverse=True
    )
    ranked_cp_deg = sorted(head_ids, key=lambda h: per_head[h]["cp_loss"]["delta"], reverse=True)
    ranked_cp_imp = sorted(head_ids, key=lambda h: per_head[h]["cp_loss"]["delta"])
    ranked_abs_brier = sorted(
        head_ids, key=lambda h: abs(per_head[h]["wdl_brier"]["delta"]), reverse=True
    )
    ranked_flip = sorted(
        head_ids, key=lambda h: per_head[h]["top1_flip"]["flip_rate"], reverse=True
    )

    k_eff = max(1, min(int(top_k), len(head_ids)))
    abs_cp_vals = np.asarray([abs(per_head[h]["cp_loss"]["delta"]) for h in head_ids])
    abs_br_vals = np.asarray([abs(per_head[h]["wdl_brier"]["delta"]) for h in head_ids])
    cp_total = float(np.sum(abs_cp_vals))
    br_total = float(np.sum(abs_br_vals))
    topk_cp_share = (
        float(
            np.sum([abs(per_head[h]["cp_loss"]["delta"]) for h in ranked_abs_cp[:k_eff]]) / cp_total
        )
        if cp_total > 1e-15
        else 0.0
    )
    topk_br_share = (
        float(
            np.sum([abs(per_head[h]["wdl_brier"]["delta"]) for h in ranked_abs_brier[:k_eff]])
            / br_total
        )
        if br_total > 1e-15
        else 0.0
    )

    # Per-layer aggregation for canonical L{l}H{h} heads.
    layer_buckets: dict[int, list[str]] = {}
    for head_id in head_ids:
        li = per_head[head_id]["layer"]
        if li is not None:
            layer_buckets.setdefault(int(li), []).append(head_id)

    per_layer_summary: dict[str, dict[str, Any]] = {}
    for li in sorted(layer_buckets.keys()):
        hids = layer_buckets[li]
        per_layer_summary[f"L{li}"] = {
            "layer": li,
            "n_heads": len(hids),
            "mean_delta_cp_loss": float(np.mean([per_head[h]["cp_loss"]["delta"] for h in hids])),
            "mean_abs_delta_cp_loss": float(
                np.mean([abs(per_head[h]["cp_loss"]["delta"]) for h in hids])
            ),
            "max_abs_delta_cp_loss": float(
                np.max([abs(per_head[h]["cp_loss"]["delta"]) for h in hids])
            ),
            "mean_abs_delta_wdl_brier": float(
                np.mean([abs(per_head[h]["wdl_brier"]["delta"]) for h in hids])
            ),
            "mean_top1_flip_rate": float(
                np.mean([per_head[h]["top1_flip"]["flip_rate"] for h in hids])
            ),
            "n_significant_cp_holm": int(
                sum(1 for h in hids if per_head[h]["cp_loss"]["significant_holm"])
            ),
            "n_significant_brier_holm": int(
                sum(1 for h in hids if per_head[h]["wdl_brier"]["significant_holm"])
            ),
        }

    # Optional structure-function Spearman coupling against attention routing summary.
    structure_function_coupling: dict[str, dict[str, dict[str, float]]] | None = None
    if routing_summary is not None and "per_head" in routing_summary:
        routing_per_head = routing_summary["per_head"]
        shared_heads = [h for h in head_ids if h in routing_per_head]
        if len(shared_heads) >= 3:
            causal_targets = {
                "abs_delta_cp_loss": [abs(per_head[h]["cp_loss"]["delta"]) for h in shared_heads],
                "abs_delta_wdl_brier": [
                    abs(per_head[h]["wdl_brier"]["delta"]) for h in shared_heads
                ],
                "top1_flip_rate": [per_head[h]["top1_flip"]["flip_rate"] for h in shared_heads],
            }
            routing_features: dict[str, list[float]] = {
                metric: [
                    float(routing_per_head[h]["semantics"][metric]["mean_enrichment"])
                    for h in shared_heads
                ]
                for metric in CHESS_SEMANTIC_ROUTING_METRICS
            }
            routing_features["entropy_mean"] = [
                float(routing_per_head[h]["entropy_mean"]) for h in shared_heads
            ]
            routing_features["entropy_slope"] = [
                float(routing_per_head[h]["entropy_slope"]) for h in shared_heads
            ]

            structure_function_coupling = {}
            for c_name, c_vals in causal_targets.items():
                structure_function_coupling[c_name] = {}
                for r_name, r_vals in routing_features.items():
                    rho, p_val = spearman_rank_correlation(c_vals, r_vals)
                    structure_function_coupling[c_name][r_name] = {
                        "spearman_rho": float(rho),
                        "p_value": float(p_val),
                    }

    return sanitize_for_json(
        {
            "n_positions": n_pos,
            "n_heads_evaluated": len(head_ids),
            "alpha": float(alpha),
            "baseline": baseline_summary,
            "head_order": head_ids,
            "per_head": per_head,
            "rankings": {
                "by_abs_cp_impact": ranked_abs_cp,
                "by_cp_degradation": ranked_cp_deg,
                "by_cp_improvement": ranked_cp_imp,
                "by_abs_brier_impact": ranked_abs_brier,
                "by_top1_flip_rate": ranked_flip,
            },
            "significant_heads_cp_holm": sig_cp,
            "significant_heads_brier_holm": sig_brier,
            "circuit_sparsity": {
                "top_k": k_eff,
                "gini_abs_cp_impact": compute_gini_coefficient(abs_cp_vals),
                "gini_abs_brier_impact": compute_gini_coefficient(abs_br_vals),
                "topk_share_abs_cp_impact": topk_cp_share,
                "topk_share_abs_brier_impact": topk_br_share,
            },
            "per_layer_summary": per_layer_summary,
            "structure_function_coupling": structure_function_coupling,
        }
    )


def select_top_k_heads(
    localization_report: Mapping[str, Any],
    *,
    k: int = 8,
    rank_by: Literal[
        "abs_cp_impact",
        "cp_degradation",
        "cp_improvement",
        "abs_brier_impact",
        "top1_flip_rate",
    ] = "cp_degradation",
) -> list[tuple[int, int]]:
    """Select the top-``k`` ``(layer_idx, head_idx)`` heads from a localization report."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    key_map = {
        "abs_cp_impact": "by_abs_cp_impact",
        "cp_degradation": "by_cp_degradation",
        "cp_improvement": "by_cp_improvement",
        "abs_brier_impact": "by_abs_brier_impact",
        "top1_flip_rate": "by_top1_flip_rate",
    }
    if rank_by not in key_map:
        raise ValueError(f"rank_by must be one of {sorted(key_map)}, got {rank_by!r}")
    ranked_ids = localization_report["rankings"][key_map[rank_by]]
    return [parse_head_id(hid) for hid in ranked_ids[:k]]
