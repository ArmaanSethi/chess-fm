"""Batched MCTS engine with Gumbel Sequential Halving and Virtual-Loss PUCT.

Implements:
- :class:`BatchInferenceBackend` protocol returning ``(policy_probs [B, 1968], wdl [B, 3], mlh [B])``.
- :class:`UniformHeuristicBackend` — fast deterministic CPU chess heuristic backend.
- :class:`PyTorchInferenceBackend` — batched inference adapter for ``ChessTransformer``
  and ``LoopChessTransformer`` models.
- :class:`BatchedMCTSEngine` with dual search modes:
  - ``"gumbel"`` (Low-Node 2–64 nodes): Gumbel Sequential Halving (Danihelka et al.).
  - ``"puct"`` (Deep-Node 64–4,000+ nodes): Virtual-Loss Batched PUCT with WDL
    contempt, FPU, and MLH tie-breaking.
  - ``"auto"``: dispatches to ``"gumbel"`` when ``nodes <= 64``, else ``"puct"``.
"""

from __future__ import annotations

import contextlib
import inspect
import math
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import chess
import chess.polyglot
import numpy as np
import torch

from chessfm.coach.classifier import _LICHESS_CP_COEFF, win_prob_from_cp
from chessfm.engine.syzygy import SyzygyProber
from chessfm.engine.tt import DRAW_WDL, TranspositionTable

VOCAB_SIZE: int = 1968

_PIECE_VALUES: dict[chess.PieceType, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

_FALLBACK_MOVE_TO_IDX: dict[str, int] | None = None


def _flip_uci_fallback(uci: str) -> str:
    """Vertically mirror ranks ('1'..'8' <-> '8'..'1'), preserving files and promotion."""
    r1 = str(9 - int(uci[1]))
    r2 = str(9 - int(uci[3]))
    return f"{uci[0]}{r1}{uci[2]}{r2}{uci[4:]}"


def _build_fallback_vocab() -> dict[str, int]:
    """Deterministic 1,968-move UCI vocabulary used if ``move_vocab`` is not yet loaded."""
    global _FALLBACK_MOVE_TO_IDX
    if _FALLBACK_MOVE_TO_IDX is not None:
        return _FALLBACK_MOVE_TO_IDX

    moves: list[str] = []
    # 1,792 non-promotion queen-ray + knight-hop moves
    for sq in range(64):
        f1, r1 = chess.square_file(sq), chess.square_rank(sq)
        for df, dr in (
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            nf, nr = f1 + df, r1 + dr
            while 0 <= nf < 8 and 0 <= nr < 8:
                dst = chess.square(nf, nr)
                moves.append(chess.square_name(sq) + chess.square_name(dst))
                nf += df
                nr += dr
        for df, dr in (
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ):
            nf, nr = f1 + df, r1 + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                dst = chess.square(nf, nr)
                moves.append(chess.square_name(sq) + chess.square_name(dst))

    # 88 White pawn promotions (rank 7 -> rank 8)
    for f1 in range(8):
        for df in (-1, 0, 1):
            f2 = f1 + df
            if 0 <= f2 < 8:
                base = chess.square_name(chess.square(f1, 6)) + chess.square_name(
                    chess.square(f2, 7)
                )
                for promo in ("q", "r", "b", "n"):
                    moves.append(base + promo)

    # 88 Black pawn promotions (rank 2 -> rank 1)
    for f1 in range(8):
        for df in (-1, 0, 1):
            f2 = f1 + df
            if 0 <= f2 < 8:
                base = chess.square_name(chess.square(f1, 1)) + chess.square_name(
                    chess.square(f2, 0)
                )
                for promo in ("q", "r", "b", "n"):
                    moves.append(base + promo)

    _FALLBACK_MOVE_TO_IDX = {m: i for i, m in enumerate(moves)}
    return _FALLBACK_MOVE_TO_IDX


def _get_vocab_helpers() -> tuple[dict[str, int], Any]:
    """Return ``(MOVE_TO_IDX, flip_move_uci)`` from ``chess_transformer.move_vocab`` if available."""
    try:
        from chessfm.chess_transformer.move_vocab import MOVE_TO_IDX, flip_move_uci

        return MOVE_TO_IDX, flip_move_uci
    except ImportError:
        return _build_fallback_vocab(), _flip_uci_fallback


def wdl_to_value(wdl: tuple[float, float, float], contempt: float = 0.0) -> float:
    """Convert ``(W, D, L)`` to scalar value ``(W - L) + contempt * D`` in ``[-1, 1]``."""
    w, d, l_prob = wdl
    val = (w - l_prob) + contempt * d
    return max(-1.0, min(1.0, val))


def wdl_to_cp(wdl: tuple[float, float, float]) -> float:
    """Convert ``(W, D, L)`` to centipawns using the inverse Lichess logistic curve."""
    w, d, _ = wdl
    win_prob_01 = max(1e-6, min(1.0 - 1e-6, w + 0.5 * d))
    cp = math.log(win_prob_01 / (1.0 - win_prob_01)) / _LICHESS_CP_COEFF
    return max(-10_000.0, min(10_000.0, cp))


@runtime_checkable
class BatchInferenceBackend(Protocol):
    """Protocol for batched neural or heuristic position evaluation."""

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a batch of boards.

        Returns:
            Tuple ``(policy_probs, wdl, mlh)`` with shapes:
            - ``policy_probs``: ``float32[B, 1968]`` (canonical vertically flipped vocab)
            - ``wdl``: ``float32[B, 3]`` as ``(W, D, L)`` from side-to-move perspective
            - ``mlh``: ``float32[B]`` predicted plies remaining
        """
        ...


class UniformHeuristicBackend:
    """Fast CPU chess heuristic backend implementing :class:`BatchInferenceBackend`.

    Uses material balance + tactical move heuristics (captures, promotions,
    checks, center control) to produce genuine legal-move priors, WDL
    probabilities, and MLH estimates without requiring GPU weights.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = max(1e-3, float(temperature))

    @staticmethod
    def _material_cp(board: chess.Board) -> float:
        score = 0.0
        for ptype, val in _PIECE_VALUES.items():
            if val == 0.0:
                continue
            own = len(board.pieces(ptype, board.turn))
            opp = len(board.pieces(ptype, not board.turn))
            score += (own - opp) * val * 100.0
        return score

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        move_to_idx, flip_fn = _get_vocab_helpers()
        batch_size = len(boards)
        policy = np.zeros((batch_size, VOCAB_SIZE), dtype=np.float32)
        wdl = np.zeros((batch_size, 3), dtype=np.float32)
        mlh = np.zeros((batch_size,), dtype=np.float32)

        for i, board in enumerate(boards):
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                if board.is_checkmate():
                    wdl[i] = (0.0, 0.0, 1.0)
                else:
                    wdl[i] = (0.0, 1.0, 0.0)
                mlh[i] = 0.0
                continue

            # Compute heuristic move scores
            scores = np.ones(len(legal_moves), dtype=np.float64)
            is_black = board.turn == chess.BLACK
            indices: list[int] = []
            for j, move in enumerate(legal_moves):
                uci = move.uci()
                key = flip_fn(uci) if is_black else uci
                indices.append(move_to_idx.get(key, -1))
                bonus = 0.0
                if board.is_capture(move):
                    captured = board.piece_at(move.to_square)
                    bonus += 0.6 + 0.1 * (
                        _PIECE_VALUES.get(captured.piece_type, 1.0) if captured else 1.0
                    )
                if move.promotion is not None:
                    bonus += 1.0 if move.promotion == chess.QUEEN else 0.3
                if board.gives_check(move):
                    bonus += 0.4
                scores[j] = math.exp(bonus / self.temperature)

            probs = scores / scores.sum()
            for idx, prob in zip(indices, probs, strict=True):
                if 0 <= idx < VOCAB_SIZE:
                    policy[i, idx] = float(prob)

            # Material-based WDL via Lichess win probability
            cp = self._material_cp(board)
            win_pct = win_prob_from_cp(cp) / 100.0
            # Draw mass peaks near equal positions (cp ~ 0)
            draw_p = max(0.05, 0.45 * math.exp(-abs(cp) / 350.0))
            w_p = max(0.0, min(1.0 - draw_p, win_pct - 0.5 * draw_p))
            l_p = max(0.0, 1.0 - w_p - draw_p)
            total = w_p + draw_p + l_p
            wdl[i] = (w_p / total, draw_p / total, l_p / total)

            piece_count = board.occupied.bit_count()
            mlh[i] = float(max(4, min(160, piece_count * 3)))

        return policy, wdl, mlh


VALID_AMP_DTYPES: tuple[str, ...] = ("none", "fp16", "bf16")
_AMP_DTYPE_MAP: dict[str, torch.dtype | None] = {
    "none": None,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _resolve_amp_dtype(amp_dtype: str) -> tuple[str, torch.dtype | None]:
    """Validate and resolve ``amp_dtype`` in ``{"none", "fp16", "bf16"}``."""
    if not isinstance(amp_dtype, str):
        raise ValueError(f"amp_dtype must be one of {VALID_AMP_DTYPES}, got {amp_dtype!r}")
    norm = amp_dtype.strip().lower()
    if norm not in _AMP_DTYPE_MAP:
        raise ValueError(f"Invalid amp_dtype {amp_dtype!r}; expected one of {VALID_AMP_DTYPES}")
    return norm, _AMP_DTYPE_MAP[norm]


class PyTorchInferenceBackend:
    """Batched PyTorch inference backend for ``ChessTransformer`` / ``LoopChessTransformer``."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: str | torch.device | None = None,
        num_loops: int | None = None,
        amp_dtype: str = "none",
    ) -> None:
        self.model = model
        self.model.eval()
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.num_loops = num_loops
        self.amp_dtype, self._torch_amp_dtype = _resolve_amp_dtype(amp_dtype)
        sig = inspect.signature(model.forward)
        self._accepts_num_loops = "num_loops" in sig.parameters

    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from chessfm.chess_transformer.board_encoding import encode_fen_mode0
        from chessfm.chess_transformer.move_vocab import legal_move_mask

        batch_size = len(boards)
        if batch_size == 0:
            return (
                np.zeros((0, VOCAB_SIZE), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        encoded = np.stack([encode_fen_mode0(b.fen(), flip_if_black=True) for b in boards], axis=0)
        masks = np.stack([legal_move_mask(b, flipped=True) for b in boards], axis=0)

        x = torch.from_numpy(encoded).to(device=self.device, dtype=torch.float32)
        mask_t = torch.from_numpy(masks).to(device=self.device, dtype=torch.bool)

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=self._torch_amp_dtype)
            if (self._torch_amp_dtype is not None and self.device.type == "cuda")
            else contextlib.nullcontext()
        )

        with torch.inference_mode():
            with autocast_ctx:
                if self._accepts_num_loops and self.num_loops is not None:
                    outputs = self.model(x, num_loops=self.num_loops)
                else:
                    outputs = self.model(x)

            policy_logits = outputs["policy_logits"].float()
            # Mask illegal moves safely; guard all-false rows (terminal boards)
            has_legal = mask_t.any(dim=-1, keepdim=True)
            masked_logits = policy_logits.masked_fill(~mask_t, -1e9)
            policy_probs = torch.softmax(masked_logits, dim=-1)
            policy_probs = torch.where(has_legal, policy_probs, torch.zeros_like(policy_probs))

            wdl_probs = torch.softmax(outputs["wdl_logits"].float(), dim=-1)
            raw_mlh = outputs["mlh"].float().squeeze(-1)
            mlh_plies = torch.expm1(raw_mlh.clamp(min=0.0, max=6.0)).clamp(min=0.0, max=200.0)

        return (
            policy_probs.cpu().numpy().astype(np.float32),
            wdl_probs.cpu().numpy().astype(np.float32),
            mlh_plies.cpu().numpy().astype(np.float32),
        )


@dataclass
class MCTSConfig:
    """Hyperparameters for :class:`BatchedMCTSEngine`."""

    nodes: int = 64
    search_mode: Literal["auto", "gumbel", "puct"] = "auto"
    batch_size: int = 16
    c_puct_init: float = 1.75
    c_puct_base: float = 19652.0
    fpu_reduction: float = 0.25
    virtual_loss: float = 1.0
    contempt: float = 0.0
    k_mlh: float = 0.02
    gumbel_m: int = 16
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 1.0
    gumbel_noise: bool = True
    seed: int | None = None
    use_tt: bool = True


@dataclass
class SearchResult:
    """Output of a single MCTS search."""

    best_move: chess.Move
    pv: list[chess.Move]
    wdl: tuple[float, float, float]
    score_cp: float
    mlh: float
    nodes: int
    nps: float
    top_moves: list[dict[str, Any]] = field(default_factory=list)


class _MCTSNode:
    """Internal search tree node storing WDL/MLH sums from the node's side-to-move POV."""

    __slots__ = (
        "parent",
        "move",
        "prior",
        "visits",
        "virtual_loss_count",
        "w_sum",
        "d_sum",
        "l_sum",
        "mlh_sum",
        "children",
        "is_expanded",
        "is_terminal",
        "terminal_wdl",
        "terminal_mlh",
    )

    def __init__(
        self,
        parent: _MCTSNode | None = None,
        move: chess.Move | None = None,
        prior: float = 1.0,
    ) -> None:
        self.parent = parent
        self.move = move
        self.prior = float(prior)
        self.visits: int = 0
        self.virtual_loss_count: int = 0
        self.w_sum: float = 0.0
        self.d_sum: float = 0.0
        self.l_sum: float = 0.0
        self.mlh_sum: float = 0.0
        self.children: dict[chess.Move, _MCTSNode] = {}
        self.is_expanded: bool = False
        self.is_terminal: bool = False
        self.terminal_wdl: tuple[float, float, float] | None = None
        self.terminal_mlh: float = 0.0

    @property
    def effective_visits(self) -> int:
        return self.visits + self.virtual_loss_count

    def mean_wdl(self) -> tuple[float, float, float]:
        if self.visits <= 0:
            return DRAW_WDL
        inv = 1.0 / self.visits
        return (self.w_sum * inv, self.d_sum * inv, self.l_sum * inv)

    def mean_mlh(self) -> float:
        if self.visits <= 0:
            return 0.0
        return self.mlh_sum / self.visits

    def q_self(self, contempt: float = 0.0) -> float:
        """Expected value from this node's own side-to-move perspective."""
        return wdl_to_value(self.mean_wdl(), contempt=contempt)

    def q_from_parent(self, contempt: float = 0.0, virtual_loss: float = 1.0) -> float:
        """Expected value of choosing this child from the parent's perspective.

        Since the child is the opponent's turn, parent W/D/L is ``(child.L, child.D, child.W)``.
        Each in-flight virtual loss penalizes the child as a loss for the parent.
        """
        eff = self.visits + self.virtual_loss_count
        if eff <= 0:
            return 0.0
        parent_val_sum = (self.l_sum - self.w_sum) + contempt * self.d_sum
        parent_val_sum -= self.virtual_loss_count * virtual_loss
        return max(-1.0, min(1.0, parent_val_sum / eff))


class BatchedMCTSEngine:
    """Dual-mode Batched MCTS Engine (Gumbel Sequential Halving + Virtual-Loss PUCT)."""

    def __init__(
        self,
        backend: BatchInferenceBackend | None = None,
        config: MCTSConfig | None = None,
        *,
        tt: TranspositionTable | None = None,
        syzygy: SyzygyProber | None = None,
    ) -> None:
        self.backend: BatchInferenceBackend = (
            backend if backend is not None else UniformHeuristicBackend()
        )
        self.config: MCTSConfig = config if config is not None else MCTSConfig()
        self.tt: TranspositionTable = tt if tt is not None else TranspositionTable()
        self.syzygy: SyzygyProber = syzygy if syzygy is not None else SyzygyProber(None)
        self._rng = np.random.default_rng(self.config.seed)

    def _check_terminal(
        self,
        board: chess.Board,
        path_hashes: Collection[int],
    ) -> tuple[tuple[float, float, float], float] | None:
        """Return exact ``(wdl, mlh)`` if ``board`` is terminal or Syzygy-resolved."""
        if board.is_checkmate():
            return ((0.0, 0.0, 1.0), 0.0)
        if board.is_stalemate() or board.is_insufficient_material() or board.halfmove_clock >= 100:
            return (DRAW_WDL, 0.0)

        zhash = TranspositionTable.board_hash(board)
        if zhash in path_hashes:
            return (DRAW_WDL, 0.0)

        if self.syzygy.available:
            tb_wdl = self.syzygy.probe_wdl(board)
            if tb_wdl is not None:
                dtz = self.syzygy.probe_dtz(board)
                return (tb_wdl, float(abs(dtz)) if dtz is not None else 0.0)

        return None

    @staticmethod
    def _extract_legal_priors(
        board: chess.Board,
        policy_row: np.ndarray,
    ) -> dict[str, float]:
        move_to_idx, flip_fn = _get_vocab_helpers()
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return {}
        is_black = board.turn == chess.BLACK
        raw: dict[str, float] = {}
        total = 0.0
        for move in legal_moves:
            uci = move.uci()
            key = flip_fn(uci) if is_black else uci
            idx = move_to_idx.get(key, -1)
            prob = float(policy_row[idx]) if 0 <= idx < len(policy_row) else 0.0
            prob = max(0.0, prob)
            raw[uci] = prob
            total += prob

        if total <= 1e-12:
            uniform = 1.0 / len(legal_moves)
            return {m.uci(): uniform for m in legal_moves}
        inv = 1.0 / total
        return {uci: p * inv for uci, p in raw.items()}

    def _expand_node(
        self,
        node: _MCTSNode,
        board: chess.Board,
        priors: dict[str, float],
    ) -> None:
        if node.is_expanded:
            return
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            node.is_expanded = True
            return
        uniform = 1.0 / len(legal_moves)
        for move in legal_moves:
            p = priors.get(move.uci(), uniform)
            node.children[move] = _MCTSNode(parent=node, move=move, prior=p)
        node.is_expanded = True

    @staticmethod
    def _backpropagate(
        path: list[_MCTSNode],
        leaf_wdl: tuple[float, float, float],
        leaf_mlh: float,
        *,
        revert_virtual_loss: bool = False,
    ) -> None:
        w, d, l_prob = leaf_wdl
        mlh = float(leaf_mlh)
        for node in reversed(path):
            if revert_virtual_loss and node.virtual_loss_count > 0:
                node.virtual_loss_count -= 1
            node.visits += 1
            node.w_sum += w
            node.d_sum += d
            node.l_sum += l_prob
            node.mlh_sum += mlh
            # Flip perspective (W <-> L) and increment plies as we move up to parent
            w, l_prob = l_prob, w
            mlh += 1.0

    def _select_puct_child(self, node: _MCTSNode) -> tuple[chess.Move, _MCTSNode]:
        cfg = self.config
        total_visits = max(1, node.effective_visits)
        c_puct = cfg.c_puct_init + math.log(
            (1.0 + total_visits + cfg.c_puct_base) / cfg.c_puct_base
        )
        sqrt_n = math.sqrt(total_visits)

        visited_policy_sum = sum(
            ch.prior for ch in node.children.values() if ch.effective_visits > 0
        )
        parent_v = node.q_self(contempt=cfg.contempt)
        fpu_value = max(
            -1.0, min(1.0, parent_v - cfg.fpu_reduction * math.sqrt(visited_policy_sum))
        )
        parent_mlh = node.mean_mlh()

        best_score = -1e18
        best_move: chess.Move | None = None
        best_child: _MCTSNode | None = None

        for move, child in node.children.items():
            eff_n = child.effective_visits
            if eff_n == 0:
                q_eff = fpu_value
            else:
                q_eff = child.q_from_parent(contempt=cfg.contempt, virtual_loss=cfg.virtual_loss)
                if cfg.k_mlh > 0.0 and child.visits > 0:
                    delta_mlh = max(-1.0, min(1.0, (parent_mlh - child.mean_mlh()) / 100.0))
                    if q_eff > 0.0:
                        q_eff += cfg.k_mlh * delta_mlh
                    elif q_eff < 0.0:
                        q_eff -= cfg.k_mlh * delta_mlh

            u = c_puct * child.prior * (sqrt_n / (1.0 + eff_n))
            score = q_eff + u
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _evaluate_and_expand_root(
        self,
        root: _MCTSNode,
        board: chess.Board,
        base_path_hashes: set[int],
    ) -> int:
        if self.config.use_tt:
            entry = self.tt.lookup(board, base_path_hashes)
            if entry is not None and entry.policy_priors and not entry.is_repetition_draw:
                self._expand_node(root, board, entry.policy_priors)
                self._backpropagate([root], entry.wdl, entry.mlh)
                return 1

        policy_b, wdl_b, mlh_b = self.backend.evaluate_batch([board])
        priors = self._extract_legal_priors(board, policy_b[0])
        wdl = (float(wdl_b[0, 0]), float(wdl_b[0, 1]), float(wdl_b[0, 2]))
        mlh = float(mlh_b[0])
        self._expand_node(root, board, priors)
        self._backpropagate([root], wdl, mlh)
        if self.config.use_tt:
            self.tt.store(board, priors, wdl, mlh, visits=1)
        return 1

    def _run_batched_puct_rollouts(
        self,
        root: _MCTSNode,
        root_board: chess.Board,
        base_path_hashes: set[int],
        num_rollouts: int,
        *,
        forced_root_moves: list[chess.Move] | None = None,
    ) -> int:
        """Run ``num_rollouts`` batched virtual-loss PUCT simulations from ``root``."""
        evaluated = 0
        batch_size = max(1, self.config.batch_size)
        forced_idx = 0

        while evaluated < num_rollouts:
            batch_limit = min(batch_size, num_rollouts - evaluated)
            pending_paths: list[list[_MCTSNode]] = []
            pending_boards: list[chess.Board] = []

            for _ in range(batch_limit):
                node = root
                sim_board = root_board.copy(stack=False)
                sim_hashes = set(base_path_hashes)
                path: list[_MCTSNode] = [root]

                # Optional forced first move (used by Gumbel Sequential Halving)
                if forced_root_moves is not None:
                    move = forced_root_moves[forced_idx % len(forced_root_moves)]
                    forced_idx += 1
                    sim_hashes.add(TranspositionTable.board_hash(sim_board))
                    sim_board.push(move)
                    node = root.children[move]
                    path.append(node)

                # Traverse tree using PUCT until unexpanded or terminal leaf
                while node.is_expanded and not node.is_terminal and node.children:
                    sim_hashes.add(TranspositionTable.board_hash(sim_board))
                    move, node = self._select_puct_child(node)
                    sim_board.push(move)
                    path.append(node)

                # Apply virtual loss along path
                for p_node in path:
                    p_node.virtual_loss_count += 1

                # Check exact terminal / Syzygy / repetition rules
                term = self._check_terminal(sim_board, sim_hashes)
                if term is not None:
                    node.is_terminal = True
                    node.terminal_wdl, node.terminal_mlh = term
                    self._backpropagate(
                        path, node.terminal_wdl, node.terminal_mlh, revert_virtual_loss=True
                    )
                    evaluated += 1
                    continue

                # Check Transposition Table
                if self.config.use_tt:
                    tt_entry = self.tt.lookup(sim_board, sim_hashes)
                    if tt_entry is not None:
                        if tt_entry.is_repetition_draw:
                            node.is_terminal = True
                            node.terminal_wdl = DRAW_WDL
                            node.terminal_mlh = 0.0
                            self._backpropagate(path, DRAW_WDL, 0.0, revert_virtual_loss=True)
                            evaluated += 1
                            continue
                        if tt_entry.policy_priors:
                            self._expand_node(node, sim_board, tt_entry.policy_priors)
                            self._backpropagate(
                                path, tt_entry.wdl, tt_entry.mlh, revert_virtual_loss=True
                            )
                            evaluated += 1
                            continue

                pending_paths.append(path)
                pending_boards.append(sim_board)

            if pending_boards:
                policy_b, wdl_b, mlh_b = self.backend.evaluate_batch(pending_boards)
                for idx, (path, leaf_board) in enumerate(
                    zip(pending_paths, pending_boards, strict=True)
                ):
                    leaf_node = path[-1]
                    priors = self._extract_legal_priors(leaf_board, policy_b[idx])
                    wdl = (
                        float(wdl_b[idx, 0]),
                        float(wdl_b[idx, 1]),
                        float(wdl_b[idx, 2]),
                    )
                    mlh = float(mlh_b[idx])
                    self._expand_node(leaf_node, leaf_board, priors)
                    self._backpropagate(path, wdl, mlh, revert_virtual_loss=True)
                    if self.config.use_tt:
                        self.tt.store(leaf_board, priors, wdl, mlh, visits=1)
                    evaluated += 1

        return evaluated

    def _search_gumbel(
        self,
        root: _MCTSNode,
        board: chess.Board,
        base_path_hashes: set[int],
        target_nodes: int,
    ) -> tuple[chess.Move, int]:
        """Gumbel Sequential Halving root search for low-node budgets (2–64 nodes)."""
        cfg = self.config
        nodes_used = self._evaluate_and_expand_root(root, board, base_path_hashes)
        legal_moves = list(root.children.keys())
        if len(legal_moves) == 1:
            return legal_moves[0], nodes_used

        remaining_budget = max(0, target_nodes - nodes_used)
        if remaining_budget == 0:
            # 0-search pure neural policy evaluation: deterministic legal prior argmax
            best_move = max(legal_moves, key=lambda mv: root.children[mv].prior)
            return best_move, nodes_used

        logits: dict[chess.Move, float] = {
            m: math.log(max(ch.prior, 1e-12)) for m, ch in root.children.items()
        }
        if cfg.gumbel_noise:
            u = self._rng.uniform(1e-7, 1.0 - 1e-7, size=len(legal_moves))
            gumbel_vals = -np.log(-np.log(u))
            gumbel = {m: float(g) for m, g in zip(legal_moves, gumbel_vals, strict=True)}
        else:
            gumbel = {m: 0.0 for m in legal_moves}

        m_top = min(max(1, cfg.gumbel_m), len(legal_moves))
        candidates = sorted(legal_moves, key=lambda mv: gumbel[mv] + logits[mv], reverse=True)[
            :m_top
        ]

        num_phases = max(1, math.ceil(math.log2(max(len(candidates), 2))))

        def _sigma_scores(cands: list[chess.Move]) -> dict[chess.Move, float]:
            max_n = max((root.children[mv].visits for mv in cands), default=0)
            v_mix = root.q_self(contempt=cfg.contempt)
            scores: dict[chess.Move, float] = {}
            scale = (cfg.gumbel_c_visit + max_n) * cfg.gumbel_c_scale
            for mv in cands:
                ch = root.children[mv]
                q_hat = (
                    ch.q_from_parent(contempt=cfg.contempt, virtual_loss=0.0)
                    if ch.visits > 0
                    else v_mix
                )
                scores[mv] = gumbel[mv] + logits[mv] + scale * q_hat
            return scores

        phase = 0
        while len(candidates) > 1 and remaining_budget > 0:
            phases_left = max(1, num_phases - phase)
            per_cand = max(1, remaining_budget // (phases_left * len(candidates)))
            planned: list[chess.Move] = []
            for mv in candidates:
                planned.extend([mv] * per_cand)
            if len(planned) > remaining_budget:
                planned = planned[:remaining_budget]

            used = self._run_batched_puct_rollouts(
                root,
                board,
                base_path_hashes,
                len(planned),
                forced_root_moves=planned,
            )
            nodes_used += used
            remaining_budget -= used

            scores = _sigma_scores(candidates)
            next_k = max(1, len(candidates) // 2)
            candidates = sorted(candidates, key=lambda mv: scores[mv], reverse=True)[:next_k]
            phase += 1

        final_scores = _sigma_scores(candidates)
        best_move = max(candidates, key=lambda mv: final_scores[mv])
        return best_move, nodes_used

    def _search_puct(
        self,
        root: _MCTSNode,
        board: chess.Board,
        base_path_hashes: set[int],
        target_nodes: int,
    ) -> tuple[chess.Move, int]:
        """Virtual-loss batched PUCT search for deeper budgets (64–4,000+ nodes)."""
        nodes_used = self._evaluate_and_expand_root(root, board, base_path_hashes)
        remaining = max(0, target_nodes - nodes_used)
        if remaining > 0 and len(root.children) > 1:
            nodes_used += self._run_batched_puct_rollouts(root, board, base_path_hashes, remaining)

        best_move = max(
            root.children.keys(),
            key=lambda mv: (
                root.children[mv].visits,
                root.children[mv].q_from_parent(contempt=self.config.contempt, virtual_loss=0.0),
                root.children[mv].prior,
            ),
        )
        return best_move, nodes_used

    @staticmethod
    def _extract_pv(root: _MCTSNode, first_move: chess.Move, max_len: int = 8) -> list[chess.Move]:
        pv: list[chess.Move] = [first_move]
        node = root.children.get(first_move)
        while node is not None and node.children and len(pv) < max_len:
            next_move = max(
                node.children.keys(),
                key=lambda mv: (node.children[mv].visits, node.children[mv].prior),
            )
            child = node.children[next_move]
            if child.visits == 0 and len(pv) >= 2:
                break
            pv.append(next_move)
            node = child
        return pv

    def search(
        self,
        board: chess.Board,
        *,
        nodes: int | None = None,
        path_hashes: Collection[int] | None = None,
        search_mode: Literal["auto", "gumbel", "puct"] | None = None,
    ) -> SearchResult:
        """Search from ``board`` and return a :class:`SearchResult`."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            raise ValueError("Cannot search a terminal position with no legal moves.")

        t0 = time.perf_counter()
        target_nodes = max(1, int(nodes if nodes is not None else self.config.nodes))
        mode = search_mode if search_mode is not None else self.config.search_mode
        effective_mode = mode if mode != "auto" else ("gumbel" if target_nodes <= 64 else "puct")

        base_hashes: set[int] = set(path_hashes) if path_hashes is not None else set()
        root = _MCTSNode()

        if effective_mode == "gumbel":
            best_move, nodes_used = self._search_gumbel(root, board, base_hashes, target_nodes)
        else:
            best_move, nodes_used = self._search_puct(root, board, base_hashes, target_nodes)

        elapsed = max(1e-6, time.perf_counter() - t0)
        nps = nodes_used / elapsed

        best_child = root.children[best_move]
        if best_child.visits > 0:
            c_w, c_d, c_l = best_child.mean_wdl()
            root_wdl = (c_l, c_d, c_w)
            root_mlh = best_child.mean_mlh() + 1.0
        else:
            root_wdl = root.mean_wdl()
            root_mlh = root.mean_mlh()

        pv = self._extract_pv(root, best_move)
        score_cp = wdl_to_cp(root_wdl)

        ranked = sorted(
            root.children.items(),
            key=lambda kv: (
                kv[0] == best_move,
                kv[1].visits,
                kv[1].q_from_parent(contempt=self.config.contempt, virtual_loss=0.0),
                kv[1].prior,
            ),
            reverse=True,
        )
        top_moves: list[dict[str, Any]] = []
        for mv, ch in ranked[:5]:
            if ch.visits > 0:
                cw, cd, cl = ch.mean_wdl()
                mv_wdl = (cl, cd, cw)
            else:
                mv_wdl = root_wdl
            mv_pv = [m.uci() for m in self._extract_pv(root, mv, max_len=6)]
            top_moves.append(
                {
                    "uci": mv.uci(),
                    "san": board.san(mv),
                    "visits": ch.visits,
                    "prior": round(ch.prior, 6),
                    "q": round(
                        ch.q_from_parent(contempt=self.config.contempt, virtual_loss=0.0), 6
                    ),
                    "wdl": (round(mv_wdl[0], 4), round(mv_wdl[1], 4), round(mv_wdl[2], 4)),
                    "cp": round(wdl_to_cp(mv_wdl), 1),
                    "pv": mv_pv,
                }
            )

        return SearchResult(
            best_move=best_move,
            pv=pv,
            wdl=root_wdl,
            score_cp=score_cp,
            mlh=root_mlh,
            nodes=nodes_used,
            nps=nps,
            top_moves=top_moves,
        )
