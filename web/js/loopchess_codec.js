/**
 * Pure JS Codec for LoopChess (Track A-Loop) — exact bit-for-bit parity with
 * `src/chessfm/chess_transformer/move_vocab.py`, `board_encoding.py`,
 * `heads.py` (`LearnedHaltingGate`, `HLGaussWDLValueHead`, `MovesLeftHead`),
 * and `src/chessfm/interp/loop_dynamics.py`.
 *
 * Zero DOM or network dependencies so Node 22 tests and browser WebGPU/WASM
 * inference share the exact same mathematical contract.
 */

export const VOCAB_SIZE = 1968;
export const CANONICAL_ACTIVE_SIZE = 1880;
export const NUM_SQUARES = 64;
export const NUM_PLANES = 112;
export const EXPECTED_VOCAB_SHA256 =
  '79abef8ff5313d331d124b9921af08a1c8eca15a878586a7da403beadfc9606c';

const FILES = 'abcdefgh';
const RANKS = '12345678';
const PROMO_PIECES = ['q', 'r', 'b', 'n'];

const QUEEN_DIRS = [
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
  [0, 1],
  [1, -1],
  [1, 0],
  [1, 1],
];

const KNIGHT_OFFSETS = [
  [-2, -1],
  [-2, 1],
  [-1, -2],
  [-1, 2],
  [1, -2],
  [1, 2],
  [2, -1],
  [2, 1],
];

/** Piece letter -> [isBlackPiece (0|1), pieceTypeIdx (0..5 for P,N,B,R,Q,K)] */
const FEN_PIECE_MAP = Object.freeze({
  P: [0, 0],
  N: [0, 1],
  B: [0, 2],
  R: [0, 3],
  Q: [0, 4],
  K: [0, 5],
  p: [1, 0],
  n: [1, 1],
  b: [1, 2],
  r: [1, 3],
  q: [1, 4],
  k: [1, 5],
});

const FILE_TO_IDX = Object.freeze({
  a: 0,
  b: 1,
  c: 2,
  d: 3,
  e: 4,
  f: 5,
  g: 6,
  h: 7,
});

function sqName(rank, file) {
  return `${FILES[file]}${RANKS[rank]}`;
}

/**
 * Convert square index 0..63 (a1=0 .. h8=63) to algebraic square name.
 * @param {number} sq
 * @returns {string}
 */
export function squareIdxToName(sq) {
  if (!Number.isInteger(sq) || sq < 0 || sq >= NUM_SQUARES) {
    throw new RangeError(`Square index out of range [0, 63]: ${sq}`);
  }
  const rank = Math.floor(sq / 8);
  const file = sq % 8;
  return sqName(rank, file);
}

/**
 * Convert algebraic square name ('a1'..'h8') to index 0..63 (a1=0 .. h8=63).
 * @param {string} name
 * @returns {number}
 */
export function squareNameToIdx(name) {
  if (typeof name !== 'string' || name.length !== 2) {
    throw new Error(`Invalid square name: ${String(name)}`);
  }
  const f = FILE_TO_IDX[name[0]];
  const r = Number.parseInt(name[1], 10) - 1;
  if (f === undefined || !Number.isInteger(r) || r < 0 || r > 7) {
    throw new Error(`Invalid square name: ${name}`);
  }
  return r * 8 + f;
}

/**
 * Build the deterministic 1,968-move UCI vocabulary matching `move_vocab.py`.
 * @returns {readonly string[]}
 */
function buildVocabulary() {
  const nonPromo = [];
  for (let fromSq = 0; fromSq < 64; fromSq += 1) {
    const r1 = Math.floor(fromSq / 8);
    const f1 = fromSq % 8;
    const src = sqName(r1, f1);
    const destSet = new Set();

    for (const [dr, df] of QUEEN_DIRS) {
      for (let step = 1; step < 8; step += 1) {
        const r2 = r1 + dr * step;
        const f2 = f1 + df * step;
        if (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) {
          destSet.add(r2 * 8 + f2);
        } else {
          break;
        }
      }
    }

    for (const [dr, df] of KNIGHT_OFFSETS) {
      const r2 = r1 + dr;
      const f2 = f1 + df;
      if (r2 >= 0 && r2 < 8 && f2 >= 0 && f2 < 8) {
        destSet.add(r2 * 8 + f2);
      }
    }

    const sortedDest = Array.from(destSet).sort((a, b) => a - b);
    for (const toSq of sortedDest) {
      const r2 = Math.floor(toSq / 8);
      const f2 = toSq % 8;
      nonPromo.push(`${src}${sqName(r2, f2)}`);
    }
  }

  const whitePromos = [];
  for (let f1 = 0; f1 < 8; f1 += 1) {
    const src = sqName(6, f1);
    for (const df of [-1, 0, 1]) {
      const f2 = f1 + df;
      if (f2 >= 0 && f2 < 8) {
        const dst = sqName(7, f2);
        for (const p of PROMO_PIECES) {
          whitePromos.push(`${src}${dst}${p}`);
        }
      }
    }
  }

  const blackPromos = [];
  for (let f1 = 0; f1 < 8; f1 += 1) {
    const src = sqName(1, f1);
    for (const df of [-1, 0, 1]) {
      const f2 = f1 + df;
      if (f2 >= 0 && f2 < 8) {
        const dst = sqName(0, f2);
        for (const p of PROMO_PIECES) {
          blackPromos.push(`${src}${dst}${p}`);
        }
      }
    }
  }

  const vocab = [...nonPromo, ...whitePromos, ...blackPromos];
  if (vocab.length !== VOCAB_SIZE) {
    throw new Error(`Expected ${VOCAB_SIZE} UCI moves, built ${vocab.length}`);
  }
  return Object.freeze(vocab);
}

/** Ordered 1,968-move UCI vocabulary. */
export const IDX_TO_MOVE = buildVocabulary();

/** Reverse lookup Map<string, number> from UCI move to vocabulary index. */
export const MOVE_TO_IDX = new Map(IDX_TO_MOVE.map((uci, idx) => [uci, idx]));

/**
 * Vertically flip a UCI move string (rank `r -> 9 - r`, preserving files `a..h`
 * and any 5th promotion character). Exact involution matching `move_vocab.py:flip_move_uci`.
 *
 * @param {string} uci
 * @returns {string}
 */
export function flipMoveUci(uci) {
  if (typeof uci !== 'string' || (uci.length !== 4 && uci.length !== 5)) {
    throw new Error(`Invalid UCI move string: ${String(uci)}`);
  }
  const r1 = 9 - Number.parseInt(uci[1], 10);
  const r2 = 9 - Number.parseInt(uci[3], 10);
  if (!Number.isInteger(r1) || r1 < 1 || r1 > 8 || !Number.isInteger(r2) || r2 < 1 || r2 > 8) {
    throw new Error(`Invalid UCI move ranks: ${uci}`);
  }
  return `${uci[0]}${r1}${uci[2]}${r2}${uci.slice(4)}`;
}

/**
 * Map a canonical side-to-move UCI move back to board coordinates.
 * @param {string} uci
 * @param {boolean} isBlackTurn
 * @returns {string}
 */
export function unflipMove(uci, isBlackTurn) {
  return isBlackTurn ? flipMoveUci(uci) : uci;
}

/**
 * Encode a single FEN position into a flat `Float32Array(64 * 112)` matching
 * `board_encoding.py:encode_fen_mode0` bit-for-bit.
 *
 * Layout: `[sq * 112 + ch]` where `sq = rank * 8 + file` (`a1=0 .. h8=63`).
 * When `flipIfBlack && stm === 'b'`:
 * - Squares are vertically flipped via `sq ^ 56` (`rank -> 7 - rank`).
 * - Piece planes swap own (Black -> 0..5) and opp (White -> 6..11).
 * - En-passant square (ch 12) is flipped via `epSq ^ 56`.
 * - Channels 13..96 copy channels 0..11 across all 7 history slots.
 * - Channels 97..104 remain 0.0 (repetition planes in Mode 0).
 * - Channels 105..108 encode castling `(own_K, own_Q, opp_K, opp_Q)`.
 * - Channel 109 encodes `original_side_to_move` (`1.0` for Black, `0.0` for White).
 * - Channel 110 encodes `min(max(halfmove, 0), 100) / 100.0`.
 * - Channel 111 remains `0.0` (`history_valid_mask = 0.0` in Mode 0).
 *
 * @param {string} fen
 * @param {boolean} [flipIfBlack=true]
 * @returns {Float32Array}
 */
export function encodeFenMode0(fen, flipIfBlack = true) {
  if (typeof fen !== 'string') {
    throw new Error(`FEN must be a string, got: ${typeof fen}`);
  }
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 4) {
    throw new Error(`FEN must have at least 4 fields, got: ${fen}`);
  }

  const [placement, stm, castling, ep] = parts;
  const halfmove = parts.length >= 5 ? Number.parseInt(parts[4], 10) : 0;
  if (Number.isNaN(halfmove)) {
    throw new Error(`Invalid halfmove clock in FEN: ${fen}`);
  }

  const isBlack = stm === 'b';
  const doFlip = Boolean(flipIfBlack && isBlack);

  const planes = new Float32Array(NUM_SQUARES * NUM_PLANES);

  // Channels 0..11: current ply piece placement
  let rank = 7;
  let fileIdx = 0;
  for (let i = 0; i < placement.length; i += 1) {
    const ch = placement[i];
    if (ch === '/') {
      rank -= 1;
      fileIdx = 0;
    } else if (ch >= '1' && ch <= '8') {
      fileIdx += ch.charCodeAt(0) - 48;
    } else {
      const pieceInfo = FEN_PIECE_MAP[ch];
      if (!pieceInfo) {
        throw new Error(`Invalid piece character ${JSON.stringify(ch)} in FEN placement`);
      }
      const [isBlackPiece, ptype] = pieceInfo;
      let sq = rank * 8 + fileIdx;
      let plane;
      if (doFlip) {
        sq ^= 56;
        plane = isBlackPiece ? ptype : 6 + ptype;
      } else {
        plane = isBlackPiece ? 6 + ptype : ptype;
      }
      planes[sq * NUM_PLANES + plane] = 1.0;
      fileIdx += 1;
    }
  }

  // Channel 12: en-passant target square
  if (ep !== '-' && ep.length === 2) {
    const fIdx = FILE_TO_IDX[ep[0]];
    const rIdx = Number.parseInt(ep[1], 10) - 1;
    if (fIdx !== undefined && Number.isInteger(rIdx) && rIdx >= 0 && rIdx < 8) {
      let epSq = rIdx * 8 + fIdx;
      if (doFlip) {
        epSq ^= 56;
      }
      planes[epSq * NUM_PLANES + 12] = 1.0;
    }
  }

  // Channels 13..96: Mode 0 copies ply t=0 pieces (0..11) into all 7 history slots
  for (let sq = 0; sq < NUM_SQUARES; sq += 1) {
    const base = sq * NUM_PLANES;
    for (let k = 0; k < 7; k += 1) {
      const dstOffset = base + 13 + k * 12;
      for (let p = 0; p < 12; p += 1) {
        planes[dstOffset + p] = planes[base + p];
      }
    }
  }

  // Channels 97..104: repetition planes remain 0.0 in Mode 0

  // Channels 105..108: castling rights (own_K, own_Q, opp_K, opp_Q)
  const rights = doFlip
    ? [
        castling.includes('k'),
        castling.includes('q'),
        castling.includes('K'),
        castling.includes('Q'),
      ]
    : [
        castling.includes('K'),
        castling.includes('Q'),
        castling.includes('k'),
        castling.includes('q'),
      ];

  // Channel 110: normalized halfmove clock
  const clampedHalfmove = Math.min(Math.max(halfmove, 0), 100) / 100.0;

  for (let sq = 0; sq < NUM_SQUARES; sq += 1) {
    const base = sq * NUM_PLANES;
    for (let i = 0; i < 4; i += 1) {
      if (rights[i]) {
        planes[base + 105 + i] = 1.0;
      }
    }
    if (isBlack) {
      planes[base + 109] = 1.0;
    }
    planes[base + 110] = clampedHalfmove;
    // Channel 111: history_valid_mask = 0.0 for Mode 0
  }

  return planes;
}

/**
 * Legal-move masked softmax over 1,968-move policy logits with Black flip/unflip.
 *
 * @param {ArrayLike<number>} logits Length >= 1968 float logits in canonical STM coordinates.
 * @param {readonly string[]} legalMovesUci Board-coordinate legal UCI moves (e.g. from chess.js).
 * @param {boolean} isBlack True if Black is to move.
 * @param {number} [topK=5] Number of top moves to return.
 * @returns {{ topMoves: Array<{ uci: string, prob: number, logit: number }>, legalCount: number, entropy: number }}
 */
export function decodePolicyLogits(logits, legalMovesUci, isBlack, topK = 5) {
  if (!logits || logits.length < VOCAB_SIZE) {
    throw new Error(`Expected at least ${VOCAB_SIZE} policy logits, got ${logits?.length ?? 0}`);
  }

  const seen = new Set();
  const candidates = [];
  let maxLogit = -Infinity;

  for (const rawUci of legalMovesUci || []) {
    const uci = String(rawUci).toLowerCase();
    if (seen.has(uci)) continue;
    const canonUci = isBlack ? flipMoveUci(uci) : uci;
    const idx = MOVE_TO_IDX.get(canonUci);
    if (idx === undefined) continue;
    seen.add(uci);
    const val = Number(logits[idx]);
    const logit = Number.isFinite(val) ? val : -1e9;
    if (logit > maxLogit) maxLogit = logit;
    candidates.push({ uci, logit });
  }

  if (candidates.length === 0) {
    return { topMoves: [], legalCount: 0, entropy: 0 };
  }

  let sumExp = 0;
  const exps = new Float64Array(candidates.length);
  for (let i = 0; i < candidates.length; i += 1) {
    const e = Math.exp(candidates[i].logit - maxLogit);
    exps[i] = e;
    sumExp += e;
  }

  const invSum = sumExp > 0 ? 1 / sumExp : 1 / candidates.length;
  let entropy = 0;
  const scored = candidates.map((c, i) => {
    const prob = sumExp > 0 ? exps[i] * invSum : invSum;
    if (prob > 1e-12) {
      entropy -= prob * Math.log(prob);
    }
    return {
      uci: c.uci,
      prob,
      logit: c.logit,
    };
  });

  scored.sort((a, b) => {
    if (b.prob !== a.prob) return b.prob - a.prob;
    return a.uci < b.uci ? -1 : a.uci > b.uci ? 1 : 0;
  });

  const limit = Math.max(0, Math.floor(topK));
  return {
    topMoves: scored.slice(0, limit),
    legalCount: scored.length,
    entropy,
  };
}

/**
 * Decode 3-class `[Win, Draw, Loss]` STM logits to probabilities in both STM and White POV.
 * When `isBlack === true`, White-POV swaps `[W, D, L] -> [L, D, W]`.
 *
 * @param {ArrayLike<number>} wdlLogits Length >= 3 (`[win, draw, loss]` in STM POV).
 * @param {boolean} isBlack True if Black is to move.
 * @returns {{
 *   stm: { win: number, draw: number, loss: number, expectedScore: number },
 *   white: { win: number, draw: number, loss: number, expectedScore: number }
 * }}
 */
export function decodeWdl(wdlLogits, isBlack) {
  if (!wdlLogits || wdlLogits.length < 3) {
    throw new Error(`Expected 3 WDL logits, got ${wdlLogits?.length ?? 0}`);
  }
  const l0 = Number(wdlLogits[0]);
  const l1 = Number(wdlLogits[1]);
  const l2 = Number(wdlLogits[2]);
  const maxL = Math.max(l0, l1, l2);
  const e0 = Math.exp(l0 - maxL);
  const e1 = Math.exp(l1 - maxL);
  const e2 = Math.exp(l2 - maxL);
  const sum = e0 + e1 + e2 || 1;

  const stmWin = e0 / sum;
  const stmDraw = e1 / sum;
  const stmLoss = e2 / sum;
  const stmExpected = stmWin + 0.5 * stmDraw;

  const whiteWin = isBlack ? stmLoss : stmWin;
  const whiteDraw = stmDraw;
  const whiteLoss = isBlack ? stmWin : stmLoss;
  const whiteExpected = whiteWin + 0.5 * whiteDraw;

  return {
    stm: { win: stmWin, draw: stmDraw, loss: stmLoss, expectedScore: stmExpected },
    white: { win: whiteWin, draw: whiteDraw, loss: whiteLoss, expectedScore: whiteExpected },
  };
}

/**
 * Decode scalar Moves-Left Head output `log(1 + plies_remaining)` to plies remaining.
 *
 * @param {number | ArrayLike<number>} mlhVal
 * @returns {number}
 */
export function decodeMlhPlies(mlhVal) {
  const raw =
    mlhVal !== null && typeof mlhVal === 'object' && 'length' in mlhVal
      ? Number(mlhVal[0])
      : Number(mlhVal);
  if (!Number.isFinite(raw)) return 0;
  return Math.max(0, Math.expm1(raw));
}

/**
 * Compute exact Ouro geometric halting distribution from per-loop hazards `h_r in [0, 1]`.
 *
 * Matches `LearnedHaltingGate.forward` (`heads.py:239-253`):
 * - `p(halt | r) = rem * h_r` for `r < R - 1`, `rem <- rem * (1 - h_r)`
 * - `p(halt | R - 1) = rem` (final step absorbs all remaining survival mass -> exact sum 1.0)
 * - `E[R] = sum_{r=0..R-1} (r + 1) * p(halt | r)`
 *
 * @param {ArrayLike<number>} hazards Per-loop sigmoid hazards `[h_1, ..., h_R]`.
 * @returns {{ haltProbs: number[], survivalProbs: number[], expectedDepth: number, sumProb: number }}
 */
export function computeOuroHalting(hazards) {
  const n = hazards?.length ?? 0;
  if (n === 0) {
    return { haltProbs: [], survivalProbs: [], expectedDepth: 0, sumProb: 0 };
  }

  const haltProbs = new Array(n);
  const survivalProbs = new Array(n);
  let remaining = 1.0;

  for (let r = 0; r < n; r += 1) {
    const raw = Number(hazards[r]);
    const h = Number.isFinite(raw) ? Math.min(Math.max(raw, 0), 1) : 0;
    if (r === n - 1) {
      haltProbs[r] = remaining;
      survivalProbs[r] = 0.0;
      remaining = 0.0;
    } else {
      const pHalt = remaining * h;
      const nextRemaining = remaining * (1.0 - h);
      haltProbs[r] = pHalt;
      survivalProbs[r] = nextRemaining;
      remaining = nextRemaining;
    }
  }

  let expectedDepth = 0;
  let sumProb = 0;
  for (let r = 0; r < n; r += 1) {
    expectedDepth += (r + 1) * haltProbs[r];
    sumProb += haltProbs[r];
  }

  return { haltProbs, survivalProbs, expectedDepth, sumProb };
}

/**
 * Convergence-delta proxy halting distribution for Phase 1 ONNX bundles exported
 * without `halt_gate.onnx`. Maps smaller relative loop deltas `||h_r - h_{r-1}|| / ||h_{r-1}||`
 * to higher proxy stopping hazards and passes them through the exact geometric law.
 *
 * @param {ArrayLike<number>} relativeDeltas Per-loop relative deltas of length R.
 * @param {number} [temperature=3.0]
 * @returns {{ hazards: number[], haltProbs: number[], survivalProbs: number[], expectedDepth: number, sumProb: number }}
 */
export function computeProxyHalting(relativeDeltas, temperature = 3.0) {
  const n = relativeDeltas?.length ?? 0;
  if (n === 0) {
    return { hazards: [], haltProbs: [], survivalProbs: [], expectedDepth: 0, sumProb: 0 };
  }
  const hazards = new Array(n);
  for (let r = 0; r < n; r += 1) {
    const d = Math.max(0, Number(relativeDeltas[r]) || 0);
    // Smaller relative change -> closer to fixed point -> higher stopping proxy hazard
    hazards[r] = Math.min(Math.max(Math.exp(-temperature * d), 0.02), 0.98);
  }
  const geo = computeOuroHalting(hazards);
  return { hazards, ...geo };
}

/**
 * Compute per-loop 64-square L2 deltas `||h_r - h_{r-1}||_2`, cumulative focus
 * heatmaps, global L2 deltas, and relative deltas from a trajectory of hidden states
 * `[h_0, h_1, ..., h_R]` (each flat length `64 * dModel`).
 *
 * Properly unflips canonical square indices to real chessboard coordinates via
 * `sq_board = sq_canon ^ 56` when `isBlack === true`!
 *
 * @param {readonly ArrayLike<number>[]} states Length `R + 1` array of flat `(64 * dModel)` vectors.
 * @param {boolean} isBlack True if Black is to move (triggers `sq ^ 56` unflip).
 * @param {number} [dModel] Optional embedding dimension; inferred from `states[0].length / 64`.
 * @returns {{
 *   squareDeltas: Float32Array[],
 *   cumSquareDeltas: Float32Array[],
 *   globalDeltas: number[],
 *   relativeDeltas: number[],
 *   stateNorms: number[]
 * }}
 */
export function computeLoopDeltas(states, isBlack, dModel) {
  if (!Array.isArray(states) || states.length < 2) {
    throw new Error('computeLoopDeltas requires at least 2 states [h_0, h_1, ...]');
  }
  const flatLen = states[0]?.length ?? 0;
  const d = dModel ?? Math.floor(flatLen / NUM_SQUARES);
  if (!Number.isInteger(d) || d <= 0 || flatLen !== NUM_SQUARES * d) {
    throw new Error(`Invalid state vector length ${flatLen} for 64 squares (dModel=${d})`);
  }

  const numLoops = states.length - 1;
  const eps = 1e-8;

  const stateNorms = new Array(states.length);
  for (let t = 0; t < states.length; t += 1) {
    const s = states[t];
    if (!s || s.length !== flatLen) {
      throw new Error(`State ${t} length ${s?.length ?? 0} does not match ${flatLen}`);
    }
    let normSq = 0;
    for (let i = 0; i < flatLen; i += 1) {
      const v = s[i];
      normSq += v * v;
    }
    stateNorms[t] = Math.sqrt(normSq);
  }

  const squareDeltas = new Array(numLoops);
  const cumSquareDeltas = new Array(numLoops);
  const globalDeltas = new Array(numLoops);
  const relativeDeltas = new Array(numLoops);
  const runningCum = new Float64Array(NUM_SQUARES);

  for (let r = 0; r < numLoops; r += 1) {
    const prev = states[r];
    const curr = states[r + 1];
    const sqDeltaBoard = new Float32Array(NUM_SQUARES);
    const cumBoard = new Float32Array(NUM_SQUARES);
    let globalSq = 0;

    for (let sqCanon = 0; sqCanon < NUM_SQUARES; sqCanon += 1) {
      const offset = sqCanon * d;
      let sumSq = 0;
      for (let k = 0; k < d; k += 1) {
        const diff = curr[offset + k] - prev[offset + k];
        sumSq += diff * diff;
      }
      globalSq += sumSq;
      const sqBoard = isBlack ? sqCanon ^ 56 : sqCanon;
      const l2 = Math.sqrt(sumSq);
      sqDeltaBoard[sqBoard] = l2;
      runningCum[sqBoard] += l2;
    }

    for (let sqBoard = 0; sqBoard < NUM_SQUARES; sqBoard += 1) {
      cumBoard[sqBoard] = runningCum[sqBoard];
    }

    const globalL2 = Math.sqrt(globalSq);
    squareDeltas[r] = sqDeltaBoard;
    cumSquareDeltas[r] = cumBoard;
    globalDeltas[r] = globalL2;
    relativeDeltas[r] = globalL2 / (stateNorms[r] + eps);
  }

  return {
    squareDeltas,
    cumSquareDeltas,
    globalDeltas,
    relativeDeltas,
    stateNorms,
  };
}
