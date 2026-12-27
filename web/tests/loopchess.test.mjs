import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { Chess } from '../vendor/chess.mjs';
import {
  VOCAB_SIZE,
  NUM_SQUARES,
  NUM_PLANES,
  EXPECTED_VOCAB_SHA256,
  IDX_TO_MOVE,
  MOVE_TO_IDX,
  flipMoveUci,
  unflipMove,
  encodeFenMode0,
  decodePolicyLogits,
  decodeWdl,
  decodeMlhPlies,
  computeOuroHalting,
  computeProxyHalting,
  computeLoopDeltas,
  squareIdxToName,
  squareNameToIdx,
} from '../js/loopchess_codec.js';
import {
  LoopChessRunner,
  MODEL_PRESETS,
  computeEffectiveLayers,
  formatRemoteLoadError,
  isSafeManifestFilename,
  resolveCoreStepSignature,
  resolveModelTopology,
  sanitizeRunnerUrl,
  summarizeReversals,
} from '../js/loopchess_runner.js';
import {
  escapeHtml,
  sanitizeUrl,
  normalizeSquareHeatmap,
  heatColorForNormalized,
  detectMoveReversals,
  formatSquareAriaLabel,
  extractDemoModelCatalog,
  renderTopMovesHtml,
  renderWdlBarHtml,
  buildHaltingSvg,
  buildDeltaSparklineSvg,
  validateDemosPayload,
} from '../js/loopchess_app.js';

const demosData = JSON.parse(
  fs.readFileSync(new URL('../data/loopchess_demos.json', import.meta.url), 'utf8'),
);
const loopchessHtml = fs.readFileSync(new URL('../loopchess.html', import.meta.url), 'utf8');
const loopchessCss = fs.readFileSync(new URL('../loopchess.css', import.meta.url), 'utf8');
const loopchessAppJs = fs.readFileSync(new URL('../js/loopchess_app.js', import.meta.url), 'utf8');
const indexHtml = fs.readFileSync(new URL('../index.html', import.meta.url), 'utf8');
const dashboardHtml = fs.readFileSync(new URL('../dashboard.html', import.meta.url), 'utf8');
const blogHtml = fs.readFileSync(new URL('../blog.html', import.meta.url), 'utf8');

function sha256Float32LE(arr) {
  const bytes = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
  return crypto.createHash('sha256').update(bytes).digest('hex');
}

// ---------------------------------------------------------------------------
// 1. Move Vocabulary & Flipping
// ---------------------------------------------------------------------------

test('1,968-move vocabulary matches Python move_vocab.py SHA-256 bit-for-bit', () => {
  assert.equal(IDX_TO_MOVE.length, VOCAB_SIZE);
  assert.equal(MOVE_TO_IDX.size, VOCAB_SIZE);
  assert.equal(IDX_TO_MOVE[0], 'a1b1');
  assert.equal(IDX_TO_MOVE[1791], 'h8g8');
  assert.equal(IDX_TO_MOVE[1792], 'a7a8q');
  assert.equal(IDX_TO_MOVE[1879], 'h7h8n');
  assert.equal(IDX_TO_MOVE[1880], 'a2a1q');
  assert.equal(IDX_TO_MOVE[1967], 'h2h1n');

  const digest = crypto.createHash('sha256').update(IDX_TO_MOVE.join('\n'), 'utf8').digest('hex');
  assert.equal(digest, EXPECTED_VOCAB_SHA256);
});

test('flipMoveUci is an exact involution preserving files and promotion characters', () => {
  const samples = ['e2e4', 'g1f3', 'e7e8q', 'a7b8n', 'h2h1r', 'd8g5'];
  for (const m of samples) {
    assert.equal(flipMoveUci(flipMoveUci(m)), m);
  }
  assert.equal(flipMoveUci('e2e4'), 'e7e5');
  assert.equal(flipMoveUci('e7e8q'), 'e2e1q');
  assert.equal(flipMoveUci('d8g5'), 'd1g4');
  assert.equal(unflipMove('d1g4', true), 'd8g5');
  assert.equal(unflipMove('e2e4', false), 'e2e4');
  assert.throws(() => flipMoveUci('bad'));
  assert.throws(() => flipMoveUci('e0e9'));
});

// ---------------------------------------------------------------------------
// 2. Mode-0 Board Encoding Parity with Python
// ---------------------------------------------------------------------------

test('encodeFenMode0 matches Python board_encoding.py bit-for-bit on White & Black FENs', () => {
  const whiteFen = 'rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 7 3';
  const blackFen = 'rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPP2PPP/RNBQKBNR b KQkq e3 12 3';

  const wPlanes = encodeFenMode0(whiteFen, true);
  assert.equal(wPlanes.length, NUM_SQUARES * NUM_PLANES);

  // White King on e1 (sq=4) -> own King plane 5
  assert.equal(wPlanes[squareNameToIdx('e1') * 112 + 5], 1.0);
  // Black King on e8 (sq=60) -> opp King plane 11
  assert.equal(wPlanes[squareNameToIdx('e8') * 112 + 11], 1.0);
  // En-passant f6 -> ch 12
  assert.equal(wPlanes[squareNameToIdx('f6') * 112 + 12], 1.0);
  // 7 history copies (13..96) match current ply pieces (0..11)
  for (let k = 0; k < 7; k += 1) {
    assert.equal(wPlanes[squareNameToIdx('e1') * 112 + 13 + k * 12 + 5], 1.0);
  }
  // Repetition planes 97..104 are 0
  for (let ch = 97; ch <= 104; ch += 1) {
    assert.equal(wPlanes[ch], 0.0);
  }
  // Castling KQkq -> ch 105..108 = 1.0; orig_stm ch 109 = 0.0; halfmove ch 110 = 0.07; mask ch 111 = 0.0
  assert.equal(wPlanes[105], 1.0);
  assert.equal(wPlanes[106], 1.0);
  assert.equal(wPlanes[107], 1.0);
  assert.equal(wPlanes[108], 1.0);
  assert.equal(wPlanes[109], 0.0);
  assert.ok(Math.abs(wPlanes[110] - 0.07) < 1e-6);
  assert.equal(wPlanes[111], 0.0);

  // Black-to-move: sq ^ 56 vertical flip + own/opp piece swap
  const bPlanes = encodeFenMode0(blackFen, true);
  // Black King on e8 (sq=60) flips to e1 (60 ^ 56 = 4) in own King plane 5
  assert.equal(bPlanes[(squareNameToIdx('e8') ^ 56) * 112 + 5], 1.0);
  // White King on e1 (sq=4) flips to e8 (4 ^ 56 = 60) in opp King plane 11
  assert.equal(bPlanes[(squareNameToIdx('e1') ^ 56) * 112 + 11], 1.0);
  // En-passant e3 (sq=20) flips to e6 (20 ^ 56 = 44) in ch 12
  assert.equal(bPlanes[(squareNameToIdx('e3') ^ 56) * 112 + 12], 1.0);
  // orig_stm ch 109 = 1.0; halfmove ch 110 = 0.12; history_valid_mask ch 111 = 0.0
  assert.equal(bPlanes[109], 1.0);
  assert.ok(Math.abs(bPlanes[110] - 0.12) < 1e-6);
  assert.equal(bPlanes[111], 0.0);

  // Exact byte-for-byte IEEE-754 Float32Array SHA-256 parity with Python encode_fen_mode0
  assert.equal(
    sha256Float32LE(wPlanes),
    '3621b197baf03493eaa91f2f96a917bb0dc2c6053ddfd6939ccd9d140f485220',
  );
  assert.equal(
    sha256Float32LE(bPlanes),
    'a35336cc8337b603b78eef3891247970093e091c6e4899540db05a2df06cba19',
  );
});

// ---------------------------------------------------------------------------
// 3. Policy Decoding, WDL POV Swap, MLH, Halting & Loop Deltas
// ---------------------------------------------------------------------------

test('decodePolicyLogits masks strictly to legal moves and unflips Black moves', () => {
  const logits = new Float32Array(VOCAB_SIZE);
  // Huge logit on an illegal move must be ignored
  logits[MOVE_TO_IDX.get('a1h8')] = 1000.0;

  // Black to move: legal moves d8g5 (canon d1g4) and d5c3 (canon d4c6)
  logits[MOVE_TO_IDX.get('d1g4')] = 5.0;
  logits[MOVE_TO_IDX.get('d4c6')] = 2.0;

  const decoded = decodePolicyLogits(logits, ['d8g5', 'd5c3'], true, 5);
  assert.equal(decoded.legalCount, 2);
  assert.equal(decoded.topMoves[0].uci, 'd8g5');
  assert.equal(decoded.topMoves[1].uci, 'd5c3');
  const probSum = decoded.topMoves.reduce((acc, m) => acc + m.prob, 0);
  assert.ok(Math.abs(probSum - 1.0) < 1e-9);
  assert.ok(decoded.topMoves[0].prob > 0.94);
});

test('decodeWdl swaps [W, D, L] -> [L, D, W] for White-POV when Black is to move', () => {
  const logits = [3.0, 1.0, 0.0]; // Strong STM win
  const whiteStm = decodeWdl(logits, false);
  const blackStm = decodeWdl(logits, true);

  assert.ok(whiteStm.white.win > 0.8);
  assert.ok(Math.abs(whiteStm.white.win - whiteStm.stm.win) < 1e-9);

  // When Black is to move, STM win is White loss!
  assert.ok(Math.abs(blackStm.white.loss - blackStm.stm.win) < 1e-9);
  assert.ok(Math.abs(blackStm.white.win - blackStm.stm.loss) < 1e-9);
  assert.ok(Math.abs(blackStm.white.draw - blackStm.stm.draw) < 1e-9);
  assert.ok(blackStm.white.expectedScore < 0.2);

  assert.ok(Math.abs(decodeMlhPlies(Math.log1p(42)) - 42) < 1e-9);
  assert.equal(decodeMlhPlies(Float32Array.from([-2.5])), 0);
});

test('computeOuroHalting sums to 1.0 and computes exact expected depth E[R]', () => {
  const res = computeOuroHalting([0.2, 0.5, 0.5, 0.1]);
  // r=1: 0.2, rem=0.8
  // r=2: 0.8*0.5 = 0.4, rem=0.4
  // r=3: 0.4*0.5 = 0.2, rem=0.2
  // r=4: absorbs rem = 0.2
  assert.ok(Math.abs(res.haltProbs[0] - 0.2) < 1e-12);
  assert.ok(Math.abs(res.haltProbs[1] - 0.4) < 1e-12);
  assert.ok(Math.abs(res.haltProbs[2] - 0.2) < 1e-12);
  assert.ok(Math.abs(res.haltProbs[3] - 0.2) < 1e-12);
  assert.ok(Math.abs(res.sumProb - 1.0) < 1e-12);
  const expectedEr = 1 * 0.2 + 2 * 0.4 + 3 * 0.2 + 4 * 0.2;
  assert.ok(Math.abs(res.expectedDepth - expectedEr) < 1e-12);

  const proxy = computeProxyHalting([0.8, 0.4, 0.2, 0.1]);
  assert.ok(Math.abs(proxy.sumProb - 1.0) < 1e-12);
  assert.ok(proxy.expectedDepth >= 1 && proxy.expectedDepth <= 4);
});

test('computeLoopDeltas computes exact L2 norms and unflips Black squares via sq ^ 56', () => {
  const d = 4;
  const h0 = new Float32Array(64 * d);
  const h1 = new Float32Array(64 * d);
  const h2 = new Float32Array(64 * d);

  // Perturb canonical square e1 (sq_canon = 4) by [3, 4, 0, 0] -> L2 = 5.0
  const sqCanon = squareNameToIdx('e1'); // 4
  h1[sqCanon * d + 0] = 3.0;
  h1[sqCanon * d + 1] = 4.0;
  // Perturb further in loop 2 by [0, 0, 6, 8] -> L2 = 10.0, cum = 15.0
  h2[sqCanon * d + 0] = 3.0;
  h2[sqCanon * d + 1] = 4.0;
  h2[sqCanon * d + 2] = 6.0;
  h2[sqCanon * d + 3] = 8.0;

  // White: stays on e1 (sq=4)
  const wRes = computeLoopDeltas([h0, h1, h2], false, d);
  assert.ok(Math.abs(wRes.squareDeltas[0][sqCanon] - 5.0) < 1e-5);
  assert.ok(Math.abs(wRes.squareDeltas[1][sqCanon] - 10.0) < 1e-5);
  assert.ok(Math.abs(wRes.cumSquareDeltas[1][sqCanon] - 15.0) < 1e-5);
  assert.equal(wRes.squareDeltas[0][sqCanon ^ 56], 0);

  // Black: unflipped to e8 (sq_canon ^ 56 = 60)!
  const bRes = computeLoopDeltas([h0, h1, h2], true, d);
  const expectedBoardSq = sqCanon ^ 56; // 60 = e8
  assert.equal(squareIdxToName(expectedBoardSq), 'e8');
  assert.ok(Math.abs(bRes.squareDeltas[0][expectedBoardSq] - 5.0) < 1e-5);
  assert.ok(Math.abs(bRes.cumSquareDeltas[1][expectedBoardSq] - 15.0) < 1e-5);
  assert.equal(bRes.squareDeltas[0][sqCanon], 0);
});

// ---------------------------------------------------------------------------
// 4. LoopChessRunner Offline Tests (Mocked ORT: ouro_halt, huginn_dory, halt_gate, proxy)
// ---------------------------------------------------------------------------

function makeMockOrt({
  dModel = 8,
  expectE = false,
  hasHaltGate = true,
  failWebGpu = false,
}) {
  const createdSessions = [];
  const createdTensors = [];

  class MockTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      this.disposeCount = 0;
      createdTensors.push(this);
    }

    dispose() {
      this.disposeCount += 1;
    }
  }

  const ort = {
    env: { wasm: { numThreads: 4 } },
    Tensor: MockTensor,
    InferenceSession: {
      async create(bytes, opts) {
        if (failWebGpu && opts.executionProviders.includes('webgpu')) {
          throw new Error('Simulated WebGPU unavailable');
        }
        const tag = new TextDecoder().decode(bytes);
        createdSessions.push({ tag, providers: opts.executionProviders });

        if (tag === 'PRELUDE') {
          return {
            inputNames: ['board_planes'],
            outputNames: ['e'],
            async run(feeds) {
              assert.ok(feeds.board_planes);
              const e = new Float32Array(64 * dModel).fill(0.5);
              return { e: new MockTensor('float32', e, [1, 64, dModel]) };
            },
          };
        }

        if (tag === 'CORE') {
          let stepCount = 0;
          return {
            inputNames: expectE ? ['h_prev', 'e'] : ['h_prev'],
            outputNames: ['h_next'],
            async run(feeds) {
              stepCount += 1;
              if (!expectE && 'e' in feeds) {
                throw new Error('Invalid input name: e');
              }
              if (expectE) {
                assert.ok('e' in feeds, 'huginn_dory core_step must receive e');
              }
              assert.ok('h_prev' in feeds);
              const next = Float32Array.from(feeds.h_prev.data);
              // Add decaying update on square 12 (e2)
              next[12 * dModel] += 1.0 / stepCount;
              return { h_next: new MockTensor('float32', next, [1, 64, dModel]) };
            },
          };
        }

        if (tag === 'CODA') {
          let codaCalls = 0;
          return {
            inputNames: ['h_final'],
            outputNames: ['policy_logits', 'wdl_logits', 'mlh'],
            async run(feeds) {
              codaCalls += 1;
              assert.ok(feeds.h_final);
              const policy = new Float32Array(VOCAB_SIZE);
              // Flip preference from e2e4 at loop 1 to d2d4 at loop >= 2
              policy[MOVE_TO_IDX.get('e2e4')] = codaCalls === 1 ? 5.0 : 1.0;
              policy[MOVE_TO_IDX.get('d2d4')] = codaCalls === 1 ? 1.0 : 5.0;
              const wdl = Float32Array.from([1.5, 0.5, -0.5]);
              const mlh = Float32Array.from([Math.log1p(30)]);
              return {
                policy_logits: new MockTensor('float32', policy, [1, VOCAB_SIZE]),
                wdl_logits: new MockTensor('float32', wdl, [1, 3]),
                mlh: new MockTensor('float32', mlh, [1, 1]),
              };
            },
          };
        }

        if (tag === 'HALT' && hasHaltGate) {
          return {
            inputNames: ['h_step'],
            outputNames: ['halt_hazard'],
            async run(feeds) {
              assert.ok(feeds.h_step);
              return { halt_hazard: new MockTensor('float32', Float32Array.from([0.35]), [1, 1]) };
            },
          };
        }

        throw new Error(`Unexpected mock ONNX tag: ${tag}`);
      },
    },
  };

  return { ort, createdSessions, createdTensors };
}

function makeMockManifest({ dModel = 8, includeE = false, includeHaltGate = true }) {
  const coreInputs = includeE
    ? { h_prev: ['batch', 64, dModel], e: ['batch', 64, dModel] }
    : { h_prev: ['batch', 64, dModel] };
  const graphs = {
    prelude: {
      file: 'prelude.onnx',
      inputs: { board_planes: ['batch', 64, 112] },
      outputs: { e: ['batch', 64, dModel] },
    },
    core_step: {
      file: 'core_step.onnx',
      inputs: coreInputs,
      outputs: { h_next: ['batch', 64, dModel] },
    },
    coda: {
      file: 'coda.onnx',
      inputs: { h_final: ['batch', 64, dModel] },
      outputs: { policy_logits: ['batch', 1968], wdl_logits: ['batch', 3], mlh: ['batch', 1] },
    },
  };
  if (includeHaltGate) {
    graphs.halt_gate = {
      file: 'halt_gate.onnx',
      inputs: { h_step: ['batch', 64, dModel] },
      outputs: { halt_hazard: ['batch', 1] },
    };
  }
  return {
    architecture: 'loop_chess_transformer_split',
    quant_applied: 'fp16',
    d_model: dModel,
    input_channels: 112,
    max_loops: 32,
    graphs,
  };
}

test('LoopChessRunner runs ouro_halt (pruned e) with halt_gate.onnx via local ArrayBuffers & sets numThreads=1', async () => {
  const { ort } = makeMockOrt({ dModel: 8, expectE: false, hasHaltGate: true });
  const runner = new LoopChessRunner({
    ortLoader: async () => ort,
    useCache: false,
  });

  const enc = (s) => new TextEncoder().encode(s);
  const manifest = makeMockManifest({ dModel: 8, includeE: false, includeHaltGate: true });

  const info = await runner.loadFromFiles({
    'webgpu_manifest.json': JSON.stringify(manifest),
    'prelude.onnx': enc('PRELUDE'),
    'core_step.onnx': enc('CORE'),
    'coda.onnx': enc('CODA'),
    'halt_gate.onnx': enc('HALT'),
  });

  assert.equal(ort.env.wasm.numThreads, 1);
  assert.equal(info.coreAcceptsE, false);
  assert.equal(info.hasHaltGate, true);
  assert.equal(info.haltingSource, 'ouro_halt_gate');

  const startFen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  const traj = await runner.runTrajectory(startFen, ['e2e4', 'd2d4', 'g1f3'], { maxLoops: 4 });

  assert.equal(traj.numLoops, 4);
  assert.equal(traj.haltingSource, 'ouro_halt_gate');
  assert.equal(traj.argmaxChanged, true);
  assert.equal(traj.firstCommitLoop, 2);
  assert.equal(traj.loops[0].topMoves[0].uci, 'e2e4');
  assert.equal(traj.loops[1].topMoves[0].uci, 'd2d4');
  const sumHalt = traj.loops.reduce((a, l) => a + l.haltProb, 0);
  assert.ok(Math.abs(sumHalt - 1.0) < 1e-9);
  assert.ok(Math.abs(traj.loops[0].mlhPlies - 30) < 1e-4);
});

test('LoopChessRunner runs huginn_dory (with e) without halt_gate.onnx via URL loader + WebGPU->WASM fallback', async () => {
  const { ort } = makeMockOrt({ dModel: 8, expectE: true, hasHaltGate: false, failWebGpu: true });
  const enc = (s) => new TextEncoder().encode(s);
  const manifest = makeMockManifest({ dModel: 8, includeE: true, includeHaltGate: false });

  const fakeFiles = {
    'https://example.org/model/webgpu_manifest.json': JSON.stringify(manifest),
    'https://example.org/model/prelude.onnx': enc('PRELUDE'),
    'https://example.org/model/core_step.onnx': enc('CORE'),
    'https://example.org/model/coda.onnx': enc('CODA'),
  };

  const mockFetch = async (url) => {
    if (!(url in fakeFiles)) return { ok: false, status: 404 };
    const payload = fakeFiles[url];
    return {
      ok: true,
      status: 200,
      headers: new Map(),
      async json() {
        return JSON.parse(payload);
      },
      async arrayBuffer() {
        return payload.buffer.slice(payload.byteOffset, payload.byteOffset + payload.byteLength);
      },
    };
  };

  const runner = new LoopChessRunner({
    ortLoader: async () => ort,
    fetchImpl: mockFetch,
    useCache: false,
  });

  // Rejects dangerous URL schemes
  await assert.rejects(() => runner.loadFromUrl('javascript:alert(1)'));
  assert.equal(sanitizeRunnerUrl('data:text/plain,evil'), '');
  assert.equal(sanitizeRunnerUrl('https://huggingface.co/foo/bar/'), 'https://huggingface.co/foo/bar');

  const info = await runner.loadFromUrl('https://example.org/model/');
  assert.equal(info.executionProvider, 'wasm');
  assert.equal(info.coreAcceptsE, true);
  assert.equal(info.hasHaltGate, false);
  assert.equal(info.haltingSource, 'convergence_proxy');

  const traj = await runner.runTrajectory(
    'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
    ['e2e4', 'd2d4'],
    { maxLoops: 3 },
  );
  assert.equal(traj.haltingSource, 'convergence_proxy');
  assert.equal(traj.loops.length, 3);
  const sumProxy = traj.loops.reduce((a, l) => a + l.haltProb, 0);
  assert.ok(Math.abs(sumProxy - 1.0) < 1e-9);
});

test('resolveCoreStepSignature, topology metadata (52L/26L), and privacy-safe MODEL_PRESETS', () => {
  const ouroSig = resolveCoreStepSignature(makeMockManifest({ includeE: false }));
  assert.equal(ouroSig.acceptsE, false);
  assert.equal(ouroSig.hInputName, 'h_prev');

  const hugSig = resolveCoreStepSignature(makeMockManifest({ includeE: true }));
  assert.equal(hugSig.acceptsE, true);
  assert.equal(hugSig.eInputName, 'e');

  assert.equal(MODEL_PRESETS.length, 4);
  const p1mHosted = MODEL_PRESETS.find((p) => p.id === 'loopchess-1m-q8c4');
  const p1mFp16 = MODEL_PRESETS.find((p) => p.id === 'loopchess-1m-fp16');
  const p1mQ4 = MODEL_PRESETS.find((p) => p.id === 'loopchess-1m-q4f16');
  const p50mQ4 = MODEL_PRESETS.find((p) => p.id === 'loopchess-50m-q4f16');
  assert.ok(p1mHosted && p1mFp16 && p1mQ4 && p50mQ4);
  assert.equal(p1mHosted.publicHosted, true);
  assert.equal(p1mHosted.baseUrl, './models/loopchess-1m-q8c4');
  assert.equal(p1mHosted.effective_layers_at_r8, 26);
  assert.equal(
    fs.existsSync(new URL('../models/loopchess-1m-q8c4/webgpu_manifest.json', import.meta.url)),
    true,
    'Hosted LoopChess-1M bundle manifest must exist in web/models/loopchess-1m-q8c4/',
  );

  // Privacy-safe defaults: no private HF slugs or broken unhosted default URLs
  for (const preset of MODEL_PRESETS) {
    if (!preset.publicHosted) {
      assert.equal(preset.baseUrl, '', `Unhosted preset ${preset.id} must not pre-fill a broken URL`);
    }
    assert.ok(!JSON.stringify(preset).includes('winsonly'), 'Never leak private HF org slugs');
    assert.ok(!String(preset.exportHint || '').includes('--export-halt-gate'), 'No invalid CLI flags');
  }

  // Exact sequential effective layer topology: 2 + 6*8 + 2 = 52 (50M), 1 + 3*8 + 1 = 26 (1M)
  assert.equal(p50mQ4.n_prelude, 2);
  assert.equal(p50mQ4.n_core, 6);
  assert.equal(p50mQ4.n_coda, 2);
  assert.equal(p50mQ4.effective_layers_at_r8, 52);
  assert.equal(computeEffectiveLayers(p50mQ4, 8), 52);

  assert.equal(p1mFp16.n_prelude, 1);
  assert.equal(p1mFp16.n_core, 3);
  assert.equal(p1mFp16.n_coda, 1);
  assert.equal(p1mFp16.effective_layers_at_r8, 26);
  assert.equal(computeEffectiveLayers(p1mFp16, 8), 26);
  assert.equal(p1mQ4.effective_layers_at_r8, 26);

  // Fallback topology resolution when older manifests omit n_prelude/n_core/n_coda
  const inferred1m = resolveModelTopology({ d_model: 128 });
  assert.equal(inferred1m.effective_layers_at_r8, 26);
  const inferred50m = resolveModelTopology({ preset: 'loop_50m' });
  assert.equal(inferred50m.effective_layers_at_r8, 52);
});

test('LoopChessRunner.loadFromUrl produces crisp user-friendly 401/404 fallback messages', async () => {
  const msg401 = formatRemoteLoadError(401, 'webgpu_manifest.json');
  assert.ok(msg401.includes('HTTP 401'));
  assert.ok(msg401.includes('Load Local .onnx Bundle'));
  assert.ok(msg401.includes('Offline Real-Weight Demos'));

  const msg404 = formatRemoteLoadError(404, 'webgpu_manifest.json');
  assert.ok(msg404.includes('HTTP 404'));
  assert.ok(msg404.includes('Load Local .onnx Bundle'));
  assert.ok(msg404.includes('Offline Real-Weight Demos'));

  for (const status of [401, 404]) {
    const runner = new LoopChessRunner({
      fetchImpl: async () => ({ ok: false, status }),
      useCache: false,
    });
    await assert.rejects(
      () => runner.loadFromUrl('https://example.org/private-or-missing'),
      (err) => {
        assert.equal(err.httpStatus, status);
        assert.ok(err.message.includes(`HTTP ${status}`));
        assert.ok(err.message.includes('Load Local .onnx Bundle'));
        assert.ok(err.message.includes('Offline Real-Weight Demos'));
        return true;
      },
    );
  }
});

test('LoopChessRunner.loadFromUrl rejects malformed manifest filenames (path traversal, slashes, schemes)', async () => {
  assert.equal(isSafeManifestFilename('prelude.onnx'), true);
  assert.equal(isSafeManifestFilename('core_step_q4f16.onnx'), true);

  const badNames = [
    '../secret.onnx',
    '..\\secret.onnx',
    'sub/prelude.onnx',
    'sub\\prelude.onnx',
    'https://evil.example/prelude.onnx',
    'javascript:alert(1)',
    'file:///etc/passwd',
    'prelude.onnx?token=1',
    'prelude.onnx#frag',
    '.',
    '..',
    '',
  ];

  for (const badFile of badNames) {
    assert.equal(isSafeManifestFilename(badFile), false, `Expected unsafe: ${badFile}`);
  }

  for (const badFile of ['../secret.onnx', 'sub/prelude.onnx', 'a\\b.onnx', 'https://evil.test/x.onnx']) {
    const { ort } = makeMockOrt({ dModel: 8, expectE: false, hasHaltGate: false });
    const badManifest = makeMockManifest({ dModel: 8, includeE: false, includeHaltGate: false });
    badManifest.graphs.prelude.file = badFile;

    const fetchedUrls = [];
    const mockFetch = async (url) => {
      fetchedUrls.push(url);
      if (url.endsWith('/webgpu_manifest.json')) {
        return {
          ok: true,
          status: 200,
          headers: new Map(),
          async json() {
            return badManifest;
          },
        };
      }
      throw new Error(`Should never fetch unsafe URL: ${url}`);
    };

    const runner = new LoopChessRunner({
      ortLoader: async () => ort,
      fetchImpl: mockFetch,
      useCache: false,
    });

    await assert.rejects(
      () => runner.loadFromUrl('https://example.org/model'),
      /Unsafe manifest filename/,
    );
    assert.deepEqual(fetchedUrls, ['https://example.org/model/webgpu_manifest.json']);
  }
});

test('LoopChessRunner.runTrajectory invokes .dispose() exactly once on all intermediate ORT tensors across R loops', async () => {
  const startFen = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
  const enc = (s) => new TextEncoder().encode(s);

  // Case 1: ouro_halt with halt_gate across R=6 loops
  {
    const { ort, createdTensors } = makeMockOrt({ dModel: 8, expectE: false, hasHaltGate: true });
    const runner = new LoopChessRunner({ ortLoader: async () => ort, useCache: false });
    const manifest = makeMockManifest({ dModel: 8, includeE: false, includeHaltGate: true });
    await runner.loadFromFiles({
      'webgpu_manifest.json': JSON.stringify(manifest),
      'prelude.onnx': enc('PRELUDE'),
      'core_step.onnx': enc('CORE'),
      'coda.onnx': enc('CODA'),
      'halt_gate.onnx': enc('HALT'),
    });

    await runner.runTrajectory(startFen, ['e2e4', 'd2d4'], { maxLoops: 6 });
    // Expected tensors: planesTensor (1) + e (1) + 6 * (h_next(1) + coda(3) + halt(1)) = 32
    assert.equal(createdTensors.length, 32);
    for (const tensor of createdTensors) {
      assert.equal(tensor.disposeCount, 1, 'Every ORT tensor must be disposed exactly once');
    }
  }

  // Case 2: huginn_dory (reuses e across all R=5 loops) without halt_gate
  {
    const { ort, createdTensors } = makeMockOrt({ dModel: 8, expectE: true, hasHaltGate: false });
    const runner = new LoopChessRunner({ ortLoader: async () => ort, useCache: false });
    const manifest = makeMockManifest({ dModel: 8, includeE: true, includeHaltGate: false });
    await runner.loadFromFiles({
      'webgpu_manifest.json': JSON.stringify(manifest),
      'prelude.onnx': enc('PRELUDE'),
      'core_step.onnx': enc('CORE'),
      'coda.onnx': enc('CODA'),
    });

    await runner.runTrajectory(startFen, ['e2e4', 'd2d4'], { maxLoops: 5 });
    // Expected tensors: planesTensor (1) + e (1) + 5 * (h_next(1) + coda(3)) = 22
    assert.equal(createdTensors.length, 22);
    for (const tensor of createdTensors) {
      assert.equal(tensor.disposeCount, 1, 'Every ORT tensor must be disposed exactly once');
    }
  }
});

// ---------------------------------------------------------------------------
// 5. Real-Weight Demo JSON Validation (web/data/loopchess_demos.json)
// ---------------------------------------------------------------------------

test('loopchess_demos.json passes schema validation with 3 genuine real-weight models (50M, 50M-PLN, 1M) and legal moves', () => {
  const res = validateDemosPayload(demosData);
  assert.equal(res.ok, true, `Validation errors: ${res.errors.join(', ')}`);
  assert.equal(demosData.schema_version, '1.0');
  assert.equal(demosData.source, 'real_pytorch_weights');
  assert.equal(demosData.model.vocab_sha256, EXPECTED_VOCAB_SHA256);
  assert.equal(demosData.positions.length, 6);

  // Privacy hygiene: zero personal paths, usernames, or private HF slugs
  const rawSerialized = JSON.stringify(demosData);
  assert.ok(!rawSerialized.includes('/home/'), 'Must not leak local /home/ paths');
  assert.ok(!rawSerialized.includes('/vol/'), 'Must not leak Modal /vol/ paths');
  assert.ok(!rawSerialized.includes('winsonly'), 'Must not leak private HF org slugs');

  // Top-level multi-model map must include all 3 trained LoopChess checkpoints
  assert.ok(demosData.models && typeof demosData.models === 'object');
  const expectedModelKeys = ['loop_50m', 'loop_50m_pln', 'loop_1m'];
  assert.deepEqual(Object.keys(demosData.models), expectedModelKeys);
  assert.equal(demosData.models.loop_50m.model.param_count, 40821387);
  assert.equal(demosData.models.loop_50m_pln.model.param_count, 40821387);
  assert.equal(demosData.models.loop_1m.model.param_count, 928291);
  assert.ok(Number.isFinite(demosData.models.loop_1m.model.zero_search_bt_elo));
  assert.ok(Number.isFinite(demosData.models.loop_1m.model.mcts16_bt_elo));

  const verifyPositionsSet = (positions, label) => {
    assert.equal(positions.length, 6, `${label} must have 6 curated positions`);
    const hasBlackPosition = positions.some((p) => p.sideToMove === 'b');
    const hasReversal = positions.some((p) => p.argmaxChanged === true && p.reversals.length > 0);
    assert.equal(hasBlackPosition, true, `${label} must include a Black-to-move position`);
    assert.equal(hasReversal, true, `${label} must include at least one genuine move reversal`);

    for (const pos of positions) {
      const board = new Chess(pos.fen);
      const legalUcis = new Set(
        board.moves({ verbose: true }).map((m) => `${m.from}${m.to}${m.promotion || ''}`),
      );
      assert.equal(pos.loops.length, 16);
      assert.equal(pos.haltingSource, 'ouro_halt_gate');
      assert.ok(pos.expectedDepth >= 1 && pos.expectedDepth <= 16);

      const haltSum = pos.loops.reduce((acc, lp) => acc + lp.haltProb, 0);
      assert.ok(Math.abs(haltSum - 1.0) < 1e-3, `Halt sum ${haltSum} != 1.0 on ${label}/${pos.id}`);

      // Cross-verify JS computeOuroHalting matches PyTorch LearnedHaltingGate on real weights
      const jsHalt = computeOuroHalting(pos.loops.map((lp) => lp.haltHazard));
      assert.ok(Math.abs(jsHalt.expectedDepth - pos.expectedDepth) < 1e-3);
      for (let i = 0; i < pos.loops.length; i += 1) {
        assert.ok(Math.abs(jsHalt.haltProbs[i] - pos.loops[i].haltProb) < 1e-4);
      }

      for (const lp of pos.loops) {
        assert.ok(lp.topMoves.length >= 1 && lp.topMoves.length <= 5);
        for (const mv of lp.topMoves) {
          assert.ok(legalUcis.has(mv.uci), `Illegal move ${mv.uci} in ${label}/${pos.id} loop ${lp.r}`);
          assert.ok(mv.prob >= 0 && mv.prob <= 1);
        }
        assert.equal(lp.squareDeltas.length, 64);
        assert.equal(lp.cumSquareDeltas.length, 64);
        for (let sq = 0; sq < 64; sq += 1) {
          assert.ok(Number.isFinite(lp.squareDeltas[sq]) && lp.squareDeltas[sq] >= 0);
          assert.ok(Number.isFinite(lp.cumSquareDeltas[sq]) && lp.cumSquareDeltas[sq] >= 0);
        }
      }
    }
  };

  // Backward-compatible top-level positions + every entry in models map
  verifyPositionsSet(demosData.positions, 'top-level');
  for (const key of expectedModelKeys) {
    assert.equal(demosData.models[key].model.vocab_sha256, EXPECTED_VOCAB_SHA256);
    verifyPositionsSet(demosData.models[key].positions, key);
  }

  // Distinct real weights produce genuinely distinct trajectories across models
  assert.notEqual(
    demosData.models.loop_50m.positions[0].expectedDepth,
    demosData.models.loop_50m_pln.positions[0].expectedDepth,
  );
  assert.notEqual(
    demosData.models.loop_50m.positions[0].expectedDepth,
    demosData.models.loop_1m.positions[0].expectedDepth,
  );

  // validateDemosPayload rejects malformed models entries
  const badModels = validateDemosPayload({
    ...demosData,
    models: { broken: { model: null, positions: [] } },
  });
  assert.equal(badModels.ok, false);
  assert.ok(badModels.errors.some((e) => e.includes('Model broken')));
});

// ---------------------------------------------------------------------------
// 6. Pure SVG Builders, Heatmap, XSS/URL Sanitization & Static HTML Audits
// ---------------------------------------------------------------------------

test('inline SVG builders and HTML renderers produce NaN-free, XSS-safe output', () => {
  const pos = demosData.positions[0];
  const haltSvg = buildHaltingSvg(pos.loops, 8, pos.haltingSource);
  const deltaSvg = buildDeltaSparklineSvg(pos.loops, 8);
  const proxySvg = buildHaltingSvg(pos.loops, 4, 'convergence_proxy');

  for (const svg of [haltSvg, deltaSvg, proxySvg, buildHaltingSvg([], 1), buildDeltaSparklineSvg([], 1)]) {
    assert.ok(svg.startsWith('<svg ') && svg.endsWith('</svg>'));
    assert.ok(!svg.includes('NaN'), `NaN found in SVG: ${svg.slice(0, 160)}`);
    assert.ok(!svg.includes('undefined'), `undefined found in SVG: ${svg.slice(0, 160)}`);
  }

  const xss = '<img src=x onerror="alert(1)">';
  assert.equal(escapeHtml(xss), '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;');
  assert.equal(sanitizeUrl('javascript:alert(1)'), '#');
  assert.equal(sanitizeUrl('data:text/html,<script>1</script>'), '#');
  assert.equal(sanitizeUrl('./loopchess.html'), './loopchess.html');

  const movesHtml = renderTopMovesHtml([{ uci: xss, san: xss, prob: 0.72 }], 'e2e4');
  assert.ok(!movesHtml.includes('<img'));
  assert.ok(movesHtml.includes('&lt;img'));

  const wdlHtml = renderWdlBarHtml(pos.loops[7].wdlWhite, pos.loops[7].mlhPlies);
  assert.ok(wdlHtml.includes('wdl-bar-track'));
  assert.ok(!wdlHtml.includes('NaN'));

  const norm = normalizeSquareHeatmap(pos.loops[7].squareDeltas);
  assert.equal(norm.normalized.length, 64);
  assert.equal(norm.topSquares.length, 3);
  assert.equal(heatColorForNormalized(0.9, 'off'), 'transparent');
  assert.ok(heatColorForNormalized(0.9, 'step').startsWith('rgba('));

  const revs = detectMoveReversals(pos.loops);
  assert.equal(revs.argmaxChanged, pos.argmaxChanged);

  // Clean Unicode math subscripts (zero raw _r / _{r-1} / _2 in SVG or JS UI strings)
  assert.ok(deltaSvg.includes('\u2016h\u1d63 \u2212 h\u1d63\u208b\u2081\u2016\u2082 Contraction'));
  assert.ok(!deltaSvg.includes('h_r'));
  assert.ok(!deltaSvg.includes('h_{r-1}'));
  assert.ok(!deltaSvg.includes('_2'));
  assert.ok(haltSvg.includes('class="halt-bar"'));
  assert.ok(haltSvg.includes('data-loop-r="8"'));
  assert.ok(!loopchessAppJs.includes("Proxy from ||h_r"));
});

test('extractDemoModelCatalog supports multi-model (50M + 50M-PLN + 1M) and legacy single-model v1.0 schemas', () => {
  // Real loopchess_demos.json (3-model Schema B + backward-compat top-level positions)
  const catAll = extractDemoModelCatalog(demosData);
  assert.equal(catAll.models.length, 3);
  assert.equal(catAll.defaultModelId, 'loop_50m');
  assert.deepEqual(
    catAll.models.map((m) => m.id),
    ['loop_50m', 'loop_50m_pln', 'loop_1m'],
  );
  assert.equal(catAll.models[0].positions.length, 6);
  assert.equal(catAll.models[1].positions.length, 6);
  assert.equal(catAll.models[2].positions.length, 6);
  assert.ok(catAll.models[0].shortBadge.includes('52L @ R=8'));
  assert.ok(catAll.models[1].shortBadge.includes('52L @ R=8'));
  assert.ok(catAll.models[2].shortBadge.includes('26L @ R=8'));

  // Legacy single-model v1.0 Schema A backward compatibility
  const catLegacy = extractDemoModelCatalog({
    schema_version: '1.0',
    model: demosData.model,
    positions: demosData.positions,
  });
  assert.equal(catLegacy.models.length, 1);
  assert.equal(catLegacy.defaultModelId, 'loop_50m');
  assert.equal(catLegacy.models[0].positions.length, 6);
  assert.ok(catLegacy.models[0].shortBadge.includes('52L @ R=8'));

  // Per-position model_id tagging inside Schema A
  const dualTagged = extractDemoModelCatalog({
    schema_version: '1.0',
    model: demosData.model,
    positions: [
      { ...demosData.positions[0], model_id: 'loop_50m' },
      { ...demosData.positions[1], model_id: 'loop_1m', model_name: 'LoopChess-1M' },
    ],
  });
  assert.equal(dualTagged.models.length, 2);
  assert.equal(dualTagged.models[1].id, 'loop_1m');
  assert.ok(dualTagged.models[1].shortBadge.includes('26L @ R=8'));
});

test('formatSquareAriaLabel and loopchess.html/css provide full ARIA, keyboard nav, onboarding, and cross-links', () => {
  assert.equal(
    formatSquareAriaLabel('b3', { color: 'w', type: 'q' }, { isSelected: true }),
    'b3, White Queen, selected',
  );
  assert.equal(
    formatSquareAriaLabel('b8', null, { isLegalTarget: true, heatNorm: 0.92 }),
    'b8, empty square, legal move target, high tactical focus',
  );
  assert.equal(
    formatSquareAriaLabel('e6', { color: 'b', type: 'q' }, { isLegalCapture: true }),
    'e6, Black Queen, legal capture',
  );

  // Zero external CDN script or stylesheet tags in loopchess.html
  assert.ok(!loopchessHtml.includes('cdn.jsdelivr.net'));
  assert.ok(!loopchessHtml.includes('unpkg.com'));
  assert.ok(!loopchessHtml.includes('fonts.googleapis.com'));
  assert.ok(!/<script[^>]+src=["']https?:\/\//i.test(loopchessHtml));
  assert.ok(!/<link[^>]+rel=["']stylesheet["'][^>]+href=["']https?:\/\//i.test(loopchessHtml));

  assert.equal((loopchessHtml.match(/<h1[\s>]/g) || []).length, 1);
  assert.ok(loopchessHtml.includes('./styles.css'));
  assert.ok(loopchessHtml.includes('./loopchess.css'));
  assert.ok(loopchessHtml.includes('./js/loopchess_app.js'));

  // Onboarding strip, upfront offline Play-vs cue, 1-click hosted 1M loader, folder picker, ARIA grid
  assert.ok(loopchessHtml.includes('class="onboarding-strip"'));
  assert.ok(loopchessHtml.includes('id="onboarding-watch-btn"'));
  assert.ok(loopchessHtml.includes('id="play-vs-offline-cue"'));
  assert.ok(loopchessHtml.includes('id="cue-load-hosted-btn"'));
  assert.ok(loopchessHtml.includes('Hosted LoopChess-1M (0.988 MiB) / Remote URL'));
  assert.ok(loopchessHtml.includes('Load Hosted / Remote URL'));
  assert.ok(loopchessHtml.includes('inputmode="url"'));
  assert.ok(!loopchessHtml.includes('Zero weights in git'));
  assert.ok(!loopchessHtml.includes('Hosted ChessFM v2 weights remain'));
  assert.ok(loopchessHtml.includes('id="local-folder-input"'));
  assert.ok(loopchessHtml.includes('role="grid"'));
  assert.ok(loopchessHtml.includes('52 effective layers'));

  // Every $('id') referenced in loopchess_app.js must exist in loopchess.html
  const idMatches = [...loopchessAppJs.matchAll(/\$\(['"]([a-z0-9-]+)['"]\)/g)].map((m) => m[1]);
  assert.ok(idMatches.length >= 25);
  for (const id of new Set(idMatches)) {
    assert.ok(
      loopchessHtml.includes(`id="${id}"`),
      `Missing DOM element id="${id}" referenced in loopchess_app.js`,
    );
  }

  // WCAG AA WDL draw bar & focus-visible styling present in loopchess.css
  assert.ok(loopchessCss.includes('background: #CFC7B8'));
  assert.ok(loopchessCss.includes(':focus-visible'));

  // Navigation & footer links across index.html, dashboard.html, AND legacy blog.html redirect
  assert.ok(indexHtml.includes('id="nav-loopchess-link"'));
  assert.ok(indexHtml.includes('href="./loopchess.html"'));
  assert.ok(dashboardHtml.includes('id="open-loopchess-link"'));
  assert.ok(dashboardHtml.includes('href="./loopchess.html"'));
  assert.ok(blogHtml.includes('/blog/chessfm/'));
});
