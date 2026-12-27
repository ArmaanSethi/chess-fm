/**
 * Split ONNX WebGPU / WASM Runner for LoopChess (Track A-Loop).
 *
 * Executes the 3- or 4-graph split ONNX contract produced by
 * `src/chessfm/engine/export_onnx.py`:
 *   - `prelude.onnx`:   board_planes [1, 64, 112] -> e [1, 64, d_model]
 *   - `core_step.onnx`: h_prev [1, 64, d_model] (+ e ONLY if listed in manifest) -> h_next
 *   - `coda.onnx`:      h_final [1, 64, d_model] -> (policy_logits [1, 1968], wdl_logits [1, 3], mlh [1, 1])
 *   - `halt_gate.onnx`: (optional) h_step [1, 64, d_model] -> halt_hazard [1, 1]
 *
 * Zero CDN `<script>` tags: `onnxruntime-web` is imported lazily ONLY when the user
 * triggers a live ONNX load. Configures `ort.env.wasm.numThreads = 1` for universal
 * GitHub Pages compatibility (no COOP/COEP headers required).
 */

import {
  NUM_PLANES,
  NUM_SQUARES,
  computeLoopDeltas,
  computeOuroHalting,
  computeProxyHalting,
  decodeMlhPlies,
  decodePolicyLogits,
  decodeWdl,
  encodeFenMode0,
} from './loopchess_codec.js';

export const DEFAULT_ORT_CDN_URL =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/ort.webgpu.min.mjs';
export const DEFAULT_ORT_WASM_PATHS =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.3/dist/';

export const MODEL_PRESETS = Object.freeze([
  {
    id: 'loopchess-1m-q8c4',
    modelId: 'loop_1m',
    label: 'LoopChess-1M Q8/Q4 (0.988 MiB · Hosted)',
    shortLabel: '1M Q8/Q4',
    params: '0.93M',
    sizeHint: '0.988 MiB',
    quant: 'q8_core_q4_coda',
    d_model: 128,
    n_prelude: 1,
    n_core: 3,
    n_coda: 1,
    effective_layers_at_r8: 26,
    recommended: true,
    publicHosted: true,
    availability: 'public_hosted',
    baseUrl: './models/loopchess-1m-q8c4',
    exportHint:
      'python -m chessfm.engine.export_onnx --checkpoint checkpoints/loop_1m/latest.safetensors --output-dir web/models/loopchess-1m-q8c4 --preset loop_1m --looped --loop-regime ouro_halt --quant q8_core_q4_coda --verify-ort',
    description:
      'Live public 0.988 MiB Inverse-Looped ONNX bundle (8-bit prelude+core, 4-bit HQQ coda, FP16 halt_gate; 2,067 SF-17.1 Elo, p=0.427 vs FP32). Ready for one-click WebGPU/WASM inference.',
  },
  {
    id: 'loopchess-1m-fp16',
    modelId: 'loop_1m',
    label: 'LoopChess-1M FP16 (< 2 MB)',
    shortLabel: '1M FP16',
    params: '0.93M',
    sizeHint: '< 2 MB',
    quant: 'fp16',
    d_model: 128,
    n_prelude: 1,
    n_core: 3,
    n_coda: 1,
    effective_layers_at_r8: 26,
    recommended: false,
    publicHosted: false,
    availability: 'private_until_launch',
    baseUrl: '',
    exportHint:
      'python -m chessfm.engine.export_onnx --checkpoint checkpoints/loop_1m/latest.safetensors --output-dir exports/loop_1m_onnx --preset loop_1m --looped --loop-regime ouro_halt --quant fp16 --verify-ort',
    description:
      'Compact 1+3\u00d7R+1 (26 eff. layers @ R=8), exact FP16 parity (KL < 1e-5), < 2 MB. Hosted weights remain private until launch: load locally or supply a public URL.',
  },
  {
    id: 'loopchess-1m-q4f16',
    modelId: 'loop_1m',
    label: 'LoopChess-1M Q4F16 (< 1 MB)',
    shortLabel: '1M Q4F16',
    params: '0.93M',
    sizeHint: '< 1 MB',
    quant: 'q4f16',
    d_model: 128,
    n_prelude: 1,
    n_core: 3,
    n_coda: 1,
    effective_layers_at_r8: 26,
    recommended: false,
    publicHosted: false,
    availability: 'private_until_launch',
    baseUrl: '',
    exportHint:
      'python -m chessfm.engine.export_onnx --checkpoint checkpoints/loop_1m/latest.safetensors --output-dir exports/loop_1m_q4f16 --preset loop_1m --looped --loop-regime ouro_halt --quant q4f16 --verify-ort',
    description:
      'Ultra-compact INT4 MatMulNBits WebGPU target under 1 MB (26 eff. layers @ R=8). Export locally or supply a public HF/CDN URL.',
  },
  {
    id: 'loopchess-50m-q4f16',
    modelId: 'loop_50m',
    label: 'LoopChess-50M Q4F16 (29 MB)',
    shortLabel: '50M Q4F16',
    params: '40.82M',
    sizeHint: '29.0 MB',
    quant: 'q4f16',
    d_model: 512,
    n_prelude: 2,
    n_core: 6,
    n_coda: 2,
    effective_layers_at_r8: 52,
    recommended: false,
    publicHosted: false,
    availability: 'private_until_launch',
    baseUrl: '',
    exportHint:
      'python -m chessfm.engine.export_onnx --checkpoint checkpoints/prod_loop_50m/loop_50m.safetensors --output-dir results/stage_d/prod_loop_50m_onnx --preset loop_50m --looped --loop-regime ouro_halt --quant q4f16 --verify-ort',
    description:
      'Phase 1 2291 zero-search BT Elo LoopChess-50M (2+6\u00d7R+2 = 52 eff. layers @ R=8), 29.01 MB split WebGPU ONNX. Load locally or supply a public URL.',
  },
]);

/**
 * Compute sequential effective layer depth `n_prelude + n_core * loops + n_coda`.
 * Matches `src/chessfm/chess_transformer/config.py:estimate_flops_per_pos`.
 *
 * @param {{ n_prelude?: number, n_core?: number, n_coda?: number } | null | undefined} topology
 * @param {number} [loops=8]
 * @returns {number | null}
 */
export function computeEffectiveLayers(topology, loops = 8) {
  if (!topology || typeof topology !== 'object') return null;
  const nPre = topology.n_prelude;
  const nCore = topology.n_core;
  const nCoda = topology.n_coda;
  const r = Math.floor(Number(loops));
  if (!Number.isInteger(nPre) || !Number.isInteger(nCore) || !Number.isInteger(nCoda) || r < 1) {
    return null;
  }
  return nPre + nCore * r + nCoda;
}

/**
 * Resolve loop topology `(n_prelude, n_core, n_coda)` from a manifest/model object,
 * falling back to matching `MODEL_PRESETS` when older manifests omit topology fields.
 *
 * @param {object | null | undefined} meta
 * @param {string | null} [presetId=null]
 * @returns {{ n_prelude: number, n_core: number, n_coda: number, effective_layers_at_r8: number } | null}
 */
export function resolveModelTopology(meta, presetId = null) {
  if (
    meta &&
    Number.isInteger(meta.n_prelude) &&
    Number.isInteger(meta.n_core) &&
    Number.isInteger(meta.n_coda)
  ) {
    return {
      n_prelude: meta.n_prelude,
      n_core: meta.n_core,
      n_coda: meta.n_coda,
      effective_layers_at_r8: meta.n_prelude + meta.n_core * 8 + meta.n_coda,
    };
  }

  const lookupKeys = [
    presetId,
    meta?.preset,
    meta?.model_id,
    meta?.modelId,
  ]
    .filter((v) => typeof v === 'string' && v.trim())
    .map((v) => v.trim().toLowerCase());

  let match = null;
  for (const key of lookupKeys) {
    match = MODEL_PRESETS.find(
      (p) => p.id.toLowerCase() === key || p.modelId.toLowerCase() === key,
    );
    if (match) break;
  }
  if (!match && Number.isInteger(meta?.d_model)) {
    match = MODEL_PRESETS.find((p) => p.d_model === meta.d_model) || null;
  }
  if (!match) return null;

  return {
    n_prelude: match.n_prelude,
    n_core: match.n_core,
    n_coda: match.n_coda,
    effective_layers_at_r8: match.effective_layers_at_r8,
  };
}

/**
 * Build a crisp, actionable fallback message for remote ONNX HTTP failures (401/403/404).
 * Guides visitors straight to Local `.onnx` Bundle or Offline Real-Weight Demos.
 *
 * @param {number} status
 * @param {string} [filename='webgpu_manifest.json']
 * @returns {string}
 */
export function formatRemoteLoadError(status, filename = 'webgpu_manifest.json') {
  const code = Number(status);
  if (code === 401 || code === 403) {
    return (
      `Remote ONNX bundle is private or requires authentication (HTTP ${code} for ${filename}). ` +
      'Use "Load Local .onnx Bundle" to run exported weights from disk, or explore the verified Offline Real-Weight Demos.'
    );
  }
  if (code === 404) {
    return (
      `Remote ONNX bundle not found at this URL (HTTP 404 for ${filename}). ` +
      'Hosted Hugging Face weights remain private until launch: use "Load Local .onnx Bundle" or explore the built-in Offline Real-Weight Demos.'
    );
  }
  return (
    `Failed to fetch ${filename} (HTTP ${status}). ` +
    'Verify the public URL and CORS headers, or switch to "Load Local .onnx Bundle" / Offline Real-Weight Demos.'
  );
}

/**
 * Validate a model bundle base URL (allows http/https and safe relative paths).
 * Rejects javascript:, data:, vbscript:, protocol-relative //, and control characters.
 *
 * @param {string} rawUrl
 * @returns {string} Normalized URL without trailing slash, or empty string if unsafe.
 */
export function sanitizeRunnerUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return '';
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\u0000-\u001F\u007F]/.test(trimmed)) return '';
  if (trimmed.startsWith('//')) return '';
  if (trimmed.startsWith('./') || trimmed.startsWith('../') || trimmed.startsWith('/')) {
    return trimmed.replace(/\/+$/, '');
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return '';
    return parsed.href.replace(/\/+$/, '');
  } catch {
    return '';
  }
}

// ---------------------------------------------------------------------------
// IndexedDB cache helpers (browser-only, safe no-op in Node)
// ---------------------------------------------------------------------------

const IDB_NAME = 'LoopChessModels';
const IDB_STORE = 'bundles';

function openLoopDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      resolve(null);
      return;
    }
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function readCachedBuffer(key) {
  try {
    const db = await openLoopDb();
    if (!db) return null;
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = async () => {
        const val = req.result;
        if (!val) return resolve(null);
        if (val instanceof ArrayBuffer) return resolve(val);
        if (ArrayBuffer.isView(val)) {
          return resolve(val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength));
        }
        if (typeof Blob !== 'undefined' && val instanceof Blob) {
          return resolve(await val.arrayBuffer());
        }
        return resolve(null);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

async function writeCachedBuffer(key, buffer) {
  try {
    const db = await openLoopDb();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(buffer, key);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch {
    // Ignore quota/private-browsing errors; model remains usable in-memory.
  }
}

export async function clearLoopChessCache() {
  try {
    const db = await openLoopDb();
    if (!db) return false;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    return true;
  } catch {
    return false;
  }
}

function toUint8Array(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  throw new Error('Expected ArrayBuffer or TypedArray for ONNX model buffer');
}

function getBasename(name) {
  return String(name || '')
    .replace(/\\/g, '/')
    .split('/')
    .pop();
}

/**
 * Validate that a manifest `file` entry is a plain basename (no path traversal,
 * directory separators, query/fragment, control chars, or URL schemes).
 *
 * @param {unknown} file
 * @returns {boolean}
 */
export function isSafeManifestFilename(file) {
  if (typeof file !== 'string') return false;
  if (!file || file !== file.trim()) return false;
  if (/[\u0000-\u001F\u007F]/.test(file)) return false;
  if (file === '.' || file === '..' || file.includes('..')) return false;
  if (file.includes('/') || file.includes('\\') || file.includes(':')) return false;
  if (file.includes('?') || file.includes('#')) return false;
  return getBasename(file) === file;
}

function firstKey(obj, fallback) {
  if (obj && typeof obj === 'object') {
    const keys = Object.keys(obj);
    if (keys.length > 0) return keys[0];
  }
  return fallback;
}

/**
 * Inspect whether the split `core_step.onnx` graph expects input `e` in addition to `h_prev`.
 * For `ouro_halt`, PyTorch ONNX export prunes unused `e`, so passing `e` causes an ORT error.
 *
 * @param {object} manifest
 * @param {object | null} [coreSession]
 * @returns {{ hInputName: string, eInputName: string | null, outName: string, acceptsE: boolean }}
 */
export function resolveCoreStepSignature(manifest, coreSession = null) {
  const coreMeta = manifest?.graphs?.core_step || {};
  const manifestInputs = Object.keys(coreMeta.inputs || {});
  const sessionInputs = Array.isArray(coreSession?.inputNames) ? coreSession.inputNames : null;
  const activeInputs =
    sessionInputs && sessionInputs.length > 0 ? sessionInputs : manifestInputs;

  const hInputName = activeInputs.includes('h_prev')
    ? 'h_prev'
    : activeInputs[0] || 'h_prev';
  const eInputName = activeInputs.includes('e')
    ? 'e'
    : activeInputs.length >= 2
      ? activeInputs.find((k) => k !== hInputName) || null
      : null;

  const manifestOutputs = Object.keys(coreMeta.outputs || {});
  const sessionOutputs = Array.isArray(coreSession?.outputNames) ? coreSession.outputNames : null;
  const outName =
    (sessionOutputs && sessionOutputs[0]) || manifestOutputs[0] || 'h_next';

  return {
    hInputName,
    eInputName,
    outName,
    acceptsE: eInputName !== null,
  };
}

/**
 * Detect move reversals and final commitment loop from per-loop trajectories.
 * @param {Array<{ r: number, topMoves: Array<{ uci: string }> }>} loops
 * @returns {{ reversals: Array<{ fromLoop: number, toLoop: number, fromUci: string, toUci: string }>, firstCommitLoop: number, argmaxChanged: boolean }}
 */
export function summarizeReversals(loops) {
  if (!Array.isArray(loops) || loops.length === 0) {
    return { reversals: [], firstCommitLoop: 1, argmaxChanged: false };
  }
  const reversals = [];
  for (let i = 1; i < loops.length; i += 1) {
    const prevUci = loops[i - 1]?.topMoves?.[0]?.uci || null;
    const currUci = loops[i]?.topMoves?.[0]?.uci || null;
    if (prevUci && currUci && prevUci !== currUci) {
      reversals.push({
        fromLoop: loops[i - 1].r,
        toLoop: loops[i].r,
        fromUci: prevUci,
        toUci: currUci,
      });
    }
  }

  const finalUci = loops[loops.length - 1]?.topMoves?.[0]?.uci || null;
  let firstCommitLoop = loops[loops.length - 1]?.r || 1;
  if (finalUci) {
    for (let i = loops.length - 1; i >= 0; i -= 1) {
      if (loops[i]?.topMoves?.[0]?.uci === finalUci) {
        firstCommitLoop = loops[i].r;
      } else {
        break;
      }
    }
  }

  return {
    reversals,
    firstCommitLoop,
    argmaxChanged: reversals.length > 0,
  };
}

/**
 * Client-side split ONNX runner for LoopChess models (WebGPU preferred, WASM fallback).
 */
export class LoopChessRunner {
  /**
   * @param {{
   *   ortCdnUrl?: string,
   *   ortWasmPaths?: string,
   *   ortLoader?: () => Promise<any>,
   *   fetchImpl?: typeof fetch,
   *   useCache?: boolean,
   *   preferredProviders?: string[]
   * }} [options]
   */
  constructor(options = {}) {
    this.ortCdnUrl = options.ortCdnUrl || DEFAULT_ORT_CDN_URL;
    this.ortWasmPaths = options.ortWasmPaths || DEFAULT_ORT_WASM_PATHS;
    this.ortLoader = options.ortLoader || null;
    this.fetchImpl = options.fetchImpl || (typeof fetch === 'function' ? fetch.bind(globalThis) : null);
    this.useCache = options.useCache !== false;
    this.preferredProviders = Array.isArray(options.preferredProviders)
      ? [...options.preferredProviders]
      : ['webgpu', 'wasm'];

    this.status = 'idle'; // 'idle' | 'loading' | 'ready' | 'error'
    this.error = null;
    this.sourceLabel = null;
    this.executionProvider = null;
    this.ort = null;
    this.manifest = null;
    this.sessions = {
      prelude: null,
      core_step: null,
      coda: null,
      halt_gate: null,
    };
    this.coreSignature = null;
  }

  get isReady() {
    return (
      this.status === 'ready' &&
      Boolean(this.sessions.prelude && this.sessions.core_step && this.sessions.coda)
    );
  }

  get hasHaltGate() {
    return Boolean(this.sessions.halt_gate);
  }

  /**
   * Lazily load `onnxruntime-web` and enforce `numThreads = 1` for GitHub Pages.
   */
  async _loadOrt() {
    if (this.ort) return this.ort;
    let ort;
    if (this.ortLoader) {
      ort = await this.ortLoader();
    } else {
      ort = await import(/* @vite-ignore */ this.ortCdnUrl);
    }
    if (!ort || !ort.InferenceSession || !ort.Tensor) {
      throw new Error('Loaded ONNX Runtime module is missing InferenceSession or Tensor');
    }
    if (!ort.env) ort.env = {};
    if (!ort.env.wasm) ort.env.wasm = {};
    ort.env.wasm.numThreads = 1; // Mandatory for GitHub Pages (no COOP/COEP headers)
    if (!this.ortLoader && this.ortWasmPaths) {
      ort.env.wasm.wasmPaths = this.ortWasmPaths;
    }
    this.ort = ort;
    return ort;
  }

  /**
   * Dispose any loaded ONNX Runtime sessions cleanly.
   */
  async dispose() {
    const keys = ['prelude', 'core_step', 'coda', 'halt_gate'];
    for (const k of keys) {
      const sess = this.sessions[k];
      if (sess && typeof sess.release === 'function') {
        try {
          await sess.release();
        } catch {
          // Ignore disposal errors
        }
      }
      this.sessions[k] = null;
    }
    this.manifest = null;
    this.coreSignature = null;
    this.executionProvider = null;
    this.status = 'idle';
  }

  /**
   * Create an ORT session trying preferred execution providers (WebGPU -> WASM fallback).
   * @param {Uint8Array} bytes
   */
  async _createSession(bytes) {
    const ort = await this._loadOrt();
    const wantsWebGpu =
      this.preferredProviders.includes('webgpu') &&
      (this.ortLoader !== null || (typeof navigator !== 'undefined' && Boolean(navigator.gpu)));

    const attempts = wantsWebGpu
      ? [
          { providers: [...this.preferredProviders], label: 'webgpu' },
          { providers: ['wasm'], label: 'wasm' },
        ]
      : [{ providers: ['wasm'], label: 'wasm' }];

    let lastErr = null;
    for (const attempt of attempts) {
      try {
        const session = await ort.InferenceSession.create(bytes, {
          executionProviders: attempt.providers,
          graphOptimizationLevel: 'all',
        });
        if (!this.executionProvider) {
          this.executionProvider = attempt.label;
        }
        return session;
      } catch (err) {
        lastErr = err;
      }
    }
    throw lastErr || new Error('Failed to create ONNX Runtime session');
  }

  /**
   * Initialize split sessions from a parsed manifest and map of filename -> ArrayBuffer/Uint8Array.
   *
   * @param {object} manifest
   * @param {Record<string, ArrayBuffer | Uint8Array>} buffersByFilename
   * @param {{ sourceLabel?: string, onProgress?: (info: object) => void }} [options]
   */
  async _initFromBuffers(manifest, buffersByFilename, options = {}) {
    const onProgress = options.onProgress || (() => {});
    if (!manifest || typeof manifest !== 'object' || !manifest.graphs) {
      throw new Error('Invalid webgpu_manifest.json: missing "graphs" section');
    }

    const requiredGraphs = ['prelude', 'core_step', 'coda'];
    for (const key of requiredGraphs) {
      const file = manifest.graphs[key]?.file;
      if (!file) {
        throw new Error(`Manifest missing required graph "${key}"`);
      }
      if (!buffersByFilename[file]) {
        throw new Error(`Missing required ONNX file "${file}" for graph "${key}"`);
      }
    }

    await this.dispose();
    this.status = 'loading';
    this.error = null;
    this.executionProvider = null;

    onProgress({ phase: 'runtime', pct: 78 });
    await this._loadOrt();

    onProgress({ phase: 'session', file: manifest.graphs.prelude.file, pct: 82 });
    const prelude = await this._createSession(
      toUint8Array(buffersByFilename[manifest.graphs.prelude.file]),
    );

    onProgress({ phase: 'session', file: manifest.graphs.core_step.file, pct: 88 });
    const coreStep = await this._createSession(
      toUint8Array(buffersByFilename[manifest.graphs.core_step.file]),
    );

    onProgress({ phase: 'session', file: manifest.graphs.coda.file, pct: 94 });
    const coda = await this._createSession(
      toUint8Array(buffersByFilename[manifest.graphs.coda.file]),
    );

    let haltGate = null;
    const haltFile = manifest.graphs.halt_gate?.file;
    if (haltFile && buffersByFilename[haltFile]) {
      onProgress({ phase: 'session', file: haltFile, pct: 97 });
      haltGate = await this._createSession(toUint8Array(buffersByFilename[haltFile]));
    }

    this.manifest = manifest;
    this.sessions = {
      prelude,
      core_step: coreStep,
      coda,
      halt_gate: haltGate,
    };
    this.coreSignature = resolveCoreStepSignature(manifest, coreStep);
    this.sourceLabel = options.sourceLabel || 'Local ONNX Bundle';
    this.status = 'ready';
    onProgress({ phase: 'ready', pct: 100 });
    return this.getInfo();
  }

  /**
   * Load a split ONNX bundle from an HTTP/HTTPS or relative base URL (with IndexedDB caching).
   *
   * @param {string} baseUrl
   * @param {{ onProgress?: (info: object) => void, label?: string }} [options]
   */
  async loadFromUrl(baseUrl, options = {}) {
    const safeBase = sanitizeRunnerUrl(baseUrl);
    if (!safeBase) {
      const msg = `Invalid or unsafe model bundle URL: ${String(baseUrl)}`;
      this.status = 'error';
      this.error = msg;
      throw new Error(msg);
    }
    if (!this.fetchImpl) {
      throw new Error('fetch is unavailable in this environment');
    }

    const onProgress = options.onProgress || (() => {});
    this.status = 'loading';
    this.error = null;

    try {
      onProgress({ phase: 'manifest', file: 'webgpu_manifest.json', pct: 4 });
      const manifestResp = await this.fetchImpl(`${safeBase}/webgpu_manifest.json`);
      if (!manifestResp.ok) {
        const err = new Error(formatRemoteLoadError(manifestResp.status, 'webgpu_manifest.json'));
        err.httpStatus = manifestResp.status;
        throw err;
      }
      const manifest = await manifestResp.json();

      const graphKeys = ['prelude', 'core_step', 'coda'];
      if (manifest?.graphs?.halt_gate?.file) {
        graphKeys.push('halt_gate');
      }

      const buffers = {};
      for (let i = 0; i < graphKeys.length; i += 1) {
        const key = graphKeys[i];
        const file = manifest.graphs[key]?.file;
        if (!file) continue;
        if (!isSafeManifestFilename(file)) {
          throw new Error(`Unsafe manifest filename for graph "${key}": ${String(file)}`);
        }
        const fileUrl = `${safeBase}/${file}`;
        const cacheKey = `${safeBase}/${file}`;
        const pctStart = Math.round(8 + (i / graphKeys.length) * 66);
        const pctSpan = Math.round(66 / graphKeys.length);

        let buf = this.useCache ? await readCachedBuffer(cacheKey) : null;
        if (buf) {
          onProgress({ phase: 'cache', file, pct: pctStart + pctSpan });
        } else {
          onProgress({ phase: 'download', file, pct: pctStart });
          const resp = await this.fetchImpl(fileUrl);
          if (!resp.ok) {
            if (key === 'halt_gate') continue; // Optional graph
            const err = new Error(formatRemoteLoadError(resp.status, file));
            err.httpStatus = resp.status;
            throw err;
          }
          const total = Number.parseInt(resp.headers?.get?.('content-length') || '0', 10);
          if (resp.body && typeof resp.body.getReader === 'function' && total > 0) {
            const reader = resp.body.getReader();
            const chunks = [];
            let loaded = 0;
            while (true) {
              const { done, value } = await reader.read();
              if (done) break;
              chunks.push(value);
              loaded += value.byteLength;
              const frac = Math.min(1, loaded / total);
              onProgress({
                phase: 'download',
                file,
                loaded,
                total,
                pct: Math.round(pctStart + frac * pctSpan),
              });
            }
            const combined = new Uint8Array(loaded);
            let offset = 0;
            for (const c of chunks) {
              combined.set(c, offset);
              offset += c.byteLength;
            }
            buf = combined.buffer;
          } else {
            buf = await resp.arrayBuffer();
          }
          if (this.useCache) {
            await writeCachedBuffer(cacheKey, buf);
          }
        }
        buffers[file] = buf;
      }

      return await this._initFromBuffers(manifest, buffers, {
        sourceLabel: options.label || safeBase,
        onProgress,
      });
    } catch (err) {
      this.status = 'error';
      this.error = err instanceof Error ? err.message : String(err);
      throw err;
    }
  }

  /**
   * Load a split ONNX bundle directly from local files (`FileList`, `File[]`, or
   * filename -> `ArrayBuffer`/`Uint8Array`/`string` map). Zero network required!
   *
   * @param {FileList | Array<File> | Record<string, ArrayBuffer | Uint8Array | string>} filesInput
   * @param {{ onProgress?: (info: object) => void, label?: string }} [options]
   */
  async loadFromFiles(filesInput, options = {}) {
    const onProgress = options.onProgress || (() => {});
    this.status = 'loading';
    this.error = null;

    try {
      const byName = {};
      if (filesInput && typeof filesInput[Symbol.iterator] === 'function') {
        for (const f of filesInput) {
          if (!f || !f.name) continue;
          const base = getBasename(f.name);
          if (base.endsWith('.json')) {
            byName[base] = await f.text();
          } else {
            byName[base] = await f.arrayBuffer();
          }
        }
      } else if (filesInput && typeof filesInput === 'object') {
        for (const [k, v] of Object.entries(filesInput)) {
          byName[getBasename(k)] = v;
        }
      } else {
        throw new Error('No local bundle files provided');
      }

      onProgress({ phase: 'manifest', file: 'webgpu_manifest.json', pct: 20 });
      const rawManifest = byName['webgpu_manifest.json'];
      if (!rawManifest) {
        throw new Error(
          'Local bundle must include webgpu_manifest.json alongside prelude.onnx, core_step.onnx, and coda.onnx',
        );
      }

      let manifest;
      if (typeof rawManifest === 'string') {
        manifest = JSON.parse(rawManifest);
      } else if (rawManifest instanceof ArrayBuffer || ArrayBuffer.isView(rawManifest)) {
        const text = new TextDecoder('utf-8').decode(toUint8Array(rawManifest));
        manifest = JSON.parse(text);
      } else if (typeof rawManifest === 'object') {
        manifest = rawManifest;
      } else {
        throw new Error('Unsupported webgpu_manifest.json format');
      }

      const buffers = {};
      for (const [name, val] of Object.entries(byName)) {
        if (name === 'webgpu_manifest.json') continue;
        if (val instanceof ArrayBuffer || ArrayBuffer.isView(val)) {
          buffers[name] = val;
        }
      }

      return await this._initFromBuffers(manifest, buffers, {
        sourceLabel: options.label || `Local Bundle (${manifest.quant_applied || manifest.quant || 'onnx'})`,
        onProgress,
      });
    } catch (err) {
      this.status = 'error';
      this.error = err instanceof Error ? err.message : String(err);
      throw err;
    }
  }

  /**
   * Return metadata summary of the loaded bundle.
   */
  getInfo() {
    const topo = resolveModelTopology(this.manifest);
    return {
      status: this.status,
      sourceLabel: this.sourceLabel,
      executionProvider: this.executionProvider,
      quant: this.manifest?.quant_applied || this.manifest?.quant || null,
      dModel: this.manifest?.d_model || null,
      n_prelude: topo?.n_prelude ?? null,
      n_core: topo?.n_core ?? null,
      n_coda: topo?.n_coda ?? null,
      effectiveLayersAtR8: topo?.effective_layers_at_r8 ?? null,
      maxLoops: this.manifest?.max_loops || 64,
      actualSizeMb: this.manifest?.actual_size_mb || null,
      coreAcceptsE: this.coreSignature?.acceptsE ?? false,
      hasHaltGate: this.hasHaltGate,
      haltingSource: this.hasHaltGate ? 'ouro_halt_gate' : 'convergence_proxy',
    };
  }

  /**
   * Execute a full `R`-loop latent reasoning trajectory on `fen`.
   *
   * @param {string} fen Full FEN string.
   * @param {readonly string[]} legalMovesUci Board-coordinate legal UCI moves.
   * @param {{ maxLoops?: number, topK?: number }} [options]
   */
  async runTrajectory(fen, legalMovesUci, options = {}) {
    if (!this.isReady || !this.ort || !this.manifest) {
      throw new Error('LoopChessRunner is not loaded. Call loadFromUrl() or loadFromFiles() first.');
    }

    const maxAllowed = Number(this.manifest.max_loops) || 64;
    const requestedLoops = Math.floor(Number(options.maxLoops) || 8);
    const numLoops = Math.min(Math.max(requestedLoops, 1), maxAllowed);
    const topK = Math.max(1, Math.floor(Number(options.topK) || 5));

    const parts = fen.trim().split(/\s+/);
    const isBlack = parts[1] === 'b';
    const dModel = Number(this.manifest.d_model) || 512;
    const inputChannels = Number(this.manifest.input_channels) || NUM_PLANES;

    const tStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const boardPlanes = encodeFenMode0(fen, true);
    const preludeInName = firstKey(this.manifest.graphs.prelude?.inputs, 'board_planes');
    const preludeOutName = firstKey(this.manifest.graphs.prelude?.outputs, 'e');

    const planesTensor = new this.ort.Tensor('float32', boardPlanes, [1, NUM_SQUARES, inputChannels]);
    let eTensor = null;
    let currentTensor = null;
    const states = [];
    const rawStepResults = [];
    const rawHazards = [];

    const disposeAll = (resMap, skipTensor = null) => {
      if (!resMap || typeof resMap !== 'object') return;
      for (const tensor of Object.values(resMap)) {
        if (tensor && tensor !== skipTensor) {
          tensor.dispose?.();
        }
      }
    };

    try {
      const preludeRes = await this.sessions.prelude.run({ [preludeInName]: planesTensor });
      eTensor = preludeRes[preludeOutName] || Object.values(preludeRes)[0];
      disposeAll(preludeRes, eTensor);
      const eData = Float32Array.from(eTensor.data);

      const codaInName = firstKey(this.manifest.graphs.coda?.inputs, 'h_final');
      const haltInName = firstKey(this.manifest.graphs.halt_gate?.inputs, 'h_step');
      const haltOutName = firstKey(this.manifest.graphs.halt_gate?.outputs, 'halt_hazard');

      states.push(eData);
      currentTensor = eTensor;

      for (let r = 1; r <= numLoops; r += 1) {
        const tLoop = typeof performance !== 'undefined' ? performance.now() : Date.now();

        // Manifest-driven core_step feeds: NEVER feed pruned `e` for ouro_halt!
        const prevTensor = currentTensor;
        const coreFeeds = { [this.coreSignature.hInputName]: prevTensor };
        if (this.coreSignature.acceptsE && this.coreSignature.eInputName) {
          coreFeeds[this.coreSignature.eInputName] = eTensor;
        }

        const coreRes = await this.sessions.core_step.run(coreFeeds);
        const nextTensor = coreRes[this.coreSignature.outName] || Object.values(coreRes)[0];
        disposeAll(coreRes, nextTensor);
        const nextData = Float32Array.from(nextTensor.data);
        states.push(nextData);
        currentTensor = nextTensor;
        if (prevTensor && prevTensor !== eTensor && prevTensor !== nextTensor) {
          prevTensor.dispose?.();
        }

        const codaRes = await this.sessions.coda.run({ [codaInName]: nextTensor });
        try {
          const policyTensor = codaRes.policy_logits || Object.values(codaRes)[0];
          const wdlTensor = codaRes.wdl_logits || Object.values(codaRes)[1];
          const mlhTensor = codaRes.mlh || Object.values(codaRes)[2];

          const policy = decodePolicyLogits(policyTensor.data, legalMovesUci, isBlack, topK);
          const wdl = decodeWdl(wdlTensor.data, isBlack);
          const mlhPlies = mlhTensor ? decodeMlhPlies(mlhTensor.data) : 0;

          if (this.sessions.halt_gate) {
            const haltRes = await this.sessions.halt_gate.run({ [haltInName]: nextTensor });
            try {
              const hazardTensor = haltRes[haltOutName] || Object.values(haltRes)[0];
              const hazardVal = Number(hazardTensor.data[0]);
              rawHazards.push(Number.isFinite(hazardVal) ? Math.min(Math.max(hazardVal, 0), 1) : 0);
            } finally {
              disposeAll(haltRes);
            }
          }

          const loopEnd = typeof performance !== 'undefined' ? performance.now() : Date.now();
          rawStepResults.push({
            r,
            topMoves: policy.topMoves,
            policyEntropy: policy.entropy,
            wdlStm: wdl.stm,
            wdlWhite: wdl.white,
            mlhPlies,
            latencyMs: Math.max(0, loopEnd - tLoop),
          });
        } finally {
          disposeAll(codaRes);
        }
      }
    } finally {
      if (currentTensor && currentTensor !== eTensor) {
        currentTensor.dispose?.();
      }
      eTensor?.dispose?.();
      planesTensor.dispose?.();
    }

    const deltas = computeLoopDeltas(states, isBlack, dModel);
    const hasExactHalt = Boolean(this.sessions.halt_gate && rawHazards.length === numLoops);
    const halting = hasExactHalt
      ? { hazards: rawHazards, ...computeOuroHalting(rawHazards) }
      : computeProxyHalting(deltas.relativeDeltas);

    const loops = rawStepResults.map((step, idx) => ({
      r: step.r,
      topMoves: step.topMoves,
      policyEntropy: step.policyEntropy,
      wdlStm: step.wdlStm,
      wdlWhite: step.wdlWhite,
      mlhPlies: step.mlhPlies,
      haltHazard: halting.hazards[idx],
      haltProb: halting.haltProbs[idx],
      survivalProb: halting.survivalProbs[idx],
      globalDelta: deltas.globalDeltas[idx],
      relativeDelta: deltas.relativeDeltas[idx],
      squareDeltas: Array.from(deltas.squareDeltas[idx]),
      cumSquareDeltas: Array.from(deltas.cumSquareDeltas[idx]),
      latencyMs: step.latencyMs,
    }));

    const reversalSummary = summarizeReversals(loops);
    const totalLatencyMs = Math.max(
      0,
      (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tStart,
    );

    return {
      fen,
      sideToMove: isBlack ? 'b' : 'w',
      numLoops,
      haltingSource: hasExactHalt ? 'ouro_halt_gate' : 'convergence_proxy',
      expectedDepth: halting.expectedDepth,
      executionProvider: this.executionProvider,
      sourceLabel: this.sourceLabel,
      totalLatencyMs,
      ...reversalSummary,
      loops,
    };
  }
}
