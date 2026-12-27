/**
 * ChessFM v2: LoopChess WebGPU Lab UI Controller & Pure Renderers.
 *
 * Pure formatting, SVG chart builders, heatmap mapping, and validation helpers
 * are exported for headless Node 22 testing; browser DOM wiring is strictly
 * guarded behind `if (typeof document !== 'undefined')`.
 */

import { Chess } from '../vendor/chess.mjs';
import { squareIdxToName } from './loopchess_codec.js';
import {
  LoopChessRunner,
  MODEL_PRESETS,
  clearLoopChessCache,
  computeEffectiveLayers,
  resolveModelTopology,
  sanitizeRunnerUrl,
  summarizeReversals,
} from './loopchess_runner.js';

const PIECE_NAMES = Object.freeze({
  p: 'Pawn',
  n: 'Knight',
  b: 'Bishop',
  r: 'Rook',
  q: 'Queen',
  k: 'King',
});

const UNICODE_PIECES = Object.freeze({
  wp: '\u2659',
  wn: '\u2658',
  wb: '\u2657',
  wr: '\u2656',
  wq: '\u2655',
  wk: '\u2654',
  bp: '\u265F',
  bn: '\u265E',
  bb: '\u265D',
  br: '\u265C',
  bq: '\u265B',
  bk: '\u265A',
});

// ---------------------------------------------------------------------------
// Security Helpers (XSS escaping + URL protocol validation)
// ---------------------------------------------------------------------------

/**
 * Escape untrusted text before inserting into HTML/SVG templates.
 * @param {unknown} str
 * @returns {string}
 */
export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/**
 * Strict URL sanitizer allowing only http(s), safe relative paths, and hash anchors.
 * Returns `'#'` for any disallowed scheme (`javascript:`, `data:`, `vbscript:`, `//`, control chars).
 * @param {unknown} rawUrl
 * @returns {string}
 */
export function sanitizeUrl(rawUrl) {
  if (typeof rawUrl !== 'string') return '#';
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\u0000-\u001F\u007F]/.test(trimmed)) return '#';
  if (trimmed.startsWith('//')) return '#';
  if (trimmed.startsWith('#') || trimmed.startsWith('./') || trimmed.startsWith('../')) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.href;
    }
    return '#';
  } catch {
    return '#';
  }
}

// ---------------------------------------------------------------------------
// Pure Heatmap, Reversal, WDL, Policy & Inline SVG Builders (Node-testable)
// ---------------------------------------------------------------------------

/**
 * Normalize a 64-square delta array into `[0, 1]` and extract top-3 hottest squares.
 * @param {ArrayLike<number>} values64
 */
export function normalizeSquareHeatmap(values64) {
  const arr = new Array(64).fill(0);
  if (!values64 || values64.length < 64) {
    return { normalized: arr, min: 0, max: 0, topSquares: [] };
  }

  let min = Infinity;
  let max = -Infinity;
  for (let sq = 0; sq < 64; sq += 1) {
    const v = Number(values64[sq]);
    const safe = Number.isFinite(v) && v > 0 ? v : 0;
    arr[sq] = safe;
    if (safe < min) min = safe;
    if (safe > max) max = safe;
  }

  const span = max - min;
  const normalized = arr.map((v) => {
    if (max <= 0) return 0;
    if (span <= 1e-12) return v > 0 ? 1 : 0;
    return Math.min(Math.max((v - min) / span, 0), 1);
  });

  const ranked = arr
    .map((value, sq) => ({ sq, name: squareIdxToName(sq), value, norm: normalized[sq] }))
    .sort((a, b) => b.value - a.value || a.sq - b.sq);

  return {
    normalized,
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 0,
    topSquares: ranked.slice(0, 3),
  };
}

/**
 * Map a normalized `[0, 1]` intensity value to a legible RGBA heatmap overlay color.
 * Keeps chess pieces crisp while clearly highlighting contested/PV squares.
 *
 * @param {number} norm
 * @param {'step' | 'cumulative' | 'off'} [mode='step']
 * @returns {string}
 */
export function heatColorForNormalized(norm, mode = 'step') {
  if (mode === 'off') return 'transparent';
  const t = Number.isFinite(norm) ? Math.min(Math.max(norm, 0), 1) : 0;
  if (t < 0.08) return 'transparent';

  // Smooth blue -> amber -> crimson thermal ramp
  let r;
  let g;
  let b;
  if (t < 0.5) {
    const u = t / 0.5;
    r = Math.round(31 + (210 - 31) * u);
    g = Math.round(111 + (153 - 111) * u);
    b = Math.round(235 + (34 - 235) * u);
  } else {
    const u = (t - 0.5) / 0.5;
    r = Math.round(210 + (248 - 210) * u);
    g = Math.round(153 + (81 - 153) * u);
    b = Math.round(34 + (73 - 34) * u);
  }
  const alpha = (0.14 + 0.56 * Math.pow(t, 1.15)).toFixed(3);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/**
 * Re-export move reversal detection for UI and tests.
 */
export function detectMoveReversals(loops) {
  return summarizeReversals(loops);
}

/**
 * Format a descriptive WCAG/ARIA label for an interactive 8x8 board square.
 *
 * @param {string} sq Algebraic square name (e.g. 'b3').
 * @param {{ color: 'w' | 'b', type: string } | null | undefined} piece
 * @param {{ isSelected?: boolean, isLegalTarget?: boolean, isLegalCapture?: boolean, heatNorm?: number }} [opts]
 * @returns {string}
 */
export function formatSquareAriaLabel(sq, piece, opts = {}) {
  const parts = [String(sq || '')];
  if (piece && piece.color && piece.type) {
    const side = piece.color === 'w' ? 'White' : 'Black';
    const name = PIECE_NAMES[piece.type] || piece.type;
    parts.push(`${side} ${name}`);
  } else {
    parts.push('empty square');
  }
  if (opts.isSelected) parts.push('selected');
  if (opts.isLegalCapture) {
    parts.push('legal capture');
  } else if (opts.isLegalTarget) {
    parts.push('legal move target');
  }
  if (Number.isFinite(opts.heatNorm) && opts.heatNorm >= 0.85) {
    parts.push('high tactical focus');
  }
  return parts.join(', ');
}

/**
 * Normalize single-model or dual-model `loopchess_demos.json` payloads into a
 * uniform model catalog so the UI seamlessly supports both `LoopChess-50M` and
 * future `LoopChess-1M` trajectories (either via top-level `models` map or
 * per-position `model_id` tags).
 *
 * @param {object | null | undefined} demosData
 * @returns {{ models: Array<{ id: string, name: string, shortBadge: string, modelMeta: object, positions: Array<object> }>, defaultModelId: string | null }}
 */
export function extractDemoModelCatalog(demosData) {
  if (!demosData || typeof demosData !== 'object') {
    return { models: [], defaultModelId: null };
  }

  const models = [];

  // Schema B (future multi-model map): { models: { loop_50m: { model, positions }, loop_1m: { model, positions } } }
  if (demosData.models && typeof demosData.models === 'object' && !Array.isArray(demosData.models)) {
    for (const [key, entry] of Object.entries(demosData.models)) {
      if (!entry || !Array.isArray(entry.positions) || entry.positions.length === 0) continue;
      const meta = entry.model || { preset: key, name: key };
      const topo = resolveModelTopology(meta, key);
      const effAtR8 = topo?.effective_layers_at_r8;
      const name = meta.name || key;
      const shortBadge = effAtR8 ? `${name} \u00b7 ${effAtR8}L @ R=8` : name;
      models.push({
        id: key,
        name,
        shortBadge,
        modelMeta: { ...meta, ...(topo || {}) },
        positions: entry.positions,
      });
    }
  }

  // Schema A (current v1.0): { model: {...}, positions: [...] } with optional per-position model_id
  if (models.length === 0 && Array.isArray(demosData.positions) && demosData.positions.length > 0) {
    const baseMeta = demosData.model || {};
    const defaultId = String(baseMeta.preset || baseMeta.model_id || 'loop_50m');
    const grouped = new Map();

    for (const pos of demosData.positions) {
      const pid = String(pos?.model_id || pos?.modelId || defaultId);
      if (!grouped.has(pid)) grouped.set(pid, []);
      grouped.get(pid).push(pos);
    }

    for (const [id, positions] of grouped.entries()) {
      const isDefault = id === defaultId;
      const presetMatch = MODEL_PRESETS.find((p) => p.modelId === id || p.id === id);
      const meta = isDefault
        ? { ...baseMeta }
        : {
            name: positions[0]?.model_name || presetMatch?.label?.split(' ')[0] || id,
            preset: id,
            d_model: presetMatch?.d_model,
            n_prelude: presetMatch?.n_prelude,
            n_core: presetMatch?.n_core,
            n_coda: presetMatch?.n_coda,
          };
      const topo = resolveModelTopology(meta, id);
      const effAtR8 = topo?.effective_layers_at_r8;
      const name = meta.name || id;
      const shortBadge = effAtR8 ? `${name} \u00b7 ${effAtR8}L @ R=8` : name;
      models.push({
        id,
        name,
        shortBadge,
        modelMeta: { ...meta, ...(topo || {}) },
        positions,
      });
    }
  }

  return {
    models,
    defaultModelId: models[0]?.id || null,
  };
}

/**
 * Render Top-5 legal move probability bars (XSS-safe HTML).
 *
 * @param {Array<{ uci: string, san?: string, prob: number }>} topMoves
 * @param {string | null} [prevTopUci=null]
 * @returns {string}
 */
export function renderTopMovesHtml(topMoves, prevTopUci = null) {
  if (!Array.isArray(topMoves) || topMoves.length === 0) {
    return '<p class="muted-text" style="margin:0">No legal moves available.</p>';
  }

  return topMoves
    .map((m, idx) => {
      const prob = Number.isFinite(Number(m.prob)) ? Math.min(Math.max(Number(m.prob), 0), 1) : 0;
      const pct = (prob * 100).toFixed(1);
      const isTop = idx === 0;
      const switched = isTop && prevTopUci && m.uci !== prevTopUci;
      const rowCls = switched ? 'move-bar-row is-switched' : isTop ? 'move-bar-row is-top' : 'move-bar-row';
      const label = escapeHtml(m.san || m.uci);
      const uciSub = m.san && m.san !== m.uci ? `<span class="move-uci-sub">${escapeHtml(m.uci)}</span>` : '';
      return (
        `<div class="${rowCls}">` +
        `<span class="move-label">${label}${uciSub}</span>` +
        `<div class="move-track"><div class="move-fill" style="width:${pct}%"></div></div>` +
        `<span class="move-pct">${pct}%</span>` +
        '</div>'
      );
    })
    .join('');
}

/**
 * Render White-POV WDL 3-segment bar + expected score + Moves-Left Head (MLH) readout.
 *
 * @param {{ win: number, draw: number, loss: number, expectedScore?: number } | null} wdlWhite
 * @param {number} [mlhPlies=0]
 * @returns {string}
 */
export function renderWdlBarHtml(wdlWhite, mlhPlies = 0) {
  const w = Number.isFinite(Number(wdlWhite?.win)) ? Math.min(Math.max(Number(wdlWhite.win), 0), 1) : 1 / 3;
  const d = Number.isFinite(Number(wdlWhite?.draw)) ? Math.min(Math.max(Number(wdlWhite.draw), 0), 1) : 1 / 3;
  const l = Number.isFinite(Number(wdlWhite?.loss)) ? Math.min(Math.max(Number(wdlWhite.loss), 0), 1) : 1 / 3;
  const sum = w + d + l || 1;
  const wp = (w / sum) * 100;
  const dp = (d / sum) * 100;
  const lp = (l / sum) * 100;
  const expScore = Number.isFinite(Number(wdlWhite?.expectedScore))
    ? Number(wdlWhite.expectedScore)
    : (w + 0.5 * d) / sum;
  const plies = Number.isFinite(Number(mlhPlies)) ? Math.max(0, Number(mlhPlies)) : 0;
  const fullMoves = plies / 2;

  const wText = wp >= 14 ? `W ${wp.toFixed(0)}%` : '';
  const dText = dp >= 14 ? `D ${dp.toFixed(0)}%` : '';
  const lText = lp >= 14 ? `L ${lp.toFixed(0)}%` : '';

  return (
    `<div class="wdl-bar-track" role="img" aria-label="White Win ${wp.toFixed(1)}%, Draw ${dp.toFixed(1)}%, Loss ${lp.toFixed(1)}%">` +
    `<div class="wdl-seg wdl-win" style="width:${wp.toFixed(2)}%">${wText}</div>` +
    `<div class="wdl-seg wdl-draw" style="width:${dp.toFixed(2)}%">${dText}</div>` +
    `<div class="wdl-seg wdl-loss" style="width:${lp.toFixed(2)}%">${lText}</div>` +
    '</div>' +
    '<div class="wdl-meta-row">' +
    `<span>White W/D/L: <strong>${wp.toFixed(1)}%</strong> / <strong>${dp.toFixed(1)}%</strong> / <strong>${lp.toFixed(1)}%</strong></span>` +
    `<span>Exp. Score: <strong>${(expScore * 100).toFixed(1)}%</strong></span>` +
    `<span>MLH: <strong>~${plies.toFixed(1)} plies</strong> (${fullMoves.toFixed(1)} moves)</span>` +
    '</div>'
  );
}

/**
 * Build an inline SVG bar chart for `p(halt | r)` with `E[R]` dashed line and active loop marker.
 * Guaranteed zero `NaN` or `undefined` in output.
 *
 * @param {Array<{ r: number, haltProb: number }>} loops
 * @param {number} activeLoop
 * @param {string} [haltingSource='ouro_halt_gate']
 * @returns {string}
 */
export function buildHaltingSvg(loops, activeLoop = 1, haltingSource = 'ouro_halt_gate') {
  const width = 340;
  const height = 138;
  const padL = 34;
  const padR = 12;
  const padT = 20;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (!Array.isArray(loops) || loops.length === 0) {
    return (
      `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Empty halting chart">` +
      `<text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#8b949e" font-size="11">No halting data</text>` +
      '</svg>'
    );
  }

  const probs = loops.map((l) => {
    const p = Number(l?.haltProb);
    return Number.isFinite(p) && p > 0 ? p : 0;
  });
  const maxP = Math.max(0.15, ...probs);
  let expectedDepth = 0;
  for (let i = 0; i < loops.length; i += 1) {
    const rVal = Number(loops[i]?.r) || i + 1;
    expectedDepth += rVal * probs[i];
  }

  const n = loops.length;
  const stepW = plotW / n;
  const barW = Math.max(2, stepW * 0.72);

  const bars = loops
    .map((l, idx) => {
      const rVal = Number(l?.r) || idx + 1;
      const p = probs[idx];
      const h = (p / maxP) * plotH;
      const x = padL + idx * stepW + (stepW - barW) / 2;
      const y = padT + plotH - h;
      const isActive = rVal === activeLoop;
      const fill = isActive ? '#3fb950' : haltingSource === 'ouro_halt_gate' ? '#58a6ff' : '#a371f7';
      const opacity = isActive ? '1' : '0.72';
      return (
        `<rect class="halt-bar" data-loop-r="${rVal}" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" rx="2" fill="${fill}" fill-opacity="${opacity}">` +
        `<title>Loop R=${rVal}: p(halt)=${(p * 100).toFixed(2)}% (click to jump)</title></rect>`
      );
    })
    .join('');

  const erClamped = Math.min(Math.max(expectedDepth, 1), n);
  const erX = padL + ((erClamped - 0.5) / n) * plotW;

  const tickStep = n <= 16 ? 4 : n <= 32 ? 8 : 16;
  const xTicks = [];
  for (let r = 1; r <= n; r += 1) {
    if (r === 1 || r === n || r % tickStep === 0) {
      const tx = padL + (r - 0.5) * stepW;
      xTicks.push(
        `<text x="${tx.toFixed(1)}" y="${height - 6}" text-anchor="middle" fill="#9da7b3" font-size="9">${r}</text>`,
      );
    }
  }

  const titleLabel =
    haltingSource === 'ouro_halt_gate'
      ? `p(halt | r) | E[R] = ${expectedDepth.toFixed(2)}`
      : `Proxy p(halt | r) | E[R] = ${expectedDepth.toFixed(2)}`;

  return (
    `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${escapeHtml(titleLabel)}">` +
    `<text x="${padL}" y="13" fill="#e6edf3" font-size="10.5" font-weight="700">${escapeHtml(titleLabel)}</text>` +
    `<line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="#30363d" stroke-width="1" />` +
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#30363d" stroke-width="1" />` +
    `<text x="${padL - 4}" y="${padT + 4}" text-anchor="end" fill="#9da7b3" font-size="8.5">${(maxP * 100).toFixed(0)}%</text>` +
    `<text x="${padL - 4}" y="${padT + plotH}" text-anchor="end" fill="#9da7b3" font-size="8.5">0%</text>` +
    bars +
    `<line x1="${erX.toFixed(1)}" y1="${padT}" x2="${erX.toFixed(1)}" y2="${padT + plotH}" stroke="#d29922" stroke-width="1.5" stroke-dasharray="3,2" />` +
    `<text x="${Math.min(width - 28, Math.max(padL + 18, erX)).toFixed(1)}" y="${padT + 9}" text-anchor="middle" fill="#f2cc60" font-size="8.5" font-weight="700">E[R]</text>` +
    xTicks.join('') +
    '</svg>'
  );
}

/**
 * Build an inline SVG sparkline for per-loop global state contraction `||h_r - h_{r-1}||_2`.
 * Guaranteed zero `NaN` or `undefined` in output.
 *
 * @param {Array<{ r: number, globalDelta: number }>} loops
 * @param {number} activeLoop
 * @returns {string}
 */
export function buildDeltaSparklineSvg(loops, activeLoop = 1) {
  const width = 250;
  const height = 138;
  const padL = 34;
  const padR = 12;
  const padT = 20;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (!Array.isArray(loops) || loops.length === 0) {
    return (
      `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Empty delta chart">` +
      `<text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="#8b949e" font-size="11">No delta data</text>` +
      '</svg>'
    );
  }

  const deltas = loops.map((l) => {
    const v = Number(l?.globalDelta);
    return Number.isFinite(v) && v >= 0 ? v : 0;
  });
  const maxD = Math.max(1e-3, ...deltas);
  const n = loops.length;

  const pts = deltas.map((d, idx) => {
    const x = n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW;
    const y = padT + plotH - (d / maxD) * plotH;
    return { x, y, r: Number(loops[idx]?.r) || idx + 1, d };
  });

  const polyline = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
  const areaPath =
    `M ${pts[0].x.toFixed(1)} ${(padT + plotH).toFixed(1)} ` +
    pts.map((p) => `L ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ') +
    ` L ${pts[pts.length - 1].x.toFixed(1)} ${(padT + plotH).toFixed(1)} Z`;

  const activePt = pts.find((p) => p.r === activeLoop) || pts[pts.length - 1];

  return (
    `<svg viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="State delta contraction sparkline">` +
    `<text x="${padL}" y="13" fill="#e6edf3" font-size="10.5" font-weight="700">\u2016h\u1d63 \u2212 h\u1d63\u208b\u2081\u2016\u2082 Contraction</text>` +
    `<line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="#30363d" stroke-width="1" />` +
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#30363d" stroke-width="1" />` +
    `<text x="${padL - 4}" y="${padT + 4}" text-anchor="end" fill="#9da7b3" font-size="8.5">${maxD.toFixed(0)}</text>` +
    `<text x="${padL - 4}" y="${padT + plotH}" text-anchor="end" fill="#9da7b3" font-size="8.5">0</text>` +
    `<path d="${areaPath}" fill="#a371f7" fill-opacity="0.16" />` +
    `<polyline points="${polyline}" fill="none" stroke="#a371f7" stroke-width="2" stroke-linejoin="round" />` +
    `<circle cx="${activePt.x.toFixed(1)}" cy="${activePt.y.toFixed(1)}" r="4.2" fill="#3fb950" stroke="#0d1117" stroke-width="1.5" />` +
    `<text x="${padL}" y="${height - 6}" fill="#9da7b3" font-size="9">R=1</text>` +
    `<text x="${width - padR}" y="${height - 6}" text-anchor="end" fill="#9da7b3" font-size="9">R=${n}</text>` +
    '</svg>'
  );
}

/**
 * Render the 16-loop clickable Mind-Change Filmstrip showing each loop's top move,
 * reversal points, and expected halting depth.
 */
export function renderLoopFilmstripHtml(loops, activeLoop = 1, reversals = [], expectedDepth = 0) {
  if (!Array.isArray(loops) || loops.length === 0) {
    return '<span class="muted-text">No loop trajectory loaded.</span>';
  }
  const loop1Uci = loops[0]?.topMoves?.[0]?.uci || '';
  const finalUci = loops[loops.length - 1]?.topMoves?.[0]?.uci || '';
  const hasChange = Boolean(loop1Uci && finalUci && loop1Uci !== finalUci);
  const revLoops = new Set((reversals || []).map((rv) => Number(rv.toLoop)));
  const erRound = Number.isFinite(Number(expectedDepth)) && Number(expectedDepth) > 0
    ? Math.round(Number(expectedDepth))
    : -1;

  return loops
    .map((lp, idx) => {
      const rVal = Number(lp?.r) || idx + 1;
      const top = lp?.topMoves?.[0];
      const label = escapeHtml(top?.san || top?.uci || '--');
      const uci = top?.uci || '';
      const isActive = rVal === activeLoop;
      let tone = 'fs-final';
      if (hasChange) {
        if (uci === finalUci) tone = 'fs-final';
        else if (uci === loop1Uci) tone = 'fs-init';
        else tone = 'fs-pivot';
      }
      const isFlip = revLoops.has(rVal);
      const isEr = rVal === erRound;
      const cls = `fs-cell ${tone}${isActive ? ' is-active' : ''}${isFlip ? ' is-flip' : ''}`;
      const badge = isFlip ? '<span class="fs-badge" title="Mind changed here">&#x21C4;</span>' : isEr ? '<span class="fs-badge fs-er" title="Expected halting loop E[R]">&#x2605;</span>' : '';
      return (
        `<button type="button" class="${cls}" data-loop-r="${rVal}" aria-pressed="${String(isActive)}" title="R=${rVal}: ${label} (${((Number(top?.prob) || 0) * 100).toFixed(1)}%)">` +
        badge +
        `<span class="fs-r">R${rVal}</span>` +
        `<span class="fs-mv">${label}</span>` +
        '</button>'
      );
    })
    .join('');
}

/**
 * Render the Loop 1 -> Loop R instant delta strip.
 */
export function renderLoopDeltaStripHtml(loops, activeLoop = 1) {
  if (!Array.isArray(loops) || loops.length === 0) return '';
  const first = loops[0];
  const cur = loops[Math.min(Math.max(activeLoop - 1, 0), loops.length - 1)];
  const m1 = first?.topMoves?.[0];
  const mCur = cur?.topMoves?.[0];
  const mv1 = escapeHtml(m1?.san || m1?.uci || '--');
  const mvCur = escapeHtml(mCur?.san || mCur?.uci || '--');
  const changed = Boolean(m1?.uci && mCur?.uci && m1.uci !== mCur.uci);

  const h1 = Number(first?.policyEntropy) || 0;
  const hCur = Number(cur?.policyEntropy) || 0;
  const hDiffPct = h1 > 1e-6 ? ((hCur - h1) / h1) * 100 : 0;

  const e1 = (Number(first?.wdlWhite?.expectedScore) ?? 0.5) * 100;
  const eCur = (Number(cur?.wdlWhite?.expectedScore) ?? 0.5) * 100;
  const eDiff = eCur - e1;

  return (
    '<div class="delta-pill">' +
    '<span class="delta-k">Move (R1 &rarr; R' + activeLoop + ')</span>' +
    `<span class="delta-v">${changed ? `<code>${mv1}</code> &rarr; <strong>${mvCur}</strong> <em class="delta-tag is-rev">REVERSED</em>` : `<strong>${mvCur}</strong> <em class="delta-tag">HELD</em>`}</span>` +
    '</div>' +
    '<div class="delta-pill">' +
    '<span class="delta-k">Uncertainty (H)</span>' +
    `<span class="delta-v">${h1.toFixed(2)} &rarr; <strong>${hCur.toFixed(2)}</strong> <em class="delta-tag${hDiffPct < -5 ? ' is-rev' : ''}">${hDiffPct >= 0 ? '+' : ''}${hDiffPct.toFixed(0)}%</em></span>` +
    '</div>' +
    '<div class="delta-pill">' +
    '<span class="delta-k">White Eval</span>' +
    `<span class="delta-v">${e1.toFixed(0)}% &rarr; <strong>${eCur.toFixed(0)}%</strong> <em class="delta-tag${Math.abs(eDiff) >= 3 ? ' is-rev' : ''}">${eDiff >= 0 ? '+' : ''}${eDiff.toFixed(1)} pp</em></span>` +
    '</div>'
  );
}

/**
 * Build the interactive Latent Thought Trajectory SVG (Move Race / Uncertainty / Eval Shift)
 * with a live vertical playhead cursor synced to `activeLoop`.
 */
export function buildThoughtRaceSvg(loops, activeLoop = 1, mode = 'moves', expectedDepth = 0) {
  const W = 540;
  const H = 166;
  const padL = 40;
  const padR = 16;
  const padT = 26;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  if (!Array.isArray(loops) || loops.length === 0) {
    return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg"><text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#6E6A60" font-size="11">No trajectory data</text></svg>`;
  }

  const n = loops.length;
  const xOf = (idx) => (n === 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW);
  const activeIdx = Math.min(Math.max(activeLoop - 1, 0), n - 1);
  const cursorX = xOf(activeIdx);

  const parts = [
    `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Latent thought trajectory chart">`,
  ];

  // Subtle clickable columns so clicking anywhere in the chart jumps to that loop R
  const colW = plotW / Math.max(1, n - 1);
  for (let i = 0; i < n; i += 1) {
    const cx = xOf(i);
    const rx = Math.max(padL, cx - colW / 2);
    const rw = Math.min(W - padR, cx + colW / 2) - rx;
    parts.push(`<rect class="race-hit" data-loop-r="${Number(loops[i]?.r) || i + 1}" x="${rx.toFixed(1)}" y="${padT}" width="${Math.max(4, rw).toFixed(1)}" height="${plotH}" fill="transparent" />`);
  }

  if (mode === 'moves') {
    // Track top candidate moves: final winner + Loop-1 winner + up to 2 strongest contenders
    const scores = new Map();
    const labels = new Map();
    const finalUci = loops[n - 1]?.topMoves?.[0]?.uci || '';
    const loop1Uci = loops[0]?.topMoves?.[0]?.uci || '';
    loops.forEach((lp) => {
      (lp.topMoves || []).forEach((m) => {
        if (!m?.uci) return;
        labels.set(m.uci, m.san || m.uci);
        scores.set(m.uci, Math.max(scores.get(m.uci) || 0, Number(m.prob) || 0));
      });
    });
    const picked = [];
    if (finalUci) picked.push(finalUci);
    if (loop1Uci && !picked.includes(loop1Uci)) picked.push(loop1Uci);
    Array.from(scores.entries())
      .sort((a, b) => b[1] - a[1])
      .forEach(([u]) => {
        if (picked.length < 4 && !picked.includes(u)) picked.push(u);
      });

    const palette = ['#147A53', '#C83E2B', '#1D5B9E', '#B86B14'];
    const series = picked.map((uci, idx) => {
      const color = uci === finalUci ? '#147A53' : uci === loop1Uci ? '#C83E2B' : palette[idx % palette.length];
      const pts = loops.map((lp, li) => {
        const found = (lp.topMoves || []).find((m) => m.uci === uci);
        const p = found ? Math.min(1, Math.max(0, Number(found.prob) || 0)) : 0;
        return { x: xOf(li), y: padT + plotH * (1 - p), p };
      });
      return { uci, label: labels.get(uci) || uci, color, pts };
    });

    [0, 0.25, 0.5, 0.75, 1].forEach((yv) => {
      const y = padT + plotH * (1 - yv);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#E3DDD1" stroke-width="1" />`);
      if (yv === 0 || yv === 0.5 || yv === 1) {
        parts.push(`<text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#6E6A60" font-size="9" font-family="ui-monospace, monospace">${Math.round(yv * 100)}%</text>`);
      }
    });

    // Legend at top
    let lx = padL;
    series.forEach((s) => {
      const curP = (s.pts[activeIdx]?.p || 0) * 100;
      const txt = `${s.label} ${curP.toFixed(0)}%`;
      parts.push(`<circle cx="${lx + 4}" cy="11" r="3.5" fill="${s.color}" />`);
      parts.push(`<text x="${lx + 11}" y="14" fill="${s.color}" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">${escapeHtml(txt)}</text>`);
      lx += Math.max(82, txt.length * 6.5 + 22);
    });

    // Playhead cursor
    parts.push(`<line x1="${cursorX.toFixed(1)}" y1="${padT}" x2="${cursorX.toFixed(1)}" y2="${padT + plotH}" stroke="#171717" stroke-width="1.4" stroke-dasharray="3,2" />`);

    series.forEach((s) => {
      const d = s.pts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');
      parts.push(`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.uci === finalUci ? 2.5 : 1.9}" stroke-linejoin="round" />`);
      const ap = s.pts[activeIdx];
      parts.push(`<circle cx="${ap.x.toFixed(1)}" cy="${ap.y.toFixed(1)}" r="4.2" fill="#FFFFFF" stroke="${s.color}" stroke-width="2.2" />`);
    });
  } else if (mode === 'entropy') {
    const vals = loops.map((lp) => Math.max(0, Number(lp?.policyEntropy) || 0));
    const maxV = Math.max(1.0, ...vals) * 1.1;
    const pts = vals.map((v, i) => ({ x: xOf(i), y: padT + plotH * (1 - v / maxV), v }));
    [0, 0.5, 1].forEach((f) => {
      const y = padT + plotH * (1 - f);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#E3DDD1" stroke-width="1" />`);
      parts.push(`<text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#6E6A60" font-size="9" font-family="ui-monospace, monospace">${(maxV * f).toFixed(1)}</text>`);
    });
    parts.push(`<text x="${padL}" y="14" fill="#1D5B9E" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">Policy Entropy H(r) = ${vals[activeIdx].toFixed(2)} nats (lower = more decisive)</text>`);
    parts.push(`<line x1="${cursorX.toFixed(1)}" y1="${padT}" x2="${cursorX.toFixed(1)}" y2="${padT + plotH}" stroke="#171717" stroke-width="1.4" stroke-dasharray="3,2" />`);
    const d = pts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');
    parts.push(`<path d="${d}" fill="none" stroke="#1D5B9E" stroke-width="2.4" stroke-linejoin="round" />`);
    parts.push(`<circle cx="${pts[activeIdx].x.toFixed(1)}" cy="${pts[activeIdx].y.toFixed(1)}" r="4.5" fill="#1D5B9E" stroke="#FFFFFF" stroke-width="2" />`);
  } else {
    const vals = loops.map((lp) => Math.min(100, Math.max(0, (Number(lp?.wdlWhite?.expectedScore) ?? 0.5) * 100)));
    const pts = vals.map((v, i) => ({ x: xOf(i), y: padT + plotH * (1 - v / 100), v }));
    [0, 50, 100].forEach((yv) => {
      const y = padT + plotH * (1 - yv / 100);
      parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#E3DDD1" stroke-width="1" />`);
      parts.push(`<text x="${padL - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="#6E6A60" font-size="9" font-family="ui-monospace, monospace">${yv}%</text>`);
    });
    parts.push(`<text x="${padL}" y="14" fill="#147A53" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">White Expected Score = ${vals[activeIdx].toFixed(1)}% at R=${activeLoop}</text>`);
    parts.push(`<line x1="${cursorX.toFixed(1)}" y1="${padT}" x2="${cursorX.toFixed(1)}" y2="${padT + plotH}" stroke="#171717" stroke-width="1.4" stroke-dasharray="3,2" />`);
    const d = pts.map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`).join(' ');
    parts.push(`<path d="${d}" fill="none" stroke="#147A53" stroke-width="2.4" stroke-linejoin="round" />`);
    parts.push(`<circle cx="${pts[activeIdx].x.toFixed(1)}" cy="${pts[activeIdx].y.toFixed(1)}" r="4.5" fill="#147A53" stroke="#FFFFFF" stroke-width="2" />`);
  }

  // X-axis loop ticks
  const tickStep = n <= 16 ? 3 : 8;
  for (let i = 0; i < n; i += 1) {
    const rVal = Number(loops[i]?.r) || i + 1;
    if (rVal === 1 || rVal === n || rVal % tickStep === 1) {
      parts.push(`<text x="${xOf(i).toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="#6E6A60" font-size="9" font-family="ui-monospace, monospace">R${rVal}</text>`);
    }
  }

  parts.push('</svg>');
  return parts.join('');
}

/**
 * Validate the `web/data/loopchess_demos.json` payload schema.
 * @param {unknown} data
 * @returns {{ ok: boolean, errors: string[] }}
 */
export function validateDemosPayload(data) {
  const errors = [];
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    return { ok: false, errors: ['Payload must be a JSON object'] };
  }
  if (data.schema_version !== '1.0') {
    errors.push(`Expected schema_version "1.0", got ${String(data.schema_version)}`);
  }
  if (!data.model || typeof data.model !== 'object') {
    errors.push('Missing "model" metadata object');
  }
  if (!Array.isArray(data.positions) || data.positions.length === 0) {
    errors.push('Missing non-empty "positions" array');
    return { ok: false, errors };
  }

  const validatePositions = (positions, scopeLabel) => {
    for (const pos of positions) {
      if (!pos?.id || !pos?.fen || !Array.isArray(pos?.loops) || pos.loops.length === 0) {
        errors.push(`${scopeLabel}Invalid position entry: ${String(pos?.id)}`);
        continue;
      }
      let haltSum = 0;
      for (const lp of pos.loops) {
        if (!Array.isArray(lp.topMoves) || lp.topMoves.length === 0) {
          errors.push(`${scopeLabel}Position ${pos.id} loop ${lp.r} missing topMoves`);
        }
        if (!Array.isArray(lp.squareDeltas) || lp.squareDeltas.length !== 64) {
          errors.push(`${scopeLabel}Position ${pos.id} loop ${lp.r} squareDeltas must have length 64`);
        }
        if (!Array.isArray(lp.cumSquareDeltas) || lp.cumSquareDeltas.length !== 64) {
          errors.push(`${scopeLabel}Position ${pos.id} loop ${lp.r} cumSquareDeltas must have length 64`);
        }
        if (!lp.wdlWhite || !Number.isFinite(Number(lp.wdlWhite.win))) {
          errors.push(`${scopeLabel}Position ${pos.id} loop ${lp.r} missing finite wdlWhite`);
        }
        haltSum += Number(lp.haltProb) || 0;
      }
      if (pos.haltingSource === 'ouro_halt_gate' && Math.abs(haltSum - 1.0) > 1e-2) {
        errors.push(`${scopeLabel}Position ${pos.id} haltProb sum ${haltSum} != 1.0`);
      }
    }
  };

  validatePositions(data.positions, '');

  if (data.models !== undefined) {
    if (!data.models || typeof data.models !== 'object' || Array.isArray(data.models)) {
      errors.push('"models" must be a non-null object map when provided');
    } else {
      const entries = Object.entries(data.models);
      if (entries.length === 0) {
        errors.push('"models" map must not be empty when provided');
      }
      for (const [modelKey, entry] of entries) {
        if (!entry || typeof entry !== 'object') {
          errors.push(`Model ${modelKey} entry must be an object`);
          continue;
        }
        if (!entry.model || typeof entry.model !== 'object') {
          errors.push(`Model ${modelKey} missing "model" metadata object`);
        }
        if (!Array.isArray(entry.positions) || entry.positions.length === 0) {
          errors.push(`Model ${modelKey} missing non-empty "positions" array`);
          continue;
        }
        validatePositions(entry.positions, `[${modelKey}] `);
      }
    }
  }

  return { ok: errors.length === 0, errors };
}

// ---------------------------------------------------------------------------
// Browser Application Controller (zero execution when imported in Node tests)
// ---------------------------------------------------------------------------

function bootBrowserApp() {
  const $ = (id) => document.getElementById(id);
  const runner = new LoopChessRunner();

  const state = {
    demosData: null,
    demoCatalog: { models: [], defaultModelId: null },
    activeModelId: null,
    activeDemoId: null,
    board: new Chess(),
    flipped: false,
    selectedSq: null,
    lastMove: null,
    heatMode: 'step', // 'step' | 'cumulative' | 'off'
    raceMode: 'moves', // 'moves' | 'entropy' | 'eval'
    activeLoop: 8,
    liveMaxLoops: 16,
    trajectory: null,
    playVsEnabled: false,
    humanColor: 'w',
    isPlayingLoops: false,
    playTimer: null,
    inferenceToken: 0,
    selectedPresetId: MODEL_PRESETS.find((p) => p.publicHosted)?.id || MODEL_PRESETS[0].id,
  };

  function getActiveModelEntry() {
    const models = state.demoCatalog?.models || [];
    return models.find((m) => m.id === state.activeModelId) || models[0] || null;
  }

  function getActiveDemoPositions() {
    return getActiveModelEntry()?.positions || state.demosData?.positions || [];
  }

  function getLegalMovesUci(chessInst) {
    return chessInst.moves({ verbose: true }).map((m) => `${m.from}${m.to}${m.promotion || ''}`);
  }

  function uciToSanSafe(chessInst, uci) {
    try {
      const clone = new Chess(chessInst.fen());
      const mv = clone.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        promotion: uci.length === 5 ? uci[4] : undefined,
      });
      return mv ? mv.san : uci;
    } catch {
      return uci;
    }
  }

  function enrichTrajectorySan(traj, chessInst) {
    if (!traj || !Array.isArray(traj.loops)) return traj;
    for (const lp of traj.loops) {
      for (const mv of lp.topMoves || []) {
        if (!mv.san) {
          mv.san = uciToSanSafe(chessInst, mv.uci);
        }
      }
    }
    for (const rev of traj.reversals || []) {
      if (!rev.fromSan) rev.fromSan = uciToSanSafe(chessInst, rev.fromUci);
      if (!rev.toSan) rev.toSan = uciToSanSafe(chessInst, rev.toUci);
    }
    return traj;
  }

  function findDemoByFen(fen) {
    const norm = fen.trim().split(/\s+/).slice(0, 4).join(' ');
    for (const pos of getActiveDemoPositions()) {
      const pNorm = pos.fen.trim().split(/\s+/).slice(0, 4).join(' ');
      if (pNorm === norm) return pos;
    }
    return null;
  }

  function squareCoords(sq, flipped) {
    const file = sq.charCodeAt(0) - 97;
    const rank = Number.parseInt(sq[1], 10) - 1;
    const col = flipped ? 7 - file : file;
    const row = flipped ? rank : 7 - rank;
    return { x: (col + 0.5) * 100, y: (row + 0.5) * 100 };
  }

  function renderBoardArrows() {
    const svgEl = $('lc-arrows');
    if (!svgEl) return;
    const traj = state.trajectory;
    if (!traj || !traj.loops?.length) {
      svgEl.innerHTML = '';
      return;
    }
    const idx = Math.min(Math.max(state.activeLoop - 1, 0), traj.loops.length - 1);
    const activeTop = traj.loops[idx]?.topMoves?.[0]?.uci || null;
    const loop1Top = traj.loops[0]?.topMoves?.[0]?.uci || null;

    const arrows = [];
    if (loop1Top && activeTop && loop1Top !== activeTop && state.activeLoop > 1) {
      arrows.push({
        uci: loop1Top,
        color: '#f85149',
        width: 11,
        opacity: 0.72,
        dashed: true,
      });
    }
    if (activeTop) {
      arrows.push({
        uci: activeTop,
        color: '#3fb950',
        width: 15,
        opacity: 0.88,
        dashed: false,
      });
    }

    const defs = arrows
      .map(
        (a, i) =>
          `<marker id="lc-ah-${i}" markerWidth="4" markerHeight="4" refX="2.5" refY="2" orient="auto">` +
          `<polygon points="0 0, 4 2, 0 4" fill="${a.color}" /></marker>`,
      )
      .join('');

    const lines = arrows
      .map((a, i) => {
        if (!a.uci || a.uci.length < 4) return '';
        const from = squareCoords(a.uci.slice(0, 2), state.flipped);
        const to = squareCoords(a.uci.slice(2, 4), state.flipped);
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const len = Math.hypot(dx, dy) || 1;
        const shrink = 22;
        const x2 = to.x - (dx / len) * shrink;
        const y2 = to.y - (dy / len) * shrink;
        const dashAttr = a.dashed ? ' stroke-dasharray="14,10"' : '';
        return `<line x1="${from.x}" y1="${from.y}" x2="${x2}" y2="${y2}" stroke="${a.color}" stroke-width="${a.width}" stroke-opacity="${a.opacity}" stroke-linecap="round"${dashAttr} marker-end="url(#lc-ah-${i})" />`;
      })
      .join('');

    svgEl.innerHTML = `<defs>${defs}</defs>${lines}`;
  }

  function getActiveHeatmapValues() {
    if (state.heatMode === 'off' || !state.trajectory?.loops?.length) {
      return null;
    }
    const idx = Math.min(Math.max(state.activeLoop - 1, 0), state.trajectory.loops.length - 1);
    const loopObj = state.trajectory.loops[idx];
    return state.heatMode === 'cumulative' ? loopObj.cumSquareDeltas : loopObj.squareDeltas;
  }

  function renderBoard() {
    const containerEl = $('lc-board');
    if (!containerEl) return;

    const legalTargets = new Map();
    if (state.selectedSq) {
      for (const m of state.board.moves({ square: state.selectedSq, verbose: true })) {
        legalTargets.set(m.to, Boolean(m.captured));
      }
    }

    const rawHeat = getActiveHeatmapValues();
    const heatInfo = rawHeat ? normalizeSquareHeatmap(rawHeat) : null;
    const files = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];

    containerEl.innerHTML = '';
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        const fileIdx = state.flipped ? 7 - c : c;
        const rankIdx = state.flipped ? r : 7 - r;
        const sqIdx = rankIdx * 8 + fileIdx;
        const sq = `${files[fileIdx]}${rankIdx + 1}`;
        const isLight = (fileIdx + rankIdx) % 2 === 1;

        const cell = document.createElement('div');
        cell.className = `sq ${isLight ? 'sq-light' : 'sq-dark'}`;
        cell.dataset.square = sq;
        cell.setAttribute('role', 'button');
        cell.tabIndex = 0;

        const isSelected = sq === state.selectedSq;
        const isLegalTarget = legalTargets.has(sq);
        const isLegalCapture = isLegalTarget && Boolean(legalTargets.get(sq));

        if (isSelected) cell.classList.add('selected');
        if (state.lastMove && (sq === state.lastMove.from || sq === state.lastMove.to)) {
          cell.classList.add('last-move');
        }
        if (isLegalTarget) {
          cell.classList.add(isLegalCapture ? 'legal-capture' : 'legal-target');
        }

        let normVal = 0;
        if (heatInfo) {
          normVal = heatInfo.normalized[sqIdx];
          const bg = heatColorForNormalized(normVal, state.heatMode);
          if (bg !== 'transparent') {
            const heatEl = document.createElement('span');
            heatEl.className = 'sq-heat-layer';
            heatEl.setAttribute('aria-hidden', 'true');
            heatEl.style.backgroundColor = bg;
            cell.appendChild(heatEl);
          }
          if (normVal >= 0.85) {
            const badge = document.createElement('span');
            badge.className = 'sq-heat-badge';
            badge.setAttribute('aria-hidden', 'true');
            badge.textContent = rawHeat[sqIdx].toFixed(1);
            cell.appendChild(badge);
          }
        }

        if (c === 0) {
          const rankSpan = document.createElement('span');
          rankSpan.className = 'coord-rank';
          rankSpan.setAttribute('aria-hidden', 'true');
          rankSpan.textContent = String(rankIdx + 1);
          cell.appendChild(rankSpan);
        }
        if (r === 7) {
          const fileSpan = document.createElement('span');
          fileSpan.className = 'coord-file';
          fileSpan.setAttribute('aria-hidden', 'true');
          fileSpan.textContent = files[fileIdx];
          cell.appendChild(fileSpan);
        }

        const piece = state.board.get(sq);
        if (piece) {
          const span = document.createElement('span');
          span.className = `piece piece-${piece.color}`;
          span.setAttribute('aria-hidden', 'true');
          span.textContent = UNICODE_PIECES[`${piece.color}${piece.type}`] || '';
          cell.appendChild(span);
        }

        cell.setAttribute(
          'aria-label',
          formatSquareAriaLabel(sq, piece, {
            isSelected,
            isLegalTarget,
            isLegalCapture,
            heatNorm: normVal,
          }),
        );
        cell.setAttribute('aria-pressed', String(isSelected));

        cell.addEventListener('click', () => handleSquareClick(sq));
        cell.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            handleSquareClick(sq);
            return;
          }
          const dirMap = {
            ArrowUp: [-1, 0],
            ArrowDown: [1, 0],
            ArrowLeft: [0, -1],
            ArrowRight: [0, 1],
          };
          const delta = dirMap[e.key];
          if (!delta) return;
          e.preventDefault();
          const nr = Math.min(7, Math.max(0, r + delta[0]));
          const nc = Math.min(7, Math.max(0, c + delta[1]));
          const nFileIdx = state.flipped ? 7 - nc : nc;
          const nRankIdx = state.flipped ? nr : 7 - nr;
          const targetSq = `${files[nFileIdx]}${nRankIdx + 1}`;
          containerEl.querySelector(`[data-square="${targetSq}"]`)?.focus();
        });
        containerEl.appendChild(cell);
      }
    }

    // Top-3 hottest squares chips
    const hotRow = $('hot-squares-row');
    if (hotRow) {
      if (heatInfo && heatInfo.topSquares.length > 0 && heatInfo.max > 0) {
        const modeTitle = state.heatMode === 'cumulative' ? 'Cumulative Focus' : `Loop R=${state.activeLoop} Delta`;
        hotRow.innerHTML =
          `<span>Top ${escapeHtml(modeTitle)} squares:</span>` +
          heatInfo.topSquares
            .map(
              (item) =>
                `<span class="hot-sq-chip">${escapeHtml(item.name)} (${item.value.toFixed(2)})</span>`,
            )
            .join('');
      } else {
        hotRow.innerHTML =
          state.heatMode === 'off'
            ? '<span>Heatmap overlay hidden.</span>'
            : '<span>No active trajectory heatmap for this custom position yet.</span>';
      }
    }

    $('lc-fen-input').value = state.board.fen();
    const turnText = state.board.isCheckmate()
      ? 'Checkmate'
      : state.board.isDraw()
        ? 'Draw'
        : state.board.turn() === 'w'
          ? 'White to move'
          : 'Black to move';
    $('lc-turn-badge').textContent = turnText;
    renderBoardArrows();
  }

  function updateDiagnosticsUI() {
    const traj = state.trajectory;
    const slider = $('loop-slider');
    const maxR = traj?.loops?.length || state.liveMaxLoops || 16;

    if (slider) {
      slider.max = String(maxR);
      state.activeLoop = Math.min(Math.max(state.activeLoop, 1), maxR);
      slider.value = String(state.activeLoop);
    }

    const ticksEl = $('loop-ticks');
    if (ticksEl) {
      const tVals =
        maxR <= 16 ? [1, 4, 8, 12, maxR] : maxR <= 32 ? [1, 8, 16, 24, maxR] : [1, 16, 32, 48, maxR];
      ticksEl.innerHTML = tVals.map((v) => `<span>R=${v}</span>`).join('');
    }

    $('loop-r-display').textContent = `R = ${state.activeLoop}`;
    $('loop-eff-layers-display').textContent = `/ ${maxR}`;

    // KPI strip updates (uses manifest/model topology with preset fallback)
    const activeModelMeta = getActiveModelEntry()?.modelMeta || state.demosData?.model;
    const mMeta = runner.isReady ? runner.manifest : activeModelMeta;
    const topo = resolveModelTopology(mMeta, runner.isReady ? state.selectedPresetId : state.activeModelId);
    const effLayers = computeEffectiveLayers(topo, state.activeLoop);
    $('kpi-loops-val').textContent = `R = ${state.activeLoop}`;
    if (topo && effLayers !== null) {
      $('kpi-loops-sub').textContent = `${effLayers} effective layers (${topo.n_prelude} + ${topo.n_core}\u00d7${state.activeLoop} + ${topo.n_coda})`;
      if (slider) {
        slider.setAttribute('aria-valuetext', `R equals ${state.activeLoop}, ${effLayers} effective layers`);
      }
    } else {
      $('kpi-loops-sub').textContent = `Recurrent step ${state.activeLoop} of ${maxR} (d=${mMeta?.d_model || '--'})`;
      if (slider) {
        slider.setAttribute('aria-valuetext', `R equals ${state.activeLoop} of ${maxR}`);
      }
    }

    if (!traj || !traj.loops?.length) {
      $('top-moves-list').innerHTML =
        '<p class="muted-text" style="margin:0">Custom board position outside precomputed demos. Load a WebGPU/Local ONNX bundle below for live per-loop neural inference.</p>';
      $('wdl-container').innerHTML = renderWdlBarHtml({ win: 0.333, draw: 0.334, loss: 0.333, expectedScore: 0.5 }, 0);
      $('halting-chart-wrap').innerHTML = buildHaltingSvg([], 1);
      $('delta-chart-wrap').innerHTML = buildDeltaSparklineSvg([], 1);
      if ($('loop-filmstrip')) $('loop-filmstrip').innerHTML = renderLoopFilmstripHtml([], 1);
      if ($('loop-delta-strip')) $('loop-delta-strip').innerHTML = '';
      if ($('loop-race-wrap')) $('loop-race-wrap').innerHTML = buildThoughtRaceSvg([], 1, state.raceMode);
      $('reversal-banner').className = 'reversal-banner';
      $('reversal-banner').textContent =
        'No neural trajectory for this FEN yet: load an ONNX bundle or select one of the 6 real-weight demo positions.';
      $('kpi-expected-depth-val').textContent = '--';
      $('lc-eval-fill').style.height = '50%';
      $('lc-eval-label').textContent = '50%';
      renderBoard();
      return;
    }

    const idx = Math.min(Math.max(state.activeLoop - 1, 0), traj.loops.length - 1);
    const loopData = traj.loops[idx];
    const prevTopUci = idx > 0 ? traj.loops[idx - 1]?.topMoves?.[0]?.uci || null : null;

    // Eval bar synced to White-POV expected score
    const expPct = Math.min(Math.max((loopData.wdlWhite?.expectedScore ?? 0.5) * 100, 3), 97);
    $('lc-eval-fill').style.height = `${expPct.toFixed(1)}%`;
    $('lc-eval-label').textContent = `${Math.round(expPct)}%`;

    $('policy-entropy-pill').textContent = `H = ${(Number(loopData.policyEntropy) || 0).toFixed(2)}`;
    $('top-moves-list').innerHTML = renderTopMovesHtml(loopData.topMoves, prevTopUci);
    $('wdl-container').innerHTML = renderWdlBarHtml(loopData.wdlWhite, loopData.mlhPlies);

    // Reversal / commitment banner
    const revBanner = $('reversal-banner');
    const revs = traj.reversals || [];
    const curTop = loopData.topMoves?.[0];
    const loop1Top = traj.loops[0]?.topMoves?.[0];
    if (revs.length > 0) {
      const revList = revs
        .map((rv) => `R=${rv.toLoop}: ${rv.fromSan || rv.fromUci} → ${rv.toSan || rv.toUci}`)
        .join(' · ');
      if (state.activeLoop >= traj.firstCommitLoop) {
        revBanner.className = 'reversal-banner committed';
        revBanner.innerHTML =
          `<strong>Committed (${escapeHtml(curTop?.san || curTop?.uci || '')})</strong> from R=${traj.firstCommitLoop} ` +
          `after reversing Loop 1's <code>${escapeHtml(loop1Top?.san || loop1Top?.uci || '')}</code> ` +
          `<span class="muted-text">(${escapeHtml(revList)})</span>`;
      } else {
        revBanner.className = 'reversal-banner has-reversal';
        revBanner.innerHTML =
          `<strong>Move Reversal Ahead!</strong> At R=${state.activeLoop}, top move is <code>${escapeHtml(curTop?.san || curTop?.uci || '')}</code>: ` +
          `scrub deeper to see the shift (${escapeHtml(revList)}).`;
      }
    } else {
      revBanner.className = 'reversal-banner committed';
      revBanner.innerHTML = `<strong>Immediate Commitment:</strong> Top move <code>${escapeHtml(curTop?.san || curTop?.uci || '')}</code> remains argmax across all R=1..${maxR} loops.`;
    }

    // Halting source badge & inline SVGs
    const isExactHalt = traj.haltingSource === 'ouro_halt_gate';
    const haltPill = $('halting-source-pill');
    if (haltPill) {
      haltPill.textContent = isExactHalt ? 'Exact Ouro Halting Gate' : 'Convergence-Delta Proxy';
      haltPill.className = isExactHalt ? 'pill pill-ok' : 'pill pill-warn';
    }

    $('kpi-expected-depth-val').textContent = `${Number(traj.expectedDepth || 0).toFixed(2)}`;
    $('kpi-expected-depth-sub').textContent = isExactHalt
      ? 'Exact Ouro learned halting gate'
      : 'Proxy from \u2016h\u1d63 \u2212 h\u1d63\u208b\u2081\u2016\u2082 (no halt_gate.onnx)';

    $('halting-chart-wrap').innerHTML = buildHaltingSvg(
      traj.loops,
      state.activeLoop,
      traj.haltingSource,
    );
    $('delta-chart-wrap').innerHTML = buildDeltaSparklineSvg(traj.loops, state.activeLoop);
    if ($('loop-filmstrip')) {
      $('loop-filmstrip').innerHTML = renderLoopFilmstripHtml(
        traj.loops,
        state.activeLoop,
        traj.reversals,
        traj.expectedDepth,
      );
    }
    if ($('loop-delta-strip')) {
      $('loop-delta-strip').innerHTML = renderLoopDeltaStripHtml(traj.loops, state.activeLoop);
    }
    if ($('loop-race-wrap')) {
      $('loop-race-wrap').innerHTML = buildThoughtRaceSvg(
        traj.loops,
        state.activeLoop,
        state.raceMode,
        traj.expectedDepth,
      );
    }

    renderBoard();
  }

  function updateRuntimeBadges() {
    const modePill = $('runtime-mode-pill');
    const offlineCue = $('play-vs-offline-cue');
    if (runner.isReady) {
      const info = runner.getInfo();
      const epLabel = info.executionProvider === 'webgpu' ? 'Live WebGPU' : 'Live WASM';
      modePill.textContent = `${epLabel} \u00b7 ${info.quant || 'ONNX'}`;
      modePill.className = 'pill pill-ok';
      $('kpi-model-val').textContent = info.sourceLabel || 'Loaded ONNX';
      $('kpi-model-sub').textContent = `d=${info.dModel || '--'} \u00b7 ${info.hasHaltGate ? 'Exact HaltGate' : 'Proxy Halting'}`;
      $('kpi-latency-val').textContent = `${epLabel} Ready`;
      $('kpi-latency-sub').textContent = '100% browser-local \u00b7 $0/query';
      offlineCue?.classList.add('hidden');
    } else {
      const activeEntry = getActiveModelEntry();
      const modelMeta = activeEntry?.modelMeta || state.demosData?.model;
      const modelName = modelMeta?.name || 'LoopChess-50M';
      const shortTag = modelName.includes('1M')
        ? '1M'
        : modelName.includes('PLN')
          ? '50M-PLN'
          : '50M';
      modePill.textContent = `Offline Real-Weight Demo (${shortTag})`;
      modePill.className = 'pill pill-info';
      $('kpi-model-val').textContent = modelName;
      const paramStr =
        Number.isFinite(Number(modelMeta?.param_count)) && Number(modelMeta.param_count) > 0
          ? Number(modelMeta.param_count) < 1e6
            ? `${(Number(modelMeta.param_count) / 1e3).toFixed(0)}K params`
            : `${(Number(modelMeta.param_count) / 1e6).toFixed(2)}M params`
          : '40.82M params';
      const metricStr = modelMeta?.zero_search_bt_elo
        ? `${modelMeta.zero_search_bt_elo} BT Elo`
        : modelMeta?.deepmind_10k_r12_pct
          ? `${modelMeta.deepmind_10k_r12_pct}% 10K Puzzles @ R=12`
          : paramStr;
      const regimeStr = modelMeta?.horizon_sampling === 'pln' ? 'PLN R\u2208[4..16]' : 'Ouro Halting';
      $('kpi-model-sub').textContent = `${metricStr} \u00b7 ${regimeStr}`;
      $('kpi-latency-val').textContent = 'Precomputed Real Weights';
      $('kpi-latency-sub').textContent = 'Zero download \u00b7 Or load 0.988 MiB hosted ONNX for live play';
      offlineCue?.classList.remove('hidden');
    }
  }

  async function evaluateCurrentPosition() {
    const token = ++state.inferenceToken;
    const fen = state.board.fen();

    if (state.board.isGameOver()) {
      state.trajectory = null;
      updateDiagnosticsUI();
      return;
    }

    if (runner.isReady) {
      try {
        $('kpi-latency-val').textContent = 'Running loops…';
        const legalMoves = getLegalMovesUci(state.board);
        const traj = await runner.runTrajectory(fen, legalMoves, {
          maxLoops: state.liveMaxLoops,
          topK: 5,
        });
        if (token !== state.inferenceToken) return;
        state.trajectory = enrichTrajectorySan(traj, state.board);
        $('kpi-latency-val').textContent = `${traj.totalLatencyMs.toFixed(0)} ms (${traj.numLoops} loops)`;
        $('kpi-latency-sub').textContent = `${(traj.executionProvider || 'wasm').toUpperCase()} · ${(traj.totalLatencyMs / traj.numLoops).toFixed(1)} ms/loop`;
        updateDiagnosticsUI();
      } catch (err) {
        if (token !== state.inferenceToken) return;
        setLoaderStatus(`Inference error: ${err instanceof Error ? err.message : String(err)}`, 'error');
      }
      return;
    }

    // Offline real-weight demo lookup
    const demoMatch = findDemoByFen(fen);
    if (demoMatch) {
      state.activeDemoId = demoMatch.id;
      state.trajectory = demoMatch;
      renderDemoCards();
      updateDiagnosticsUI();
    } else {
      state.activeDemoId = null;
      state.trajectory = null;
      renderDemoCards();
      updateDiagnosticsUI();
    }
  }

  function pickFallbackLegalMove(chessInst) {
    const moves = chessInst.moves({ verbose: true });
    if (moves.length === 0) return null;
    // Prefer checkmate > capture > center development so offline fallback stays sensible
    moves.sort((a, b) => {
      const score = (m) =>
        (m.san.includes('#') ? 100 : 0) +
        (m.san.includes('+') ? 20 : 0) +
        (m.captured ? 12 : 0) +
        (['d4', 'e4', 'd5', 'e5', 'c4', 'f4', 'c5', 'f5'].includes(m.to) ? 4 : 0);
      return score(b) - score(a);
    });
    return moves[0];
  }

  async function playModelMoveNow() {
    if (state.board.isGameOver()) return;
    if (!state.trajectory && runner.isReady) {
      await evaluateCurrentPosition();
    }

    let chosenUci = null;
    let sourceDesc = '';
    if (state.trajectory?.loops?.length) {
      const idx = Math.min(Math.max(state.activeLoop - 1, 0), state.trajectory.loops.length - 1);
      chosenUci = state.trajectory.loops[idx]?.topMoves?.[0]?.uci || null;
      sourceDesc = runner.isReady
        ? `Live ${runner.executionProvider?.toUpperCase() || 'ONNX'} @ R=${state.activeLoop}`
        : `Real-Weight Demo @ R=${state.activeLoop}`;
    }

    let moved = null;
    if (chosenUci && chosenUci.length >= 4) {
      try {
        moved = state.board.move({
          from: chosenUci.slice(0, 2),
          to: chosenUci.slice(2, 4),
          promotion: chosenUci.length === 5 ? chosenUci[4] : 'q',
        });
      } catch {
        moved = null;
      }
    }

    if (!moved) {
      const fb = pickFallbackLegalMove(state.board);
      if (fb) {
        moved = state.board.move(fb);
        sourceDesc = 'Offline legal fallback (load ONNX bundle for live neural replies)';
      }
    }

    if (moved) {
      state.lastMove = { from: moved.from, to: moved.to };
      state.selectedSq = null;
      $('play-vs-status').textContent = `LoopChess played ${moved.san} (${sourceDesc}).`;
      await evaluateCurrentPosition();
    }
  }

  async function maybeTriggerOpponentReply() {
    if (!state.playVsEnabled || state.board.isGameOver()) return;
    if (state.board.turn() !== state.humanColor) {
      await playModelMoveNow();
    }
  }

  async function handleSquareClick(sq) {
    const piece = state.board.get(sq);
    if (state.selectedSq) {
      if (state.selectedSq === sq) {
        state.selectedSq = null;
        renderBoard();
        return;
      }
      try {
        const moved = state.board.move({ from: state.selectedSq, to: sq, promotion: 'q' });
        if (moved) {
          stopLoopAnimation();
          state.lastMove = { from: moved.from, to: moved.to };
          state.selectedSq = null;
          $('play-vs-status').textContent = '';
          await evaluateCurrentPosition();
          await maybeTriggerOpponentReply();
          return;
        }
      } catch {
        // Fall through to reselect
      }
    }

    if (piece && piece.color === state.board.turn()) {
      state.selectedSq = sq;
    } else {
      state.selectedSq = null;
    }
    renderBoard();
  }

  function stopLoopAnimation() {
    state.isPlayingLoops = false;
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    const btn = $('loop-play-btn');
    if (btn) btn.textContent = 'Play Loops';
  }

  function toggleLoopAnimation() {
    if (state.isPlayingLoops) {
      stopLoopAnimation();
      return;
    }
    const maxR = state.trajectory?.loops?.length || 16;
    if (state.activeLoop >= maxR) state.activeLoop = 1;
    state.isPlayingLoops = true;
    $('loop-play-btn').textContent = 'Pause';
    updateDiagnosticsUI();
    state.playTimer = setInterval(() => {
      const limit = state.trajectory?.loops?.length || 16;
      if (state.activeLoop >= limit) {
        stopLoopAnimation();
        return;
      }
      state.activeLoop += 1;
      updateDiagnosticsUI();
    }, 620);
  }

  function loadDemoPosition(posId) {
    const pos = getActiveDemoPositions().find((p) => p.id === posId);
    if (!pos) return;
    stopLoopAnimation();
    state.activeDemoId = pos.id;
    state.board = new Chess(pos.fen);
    state.selectedSq = null;
    state.lastMove = null;
    state.flipped = pos.sideToMove === 'b';
    state.activeLoop = Math.min(8, pos.numLoops || 16);
    $('play-vs-status').textContent = pos.description || '';
    if (runner.isReady) {
      evaluateCurrentPosition();
    } else {
      state.trajectory = pos;
      renderDemoModelSwitcher();
      renderDemoCards();
      updateRuntimeBadges();
      updateDiagnosticsUI();
    }
  }

  function renderDemoModelSwitcher() {
    const wrap = $('demo-model-switcher');
    if (!wrap) return;
    const models = state.demoCatalog?.models || [];
    if (models.length === 0) {
      wrap.innerHTML = '';
      return;
    }

    const pills = models.map((m) => {
      const isActive = m.id === state.activeModelId;
      return (
        `<button class="model-pill-btn${isActive ? ' active' : ''}" type="button" data-demo-model="${escapeHtml(m.id)}" aria-pressed="${String(isActive)}">` +
        `${escapeHtml(m.shortBadge)}` +
        '</button>'
      );
    });

    const has1m = models.some((m) => m.id.toLowerCase().includes('1m'));
    if (!has1m) {
      pills.push(
        '<button class="model-pill-btn is-placeholder" type="button" data-demo-model-action="open-local" title="Load an exported LoopChess-1M .onnx bundle locally">' +
          'LoopChess-1M \u00b7 26L @ R=8 (Load local .onnx)' +
          '</button>',
      );
    }

    const wireModelButtons = (container) => {
      if (!container) return;
      container.innerHTML = pills.join('');
      container.querySelectorAll('[data-demo-model]').forEach((btn) => {
        btn.addEventListener('click', () => {
          state.activeModelId = btn.dataset.demoModel;
          const positions = getActiveDemoPositions();
          const matching = positions.find((p) => p.id === state.activeDemoId) || positions[0];
          if (matching) loadDemoPosition(matching.id);
        });
      });
      container.querySelector('[data-demo-model-action="open-local"]')?.addEventListener('click', () => {
        openModelDrawerTab('local');
      });
    };
    wireModelButtons(wrap);
    wireModelButtons($('slider-model-switcher'));
  }

  function renderDemoCards() {
    const grid = $('demo-cards-grid');
    if (!grid) return;
    const positions = getActiveDemoPositions();
    if (positions.length === 0) {
      grid.innerHTML = '<p class="muted-text">No offline demos loaded.</p>';
      return;
    }

    const activeModel = getActiveModelEntry();
    const defaultModelLabel = activeModel?.name || 'LoopChess-50M';

    grid.innerHTML = positions
      .map((pos) => {
        const activeCls = pos.id === state.activeDemoId ? 'demo-card active' : 'demo-card';
        const r1 = pos.loops?.[0]?.topMoves?.[0]?.san || '--';
        const rEnd = pos.loops?.[pos.loops.length - 1]?.topMoves?.[0]?.san || '--';
        const modelLabel = pos.model_name || pos.model_id || defaultModelLabel;
        const revPill = pos.argmaxChanged
          ? `<span class="pill pill-warn">Reversal: ${escapeHtml(r1)} &rarr; ${escapeHtml(rEnd)}</span>`
          : `<span class="pill pill-ok">Steady: ${escapeHtml(rEnd)}</span>`;
        return (
          `<button class="${activeCls}" type="button" data-demo-id="${escapeHtml(pos.id)}" aria-pressed="${String(pos.id === state.activeDemoId)}">` +
          `<div class="demo-card-head"><span class="demo-card-title">${escapeHtml(pos.title)}</span><span class="demo-model-badge">${escapeHtml(modelLabel)}</span></div>` +
          `<p class="demo-card-desc">${escapeHtml(pos.category)} &middot; ${pos.sideToMove === 'b' ? 'Black' : 'White'} to move</p>` +
          `<div class="demo-card-meta">${revPill}<span>E[R]=${Number(pos.expectedDepth || 0).toFixed(2)}</span></div>` +
          '</button>'
        );
      })
      .join('');

    grid.querySelectorAll('.demo-card').forEach((btn) => {
      btn.addEventListener('click', () => loadDemoPosition(btn.dataset.demoId));
    });
  }

  function renderPresetCards() {
    const grid = $('preset-cards-grid');
    const hintBox = $('preset-export-hint');
    if (!grid) return;
    grid.innerHTML = MODEL_PRESETS.map((p) => {
      const activeCls = p.id === state.selectedPresetId ? 'preset-card active' : 'preset-card';
      const badge = p.publicHosted
        ? `<span class="pill pill-ok">Public &middot; ${escapeHtml(p.sizeHint)}</span>`
        : `<span class="pill pill-muted">Private until launch &middot; ${escapeHtml(p.sizeHint)}</span>`;
      const topoLine = `${p.n_prelude}+${p.n_core}\u00d7R+${p.n_coda} (${p.effective_layers_at_r8}L @ R=8)`;
      return (
        `<button class="${activeCls}" type="button" data-preset-id="${escapeHtml(p.id)}" aria-pressed="${String(p.id === state.selectedPresetId)}">` +
        `<div class="demo-card-head"><strong class="demo-card-title">${escapeHtml(p.label)}</strong>${badge}</div>` +
        `<span class="demo-card-desc">${escapeHtml(topoLine)} &middot; ${escapeHtml(p.description)}</span>` +
        '</button>'
      );
    }).join('');

    grid.querySelectorAll('.preset-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.selectedPresetId = btn.dataset.presetId;
        const found = MODEL_PRESETS.find((x) => x.id === state.selectedPresetId);
        if (found && found.publicHosted && found.baseUrl) {
          $('hf-url-input').value = found.baseUrl;
        }
        renderPresetCards();
      });
    });

    const selected = MODEL_PRESETS.find((x) => x.id === state.selectedPresetId) || MODEL_PRESETS[0];
    if (selected?.publicHosted && selected.baseUrl && $('hf-url-input') && !$('hf-url-input').value.trim()) {
      $('hf-url-input').value = selected.baseUrl;
    }
    if (hintBox && selected?.exportHint) {
      const lead = selected.publicHosted
        ? `Hosted live at <strong>${escapeHtml(selected.baseUrl)}</strong> (${selected.sizeHint}, ${selected.effective_layers_at_r8} eff. layers @ R=8): click <em>Load Hosted / Remote URL</em> below, or re-export locally:`
        : `Export <strong>${escapeHtml(selected.label)}</strong> locally (${selected.effective_layers_at_r8} eff. layers @ R=8), then load via <em>Load Local .onnx Folder / Files</em>:`;
      hintBox.innerHTML = `<span>${lead}</span><code>${escapeHtml(selected.exportHint)}</code>`;
    }
  }

  function setLoaderProgress(info) {
    const wrap = $('loader-progress-wrap');
    const fill = $('loader-progress-fill');
    const txt = $('loader-progress-text');
    if (!wrap || !fill || !txt) return;
    if (!info) {
      wrap.classList.add('hidden');
      return;
    }
    wrap.classList.remove('hidden');
    const pct = Math.min(Math.max(Number(info.pct) || 0, 0), 100);
    fill.style.width = `${pct}%`;
    const fileLabel = info.file ? ` (${info.file})` : '';
    txt.textContent = `${info.phase || 'loading'}${fileLabel} - ${pct}%`;
  }

  function setLoaderStatus(message, kind = '', showFallbackActions = false) {
    const el = $('loader-status');
    const fallbackBar = $('loader-fallback-actions');
    if (el) {
      el.textContent = message;
      el.className = kind === 'error' ? 'loader-status is-error' : kind === 'ok' ? 'loader-status is-ok' : 'loader-status';
    }
    if (fallbackBar) {
      fallbackBar.classList.toggle('hidden', !showFallbackActions);
    }
  }

  function switchDrawerTab(tab) {
    document.querySelectorAll('.drawer-tab-btn').forEach((btn) => {
      const active = btn.dataset.drawerTab === tab;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.drawer-panel').forEach((panel) => {
      panel.classList.toggle('active', panel.id === `drawer-panel-${tab}`);
    });
  }

  function openModelDrawerTab(tab) {
    switchDrawerTab(tab);
    $('model-source-card')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function wireEvents() {
    $('lc-flip-btn')?.addEventListener('click', () => {
      state.flipped = !state.flipped;
      renderBoard();
    });

    $('lc-undo-btn')?.addEventListener('click', async () => {
      stopLoopAnimation();
      const undone = state.board.undo();
      if (undone) {
        state.selectedSq = null;
        state.lastMove = null;
        await evaluateCurrentPosition();
      }
    });

    $('lc-reset-btn')?.addEventListener('click', async () => {
      stopLoopAnimation();
      state.board.reset();
      state.selectedSq = null;
      state.lastMove = null;
      state.flipped = false;
      $('play-vs-status').textContent = '';
      await evaluateCurrentPosition();
    });

    $('lc-fen-load-btn')?.addEventListener('click', async () => {
      const raw = $('lc-fen-input').value.trim();
      try {
        const nextBoard = new Chess(raw);
        stopLoopAnimation();
        state.board = nextBoard;
        state.selectedSq = null;
        state.lastMove = null;
        $('play-vs-status').textContent = '';
        await evaluateCurrentPosition();
      } catch (err) {
        setLoaderStatus(`Invalid FEN: ${err instanceof Error ? err.message : String(err)}`, 'error');
      }
    });

    $('lc-fen-copy-btn')?.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(state.board.fen());
        setLoaderStatus('Copied FEN to clipboard.', 'ok');
      } catch {
        setLoaderStatus('Clipboard access unavailable.', 'error');
      }
    });

    $('play-vs-checkbox')?.addEventListener('change', async (e) => {
      state.playVsEnabled = Boolean(e.target.checked);
      await maybeTriggerOpponentReply();
    });

    $('human-color-select')?.addEventListener('change', async (e) => {
      state.humanColor = e.target.value === 'b' ? 'b' : 'w';
      state.flipped = state.humanColor === 'b';
      renderBoard();
      await maybeTriggerOpponentReply();
    });

    $('model-move-now-btn')?.addEventListener('click', () => {
      playModelMoveNow();
    });

    document.querySelectorAll('[data-heat-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.heatMode = btn.dataset.heatMode;
        document.querySelectorAll('[data-heat-mode]').forEach((b) => {
          const active = b.dataset.heatMode === state.heatMode;
          b.classList.toggle('active', active);
          b.setAttribute('aria-pressed', String(active));
        });
        renderBoard();
      });
    });

    $('loop-slider')?.addEventListener('input', (e) => {
      stopLoopAnimation();
      state.activeLoop = Number.parseInt(e.target.value, 10) || 1;
      updateDiagnosticsUI();
    });

    $('loop-prev-btn')?.addEventListener('click', () => {
      stopLoopAnimation();
      state.activeLoop = Math.max(1, state.activeLoop - 1);
      updateDiagnosticsUI();
    });

    $('loop-next-btn')?.addEventListener('click', () => {
      stopLoopAnimation();
      const maxR = state.trajectory?.loops?.length || 16;
      state.activeLoop = Math.min(maxR, state.activeLoop + 1);
      updateDiagnosticsUI();
    });

    $('loop-play-btn')?.addEventListener('click', () => toggleLoopAnimation());

    $('max-loops-select')?.addEventListener('change', async (e) => {
      state.liveMaxLoops = Number.parseInt(e.target.value, 10) || 16;
      if (runner.isReady) {
        await evaluateCurrentPosition();
      }
    });

    document.querySelectorAll('.drawer-tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchDrawerTab(btn.dataset.drawerTab));
    });

    $('onboarding-watch-btn')?.addEventListener('click', () => {
      const positions = getActiveDemoPositions();
      const reversalDemo = positions.find((p) => p.argmaxChanged) || positions[0];
      if (reversalDemo && state.activeDemoId !== reversalDemo.id) {
        loadDemoPosition(reversalDemo.id);
      }
      stopLoopAnimation();
      state.activeLoop = 1;
      toggleLoopAnimation();
    });

    $('cue-load-hosted-btn')?.addEventListener('click', () => {
      const hostedPreset = MODEL_PRESETS.find((p) => p.publicHosted && p.baseUrl);
      if (hostedPreset) {
        state.selectedPresetId = hostedPreset.id;
        if ($('hf-url-input')) $('hf-url-input').value = hostedPreset.baseUrl;
        renderPresetCards();
      }
      openModelDrawerTab('url');
      $('hf-load-btn')?.click();
    });
    $('cue-load-local-btn')?.addEventListener('click', () => openModelDrawerTab('local'));
    $('cue-browse-demos-btn')?.addEventListener('click', () => openModelDrawerTab('demos'));
    $('fallback-open-local-btn')?.addEventListener('click', () => openModelDrawerTab('local'));
    $('fallback-open-demos-btn')?.addEventListener('click', () => openModelDrawerTab('demos'));

    const jumpToLoopFromEvent = (e, selector) => {
      const el = e.target?.closest?.(selector);
      if (!el) return;
      const targetR = Number.parseInt(el.dataset.loopR, 10);
      if (!Number.isInteger(targetR) || targetR < 1) return;
      stopLoopAnimation();
      const maxR = state.trajectory?.loops?.length || 16;
      state.activeLoop = Math.min(maxR, Math.max(1, targetR));
      updateDiagnosticsUI();
    };

    $('halting-chart-wrap')?.addEventListener('click', (e) => jumpToLoopFromEvent(e, '.halt-bar[data-loop-r]'));
    $('loop-filmstrip')?.addEventListener('click', (e) => jumpToLoopFromEvent(e, '.fs-cell[data-loop-r]'));
    $('loop-race-wrap')?.addEventListener('click', (e) => jumpToLoopFromEvent(e, '.race-hit[data-loop-r]'));

    document.querySelectorAll('[data-race-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.raceMode = btn.dataset.raceMode;
        document.querySelectorAll('[data-race-mode]').forEach((b) => {
          const active = b.dataset.raceMode === state.raceMode;
          b.classList.toggle('active', active);
          b.setAttribute('aria-pressed', String(active));
        });
        updateDiagnosticsUI();
      });
    });

    document.addEventListener('keydown', (e) => {
      const target = e.target;
      const tag = target?.tagName?.toLowerCase();
      if (
        tag === 'input' ||
        tag === 'textarea' ||
        tag === 'select' ||
        target?.isContentEditable ||
        target?.classList?.contains('sq')
      ) {
        return;
      }
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stopLoopAnimation();
        state.activeLoop = Math.max(1, state.activeLoop - 1);
        updateDiagnosticsUI();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stopLoopAnimation();
        const maxR = state.trajectory?.loops?.length || 16;
        state.activeLoop = Math.min(maxR, state.activeLoop + 1);
        updateDiagnosticsUI();
      } else if (e.key === ' ') {
        e.preventDefault();
        toggleLoopAnimation();
      }
    });

    $('hf-load-btn')?.addEventListener('click', async () => {
      const rawUrl = $('hf-url-input').value.trim();
      const safeUrl = sanitizeRunnerUrl(rawUrl);
      if (!safeUrl) {
        setLoaderStatus(
          'Enter a public http(s) ONNX bundle URL, or switch to "Load Local .onnx Folder / Files" / Offline Demos.',
          'error',
          true,
        );
        return;
      }
      setLoaderStatus('Fetching split ONNX bundle…', '', false);
      try {
        const preset = MODEL_PRESETS.find((p) => p.baseUrl && p.baseUrl === safeUrl);
        const info = await runner.loadFromUrl(safeUrl, {
          label: preset?.label || 'Custom WebGPU ONNX',
          onProgress: setLoaderProgress,
        });
        setLoaderProgress(null);
        updateRuntimeBadges();
        setLoaderStatus(
          `Loaded ${info.sourceLabel} via ${(info.executionProvider || 'wasm').toUpperCase()} (${info.hasHaltGate ? 'exact Ouro HaltGate' : 'convergence proxy'}).`,
          'ok',
          false,
        );
        await evaluateCurrentPosition();
      } catch (err) {
        setLoaderProgress(null);
        const msg = err instanceof Error ? err.message : String(err);
        setLoaderStatus(msg, 'error', true);
      }
    });

    $('clear-cache-btn')?.addEventListener('click', async () => {
      const ok = await clearLoopChessCache();
      setLoaderStatus(ok ? 'Cleared LoopChess IndexedDB cache.' : 'IndexedDB cache unavailable.', ok ? 'ok' : '');
    });

    async function loadLocalFilesList(files) {
      if (!files || files.length === 0) {
        setLoaderStatus(
          'Select an exported folder or webgpu_manifest.json + prelude.onnx + core_step.onnx + coda.onnx (and optional halt_gate.onnx) first.',
          'error',
          false,
        );
        return;
      }
      setLoaderStatus('Initializing local ONNX sessions…', '', false);
      try {
        const info = await runner.loadFromFiles(files, {
          onProgress: setLoaderProgress,
        });
        setLoaderProgress(null);
        updateRuntimeBadges();
        setLoaderStatus(
          `Loaded local bundle via ${(info.executionProvider || 'wasm').toUpperCase()} (${info.coreAcceptsE ? 'huginn_dory' : 'ouro_halt'}, ${info.hasHaltGate ? 'exact HaltGate' : 'proxy halting'}).`,
          'ok',
          false,
        );
        await evaluateCurrentPosition();
      } catch (err) {
        setLoaderProgress(null);
        setLoaderStatus(`Local load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', false);
      }
    }

    $('local-load-btn')?.addEventListener('click', async () => {
      const fileInput = $('local-files-input');
      const folderInput = $('local-folder-input');
      const files = fileInput?.files?.length ? fileInput.files : folderInput?.files;
      await loadLocalFilesList(files);
    });

    $('local-folder-input')?.addEventListener('change', async (e) => {
      const files = e.target?.files;
      if (files && files.length > 0) {
        await loadLocalFilesList(files);
      }
    });
  }

  async function init() {
    wireEvents();
    renderPresetCards();
    try {
      const resp = await fetch('./data/loopchess_demos.json');
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const check = validateDemosPayload(data);
      if (!check.ok) {
        throw new Error(`Invalid demo payload: ${check.errors.join('; ')}`);
      }
      state.demosData = data;
      state.demoCatalog = extractDemoModelCatalog(data);
      state.activeModelId = state.demoCatalog.defaultModelId;
      updateRuntimeBadges();
      renderDemoModelSwitcher();
      renderDemoCards();
      const firstPos = getActiveDemoPositions()[0];
      if (firstPos) loadDemoPosition(firstPos.id);
    } catch (err) {
      setLoaderStatus(
        `Could not load offline demos (${err instanceof Error ? err.message : String(err)}). You can still load a local .onnx folder or public remote ONNX URL.`,
        'error',
        true,
      );
      renderBoard();
      updateDiagnosticsUI();
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
}

if (typeof document !== 'undefined') {
  bootBrowserApp();
}
