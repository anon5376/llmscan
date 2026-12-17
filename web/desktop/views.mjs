// Result views. `renderResult` draws any JSON result; objects that match a documented shape
// (docs/APP.md) get a specialised view, everything else a generic one. All text is set as text nodes.

import { append, h } from '../dom.mjs';

const fill = (el, ...children) => { el.replaceChildren(); append(el, ...children); };
import {
  changedRows, detectView, formatNumber, heatColor, humanize, isFlat, isRecord, isScalar, matrixRange, sortRows, tableColumns,
} from './logic.mjs';

const PAGE = 200;

function cellText(key, value) {
  if (value == null) return '–';
  if (typeof value === 'number') return formatNumber(value);
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (Array.isArray(value)) return value.join(key === 'shape' ? ' × ' : ', ');
  return String(value);
}

export function table(rows, { caption } = {}) {
  const columns = tableColumns(rows);
  const view = { key: null, direction: 'asc', shown: PAGE };
  const wrap = h('div', { class: 'table-wrap' });
  const draw = () => {
    const sorted = view.key ? sortRows(rows, view.key, view.direction) : rows;
    const numeric = (key) => rows.some((r) => typeof r[key] === 'number');
    fill(wrap, 
      h('table', null,
        caption && h('caption', null, caption),
        h('thead', null, h('tr', null, columns.map((key) => h('th', {
          scope: 'col', class: numeric(key) ? 'num' : null,
          'aria-sort': view.key === key ? (view.direction === 'asc' ? 'ascending' : 'descending') : null,
        }, h('button', {
          type: 'button', class: 'sort',
          onclick: () => {
            view.direction = view.key === key && view.direction === 'asc' ? 'desc' : 'asc';
            view.key = key;
            draw();
          },
        }, humanize(key), view.key === key ? (view.direction === 'asc' ? ' ▲' : ' ▼') : ''))))),
        h('tbody', null, sorted.slice(0, view.shown).map((row) => h('tr', null,
          columns.map((key) => h('td', { class: typeof row[key] === 'number' ? 'num' : key === 'name' ? 'mono' : null }, cellText(key, row[key]))))))),
      sorted.length > view.shown && h('p', { class: 'more' },
        `Showing ${view.shown.toLocaleString('en-US')} of ${sorted.length.toLocaleString('en-US')} rows. `,
        h('button', { type: 'button', class: 'link', onclick: () => { view.shown += PAGE; draw(); } }, 'Show more')),
    );
  };
  draw();
  return wrap;
}

/** A matrix as coloured cells on a canvas, with a readout of the cell under the pointer. */
export function heatmap({ title, values, x_labels: xs = [], y_labels: ys = [], x_title: xTitle, y_title: yTitle }) {
  const rows = values.length;
  const cols = Math.max(...values.map((r) => r.length));
  const range = matrixRange(values);
  const cell = Math.max(2, Math.min(28, Math.floor(640 / cols)));
  const cellH = Math.max(2, Math.min(28, Math.floor(480 / rows), cell * 4));
  const canvas = h('canvas', {
    class: 'heat', width: cols * cell, height: rows * cellH, role: 'img',
    'aria-label': `${title ?? 'Heatmap'}: ${rows} by ${cols} values from ${formatNumber(range.min)} to ${formatNumber(range.max)}`,
  });
  const ctx = canvas.getContext('2d');
  if (ctx) {
    values.forEach((row, i) => row.forEach((v, j) => {
      ctx.fillStyle = `rgb(${heatColor(v, range).join(',')})`;
      ctx.fillRect(j * cell, i * cellH, cell, cellH);
    }));
  }
  const readout = h('p', { class: 'readout', role: 'status' }, 'Point at a cell to read its value.');
  const at = (event) => {
    const box = canvas.getBoundingClientRect();
    const i = Math.min(rows - 1, Math.max(0, Math.floor(((event.clientY - box.top) / box.height) * rows)));
    const j = Math.min(cols - 1, Math.max(0, Math.floor(((event.clientX - box.left) / box.width) * cols)));
    readout.textContent = `${ys[i] ?? `row ${i}`} · ${xs[j] ?? `column ${j}`}: ${formatNumber(values[i][j])}`;
  };
  canvas.addEventListener('pointermove', at);
  canvas.addEventListener('pointerdown', at);
  const swatch = (v) => h('span', { class: 'swatch', style: { background: `rgb(${heatColor(v, range).join(',')})` } });
  return h('figure', { class: 'heatmap' },
    title && h('figcaption', null, title),
    h('div', { class: 'heat-frame' },
      yTitle && h('span', { class: 'axis-y' }, yTitle),
      h('div', { class: 'heat-scroll' }, canvas)),
    xTitle && h('p', { class: 'axis-x' }, xTitle),
    h('p', { class: 'legend' }, swatch(range.min), formatNumber(range.min), h('span', { class: 'legend-gap' }), swatch(range.max), formatNumber(range.max),
      h('span', { class: 'legend-size' }, `${rows} × ${cols}`)),
    readout);
}

/** Attention weights between tokens: one heatmap, with a chooser when several layers or heads are given. */
export function attention({ tokens, maps, weights, title }) {
  const all = maps ?? [{ weights }];
  const label = (m, i) => [m.layer != null && `layer ${m.layer}`, m.head != null && `head ${m.head}`, m.label].filter(Boolean).join(', ') || `map ${i + 1}`;
  const slot = h('div');
  const show = (i) => fill(slot, heatmap({
    title: all.length > 1 ? null : title, values: all[i].weights, x_labels: tokens, y_labels: tokens, x_title: 'attends to', y_title: 'token',
  }));
  show(0);
  return h('div', { class: 'attention' },
    h('p', { class: 'tokens' }, tokens.map((t) => h('span', { class: 'token' }, t))),
    all.length > 1 && h('label', { class: 'inline-field' }, 'Show ',
      h('select', { onchange: (event) => show(Number(event.target.value)) }, all.map((m, i) => h('option', { value: i }, label(m, i))))),
    slot);
}

/** Before and after answers to the same prompts, side by side. */
export function answers({ items }) {
  return h('div', { class: 'answers' }, items.map((item) => {
    const same = item.before === item.after;
    return h('section', { class: 'answer' },
      h('p', { class: 'prompt' }, item.label && h('span', { class: 'tag' }, item.label), String(item.prompt ?? '')),
      h('div', { class: 'pair' },
        h('div', null, h('h5', null, 'Before'), h('p', { class: 'said' }, String(item.before ?? ''))),
        h('div', null, h('h5', null, 'After', same && h('span', { class: 'tag' }, 'unchanged')), h('p', { class: 'said' }, String(item.after ?? '')))));
  }));
}

const VERDICTS = {
  'watermark-evidence': 'Evidence of embedded information',
  'no-evidence': 'No evidence found by this method',
  'insufficient-evidence': 'Not enough evidence to say',
};

/** A watermark `Evidence`: what was measured, how sure, and what else could explain it. Never "clean". */
export function evidence(e) {
  const list = (title, items) => Array.isArray(items) && items.length > 0 && h('div', null, h('h5', null, title), h('ul', { class: 'bullets' }, items.map((x) => h('li', null, String(x)))));
  const located = isRecord(e.localization) ? Object.entries(e.localization).map(([name, score]) => ({ name, score })) : [];
  return h('div', { class: 'evidence', 'data-verdict': e.verdict },
    h('p', { class: 'verdict' }, VERDICTS[e.verdict] ?? e.verdict),
    h('dl', { class: 'facts' },
      h('dt', null, 'Method'), h('dd', null, `${e.method}${e.version ? ` (version ${e.version})` : ''}`),
      h('dt', null, 'Score'), h('dd', null, formatNumber(e.score)),
      e.p_value != null && [h('dt', null, 'p-value'), h('dd', null, formatNumber(e.p_value))],
      h('dt', null, 'Confidence'), h('dd', null, e.confidence != null ? formatNumber(e.confidence) : 'not calibrated')),
    list('Findings', e.findings), list('Other explanations not ruled out', e.alternatives), list('Assumptions', e.assumptions),
    located.length > 0 && [h('h5', null, 'Where'), table(sortRows(located, 'score', 'desc'))],
    h('p', { class: 'small' }, 'A result from one method is evidence, not proof. It cannot show that a model has no watermark.'));
}

function special(value) {
  switch (detectView(value)) {
    case 'heatmap': return heatmap(value);
    case 'attention': return attention(value);
    case 'answers': return answers(value);
    case 'tensor_diff': return value.tensors.length ? table(value.tensors) : h('p', { class: 'small' }, 'No tensors.');
    case 'table': return table(Array.isArray(value) ? value : value.rows);
    case 'evidence': return evidence(value);
    default: return null;
  }
}

function scalarText(value) {
  if (value === null) return '–';
  if (typeof value === 'number') return formatNumber(value);
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  return value;
}

function generic(value, depth) {
  if (isScalar(value)) return h('p', null, scalarText(value));
  if (Array.isArray(value)) {
    if (!value.length) return h('p', { class: 'small' }, 'None.');
    if (value.every(isScalar)) {
      return value.length <= 30
        ? h('ul', { class: 'bullets' }, value.map((v) => h('li', null, scalarText(v))))
        : table(value.map((v, i) => ({ '#': i + 1, value: v })));
    }
    return depth > 4 ? raw(value) : h('div', { class: 'stack' }, value.slice(0, 50).map((v) => render(v, depth + 1)),
      value.length > 50 && h('p', { class: 'small' }, `${value.length - 50} more not shown; see the raw result.`));
  }
  const entries = Object.entries(value).filter(([key]) => key !== 'view');
  const facts = entries.filter(([, v]) => isFlat(v) && !(Array.isArray(v) && v.length === 0));
  const parts = entries.filter(([, v]) => !isFlat(v));
  const changed = changedRows(value);
  return h('div', { class: 'stack' },
    facts.length > 0 && h('dl', { class: 'facts' }, facts.map(([key, v]) => [h('dt', null, humanize(key)),
      h('dd', null, Array.isArray(v) ? v.map(scalarText).join(key === 'shape' ? ' × ' : ', ') : scalarText(v))])),
    changed && h('section', null, h('h4', null, `Tensors changed (${changed.length})`), changed.length ? table(changed) : h('p', { class: 'small' }, 'No tensor would change.')),
    parts.filter(([key, v]) => !(changed && (key === 'changed' || (isRecord(v) && changed.length && changed[0][key] !== undefined))))
      .map(([key, v]) => h('section', null, h('h4', null, humanize(key)), depth > 4 ? raw(v) : render(v, depth + 1))));
}

function raw(value) {
  return h('pre', { class: 'raw' }, JSON.stringify(value, null, 2));
}

function render(value, depth = 0) {
  return special(value) ?? generic(value, depth);
}

/** The whole result of a run, with the raw JSON one click away. */
export function renderResult(value) {
  const text = JSON.stringify(value, null, 2) ?? 'null';
  const copy = h('button', { type: 'button', class: 'link' }, 'Copy');
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(text); copy.textContent = 'Copied'; } catch { copy.textContent = 'Select the text to copy it'; }
  });
  return h('div', { class: 'result-body' },
    render(value),
    h('details', { class: 'rawbox' }, h('summary', null, 'Raw result (JSON)'), copy,
      h('pre', { class: 'raw' }, text.length > 200000 ? `${text.slice(0, 200000)}\n… (truncated)` : text)));
}
