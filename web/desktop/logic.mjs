// Pure helpers for the desktop app: no DOM, so they run under Node in tests/web/app_desktop.test.mjs.

const OUTPUT_NAMES = ['out', 'output', 'out_dir', 'output_dir', 'dest', 'destination', 'out_path', 'output_path', 'save'];
const MODEL_NAMES = ['model', 'source', 'base', 'checkpoint', 'input', 'path'];

export const isOutputParam = (p) => p.type === 'path' && OUTPUT_NAMES.includes(p.name);
export const isDryRunParam = (p) => p.type === 'bool' && p.name === 'dry_run';

/** "dry_run" -> "Dry run"; "inspect.summary" -> "Summary". */
export function humanize(name) {
  const words = String(name).split('.').pop().replace(/[_-]+/g, ' ').trim();
  return words ? words[0].toUpperCase() + words.slice(1) : '';
}

/** The parameter the open model fills in: a conventional name first, else the first required input path. */
export function modelParam(op) {
  const paths = op.params.filter((p) => p.type === 'path' && !isOutputParam(p));
  for (const name of MODEL_NAMES) {
    const hit = paths.find((p) => p.name === name);
    if (hit) return hit;
  }
  return paths.find((p) => p.required) ?? null;
}

/** Each action with the operations of its registry groups; groups no action claims go under "More". */
export function actionList(actions, operations) {
  const claimed = new Set(actions.flatMap((a) => a.groups));
  const out = actions.map((a) => ({ ...a, operations: operations.filter((op) => a.groups.includes(op.group)) }));
  const rest = operations.filter((op) => !claimed.has(op.group));
  if (rest.length) out.push({ id: 'more', label: 'More', groups: [...new Set(rest.map((op) => op.group))], hint: 'Other operations.', operations: rest });
  return out;
}

export function splitParams(op) {
  const dryRun = op.writes ? op.params.find(isDryRunParam) ?? null : null;
  const shown = op.params.filter((p) => p !== dryRun);
  return { basic: shown.filter((p) => !p.advanced), advanced: shown.filter((p) => p.advanced), dryRun };
}

/** What each field starts as: text for text-like fields, a boolean for checkboxes. */
export function initialValues(op, modelPath = '') {
  const values = {};
  const fill = modelPath ? modelParam(op) : null;
  for (const p of op.params) {
    if (p.type === 'bool') values[p.name] = p.default === true;
    else if (p === fill) values[p.name] = modelPath;
    else if (p.default == null) values[p.name] = '';
    else values[p.name] = p.type === 'json' ? JSON.stringify(p.default) : String(p.default);
  }
  return values;
}

/** Field values -> the params object the registry validates, plus a message for each field that cannot be sent. */
export function readParams(op, values, { dryRun } = {}) {
  const params = {};
  const errors = {};
  for (const p of op.params) {
    if (isDryRunParam(p) && op.writes && dryRun !== undefined) { params[p.name] = dryRun; continue; }
    const raw = values[p.name];
    if (p.type === 'bool') { params[p.name] = raw === true; continue; }
    const text = String(raw ?? '').trim();
    if (text === '') {
      if (p.required) errors[p.name] = 'Needed.';
      continue;
    }
    if (p.type === 'int' || p.type === 'float') {
      const n = Number(text);
      if (!Number.isFinite(n) || (p.type === 'int' && !Number.isInteger(n))) errors[p.name] = p.type === 'int' ? 'Enter a whole number.' : 'Enter a number.';
      else if (p.minimum != null && n < p.minimum) errors[p.name] = `Must be at least ${p.minimum}.`;
      else if (p.maximum != null && n > p.maximum) errors[p.name] = `Must be at most ${p.maximum}.`;
      else params[p.name] = n;
    } else if (p.type === 'json') {
      try { params[p.name] = JSON.parse(text); } catch { errors[p.name] = 'This is not valid JSON.'; }
    } else if (p.type === 'choice' && !p.choices.includes(text)) {
      errors[p.name] = 'Choose one of the listed values.';
    } else params[p.name] = text;
  }
  return { params, errors };
}

/** A new path beside the model for the result of `opName`; never the model itself. */
export function suggestOutput(modelPath, opName, separator = '/') {
  const trimmed = modelPath.replace(/[\\/]+$/, '');
  const cut = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  const folder = trimmed.slice(0, cut + 1);
  const name = trimmed.slice(cut + 1);
  const ext = /\.(safetensors|gguf)$/i.exec(name)?.[0] ?? '';
  const verb = opName.split('.').pop().replace(/[^A-Za-z0-9]+/g, '-');
  // an HF cache snapshot is named by a hash and must not be written into: fall back to a plain name
  const stem = /^[0-9a-f]{40}$/.test(name) ? 'model' : name.slice(0, name.length - ext.length);
  return `${folder || `.${separator}`}${stem}-${verb}${ext}`;
}

export function formatBytes(n) {
  if (n == null || !Number.isFinite(n)) return 'unknown';
  const units = ['bytes', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1000 && i < units.length - 1) { n /= 1000; i += 1; }
  return `${i === 0 || n >= 100 ? Math.round(n) : n.toFixed(1)} ${units[i]}`;
}

export function formatCount(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 1 : 2)} billion`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)} million`;
  return n.toLocaleString('en-US');
}

export function formatDuration(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '';
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, '0')} s`;
  return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, '0')} min`;
}

export function formatNumber(n) {
  if (typeof n !== 'number' || !Number.isFinite(n)) return '–';
  if (Number.isInteger(n)) return Math.abs(n) >= 1e15 ? n.toExponential(3) : n.toLocaleString('en-US');
  const a = Math.abs(n);
  return a !== 0 && (a < 1e-3 || a >= 1e6) ? n.toExponential(3) : String(Number(n.toPrecision(4)));
}

/** What the progress line says. A run that has not reported a fraction has no percentage to show. */
export function progressText(job) {
  const parts = [];
  if (job.cancel_requested && job.state === 'running') parts.push('Stopping…');
  else if (job.fraction != null) parts.push(`${Math.floor(job.fraction * 100)}%`);
  else parts.push('Working…');
  if (job.message) parts.push(job.message);
  parts.push(`${formatDuration(job.elapsed_seconds)} elapsed`);
  if (job.eta_seconds != null) parts.push(`about ${formatDuration(job.eta_seconds)} left`);
  return parts.join(' · ');
}

const isScalar = (v) => v === null || ['string', 'number', 'boolean'].includes(typeof v);
const isFlat = (v) => isScalar(v) || (Array.isArray(v) && v.length <= 8 && v.every(isScalar));
const isRecord = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const isMatrix = (v) => Array.isArray(v) && v.length > 0 && v.every((row) => Array.isArray(row) && row.every((x) => x === null || typeof x === 'number'));

/**
 * Which specialised view draws `value`, or null for the generic one. An explicit `view` key wins when its
 * data has the documented shape (docs/APP.md); a few shapes llmscan already produces are recognised without it.
 */
export function detectView(value) {
  if (Array.isArray(value)) {
    return value.length > 0 && value.every((row) => isRecord(row) && Object.values(row).every(isFlat)) ? 'table' : null;
  }
  if (!isRecord(value)) return null;
  switch (value.view) {
    case 'heatmap': return isMatrix(value.values) ? 'heatmap' : null;
    case 'attention': return Array.isArray(value.tokens) && ((Array.isArray(value.maps) && value.maps.length > 0 && value.maps.every((m) => isMatrix(m?.weights))) || isMatrix(value.weights)) ? 'attention' : null;
    case 'answers': return Array.isArray(value.items) && value.items.every(isRecord) ? 'answers' : null;
    case 'tensor_diff': return Array.isArray(value.tensors) && value.tensors.every(isRecord) ? 'tensor_diff' : null;
    case 'table': return Array.isArray(value.rows) && value.rows.every(isRecord) ? 'table' : null;
    default:
  }
  if (typeof value.verdict === 'string' && typeof value.method === 'string' && 'score' in value) return 'evidence';
  return null;
}

/** Column keys of a table, in first-seen order. */
export function tableColumns(rows, limit = 12) {
  const keys = [];
  for (const row of rows) for (const key of Object.keys(row)) if (!keys.includes(key)) keys.push(key);
  return keys.slice(0, limit);
}

export function sortRows(rows, key, direction) {
  const sign = direction === 'desc' ? -1 : 1;
  const rank = (v) => (v == null ? 2 : typeof v === 'number' ? 0 : 1);
  return [...rows].sort((a, b) => {
    const [x, y] = [a[key], b[key]];
    if (rank(x) !== rank(y)) return rank(x) - rank(y); // missing values last in both directions
    if (typeof x === 'number') return sign * (x - y);
    return sign * String(x).localeCompare(String(y), 'en', { numeric: true });
  });
}

/** Rows for the tensors an edit changes: `changed` names joined with any per-tensor number maps beside them. */
export function changedRows(result) {
  if (!isRecord(result) || !Array.isArray(result.changed) || !result.changed.every((n) => typeof n === 'string')) return null;
  const maps = Object.entries(result).filter(([, v]) => isRecord(v) && result.changed.some((n) => typeof v[n] === 'number'));
  return result.changed.map((name) => ({ name, ...Object.fromEntries(maps.map(([key, map]) => [key, map[name] ?? null])) }));
}

export function matrixRange(values) {
  let min = Infinity;
  let max = -Infinity;
  for (const row of values) for (const v of row) if (v != null && Number.isFinite(v)) { if (v < min) min = v; if (v > max) max = v; }
  return min === Infinity ? { min: 0, max: 0 } : { min, max };
}

const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
const WHITE = [255, 255, 255];
const BLUE = [28, 92, 171];
const ORANGE = [235, 104, 52];

/** Cell colour: white to blue for one-sided data, orange / white / blue around zero for signed data. */
export function heatColor(v, { min, max }) {
  if (v == null || !Number.isFinite(v)) return [225, 224, 217];
  if (min < 0 && max > 0) {
    const scale = Math.max(-min, max);
    return v < 0 ? mix(WHITE, ORANGE, Math.min(1, -v / scale)) : mix(WHITE, BLUE, Math.min(1, v / scale));
  }
  if (max === min) return mix(WHITE, BLUE, 0.5);
  return max <= 0 ? mix(WHITE, ORANGE, (max - v) / (max - min)) : mix(WHITE, BLUE, (v - min) / (max - min));
}

export { isRecord, isScalar, isFlat };
