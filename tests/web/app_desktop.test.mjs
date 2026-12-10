// The desktop app's pure helpers (web/desktop/logic.mjs): forms from Param metadata, result-shape detection.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  actionList, changedRows, detectView, formatBytes, formatCount, formatDuration, formatNumber, heatColor, humanize,
  initialValues, matrixRange, modelParam, progressText, readParams, sortRows, splitParams, suggestOutput, tableColumns,
} from '../../web/desktop/logic.mjs';

const P = (name, type, extra = {}) => ({ name, type, help: '', default: null, required: false, choices: null, minimum: null, maximum: null, advanced: false, ...extra });
const edit = {
  name: 'modify.scale', group: 'modify', writes: true, params: [
    P('model', 'path', { required: true }), P('out', 'path'), P('factor', 'float', { default: 0.5, minimum: -10, maximum: 10 }),
    P('layers', 'int', { advanced: true }), P('mode', 'choice', { default: 'a', choices: ['a', 'b'] }),
    P('dry_run', 'bool', { default: false }), P('notes', 'json', { advanced: true }), P('verbose', 'bool', { default: true, advanced: true }),
  ],
};

test('names read as labels', () => {
  assert.equal(humanize('dry_run'), 'Dry run');
  assert.equal(humanize('inspect.summary'), 'Summary');
});

test('registry groups map to actions; unclaimed groups appear under More', () => {
  const actions = [{ id: 'inspect', label: 'Inspect', groups: ['inspect'] }, { id: 'modify', label: 'Modify', groups: ['modify', 'patch'] }];
  const ops = [{ name: 'inspect.summary', group: 'inspect' }, { name: 'patch.x', group: 'patch' }, { name: 'future.y', group: 'future' }];
  const list = actionList(actions, ops);
  assert.deepEqual(list.map((a) => [a.id, a.operations.map((o) => o.name)]), [['inspect', ['inspect.summary']], ['modify', ['patch.x']], ['more', ['future.y']]]);
  assert.equal(actionList(actions, ops.slice(0, 2)).length, 2);
});

test('advanced params and the dry-run switch leave the basic form', () => {
  const { basic, advanced, dryRun } = splitParams(edit);
  assert.deepEqual(basic.map((p) => p.name), ['model', 'out', 'factor', 'mode']);
  assert.deepEqual(advanced.map((p) => p.name), ['layers', 'notes', 'verbose']);
  assert.equal(dryRun.name, 'dry_run');
  // an operation that does not write keeps a dry_run flag as an ordinary checkbox
  assert.equal(splitParams({ ...edit, writes: false }).dryRun, null);
});

test('the open model fills the model field', () => {
  assert.equal(modelParam(edit).name, 'model');
  assert.equal(modelParam({ params: [P('out', 'path'), P('left', 'path', { required: true })] }).name, 'left');
  assert.equal(modelParam({ params: [P('out', 'path')] }), null);
  const v = initialValues(edit, '/m/x');
  assert.deepEqual(v, { model: '/m/x', out: '', factor: '0.5', layers: '', mode: 'a', dry_run: false, notes: '', verbose: true });
});

test('field text becomes typed params, with a message per bad field', () => {
  const values = { ...initialValues(edit, '/m/x'), layers: '3', notes: '{"a": [1]}' };
  assert.deepEqual(readParams(edit, values, { dryRun: true }), {
    params: { model: '/m/x', factor: 0.5, layers: 3, mode: 'a', dry_run: true, notes: { a: [1] }, verbose: true }, errors: {},
  });
  assert.equal(readParams(edit, values, { dryRun: false }).params.dry_run, false);
  const bad = readParams(edit, { ...values, model: ' ', factor: '11', layers: '1.5', mode: 'z', notes: '{' });
  assert.deepEqual(bad.errors, { model: 'Needed.', factor: 'Must be at most 10.', layers: 'Enter a whole number.', mode: 'Choose one of the listed values.', notes: 'This is not valid JSON.' });
  assert.equal(readParams(edit, { ...values, factor: 'x' }).errors.factor, 'Enter a number.');
  assert.equal(readParams(edit, { ...values, factor: '-11' }).errors.factor, 'Must be at least -10.');
});

test('a suggested output is never the model itself', () => {
  assert.equal(suggestOutput('/m/SmolLM2-135M', 'modify.scale'), '/m/SmolLM2-135M-scale');
  assert.equal(suggestOutput('/m/SmolLM2-135M/', 'modify.scale'), '/m/SmolLM2-135M-scale');
  assert.equal(suggestOutput('/m/a.safetensors', 'merge.slerp'), '/m/a-slerp.safetensors');
  assert.equal(suggestOutput('C:\\m\\a.gguf', 'x.y', '\\'), 'C:\\m\\a-y.gguf');
  assert.equal(suggestOutput(`/hub/snapshots/${'a'.repeat(40)}`, 'x.scale'), '/hub/snapshots/model-scale');
  assert.equal(suggestOutput('a.safetensors', 'x.y'), './a-y.safetensors');
});

test('numbers read plainly', () => {
  assert.equal(formatBytes(269030016), '269 MB');
  assert.equal(formatBytes(1536), '1.5 KB');
  assert.equal(formatBytes(12), '12 bytes');
  assert.equal(formatBytes(null), 'unknown');
  assert.equal(formatCount(134515008), '135 million');
  assert.equal(formatCount(7_240_000_000), '7.24 billion');
  assert.equal(formatCount(1234), '1,234');
  assert.equal(formatDuration(5), '5 s');
  assert.equal(formatDuration(125), '2 min 05 s');
  assert.equal(formatDuration(3725), '1 h 02 min');
  assert.equal(formatNumber(0.000012345), '1.234e-5');
  assert.equal(formatNumber(0.123456), '0.1235');
  assert.equal(formatNumber(null), '–');
});

test('progress never invents a percentage', () => {
  assert.equal(progressText({ state: 'running', fraction: null, message: '', elapsed_seconds: 3, eta_seconds: null }), 'Working… · 3 s elapsed');
  assert.equal(progressText({ state: 'running', fraction: 0.257, message: 'tensor 3 of 12', elapsed_seconds: 10, eta_seconds: 29 }),
    '25% · tensor 3 of 12 · 10 s elapsed · about 29 s left');
  assert.match(progressText({ state: 'running', fraction: 0.5, message: '', elapsed_seconds: 1, eta_seconds: 1, cancel_requested: true }), /^Stopping…/);
});

test('documented result shapes are recognised; malformed ones fall back to the generic view', () => {
  assert.equal(detectView({ view: 'heatmap', values: [[1, 2], [3, null]] }), 'heatmap');
  assert.equal(detectView({ view: 'heatmap', values: [['a']] }), null);
  assert.equal(detectView({ view: 'heatmap', values: [] }), null);
  assert.equal(detectView({ view: 'attention', tokens: ['a'], weights: [[1]] }), 'attention');
  assert.equal(detectView({ view: 'attention', tokens: ['a'], maps: [{ layer: 0, head: 0, weights: [[1]] }] }), 'attention');
  assert.equal(detectView({ view: 'attention', tokens: ['a'], maps: [] }), null);
  assert.equal(detectView({ view: 'answers', items: [{ prompt: 'p', before: 'a', after: 'b' }] }), 'answers');
  assert.equal(detectView({ view: 'tensor_diff', tensors: [{ name: 'w' }] }), 'tensor_diff');
  assert.equal(detectView({ view: 'tensor_diff', tensors: 'w' }), null);
  assert.equal(detectView({ view: 'table', rows: [{ a: 1 }] }), 'table');
  assert.equal(detectView({ method: 'm', verdict: 'insufficient-evidence', score: 0.1 }), 'evidence');
  assert.equal(detectView([{ a: 1, b: 'x' }, { a: 2 }]), 'table');
  assert.equal(detectView([{ a: { deep: 1 } }]), null);
  assert.equal(detectView({ view: 'something-new', x: 1 }), null);
  assert.equal(detectView('text'), null);
});

test('tables', () => {
  const rows = [{ name: 'b', n: 2 }, { name: 'a', n: null, extra: 1 }, { name: 'c10', n: 10 }, { name: 'c9', n: 1 }];
  assert.deepEqual(tableColumns(rows), ['name', 'n', 'extra']);
  assert.deepEqual(sortRows(rows, 'n', 'desc').map((r) => r.n), [10, 2, 1, null]);
  assert.deepEqual(sortRows(rows, 'n', 'asc').map((r) => r.n), [1, 2, 10, null]);
  assert.deepEqual(sortRows(rows, 'name', 'asc').map((r) => r.name), ['a', 'b', 'c9', 'c10']);
  assert.equal(rows[0].name, 'b');
});

test('an edit result lists its changed tensors with their numbers', () => {
  assert.deepEqual(changedRows({ changed: ['a', 'b'], max_abs_change: { a: 0.5 }, recipe: { x: 1 }, output: '/o' }),
    [{ name: 'a', max_abs_change: 0.5 }, { name: 'b', max_abs_change: null }]);
  assert.equal(changedRows({ changed: 3 }), null);
});

test('heatmap colours', () => {
  assert.deepEqual(matrixRange([[1, null], [-2, NaN]]), { min: -2, max: 1 });
  assert.deepEqual(matrixRange([[null]]), { min: 0, max: 0 });
  assert.deepEqual(heatColor(0, { min: -1, max: 1 }), [255, 255, 255]);
  assert.deepEqual(heatColor(1, { min: -1, max: 1 }), [28, 92, 171]);
  assert.deepEqual(heatColor(-1, { min: -1, max: 1 }), [235, 104, 52]);
  assert.deepEqual(heatColor(0, { min: 0, max: 1 }), [255, 255, 255]);
  assert.deepEqual(heatColor(null, { min: 0, max: 1 }), [225, 224, 217]);
});
