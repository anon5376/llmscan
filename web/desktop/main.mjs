// llmscan desktop app. Open a model, choose what to do, set a few controls, preview, apply, export.
// Every screen is generated from the operation registry (api `state`), so a new operation needs no UI code.

import { append, h } from '../dom.mjs';

const fill = (el, ...children) => { el.replaceChildren(); append(el, ...children); };
import { api, token } from './api.mjs';
import { choosePath } from './chooser.mjs';
import {
  actionList, formatBytes, formatCount, formatDuration, humanize, initialValues, isOutputParam, modelParam, progressText,
  readParams, splitParams, suggestOutput,
} from './logic.mjs';
import { renderResult } from './views.mjs';

const main = document.getElementById('main');
const nav = document.getElementById('actions');
const modelBox = document.getElementById('model');
const RECENT = 'llmscan-recent';

const state = {
  info: null, // api `state`
  actions: [], // the ten actions with their operations
  action: null, // id of the action on screen, or null for the start screen
  chosen: {}, // action id -> operation name
  forms: {}, // operation name -> { values, advanced, showErrors, job, previewKey, estimate }
  model: null, // { path, facts, error }
  stopped: false,
};

const opByName = (name) => state.info.operations.find((op) => op.name === name);
const separator = () => state.info.system.separator;
const leaf = (path) => path.replace(/[\\/]+$/, '').split(/[\\/]/).slice(-1)[0] || path;

function recent() {
  try { return JSON.parse(localStorage.getItem(RECENT) ?? '[]').filter((p) => typeof p === 'string'); } catch { return []; }
}

function formFor(op) {
  state.forms[op.name] ??= { values: initialValues(op, state.model?.path ?? ''), advanced: false, showErrors: false, job: null, previewKey: null, estimate: null };
  const form = state.forms[op.name];
  const out = op.params.find(isOutputParam);
  const source = modelParam(op);
  if (out && source && !form.values[out.name] && form.values[source.name]) form.values[out.name] = suggestOutput(form.values[source.name], op.name, separator());
  return form;
}

// ------------------------------------------------------------------ jobs

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

/** Start an operation and follow it to the end, calling `onUpdate` with every status. Never throws. */
async function runJob(operation, params, onUpdate) {
  let job;
  try {
    job = await api('jobs', { operation, params });
    onUpdate(job);
    while (job.state === 'running') {
      await sleep(job.elapsed_seconds > 30 ? 1000 : 250);
      job = await api(`jobs/${job.id}`);
      onUpdate(job);
    }
  } catch (error) {
    job = { ...(job ?? { operation, params }), state: 'failed', error: { kind: 'request', message: error.message } };
    onUpdate(job);
  }
  return job;
}

// ------------------------------------------------------------------ model

async function openModel(path) {
  const previous = state.model?.path;
  state.model = { path, facts: null, error: null };
  localStorage.setItem(RECENT, JSON.stringify([path, ...recent().filter((p) => p !== path)].slice(0, 5)));
  for (const [name, form] of Object.entries(state.forms)) {
    const op = opByName(name);
    const param = modelParam(op);
    if (!param || (form.values[param.name] && form.values[param.name] !== previous)) continue;
    const out = op.params.find(isOutputParam);
    if (out && previous && form.values[out.name] === suggestOutput(previous, op.name, separator())) form.values[out.name] = '';
    form.values[param.name] = path;
    form.previewKey = null;
  }
  render();
  const model = state.model;
  const job = await runJob('inspect.summary', { model: path }, () => {});
  if (state.model !== model) return;
  if (job.state === 'done') model.facts = job.result;
  else model.error = job.error?.message ?? 'This model could not be read.';
  renderModel();
  if (state.action === null) renderMain();
}

async function pickModel() {
  const path = await choosePath({
    title: 'Open a model', start: state.model?.path ?? '', nativeDialog: state.info.native_dialog, separator: separator(),
  });
  if (path) openModel(path);
}

function renderModel() {
  const m = state.model;
  if (!m) {
    fill(modelBox, h('span', { class: 'model-none' }, 'No model open'), h('button', { type: 'button', class: 'button', onclick: pickModel }, 'Open a model…'));
    return;
  }
  const f = m.facts;
  const facts = m.error ? m.error
    : f ? `${f.tensors.toLocaleString('en-US')} tensors · ${formatCount(f.parameters)} parameters · ${formatBytes(f.bytes)} · ${Object.keys(f.dtypes).join(', ')}`
      : 'Reading…';
  fill(modelBox, 
    h('span', { class: 'model-name', title: m.path }, leaf(m.path)),
    h('span', { class: 'model-facts', id: 'model-facts', role: 'status' }, facts),
    h('button', { type: 'button', class: 'button', onclick: pickModel }, 'Open another…'));
}

// ------------------------------------------------------------------ navigation

function renderNav() {
  fill(nav, 
    state.actions.map((a) => h('button', {
      type: 'button', 'data-action': a.id, class: a.operations.length ? null : 'empty', 'aria-current': String(state.action === a.id),
      onclick: () => { state.action = a.id; render(); main.focus(); },
    }, a.label)),
    state.info.can_quit && h('p', { class: 'small quit' }, h('button', { type: 'button', class: 'link', onclick: quit }, 'Quit llmscan')));
}

async function quit() {
  try { await api('quit', {}); } catch { /* already gone */ }
  state.stopped = true;
  fill(nav);
  fill(modelBox);
  fill(main, h('div', { class: 'welcome' }, h('h1', null, 'llmscan has stopped'), h('p', null, 'You can close this window.')));
}

function renderStart() {
  if (!state.model) {
    const list = recent();
    fill(main, h('div', { class: 'welcome' },
      h('h1', null, 'Open a model to begin'),
      h('p', null, 'Choose a model folder, a .safetensors file or a .gguf file on this computer. Nothing is uploaded.'),
      h('button', { type: 'button', class: 'button primary', onclick: pickModel }, 'Open a model…'),
      list.length > 0 && h('div', { class: 'recent' }, h('h5', null, 'Recent'),
        h('ul', null, list.map((path) => h('li', null, h('button', { type: 'button', class: 'link mono', onclick: () => openModel(path) }, path)))))));
    return;
  }
  fill(main, 
    h('h1', null, 'What would you like to do?'),
    h('p', { class: 'hint mono' }, state.model.path),
    h('div', { class: 'ops' }, state.actions.filter((a) => a.operations.length).map((a) => h('button', {
      type: 'button', class: 'op', onclick: () => { state.action = a.id; render(); main.focus(); },
    }, h('span', null, h('span', { class: 'op-name' }, a.label), h('span', { class: 'op-summary' }, a.hint))))));
}

// ------------------------------------------------------------------ one action

function fieldFor(op, p, form, onChange) {
  const id = `f-${p.name}`;
  const error = h('p', { class: 'error', id: `${id}-error`, hidden: true });
  const set = (value) => { form.values[p.name] = value; onChange(); };
  const common = { id, 'data-param': p.name, 'aria-describedby': `${id}-help ${id}-error` };
  const label = [humanize(p.name), !p.required && p.type !== 'bool' && h('span', { class: 'optional' }, ' (optional)')];
  const help = p.help && h('p', { class: 'help', id: `${id}-help` }, p.help);
  let control;
  if (p.type === 'bool') {
    control = h('input', { ...common, type: 'checkbox', checked: form.values[p.name] === true, onchange: (e) => set(e.target.checked) });
    return h('div', { class: 'field check', 'data-field': p.name }, h('label', null, control, humanize(p.name)), help, error);
  }
  if (p.type === 'choice') {
    control = h('select', { ...common, onchange: (e) => set(e.target.value) },
      !p.required && p.default == null && h('option', { value: '' }, '—'),
      p.choices.map((c) => h('option', { value: c, selected: c === form.values[p.name] }, c)));
  } else if (p.type === 'json') {
    control = h('textarea', { ...common, spellcheck: 'false', oninput: (e) => set(e.target.value) }, form.values[p.name]);
  } else if (p.type === 'int' || p.type === 'float') {
    control = h('input', {
      ...common, type: 'number', value: form.values[p.name], min: p.minimum, max: p.maximum, step: p.type === 'int' ? 1 : 'any',
      oninput: (e) => set(e.target.value),
    });
  } else {
    control = h('input', { ...common, type: 'text', value: form.values[p.name], spellcheck: 'false', autocomplete: 'off', oninput: (e) => set(e.target.value) });
    if (p.type === 'path') {
      const save = isOutputParam(p);
      const browse = h('button', {
        type: 'button', class: 'button', 'data-browse': p.name,
        onclick: async () => {
          const now = form.values[p.name];
          const cut = Math.max(now.lastIndexOf('/'), now.lastIndexOf('\\'));
          const path = await choosePath({
            mode: save ? 'save' : 'open', title: `${humanize(p.name)}: ${save ? 'choose where to save' : 'choose a file or folder'}`,
            start: save ? now.slice(0, cut + 1) : now || state.model?.path || '', suggestedName: save ? now.slice(cut + 1) : '',
            nativeDialog: state.info.native_dialog, separator: separator(),
          });
          if (path) { control.value = path; set(path); }
        },
      }, 'Browse…');
      control = h('div', { class: 'path-row' }, control, browse);
    }
  }
  return h('div', { class: 'field', 'data-field': p.name }, h('label', { for: id }, label), control, help, error);
}

function renderAction(action) {
  const head = [h('h1', null, action.label), h('p', { class: 'hint' }, action.hint)];
  if (!action.operations.length) {
    const reasons = Object.entries(state.info.unavailable);
    fill(main, ...head, h('p', null, 'Nothing is installed for this yet.'),
      reasons.length > 0 && h('ul', { class: 'bullets small' }, reasons.map(([module, why]) => h('li', null, `${module}: ${why}`))));
    return;
  }
  const op = opByName(state.chosen[action.id]) ?? action.operations[0];
  state.chosen[action.id] = op.name;
  const form = formFor(op);
  const { basic, advanced, dryRun } = splitParams(op);
  const output = op.params.find(isOutputParam);
  const previews = Boolean(dryRun);
  const missing = op.missing ?? [];

  const estimateBox = h('div', { class: 'estimate', 'aria-live': 'polite' });
  const status = h('div', { 'aria-live': 'polite' });
  const buttons = {};
  const hint = h('p', { class: 'small' });
  const previewKey = () => {
    const { params, errors } = readParams(op, form.values, { dryRun: true });
    if (output) delete params[output.name];
    return Object.keys(errors).length ? null : JSON.stringify(params);
  };
  const running = () => form.job?.state === 'running';

  const showErrors = (errors) => {
    for (const p of op.params) {
      const box = main.querySelector(`[data-field="${p.name}"]`);
      if (!box) continue;
      const message = form.showErrors ? errors[p.name] : null;
      const line = box.querySelector('.error');
      line.hidden = !message;
      line.textContent = message ?? '';
      box.querySelector('[data-param]')?.setAttribute('aria-invalid', String(Boolean(message)));
    }
  };
  const updateButtons = () => {
    const busy = running();
    const blocked = missing.length > 0;
    if (previews) {
      const previewed = form.previewKey !== null && form.previewKey === previewKey();
      buttons.preview.disabled = busy || blocked;
      buttons.apply.disabled = busy || blocked || !previewed;
      buttons.preview.classList.toggle('primary', !previewed);
      buttons.apply.classList.toggle('primary', previewed);
      hint.textContent = blocked ? '' : previewed ? 'Apply writes a new model. The original is not changed.'
        : 'Preview shows what would change without writing anything. Apply becomes available after a preview of these settings.';
    } else {
      buttons.run.disabled = busy || blocked;
      hint.textContent = op.writes && !blocked ? 'This writes new files. The original is not changed.' : '';
    }
    if (blocked) hint.textContent = `Needs ${missing.join(', ')}, which is not installed. Install with: pip install 'llmscan[runtime]'`;
  };

  let timer = null;
  let estimateRound = 0;
  const estimate = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const round = ++estimateRound;
      const { params } = readParams(op, form.values, { dryRun: previews ? true : undefined });
      try {
        const e = await api('estimate', { operation: op.name, params });
        if (round !== estimateRound || !estimateBox.isConnected) return;
        fill(estimateBox, e.lines.map((line) => h('p', null, line)), e.warnings.map((line) => h('p', { class: 'warning' }, line)));
      } catch { fill(estimateBox); }
    }, 300);
  };
  const onChange = () => {
    showErrors(readParams(op, form.values).errors);
    updateButtons();
    estimate();
  };

  // progress and outcome
  const drawStatus = () => {
    const job = form.job;
    if (!job) return fill(status);
    if (job.state === 'running') {
      let box = status.querySelector('.progress');
      if (!box) {
        box = h('div', { class: 'progress' },
          h('div', { class: 'progress-top' }, h('progress', { max: 1, 'aria-label': 'Progress' }),
            h('button', { type: 'button', class: 'button', 'data-cancel': '', onclick: async (e) => { e.target.disabled = true; try { await api(`jobs/${form.job.id}/cancel`, {}); } catch { /* the poll reports it */ } } }, 'Cancel')),
          h('p', { class: 'progress-text' }));
        fill(status, box);
      }
      const bar = box.querySelector('progress');
      if (job.fraction == null) bar.removeAttribute('value'); else bar.value = job.fraction;
      box.querySelector('.progress-text').textContent = progressText(job);
      if (job.cancel_requested) box.querySelector('[data-cancel]').disabled = true;
      return undefined;
    }
    const took = job.elapsed_seconds != null ? ` Took ${formatDuration(job.elapsed_seconds)}.` : '';
    if (job.state === 'cancelled') {
      return fill(status, h('div', { class: 'outcome', 'data-state': 'cancelled' }, h('h3', null, 'Stopped'),
        h('p', null, `The operation was cancelled before it finished.${took}`)));
    }
    if (job.state === 'failed') {
      const e = job.error ?? {};
      return fill(status, h('div', { class: 'outcome failed', 'data-state': 'failed', role: 'alert' },
        h('h3', null, e.kind === 'internal' ? 'Something went wrong inside llmscan' : 'This could not be done'),
        h('p', null, e.message ?? 'Unknown error.'),
        e.kind === 'internal' && h('p', { class: 'small' }, 'Your model was not changed. The details below help when reporting the problem.'),
        e.detail && h('details', { class: 'trace' }, h('summary', null, 'Details'), h('pre', { class: 'raw' }, e.detail))));
    }
    const dry = previews && job.params?.[dryRun.name] === true;
    const saved = !dry && typeof job.result?.output === 'string' ? job.result.output : null;
    const exportAction = state.actions.find((a) => a.id === 'export');
    return fill(status, h('div', { class: 'outcome', 'data-state': dry ? 'preview' : 'done' },
      h('h3', null, dry ? 'Preview: nothing has been written' : 'Done'),
      h('p', { class: 'small' }, took.trim(), job.peak_rss_bytes != null && ` Peak memory of the app so far: ${formatBytes(job.peak_rss_bytes)}.`),
      saved && h('p', { class: 'saved' }, 'Saved to ', h('span', { class: 'mono' }, saved)),
      saved && h('div', { class: 'next' },
        h('button', { type: 'button', class: 'button', 'data-open-result': '', onclick: () => openModel(saved) }, 'Open the result as the current model'),
        exportAction?.operations.length > 0 && action.id !== 'export' && h('button', {
          type: 'button', class: 'button', onclick: async () => { state.action = 'export'; await openModel(saved); },
        }, 'Export…')),
      renderResult(job.result)));
  };

  const start = async (dry) => {
    form.showErrors = true;
    const { params, errors } = readParams(op, form.values, { dryRun: previews ? dry : undefined });
    if (previews && !dry && output && !params[output.name]) errors[output.name] = 'Choose where to save the result.';
    showErrors(errors);
    const firstBad = op.params.find((p) => errors[p.name]);
    if (firstBad) {
      if (firstBad.advanced) { form.advanced = true; main.querySelector('details.advanced')?.setAttribute('open', ''); }
      main.querySelector(`[data-field="${firstBad.name}"] [data-param]`)?.focus();
      return;
    }
    const key = previewKey();
    form.job = { state: 'running', fraction: null, message: 'Starting…', elapsed_seconds: 0 };
    const mine = form.job;
    let current = mine;
    const visible = () => status.isConnected;
    if (visible()) { drawStatus(); updateButtons(); }
    renderNavBusy();
    const job = await runJob(op.name, params, (j) => {
      if (form.job !== current) return; // a newer run of this operation replaced this one
      form.job = j;
      current = j;
      if (visible()) drawStatus();
    });
    if (form.job !== current && form.job !== job) return;
    form.job = job;
    if (previews && dry && job.state === 'done') form.previewKey = key;
    renderNavBusy();
    if (visible()) { drawStatus(); updateButtons(); } else if (state.forms[op.name] === form && state.chosen[state.action] === op.name) render();
  };

  if (previews) {
    buttons.preview = h('button', { type: 'button', class: 'button', 'data-run': 'preview', onclick: () => start(true) }, 'Preview');
    buttons.apply = h('button', { type: 'button', class: 'button', 'data-run': 'apply', onclick: () => start(false) }, 'Apply');
  } else {
    buttons.run = h('button', { type: 'button', class: 'button primary', 'data-run': 'run', onclick: () => start(undefined) }, op.writes ? 'Apply' : 'Run');
  }

  fill(main, ...head,
    action.operations.length > 1 && h('div', { class: 'ops', role: 'radiogroup', 'aria-label': 'Operation' }, action.operations.map((o) => h('label', { class: 'op' },
      h('input', { type: 'radio', name: 'op', value: o.name, checked: o.name === op.name, onchange: () => { state.chosen[action.id] = o.name; render(); } }),
      h('span', null, h('span', { class: 'op-name' }, humanize(o.name)),
        o.experimental && h('span', { class: 'tag warn' }, 'experimental'),
        (o.missing ?? []).length > 0 && h('span', { class: 'tag' }, `needs ${o.missing.join(', ')}`),
        h('span', { class: 'op-summary' }, o.summary))))),
    action.operations.length === 1 && h('p', { class: 'op-single' }, op.summary, op.experimental && h('span', { class: 'tag warn' }, 'experimental')),
    h('form', { class: 'form', novalidate: true, onsubmit: (e) => e.preventDefault() },
      h('div', { class: 'fields' }, basic.map((p) => fieldFor(op, p, form, onChange))),
      advanced.length > 0 && h('details', { class: 'advanced', open: form.advanced, ontoggle: (e) => { form.advanced = e.target.open; } },
        h('summary', null, 'Advanced settings'),
        h('div', { class: 'fields' }, advanced.map((p) => fieldFor(op, p, form, onChange))))),
    estimateBox,
    h('div', { class: 'run-row' }, previews ? [buttons.preview, buttons.apply] : buttons.run, hint),
    status);
  showErrors(readParams(op, form.values).errors);
  updateButtons();
  drawStatus();
  estimate();
}

function renderNavBusy() {
  for (const a of state.actions) {
    const busy = a.operations.some((op) => state.forms[op.name]?.job?.state === 'running');
    const button = nav.querySelector(`[data-action="${a.id}"]`);
    if (button) button.textContent = busy ? `${a.label} (running)` : a.label;
  }
}

function renderMain() {
  const action = state.actions.find((a) => a.id === state.action);
  if (action) renderAction(action); else renderStart();
}

function render() {
  if (state.stopped) return;
  renderModel();
  renderNav();
  renderNavBusy();
  renderMain();
}

async function boot() {
  if (!token) {
    fill(main, h('div', { class: 'welcome' }, h('h1', null, 'Open llmscan from its own window'),
      h('p', null, 'This address only works when the llmscan app opens it. Start the app again (llmscan app).')));
    return;
  }
  try {
    state.info = await api('state');
  } catch (error) {
    fill(main, h('div', { class: 'welcome' }, h('h1', null, 'llmscan could not start'), h('p', { role: 'alert' }, error.message)));
    return;
  }
  state.actions = actionList(state.info.actions, state.info.operations);
  document.querySelector('.brand').addEventListener('click', () => { state.action = null; render(); });
  render();
}

boot();
