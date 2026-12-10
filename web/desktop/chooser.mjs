// The in-page file chooser. A web page cannot learn real file paths from the system dialog, so the
// llmscan process lists folders (api `fs`) and the page lets the user walk them. In the native window
// a "System dialog" button offers the operating system's own chooser as well.

import { append, h } from '../dom.mjs';

const fill = (el, ...children) => { el.replaceChildren(); append(el, ...children); };
import { api } from './api.mjs';
import { formatBytes } from './logic.mjs';

const dialog = document.getElementById('chooser');

/**
 * Resolve to a chosen path, or null if the user backs out.
 * mode 'open': pick a file or a folder. mode 'save': pick a folder and type a new name.
 */
export function choosePath({ mode = 'open', title, start = '', suggestedName = '', nativeDialog = false, separator = '/' }) {
  return new Promise((resolve) => {
    let current = null;
    const where = h('input', { type: 'text', 'aria-label': 'Folder', spellcheck: 'false', autocomplete: 'off' });
    const places = h('div', { class: 'places' });
    const listing = h('div', { class: 'listing' });
    const name = h('input', { type: 'text', class: 'save-name', 'aria-label': 'Name', value: suggestedName, spellcheck: 'false', autocomplete: 'off' });
    const useFolder = h('button', { type: 'button', class: 'button primary' }, mode === 'save' ? 'Save here' : 'Choose this folder');
    const finish = (path) => {
      dialog.removeEventListener('close', onClose);
      if (dialog.open) dialog.close();
      resolve(path);
    };
    const onClose = () => finish(null);
    const join = (folder, leaf) => (folder.endsWith(separator) ? folder + leaf : folder + separator + leaf);

    async function go(path) {
      fill(listing, h('p', { class: 'note' }, 'Reading…'));
      let data;
      try {
        data = await api(`fs?path=${encodeURIComponent(path ?? '')}`);
      } catch (error) {
        fill(listing, h('p', { class: 'note', role: 'alert' }, error.message));
        return;
      }
      current = data;
      where.value = data.path;
      if (data.places) {
        fill(places, data.places.map((p) => h('button', { type: 'button', class: 'link', onclick: () => go(p.path) }, p.name)));
        places.cached = data.cached_models;
      }
      useFolder.disabled = false;
      const cached = mode === 'open' && places.cached?.length ? places.cached : [];
      fill(listing, 
        data.parent && h('button', { type: 'button', class: 'entry', onclick: () => go(data.parent) }, h('span', { class: 'kind' }, '↑'), h('span', { class: 'name' }, 'Up one folder')),
        data.entries.map((e) => h('button', {
          type: 'button', class: 'entry', 'data-name': e.name, disabled: mode === 'save' && !e.dir,
          onclick: () => (e.dir ? go(e.path) : finish(e.path)),
        }, h('span', { class: 'kind', 'aria-hidden': 'true' }, e.dir ? '▸' : ''), h('span', { class: 'name' }, e.name, e.model && h('span', { class: 'tag' }, e.dir ? 'model folder' : 'model file')),
        !e.dir && h('span', { class: 'size' }, formatBytes(e.bytes)))),
        !data.entries.length && h('p', { class: 'note' }, 'This folder is empty.'),
        data.truncated && h('p', { class: 'note' }, 'Only the first 2,000 entries are shown. Type a path above to go further.'),
        cached.length > 0 && [h('h3', null, 'Already downloaded (Hugging Face cache)'),
          cached.map((m) => h('button', { type: 'button', class: 'entry', onclick: () => finish(m.path) }, h('span', { class: 'kind' }, ''), h('span', { class: 'name' }, m.name, h('span', { class: 'tag' }, 'model folder'))))],
      );
      listing.scrollTop = 0;
    }

    useFolder.addEventListener('click', () => {
      if (!current) return;
      if (mode !== 'save') return finish(current.path);
      const leaf = name.value.trim();
      if (!leaf || /[\\/]/.test(leaf)) { name.setAttribute('aria-invalid', 'true'); name.focus(); return; }
      finish(join(current.path, leaf));
    });
    where.addEventListener('keydown', (event) => { if (event.key === 'Enter') { event.preventDefault(); go(where.value.trim()); } });
    const system = nativeDialog && h('button', {
      type: 'button', class: 'button',
      onclick: async () => {
        try {
          const picked = await api('dialog', { kind: mode === 'save' ? 'save' : 'folder', start: current?.path });
          if (picked.path) finish(picked.path);
        } catch { /* the in-page chooser is still there */ }
      },
    }, 'System dialog…');

    fill(dialog, h('div', { class: 'chooser-inner' },
      h('header', null,
        h('h2', { id: 'chooser-title' }, title),
        h('div', { class: 'where' }, where, h('button', { type: 'button', class: 'button', onclick: () => go(where.value.trim()) }, 'Go')),
        places),
      listing,
      h('footer', null,
        mode === 'save' && name,
        mode !== 'save' && h('span', { class: 'small' }, 'Click a file to choose it, or open a folder and choose the folder.'),
        h('span', { class: 'spacer' }),
        system,
        h('button', { type: 'button', class: 'button', onclick: () => finish(null) }, 'Cancel'),
        useFolder)));
    useFolder.disabled = true;
    dialog.addEventListener('close', onClose);
    dialog.showModal();
    // places come only with the first, pathless listing; then move to the requested start folder
    go('').then(() => { if (start) go(start); });
  });
}
