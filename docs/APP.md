# The desktop app

`llmscan app` opens a small window for working with a model on this computer: open a model, choose what to
do, set a few controls, preview, apply, export. It is a front end to the operation registry (`llmscan.ops`,
see [ARCHITECTURE.md](ARCHITECTURE.md)); it contains no model logic of its own.

```
pip install 'llmscan[app]'    # adds pywebview for the native window; without it the app opens in the browser
llmscan app                   # native window, or the default browser when no window toolkit is available
llmscan app --browser         # always use the default browser
llmscan app --no-open --port 8791   # only start the server and print its address
python -m llmscan.app         # the same entry point, for packagers
```

There are no accounts, no telemetry and no network requests: the page loads only from the local server, and its
Content-Security-Policy (`default-src 'none'; script-src 'self'; connect-src 'self'; ...`) forbids anything else.
The only background work is the job thread of an operation you started; closing the window ends the process.

## How it is built

| Part | Where | What it does |
|---|---|---|
| Server | `src/llmscan/app/server.py` | `http.server` on `127.0.0.1`; static files from `web/`; the JSON API below |
| Jobs | `src/llmscan/app/jobs.py` | one thread per run; progress, ETA, cancel, readable errors, peak memory |
| Estimates | `src/llmscan/app/system.py` | memory, disk and input sizes read from checkpoint headers; file browsing |
| Window | `src/llmscan/app/cli.py` | `pywebview` window with native file dialogs; falls back to the browser |
| Page | `web/desktop.html`, `web/desktop.css`, `web/desktop/*.mjs` | vanilla ES modules, no build step |
| Test operations | `src/llmscan/app/testing_ops.py` | `test.slow`, `test.fail`, `test.scale`, `test.views`; only with `--test-ops` |

The existing report workbench (`web/index.html`) is unchanged and is also served at `/index.html`.

The standard library is the only server dependency. Web files are found through `importlib.resources`
(`llmscan/app/web`, which the wheel fills from `web/`) and, in a source checkout, at the repository's `web/`.
A PyInstaller build needs `--collect-data llmscan` (or `--add-data web:llmscan/app/web`) and
`--collect-submodules llmscan` because operation modules are imported by name.

## Security

- The server binds `127.0.0.1` only, on a random free port unless `--port` is given.
- Each launch creates a 256-bit token. It reaches the page in the URL fragment (`#token=...`), which browsers
  never send to a server; the page moves it to `sessionStorage` and removes it from the address bar. Every
  `/api/` request must carry it in `X-LLMScan-Token`; a token in the query string is not accepted.
- `Host` must be `127.0.0.1:<port>` or `localhost:<port>`, and `Origin`, when present, must be the same
  origin. Anything else gets 403, which stops DNS rebinding and cross-site requests. No CORS headers are sent.
- `POST` bodies must be `application/json` (415 otherwise), so a cross-site form cannot reach the API.
- Static files: only names inside `web/` with a known extension, no dot-files, no `..`, `\`, `:` or NUL, and
  the resolved path (after symlinks) must still be inside `web/`. Everything else is 404.
- `/api/fs` lists folders and `/api/jobs` runs operations on local paths. That is the app's purpose, and it is
  why the token is required: the API can do what the user running it can do through llmscan, and nothing more.
- Results are rendered with text nodes only; tensor names and model output are never parsed as HTML.

## API

All paths need the token header. Errors are `{"error": "<message>"}` with a 4xx or 5xx status.

| Request | Body / query | Returns |
|---|---|---|
| `GET /api/state` | | `version`, `actions` (the ten actions and their registry groups), `operations` (`Operation.describe()` plus `missing`: uninstalled requirements), `unavailable` (modules that failed to import, with the reason), `system` (platform, memory), `native_dialog`, `can_quit` |
| `GET /api/fs?path=P` | no `path`: the home folder plus `places` and `cached_models` (local Hugging Face snapshots) | `path`, `parent`, `entries` (`name`, `path`, `dir`, `model`, `bytes`) |
| `POST /api/estimate` | `{operation, params}` | `inputs`, `outputs`, `memory`, `largest_tensor_bytes`, `lines`, `warnings` |
| `POST /api/jobs` | `{operation, params}` | a job (below); 400 if the params fail `Operation.validate` or a requirement is not installed |
| `GET /api/jobs/<id>` | | the job |
| `POST /api/jobs/<id>/cancel` | `{}` | the job, with `cancel_requested: true` |
| `POST /api/dialog` | `{kind: file\|folder\|save, start}` | `{path}` from the native dialog (window mode only) |
| `POST /api/quit` | `{}` | stops the server (browser mode only) |

A job:

```json
{"id": "9f1c...", "operation": "inspect.summary", "params": {"model": "/m/SmolLM2-135M"},
 "state": "running | done | failed | cancelled",
 "fraction": 0.42, "message": "tensor 114 of 272", "elapsed_seconds": 3.1, "eta_seconds": 4.3,
 "cancel_requested": false, "result": null,
 "error": {"kind": "input | memory | internal", "message": "...", "detail": "traceback, internal only"},
 "peak_rss_bytes": 67108864}
```

- `fraction` is `null` until the operation first calls `job.report`; the page then shows an indeterminate
  bar and no percentage. `eta_seconds` is `elapsed * (1 - fraction) / fraction`, and is withheld during the
  first second and below 2%, where it would be noise. An operation that reports honest fractions gets an honest ETA.
- Cancel sets the job's event; the operation stops at its next `job.check()` / `job.report()`. Writers
  publish only complete files (ARCHITECTURE.md), so a cancelled write leaves no partial model.
- `OperationError` is shown as written (`kind: input`). `MemoryError` gets a plain explanation. Anything else
  is `internal`: a one-line message, with the traceback folded under "Details".
- `peak_rss_bytes` is the peak resident memory of the whole app process so far, not of one job.
- Non-finite numbers in results become `null`, so results are always strict JSON.
- Resumable work: a job gets `workdir = <user cache>/llmscan/jobs/<hash of operation and params>`, so
  repeating the same run after a cancel or crash lets the operation resume; an empty workdir is removed.

## How the page is generated from the registry

Nothing in the page names an operation except `inspect.summary`, which fills the header when a model is opened.

**Actions.** An operation's group is the part of its name before the dot. The ten actions show these groups:

| Action | Groups |
|---|---|
| Inspect | `inspect` |
| Compare | `compare` |
| Integrity | `integrity` |
| Watermark evidence | `watermark` |
| Modify | `modify`, `patch`, `history` |
| Neurons | `lab` |
| Steering | `steer` |
| Merge | `merge`, `compress` |
| Evaluate | `eval` |
| Export | `export`, `convert` |

An operation in any other group appears under a "More" entry, so nothing registered is unreachable. The
mapping is `ACTIONS` in `server.py`; a team using a different group name only needs it added there. An
action with no operations says so and lists modules that failed to import with the reason.

**Forms.** One control per `Param`:

| `Param.type` | Control |
|---|---|
| `str` | text field |
| `int`, `float` | number field; `minimum` / `maximum` are checked before sending |
| `bool` | checkbox |
| `choice` | dropdown of `choices` |
| `path` | text field with Browse (native dialog in the window, in-page browser otherwise) |
| `json` | text area, parsed before sending |

`help` is shown under the field; the label is the parameter name with underscores as spaces. `advanced=True`
parameters sit inside a closed "Advanced settings" disclosure. `experimental=True` operations carry an
"experimental" tag. An operation whose `requires` are not installed is listed with "needs torch" and cannot
be started.

**Conventions an operation can follow to get more from the page** (none is required):

- *The open model* fills the input path parameter named `model`, `source`, `base`, `checkpoint`, `input` or
  `path` (first match), else the first required input path.
- *Output path*: a `path` parameter named `out`, `output`, `out_dir`, `output_dir`, `dest`, `destination`,
  `out_path`, `output_path` or `save` gets a save dialog and a suggested name next to the model
  (`SmolLM2-135M-<verb>`), never the model itself.
- *Preview then apply*: when `writes=True` and there is a `bool` parameter named `dry_run`, the page shows
  **Preview** (sends `dry_run: true`) and **Apply** (`dry_run: false`) instead of a checkbox. Apply stays
  disabled until a preview of the same settings has finished; changing a setting other than the output path
  requires a new preview. A writing operation without `dry_run` gets a single Apply button.
- *Saved result*: when a finished result has a string `output` (as `llmscan.patch.apply_edit` returns), the
  page shows "Saved to ...", "Open the result as the current model" and, when an export operation exists, "Export...".
- *Changed tensors*: a result with `changed: [names]` (as `apply_edit` returns) is shown as a table, joined
  with any sibling `{name: number}` maps (for example `max_abs_change`).

## Result views

Any JSON result is displayed: scalars as a fact list, arrays of flat objects as a sortable table (click a
header; up to 12 columns, 200 rows at a time), nested objects as titled sections, and the
raw JSON under a disclosure. A specialised view is used wherever an object in the result, at any depth, has
one of the shapes below. `view` is the discriminator; an object whose data does not fit its declared shape
falls back to the generic view rather than failing. Lab and eval operations should return these shapes.

**Activation heatmap** (rows by columns of numbers; `null` cells are drawn grey):

```json
{"view": "heatmap",
 "values": [[0.1, -0.4], [0.0, 0.9]],
 "x_labels": ["0", "1"], "y_labels": ["layer 0", "layer 1"],
 "title": "Activation by layer and neuron", "x_title": "neuron", "y_title": "layer"}
```

Only `view` and `values` are required. Signed data is drawn orange / white / blue around zero, one-sided
data white to blue; the range is the data's min and max and is printed under the map. Pointing at a cell
shows its labels and value. Keep it to about 1,000 columns: reduce larger matrices in the operation.

**Attention map** (`weights[q][k]` = how much token `q` attends to token `k`):

```json
{"view": "attention", "tokens": ["The", " capital", " of"],
 "maps": [{"layer": 0, "head": 3, "weights": [[1, 0, 0], [0.4, 0.6, 0], [0.2, 0.3, 0.5]]}]}
```

`maps` may hold several layer/head entries (a dropdown chooses one; an optional `label` names an entry), or
a single matrix can be given directly as `"weights": [[...]]` beside `tokens`.

**Before / after answers:**

```json
{"view": "answers",
 "items": [{"prompt": "The capital of France is", "before": " Paris.", "after": " Lyon.", "label": "optional tag"}]}
```

Items whose `before` and `after` are equal are marked "unchanged".

**Tensor diff table:**

```json
{"view": "tensor_diff",
 "tensors": [{"name": "model.layers.0.mlp.down_proj.weight", "shape": [576, 1536], "dtype": "BF16",
              "status": "changed", "max_abs": 0.0123, "rel_norm": 0.004}]}
```

`tensors` is a list of flat objects; `name` is expected, every other key becomes a sortable column, so a
compare operation can add its own measures without a page change.

**Table with a title of its own:** `{"view": "table", "rows": [{...}, ...]}`.

**Watermark evidence.** Any object with string `method`, string `verdict` and a `score` (the `Evidence`
contract in ARCHITECTURE.md) is drawn as evidence without needing `view`: the verdict in words, method and
version, score, p-value, confidence ("not calibrated" when `null`), findings, "Other explanations not ruled
out" (`alternatives`), assumptions and a per-tensor `localization` table. The page never says a model is
clean: `no-evidence` reads "No evidence found by this method", and every evidence block ends with "A result
from one method is evidence, not proof. It cannot show that a model has no watermark."

## Resource estimates

Under each form the page states, from `POST /api/estimate` (which reads headers only, never weights):
how much is read from disk, how large the written copy will be and the free space at the destination, and
either "loads the model into memory" (operations with `requires`, i.e. the torch runtime) or "works one
tensor at a time; the largest is N" with available memory. It warns when the destination exists, when free
disk is less than the output, and when the model (runtime operations) or eight times the largest tensor
(streaming operations) exceeds available memory. These are bounds from file sizes, not measurements of the
operation; an operation's own peak memory belongs in its summary or help text.

Memory of the app itself: the server process was 39 MB resident after `inspect.summary` on SmolLM2-135M, and
67 MB after a streaming `apply_edit` over its 272 tensors (largest tensor 56.6 MB on disk). The app adds no
copy of the weights; the peak of a run is the peak of the operation.

## Tests

```
python -m unittest discover -s tests -p 'test_app_*.py'
```

- `tests/test_app_server.py`: loopback, token, Host/Origin, content type, path traversal, symlinks, jobs
  (progress, cancel, the three failure kinds, preview/apply on a checkpoint), estimates, CLI dispatch.
- `tests/test_app_ui.py` + `tests/web/app_desktop.test.mjs`: form and result-shape logic under Node 20+.
- `tests/test_app_browser.py`: the whole flow in Chromium through Playwright against the real server. Skipped
  without Playwright (`pip install playwright && playwright install chromium`). `LLMSCAN_APP_MODEL=<folder>`
  runs it on a real model, `LLMSCAN_APP_MATCH=<text>` picks the tensors the edit scales and
  `LLMSCAN_APP_SHOTS=<dir>` keeps screenshots.

## Limits

- Verified on Linux only (Chromium through Playwright, and a pywebview/Qt window). macOS and Windows code
  paths (memory query, drive listing, path separators) are written but have not been run there, apart from
  what `docs/packaging/windows.md` and `docs/packaging/macos.md` record for the packaged builds. The Linux
  package is described in [packaging/linux.md](packaging/linux.md).
- pywebview's native file dialogs are wired but untested; the in-page file browser is what the tests use.
- One window, one user. Jobs live in memory: closing the app cancels running jobs, and the last 50 are kept.
- Several jobs can run at once; nothing stops two heavy operations from competing for memory.
- A job that never calls `job.check()` or `job.report()` cannot be cancelled until it returns.
- The app does not download models. It lists Hugging Face snapshots already in the local cache.
