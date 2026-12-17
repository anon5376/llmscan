# macOS package

`packaging/macos/` builds the desktop app (`llmscan app`) as `llmscan.app` inside a `.dmg`, with PyInstaller.
Everything below was measured on one machine: macOS 26.6.2 (25G83), Apple Silicon (arm64), Homebrew
Python 3.12.15. Anything not listed under "Verified" was not tested.

## Build

Prerequisites: macOS, Python 3.11 or newer on `PATH` (or `PYTHON=/path/to/python`), the Xcode command line
tools (`codesign`, `hdiutil`), and network access to PyPI for the build's own virtual environment. No Apple
developer account or certificate is used.

```sh
packaging/macos/build.sh            # lite
packaging/macos/build.sh full       # with Torch and Transformers
packaging/macos/build.sh lite full  # both
```

The script creates `build/macos/venv-<variant>`, installs this checkout with `pyinstaller` and `pywebview`
(`packaging/macos/requirements-build.txt`), runs `packaging/macos/llmscan.spec`, signs the bundle ad hoc
(`codesign --sign -`), smoke-tests the bundled executable (`ops`; the UI files are present; for `full` a forward
pass of a tiny Llama model), and writes to `dist/macos/`:

| Variant | Files | .app | .dmg |
|---|---|---|---|
| lite | `llmscan.app`, `llmscan-0.0.1-macos-arm64.dmg` | 61 MB | 29 MB (30,644,651 bytes) |
| full | `llmscan-full.app`, `llmscan-full-0.0.1-macos-arm64.dmg` | 796 MB | 248 MB (259,745,246 bytes) |

Next to each image the script writes `<name>-<version>-<arch>.requirements.txt`, the `pip freeze` of the
environment it was built from. `build/` and `dist/` are ignored by git. Dependency versions are not pinned, so
two builds on different days can differ; the build is repeatable, not bit-for-bit reproducible. Sizes above are
with pyinstaller 6.22.3, pywebview 6.2.1, numpy 2.5.5, matplotlib 3.11.2 and, for full, torch 2.15.0,
transformers 5.27.1, safetensors 0.8.0, tokenizers 0.23.3.

## Variants and the Torch runtime

Torch is offered as a second build, not bundled into the default one and not discovered from another Python.

- **lite** contains Python, NumPy, matplotlib, pywebview and llmscan. Every operation that needs only NumPy
  works. Neuron Lab, steering and the evaluation operations that run a model answer
  `... needs torch, transformers, which is not installed`; the hint that follows (`pip install
  'llmscan[runtime]'`) does not apply to a bundle, the remedy is the full build.
- **full** adds torch, transformers, tokenizers, safetensors, huggingface_hub and `kernels` (a transformers
  dependency whose data file must be in the bundle or no model loads). It is about 8 times larger; 442 MB of
  the bundle is Torch.

A frozen app cannot import packages from an arbitrary Python environment safely (different interpreter and
ABI), so discovery was not implemented.

## What is in the bundle

- `Contents/MacOS/llmscan`: one executable, entry point `packaging/macos/llmscan_entry.py`. Without
  arguments (Finder launch) it starts the app. With arguments it is the full `llmscan` command line, so
  `llmscan jobs worker DIR` (how a frozen build starts a job worker, see `jobs.worker_command`) and everything
  else in `docs/CLI.md` work. It also accepts `-m module`, `-c code` and `script.py`, because parts of llmscan
  and its tests start `sys.executable` that way. `multiprocessing.freeze_support()` runs first.
- `Contents/Resources/llmscan/app/web/`: the static UI, taken from the installed package's data.
- The Python interpreter and the libraries above. No model, no dataset beyond those in `llmscan.eval.data`.

## Run

Open the `.dmg`, drag `llmscan.app` to Applications (or anywhere), open it. The app is signed ad hoc and not
notarized, so a copy downloaded with a browser is quarantined and Gatekeeper refuses it (`spctl -a` says
`rejected`): right-click > Open, or allow it under System Settings > Privacy & Security, or
`xattr -dr com.apple.quarantine llmscan.app`. That path was **not** tested here: the images were built and
opened on the same machine and never carried the quarantine attribute.

Command line of the same build:

```sh
/Applications/llmscan.app/Contents/MacOS/llmscan inspect summary --model ~/models/SmolLM2-135M
/Applications/llmscan.app/Contents/MacOS/llmscan integrity weights --model ~/models/SmolLM2-135M --detach
```

When the app lists or opens a folder under Desktop, Documents or Downloads, macOS asks whether "llmscan" may
access that folder; this is the system's prompt for any unsandboxed app. Denying it only hides those folders.

## Changes to the application made for packaging

- `llmscan.app.server.LoopbackHTTPServer`: `http.server.HTTPServer.server_bind` calls `socket.getfqdn`, a
  reverse DNS lookup. Inside a macOS bundle that raised the "find devices on local networks" prompt and blocked
  startup until answered. The server no longer resolves its own name.
- `llmscan.jobs.pid_alive`: on macOS there is no `/proc`, so an exited worker that had not been reaped yet was
  reported alive (`tests/test_jobs_runner.py` `test_cancel_stops_the_worker` failed intermittently). It now
  asks `proc_pidinfo`.
- Tests: `tests/test_packaging_macos.py`.

## Verified with the packaged build

Both `.app` bundles were copied out of their `.dmg` and run on the build machine with
`HuggingFaceTB/SmolLM2-135M` (downloaded beforehand; 269 MB `model.safetensors`).

Full build, in its window (pywebview / WKWebView):

- Launch from Finder (`open llmscan-full.app`); model opened through the in-page file browser.
- Inspect > Architecture and Inspect > Stats (with SHA-256) completed.
- Integrity > Scan showed a progress bar with the tensor name and time left, and Cancel stopped a second run
  ("The operation was cancelled before it finished").
- Modify > Layer (layer 5, factor 0.5): Preview listed 2 changed tensors and wrote nothing; Apply wrote
  `SmolLM2-135M-layer/`. The original `model.safetensors` kept its SHA-256, the original directory is identical
  to a pristine copy, and an independent byte comparison finds exactly those 2 tensors changed.
- Neurons > Trace on "The capital of France is" completed on CPU (30 layers).

Job worker process (the app itself does **not** use it, see below), with the packaged executable's command line,
both variants: `integrity weights --spectral --detach` started `llmscan jobs worker <dir>` as a separate
process of the same executable; one run finished with 34 progress events; a second was cancelled with
`llmscan jobs cancel` at 31-37 %, ended in state `cancelled`, `jobs wait` exited 130 and the worker process
was gone.

Network, during the whole full-build session:

- `lsof -i` sampled about 3 times a second for the app, its workers and its WebKit helper processes: the only
  sockets were the listener on `127.0.0.1:<port>` and connections from `127.0.0.1` to it.
- `nettop -t external` logged every second: no row for `llmscan` or `com.apple.WebKit.*`.
- This is sampling, not a firewall. A connection shorter than the sampling interval could be missed.

## Does not work, or was not tested

- **The app runs operations in a thread of the app process, not in a job worker** (`llmscan/app/jobs.py`;
  that is how the app is written, not a packaging choice). Progress and cancellation in the window are those
  of that thread. The worker re-entry of the packaged executable was verified from its command line only.
- **Older macOS: expected not to work.** The bundled Python is the build machine's Homebrew Python, whose
  minimum OS is the one it was built on (`minos 26.0` here); Torch's is 14.0. To target older systems build
  with a python.org universal2 Python. Not tried.
- **Intel Macs:** not built, not tested. The build produces the architecture of the build machine's Python.
- **GPU (MPS):** not tested. `torch.backends.mps.is_available()` is `False` on the build machine (a virtual
  machine); Neuron Lab ran on CPU.
- **Signing and notarization:** ad-hoc signature only; no Developer ID, no hardened runtime, no entitlements,
  no notarization, no stapling. The Gatekeeper path for a downloaded copy was not exercised.
- **Browser fallback** (no pywebview window): pywebview is always bundled, so the fallback was not exercised in
  the packaged build.
- **pywebview's native file dialog** ("System dialog..."): not exercised; the in-page browser was used.
- Only the operations listed above were run in the packaged build. Steering, evaluation, merge, export,
  GGUF and the remaining Neuron Lab operations were not. A missing hidden import or data file in one of them
  would only show when it runs; the full build's hidden-import warnings (below) are the known candidates.
- PyInstaller warnings in the full build that were not chased: `torch.utils.tensorboard` (tensorboard is not
  installed), CUDA libraries (none on macOS) and a `torch.distributed` hidden import that does not exist.
- No app icon, no DMG background or layout; the image contains the app and an `Applications` link.
- No automatic update, no uninstall beyond deleting the app. Settings and job data stay in
  `~/Library/Caches/llmscan` and `~/.llmscan`.
- The test suite does not build or launch the bundle; `build.sh` does its own smoke test.
