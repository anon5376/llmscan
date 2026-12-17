# Windows package

A PyInstaller build of the desktop app and the command line, made and checked on Windows Server 2022 (x64,
no GPU) with Python 3.13.12. Unsigned. Nothing here is published; the build output stays in `dist/windows/`.

## Build

Prerequisites: 64-bit Windows, Python 3.11 or newer on `PATH` (3.13.12 was used), network access to PyPI and
(for the full variant) download.pytorch.org. For the full variant the Microsoft Visual C++ Redistributable
(x64, 14.40 or newer) must be installed on the build machine: Torch does not import without
`vcruntime140_threads.dll`, and the build copies that and five related DLLs from `System32` into the package.

From a clean checkout:

```
python packaging\windows\build.py                  # core
python packaging\windows\build.py --variant full   # core + CPU Torch and Transformers
python packaging\windows\build.py --variant all    # both
```

`--clean` recreates the build environment. The script creates `build\windows\venv-<variant>`, installs the
pinned `requirements-<variant>.txt` and this checkout (not editable, so `llmscan/app/web` is real package
data), runs PyInstaller on `llmscan.spec`, runs a smoke test on the frozen folder, and writes the zip.

Output, per variant:

| | core | full |
|---|---|---|
| folder | `dist\windows\llmscan-core\` | `dist\windows\llmscan-full\` |
| folder size | 95,401,363 bytes (91.0 MiB), 962 files | 692,438,450 bytes (660.4 MiB), 6,297 files |
| portable zip | `llmscan-0.0.1-windows-x64-core.zip` | `llmscan-0.0.1-windows-x64-full.zip` |
| zip size | 51,549,179 bytes (49.2 MiB) | 307,453,585 bytes (293.2 MiB) |

`dist\windows\sizes-<variant>.json` records the sizes and the zip's SHA-256. There is no installer: the
deliverable is the folder and the zip of that folder.

The smoke test runs the frozen `llmscan.exe`: `--help`, `ops --json` (the operation list must include
`inspect.summary`), a `-c` program that resolves the web files and checks that Torch is present only in the
full variant, and for the full variant a forward pass of a tiny random Llama model.

Reproducibility: dependencies are pinned, `PYTHONHASHSEED` and `SOURCE_DATE_EPOCH` are fixed, and zip entries
are sorted with a fixed timestamp. Two builds were not compared byte for byte; treat the zip hash as
describing one build, not as a reproducible-build guarantee.

## The two variants

Torch is not discovered from an existing Python installation; a frozen app cannot import from one reliably.
Instead there are two builds:

- **core**: NumPy, matplotlib, pywebview. Inspect, compare, integrity, the weight edits, merge and export
  work. Operations that need Torch (Neuron Lab, steering, evaluation) report that the runtime is missing.
- **full**: core plus `torch==2.16.0+cpu`, `transformers==5.27.1`, `safetensors==0.8.0`. CPU only.

## What is in the folder

- `llmscan-app.exe`: windowed (no console). With no arguments it runs `llmscan app`.
- `llmscan.exe`: the console command line, the whole llmscan CLI. The app starts job workers as
  `llmscan-app.exe jobs worker <dir>`, and evaluation starts `<exe> -m llmscan.eval.probe ...` and
  `<exe> -I -S -B program.py`; `llmscan_entry.py` handles these forms (`-m`, `-c`, a script path) because a
  frozen executable is not a Python interpreter.
- `_internal\`: Python, the libraries, `llmscan\app\web` and the other package data.
- `README.txt`.

## Running it

Unzip to a writable folder and start `llmscan-app.exe`. It opens a native window when the Microsoft Edge
WebView2 Runtime is installed, and the default browser otherwise (pywebview would fall back to the Internet
Explorer engine, which cannot run the UI, so `llmscan app` now checks the registry for WebView2 first).
`llmscan.exe app --browser` forces the browser. Models are not bundled or downloaded: open a folder that is
already on disk. Job records are written under `%USERPROFILE%\.llmscan`.

## Application changes made for packaging

- `src/llmscan/app/cli.py`: on Windows, use the browser when WebView2 is not installed (tests in
  `tests/test_app_server.py`).
- `packaging/windows/llmscan_entry.py`: `multiprocessing.freeze_support()`, CLI dispatch, interpreter-style
  arguments, and replacement of the missing standard streams of a windowed executable (tests in
  `tests/test_packaging_windows.py`).

## Checked on the packaged build

On this machine, with `HuggingFaceTB/SmolLM2-135M` downloaded beforehand to a local folder:

- core, `llmscan-app.exe`: browser fallback without WebView2, then a native window after WebView2 was
  installed; opened the model; Inspect > Architecture; a statistics job with progress; a low-rank preview
  cancelled part way (state `cancelled`, the worker process gone, nothing written); a scale edit
  (`*.layers.3.mlp.down_proj.weight` x 0.5) previewed, then applied to a new folder. The original
  `model.safetensors` kept its SHA-256; in the new file exactly one of 272 tensors differs, by exactly 0.5.
- core, `llmscan.exe`: a detached job submitted, polled (rising `fraction`), and cancelled.
- full, `llmscan-app.exe`: Neurons > Attention on the model finished in 4 s.
- full, `llmscan.exe eval run --tier quick --limit 3 --probe --job`: finished (exit 0) through a frozen
  worker, the frozen speed probe and the frozen code sandbox.
- Listening sockets and connections were polled five times a second while the apps ran. The llmscan processes
  listened on `127.0.0.1` only and had loopback connections only.

The window checks above were made on the builds before the last one. The only source change between those
and the final builds is the text of `README.txt` (the folder sizes differ by its 141 bytes); on the final builds only the build smoke
test and two command-line runs (`inspect summary` on core, `lab attention` on full) were repeated.

## What does not work, or was not tested

- **Not signed.** No Authenticode signature, so SmartScreen and some antivirus products will warn or block.
  Not tested: SmartScreen behaviour on a downloaded copy (the zip was never downloaded, so it carried no
  mark of the web).
- **No installer**, no Start menu entry, no file associations, no uninstaller, no auto-update.
- **Only this machine.** Windows Server 2022 x64. Windows 10, Windows 11, older versions and ARM64 were not
  tested. The package was only run on the machine that built it, which has the Visual C++ Redistributable
  and (for most of the checks) WebView2 installed; whether the bundled DLLs are enough on a machine without
  the redistributable was not tested.
- **No GPU.** The full build has CPU Torch only; CUDA is not bundled and no GPU was available.
- **The window engine makes network requests.** The llmscan processes made none that the monitor saw, but
  the WebView2 runtime (`msedgewebview2.exe`, a Microsoft component the window runs in) opened HTTPS
  connections to Microsoft addresses on each launch. llmscan does not control that. Use
  `llmscan.exe app --browser` or a firewall rule if that matters. The check was a 200 ms poll of the TCP
  table, not a packet capture, so a very short connection could have been missed; the app was
  not run with the network disconnected.
- **The first full build failed Neuron Lab** ("Cannot load dependency data, is `kernels` correctly
  installed?") and, before that, Torch did not import on the build machine without the Visual C++
  Redistributable. Both are fixed in the spec and build script; the results above are from the rebuilt
  package.
- **Sandbox error text in the frozen build.** When a sandboxed evaluation program fails, the reported detail
  is `blocked by the llmscan sandbox: shutil.rmtree` instead of the program's own error, because a
  PyInstaller exit hook that removes matplotlib's temporary folder is blocked by the sandbox. Pass and fail
  are still reported correctly (checked with a passing and a failing program); a small temporary folder is
  left behind per program.
- **Evaluation coding score.** In the quick evaluation, SmolLM2-135M failed all 3 sampled coding problems.
  The same run from source in the build environment also fails all 3, so this is the model, not the package.
- **Only a few operations were run** out of 132. Steering, merge, export, compare, GGUF models, the standard
  and full evaluation tiers (which download data), the system file dialog, and large models were not run in
  the packaged build.
- **Tests.** `python -m unittest discover -s tests` on this machine: 894 tests, 54 skipped, 1 error:
  `test_patch_reversible.KilledProcess.test_changed_source_invalidates_the_cache`
  (`OSError: [Errno 22] Invalid argument` on a temporary `.safetensors` file). The same error occurs on the
  base branch on this machine, so it was left alone.
- The build needs the network (PyPI, download.pytorch.org); there is no offline build.
