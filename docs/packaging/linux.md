# Linux packages

`packaging/linux/` builds llmscan (the desktop app and the whole command line in one executable)
as an AppImage and a `.deb` for x86_64. Nothing here is published or signed; the build writes to
`packaging/linux/dist/`, which is not committed.

## Build

```sh
packaging/linux/build.sh
```

That one command, from a clean checkout, builds both variants in both formats. It creates its own
virtual environments under `packaging/linux/build/`, so nothing needs to be installed into the
checkout first.

| Command | Result |
| --- | --- |
| `packaging/linux/build.sh` | core and full, AppImage and `.deb` |
| `packaging/linux/build.sh core` / `full` | one variant |
| `LLMSCAN_WINDOW=none packaging/linux/build.sh core` | browser-only build (no Qt), named `llmscan-nowindow…` |
| `LLMSCAN_FORMATS="appimage deb tar" packaging/linux/build.sh` | also a `.tar.gz` of the unpacked bundle |
| `PYTHON=/path/to/python3.11 packaging/linux/build.sh` | choose the interpreter |

Prerequisites on the build machine:

- x86_64 Linux. The build machine's glibc is the oldest the result runs on (see Limitations).
- Python 3.11 or newer **built with a shared libpython** (`--enable-shared`; distro Pythons are,
  a default pyenv build is not: use `PYTHON_CONFIGURE_OPTS=--enable-shared pyenv install 3.11`).
  The script checks this and stops otherwise.
- `bash`, `curl`, `dpkg-deb`, `file`, `objdump` (binutils), `sha256sum`, `git`.
- Network access during the build only: PyPI, `download.pytorch.org` (full variant, CPU wheels) and
  `github.com` (appimagetool 1.9.1 and the AppImage type-2 runtime, both checked against SHA-256
  values pinned in `build.sh`). FUSE is not needed to build.

Files: `build.sh` (the build), `llmscan.spec` (PyInstaller, one-folder), `entry.py` (entry script),
`rthook_window.py` (selects pywebview's Qt backend), `requirements-core.txt`,
`requirements-full.txt`, `constraints.txt` (exact versions of every package in the build
environments), `deb-depends-qt.txt` (the `.deb` dependencies of the Qt window), `AppRun`,
`llmscan.desktop`, `llmscan.svg`.

Reproducibility: Python packages are pinned exactly, the two downloaded tools are pinned by hash,
and file times are set from the last commit (`SOURCE_DATE_EPOCH`). Two builds of the same commit on
this machine gave AppImages of the same size but **not byte-identical files**, and `.deb` sizes
that differed by a few kB; bit-for-bit reproducibility is not achieved. The interpreter and the
system libraries PyInstaller copies come from the build machine and are not pinned.

## The Torch runtime: a second "full" build

Torch is neither required nor discovered from another Python; it is offered as a second build.

- **core** (`llmscan`): NumPy and matplotlib. All 132 operations are listed; everything that works
  on weight files runs (inspect, integrity, compare, edit, convert, sessions, jobs). Operations
  that need Torch (Neuron Lab, steering, evaluation with a loaded model) stop with the app's usual
  "requires torch and transformers" message.
- **full** (`llmscan-full`): core plus CPU-only Torch 2.16.0, Transformers 5.27.1 and safetensors
  0.8.0. Every operation is available, on CPU.

Why not the alternatives: bundling Torch in the only build doubles the download for users who only
read and edit weight files; discovering Torch in an existing Python environment does not work for
a frozen application, because compiled extension modules must match the bundled interpreter and
its NumPy exactly. The `.deb` packages `llmscan` and `llmscan-full` conflict with each other (both
install `/opt/llmscan` and `/usr/bin/llmscan`).

There is no CUDA build. A CUDA Torch adds several GB and would not fit comfortably in an AppImage;
for GPU work install from source with `pip install llmscan[runtime]` and your own Torch.

## What is bundled

- CPython 3.11 and its standard library, `llmscan` with all operation modules, the web UI
  (`llmscan/app/web`) and evaluation data, NumPy, matplotlib (Agg only) and Pillow.
- With the window (default): pywebview 6.2.1 on Qt WebEngine through PySide6 6.12.1 (LGPL), which
  is most of the core size. It includes its own Chromium and the X11/xcb client libraries.
- Full only: Torch (CPU), Transformers, tokenizers, safetensors, huggingface_hub and their
  dependencies. llmscan never calls the hub; the library is there because Transformers imports it.
- `LICENSE` and `bundled-packages.txt` (the exact `pip freeze`) at the top of the bundle. The
  licence texts of the bundled third-party packages are **not** collected into one notice file.

Not bundled, taken from the system: glibc, and for the window libEGL, libGL, libdrm, libxcb,
libxcb-dri3 and the Wayland client libraries. The `.deb` declares these as dependencies; the
AppImage expects a normal desktop install to have them.

## Sizes

Built at the head of this branch on Ubuntu 22.04 (bytes; the last digits vary between builds).

| Artifact | Size | Unpacked |
| --- | ---: | ---: |
| `llmscan-0.0.1-x86_64.AppImage` (core) | 256,133,624 (244 MiB) | 695 MB |
| `llmscan_0.0.1_amd64.deb` (core) | 200,963,256 (192 MiB) | 695 MB |
| `llmscan-full-0.0.1-x86_64.AppImage` | 528,493,048 (504 MiB) | 1.6 GB |
| `llmscan-full_0.0.1_amd64.deb` | 402,173,952 (384 MiB) | 1.6 GB |
| `llmscan-nowindow-0.0.1-x86_64.AppImage` (core, `LLMSCAN_WINDOW=none`) | 51,243,512 (49 MiB) | 131 MB |
| `llmscan-nowindow_0.0.1_amd64.deb` (core, `LLMSCAN_WINDOW=none`) | 40,292,080 (38 MiB) | 131 MB |

`dist/SHA256SUMS` lists the checksums of whatever was built. A full build without the window was
not built.

## Run

```sh
chmod +x llmscan-0.0.1-x86_64.AppImage
./llmscan-0.0.1-x86_64.AppImage                 # the app, in its own window
./llmscan-0.0.1-x86_64.AppImage app --browser   # the app in the default browser
./llmscan-0.0.1-x86_64.AppImage inspect summary /path/to/model   # any llmscan command

sudo apt install ./llmscan_0.0.1_amd64.deb      # installs /opt/llmscan, /usr/bin/llmscan, a menu entry
llmscan                                         # the app
llmscan app --no-open                           # only the server; prints the address with its token
```

With no arguments the executable opens the app; with arguments it is the `llmscan` command line
(`llmscan app --browser`, `llmscan jobs …`, …), which is also how the app starts its job workers
(`<executable> jobs worker <dir>`). Options of the app must follow the word `app`: a bare
`llmscan --browser` is rejected.

- The AppImage needs FUSE 2 (`libfuse2`) to mount itself. Without it:
  `./llmscan-…AppImage --appimage-extract-and-run`, or extract once with `--appimage-extract`.
- Without `DISPLAY`/`WAYLAND_DISPLAY`, or when the window cannot start, the app prints its address
  and opens the browser instead (`xdg-open`; set `BROWSER` to choose).
- When OpenGL cannot start on the display (which would abort Qt), the window is drawn in software
  and a line on stderr says so. `QT_XCB_GL_INTEGRATION` set by the user is respected.
- Models are opened from local paths. The app does not download anything.

## What was verified

On the build machine (Ubuntu 22.04.5, x86_64, glibc 2.35, no GPU, X11), with the packaged files of
this commit and the real model `HuggingFaceTB/SmolLM2-135M` (downloaded separately beforehand):

- Full AppImage, in its native window, driven through the UI: open the model folder (272 tensors,
  135 M parameters); `inspect.architecture`; `integrity.weights` as a job with a moving progress
  bar, cancelled at 31 % (state "cancelled"), then run again to completion; `patch.scale` on one
  tensor: Apply is disabled until Preview, Preview writes nothing, Apply writes a new checkpoint
  folder, `patch verify` on it passes, and the SHA-256 of the original `model.safetensors` is
  unchanged; Neuron Lab `lab.trace` with Torch on CPU.
- Job workers: a detached job started from the AppImage runs as `<AppImage> jobs worker <dir>`,
  reports progress and is cancelled with `jobs cancel`. Python `multiprocessing` (spawn,
  forkserver, fork) from the frozen executable was checked on an earlier build of this branch,
  not repeated on the final one.
- Network: the server listens on `127.0.0.1` only (`ss`); a request to the machine's LAN address is
  refused; a wrong `Host` header gets 403; the API without the token gets 401. All 149 requests the
  window made went to `http://127.0.0.1:<port>/`; `fetch("https://example.com/")` from the page is
  blocked by the Content-Security-Policy; sampling the sockets of the app's processes twice a second
  during the run showed none to a non-loopback address. (An earlier build was also run under
  `strace -e connect` with the same result.)
- `.deb` installed with `apt` in clean containers (dependencies resolved from the package only),
  then CLI on the model, app without a display, and the window under Xvfb:

| Image | Package | Install | CLI | Window under Xvfb |
| --- | --- | --- | --- | --- |
| Ubuntu 22.04 | core, full, nowindow | ok | ok | ok (core, full) |
| Debian 12 | core | ok | ok | ok |
| Ubuntu 24.04 | core | ok | ok | ok, in software rendering (see below) |
| Ubuntu 20.04 | core | **refused** (needs glibc 2.35) | – | – |

- `python -m unittest discover -s tests` passes on the source tree (tests for the frozen entry
  point, worker re-entry, library path and window fallback are in `tests/test_app_frozen.py`).

## Limitations, failures and what was not tested

- **Not signed.** No GPG signature on the AppImage or the `.deb`, no apt repository, no AppStream
  metadata, no update information. (Notarization does not exist on Linux.)
- **x86_64 only.** `build.sh` refuses other architectures; arm64 was not attempted.
- **glibc 2.35 or newer** when built on Ubuntu 22.04. Ubuntu 20.04 cannot install the `.deb`
  (verified); the AppImage was not run there and is expected to fail the same way. Supporting older
  systems means building on an older system, which was not done.
- **Other distributions** (Fedora, Arch, openSUSE, …) and the AppImage on anything but the build
  machine: not tested. In the containers only the `.deb` was tested, not the AppImage.
- **Wayland: not tested.** Every window test ran on X11 (a real X display on the build machine,
  Xvfb in the containers).
- **GPU: not tested, CUDA not bundled.** The machine has no GPU. Torch is CPU-only. Qt WebEngine
  logs Vulkan/DRI3 errors on this machine and falls back to software rendering; the window works.
- **Ubuntu 24.04 with a software-only X server:** Qt aborts with "Could not initialize GLX". The
  app now detects this before opening the window and turns OpenGL off, after which the window opens
  (verified in the container). A real Ubuntu 24.04 desktop session was not tested.
- If Qt aborts for another reason while starting, the process dies and there is **no automatic
  browser fallback**; only failures that raise in Python or a missing display fall back. Use
  `llmscan app --browser`.
- The native file dialog and "open in browser" from inside the window were not exercised by the
  automated run (folders were entered through the app's own chooser).
- The window prints `Refused to apply inline style … style-src 'self'` on stderr: pywebview injects
  a style element that the app's Content-Security-Policy blocks. Harmless; not changed.
- The `.desktop` file inside the AppImage is not installed into the menu by the AppImage itself.
- PyInstaller warns about libraries it could not find for optional Torch/NumPy backends
  (`libcudart`, `libamdhip64`, Windows DLL names). They are not needed by the CPU build.
- Start-up time and memory were not measured. Neuron Lab on SmolLM2-135M peaked at 1.6 GB.
- Only one Torch operation (`lab.trace`) was run in the final full build (`eval.probe` also ran
  from the command line on an earlier build); steering and the evaluation suites were not run.
- The no-network check is an observation of one session (requests seen by the web engine and
  sampled sockets), not a proof for every operation.
