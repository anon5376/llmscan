"""Run model-written Python in a separate, restricted process.

Each program runs in a fresh interpreter (`python -I -S -B`) in its own empty temporary
directory, with an empty environment, its own session (the whole process group is killed on
timeout), a wall-clock timeout, and on POSIX resource limits (CPU seconds, address space, file
size, open files). The address-space limit, which is the memory cap, is enforced by Linux only:
macOS accepts it without enforcing it and Windows has no equivalent here, so on those systems only
the timeout bounds a program (`memory_cap_enforced()` says which case applies).

Network isolation, strongest available first:

- `netns` (Linux): the child enters new user and network namespaces before exec, so it has no
  network interfaces at all, not even a usable loopback.
- `audit-hook` (any platform): a `sys.addaudithook` installed before the program starts raises on
  every socket, subprocess, exec/spawn, ctypes and file-write-outside-cwd event. Audit hooks
  cannot be removed, but this is a guard inside the interpreter, not a kernel boundary.

`isolation()` proves the level it reports: it starts a listening socket in the parent and checks
that a sandboxed program cannot connect to it. If no level blocks the connection, `run` refuses to
execute anything. The audit hook is installed in both levels.

This is meant for small model completions from evaluation tasks. It is not a boundary for
deliberately hostile code; run untrusted suites inside a container or VM as well.
"""

from __future__ import annotations

import ctypes
import functools
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass

CLONE_NEWUSER, CLONE_NEWNET = 0x10000000, 0x40000000
_LIBC = ctypes.CDLL(None, use_errno=True) if sys.platform.startswith("linux") else None  # loaded before any fork

GUARD = r'''
import sys as _s, os as _o
_cwd = _o.path.realpath(_o.getcwd())
_blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
            "os.forkpty", "ctypes.", "urllib.", "http.client.", "ftplib.", "smtplib.", "imaplib.", "poplib.",
            "nntplib.", "telnetlib.", "webbrowser.", "winreg.", "_winapi.", "pty.spawn", "os.kill", "os.killpg",
            "shutil.rmtree", "os.remove", "os.rename", "os.rmdir", "os.chmod", "os.chown", "os.symlink", "os.link",
            "os.truncate", "os.mkdir")
def _hook(event, args, _cwd=_cwd, _blocked=_blocked, _real=_o.path.realpath, _str=str, _int=int, _isinst=isinstance):
    if event.startswith(_blocked):
        raise PermissionError("blocked by the llmscan sandbox: " + event)
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        writing = (_isinst(mode, _str) and any(c in mode for c in "wax+")) or \
                  (_isinst(flags, _int) and flags & 3)
        if writing and _isinst(path, _str) and not _real(path).startswith(_cwd):
            raise PermissionError("blocked by the llmscan sandbox: write outside the work directory")
_s.addaudithook(_hook)
del _s, _o, _hook, _cwd, _blocked
'''


@dataclass
class Outcome:
    ok: bool
    status: str  # "passed", "failed", "timeout", "refused"
    detail: str = ""


def _limits(cpu_s: int, memory_mib: int, netns: bool):
    def apply() -> None:
        import resource

        if netns:
            if _LIBC.unshare(CLONE_NEWUSER | CLONE_NEWNET) != 0:
                os._exit(97)
        for name, value in (("RLIMIT_CPU", cpu_s), ("RLIMIT_AS", memory_mib << 20), ("RLIMIT_FSIZE", 1 << 20),
                            ("RLIMIT_NOFILE", 64), ("RLIMIT_CORE", 0)):
            if hasattr(resource, name):
                try:
                    resource.setrlimit(getattr(resource, name), (value, value))
                except (ValueError, OSError):
                    pass
    return apply


def _spawn(code: str, timeout: float, memory_mib: int, netns: bool) -> Outcome:
    work = tempfile.mkdtemp(prefix="llmscan-sandbox-")
    try:
        with open(os.path.join(work, "program.py"), "w", encoding="utf-8") as f:
            f.write(GUARD + "\n" + code)
        kwargs: dict = {}
        if os.name == "posix":
            kwargs.update(start_new_session=True, preexec_fn=_limits(int(timeout) + 1, memory_mib, netns))
        else:
            kwargs.update(creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        proc = subprocess.Popen([sys.executable, "-I", "-S", "-B", "program.py"], cwd=work, env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                pass
            proc.communicate()
            return Outcome(False, "timeout", f"exceeded {timeout:g} s")
        if proc.returncode == 0:
            return Outcome(True, "passed")
        tail = err.decode("utf-8", "replace").strip().splitlines()
        return Outcome(False, "failed", (tail[-1] if tail else f"exit code {proc.returncode}")[:300])
    finally:
        shutil.rmtree(work, ignore_errors=True)


@functools.lru_cache(maxsize=1)
def isolation() -> str:
    """The network isolation level that was verified on this machine: "netns", "audit-hook" or "none"."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        # Bypasses the Python-level guard on purpose (the audit hook is not in this probe), so only a
        # kernel boundary makes it fail.
        raw = f"import socket\ns = socket.socket()\ns.settimeout(3)\ns.connect(('127.0.0.1', {port}))\n"
        if sys.platform.startswith("linux"):
            if not _spawn_raw(raw, netns=True):
                return "netns"
        guarded = _spawn(raw, 10, 1024, netns=False)
        return "audit-hook" if not guarded.ok and "sandbox" in guarded.detail else "none"
    finally:
        server.close()


def _spawn_raw(code: str, netns: bool) -> bool:
    """True if `code` ran to completion without the audit hook (used only by the isolation probe)."""
    try:
        proc = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=15, env={}, start_new_session=True,
                              preexec_fn=_limits(10, 1024, netns))
    except (subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0


def memory_cap_enforced() -> bool:
    """Whether `memory_mib` is enforced on this machine (the kernel honours RLIMIT_AS)."""
    return sys.platform.startswith("linux")


def run(code: str, timeout: float = 10.0, memory_mib: int = 1024) -> Outcome:
    """Run `code`; `ok` only if it exits 0 within the limits.

    The child's address space is capped at `memory_mib` where `memory_cap_enforced()`; elsewhere it is not capped.
    """
    level = isolation()
    if level == "none":
        return Outcome(False, "refused", "no network isolation could be verified on this machine")
    return _spawn(code, timeout, memory_mib, netns=level == "netns")
