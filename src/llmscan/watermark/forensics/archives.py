"""Per-save and per-download fields in archives and download bookkeeping: zip and tar member
headers, PyTorch zip checkpoints, Hugging Face download records, and file-system attributes.

Archives are listed, never extracted or unpickled. Peak memory: the member list.
"""

from __future__ import annotations

import os
import stat
import tarfile
import zipfile
from pathlib import Path

from llmscan.watermark.forensics.common import ANOMALOUS, CANONICAL, VARIABLE, Finding, identifiers

MAX_MEMBERS = 200_000


def scan_zip(path: Path, where: str) -> list[Finding]:
    out = []
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()[:MAX_MEMBERS]
            comment = z.comment
            sid = [i for i in infos if i.filename.endswith("/.data/serialization_id") or i.filename.endswith("/serialization_id")]
            sid_value = z.read(sid[0])[:64].decode("ascii", "replace") if sid and sid[0].file_size <= 4096 else None
            is_torch = any(i.filename.endswith(("/data.pkl", "data.pkl")) for i in infos)
    except (zipfile.BadZipFile, OSError):
        return out
    times = sorted({i.date_time for i in infos})
    extras = sum(len(i.extra) for i in infos)
    comments = sum(len(i.comment) for i in infos) + len(comment)
    uniform_time = len(times) <= 1 and (not times or times[0] in ((1980, 1, 1, 0, 0, 0), (1980, 0, 0, 0, 0, 0)))
    if is_torch:
        out.append(Finding("pytorch_zip.pickle", where, VARIABLE, None,
                           "a PyTorch zip checkpoint: the pickle stream can hold arbitrary objects and is not inspected here; "
                           "prefer the safetensors weights", "removed when safetensors weights are present"))
    if sid_value is not None:
        out.append(Finding("pytorch_zip.serialization_id", where, VARIABLE, 128,
                           f"torch.save wrote a random per-save identifier: {sid_value}"))
    out.append(Finding("zip.member_times", where, CANONICAL if uniform_time else VARIABLE, 32.0 * len(infos),
                       f"{len(infos)} members, {len(times)} distinct timestamps"
                       + (f" from {times[0]} to {times[-1]}" if times and not uniform_time else " (all at the zero date)")))
    if extras or comments:
        out.append(Finding("zip.extra_fields", where, VARIABLE if is_torch and not comments else ANOMALOUS, None,
                           f"{extras} bytes of extra fields and {comments} bytes of comments in member headers"
                           + (" (PyTorch pads members to 64 bytes with an extra field)" if is_torch else "")))
    return out


def scan_tar(path: Path, where: str) -> list[Finding]:
    try:
        with tarfile.open(path) as t:
            members = []
            for m in t:
                members.append(m)
                if len(members) >= MAX_MEMBERS:
                    break
    except (tarfile.TarError, OSError, EOFError):
        return []
    owners = sorted({(m.uid, m.gid, m.uname, m.gname) for m in members})
    times = sorted({m.mtime for m in members})
    pax = sum(len(m.pax_headers) for m in members)
    detail = (f"{len(members)} members; owners {owners[:3]}; {len(times)} distinct modification times"
              + (f"; {pax} extended (pax) header fields" if pax else ""))
    clean = owners in ([], [(0, 0, "", "")]) and len(times) <= 1 and not pax
    return [Finding("tar.member_headers", where, CANONICAL if clean else VARIABLE, 96.0 * len(members), detail)]


def scan_archive(path: Path, where: str) -> list[Finding]:
    name = path.name.lower()
    if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar.zst")):
        return scan_tar(path, where)
    try:
        with path.open("rb") as f:
            magic = f.read(4)
    except OSError:
        return []
    if magic[:2] == b"PK":
        return scan_zip(path, where)
    if name.endswith((".bin", ".pt", ".pth", ".ckpt")) and magic[:1] == b"\x80":
        return [Finding("pickle.stream", where, VARIABLE, None,
                        "a bare pickle file: can hold arbitrary objects and is not inspected here",
                        "removed when safetensors weights are present")]
    return []


def scan_download_records(root: Path) -> list[Finding]:
    """Records the Hugging Face client leaves beside files downloaded with `local_dir`."""
    d = root / ".cache" / "huggingface"
    if not d.is_dir():
        return []
    records = sorted((d / "download").glob("**/*.metadata")) if (d / "download").is_dir() else []
    sample = ""
    if records:
        try:
            lines = records[0].read_text(encoding="utf-8", errors="replace").split("\n")
            sample = f"; e.g. {records[0].name}: revision {lines[0][:40]}, etag {lines[1][:40] if len(lines) > 1 else ''}, time {lines[2][:20] if len(lines) > 2 else ''}"
        except OSError:
            pass
    return [Finding("download.records", ".cache/huggingface", VARIABLE, 64.0 * max(1, len(records)),
                    f"{len(records)} download records holding the repository revision, each file's ETag and the download time to sub-second precision"
                    + sample)]


def scan_file_attributes(root: Path, files: list[Path]) -> list[Finding]:
    out = []
    if not files:
        return out
    stats = []
    for p in files:
        try:
            stats.append((p, p.lstat(), p.stat()))
        except OSError:
            continue
    mtimes = sorted({s.st_mtime_ns for _, _, s in stats})
    subsecond = sum(s.st_mtime_ns % 1_000_000_000 != 0 for _, _, s in stats)
    out.append(Finding(
        "files.timestamps", ".", CANONICAL if len(mtimes) <= 1 and not subsecond else VARIABLE, 30.0 * len(stats),
        f"{len(stats)} files with {len(mtimes)} distinct modification times ({subsecond} with sub-second parts); "
        "a file system stores about 30 free bits in the nanoseconds of each time"))
    modes = sorted({stat.S_IMODE(s.st_mode) for _, _, s in stats})
    if len(modes) > 1 or any(m & 0o111 for m in modes):
        out.append(Finding("files.permissions", ".", VARIABLE, 3.0 * len(stats),
                           f"permission modes in use: {[oct(m) for m in modes]}"))
    links = [(p, os.readlink(p)) for p, l, _ in stats if stat.S_ISLNK(l.st_mode)]
    if links:
        out.append(Finding("files.symlinks", ".", VARIABLE, None,
                           f"{len(links)} files are symbolic links (e.g. {links[0][0].name} -> {links[0][1][:90]}); "
                           "link targets in a Hugging Face cache are content hashes and the snapshot directory names the revision",
                           "removed (regular files are written)"))
    xattrs = []
    if hasattr(os, "listxattr"):
        for p, _, _ in stats:
            try:
                for name in os.listxattr(p):
                    value = os.getxattr(p, name)[:200].decode("utf-8", "replace")
                    xattrs.append(f"{p.name}: {name}={value!r}")
            except OSError:
                continue
    if xattrs:
        ids = [x for x in xattrs if identifiers(x) or "origin" in x or "WhereFroms" in x or "quarantine" in x]
        out.append(Finding("files.extended_attributes", ".", ANOMALOUS if ids else VARIABLE, None,
                           f"{len(xattrs)} extended attributes (browsers and macOS record the download URL here): " + "; ".join(xattrs[:3])))
    return out
