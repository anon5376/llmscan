"""llmscan command line: inventory -> ΔW scan -> figures."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
from pathlib import Path

from llmscan import atomic, delta, inventory, rank, sanitize
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError


def resolve_model(spec: str) -> Path:
    """A local file/directory, or an `org/name` Hugging Face id already in the local HF cache."""
    p = Path(spec).expanduser()
    if p.exists():
        return p
    if spec.count("/") == 1 and not spec.startswith((".", "~")):
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
        repo = hub / ("models--" + spec.replace("/", "--"))
        ref = repo / "refs" / "main"
        if ref.is_file() and (snap := repo / "snapshots" / ref.read_text().strip()).is_dir():
            return snap
        raise SystemExit(f"llmscan: {spec} is not a local path and not in the Hugging Face cache at {hub}")
    raise SystemExit(f"llmscan: {spec}: no such file or directory")


OUTPUTS = ("pair.txt", "inventory.csv", "inventory.txt", "delta.csv", "spectra.png", "effective_rank.png",
           "ranking.csv")  # every file llmscan writes; none is ever written through a link


def _refuse_shared_location(out: Path) -> Path:
    """Return `out` fully resolved, or refuse it on POSIX if other users could rename its chain.

    Every later operation must use the returned path, so the chain checked here is the chain
    written. A directory is unsafe when group or others can write to it and either it has no
    sticky bit or the sticky bit is set but another ordinary user owns it (a sticky directory's
    owner can still rename any entry). Write permission is enough to rename a directory
    (including llmscan's private .llmscan-* one) and plant a symlink at its name. Windows has no
    such mode bits, so the check is skipped there.
    """
    resolved = out.resolve()
    if os.name == "nt":
        return resolved
    for d in (resolved, *resolved.parents):
        try:
            st = d.stat()
        except OSError:  # does not exist yet (or is not a directory): llmscan will create it
            continue
        if not (stat.S_ISDIR(st.st_mode) and st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            continue
        if not st.st_mode & stat.S_ISVTX:
            why = "writable by other users without the sticky bit"
        elif st.st_uid not in (0, os.geteuid()):
            why = "sticky but owned by another user, who can still rename its entries"
        else:
            continue
        raise SystemExit(f"llmscan: {d} is {why}, so they could replace llmscan's output; "
                         f"choose a directory only you can write to (pass --out)"
                         + (f"\n(unsafe directory is an ancestor of {resolved})" if d != resolved else ""))
    return resolved


def _create_private_dirs(out: Path) -> None:
    """Create each missing component of `out` mode 0700 (a umask only removes bits), then re-check the chain."""
    for d in reversed((out, *out.parents)):
        if not d.is_dir():
            try:
                os.mkdir(d, 0o700)
            except FileExistsError:
                pass  # a file, or a directory that appeared meanwhile: the check below decides
            except OSError as e:
                raise SystemExit(f"llmscan: cannot create {d}: {e.strerror}")
    if _refuse_shared_location(out) != out or not out.is_dir():
        raise SystemExit(f"llmscan: {out} changed while llmscan was creating it; pass --out to choose another directory")


def _slug(spec: str) -> str:
    return spec.rstrip("/\\").replace("\\", "/").split("/")[-1]


def _rank(args, rows, out: Path, delta_csv: Path | None = None, directions=None, subspaces=None, spectra=None) -> str:
    """Write ranking.csv (with ΔW stats when delta_csv is given); return the top-N text."""
    ranked = rank.rank_tensors(rows, rank.read_delta_csv(delta_csv) if delta_csv else None,
                               args.expected_kinds, args.outlier_factor, directions, subspaces, spectra)
    atomic.write(out / "ranking.csv", lambda tmp: rank.write_csv(ranked, tmp))
    return rank.summarize(ranked, args.top)


def _prepare_output_file(path: Path, *, allow_overwrite: bool = False) -> Path:
    """Validate and return a safe resolved file path for writing."""
    if path.is_symlink():
        raise SystemExit(f"llmscan: {path} is a symbolic link; choose another output path")
    if path.is_dir():
        raise SystemExit(f"llmscan: {path} is a directory; pass a file path")
    parent = _refuse_shared_location(path.parent)
    _create_private_dirs(parent)
    target = parent / path.name
    if target.is_symlink():
        raise SystemExit(f"llmscan: {target} is a symbolic link; choose another output path")
    if target.exists() and not allow_overwrite:
        raise SystemExit(f"llmscan: {target} already exists; pass --overwrite or choose a new path")
    return target


def _path_overlaps(target: Path, other: Path) -> bool:
    """True if `target` is `other` or lies inside `other`."""
    t, o = target.resolve(), other.resolve()
    return t == o or o in t.parents


def _main_audit(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="llmscan audit",
        description="Inspect a checkpoint for embedded identifiers, metadata, padding steganography, and float anomalies.",
    )
    ap.add_argument("model", help="model path: local directory, .safetensors or .gguf file, or a cached HF id")
    ap.add_argument("--json", type=Path, dest="json_out", help="write full audit report as JSON to this path")
    ap.add_argument("--overwrite", action="store_true", help="allow overwriting an existing --json output file")
    ap.add_argument("--strict", action="store_true", help="exit with code 2 if any findings are detected")
    args = ap.parse_args(argv)

    model_path = resolve_model(args.model)
    json_target: Path | None = None
    if args.json_out is not None:
        json_target = _prepare_output_file(args.json_out, allow_overwrite=args.overwrite)
        if _path_overlaps(json_target, model_path):
            raise SystemExit("llmscan: --json path must not target or lie inside the audited model")

    try:
        report = sanitize.audit_checkpoint(model_path)
    except CheckpointError as e:
        raise SystemExit(f"llmscan: {e}")

    print(report.format_text())
    if json_target is not None:
        atomic.write_text(json_target, json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {json_target}")
    if args.strict and report.risk_level != "clean":
        return 2
    return 0


def _main_sanitize(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="llmscan sanitize",
        description="Persistently strip embedded identifiers, metadata, padding, and weight-level watermarks from a checkpoint.",
    )
    ap.add_argument("model", help="source model: local directory, .safetensors or .gguf file, or a cached HF id")
    ap.add_argument("--out", required=True, type=Path, help="destination file (for single file) or new/empty directory (for sharded directory)")
    ap.add_argument("--profile", choices=sanitize.PROFILES, default="balanced",
                    help="sanitization preset: lossless (metadata/order/padding/-0.0 only), "
                         "balanced (default: + LSB rounding + MLP permutation/scaling), "
                         "aggressive (+ stronger LSB/scaling + RMS Gaussian dithering + flush subnormals)")
    ap.add_argument("--lsb-bits", type=int, default=None, metavar="N",
                    help="override mantissa LSBs rounded to zero across all eligible float tensors (0 disables)")
    ap.add_argument("--noise-scale", type=float, default=None, metavar="S",
                    help="override relative Gaussian dithering std dev as fraction of tensor RMS (e.g. 1e-4; 0 disables)")
    ap.add_argument("--permute-mlp", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable function-preserving gated-MLP neuron permutation")
    ap.add_argument("--mlp-scale", type=float, default=None, metavar="D",
                    help="max relative positive scaling delta across (up_proj, down_proj) in [0, 0.9] (0 disables)")
    ap.add_argument("--flush-subnormals", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable flushing IEEE-754 subnormal floats to +0.0")
    ap.add_argument("--include-1d", action="store_true",
                    help="also apply LSB rounding and dithering to 1-D tensors (norms/biases)")
    ap.add_argument("--strip-all-metadata", action="store_true",
                    help="strip all safetensors __metadata__ keys including format=pt")
    ap.add_argument("--no-strip-metadata", action="store_true",
                    help="keep original metadata except keys explicitly named with --strip-meta")
    ap.add_argument("--keep-meta", action="append", default=[], metavar="KEY",
                    help="metadata key to preserve (repeatable)")
    ap.add_argument("--strip-meta", action="append", default=[], metavar="KEY",
                    help="metadata key to force-strip (repeatable)")
    ap.add_argument("--no-copy-companion", action="store_true",
                    help="when sanitizing a directory, do not copy companion config/tokenizer files")
    ap.add_argument("--seed", type=int, default=None,
                    help="deterministic RNG seed (default: fresh OS CSPRNG entropy)")
    ap.add_argument("--report", type=Path, default=None,
                    help="write JSON sanitization report to this path")
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True,
                    help="re-open and audit the sanitized output after writing (default: enabled)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow overwriting an existing destination file")
    args = ap.parse_args(argv)

    if args.lsb_bits is not None and args.lsb_bits < 0:
        ap.error("--lsb-bits must be >= 0")
    if args.noise_scale is not None and (not math.isfinite(args.noise_scale) or args.noise_scale < 0):
        ap.error("--noise-scale must be a finite number >= 0")
    if args.mlp_scale is not None and (not math.isfinite(args.mlp_scale) or not (0.0 <= args.mlp_scale <= 0.9)):
        ap.error("--mlp-scale must be between 0 and 0.9")

    src = resolve_model(args.model)
    if src.is_dir():
        if args.out.is_symlink():
            raise SystemExit(f"llmscan: {args.out} is a symbolic link; pass --out to choose another directory")
        dst = _refuse_shared_location(args.out)
        if dst.is_file():
            raise SystemExit(f"llmscan: {dst} is a file, expected a directory for sharded checkpoint")
        if dst.is_dir() and any(dst.iterdir()):
            raise SystemExit(f"llmscan: {dst} is not empty; pass --out to choose a new or empty directory")
        _create_private_dirs(dst)
    else:
        dst = _prepare_output_file(args.out, allow_overwrite=args.overwrite)

    if src.resolve() == dst.resolve():
        raise SystemExit("llmscan: --out must differ from source model path")

    report_path: Path | None = None
    if args.report is not None:
        report_path = _prepare_output_file(args.report, allow_overwrite=args.overwrite)
        if _path_overlaps(report_path, src) or _path_overlaps(report_path, dst):
            raise SystemExit("llmscan: --report path must not target or lie inside the source or destination model")

    cfg = sanitize.SanitizeConfig.from_profile(args.profile)
    if args.lsb_bits is not None:
        cfg.lsb_bits_by_dtype = {dt: args.lsb_bits for dt in ("F64", "F32", "F16", "BF16")}
    if args.noise_scale is not None:
        cfg.noise_scale = args.noise_scale
    if args.permute_mlp is not None:
        cfg.permute_mlp = args.permute_mlp
    if args.mlp_scale is not None:
        cfg.mlp_scale = args.mlp_scale
    if args.flush_subnormals is not None:
        cfg.flush_subnormals = args.flush_subnormals
    if args.include_1d:
        cfg.skip_1d = False
    if args.strip_all_metadata:
        cfg.strip_all_metadata = True
    if args.no_strip_metadata:
        cfg.strip_metadata = False
    cfg.keep_meta = tuple(args.keep_meta)
    cfg.strip_meta = tuple(args.strip_meta)
    cfg.copy_companion = not args.no_copy_companion
    cfg.seed = args.seed

    try:
        report = sanitize.sanitize_checkpoint(src, dst, cfg)
    except CheckpointError as e:
        raise SystemExit(f"llmscan: {e}")

    print(report.format_text())
    if args.verify:
        audit_after = sanitize.audit_checkpoint(dst)
        print(
            f"verified:  {audit_after.risk_level} "
            f"(meta_findings={len(audit_after.metadata_findings)}, "
            f"container_findings={len(audit_after.container_findings)}, "
            f"-0.0={audit_after.negative_zero_count})"
        )
    if report_path is not None:
        atomic.write_text(report_path, json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n")
        print(f"wrote {report_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a redirected Windows console may not encode every path
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "audit":
        return _main_audit(raw_argv[1:])
    if raw_argv and raw_argv[0] == "sanitize":
        return _main_sanitize(raw_argv[1:])

    ap = argparse.ArgumentParser(
        prog="llmscan",
        description="Diff a suspect model against the base it claims to come from, one tensor at a time.",
        epilog="Additional subcommands: `llmscan audit <model>` and `llmscan sanitize <model> --out <dest>`.",
    )
    ap.add_argument("--base", required=True, help="base model: local directory, .safetensors or .gguf file, or a cached HF id")
    ap.add_argument("--suspect", required=True, help="suspect model, same forms as --base")
    ap.add_argument("--out", type=Path, help="output directory (default: out/<suspect>-vs-<base>)")
    ap.add_argument("-k", type=int, default=32, help="leading singular values kept per tensor (at least 1; default: 32)")
    ap.add_argument("--inventory-only", action="store_true", help="stop after the tensor inventory")
    ap.add_argument("--top", type=int, default=10, help="suspects to print from the ranking (default: 10)")
    ap.add_argument("--expected-kinds", type=rank.parse_kinds, default=rank.DEFAULT_EXPECTED_KINDS, metavar="KINDS",
                    help="comma-separated matrix kinds an abliteration may change (default: "
                         + ",".join(sorted(rank.DEFAULT_EXPECTED_KINDS)) + ")")
    ap.add_argument("--outlier-factor", type=rank.parse_factor, default=rank.DEFAULT_OUTLIER_FACTOR, metavar="X",
                    help="coarse outlier threshold for effective rank relative to peers and for projection gain "
                         "(default: 3); adaptive and directional checks also apply")
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="concurrent tensor workers for the delta scan (at least 1; default: 1, serial)")
    ap.add_argument("--max-memory", type=float, default=float(delta.DEFAULT_MAX_MEMORY_MIB), metavar="MIB",
                    help=f"working-memory budget in MiB for concurrent delta tensors "
                         f"(default: {delta.DEFAULT_MAX_MEMORY_MIB}; a single larger tensor still runs alone)")
    args = ap.parse_args(raw_argv)
    if args.k < 1:
        ap.error("-k must be at least 1")
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    if not math.isfinite(args.max_memory) or args.max_memory <= 0:
        ap.error("--max-memory must be a finite number above 0")
    max_memory_bytes = max(1, int(args.max_memory * 1024 * 1024))

    out = args.out or Path("out") / f"{_slug(args.suspect)}-vs-{_slug(args.base)}"
    out = _refuse_shared_location(out)
    base_path, suspect_path = resolve_model(args.base), resolve_model(args.suspect)
    pair = f"base: {base_path.resolve()}\nsuspect: {suspect_path.resolve()}\n"
    marker = out / "pair.txt"
    if any((out / name).is_symlink() for name in OUTPUTS):
        raise SystemExit(f"llmscan: {out} holds a symbolic link where llmscan writes; pass --out to choose another directory")
    if marker.is_file() and marker.stat().st_nlink > 1:
        raise SystemExit(f"llmscan: {marker} has other hard links, so llmscan did not create it; pass --out to choose another directory")
    if out.is_dir() and not marker.is_file() and any(out.iterdir()):
        raise SystemExit(f"llmscan: {out} is not empty and has no pair.txt from an earlier llmscan run; "
                         "pass --out to choose a new or empty directory")
    if marker.is_file() and (held := marker.read_text(encoding="utf-8", errors="replace")) != pair:
        raise SystemExit(f"llmscan: {out} holds a different comparison; pass --out to choose another directory\n"
                         + held.rstrip())
    _create_private_dirs(out)
    atomic.write_text(marker, pair)
    try:
        base_ckpt, suspect_ckpt = open_checkpoint(base_path), open_checkpoint(suspect_path)
    except CheckpointError as e:
        raise SystemExit(f"llmscan: {e}")

    with base_ckpt as base, suspect_ckpt as suspect:
        for label, ck in (("base:   ", base), ("suspect:", suspect)):
            print(f"{label} {ck.path}  ({len(ck.tensors)} tensors in {', '.join(f.name for f in ck.files)})")
        print()
        rows = inventory.compare(base, suspect)
        atomic.write(out / "inventory.csv", lambda tmp: inventory.write_csv(rows, tmp))
        summary = inventory.summarize(rows)
        for label, ck in (("base", base), ("suspect", suspect)):
            summary += "".join(f"\n{label}: ignored {n} ({why})" for n, why in ck.ignored.items())
        atomic.write_text(out / "inventory.txt", summary + "\n")
        print(summary + "\n")
        if not rows:
            print("llmscan: neither checkpoint contains any tensors", file=sys.stderr)
            return 1
        top = _rank(args, rows, out)  # written now, so a failed ΔW scan still leaves a ranking
        if args.inventory_only:
            print(top + "\n")
            print(f"wrote {out / 'inventory.csv'}\nwrote {out / 'ranking.csv'}")
            return 0
        try:
            directions = {}
            subspaces = {}
            spectra = {}
            atomic.write(
                out / "delta.csv",
                lambda tmp: delta.scan(
                    base, suspect, rows, tmp, k=args.k,
                    directions=directions, subspaces=subspaces, spectra=spectra,
                    jobs=args.jobs, max_memory_bytes=max_memory_bytes,
                ),
                keep_partial=True,
            )
        except NotImplementedError as e:
            print(f"ΔW scan stopped: {e}", file=sys.stderr)
            print(top + "\n")
            print(f"wrote {out / 'inventory.csv'}\nwrote {out / 'ranking.csv'}")
            return 2

    print(_rank(args, rows, out, out / "delta.csv", directions, subspaces, spectra) + "\n")
    from llmscan import plots  # matplotlib import is slow; only needed from here on

    drows = plots.read_rows(out / "delta.csv")
    pair = f"{_slug(args.suspect)}  vs  base {_slug(args.base)}"
    wrote_spectra = atomic.write(out / "spectra.png", lambda tmp: plots.plot_spectra(
        drows, tmp, f"Singular values of ΔW = W_suspect − W_base\n{pair}"))
    atomic.write(out / "effective_rank.png", lambda tmp: plots.plot_effective_rank(
        drows, tmp, f"Effective rank of ΔW by layer\n{pair}"))
    for name in ("inventory.csv", "delta.csv", "ranking.csv", "spectra.png", "effective_rank.png"):
        if name != "spectra.png" or wrote_spectra:
            print(f"wrote {out / name}")
    if not wrote_spectra and (out / "spectra.png").exists():
        print(f"llmscan: no tensor changed; {out / 'spectra.png'} is left over from an earlier run", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
