"""Environmental-data installation and verification for the native environment.

The native environment (``environment="native_woa23_giss"``, the v0.3.0 default)
reads three products that are too large for the Git history and are therefore
distributed outside it (see ``docs/environment_data.md``):

* the original NASA GISS v1.1 seawater d18O file;
* the prepared WOA23 0.25 degree temperature product;
* the original NOAA ETOPO 2022 60 arc-second bedrock file.

This module is standard-library only and does nothing at import. Command line::

    foramcalcipy-data status            # what is installed, where, and its state
    foramcalcipy-data install           # download + verify what is missing
    foramcalcipy-data verify            # re-hash every installed file
    python -m foramcalcipy ...          # equivalent when the script is not on PATH

Rules: every file is checked against the SHA-256 and size in the packaged
manifest (``catalog/environmental_data_manifest.json``) before it is placed; a
download goes to a temporary ``.part`` file and is renamed only after
verification; an existing file that fails verification is **never** overwritten
or deleted without ``--force``; the original datasets are never modified.
Per-file environment variables (``FORAMCALCIPY_GISS_D18O``,
``FORAMCALCIPY_WOA_TEMPERATURE``, ``FORAMCALCIPY_ETOPO``) take precedence over
the installation directory, and ``FORAMCALCIPY_DATA_DIR`` relocates the whole
``raw/`` + ``native/`` tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DATA_DIR_ENV_VAR",
    "DataAsset",
    "DataInstallError",
    "asset_path",
    "data_root",
    "install",
    "load_manifest",
    "main",
    "missing_assets_message",
    "sha256_file",
    "status",
    "verify",
]

DATA_DIR_ENV_VAR = "FORAMCALCIPY_DATA_DIR"
_MANIFEST = Path(__file__).resolve().parent / "catalog" / "environmental_data_manifest.json"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHUNK = 1 << 22

STATE_OK = "ok"
STATE_MISSING = "missing"
STATE_SIZE = "wrong_size"
STATE_CORRUPT = "checksum_mismatch"


class DataInstallError(RuntimeError):
    """An environmental product could not be installed or verified."""


@dataclass(frozen=True)
class DataAsset:
    id: str
    filename: str
    install_dir: str
    role: str
    env_var: str
    bytes: int
    sha256: str
    derived: bool
    release_asset: str
    upstream_url: "str | None"
    attribution: str
    derived_from: "dict | None" = None


def load_manifest() -> "tuple[dict, list[DataAsset]]":
    """The packaged manifest (header dict) and its `DataAsset` records."""
    with open(_MANIFEST, encoding="utf-8") as fh:
        raw = json.load(fh)
    assets = [
        DataAsset(
            id=a["id"], filename=a["filename"], install_dir=a["install_dir"], role=a["role"],
            env_var=a["env_var"], bytes=int(a["bytes"]), sha256=a["sha256"], derived=bool(a["derived"]),
            release_asset=a["release_asset"], upstream_url=a.get("upstream_url"),
            attribution=a["attribution"], derived_from=a.get("derived_from"),
        )
        for a in raw["assets"]
    ]
    return raw, assets


def data_root() -> Path:
    """Directory holding ``raw/`` and ``native/``.

    ``FORAMCALCIPY_DATA_DIR`` if set; else the ``data/`` folder of a source
    checkout (editable install); else a per-user directory
    (``%LOCALAPPDATA%\\ForamCalcipy`` on Windows, ``$XDG_DATA_HOME/foramcalcipy``
    or ``~/.local/share/foramcalcipy`` elsewhere).
    """
    env = os.environ.get(DATA_DIR_ENV_VAR)
    if env:
        return Path(env)
    if (_REPO_ROOT / "pyproject.toml").exists() and (_REPO_ROOT / "src" / "foramcalcipy").is_dir():
        return _REPO_ROOT / "data"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ForamCalcipy"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "foramcalcipy"


def _by_id(asset_id: str) -> DataAsset:
    for a in load_manifest()[1]:
        if a.id == asset_id:
            return a
    raise KeyError(asset_id)


def asset_path(asset: "DataAsset | str") -> Path:
    """Where the library looks for ``asset``: its environment variable if set,
    else ``<data_root>/<install_dir>/<filename>``."""
    a = _by_id(asset) if isinstance(asset, str) else asset
    env = os.environ.get(a.env_var)
    return Path(env) if env else data_root() / a.install_dir / a.filename


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _state(asset: DataAsset, path: Path, *, full: bool) -> str:
    if not path.is_file():
        return STATE_MISSING
    if path.stat().st_size != asset.bytes:
        return STATE_SIZE
    if full and sha256_file(path) != asset.sha256:
        return STATE_CORRUPT
    return STATE_OK


def status(*, full: bool = False) -> "list[dict]":
    """One record per asset: ``path``, ``state`` and ``overridden`` (env var in use).

    Without ``full`` only existence and size are checked (instant); with it the
    SHA-256 is computed too."""
    out = []
    for a in load_manifest()[1]:
        p = asset_path(a)
        out.append({"id": a.id, "filename": a.filename, "path": str(p), "bytes": a.bytes,
                    "state": _state(a, p, full=full), "overridden": bool(os.environ.get(a.env_var)),
                    "env_var": a.env_var})
    return out


def verify() -> "list[dict]":
    """`status` with full SHA-256 verification."""
    return status(full=True)


def missing_assets_message(path: "Path | str", asset_id: str) -> str:
    """Actionable text for a missing/unreadable product (used by the loaders)."""
    a = _by_id(asset_id)
    return (f"{a.filename} not found at: {path}. Run `foramcalcipy-data install` (or "
            f"`python -m foramcalcipy install`) to download and verify the environmental data, "
            f"or set {a.env_var} to an existing copy. Use `foramcalcipy-data status` to see what is installed.")


def _urls(asset: DataAsset, header: dict, source: str) -> "list[tuple[str, str]]":
    release = (f"release", header["release_base_url"] + asset.release_asset)
    upstream = ("upstream", asset.upstream_url) if asset.upstream_url else None
    if source == "release":
        return [release]
    if source == "upstream":
        if upstream is None:
            raise DataInstallError(
                f"{asset.filename} is a ForamCalcipy-derived product with no upstream download; use "
                "--source release, --from-dir, or rebuild it with scripts/prepare_woa23_native.py "
                f"from {asset.derived_from['filename'] if asset.derived_from else 'the original file'}.")
        return [upstream]
    return [release] + ([upstream] if upstream else [])


def _download(url: str, dest: Path, expected: int, say) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "foramcalcipy-data"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or expected)
        done, shown = 0, -1
        while True:
            block = resp.read(_CHUNK)
            if not block:
                break
            out.write(block)
            done += len(block)
            pct = int(100 * done / max(total, 1)) // 10 * 10
            if pct != shown:
                shown = pct
                say(f"    {done / 1e6:8.1f} / {total / 1e6:.1f} MB")


def install(*, dest: "Path | None" = None, source: str = "auto", from_dir: "Path | None" = None,
            only: "list[str] | None" = None, force: bool = False, say=print) -> "list[dict]":
    """Download (or copy from ``from_dir``) and verify the missing products.

    ``dest`` overrides `data_root`. Existing files that verify are left alone;
    existing files that do not verify raise `DataInstallError` unless ``force``.
    Returns the final `status` records (full verification of what was handled).
    """
    if source not in ("auto", "release", "upstream"):
        raise ValueError("source must be 'auto', 'release' or 'upstream'.")
    header, assets = load_manifest()
    wanted = [a for a in assets if only is None or a.id in only]
    if only:
        unknown = set(only) - {a.id for a in assets}
        if unknown:
            raise DataInstallError(f"Unknown asset id(s) {sorted(unknown)}; valid: {[a.id for a in assets]}.")
    failures = []
    for a in wanted:
        target = (dest / a.install_dir / a.filename) if dest is not None else asset_path(a)
        if target.exists():
            st = _state(a, target, full=True)
            if st == STATE_OK:
                say(f"[ok]      {a.filename}: already installed and verified ({target})")
                continue
            if not force:
                failures.append(f"{a.filename}: an existing file at {target} fails verification ({st}); it was NOT "
                                "overwritten. Move it away or re-run with --force.")
                continue
            say(f"[force]   {a.filename}: replacing the existing file that failed verification ({st}).")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        try:
            if from_dir is not None:
                src = Path(from_dir) / a.filename
                if not src.is_file():
                    raise DataInstallError(f"{src} not found")
                shutil.copyfile(src, part)
            else:
                errors = []
                for label, url in _urls(a, header, source):
                    say(f"[get]     {a.filename} <- {label}: {url}")
                    try:
                        _download(url, part, a.bytes, say)
                        break
                    except (urllib.error.URLError, OSError, TimeoutError) as exc:
                        errors.append(f"{label} ({url}): {exc}")
                        part.unlink(missing_ok=True)
                else:
                    raise DataInstallError("download failed: " + "; ".join(errors))
            st = _state(a, part, full=True)
            if st != STATE_OK:
                raise DataInstallError(
                    f"downloaded file failed verification ({st}; expected {a.bytes} bytes, SHA-256 {a.sha256}). "
                    "It was discarded; nothing was installed.")
            os.replace(part, target)
            say(f"[done]    {a.filename}: installed and verified at {target}")
        except DataInstallError as exc:
            part.unlink(missing_ok=True)
            failures.append(f"{a.filename}: {exc}")
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    if failures:
        raise DataInstallError("Environmental data installation incomplete:\n  - " + "\n  - ".join(failures))
    return status(full=True)


def _fmt(records: "list[dict]") -> str:
    lines = []
    for r in records:
        note = f"  [{r['env_var']} override]" if r["overridden"] else ""
        lines.append(f"{r['state']:<18} {r['filename']}  ({r['bytes'] / 1e6:.1f} MB)\n{'':<19}{r['path']}{note}")
    return "\n".join(lines)


def main(argv: "list[str] | None" = None) -> int:
    ap = argparse.ArgumentParser(prog="foramcalcipy-data", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="show installed products (existence and size only)")
    sub.add_parser("verify", help="show installed products with full SHA-256 verification")
    sub.add_parser("manifest", help="print the packaged manifest")
    sub.add_parser("path", help="print the data directory in use")
    ins = sub.add_parser("install", help="download and verify the missing products")
    ins.add_argument("--dest", type=Path, default=None, help="install under DEST/raw and DEST/native (default: the data directory in use)")
    ins.add_argument("--source", choices=("auto", "release", "upstream"), default="auto",
                     help="auto: GitHub Release asset, then upstream where one exists (default)")
    ins.add_argument("--from-dir", type=Path, default=None, help="offline: copy files named as in the manifest from this folder")
    ins.add_argument("--only", nargs="+", default=None, metavar="ID", help="asset ids (see `manifest`)")
    ins.add_argument("--force", action="store_true", help="replace an existing file that fails verification")
    args = ap.parse_args(argv)
    if args.cmd == "path":
        print(data_root())
        return 0
    if args.cmd == "manifest":
        print(json.dumps(load_manifest()[0], indent=2))
        return 0
    if args.cmd in ("status", "verify"):
        recs = verify() if args.cmd == "verify" else status()
        print(_fmt(recs))
        return 0 if all(r["state"] == STATE_OK for r in recs) else 1
    try:
        recs = install(dest=args.dest, source=args.source, from_dir=args.from_dir, only=args.only, force=args.force)
    except DataInstallError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(_fmt(recs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
