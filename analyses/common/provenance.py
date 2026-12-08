"""Run manifests for the analysis scripts.

Every analysis script runs its ``main()`` inside ``run_manifest``::

    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))
        from provenance import run_manifest
        with run_manifest(__file__):
            main()

The manifest records, for one run:

- the command line and working directory;
- start and stop time (UTC), duration and exit status;
- the git commit of the repository and whether tracked files were modified;
- the Python version, platform and the versions of all imported
  third-party packages;
- the SHA-256 checksum of every file inside the repository that the run
  opened for reading (inputs) or for writing (outputs).

Files are detected with a Python audit hook on ``open``, so nothing has to be
declared per script. Files a script reads at import time, before the manifest
starts, are passed with ``inputs=[...]``. Files opened through native code that bypasses Python's
``open`` (for example memory-mapped indexes) are not seen.

Manifests are written to ``outputs/run_manifests/<analysis>/<script>_<UTC>.json``
(``outputs/`` is not tracked by git).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST_ROOT = REPO / "outputs" / "run_manifests"

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_active: dict | None = None
_hook_installed = False


def _audit_hook(event: str, args: tuple) -> None:
    """Collect repository files opened while a manifest is active."""
    if _active is None or event != "open":
        return
    path, mode, flags = args
    if isinstance(path, int) or path is None:
        return
    try:
        p = Path(os.fsdecode(path)).resolve()
    except (TypeError, ValueError, OSError):
        return
    if not p.is_relative_to(REPO) or p.is_relative_to(MANIFEST_ROOT):
        return
    rel = p.relative_to(REPO)
    if rel.parts[0] == ".git" or "__pycache__" in rel.parts:
        return
    if isinstance(mode, str):
        writes = any(c in mode for c in "wax+")
    else:
        writes = bool((flags or 0) & _WRITE_FLAGS)
    _active["outputs" if writes else "inputs"].add(rel)


def _sha256(path: Path) -> str | None:
    """Return the SHA-256 hex digest of a file, or None if it is not a file."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    """Run a git command in the repository and return its stripped output."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _package_versions() -> dict[str, str]:
    """Versions of the third-party distributions behind the imported modules."""
    top_level = {name.split(".")[0] for name in list(sys.modules)}
    top_level -= set(sys.stdlib_module_names)
    dists = importlib.metadata.packages_distributions()
    versions = {}
    for module in sorted(top_level):
        for dist in dists.get(module, []):
            try:
                versions[dist] = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError:
                pass
    return dict(sorted(versions.items()))


def _file_table(paths: set[Path]) -> list[dict]:
    """Path, size and checksum for each file, sorted by path."""
    rows = []
    for rel in sorted(paths):
        full = REPO / rel
        if full.is_file():
            rows.append({"path": rel.as_posix(), "bytes": full.stat().st_size, "sha256": _sha256(full)})
    return rows


@contextmanager
def run_manifest(script: str, inputs: Iterable[str | Path] = ()):
    """Record inputs, outputs, versions and timing of one script run.

    ``inputs`` lists files read before the manifest started (at import time).
    """
    global _active, _hook_installed
    if not _hook_installed:
        sys.addaudithook(_audit_hook)
        _hook_installed = True
    script_path = Path(script).resolve()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    _active = {"inputs": {Path(p).resolve().relative_to(REPO) for p in inputs}, "outputs": set()}
    status, error = "success", None
    try:
        yield
    except SystemExit as exc:
        status = "success" if exc.code in (0, None) else "failed"
        error = None if status == "success" else f"SystemExit({exc.code!r})"
        raise
    except BaseException as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        record, _active = _active, None
        stopped = datetime.now(timezone.utc)
        outputs = record["outputs"]
        inputs = record["inputs"] - outputs
        inputs.discard(script_path.relative_to(REPO))
        manifest = {
            "script": script_path.relative_to(REPO).as_posix(),
            "command": [sys.executable, *sys.argv],
            "working_directory": os.getcwd(),
            "started_utc": started.isoformat(timespec="seconds"),
            "stopped_utc": stopped.isoformat(timespec="seconds"),
            "duration_s": round(time.perf_counter() - t0, 2),
            "status": status,
            "error": error,
            "git_commit": _git("rev-parse", "HEAD"),
            "git_tracked_files_modified": bool(_git("status", "--porcelain", "--untracked-files=no")),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": _package_versions(),
            "script_sha256": _sha256(script_path),
            "inputs": _file_table(inputs),
            "outputs": _file_table(outputs),
        }
        analysis = script_path.parents[1].name
        out_dir = MANIFEST_ROOT / analysis
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = started.strftime("%Y%m%dT%H%M%SZ")
        out_file = out_dir / f"{script_path.stem}_{stamp}.json"
        out_file.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"run manifest: {out_file.relative_to(REPO)}", file=sys.stderr)
