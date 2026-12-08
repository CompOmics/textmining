"""Write SHA-256 checksums of the tracked input data and result tables.

Covers every file tracked by git under data/ and analyses/*/results/. Figures
are left out because SVG output of matplotlib is not byte-reproducible.

    python scripts/make_checksums.py          # rewrite CHECKSUMS.sha256
    sha256sum -c CHECKSUMS.sha256             # verify (from the repository root)

The output uses the sha256sum format, so it can be checked without Python.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "CHECKSUMS.sha256"


def tracked_files() -> list[str]:
    """Tracked files under data/ and analyses/*/results/, sorted."""
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "data", "analyses"],
                         capture_output=True, check=True).stdout.decode()
    files = [f for f in out.split("\0") if f]
    keep = [f for f in files if f.startswith("data/") or (f.startswith("analyses/") and f.split("/")[2:3] == ["results"])]
    return sorted(keep)


def sha256(path: Path) -> str:
    """SHA-256 hex digest of one file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    """Hash every selected file and write CHECKSUMS.sha256."""
    files = tracked_files()
    lines = [f"{sha256(REPO / f)}  {f}\n" for f in files]
    OUT.write_text("".join(lines))
    print(f"wrote {len(lines)} checksums to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
