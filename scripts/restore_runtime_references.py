"""Download optional catalogue scans used for the full Iranian-note coverage."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_million_rial import download_sources


if __name__ == "__main__":
    download_sources()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/restore_banknote_references.py")],
        cwd=ROOT,
        check=True,
    )
    print("Optional runtime references restored and verified.")
