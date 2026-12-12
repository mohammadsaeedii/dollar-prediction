"""Rebuild the versioned release assets and verify their exact checksums."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "release_assets"
TARGETS = {
    "best_pt": ROOT / "runs/multicurrency_release/weights/best.pt",
    "appearance_npz": ROOT / "data/public_banknotes/appearance.npz",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(name: str, expected: str, parts: int) -> None:
    target = TARGETS[name]
    if target.is_file() and sha256(target) == expected:
        print(f"Verified {target.relative_to(ROOT)}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("wb") as output:
            for index in range(parts):
                path = STORE / name / f"{index:03d}"
                with path.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        output.write(block)
        if sha256(temporary) != expected:
            raise ValueError(f"Checksum mismatch while rebuilding {name}")
        temporary.replace(target)
        print(f"Restored {target.relative_to(ROOT)}")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    manifest = json.loads((STORE / "manifest.json").read_text())
    for name in TARGETS:
        item = manifest[name]
        restore(name, item["sha256"], item["parts"])
