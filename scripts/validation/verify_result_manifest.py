"""Verify retained result artifacts without model weights."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify_manifest(path):
    manifest = json.loads(path.read_text())
    for record in manifest["reports"]:
        path = ROOT / record["path"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Report size changed: {record['path']}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != record["sha256"]:
            raise ValueError(f"Report hash changed: {record['path']}")
    print(f"Verified {len(manifest['reports'])} unchanged reports.")


def main():
    verify_manifest(ROOT / "results/run_manifest.json")


if __name__ == "__main__":
    main()
