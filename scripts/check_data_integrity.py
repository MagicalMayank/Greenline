"""Verify provenance records for the public and synthetic document packs.

Run:  python scripts/check_data_integrity.py

Checks that every manifest entry has an existing file, that recorded SHA-256
digests match the bytes on disk, that public sources carry a URL and access
date, and that every synthetic page is stamped SYNTHETIC.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    problems: list[str] = []
    for manifest in ("data/sources_real.json", "data/sources_synthetic.json"):
        entries = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
        for e in entries:
            path = ROOT / e["path"]
            label = f"{manifest}:{e['id']}"
            if not path.exists():
                problems.append(f"{label}: missing file {e['path']}")
                continue
            digest = sha256(path)
            if e.get("sha256") and e["sha256"] != digest:
                problems.append(f"{label}: sha256 mismatch (recorded {e['sha256'][:12]}, file {digest[:12]})")
            if e.get("bytes") and e["bytes"] != path.stat().st_size:
                problems.append(f"{label}: byte count mismatch")
            if not e.get("synthetic"):
                if not e.get("url") or not e.get("access_date"):
                    problems.append(f"{label}: public source needs a URL and access date")
            else:
                import pymupdf as fitz

                with fitz.open(path) as pdf:
                    for i, page in enumerate(pdf, start=1):
                        if "SYNTHETIC" not in (page.get_text() or "").upper():
                            problems.append(f"{label}: page {i} is not stamped SYNTHETIC")
            print(f"ok  {e['id']:<32} {e['path']}  sha256={digest[:12]}  synthetic={bool(e.get('synthetic'))}")
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(" -", p)
        return 1
    print("\nAll manifest entries verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
