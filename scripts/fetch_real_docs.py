"""Download the public green bond documents and record provenance.

If your network blocks the downloads, download each URL in a browser, save it
under data/real/<file>, then run:  python scripts/fetch_real_docs.py --manifest-only

Every entry records the exact source URL, the access date and the SHA-256 of
the bytes that were read. URLs were located from the publishers' own sites /
search results; none are invented.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"
SOURCES = [
    {
        "id": "ifc_framework_2023",
        "file": "ifc_green_bond_framework_2023.pdf",
        "url": "https://www.ifc.org/content/dam/ifc/doc/2023/IFC-Green-Bond-Framework-Jan-2023.pdf",
        "title": "IFC Green Bond Framework (December 2022)",
        "doc_type": "framework",
        "doc_date": "December 2022",
        "publisher": "International Finance Corporation (World Bank Group)",
        "synthetic": False,
        "source_note": "Downloaded from ifc.org; cover states 'Green Bond Framework December 2022'.",
    },
    {
        "id": "ifc_impact_report_fy17",
        "file": "ifc_green_bond_impact_report_fy17.pdf",
        "url": "https://www.ifc.org/content/dam/ifc/doc/mgrt/201710-ifc-green-bond-impact-report-fy17-v2.pdf",
        "title": "IFC Green Bond Impact Report - Financial Year 2017",
        "doc_type": "impact_report",
        "doc_date": "October 2017 (fiscal year 2017)",
        "publisher": "International Finance Corporation (World Bank Group)",
        "synthetic": False,
        "source_note": "Downloaded from ifc.org; file name records FY17 impact report.",
    },
    {
        "id": "icma_gbp_2022",
        "file": "icma_green_bond_principles_2022.pdf",
        "url": "https://www.icmagroup.org/assets/documents/Sustainable-finance/2022-updates/Green-Bond-Principles_June-2022-280622.pdf",
        "title": "Green Bond Principles - Voluntary Process Guidelines for Issuing Green Bonds (June 2021 with June 2022 Appendix 1)",
        "doc_type": "principles",
        "doc_date": "June 2022",
        "publisher": "International Capital Market Association (ICMA)",
        "synthetic": False,
        "source_note": "Downloaded from icmagroup.org; cover and PDF metadata date June 2022.",
    },
]
USER_AGENT = "Mozilla/5.0 (GreenLine research prototype; documents are public green bond publications)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    ap.add_argument("--manifest-only", action="store_true", help="do not download; only hash files already present")
    args = ap.parse_args()
    REAL.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / "sources_real.json"
    previous = {}
    if manifest_path.exists():
        previous = {m["id"]: m for m in json.loads(manifest_path.read_text(encoding="utf-8"))}
    manifest = []
    today = date.today().isoformat()
    for src in SOURCES:
        dest = REAL / src["file"]
        if args.manifest_only:
            if not dest.exists():
                print(f"MISSING {dest}: download {src['url']} and save it there", file=sys.stderr)
                continue
        elif args.force or not dest.exists():
            try:
                import requests

                resp = requests.get(src["url"], headers={"User-Agent": USER_AGENT}, timeout=60)
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError("response was not a PDF")
                dest.write_bytes(resp.content)
                print(f"downloaded {src['id']} ({len(resp.content)} bytes)")
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {src['id']}: {exc}\n  Upload step: download {src['url']} in a browser, "
                      f"save it as {dest}, then rerun with --manifest-only", file=sys.stderr)
                continue
        old = previous.get(src["id"], {})
        entry = dict(src)
        entry.pop("file")
        entry["path"] = f"data/real/{src['file']}"
        entry["access_date"] = old.get("access_date") or today
        entry["sha256"] = sha256(dest)
        entry["bytes"] = dest.stat().st_size
        manifest.append(entry)
        print(f"{src['id']}: {entry['bytes']} bytes sha256={entry['sha256'][:16]}... accessed {entry['access_date']}")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path} with {len(manifest)} entries")
    return 0 if len(manifest) == len(SOURCES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
