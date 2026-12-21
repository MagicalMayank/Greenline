"""Quick setup check for a fresh GreenLine environment.

Run:  python scripts/verify_setup.py

Verifies dependencies import, manifest files exist, the database can be
ingested, and one mock-mode trap question is blocked with a linked span.
It writes to GREENLINE_DB (default data/greenline.db) if that database is empty.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ok = True

    def check(label: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        status = "ok  " if condition else "FAIL"
        print(f"{status} {label}{(' - ' + detail) if detail else ''}")
        ok = ok and condition

    try:
        import flask  # noqa: F401
        import pymupdf  # noqa: F401
        import pydantic  # noqa: F401
        import yaml  # noqa: F401
        import requests  # noqa: F401
        check("dependencies import", True)
    except Exception as exc:  # noqa: BLE001
        check("dependencies import", False, str(exc))
        return 1

    from greenline import config, db, ingest, pipeline
    from greenline.demo_scripts import DEMO_BY_KEY
    from greenline.llm import MockProvider

    manifests = ingest.load_source_manifests()
    missing = [s["path"] for s in manifests if not (ROOT / s["path"]).exists()]
    check("all manifest documents present", not missing, ", ".join(missing))

    db_path = Path(os.environ.get("GREENLINE_DB") or (ROOT / "data" / "greenline.db"))
    db.init_db(db_path)
    if not db.list_documents(db_path=db_path):
        ingest.ingest_all(reset=False, verbose=False, db_path=db_path)
    docs = db.list_documents(db_path=db_path)
    chunks = db.list_chunks(db_path=db_path)
    check("documents ingested", len(docs) == len(manifests), f"{len(docs)} documents, {len(chunks)} chunks")

    question = DEMO_BY_KEY["use_of_proceeds"]["question"]
    run = pipeline.run_pipeline(question, provider=MockProvider(), db_path=db_path, save=False)
    claim = run.claims[0] if run.claims else None
    check(
        "trap question is blocked with a contradicted claim",
        run.decision == "block_and_escalate" and claim is not None and claim.status == "contradicted",
        f"decision={run.decision}, severity={run.severity}",
    )
    check(
        "released evidence is not required for a blocked claim, but the span must exist",
        claim is not None and bool(claim.evidence) and claim.evidence[0].verified is True,
        (claim.evidence[0].quote[:60] if claim and claim.evidence else "no evidence"),
    )
    print("\nSetup verified." if ok else "\nSetup has problems; see FAIL lines above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
