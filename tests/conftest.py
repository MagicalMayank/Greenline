from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from greenline import db, ingest  # noqa: E402


@pytest.fixture(scope="session")
def ingested_db(tmp_path_factory):
    """A temporary SQLite database with every manifest document ingested once.

    Tests that write runs or mutate rows must use `stateful_db` so this clean
    fixture stays read-only for the rest of the session."""
    db_path = tmp_path_factory.mktemp("greenline") / "test.db"
    db.init_db(db_path)
    for source in ingest.load_source_manifests():
        if not (ROOT / source["path"]).exists():
            continue
        doc, pages, chunks, _stats = ingest.extract_document(source)
        db.save_ingest(doc, pages, chunks, db_path=db_path)
    return db_path


@pytest.fixture()
def stateful_db(tmp_path, ingested_db):
    """A private copy of the ingested database for tests that write or mutate."""
    path = tmp_path / "stateful.db"
    shutil.copy(ingested_db, path)
    return path


@pytest.fixture(scope="session")
def synth_docs():
    return {s["id"]: s for s in ingest.load_source_manifests() if s.get("synthetic")}


@pytest.fixture(scope="session")
def real_docs():
    return {s["id"]: s for s in ingest.load_source_manifests() if not s.get("synthetic")}
