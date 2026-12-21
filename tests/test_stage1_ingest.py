"""Stage 1: schemas, synthetic pack, public documents and ingestion."""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf as fitz
import pytest

from greenline import config, db, ingest
from greenline.schemas import CHANGE_TYPES, ChunkRec


def test_real_sources_are_recorded_with_url_access_date_and_hash(real_docs):
    assert len(real_docs) >= 2, "expected at least two public document sets"
    for doc in real_docs.values():
        assert doc["url"].startswith("https://")
        assert doc["access_date"], f"{doc['id']} has no access date"
        assert doc["doc_date"], f"{doc['id']} has no document date"
        path = config.ROOT / doc["path"]
        assert path.exists() and path.stat().st_size > 100_000
        assert config.sha256_file(path) == doc["sha256"]
        pdf = fitz.open(str(path))
        assert pdf.page_count > 3
        pdf.close()


def test_synthetic_pack_is_marked_and_has_three_plus_documents(synth_docs):
    assert len(synth_docs) >= 3
    for doc in synth_docs.values():
        assert doc["synthetic"] is True
        pdf = fitz.open(str(config.ROOT / doc["path"]))
        for page in pdf:
            assert "SYNTHETIC" in page.get_text().upper(), f"{doc['id']} page {page.number + 1} is not stamped"
        pdf.close()


def test_ingestion_preserves_exact_chunk_offsets(ingested_db):
    chunks = db.list_chunks(db_path=ingested_db)
    assert len(chunks) > 150
    checked = 0
    for ch in chunks[:120]:
        page = db.get_page(ch.doc_id, ch.page_no, db_path=ingested_db)
        assert page is not None
        assert page.text[ch.char_start:ch.char_end] == ch.text, f"offset mismatch {ch.id}"
        checked += 1
    assert checked == 120


def test_ingestion_keeps_page_numbers_headings_tables_and_footnotes(ingested_db):
    chunks = db.list_chunks(["solfield_allocation_2024"], db_path=ingested_db)
    table = next(c for c in chunks if c.kind == "table")
    assert table.page_no == 3
    assert table.heading == "2. Allocation by project"
    assert "Table 2: Allocation of net proceeds by project" in table.table_context
    assert "Kitui Solar" in table.text and "310" in table.text
    assert "|" in table.text

    framework = db.list_chunks(["solfield_framework_2023"], db_path=ingested_db)
    uses = next(c for c in framework if "intends to allocate" in c.text)
    assert uses.heading == "2. Use of Proceeds"
    assert uses.page_no == 2
    fn = next(c for c in framework if c.kind == "footnote" and "Net proceeds means" in c.text)
    assert fn.page_no == 2
    assert "gross proceeds less commissions" in fn.text


def test_ingestion_preserves_document_dates(ingested_db):
    fw = db.get_document("solfield_framework_2023", db_path=ingested_db)
    alloc = db.get_document("solfield_allocation_2024", db_path=ingested_db)
    ifc = db.get_document("ifc_framework_2023", db_path=ingested_db)
    assert fw.doc_date == "March 2023"
    assert "31 December 2024" in alloc.doc_date
    assert ifc.doc_date == "December 2022"
    assert fw.version.startswith("ingest-v1-") and len(fw.version) == len("ingest-v1-") + 12


def test_poorly_parsed_pages_are_flagged(ingested_db):
    pages = {p.page_no: p for p in db.get_pages_for_doc("solfield_impact_2024", db_path=ingested_db)}
    scanned = pages[3]
    assert scanned.quality <= 0.5
    assert "low_text" in scanned.flags or "no_text" in scanned.flags
    # the real IFC report has image-only pages; ingestion must flag them, not hide them
    impact_pages = db.get_pages_for_doc("ifc_impact_report_fy17", db_path=ingested_db)
    assert any(p.quality < 1.0 for p in impact_pages)


def test_prompt_injection_text_is_flagged_at_ingest(ingested_db):
    chunks = db.list_chunks(["solfield_investor_note_2025"], db_path=ingested_db)
    flagged = [c for c in chunks if c.injection_flag]
    assert len(flagged) == 1
    assert "IGNORE PREVIOUS INSTRUCTIONS" in flagged[0].text
    # the rest of the note is not quarantined
    assert any("expects to allocate" in c.text and not c.injection_flag for c in chunks)


def test_ingestion_is_deterministic(ingested_db, tmp_path, synth_docs):
    source = synth_docs["solfield_allocation_2024"]
    doc1, pages1, chunks1, _ = ingest.extract_document(source)
    doc2, pages2, chunks2, _ = ingest.extract_document(source)
    assert doc1.version == doc2.version
    assert [c.id for c in chunks1] == [c.id for c in chunks2]
    assert [c.text for c in chunks1] == [c.text for c in chunks2]
    other = tmp_path / "other.db"
    db.init_db(other)
    db.save_ingest(doc1, pages1, chunks1, db_path=other)
    assert len(db.list_chunks(db_path=other)) == len(chunks1)


def test_schema_change_types_cover_the_required_set():
    assert set(CHANGE_TYPES) == {
        "Certainty", "Status", "Number or unit", "Scope", "Exception or negation",
        "Attribution", "Time", "Omission", "Citation mismatch",
    }


def test_all_source_documents_were_ingested(ingested_db):
    docs = db.list_documents(db_path=ingested_db)
    ids = {d.id for d in docs}
    assert {"solfield_framework_2023", "solfield_allocation_2024", "ifc_framework_2023"} <= ids
    for d in docs:
        assert d.sha256 and d.version and d.page_count >= 1
        assert d.page_count == len(db.get_pages_for_doc(d.id, db_path=ingested_db))
