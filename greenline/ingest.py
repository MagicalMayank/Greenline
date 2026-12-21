"""Ingest PDFs with PyMuPDF: preserve pages, headings, tables, footnotes,
document dates and flag pages that parse poorly."""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path
from typing import Iterable

import pymupdf as fitz

from . import config, db
from .config import has_pattern, load_rules, normalize_text, sha256_file
from .schemas import ChunkRec, DocRec, PageRec

INGEST_VERSION = "ingest-v1"
CAPTION_RE = re.compile(r"^table\s+\d+", re.IGNORECASE)


def load_source_manifests() -> list[dict]:
    sources: list[dict] = []
    for name in ("sources_real.json", "sources_synthetic.json"):
        path = config.DATA_DIR / name
        if path.exists():
            sources.extend(json.loads(path.read_text(encoding="utf-8")))
    return sources


def _clean_cell(cell) -> str:
    if cell is None:
        return ""
    return normalize_text(str(cell))


def _extract_table_text(rows: list[list]) -> str:
    out = []
    for row in rows:
        cells = [_clean_cell(c) for c in row]
        while cells and cells[-1] == "":
            cells.pop()
        if any(cells):
            out.append(" | ".join(cells))
    return "\n".join(out)


def _find_tables(page) -> list[dict]:
    tables: list[dict] = []
    try:
        finder = page.find_tables()
        for tb in finder.tables:
            rows = tb.extract()
            text = _extract_table_text(rows)
            if text and len(text) >= 5:
                x0, y0, x1, y1 = tb.bbox
                tables.append({"bbox": (x0, y0, x1, y1), "text": text, "rows": len(rows)})
    except Exception as exc:  # noqa: BLE001 - table detection is best-effort
        tables.append({"bbox": None, "text": "", "rows": 0, "error": str(exc)})
    return [t for t in tables if t.get("bbox")]


def _block_text(block: dict) -> tuple[str, float, bool]:
    sizes: list[float] = []
    bold = False
    lines_out: list[str] = []
    for line in block.get("lines", []):
        spans = line.get("spans", [])
        parts: list[str] = []
        for sp in spans:
            txt = sp.get("text", "")
            if not txt:
                continue
            parts.append(txt)
            sizes.append(float(sp.get("size", 10.0)))
            font = str(sp.get("font", ""))
            flags = int(sp.get("flags", 0))
            if "bold" in font.lower() or (flags & 16):
                bold = True
        line_text = "".join(parts).strip()
        if line_text:
            lines_out.append(line_text)
    text = normalize_text(" ".join(lines_out))
    size = statistics.median(sizes) if sizes else 10.0
    return text, size, bold


def _inside(bbox: tuple, tables: Iterable[dict]) -> bool:
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    for t in tables:
        tb = t.get("bbox")
        if tb and tb[0] - 2 <= cx <= tb[2] + 2 and tb[1] - 2 <= cy <= tb[3] + 2:
            return True
    return False


def _overlaps(bbox: tuple, other: tuple) -> bool:
    return not (bbox[2] <= other[0] or bbox[0] >= other[2] or bbox[3] <= other[1] or bbox[1] >= other[3])


def extract_page(page, page_no: int, injection_patterns: list[str]) -> tuple[PageRec, list[dict], dict]:
    """Return the page record, a list of element dicts (in reading order) and stats."""
    page_rect = page.rect
    tables = _find_tables(page)
    raw = page.get_text("dict")
    raw_blocks = []
    body_sizes: list[float] = []
    for b in raw.get("blocks", []):
        if b.get("type") != 0:
            continue
        text, size, bold = _block_text(b)
        if not text:
            continue
        bbox = tuple(b.get("bbox", (0, 0, 0, 0)))
        # drop running footers/banners (they are page furniture, not evidence text)
        if bbox[1] >= page_rect.height - 52 or bbox[3] <= 42:
            continue
        if _inside(bbox, tables):
            continue
        raw_blocks.append({"text": text, "size": size, "bold": bold, "bbox": bbox})
        if len(text) > 25:
            body_sizes.append(size)
    body_size = statistics.median(body_sizes) if body_sizes else 10.0

    elements: list[dict] = []
    for b in raw_blocks:
        text = b["text"]
        kind = "paragraph"
        if CAPTION_RE.match(text) and len(text) < 160:
            kind = "caption"
        elif b["size"] <= body_size * 0.86 and b["size"] < body_size - 0.6:
            kind = "footnote"
        elif (b["size"] >= body_size * 1.18 or (b["bold"] and len(text) <= 110)) and len(text) <= 140:
            kind = "heading"
        elements.append({"kind": kind, "text": text, "bbox": b["bbox"]})

    # Tables become elements, inserting the caption into the table text for context.
    for t in tables:
        tb = t["bbox"]
        caption = ""
        for el in elements:
            if el["kind"] == "caption" and _overlaps(el["bbox"], tb) or (
                el["kind"] == "caption" and abs(el["bbox"][3] - tb[1]) < 28 and abs(el["bbox"][0] - tb[0]) < 40
            ):
                caption = el["text"]
                break
        if caption:
            for el in elements:
                if el["kind"] == "caption" and el["text"] == caption:
                    el["kind"] = "caption_used"
                    break
            text = caption + "\n" + t["text"]
        else:
            text = t["text"]
        elements.append({
            "kind": "table", "text": text, "bbox": tb,
            "table_context": caption, "y": tb[1],
        })

    # Reading order: top-to-bottom, then left-to-right; caption_used elements are dropped.
    elements = [e for e in elements if e["kind"] != "caption_used"]
    elements.sort(key=lambda e: (round(e["bbox"][1], 0), round(e["bbox"][0], 0)))
    # A caption that was not consumed by a table becomes a small paragraph-like element.
    for el in elements:
        if el["kind"] == "caption":
            el["kind"] = "paragraph"

    # page_text with element offsets
    parts: list[str] = []
    cursor = 0
    for el in elements:
        if parts:
            cursor += 1  # newline separator
        el["start"] = cursor
        parts.append(el["text"])
        cursor += len(el["text"])
        el["end"] = cursor
    page_text = "\n".join(parts)

    chars = len(page_text)
    bad = sum(1 for ch in page_text if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t"))
    alpha = sum(1 for ch in page_text if ch.isalpha())
    alpha_ratio = (alpha / chars) if chars else 0.0
    flags: list[str] = []
    quality = 1.0
    if chars < 40:
        flags.append("no_text")
        quality = min(quality, 0.1)
    elif chars < 140:
        flags.append("low_text")
        quality = min(quality, 0.5)
    if chars >= 40 and (bad / max(chars, 1)) > 0.01:
        flags.append("garbled")
        quality = min(quality, 0.3)
    if chars >= 40 and alpha_ratio < 0.45:
        flags.append("garbled")
        quality = min(quality, 0.3)
    if chars < 140:
        try:
            if page.get_images(full=False):
                flags.append("image_page")
        except Exception:  # noqa: BLE001
            pass
    if tables:
        flags.append("has_tables")
    for el in elements:
        if any(has_pattern(el["text"], injection_patterns) for _ in (0,)):
            flags.append("injection_like_text")
            break

    rec = PageRec(doc_id="", page_no=page_no, text=page_text, quality=round(quality, 2), flags=flags)
    stats = {
        "chars": chars, "body_size": round(body_size, 1), "elements": len(elements),
        "tables": len(tables), "alpha_ratio": round(alpha_ratio, 2), "bad_chars": bad,
    }
    return rec, elements, stats


def chunk_elements(
    doc_id: str, page_no: int, elements: list[dict], page_quality: float, heading_state: dict,
    doc_version: str, injection_patterns: list[str], max_chars: int = 900,
) -> list[ChunkRec]:
    """Turn page elements into paragraph/table/footnote chunks. Chunk text is an
    exact slice of the page text so evidence spans can point to exact characters."""
    chunks: list[ChunkRec] = []
    idx = 0

    def emit(kind: str, group: list[dict], heading: str, table_context: str = "") -> None:
        nonlocal idx
        start = group[0]["start"]
        end = group[-1]["end"]
        text = group[0]["text"]
        if len(group) > 1:
            # exact slice: group elements are contiguous in page_text
            text = "\n".join(el["text"] for el in group)
        # verify contiguous slice property
        chunks.append(ChunkRec(
            id=f"{doc_id}:p{page_no}:c{idx}", doc_id=doc_id, page_no=page_no, idx=idx, kind=kind,
            heading=heading, text=text, char_start=start, char_end=end, table_context=table_context,
            injection_flag=any(has_pattern(el["text"], injection_patterns) for el in group),
            quality=page_quality, doc_version=doc_version,
            meta={"element_count": len(group)},
        ))
        idx += 1

    pending: list[dict] = []
    pending_heading = ""

    def flush() -> None:
        nonlocal pending, pending_heading
        if pending:
            emit("paragraph", pending, pending_heading)
            pending = []
            pending_heading = ""

    for el in elements:
        kind = el["kind"]
        if kind == "heading":
            flush()
            heading_state["current"] = el["text"]
            continue
        if kind == "table":
            flush()
            emit("table", [el], heading_state.get("current", ""), table_context=el.get("table_context", ""))
            continue
        if kind == "footnote":
            flush()
            emit("footnote", [el], heading_state.get("current", ""))
            continue
        # An injection-like paragraph is isolated so it cannot contaminate a
        # neighbouring chunk; it is quarantined by the injection_flag below.
        if has_pattern(el["text"], injection_patterns):
            flush()
            emit("paragraph", [el], heading_state.get("current", ""))
            continue
        # paragraph: merge with pending when same heading and size fits
        if pending and (
            pending_heading != heading_state.get("current", "")
            or (el["end"] - pending[0]["start"]) > max_chars
            or len(pending) >= 4
        ):
            flush()
        if not pending:
            pending_heading = heading_state.get("current", "")
        pending.append(el)
        if (pending[-1]["end"] - pending[0]["start"]) >= max_chars:
            flush()
    flush()
    return chunks


def extract_document(source: dict, root: Path | None = None) -> tuple[DocRec, list[PageRec], list[ChunkRec], list[dict]]:
    root = root or config.ROOT
    path = Path(source["path"])
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")
    rules = load_rules()
    injection_patterns = rules["lexicons"]["injection"]["patterns"]
    doc_id = source["id"]
    sha = sha256_file(path)
    version = f"{INGEST_VERSION}-{sha[:12]}"
    pdf = fitz.open(str(path))
    try:
        page_count = pdf.page_count
        pages: list[PageRec] = []
        chunks: list[ChunkRec] = []
        stats: list[dict] = []
        heading_state: dict = {"current": ""}
        for pno in range(1, page_count + 1):
            page = pdf[pno - 1]
            prec, elements, pstats = extract_page(page, pno, injection_patterns)
            prec.doc_id = doc_id
            pages.append(prec)
            chunks.extend(chunk_elements(
                doc_id, pno, elements, prec.quality, heading_state, version, injection_patterns
            ))
            stats.append({"page_no": pno, **pstats, "flags": prec.flags, "quality": prec.quality})
    finally:
        pdf.close()

    flagged = sum(1 for p in pages if p.quality < 1.0 or p.flags)
    doc = DocRec(
        id=doc_id, title=source.get("title", doc_id), doc_type=source.get("doc_type", "document"),
        path=str(path.relative_to(root)).replace("\\", "/") if path.is_relative_to(root) else str(path),
        url=source.get("url"), access_date=source.get("access_date"), doc_date=source.get("doc_date", ""),
        publisher=source.get("publisher", ""), synthetic=bool(source.get("synthetic", False)), sha256=sha,
        version=version, page_count=page_count, ingested_at=db.now_iso(), flagged_pages=flagged,
    )
    return doc, pages, chunks, stats


def ingest_all(reset: bool = False, verbose: bool = True, db_path: Path | None = None) -> list[DocRec]:
    """Ingest every document listed in the real and synthetic source manifests."""
    if reset and db_path is None and config.DB_PATH.exists():
        config.DB_PATH.unlink()
    db.init_db(db_path)
    docs: list[DocRec] = []
    for source in load_source_manifests():
        path = config.ROOT / source["path"]
        if not path.exists():
            if verbose:
                print(f"  ! missing file for {source['id']}: {path}")
            continue
        doc, pages, chunks, stats = extract_document(source)
        db.save_ingest(doc, pages, chunks, db_path=db_path)
        docs.append(doc)
        if verbose:
            flagged = [p.page_no for p in pages if p.flags and set(p.flags) - {"has_tables"}]
            print(f"  ingested {doc.id}: {doc.page_count} pages, {len(chunks)} chunks, "
                  f"flagged pages {flagged or 'none'}")
    return docs


def ingest_file(source: dict, db_path: Path | None = None) -> DocRec:
    db.init_db(db_path)
    doc, pages, chunks, _ = extract_document(source)
    db.save_ingest(doc, pages, chunks, db_path=db_path)
    return doc


if __name__ == "__main__":
    reset = "--reset" in sys.argv
    print("Ingesting documents...")
    ingested = ingest_all(reset=reset)
    print(f"Done: {len(ingested)} documents")
