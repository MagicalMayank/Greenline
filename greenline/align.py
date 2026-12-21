"""Evidence alignment: exact page spans for the cited passage plus related
definitions, footnotes and exception/conditional text from the same document."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import db
from .config import content_stems, load_rules, locate_span
from .schemas import ChunkRec, DocRec, EvidenceSpan, PageRec
from .signals import (
    SentenceWindow,
    align_sentence_window,
    condition_cues,
    definition_hits,
    negation_info,
)

ROLES = ("primary", "definition", "footnote", "exception", "supporting")


@dataclass
class Alignment:
    primary: EvidenceSpan | None = None
    related: list[EvidenceSpan] = field(default_factory=list)
    window: SentenceWindow | None = None
    best_sentence: str = ""
    page: PageRec | None = None
    doc: DocRec | None = None
    chunk: ChunkRec | None = None
    span_verified: bool = False

    @property
    def all_spans(self) -> list[EvidenceSpan]:
        return ([self.primary] if self.primary else []) + list(self.related)


def make_span(
    span_id: str, role: str, chunk: ChunkRec, page: PageRec, doc: DocRec | None,
    quote: str, method: str, note: str = "",
) -> EvidenceSpan | None:
    """Locate `quote` exactly in the page text. Returns None if it is not present."""
    prefer = (chunk.char_start, chunk.char_end)
    loc = locate_span(page.text, quote, prefer=prefer) or locate_span(page.text, quote)
    if loc is None:
        return None
    start, end = loc
    return EvidenceSpan(
        span_id=span_id, role=role, doc_id=chunk.doc_id, doc_title=doc.title if doc else chunk.doc_id,
        doc_date=doc.doc_date if doc else "", page_no=chunk.page_no, chunk_id=chunk.id,
        quote=page.text[start:end], char_start=start, char_end=end, verified=True,
        method=method, note=note,
    )


def _related_candidates(claim_text: str, anchor_text: str, chunk: ChunkRec, all_chunks: list[ChunkRec]):
    rules = load_rules()
    anchor_stems = content_stems(claim_text) | content_stems(anchor_text)
    out: list[tuple[int, int, str, ChunkRec]] = []
    for c in all_chunks:
        if c.id == chunk.id or c.injection_flag or c.quality <= 0.15:
            continue
        stems = content_stems(c.text)
        shared = len(anchor_stems & stems)
        is_def = bool(definition_hits(c.text, rules))
        neg = negation_info(c.text, rules)
        cond = condition_cues(c.text, rules)
        score = 0
        role = ""
        if c.kind == "footnote":
            if c.page_no == chunk.page_no or shared >= 2:
                score = 3 + (2 if shared >= 2 else 0)
                role = "definition" if is_def else "footnote"
        elif is_def and shared >= 1:
            score = 2 + min(shared, 3)
            role = "definition"
        elif (neg["has_exception"] or cond) and shared >= 2 and abs(c.page_no - chunk.page_no) <= 1:
            score = 1 + min(shared, 3)
            role = "exception"
        if score:
            out.append((score, shared, role, c))
    out.sort(key=lambda x: (-x[0], x[3].page_no, x[3].idx))
    picked: list[tuple[str, ChunkRec]] = []
    seen_text = set()
    for _score, _shared, role, c in out:
        key = c.text[:80]
        if key in seen_text:
            continue
        seen_text.add(key)
        picked.append((role, c))
        if len(picked) >= 4:
            break
    return picked


def align_claim(claim_text: str, chunk: ChunkRec, db_path=None, docs: dict[str, DocRec] | None = None) -> Alignment:
    """Align a claim against a cited chunk and return verified page spans."""
    page = db.get_page(chunk.doc_id, chunk.page_no, db_path=db_path)
    docs = docs if docs is not None else {d.id: d for d in db.list_documents(db_path=db_path)}
    doc = docs.get(chunk.doc_id)
    al = Alignment(chunk=chunk, page=page, doc=doc)
    if page is None:
        return al
    window = align_sentence_window(claim_text, chunk.text)
    al.window = window
    al.best_sentence = window.best_sentence if window else ""
    quote = window.quote if window else chunk.text[:400]
    span = make_span(f"{chunk.id}:primary", "primary", chunk, page, doc, quote, "deterministic_sentence_alignment")
    al.primary = span
    al.span_verified = span is not None
    # related text from the same document (footnotes, definitions, exceptions)
    doc_chunks = db.list_chunks([chunk.doc_id], db_path=db_path)
    for i, (role, c) in enumerate(_related_candidates(claim_text, quote, chunk, doc_chunks)):
        cpage = db.get_page(c.doc_id, c.page_no, db_path=db_path)
        if cpage is None:
            continue
        rquote = c.text
        if len(rquote) > 420:
            w2 = align_sentence_window(claim_text, c.text)
            rquote = w2.quote if w2 and w2.shared_count >= 1 else c.text[:300]
        rspan = make_span(f"{c.id}:{role}", role, c, cpage, doc, rquote, "related_document_context")
        if rspan is not None:
            al.related.append(rspan)
    return al


def verify_quote_any_page(doc_id: str, quote: str, db_path=None) -> EvidenceSpan | None:
    """Verify a model-quoted span against every page of a document. Returns the
    first exact page span, or None when the quote does not exist in the source."""
    pages = db.get_pages_for_doc(doc_id, db_path=db_path)
    doc = db.get_document(doc_id, db_path=db_path)
    for p in pages:
        loc = locate_span(p.text, quote)
        if loc is not None:
            a, b = loc
            return EvidenceSpan(
                span_id=f"{doc_id}:p{p.page_no}:q{len(quote)}", role="supporting", doc_id=doc_id,
                doc_title=doc.title if doc else doc_id, doc_date=doc.doc_date if doc else "",
                page_no=p.page_no, chunk_id="", quote=p.text[a:b], char_start=a, char_end=b,
                verified=True, method="model_quote_verified_in_page", note="",
            )
    return None
