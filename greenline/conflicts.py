"""Cross-document conflict detection for numeric facts.

Two documents stating different values for the same metric (same kind/unit,
same period and nearly the same context) are surfaced as a conflict. GreenLine
never resolves a conflict silently: the conflicting spans and values are shown
and the answer is held for review."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from . import db
from .align import make_span
from .config import content_stems, load_rules, locate_span, split_sentences, stem, word_tokens
from .schemas import ChunkRec, Conflict, EvidenceSpan, Passage
from .signals import Quantity, extract_quantities

_NUM_RE = re.compile(r"^[\d.,%]+$")
_UNIT_WORDS = {
    "eur", "usd", "gbp", "euro", "euros", "dollar", "dollars", "pound", "pounds",
    "million", "billion", "thousand", "bn", "mn", "percent", "per", "cent",
    "tonne", "tonnes", "tco2e", "mw", "gw", "megawatt", "megawatts", "gigawatt", "gigawatts",
}


@dataclass
class NumericFact:
    doc_id: str
    doc_title: str
    doc_date: str
    page_no: int
    chunk_id: str
    chunk: ChunkRec
    sentence: str
    quantity: Quantity
    context: frozenset[str]
    years: tuple[int, ...]


def _sentence_context(sentence: str, q: Quantity) -> frozenset[str]:
    stop = set(load_rules()["lexicons"]["stopwords"].split())
    cleaned = sentence[: q.start] + " " + sentence[q.end:]
    stems = set()
    for tok in word_tokens(cleaned):
        if tok in stop or tok in _UNIT_WORDS or _NUM_RE.match(tok):
            continue
        stems.add(stem(tok))
    return frozenset(stems)


def build_fact_index(db_path=None) -> list[NumericFact]:
    docs = {d.id: d for d in db.list_documents(db_path=db_path)}
    facts: list[NumericFact] = []
    for c in db.list_chunks(db_path=db_path):
        if c.injection_flag or c.kind == "table" or c.quality < 0.6:
            continue
        doc = docs.get(c.doc_id)
        for _a, _b, sent in split_sentences(c.text):
            if " | " in sent:
                continue
            for q in extract_quantities(sent):
                if q.kind not in ("percent", "money", "count"):
                    continue
                ctx = _sentence_context(sent, q)
                if len(ctx) < 3:
                    continue
                years = tuple(int(y) for y in re.findall(r"\b(20\d{2})\b", sent))
                facts.append(NumericFact(
                    doc_id=c.doc_id, doc_title=doc.title if doc else c.doc_id,
                    doc_date=doc.doc_date if doc else "",
                    page_no=c.page_no, chunk_id=c.id, chunk=c, sentence=sent, quantity=q,
                    context=ctx, years=years,
                ))
    return facts


def _same_unit(a: Quantity, b: Quantity) -> bool:
    if a.kind != b.kind:
        return False
    if a.kind in ("money", "count") and a.unit != b.unit:
        return False
    return True


def facts_conflict(a: NumericFact, b: NumericFact, rules: dict | None = None) -> bool:
    rules = rules or load_rules()
    if a.doc_id == b.doc_id:
        return False
    if not _same_unit(a.quantity, b.quantity):
        return False
    if abs(a.quantity.value - b.quantity.value) < 1e-9:
        return False
    if a.years and b.years and not (set(a.years) & set(b.years)):
        return False
    shared = a.context & b.context
    if len(shared) < 4:
        return False
    jaccard = len(shared) / len(a.context | b.context)
    containment = len(shared) / min(len(a.context), len(b.context))
    return jaccard >= 0.45 and containment >= 0.8


class ConflictIndex:
    def __init__(self, db_path=None):
        self.db_path = db_path
        self.facts = build_fact_index(db_path)
        self.docs: dict[str, str] = {}
        self._span_cache: dict[str, EvidenceSpan | None] = {}
        self._pages: dict[tuple[str, int], object] = {}

    def _page(self, doc_id: str, page_no: int):
        key = (doc_id, page_no)
        if key not in self._pages:
            self._pages[key] = db.get_page(doc_id, page_no, db_path=self.db_path)
        return self._pages[key]

    def span_for_fact(self, fact: NumericFact) -> EvidenceSpan | None:
        key = fact.chunk_id + "|" + fact.sentence[:40]
        if key in self._span_cache:
            return self._span_cache[key]
        page = self._page(fact.doc_id, fact.page_no)
        span = None
        if page is not None:
            doc = db.get_document(fact.doc_id, db_path=self.db_path)
            span = make_span(
                f"{fact.chunk_id}:conflict:{len(self._span_cache)}", "conflict", fact.chunk, page, doc,
                fact.sentence, "cross_document_conflict",
                note=f"Conflicting figure {fact.quantity.raw} in {fact.doc_title} p.{fact.page_no}",
            )
        self._span_cache[key] = span
        return span

    def conflicts_for_claim(self, claim_text: str, primary: EvidenceSpan | None) -> list[Conflict]:
        if primary is None:
            return []
        rules = load_rules()
        claim_q = [q for q in extract_quantities(claim_text) if q.kind in ("percent", "money", "count")]
        if not claim_q:
            return []
        primary_keys = {q.key() for q in extract_quantities(primary.quote)}
        out: list[Conflict] = []
        seen: set[tuple[str, str]] = set()
        for q in claim_q:
            if q.key() not in primary_keys:
                continue  # the claim's figure is not in its cited span; number checks handle that
            # facts stated by the cited document that match the claim's figure
            facts_a = [
                f for f in self.facts
                if f.doc_id == primary.doc_id and f.quantity.key() == q.key()
                and (f.chunk_id == primary.chunk_id or f.page_no == primary.page_no)
            ]
            for a in facts_a:
                ctx = a.context | (content_stems(claim_text) & a.context)
                pseudo_a = NumericFact(
                    doc_id=a.doc_id, doc_title=a.doc_title, doc_date=a.doc_date, page_no=a.page_no,
                    chunk_id=a.chunk_id, chunk=a.chunk, sentence=a.sentence, quantity=a.quantity,
                    context=ctx, years=a.years,
                )
                for b in self.facts:
                    if not facts_conflict(pseudo_a, b, rules):
                        continue
                    dedup = (b.doc_id, b.chunk_id + str(b.quantity.key()))
                    if dedup in seen:
                        continue
                    span_b = self.span_for_fact(b)
                    if span_b is None:
                        continue
                    seen.add(dedup)
                    out.append(Conflict(
                        metric="Numeric figure: " + " ".join(sorted(a.context)[:6]),
                        value_a=a.quantity.display(), value_b=b.quantity.display(),
                        span_a=primary, span_b=span_b,
                        detail=(
                            f"{a.doc_title} (p.{a.page_no}) states {a.quantity.raw} while {b.doc_title} "
                            f"(p.{b.page_no}) states {b.quantity.raw} for what looks like the same metric. "
                            "Unresolved: shown as a conflict, not silently resolved."
                        ),
                    ))
        return out

    def conflicts_among_passages(self, passages: Iterable[Passage]) -> list[Conflict]:
        rules = load_rules()
        chunk_ids = {p.chunk_id for p in passages}
        facts = [f for f in self.facts if f.chunk_id in chunk_ids]
        out: list[Conflict] = []
        seen: set[tuple[str, str]] = set()
        for i, a in enumerate(facts):
            for b in facts[i + 1:]:
                if not facts_conflict(a, b, rules):
                    continue
                pair = tuple(sorted([a.doc_id, b.doc_id]))
                key = (pair[0], pair[1], str(sorted([a.quantity.key(), b.quantity.key()])))
                if key in seen:
                    continue
                span_a = self.span_for_fact(a)
                span_b = self.span_for_fact(b)
                if span_a is None or span_b is None:
                    continue
                seen.add(key)
                out.append(Conflict(
                    metric="Numeric figure: " + " ".join(sorted(a.context & b.context)[:6]),
                    value_a=a.quantity.display(), value_b=b.quantity.display(),
                    span_a=span_a, span_b=span_b,
                    detail=(
                        f"{a.doc_title} (p.{a.page_no}) states {a.quantity.raw} while {b.doc_title} "
                        f"(p.{b.page_no}) states {b.quantity.raw} for what looks like the same metric. "
                        "Unresolved: shown as a conflict, not silently resolved."
                    ),
                ))
        return out
