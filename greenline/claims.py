"""Deterministic splitting of an answer into atomic claims with citation markers."""
from __future__ import annotations

import re
from typing import Iterable

from .config import normalize_text, split_sentences
from .schemas import Citation, Claim

MARKER_RE = re.compile(r"\[(S\d+)\]")
SEMICOLON_RE = re.compile(r";\s+")


def strip_markers(text: str) -> str:
    return normalize_text(MARKER_RE.sub(" ", text))


def split_claims(answer: str, citations: Iterable[Citation] = (), prefix: str = "c") -> list[Claim]:
    """Split an answer into sentences (and semicolon-separated clauses) and attach
    citation markers to each claim. Offsets refer to the original answer text."""
    cit_map = {c.marker: c.chunk_id for c in citations}
    claims: list[Claim] = []
    idx = 0
    for (a, b, sent) in split_sentences(answer):
        cuts = [(0, len(sent))]
        if SEMICOLON_RE.search(sent):
            cuts = []
            pos = 0
            for m in SEMICOLON_RE.finditer(sent):
                cuts.append((pos, m.start()))
                pos = m.end()
            cuts.append((pos, len(sent)))
        for pa, pb in cuts:
            raw = sent[pa:pb]
            markers = [m.group(1) for m in MARKER_RE.finditer(raw)]
            text = normalize_text(MARKER_RE.sub(" ", raw))
            text = re.sub(r"\s+([.;,])", r"\1", text).strip(" ;,")
            if text.endswith(".") and text.lower() not in ("e.g.", "i.e.", "etc.", "vs.") and not text.lower().endswith(" al."):
                text = text[:-1].rstrip()
            if len(text.split()) < 2 or len(text) < 6:
                continue
            claims.append(Claim(
                id=f"{prefix}{idx + 1}", index=idx, text=text,
                answer_start=a + pa, answer_end=a + pb,
                citation_markers=markers,
                cited_chunk_ids=[cit_map[m] for m in markers if m in cit_map],
            ))
            idx += 1
    return claims
