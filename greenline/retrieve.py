"""Retrieval: BM25 by default, optional local hashing-embedding hybrid.

No external service is needed. Chunks flagged as containing instruction-like
text are quarantined and never returned. A small hashing embedding index
(character n-grams of tokens, no trained model) can be fused with BM25 via
reciprocal rank fusion by setting GREENLINE_RETRIEVAL=hybrid.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from . import db
from .config import load_rules, stem, word_tokens
from .schemas import ChunkRec, DocRec, Passage


@dataclass
class ScoredChunk:
    chunk: ChunkRec
    doc: DocRec
    score: float


class Retriever:
    def __init__(self, db_path=None, mode: str | None = None, k1: float = 1.5, b: float = 0.75):
        self.db_path = db_path
        self.mode = (mode or os.environ.get("GREENLINE_RETRIEVAL") or "bm25").lower()
        self.k1 = k1
        self.b = b
        stop = set(load_rules()["lexicons"]["stopwords"].split())
        self.stop = stop
        all_chunks = db.list_chunks(db_path=db_path)
        self.docs: dict[str, DocRec] = {d.id: d for d in db.list_documents(db_path=db_path)}
        # Quarantine: instruction-like chunks are excluded from the index.
        self.chunks: list[ChunkRec] = [
            c for c in all_chunks
            if not c.injection_flag and c.quality > 0.15 and c.text.strip()
        ]
        self.quarantined = sum(1 for c in all_chunks if c.injection_flag)
        self._tokens: list[list[str]] = []
        self._tf: list[Counter] = []
        self._len: list[int] = []
        df: Counter = Counter()
        for c in self.chunks:
            toks = self._tok(self._index_text(c))
            self._tokens.append(toks)
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            df.update(tf.keys())
        n = max(len(self.chunks), 1)
        self.avgdl = sum(self._len) / n if self._len else 1.0
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._embed: list[dict[int, float]] = []
        if self.mode == "hybrid":
            self._embed = [self._hash_embed(toks) for toks in self._tokens]

    def _tok(self, text: str) -> list[str]:
        return [stem(t) for t in word_tokens(text) if t not in self.stop]

    @staticmethod
    def _index_text(c: ChunkRec) -> str:
        # heading and table caption are repeated so they carry a little more weight
        parts = [c.heading, c.heading, c.table_context, c.table_context, c.text]
        return " ".join(p for p in parts if p)

    @staticmethod
    def _hash_embed(tokens: list[str], dim: int = 256) -> dict[int, float]:
        vec: Counter = Counter()
        for tok in tokens:
            padded = f"#{tok}#"
            grams = [padded[i:i + 3] for i in range(max(len(padded) - 2, 1))]
            for g in grams:
                h = 2166136261
                for ch in g:
                    h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
                vec[h % dim] += 1.0 if (h >> 16) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    @staticmethod
    def _cos(a: dict[int, float], b: dict[int, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def _bm25_scores(self, query_toks: list[str]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for i, tf in enumerate(self._tf):
            dl = self._len[i] or 1
            s = 0.0
            for t in query_toks:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9)))
            if s > 0:
                scores[i] = s
        return scores

    def search(self, query: str, k: int = 6) -> list[ScoredChunk]:
        qtoks = self._tok(query)
        if not qtoks:
            return []
        bm = self._bm25_scores(qtoks)
        if self.mode == "hybrid" and self._embed:
            qvec = self._hash_embed(qtoks)
            emb = [(i, self._cos(qvec, v)) for i, v in enumerate(self._embed)]
            emb = [e for e in emb if e[1] > 0]
            emb.sort(key=lambda x: -x[1])
            bm_rank = {i: r for r, (i, _) in enumerate(sorted(bm.items(), key=lambda x: -x[1]))}
            fused: dict[int, float] = {}
            for i, s in bm.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + bm_rank.get(i, 999))
            for r, (i, _s) in enumerate(emb[: max(k * 4, 20)]):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + r)
            ranked = sorted(fused.items(), key=lambda x: -x[1])
            return [ScoredChunk(self.chunks[i], self.docs.get(self.chunks[i].doc_id), float(s))
                    for i, s in ranked[:k]]
        ranked = sorted(bm.items(), key=lambda x: -x[1])[:k]
        return [ScoredChunk(self.chunks[i], self.docs.get(self.chunks[i].doc_id), float(s)) for i, s in ranked]

    def search_chunk_ids(self, query: str, k: int = 6) -> list[tuple[str, float]]:
        return [(sc.chunk.id, sc.score) for sc in self.search(query, k=k)]


def scored_to_passages(scored: Iterable[ScoredChunk]) -> list[Passage]:
    out: list[Passage] = []
    for i, sc in enumerate(scored, start=1):
        doc = sc.doc
        out.append(Passage(
            marker=f"S{i}", chunk_id=sc.chunk.id, doc_id=sc.chunk.doc_id,
            doc_title=doc.title if doc else sc.chunk.doc_id,
            doc_date=doc.doc_date if doc else "", page_no=sc.chunk.page_no, heading=sc.chunk.heading,
            kind=sc.chunk.kind, text=sc.chunk.text, table_context=sc.chunk.table_context,
            score=round(sc.score, 4), quality=sc.chunk.quality, injection_flag=sc.chunk.injection_flag,
        ))
    return out


def retrieve(query: str, k: int = 6, db_path=None, mode: str | None = None) -> list[Passage]:
    return scored_to_passages(Retriever(db_path=db_path, mode=mode).search(query, k=k))


def chunk_by_id(chunk_id: str, db_path=None) -> ChunkRec | None:
    return db.get_chunks([chunk_id], db_path=db_path).get(chunk_id)
