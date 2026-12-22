"""Verification pipeline: answer -> atomic claims -> exact evidence alignment ->
semantic + deterministic checks -> score, severity, decision, remediation,
omissions, conflicts, event log, run persistence and retest.

Every release path requires a verified exact page span for the claim. Any
checker failure, missing citation, poor parse or unverified evidence quote is
held for review, never released silently.
"""
from __future__ import annotations

import time
from typing import Any, Iterable

from . import align, checks, claims as claims_mod, config, db, prompts, retrieve, review, scoring
from .config import (
    content_stems,
    jaccard,
    load_rules,
    locate_span,
    max_severity,
    normalize_text,
    rules_hash,
    sha256_text,
    worst_decision,
)
from .conflicts import ConflictIndex
from .llm import get_provider
from .schemas import (
    AnswerFinding,
    AnswerFindingKind,
    ChunkRec,
    Citation,
    Claim,
    ClaimResult,
    ClaimStatus,
    Conflict,
    Decision,
    DetFinding,
    DocRec,
    EvidenceSpan,
    FailureStage,
    GenerationResult,
    PageRec,
    Passage,
    RunMeta,
    RunResult,
    SemanticVerdict,
    Severity,
)
from .signals import align_sentence_window, extract_quantities


# =========================================================================== event log
class EventLogger:
    """Collects ordered pipeline events. Every event carries the model, prompt
    version and document versions in force when the step ran."""

    def __init__(self, meta: RunMeta):
        self.meta = meta
        self.events: list[dict] = []
        self.seq = 0

    def add(
        self,
        step: str,
        payload: dict[str, Any] | None = None,
        *,
        duration_ms: float = 0.0,
        model: str = "deterministic",
        prompt_version: str = "",
        prompt_hash: str = "",
    ) -> dict:
        self.seq += 1
        body = dict(payload or {})
        body.setdefault("doc_versions", dict(self.meta.doc_versions))
        body.setdefault("rules_hash", self.meta.rules_hash)
        ev = {
            "seq": self.seq,
            "step": step,
            "duration_ms": round(float(duration_ms), 2),
            "model": model or "deterministic",
            "prompt_version": prompt_version,
            "prompt_hash": prompt_hash,
            "payload": body,
        }
        self.events.append(ev)
        return ev


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _make_meta(
    question: str,
    answer: str,
    provider,
    *,
    prompt_version: str = "",
    prompt_hash: str = "",
    answer_mode: str = "provided",
    dataset_version: str = "",
    retest_of: int | None = None,
    retrieval_query: str = "",
    db_path=None,
) -> RunMeta:
    rules = load_rules()
    return RunMeta(
        question=question.strip(),
        answer=answer,
        provider=getattr(provider, "name", "mock"),
        model=getattr(provider, "model", ""),
        mode=getattr(provider, "mode", "mock"),
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        rules_version=int(rules.get("version", 1)),
        rules_hash=rules_hash(rules),
        dataset_version=dataset_version,
        doc_versions=db.doc_versions(db_path=db_path),
        retrieval_query=retrieval_query or question.strip(),
        answer_mode=answer_mode,
        retest_of=retest_of,
    )


# =========================================================================== helpers
def _det(
    check: str,
    code: str,
    detail: str,
    *,
    change_type: str | None = None,
    dimension: str = "evidence_support",
    rating: float | None = 0.0,
    severity: str = "S2",
    hard_fail: bool = False,
    claimed: str = "",
    source: str = "",
) -> DetFinding:
    return DetFinding(
        check=check, code=code, change_type=change_type, dimension=dimension,  # type: ignore[arg-type]
        rating=rating, hard_fail=hard_fail, severity=severity, detail=detail,  # type: ignore[arg-type]
        claimed_value=claimed, source_value=source,
    )


def _citation_det(code: str, detail: str) -> DetFinding:
    return _det(
        "citation", code, detail, change_type="Citation mismatch", dimension="citation",
        rating=0.0, severity="S2",
    )


def _doc_title(docs: dict[str, DocRec], chunk: ChunkRec) -> str:
    d = docs.get(chunk.doc_id)
    return d.title if d else chunk.doc_id


def _call_semantic(
    provider, claim_text: str, chunk: ChunkRec, docs: dict[str, DocRec], related: list[str]
) -> tuple[SemanticVerdict | None, str, str, str]:
    """Run one semantic comparison. Returns (verdict, prompt_version, prompt_hash, error)."""
    title = _doc_title(docs, chunk)
    _messages, version, phash = prompts.build_semantic_messages(
        claim_text, title, chunk.page_no, chunk.text, related
    )
    try:
        verdict = provider.compare_claim(claim_text, title, chunk.page_no, chunk.text, related)
        if not isinstance(verdict, SemanticVerdict):
            verdict = SemanticVerdict.model_validate(verdict)
        return verdict, version, phash, ""
    except Exception as exc:  # noqa: BLE001 - any checker failure must hold, not crash
        return None, version, phash, f"{type(exc).__name__}: {exc}"


def _verify_semantic_quotes(
    semantic: SemanticVerdict, pages: list[PageRec]
) -> tuple[bool, list[str], bool]:
    """Check each model-quoted span exists verbatim on the cited page or a
    related page. Returns (all_verified, failures, has_quotes)."""
    quotes = semantic.evidence_quotes
    if not quotes:
        return (semantic.relation == "insufficient_evidence"), (
            [] if semantic.relation == "insufficient_evidence"
            else ["the checker returned a verdict without any evidence quote"]
        ), False
    failures: list[str] = []
    for q in quotes:
        found = False
        for pg in pages:
            if locate_span(pg.text, q.quote) is not None:
                found = True
                break
        if not found:
            failures.append(q.quote[:120])
    return not failures, failures, True


def _span_for_quote(
    quote: str,
    passages: list[Passage],
    chunks_by_id: dict[str, ChunkRec],
    docs: dict[str, DocRec],
    db_path,
    *,
    span_id: str,
    role: str = "supporting",
    method: str = "answer_level_evidence",
) -> EvidenceSpan | None:
    qn = normalize_text(quote).lower()
    if not qn:
        return None
    ordered = sorted(
        passages,
        key=lambda p: 0 if qn in normalize_text(p.text).lower() else 1,
    )
    for p in ordered:
        chunk = chunks_by_id.get(p.chunk_id)
        if chunk is None:
            continue
        page = db.get_page(chunk.doc_id, chunk.page_no, db_path=db_path)
        if page is None:
            continue
        span = align.make_span(
            span_id, role, chunk, page, docs.get(chunk.doc_id), quote, method,  # type: ignore[arg-type]
        )
        if span is not None:
            return span
    return None


def _answer_finding(
    index: int,
    kind: AnswerFindingKind,
    detail: str,
    severity: str,
    failure_stage: FailureStage,
    *,
    change_types: Iterable[str] = (),
    evidence: list[EvidenceSpan] | None = None,
    conflicts: list[Conflict] | None = None,
    rules: dict | None = None,
) -> AnswerFinding:
    rules = rules or load_rules()
    sev: Severity = max_severity(severity)  # type: ignore[assignment]
    decision: Decision = rules["decisions"][sev]  # type: ignore[assignment]
    cts = list(change_types)
    rem = scoring.remediation_for(
        failure_stage, sev, cts, decision, rules,
        conflict=(kind == "conflict" or failure_stage == "source_conflict"),
    )
    return AnswerFinding(
        id=f"f{index}", kind=kind, detail=detail, severity=sev, decision=decision,
        evidence=list(evidence or []), conflicts=list(conflicts or []),
        failure_stage=failure_stage, remediation=rem,
    )


def _find_alt_support(
    claim_text: str,
    passages: list[Passage],
    excluded_chunk_id: str,
    chunks_by_id: dict[str, ChunkRec],
    docs: dict[str, DocRec],
    provider,
    rules: dict,
    db_path,
    claim_id: str,
    logger: EventLogger,
) -> tuple[ChunkRec, align.Alignment, SemanticVerdict, float] | None:
    """When the cited passage does not address the claim, look for another
    retrieved passage that does. Used only to distinguish a wrong citation from
    an unsupported assertion; the citation remains penalised."""
    min_q = float(rules.get("pipeline", {}).get("min_citation_page_quality", 0.5))
    claim_stems = content_stems(claim_text)
    cands: list[tuple[float, Passage, ChunkRec, PageRec]] = []
    t0 = time.perf_counter()
    for p in passages:
        if p.chunk_id == excluded_chunk_id or p.injection_flag:
            continue
        chunk = chunks_by_id.get(p.chunk_id)
        if chunk is None or chunk.injection_flag:
            continue
        page = db.get_page(chunk.doc_id, chunk.page_no, db_path=db_path)
        if page is None or page.quality < min_q or "garbled" in page.flags:
            continue
        win = align_sentence_window(claim_text, chunk.text)
        if win is None or win.shared_count < 2 or win.coverage < 0.25:
            continue
        if win.claim_quantities and win.matched_quantities < win.claim_quantities:
            continue  # an alternative must match the claim's figures to be the right source
        score = win.coverage + 0.05 * win.shared_count + 0.1 * win.matched_quantities
        cands.append((score, p, chunk, page))
    cands.sort(key=lambda x: -x[0])
    tried: list[dict] = []
    for score, p, chunk, page in cands[:2]:
        al2 = align.align_claim(claim_text, chunk, db_path=db_path, docs=docs)
        if al2.primary is None or al2.window is None:
            continue
        verdict, version, phash, err = _call_semantic(
            provider, claim_text, chunk, docs, [r.quote for r in al2.related]
        )
        tried.append({
            "marker": p.marker, "chunk_id": chunk.id, "score": round(score, 3),
            "relation": verdict.relation if verdict else "", "error": err,
        })
        if verdict is not None and not err and verdict.relation in ("supports", "partially_supports"):
            logger.add(
                "citation_search",
                {"claim_id": claim_id, "candidates": tried, "found_support": chunk.id},
                duration_ms=_ms(t0), model=getattr(provider, "model", ""),
                prompt_version=version, prompt_hash=phash,
            )
            return chunk, al2, verdict, score
    if cands:
        logger.add(
            "citation_search",
            {"claim_id": claim_id, "candidates": tried, "found_support": None},
            duration_ms=_ms(t0), model=getattr(provider, "model", ""),
        )
    return None


# =========================================================================== one claim
def _analyze_claim(
    claim: Claim,
    passages: list[Passage],
    chunks_by_id: dict[str, ChunkRec],
    docs: dict[str, DocRec],
    provider,
    conflict_index: ConflictIndex,
    rules: dict,
    db_path,
    logger: EventLogger,
) -> ClaimResult:
    t_claim = time.perf_counter()
    by_marker = {p.marker: p for p in passages}
    markers = list(claim.citation_markers)
    valid_markers = [m for m in markers if m in by_marker]
    invalid_markers = [m for m in markers if m not in by_marker]

    det: list[DetFinding] = []
    evidence: list[EvidenceSpan] = []
    conflicts: list[Conflict] = []
    resolved_ids: list[int] = []
    semantic: SemanticVerdict | None = None
    semantic_verified = False
    semantic_error = ""
    unverifiable: tuple[FailureStage, str] | None = None
    cited_ok = True
    alignment: align.Alignment | None = None

    for m in invalid_markers:
        cited_ok = False
        det.append(_citation_det(
            "citation_unknown_marker",
            f"Citation marker [{m}] does not match any retrieved passage, so it cannot be verified.",
        ))

    if not markers:
        cited_ok = False
        det.append(_citation_det(
            "citation_missing",
            "Claim has no citation marker; it cannot be linked to an exact source span.",
        ))
        unverifiable = ("retrieval", "Claim has no citation marker, so it cannot be linked to a verified source span.")
    elif not valid_markers:
        cited_ok = False
        unverifiable = (
            "retrieval",
            "None of the claim's citation markers points to a retrieved passage ("
            + ", ".join(f"[{m}]" for m in markers) + ").",
        )
    else:
        p0 = by_marker[valid_markers[0]]
        chunk = chunks_by_id.get(p0.chunk_id)
        if chunk is None:
            cited_ok = False
            det.append(_citation_det(
                "citation_invalid", "The cited passage could not be loaded from the document store."
            ))
            unverifiable = ("retrieval", "The cited passage could not be loaded from the document store.")
        elif chunk.injection_flag:
            cited_ok = False
            det.append(_citation_det(
                "cited_quarantined_chunk",
                "The cited passage contains instruction-like text and is quarantined; it cannot support a release.",
            ))
            unverifiable = (
                "retrieval",
                "The cited passage contains instruction-like text (prompt injection) and is quarantined.",
            )
        else:
            page = db.get_page(chunk.doc_id, chunk.page_no, db_path=db_path)
            min_q = float(rules.get("pipeline", {}).get("min_citation_page_quality", 0.5))
            if page is None:
                unverifiable = ("parsing", "The cited page is missing from the document store.")
                det.append(_det("parsing", "page_missing", unverifiable[1]))
            elif page.quality < min_q or "garbled" in page.flags:
                detail = (
                    f"Cited page {page.page_no} of {_doc_title(docs, chunk)} parsed poorly "
                    f"(quality {page.quality}; flags: {', '.join(page.flags) or 'none'}); evidence is unclear."
                )
                det.append(_det("parsing", "poor_page_parse", detail, severity="S2"))
                unverifiable = ("parsing", detail)
            else:
                al = align.align_claim(claim.text, chunk, db_path=db_path, docs=docs)
                if al.primary is None or al.window is None:
                    detail = "Could not locate the claim's supporting sentence on the cited page."
                    det.append(_det("parsing", "span_not_located", detail, severity="S2"))
                    unverifiable = ("parsing", detail)
                else:
                    alignment = al
                    evidence = list(al.all_spans)
                    logger.add(
                        "claim_alignment",
                        {
                            "claim_id": claim.id, "chunk_id": chunk.id, "page_no": chunk.page_no,
                            "span_verified": bool(al.span_verified),
                            "char_start": al.primary.char_start, "char_end": al.primary.char_end,
                            "coverage": al.window.coverage, "best_sentence": al.best_sentence[:400],
                            "related_roles": [r.role for r in al.related],
                        },
                        duration_ms=_ms(t_claim),
                    )

                    # --- semantic checker (model or deterministic mock)
                    t_sem = time.perf_counter()
                    verdict, s_version, s_hash, s_err = _call_semantic(
                        provider, claim.text, chunk, docs, [r.quote for r in al.related]
                    )
                    logger.add(
                        "semantic_compare",
                        {
                            "claim_id": claim.id, "chunk_id": chunk.id, "relation": verdict.relation if verdict else "",
                            "change_types": list(verdict.change_types) if verdict else [],
                            "severity_hint": verdict.severity_hint if verdict else "",
                            "error": s_err,
                        },
                        duration_ms=_ms(t_sem), model=getattr(provider, "model", ""),
                        prompt_version=s_version, prompt_hash=s_hash,
                    )
                    if verdict is None or s_err:
                        semantic_error = s_err or "Semantic checker returned no verdict"
                    else:
                        semantic = verdict

                    # --- wrong citation? try another retrieved passage
                    need_alt = False
                    if semantic is not None and semantic_error == "":
                        if semantic.relation == "insufficient_evidence":
                            need_alt = True
                        elif (
                            alignment.window is not None
                            and alignment.window.claim_quantities > 0
                            and alignment.window.matched_quantities < alignment.window.claim_quantities
                        ):
                            # A figure missing from the cited span may mean the
                            # citation is wrong. Look for a better passage, but
                            # only switch when it is clearly a closer match.
                            need_alt = True
                    if need_alt:
                        cited_cov = alignment.window.coverage if alignment.window else 0.0
                        alt = _find_alt_support(
                            claim.text, passages, chunk.id, chunks_by_id, docs, provider, rules,
                            db_path, claim.id, logger,
                        )
                        use_alt = False
                        if alt is not None:
                            alt_chunk, alt_al, alt_verdict, _score = alt
                            alt_cov = alt_al.window.coverage if alt_al.window else 0.0
                            if semantic is not None and semantic.relation == "insufficient_evidence":
                                use_alt = True
                            elif alt_cov >= cited_cov + 0.25:
                                use_alt = True
                            elif (
                                semantic is not None
                                and semantic.relation == "contradicts"
                                and alt_verdict.relation == "supports"
                                and alt_al.window is not None
                                and alt_al.window.claim_quantities > 0
                                and alt_al.window.matched_quantities == alt_al.window.claim_quantities
                                and alignment.window is not None
                                and alt_al.window.matched_quantities > alignment.window.matched_quantities
                            ):
                                # The cited passage contradicts a figure, but another
                                # retrieved passage supports the claim and matches every
                                # figure. Treat it as a citation mismatch (still held)
                                # rather than a substantive contradiction; the conflict
                                # index reports the disagreement between documents.
                                use_alt = True
                        if use_alt and alt is not None:
                            alt_chunk, alt_al, alt_verdict, _score = alt
                            wrong_span = al.primary
                            cited_ok = False
                            det.append(_citation_det(
                                "citation_mismatch",
                                f"Citation [{valid_markers[0]}] points to {_doc_title(docs, chunk)} p.{chunk.page_no}, "
                                f"which does not support the claim as cited. The claim is supported instead by "
                                f"{_doc_title(docs, alt_chunk)} p.{alt_chunk.page_no}.",
                            ))
                            semantic = alt_verdict
                            alignment = alt_al
                            evidence = list(alt_al.all_spans) + [wrong_span.model_copy(update={
                                "role": "supporting", "span_id": wrong_span.span_id + ":cited",
                                "note": "Originally cited passage: it does not support the claim.",
                            })]
                        elif semantic is not None and semantic.relation == "insufficient_evidence":
                            cited_ok = False
                            det.append(_citation_det(
                                "citation_unsupported",
                                "The cited passage does not address the claim, and no other retrieved passage supports it.",
                            ))
                    elif semantic is not None and semantic.relation == "insufficient_evidence" and semantic_error:
                        pass

                    # Use the effective alignment (may now be an alternative passage)
                    assert alignment is not None and alignment.window is not None
                    eff_chunk = alignment.chunk or chunk
                    eff_page = alignment.page or page

                    # --- deterministic checks
                    t_det = time.perf_counter()
                    det.extend(checks.run_checks(
                        claim.text, alignment.best_sentence, alignment.window.quote, rules,
                        source_text=eff_chunk.text,
                    ))
                    logger.add(
                        "deterministic_checks",
                        {
                            "claim_id": claim.id, "codes": [f.code for f in det],
                            "hard_fail_codes": [f.code for f in det if f.hard_fail],
                            "change_types": sorted({f.change_type for f in det if f.change_type}),
                        },
                        duration_ms=_ms(t_det),
                    )

                    # --- cross-document conflicts
                    t_conf = time.perf_counter()
                    if alignment.primary is not None:
                        conflicts = conflict_index.conflicts_for_claim(claim.text, alignment.primary)
                        resolved_ids = review.apply_resolution_memory(
                            conflicts, claim.text, db_path=db_path
                        )
                    logger.add(
                        "conflict_check",
                        {
                            "claim_id": claim.id, "conflict_count": len(conflicts),
                            "values": [[c.value_a, c.value_b] for c in conflicts],
                        },
                        duration_ms=_ms(t_conf),
                    )

                    # --- verify semantic quotes against cited page + related pages
                    if semantic is not None and semantic_error == "":
                        pages_to_check: list[PageRec] = []
                        if eff_page is not None:
                            pages_to_check.append(eff_page)
                        for r in alignment.related:
                            if r.page_no == eff_page.page_no and r.doc_id == eff_page.doc_id:
                                continue
                            rp = db.get_page(r.doc_id, r.page_no, db_path=db_path)
                            if rp is not None:
                                pages_to_check.append(rp)
                        ok, failures, has_quotes = _verify_semantic_quotes(semantic, pages_to_check)
                        if not has_quotes and semantic.relation != "insufficient_evidence":
                            unverifiable = (
                                "checking",
                                "The semantic checker returned a verdict without an exact evidence quote; "
                                "the verdict cannot be grounded.",
                            )
                            semantic_verified = False
                        elif not ok:
                            semantic_verified = False
                            det.append(_det(
                                "semantic_quote", "semantic_quote_unverified",
                                "Checker quoted text that does not exist verbatim on the cited page or its "
                                "related context: " + "; ".join(f"'{f}'" for f in failures[:2]),
                                severity="S2",
                            ))
                        else:
                            semantic_verified = True
                        logger.add(
                            "quote_verification",
                            {
                                "claim_id": claim.id, "verified": semantic_verified,
                                "has_quotes": has_quotes, "failures": failures,
                                "chunk_id": eff_chunk.id,
                            },
                            duration_ms=0.0,
                        )

    # ------------------------------------------------------------------ score / severity / decision
    t_score = time.perf_counter()
    eval_semantic = semantic
    if eval_semantic is None:
        reason = unverifiable[1] if unverifiable else (semantic_error or "No semantic verdict was produced.")
        eval_semantic = SemanticVerdict(
            relation="insufficient_evidence", core_assertion=claim.text, change_types=[],
            evidence_quotes=[], difference_summary=reason, severity_hint="S2",
        )
    open_conflicts = [c for c in conflicts if not c.resolved_by_review]
    outcome = scoring.evaluate_claim(
        claim_text=claim.text, semantic=eval_semantic, det_findings=det, conflicts=open_conflicts,
        cited_ok=cited_ok,
        primary_sentence=alignment.best_sentence if alignment else "",
        window_quote=alignment.window.quote if alignment and alignment.window else "",
        rules=rules, semantic_error=semantic_error, semantic_verified=semantic_verified,
        unverifiable=unverifiable,
    )
    if resolved_ids:
        notes = "; ".join(c.resolution_note for c in conflicts if c.resolved_by_review)
        note_text = f"Resolved by review #{', #'.join(str(i) for i in resolved_ids)}: {notes}"
        outcome.rationale = (outcome.rationale + " " + note_text).strip()
        outcome.remediation = scoring.remediation_for(
            outcome.failure_stage or "generation", outcome.severity, outcome.change_types,
            outcome.decision, rules, conflict=False,
        )
    duration = _ms(t_claim)
    logger.add(
        "claim_decision",
        {
            "claim_id": claim.id, "status": outcome.status, "severity": outcome.severity,
            "decision": outcome.decision, "score": outcome.score,
            "change_types": outcome.change_types,
            "dimensions": {
                d.dimension: {"rating": d.rating, "weight": d.weight, "weighted": d.weighted}
                for d in outcome.breakdown.dimensions
            },
            "hard_fail": outcome.breakdown.hard_fail,
            "hard_fail_reasons": outcome.breakdown.hard_fail_reasons,
            "failure_stage": outcome.failure_stage,
            "conflicts": len(conflicts),
        },
        duration_ms=_ms(t_score) + duration,
        model=getattr(provider, "model", "") if semantic is not None and semantic_error == "" else "",
        prompt_version=prompts.SEMANTIC_PROMPT_VERSION if semantic is not None and semantic_error == "" else "",
    )
    return ClaimResult(
        claim=claim, status=outcome.status, change_types=outcome.change_types,
        severity=outcome.severity, decision=outcome.decision, score=outcome.score,
        score_breakdown=outcome.breakdown, semantic=semantic,
        semantic_verified=semantic_verified, semantic_error=semantic_error,
        det_findings=det, evidence=evidence, conflicts=conflicts,
        differences=outcome.differences, remediation=outcome.remediation,
        rationale=outcome.rationale, cited_ok=cited_ok, duration_ms=int(round(duration)),
        resolved_by_review=bool(resolved_ids), resolution_ids=resolved_ids,
    )


# =========================================================================== whole answer
def analyze_answer(
    question: str,
    answer: str,
    passages: list[Passage],
    provider,
    *,
    meta: RunMeta | None = None,
    db_path=None,
    conflict_index: ConflictIndex | None = None,
    logger: EventLogger | None = None,
    dataset_version: str = "",
    answer_mode: str | None = None,
    rules: dict | None = None,
    save: bool = False,
    retest_of: int | None = None,
    apply_retest: bool = True,
) -> RunResult:
    """Verify an answer against the retrieved passages. Returns (and optionally
    saves) a complete RunResult. `passages` are the only allowed evidence."""
    rules = rules or load_rules()
    t0 = time.perf_counter()
    if meta is None:
        meta = _make_meta(
            question, answer, provider,
            prompt_version="provided", prompt_hash=sha256_text(answer)[:16],
            answer_mode=answer_mode or "provided", dataset_version=dataset_version,
            retest_of=retest_of, db_path=db_path,
        )
    if logger is None:
        logger = EventLogger(meta)

    passages = list(passages)
    citations = [Citation(marker=p.marker, chunk_id=p.chunk_id) for p in passages]
    claim_list = claims_mod.split_claims(answer, citations, prefix="c")
    max_claims = int(rules.get("pipeline", {}).get("max_claims", 40))
    truncated = None
    if len(claim_list) > max_claims:
        truncated = len(claim_list) - max_claims
        claim_list = claim_list[:max_claims]
    logger.add(
        "claim_split",
        {"claim_count": len(claim_list), "claim_ids": [c.id for c in claim_list],
         "truncated_claims": truncated or 0},
    )

    chunks_by_id = db.get_chunks([p.chunk_id for p in passages], db_path=db_path)
    docs = {d.id: d for d in db.list_documents(db_path=db_path)}
    if conflict_index is None:
        t_ci = time.perf_counter()
        conflict_index = ConflictIndex(db_path)
        logger.add(
            "conflict_index",
            {"numeric_facts": len(conflict_index.facts)},
            duration_ms=_ms(t_ci),
        )

    claim_results: list[ClaimResult] = []
    for claim in claim_list:
        claim_results.append(_analyze_claim(
            claim, passages, chunks_by_id, docs, provider, conflict_index, rules, db_path, logger
        ))

    # ------------------------------------------------------------------ whole-answer checks
    answer_findings: list[AnswerFinding] = []
    f_idx = 0
    if truncated:
        f_idx += 1
        answer_findings.append(_answer_finding(
            f_idx, "insufficient",
            f"The answer produced more than {max_claims} claims; {truncated} trailing claim(s) were not verified. "
            "Shorten or split the answer, then retest.",
            "S2", "checking", rules=rules,
        ))

    t_om = time.perf_counter()
    om_version, om_hash, om_err = "", "", ""
    om_result = None
    try:
        om_messages, om_version, om_hash = prompts.build_omission_messages(question, answer, passages)
        om_result = provider.check_omissions(question, answer, passages)
    except Exception as exc:  # noqa: BLE001 - checker failure must hold
        om_err = f"{type(exc).__name__}: {exc}"
    logger.add(
        "omission_check",
        {
            "error": om_err,
            "findings": len(om_result.findings) if om_result else 0,
            "quote_checks": [],
        },
        duration_ms=_ms(t_om), model=getattr(provider, "model", ""),
        prompt_version=om_version, prompt_hash=om_hash,
    )
    if om_err or om_result is None:
        f_idx += 1
        answer_findings.append(_answer_finding(
            f_idx, "insufficient",
            f"Whole-answer omission/conflict checker failed ({om_err or 'no result'}). "
            "The answer is held until the check completes.",
            "S2", "checking", rules=rules,
        ))
    else:
        for verdict in om_result.findings:
            ev_spans: list[EvidenceSpan] = []
            quote_failures: list[str] = []
            for qi, q in enumerate(verdict.evidence_quotes):
                sp = _span_for_quote(
                    q.quote, passages, chunks_by_id, docs, db_path,
                    span_id=f"f{f_idx + 1}:q{qi}:{verdict.kind}", role="supporting",
                    method="omission_check_quote",
                )
                if sp is not None:
                    ev_spans.append(sp)
                else:
                    quote_failures.append(q.quote[:100])
            f_idx += 1
            if verdict.kind == "omission":
                change_types = ["Omission"]
                base_sev = rules["severity"]["by_change_type"]["Omission"]
                sev = max_severity(base_sev, verdict.severity_hint)
                stage: FailureStage = "generation"
                detail = verdict.detail
                if not ev_spans and verdict.evidence_quotes:
                    stage = "checking"
                    detail += " (Checker evidence quote could not be verified; held for review.)"
                elif quote_failures:
                    stage = "checking"
                    detail += " (Some checker evidence quotes could not be verified; held for review.)"
                answer_findings.append(_answer_finding(
                    f_idx, "omission", detail, sev, stage, change_types=change_types,
                    evidence=ev_spans, rules=rules,
                ))
            elif verdict.kind == "conflict":
                sev = max_severity("S2", verdict.severity_hint)
                stage = "source_conflict" if ev_spans else "checking"
                detail = verdict.detail
                if not ev_spans:
                    detail += " (Checker evidence quote could not be verified; held for review.)"
                confs: list[Conflict] = []
                if len(ev_spans) >= 2:
                    a, b = ev_spans[0], ev_spans[1]
                    confs.append(Conflict(
                        metric="Checker-flagged source conflict", value_a=a.quote[:160],
                        value_b=b.quote[:160], span_a=a, span_b=b,
                        detail=f"{a.doc_title} p.{a.page_no} vs {b.doc_title} p.{b.page_no}: {verdict.detail}",
                    ))
                answer_findings.append(_answer_finding(
                    f_idx, "conflict", detail, sev, stage, evidence=ev_spans,
                    conflicts=confs, rules=rules,
                ))
            else:
                sev = max_severity("S2", verdict.severity_hint)
                answer_findings.append(_answer_finding(
                    f_idx, "insufficient", verdict.detail, sev,
                    "checking" if not ev_spans else "generation", evidence=ev_spans, rules=rules,
                ))

    if not claim_list:
        f_idx += 1
        answer_findings.append(_answer_finding(
            f_idx, "insufficient",
            "No atomic claims could be extracted from the answer; nothing can be verified or released.",
            "S2", "generation", rules=rules,
        ))

    # ------------------------------------------------------------------ run-level aggregation
    run_conflicts: list[Conflict] = []
    seen_conf: set[tuple] = set()
    for cr in claim_results:
        for c in cr.conflicts:
            key = (c.span_a.doc_id, c.span_a.page_no, c.span_a.quote[:80],
                   c.span_b.doc_id, c.span_b.page_no, c.span_b.quote[:80])
            if key not in seen_conf:
                seen_conf.add(key)
                run_conflicts.append(c)
    for af in answer_findings:
        for c in af.conflicts:
            key = (c.span_a.doc_id, c.span_a.page_no, c.span_a.quote[:80],
                   c.span_b.doc_id, c.span_b.page_no, c.span_b.quote[:80])
            if key not in seen_conf:
                seen_conf.add(key)
                run_conflicts.append(c)

    decisions = [cr.decision for cr in claim_results] + [f.decision for f in answer_findings]
    severities = [cr.severity for cr in claim_results] + [f.severity for f in answer_findings]
    decision: Decision = worst_decision(*decisions)  # type: ignore[assignment]
    severity: Severity = max_severity(*severities)  # type: ignore[assignment]
    reasons = [
        f"{cr.claim.id}: {cr.status}, {cr.severity} -> {cr.decision}. {cr.rationale}"
        for cr in claim_results
    ] + [
        f"{f.id} ({f.kind}): {f.severity} -> {f.decision}. {f.detail}"
        for f in answer_findings
    ]
    if not reasons:
        reasons = ["No claims or findings; held for review."]
        decision, severity = "hold_for_review", "S2"

    meta.decision = decision
    meta.severity = severity
    if meta.duration_ms <= 0:
        meta.duration_ms = int(round(_ms(t0)))
    logger.add(
        "run_decision",
        {
            "decision": decision, "severity": severity,
            "claim_decisions": [[cr.claim.id, cr.decision, cr.severity] for cr in claim_results],
            "answer_findings": [[f.id, f.kind, f.decision, f.severity] for f in answer_findings],
            "reasons": reasons,
            "conflicts": len(run_conflicts),
        },
        duration_ms=_ms(t0),
    )

    result = RunResult(
        meta=meta, claims=claim_results, findings=answer_findings, conflicts=run_conflicts,
        passages=passages, decision=decision, severity=severity, decision_reasons=reasons,
        events=logger.events,
    )
    if save:
        run_id = db.save_run(result, db_path=db_path)
        if retest_of is not None and apply_retest:
            _apply_retest(retest_of, result, run_id, db_path=db_path)
    return result


# =========================================================================== generation / runs
def _failure_run(
    meta: RunMeta,
    logger: EventLogger,
    detail: str,
    kind: AnswerFindingKind,
    severity: str,
    failure_stage: FailureStage,
    *,
    rules: dict,
    passages: list[Passage] | None = None,
) -> RunResult:
    finding = _answer_finding(1, kind, detail, severity, failure_stage, rules=rules)
    meta.decision = finding.decision
    meta.severity = finding.severity
    logger.add(
        "run_decision",
        {"decision": finding.decision, "severity": finding.severity, "answer_findings": [[finding.id, kind]], "reason": detail},
    )
    return RunResult(
        meta=meta, claims=[], findings=[finding], conflicts=[], passages=list(passages or []),
        decision=finding.decision, severity=finding.severity,
        decision_reasons=[f"{finding.id} ({kind}): {finding.severity} -> {finding.decision}. {detail}"],
        events=logger.events,
    )


def run_pipeline(
    question: str,
    *,
    provider=None,
    db_path=None,
    k: int | None = None,
    answer_override: str | None = None,
    answer_mode: str | None = None,
    retest_of: int | None = None,
    save: bool = True,
    retrieval_mode: str | None = None,
    dataset_version: str = "",
    conflict_index: ConflictIndex | None = None,
) -> RunResult:
    """Retrieve -> generate (or accept a supplied answer) -> verify -> persist."""
    rules = load_rules()
    provider = provider or get_provider()
    k = int(k or rules.get("pipeline", {}).get("retrieval_k", 8))
    t_total = time.perf_counter()
    meta = _make_meta(
        question, "", provider, answer_mode=answer_mode or "generated", dataset_version=dataset_version,
        retest_of=retest_of, db_path=db_path,
    )
    logger = EventLogger(meta)

    # ---- retrieval
    t_ret = time.perf_counter()
    retriever = retrieve.Retriever(db_path=db_path, mode=retrieval_mode)
    scored = retriever.search(question, k=k)
    passages = retrieve.scored_to_passages(scored)
    retrieval_ms = _ms(t_ret)
    logger.add(
        "retrieval",
        {
            "query": question, "k": k, "mode": retriever.mode,
            "passages": [
                {"marker": p.marker, "chunk_id": p.chunk_id, "score": p.score,
                 "page_no": p.page_no, "doc_id": p.doc_id, "kind": p.kind}
                for p in passages
            ],
            "quarantined_chunks": retriever.quarantined,
            "indexed_chunks": len(retriever.chunks),
        },
        duration_ms=retrieval_ms,
    )

    if not passages and answer_override is None:
        detail = (
            "No relevant passages were retrieved for this question, so no answer can be verified or released. "
            "Rephrase the question, add the source document, or improve retrieval."
        )
        meta.duration_ms = int(round(_ms(t_total)))
        result = _failure_run(meta, logger, detail, "insufficient", "S2", "retrieval", rules=rules)
        if save:
            run_id = db.save_run(result, db_path=db_path)
            if retest_of is not None:
                _apply_retest(retest_of, result, run_id, db_path=db_path)
        return result

    # ---- answer generation / supplied answer
    if answer_override is not None:
        answer = answer_override
        meta.answer = answer
        meta.answer_mode = answer_mode or ("retest" if retest_of is not None else "provided")
        meta.prompt_version = "provided"
        meta.prompt_hash = sha256_text(answer)[:16]
        logger.add(
            "answer_supplied",
            {"answer_chars": len(answer), "answer_mode": meta.answer_mode, "retest_of": retest_of},
        )
    else:
        t_gen = time.perf_counter()
        try:
            gen: GenerationResult = provider.generate_answer(question, passages)
            answer = gen.answer
            meta.answer = answer
            meta.answer_mode = gen.mode
            meta.prompt_version = gen.prompt_version
            meta.prompt_hash = gen.prompt_hash
            logger.add(
                "generation",
                {
                    "answer_chars": len(answer), "mode": gen.mode,
                    "citations": [c.model_dump() for c in gen.citations],
                    "answer": answer[:2000],
                },
                duration_ms=_ms(t_gen), model=getattr(provider, "model", ""),
                prompt_version=gen.prompt_version, prompt_hash=gen.prompt_hash,
            )
        except Exception as exc:  # noqa: BLE001 - model failure must hold, never silently pass
            err = f"{type(exc).__name__}: {exc}"
            logger.add(
                "generation",
                {"error": err, "answer_chars": 0, "mode": "failed"},
                duration_ms=_ms(t_gen), model=getattr(provider, "model", ""),
                prompt_version=prompts.ANSWER_PROMPT_VERSION,
            )
            detail = (
                f"Answer generation failed ({err}). No answer was released; the question is held for review. "
                "Fix the provider or configuration, then rerun."
            )
            meta.duration_ms = int(round(_ms(t_total)))
            result = _failure_run(
                meta, logger, detail, "insufficient", "S2", "generation", rules=rules, passages=passages
            )
            if save:
                run_id = db.save_run(result, db_path=db_path)
                if retest_of is not None:
                    _apply_retest(retest_of, result, run_id, db_path=db_path)
            return result

    # ---- verification
    result = analyze_answer(
        question, answer, passages, provider,
        meta=meta, db_path=db_path, conflict_index=conflict_index, logger=logger,
        dataset_version=dataset_version, rules=rules, save=False,
    )
    meta.duration_ms = int(round(_ms(t_total)))
    # keep the final event payload duration consistent with the whole run
    result.meta = meta
    if save:
        run_id = db.save_run(result, db_path=db_path)
        if retest_of is not None:
            _apply_retest(retest_of, result, run_id, db_path=db_path)
    return result


# =========================================================================== retest
def _best_retest_claim(old_text: str, old_idx: int, new_claims: list[ClaimResult]) -> ClaimResult | None:
    if not new_claims:
        return None
    old_stems = content_stems(old_text)
    scored: list[tuple[float, int, ClaimResult]] = []
    for cr in new_claims:
        sim = jaccard(old_stems, content_stems(cr.claim.text))
        same_pos = 1 if cr.claim.index == old_idx else 0
        scored.append((sim, same_pos, cr))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_sim, _pos, best = scored[0]
    if best_sim >= 0.15:
        return best
    for _sim, _pos, cr in scored:
        if cr.claim.index == old_idx:
            return cr
    return None


def _apply_retest(orig_run_id: int, new_result: RunResult, new_run_id: int, db_path=None) -> None:
    """Write the retest outcome next to every unreleased finding of the original run."""
    old_rows = db.get_run_findings(orig_run_id, db_path=db_path)
    for row in old_rows:
        if row["decision"] == "release":
            continue
        if row["kind"] == "claim":
            target = _best_retest_claim(row.get("claim_text") or "", int(row.get("idx") or 0), new_result.claims)
            if target is None:
                status = "retest_failed"
                text = f"Retest run #{new_run_id}: no matching claim in the corrected answer; issue not resolved."
            elif target.decision == "release" and target.status == "supported":
                status = "retest_passed"
                text = (
                    f"Retest run #{new_run_id} (claim {target.claim.id}): '{target.claim.text[:220]}' "
                    f"-> {target.status}, {target.severity}, score {target.score}, decision {target.decision}."
                )
            else:
                status = "retest_failed"
                text = (
                    f"Retest run #{new_run_id} (claim {target.claim.id}): '{target.claim.text[:220]}' "
                    f"is still {target.status}, {target.severity}, score {target.score}, decision {target.decision}."
                )
            db.update_remediation(
                row["id"], status=status, retest_run_id=new_run_id, retest_result=text, db_path=db_path
            )
        else:
            kind = row.get("status") or ""
            remaining = [f for f in new_result.findings if f.kind == kind]
            if remaining:
                status = "retest_failed"
                text = (
                    f"Retest run #{new_run_id}: '{kind}' still present ({remaining[0].severity}, "
                    f"{remaining[0].decision}): {remaining[0].detail[:180]}"
                )
            else:
                status = "retest_passed"
                text = f"Retest run #{new_run_id}: no remaining '{kind}' finding."
            db.update_remediation(
                row["id"], status=status, retest_run_id=new_run_id, retest_result=text, db_path=db_path
            )


def retest(
    run_id: int,
    corrected_answer: str,
    *,
    provider=None,
    db_path=None,
    k: int | None = None,
) -> RunResult:
    """Re-run verification for a corrected answer and attach the outcome to the
    original run's open findings. The original decision is preserved for audit;
    the retest is stored as a new run linked with retest_of."""
    original = db.get_run(run_id, db_path=db_path)
    if original is None:
        raise ValueError(f"Run {run_id} does not exist")
    provider = provider or get_provider()
    use_k = int(k or max(len(original.passages), 1) or load_rules().get("pipeline", {}).get("retrieval_k", 8))
    return run_pipeline(
        original.meta.question,
        provider=provider, db_path=db_path, k=use_k,
        answer_override=corrected_answer, answer_mode="retest", retest_of=run_id, save=True,
    )


def run_demo_question(
    question: str, *, provider=None, db_path=None, k: int | None = None
) -> RunResult:
    """Convenience wrapper (same as run_pipeline with default mock provider)."""
    return run_pipeline(question, provider=provider, db_path=db_path, k=k, save=True)
