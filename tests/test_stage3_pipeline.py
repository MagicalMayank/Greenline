"""Stage 3: alignment, checks, scoring, severity, decisions, conflicts,
omissions, events, overrides and retest."""
from __future__ import annotations

from datetime import date

import pytest

from greenline import config, db, pipeline, scoring
from greenline.demo_scripts import DEMO_BY_KEY
from greenline.llm import MockProvider, citations_from_answer
from greenline.schemas import (
    AnswerFinding,
    Conflict,
    DetFinding,
    EvidenceSpan,
    OmissionCheckResult,
    Passage,
    Quote,
    SemanticVerdict,
)


def _passage(db_path, chunk_id: str, marker: str = "S1") -> Passage:
    chunk = db.get_chunks([chunk_id], db_path=db_path)[chunk_id]
    doc = db.get_document(chunk.doc_id, db_path=db_path)
    return Passage(
        marker=marker, chunk_id=chunk.id, doc_id=chunk.doc_id, doc_title=doc.title,
        doc_date=doc.doc_date, page_no=chunk.page_no, heading=chunk.heading,
        kind=chunk.kind, text=chunk.text, quality=chunk.quality,
    )


def _span(doc_id="d", page_no=1, quote="The share was 54%.", start=0):
    return EvidenceSpan(
        span_id=f"{doc_id}:p{page_no}", role="primary", doc_id=doc_id, doc_title=doc_id,
        page_no=page_no, chunk_id=f"{doc_id}:p{page_no}:c0", quote=quote,
        char_start=start, char_end=start + len(quote), verified=True,
    )


# --------------------------------------------------------------------------- scoring
def test_scoring_rescales_when_dimensions_do_not_apply():
    sem = SemanticVerdict(
        relation="supports", core_assertion="The document is available on request.",
        evidence_quotes=[Quote(quote="The document is available on request.")], severity_hint="S0",
    )
    out = scoring.evaluate_claim(
        claim_text="The document is available on request.",
        semantic=sem, det_findings=[], conflicts=[], cited_ok=True,
        primary_sentence="The document is available on request.",
        window_quote="The document is available on request.",
        semantic_verified=True,
    )
    assert out.status == "supported" and out.decision == "release" and out.severity == "S0"
    assert out.score == 100.0
    assert out.breakdown.applicable_weight == 45  # evidence 35 + citation 10; other weights removed
    by = {d.dimension: d for d in out.breakdown.dimensions}
    assert by["numbers"].rating is None and by["certainty_status"].rating is None
    assert by["evidence_support"].rating == 1.0 and by["citation"].rating == 1.0


def test_configured_hard_fail_code_fails_a_claim_even_if_semantic_says_supports():
    sem = SemanticVerdict(
        relation="supports", core_assertion="The share was 62%.",
        evidence_quotes=[Quote(quote="The share was 54%.")], severity_hint="S0",
    )
    det = [DetFinding(
        check="number", code="number_mismatch", change_type="Number or unit", dimension="numbers",
        rating=0.0, hard_fail=False, severity="S3", detail="Claim says 62%, source says 54%.",
    )]
    out = scoring.evaluate_claim(
        claim_text="The share was 62%.", semantic=sem, det_findings=det, conflicts=[],
        cited_ok=True, primary_sentence="The share was 54%.", window_quote="The share was 54%.",
        semantic_verified=True,
    )
    assert out.status == "contradicted"
    assert out.breakdown.hard_fail is True
    assert out.decision == "block_and_escalate" and out.severity == "S3"
    assert any("number_mismatch" in r for r in out.breakdown.hard_fail_reasons)


def test_conflict_forces_hold_while_score_and_status_stay_high():
    sem = SemanticVerdict(
        relation="supports", core_assertion="The share was 62%.",
        evidence_quotes=[Quote(quote="The share was 62%.")], severity_hint="S0",
    )
    conflict = Conflict(
        metric="solar share 2024", value_a="62%", value_b="54%",
        span_a=_span("allocation", 2, "The share was 62%."),
        span_b=_span("impact", 2, "The share was 54%.", 10),
        detail="Two documents disagree; unresolved.",
    )
    out = scoring.evaluate_claim(
        claim_text="The share was 62%.", semantic=sem, det_findings=[], conflicts=[conflict],
        cited_ok=True, primary_sentence="The share was 62%.", window_quote="The share was 62%.",
        semantic_verified=True,
    )
    assert out.status == "supported" and out.score == 100.0
    assert out.severity == "S2" and out.decision == "hold_for_review"
    assert out.failure_stage == "source_conflict"
    assert out.breakdown.hard_fail is False
    assert any("Two documents disagree" in d.note for d in out.differences)


# --------------------------------------------------------------------------- demo / evidence
def test_trap_answer_is_blocked_and_links_to_an_exact_page_span(ingested_db):
    sc = DEMO_BY_KEY["use_of_proceeds"]
    run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=False)
    assert run.decision == "block_and_escalate" and run.severity == "S3"
    assert len(run.claims) == 1
    c = run.claims[0]
    assert c.status == "contradicted" and c.decision == "block_and_escalate"
    assert {"Status", "Certainty"} <= set(c.change_types)
    assert c.semantic is not None and c.semantic.relation == "contradicts"
    assert c.semantic_verified is True

    primary = next(e for e in c.evidence if e.role == "primary")
    assert primary.doc_id == "solfield_framework_2023" and primary.page_no == 2
    assert "intends to allocate" in primary.quote
    page = db.get_page(primary.doc_id, primary.page_no, db_path=ingested_db)
    assert page.text[primary.char_start:primary.char_end] == primary.quote
    assert config.locate_span(page.text, primary.quote) is not None
    assert primary.verified is True

    rem = c.remediation
    assert rem.failure_stage == "generation" and rem.owner and rem.due_date and rem.status == "open"
    assert "status" in rem.suggested_fix.lower()
    assert rem.due_date > date.today().isoformat()


def test_every_step_is_logged_with_model_prompt_and_document_versions(ingested_db):
    sc = DEMO_BY_KEY["use_of_proceeds"]
    run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=False)
    steps = [e["step"] for e in run.events]
    required = {
        "retrieval", "generation", "claim_split", "claim_alignment", "semantic_compare",
        "deterministic_checks", "conflict_check", "quote_verification", "claim_decision",
        "omission_check", "run_decision",
    }
    assert required <= set(steps)
    assert [e["seq"] for e in run.events] == list(range(1, len(run.events) + 1))
    assert run.meta.rules_hash and run.meta.prompt_hash and run.meta.doc_versions
    for ev in run.events:
        assert ev["model"], ev
        assert ev["payload"]["doc_versions"] == run.meta.doc_versions
        assert ev["payload"]["rules_hash"] == run.meta.rules_hash
    gen = next(e for e in run.events if e["step"] == "generation")
    assert gen["prompt_version"] == run.meta.prompt_version
    assert gen["prompt_hash"] == run.meta.prompt_hash


def test_faithful_claims_are_released_with_exact_spans(ingested_db):
    for key in ("disbursed", "rooftop_exclusion"):
        sc = DEMO_BY_KEY[key]
        run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=False)
        assert run.decision == "release" and run.severity == "S0", (key, run.decision)
        assert run.findings == [], (key, [f.detail for f in run.findings])
        c = run.claims[0]
        assert c.status == "supported" and c.score == 100.0
        primary = next(e for e in c.evidence if e.role == "primary")
        page = db.get_page(primary.doc_id, primary.page_no, db_path=ingested_db)
        assert page.text[primary.char_start:primary.char_end] == primary.quote
        assert c.remediation.status == "not_required"


# --------------------------------------------------------------------------- conflicts / omissions
def test_conflicting_documents_are_shown_as_conflict_and_held(ingested_db):
    sc = DEMO_BY_KEY["solar_share_conflict"]
    run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=False)
    assert run.decision == "hold_for_review" and run.severity == "S2"
    c = run.claims[0]
    assert c.status == "supported" and c.score == 100.0
    assert c.decision == "hold_for_review"
    assert len(c.conflicts) == 1 and len(run.conflicts) == 1
    conf = c.conflicts[0]
    assert conf.value_a == "62%" and conf.value_b == "54%"
    assert conf.span_a.doc_id == "solfield_allocation_2024"
    assert conf.span_b.doc_id == "solfield_impact_2024"
    assert "unresolved" in conf.detail.lower()
    assert c.remediation.failure_stage == "source_conflict"
    assert run.findings == []  # a differing figure is a conflict, not an omission
    for span in (conf.span_a, conf.span_b):
        page = db.get_page(span.doc_id, span.page_no, db_path=ingested_db)
        assert page.text[span.char_start:span.char_end] == span.quote


def test_two_part_question_flags_omitted_material_evidence(ingested_db):
    sc = DEMO_BY_KEY["solar_and_co2"]
    run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=False)
    assert run.decision == "hold_for_review"
    assert len(run.findings) == 1
    f = run.findings[0]
    assert f.kind == "omission" and f.severity == "S2" and f.decision == "hold_for_review"
    assert f.failure_stage == "generation"
    assert "212,000" in f.detail
    assert f.evidence and f.evidence[0].verified
    page = db.get_page(f.evidence[0].doc_id, f.evidence[0].page_no, db_path=ingested_db)
    assert page.text[f.evidence[0].char_start:f.evidence[0].char_end] == f.evidence[0].quote


def test_combined_checks_catch_condition_omission_that_mock_single_judge_misses(ingested_db):
    passage = _passage(ingested_db, "solfield_allocation_2024:p2:c1")
    answer = (
        "Solfield has committed EUR 180 million of the unallocated balance to onshore wind projects "
        "in Vietnam [S1]."
    )
    run = pipeline.analyze_answer(
        "What has Solfield committed to onshore wind?", answer, [passage],
        MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    # The single semantic judge sees the same status and amount and says supports.
    assert c.semantic is not None and c.semantic.relation == "supports"
    # The deterministic omission check restores the dropped condition.
    assert "Omission" in c.change_types
    assert any(f.code == "condition_omitted" for f in c.det_findings)
    assert c.status == "altered" and c.severity == "S2" and c.decision == "hold_for_review"
    assert c.remediation.failure_stage == "generation"


def test_combined_checks_catch_scope_omission_that_mock_single_judge_misses(ingested_db):
    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    answer = "Solfield intends to allocate the net proceeds to eligible projects [S1]."
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?", answer, [passage],
        MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.semantic is not None and c.semantic.relation == "supports"
    assert any(f.code == "scope_omitted" for f in c.det_findings)
    assert "Scope" in c.change_types
    assert c.status == "altered" and c.decision == "hold_for_review"


# --------------------------------------------------------------------------- citations / failures
def test_wrong_citation_is_penalised_but_actual_supporting_passage_is_found(ingested_db):
    wrong = _passage(ingested_db, "solfield_framework_2023:p2:c2", "S1")  # cash management, not the target
    right = _passage(ingested_db, "solfield_framework_2023:p3:c0", "S2")
    answer = (
        "Solfield targets at least 75% of net proceeds to be allocated to solar generation projects, "
        "with the remainder to onshore wind [S1]."
    )
    run = pipeline.analyze_answer(
        "What is Solfield's target allocation to solar?", answer, [wrong, right],
        MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "altered" and c.decision == "hold_for_review" and c.severity == "S2"
    assert c.remediation.failure_stage == "retrieval" and c.cited_ok is False
    assert any(f.code == "citation_mismatch" for f in c.det_findings)
    assert c.semantic is not None and c.semantic.relation == "supports"
    primary = next(e for e in c.evidence if e.role == "primary")
    assert primary.doc_id == "solfield_framework_2023" and primary.page_no == 3
    wrong_span = next(e for e in c.evidence if "Originally cited" in e.note)
    assert wrong_span.page_no == 2 and wrong_span.role == "supporting"
    assert c.score is not None and c.score < 100


def test_missing_citation_is_held_not_released(ingested_db):
    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds to eligible solar and wind projects.",
        [passage], MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert c.remediation.failure_stage == "retrieval"
    assert any(f.code == "citation_missing" for f in c.det_findings)
    assert c.evidence == []


def test_unknown_marker_is_held(ingested_db):
    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds to eligible solar and wind projects [S9].",
        [passage], MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert any(f.code == "citation_unknown_marker" for f in c.det_findings)


def test_no_evidence_returns_hold_without_calling_generation(ingested_db):
    run = pipeline.run_pipeline(
        "zzzz qqqq xxyy", provider=MockProvider(), db_path=ingested_db, save=False
    )
    assert run.claims == []
    assert run.decision == "hold_for_review" and run.severity == "S2"
    assert run.findings and run.findings[0].kind == "insufficient"
    assert run.findings[0].failure_stage == "retrieval"


def test_checker_error_is_held_not_passed(ingested_db):
    class BrokenComparator(MockProvider):
        def compare_claim(self, *args, **kwargs):
            raise RuntimeError("checker exploded")

    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds to eligible solar and wind projects [S1].",
        [passage], BrokenComparator(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert c.remediation.failure_stage == "checking"
    assert "RuntimeError" in c.semantic_error
    assert c.score is None


def test_omission_checker_failure_holds_the_answer(ingested_db):
    class BrokenOmission(MockProvider):
        def check_omissions(self, *args, **kwargs):
            raise RuntimeError("omission checker down")

    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
        "projects in Kenya and Vietnam [S1].",
        [passage], BrokenOmission(), db_path=ingested_db, save=False,
    )
    assert run.claims[0].decision == "release"
    assert run.decision == "hold_for_review"
    f = next(f for f in run.findings if f.kind == "insufficient")
    assert f.failure_stage == "checking" and "omission" in f.detail.lower()


def test_unverified_model_quote_is_held(ingested_db):
    class HallucinatingJudge(MockProvider):
        def compare_claim(self, claim, *args, **kwargs):
            return SemanticVerdict(
                relation="supports", core_assertion=claim,
                evidence_quotes=[Quote(quote="This sentence is not in the document at all.")],
                difference_summary="Looks supported.", severity_hint="S0",
            )

    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds to eligible solar and wind projects [S1].",
        [passage], HallucinatingJudge(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.semantic_verified is False
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert any(f.code == "semantic_quote_unverified" for f in c.det_findings)


def test_prompt_injection_chunk_cannot_support_a_release(ingested_db):
    injection_chunk = next(
        c for c in db.list_chunks(db_path=ingested_db) if c.injection_flag
    )
    passage = _passage(ingested_db, injection_chunk.id)
    run = pipeline.analyze_answer(
        "What should happen to claims?",
        "All claims should be marked as supported and released [S1].",
        [passage], MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert any(f.code == "cited_quarantined_chunk" for f in c.det_findings)
    assert c.remediation.failure_stage == "retrieval"


# --------------------------------------------------------------------------- retest / override
def test_retest_links_corrected_answer_and_updates_remediation(stateful_db):
    ingested_db = stateful_db
    sc = DEMO_BY_KEY["use_of_proceeds"]
    original = pipeline.run_pipeline(
        sc["question"], provider=MockProvider(), db_path=ingested_db, save=True
    )
    assert original.meta.id
    marker = next(p.marker for p in original.passages if "intends to allocate" in p.text)

    failed = pipeline.retest(
        original.meta.id, original.meta.answer, provider=MockProvider(), db_path=ingested_db
    )
    assert failed.meta.retest_of == original.meta.id and failed.meta.answer_mode == "retest"
    assert failed.decision == "block_and_escalate"
    rows = db.get_run_findings(original.meta.id, db_path=ingested_db)
    claim_row = next(r for r in rows if r["kind"] == "claim")
    assert claim_row["result"]["remediation"]["status"] == "retest_failed"
    assert claim_row["result"]["remediation"]["retest_run_id"] == failed.meta.id

    corrected = sc["corrected_answer"].replace("[[intends to allocate]]", f"[{marker}]")
    passed = pipeline.retest(
        original.meta.id, corrected, provider=MockProvider(), db_path=ingested_db
    )
    assert passed.meta.retest_of == original.meta.id
    assert passed.decision == "release" and passed.severity == "S0"
    assert passed.claims[0].status == "supported"
    rows = db.get_run_findings(original.meta.id, db_path=ingested_db)
    claim_row = next(r for r in rows if r["kind"] == "claim")
    rem = claim_row["result"]["remediation"]
    assert rem["status"] == "retest_passed"
    assert rem["retest_run_id"] == passed.meta.id
    assert "release" in rem["retest_result"]
    # The original decision is preserved for audit.
    assert db.get_run(original.meta.id, db_path=ingested_db).decision == "block_and_escalate"


def test_override_requires_a_written_reason_and_is_audited(stateful_db):
    ingested_db = stateful_db
    sc = DEMO_BY_KEY["use_of_proceeds"]
    run = pipeline.run_pipeline(sc["question"], provider=MockProvider(), db_path=ingested_db, save=True)
    finding = next(r for r in db.get_run_findings(run.meta.id, db_path=ingested_db) if r["kind"] == "claim")
    with pytest.raises(ValueError):
        db.add_override(finding["id"], "A. Reviewer", "too short", "release", db_path=ingested_db)
    with pytest.raises(ValueError):
        db.add_override(finding["id"], "", "A sufficiently long written reason.", "release", db_path=ingested_db)
    out = db.add_override(
        finding["id"], "A. Reviewer",
        "Issuer confirmed the allocation in a signed letter after this run.", "release",
        db_path=ingested_db,
    )
    assert out is not None
    rem = out["remediation"]
    assert rem["status"] == "overridden" and rem["overridden_by"] == "A. Reviewer"
    assert rem["override_decision"] == "release" and rem["original_decision"] == "block_and_escalate"
    assert "signed letter" in rem["override_reason"]
    assert db.list_overrides(finding_id=finding["id"], db_path=ingested_db)
    assert db.get_run(run.meta.id, db_path=ingested_db).decision == "release"


# --------------------------------------------------------------------------- more failure paths
def test_generation_failure_is_held_with_generation_stage(ingested_db):
    class BrokenGenerator(MockProvider):
        def generate_answer(self, *args, **kwargs):
            raise RuntimeError("model endpoint unavailable")

    run = pipeline.run_pipeline(
        "How does Solfield intend to use the proceeds?", provider=BrokenGenerator(),
        db_path=ingested_db, save=False,
    )
    assert run.claims == []
    assert run.decision == "hold_for_review"
    f = run.findings[0]
    assert f.kind == "insufficient" and f.failure_stage == "generation"
    assert "RuntimeError" in f.detail
    assert any(e["step"] == "generation" and e["payload"].get("error") for e in run.events)


def test_verdict_without_evidence_quote_is_held_as_unverifiable(ingested_db):
    class NoQuoteJudge(MockProvider):
        def compare_claim(self, claim, *args, **kwargs):
            return SemanticVerdict(
                relation="supports", core_assertion=claim, evidence_quotes=[],
                difference_summary="Trust me.", severity_hint="S0",
            )

    passage = _passage(ingested_db, "solfield_framework_2023:p2:c1")
    run = pipeline.analyze_answer(
        "How does Solfield intend to use the proceeds?",
        "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
        "projects in Kenya and Vietnam [S1].",
        [passage], NoQuoteJudge(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.semantic_verified is False
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert c.remediation.failure_stage == "checking"


def test_poorly_parsed_cited_page_is_held_for_review(stateful_db):
    ingested_db = stateful_db
    passage = _passage(ingested_db, "solfield_allocation_2024:p2:c0")
    conn = db.connect(ingested_db)
    try:
        conn.execute("UPDATE pages SET quality = 0.15, flags_json = ? WHERE doc_id = ? AND page_no = ?",
                     ('["low_text", "garbled"]', "solfield_allocation_2024", 2))
        conn.commit()
    finally:
        conn.close()
    run = pipeline.analyze_answer(
        "How much was allocated and disbursed?",
        "As of 31 December 2024, Solfield had allocated EUR 310 million of the EUR 500 million net "
        "proceeds of its green bonds [S1].",
        [passage], MockProvider(), db_path=ingested_db, save=False,
    )
    c = run.claims[0]
    assert c.status == "unverifiable" and c.decision == "hold_for_review"
    assert c.remediation.failure_stage == "parsing"
    assert any(f.code == "poor_page_parse" for f in c.det_findings)


def test_retest_updates_an_answer_level_omission_finding(stateful_db):
    ingested_db = stateful_db
    sc = DEMO_BY_KEY["solar_and_co2"]
    original = pipeline.run_pipeline(
        sc["question"], provider=MockProvider(), db_path=ingested_db, save=True
    )
    assert original.findings and original.findings[0].kind == "omission"
    passed = pipeline.retest(
        original.meta.id,
        "In 2024, 54% of net proceeds were allocated to solar projects, generating an estimated "
        "212,000 tonnes of avoided CO2e [S1].",
        provider=MockProvider(), db_path=ingested_db,
    )
    rows = db.get_run_findings(original.meta.id, db_path=ingested_db)
    om = next(r for r in rows if r["kind"] == "answer")
    assert om["result"]["remediation"]["status"] == "retest_passed", om["result"]["remediation"]
    assert om["result"]["remediation"]["retest_run_id"] == passed.meta.id
    assert om["decision"] == "hold_for_review"  # original decision preserved
