"""Stage 6: Review & Resolution Desk.

Covers triage grouping by root cause, duplicate-conflict grouping, auditable
resolution treatments, seeded corrected-answer retests, scoped precedence
memory on future runs and the four product metrics.
"""
from __future__ import annotations

import importlib
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from greenline import config, db, pipeline, review
from greenline.demo_scripts import DEMO_BY_KEY
from greenline.llm import MockProvider
from greenline.schemas import Conflict


@pytest.fixture()
def desk_db(tmp_path, ingested_db):
    path = tmp_path / "desk.db"
    shutil.copy(ingested_db, path)
    return path


@pytest.fixture()
def desk_client(desk_db, monkeypatch):
    monkeypatch.setenv("GREENLINE_DB", str(desk_db))
    monkeypatch.setenv("GREENLINE_PROVIDER", "mock")
    import app as app_module

    importlib.reload(app_module)
    app = app_module.create_app(db_path=desk_db, auto_ingest=False)
    app.config.update(TESTING=True, SECRET_KEY="test-secret")
    return app.test_client()


def _run(path: Path, key: str, *, provider=None, answer_override=None):
    sc = DEMO_BY_KEY[key]
    return pipeline.run_pipeline(
        sc["question"], provider=provider or MockProvider(), db_path=path,
        answer_override=answer_override, save=True,
    )


def _case(path: Path, root: str) -> dict:
    triage = review.build_triage(db_path=path)
    rc = next(r for r in triage["root_causes"] if r["key"] == root)
    assert rc["cases"], f"expected at least one open {root} case"
    return rc["cases"][0]


# --------------------------------------------------------------------------- triage
def test_triage_groups_all_four_root_causes_with_side_by_side_metadata(desk_db):
    # generation error (contradicted trap)
    _run(desk_db, "use_of_proceeds")

    # cross-document conflict
    _run(desk_db, "solar_share_conflict")

    # checker failure
    class BrokenComparator(MockProvider):
        def compare_claim(self, *args, **kwargs):
            raise RuntimeError("checker exploded")

    sc = DEMO_BY_KEY["use_of_proceeds"]
    pipeline.run_pipeline(sc["question"], provider=BrokenComparator(), db_path=desk_db, save=True)

    # missing citation
    pipeline.run_pipeline(
        sc["question"], provider=MockProvider(), db_path=desk_db, save=True,
        answer_override="Solfield intends to allocate the net proceeds to eligible solar and wind projects.",
    )

    triage = review.build_triage(db_path=desk_db)
    by_root = {rc["key"]: rc for rc in triage["root_causes"]}
    assert set(by_root) == {
        "cross_document_conflict", "generation_error", "checker_failure", "missing_citation",
    }
    for root in by_root:
        assert len(by_root[root]["cases"]) >= 1
    assert triage["open_finding_count"] == 4
    assert triage["open_case_count"] == 4

    case = by_root["cross_document_conflict"]["cases"][0]
    assert case["has_conflict"] is True
    assert case["metric"] and "Numeric" in case["conflict"]["metric"]
    sides = case["sides"]
    assert sides["a"]["doc_id"] == "solfield_allocation_2024"
    assert sides["a"]["value"] == "62%"
    assert sides["b"]["doc_id"] == "solfield_impact_2024"
    assert sides["b"]["value"] == "54%"
    for side in (sides["a"], sides["b"]):
        doc = db.get_document(side["doc_id"], db_path=desk_db)
        assert doc is not None
        assert side["page_no"] == 2
        assert side["doc_date"] == doc.doc_date
        assert side["sha256"] == doc.sha256
        assert side["version"] == doc.version
        assert side["as_of"] == "31 December 2024"
        assert side["verified"] is True
        assert side["quote"] and side["quote"] in db.get_page(
            side["doc_id"], 2, db_path=desk_db
        ).text

    gen = by_root["generation_error"]["cases"][0]
    assert gen["findings"][0]["decision"] == "block_and_escalate"
    checker = by_root["checker_failure"]["cases"][0]
    assert checker["findings"][0]["failure_stage"] == "checking"
    missing = by_root["missing_citation"]["cases"][0]
    assert missing["findings"][0]["failure_stage"] == "retrieval"


def test_duplicate_conflicts_share_one_case_and_one_resolution_settles_all(desk_db):
    first = _run(desk_db, "solar_share_conflict")
    _run(desk_db, "solar_share_conflict")

    # A finding citing the other document orientation must land in the same group.
    impact_passage = next(
        p for p in first.passages
        if p.doc_id == "solfield_impact_2024" and p.page_no == 2
    )
    reversed_run = pipeline.run_pipeline(
        DEMO_BY_KEY["solar_share_conflict"]["question"],
        provider=MockProvider(), db_path=desk_db, save=True,
        answer_override=f"In 2024, 54% of net proceeds were allocated to solar projects [{impact_passage.marker}].",
    )
    assert any(c.conflicts for c in reversed_run.claims)

    triage = review.build_triage(db_path=desk_db)
    conflict_root = next(r for r in triage["root_causes"] if r["key"] == "cross_document_conflict")
    assert len(conflict_root["cases"]) == 1
    case = conflict_root["cases"][0]
    assert len(case["finding_ids"]) == 3
    assert len(case["run_ids"]) == 3
    assert case["group_key"].startswith("conflict:")

    before = {fid: db.get_finding(fid, db_path=desk_db) for fid in case["finding_ids"]}
    res = review.record_resolution(
        case["representative_finding_id"], reviewer="M. Reviewer",
        rationale="The dedicated Allocation Report is authoritative for FY2024 allocation.",
        treatment="use_a", db_path=desk_db,
    )
    assert res is not None
    assert res["finding_ids"] == sorted(case["finding_ids"])
    assert res["doc_ids"] == ["solfield_allocation_2024", "solfield_impact_2024"]
    assert "For FY2024 solar allocation, Allocation Report 2024 62% supersedes Impact Report 2024 54%" in res["statement"]
    assert "until a corrected Impact Report 2024 is issued" in res["statement"]

    links = db.get_resolution_links(resolution_id=res["id"], db_path=desk_db)
    settled = [l for l in links if l["relation"] == "settled"]
    assert {l["finding_id"] for l in settled} == set(case["finding_ids"])

    # Original findings and decisions are immutable.
    for fid, old in before.items():
        now = db.get_finding(fid, db_path=desk_db)
        assert now["decision"] == old["decision"] == "hold_for_review"
        assert now["result"]["decision"] == old["result"]["decision"] == "hold_for_review"
        assert now["result"]["status"] == old["result"]["status"]

    triage2 = review.build_triage(db_path=desk_db)
    assert triage2["open_finding_count"] == 0
    assert triage2["open_case_count"] == 0
    assert triage2["resolved_finding_count"] == 3
    assert len(triage2["resolutions"]) == 1
    assert triage2["metrics"]["resolutions_count"] == 1
    assert triage2["metrics"]["active_precedence_rules"] == 1


# --------------------------------------------------------------------------- treatments
@pytest.mark.parametrize(
    "treatment,side,expected_status,expected_side,winner_doc,expect_rule",
    [
        ("use_a", "", "resolved", "a", "solfield_allocation_2024", True),
        ("use_b", "", "resolved", "b", "solfield_impact_2024", True),
        ("supersede_a", "", "resolved", "a", "solfield_allocation_2024", True),
        ("supersede_b", "", "resolved", "b", "solfield_impact_2024", True),
        ("request_corrected_answer", "a", "resolved", "a", "solfield_allocation_2024", True),
        ("request_corrected_answer", "b", "resolved", "b", "solfield_impact_2024", True),
        ("accept_unresolved", "", "unresolved", None, None, False),
    ],
)
def test_conflict_treatments_record_fields_and_rule(
    desk_db, treatment, side, expected_status, expected_side, winner_doc, expect_rule
):
    _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    res = review.record_resolution(
        case["representative_finding_id"], reviewer="R. Reviewer",
        rationale="Reasoned decision on the authoritative source for this scoped claim.",
        treatment=treatment, authoritative_side=side, db_path=desk_db,
    )
    assert res is not None
    assert res["status"] == expected_status
    assert res["treatment"] == treatment
    assert res["reviewer"] == "R. Reviewer"
    assert res["authoritative_side"] == expected_side
    assert res["rules_hash"] == config.rules_hash(config.load_rules())
    assert len(res["created_at"]) >= 19

    rules = db.list_precedence_rules(resolution_id=res["id"], db_path=desk_db)
    if expect_rule:
        assert len(rules) == 1
        rule = rules[0]
        assert rule["status"] == "active"
        assert rule["winner_doc_id"] == winner_doc
        assert rule["winner_value"] == ("62%" if winner_doc == "solfield_allocation_2024" else "54%")
        assert rule["loser_doc_id"] == ("solfield_impact_2024" if winner_doc == "solfield_allocation_2024" else "solfield_allocation_2024")
        winner = db.get_document(rule["winner_doc_id"], db_path=desk_db)
        loser = db.get_document(rule["loser_doc_id"], db_path=desk_db)
        assert rule["winner_sha256"] == winner.sha256 and rule["winner_version"] == winner.version
        assert rule["loser_sha256"] == loser.sha256 and rule["loser_version"] == loser.version
        assert 2024 in rule["years"]
        assert rule["metric_tags"]
        assert "supersedes" in res["statement"]
        assert res["seeded_answer"]
        if treatment == "request_corrected_answer":
            assert side == expected_side
            assert "[" in res["seeded_answer"] and "]" in res["seeded_answer"]
    else:
        assert rules == []
        assert res["statement"] == ""
        assert res["seeded_answer"] is None
        assert res["winner_doc_id"] is None
        links = db.get_resolution_links(resolution_id=res["id"], db_path=desk_db)
        assert links and all(l["relation"] == "accepted_unresolved" for l in links)
        # Accepting unresolved does not create memory: a future run still holds.
        future = _run(desk_db, "solar_share_conflict")
        assert future.decision == "hold_for_review"
        assert all(not c.resolved_by_review for c in future.claims)
        assert any(c.conflicts for c in future.claims)


def test_resolution_validation_required_fields_and_no_duplicate_settlement(desk_db):
    _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    fid = case["representative_finding_id"]
    good_reason = "The dedicated Allocation Report governs FY2024 allocation figures."

    with pytest.raises(ValueError, match="Reviewer name"):
        review.record_resolution(fid, reviewer="  ", rationale=good_reason, treatment="use_a", db_path=desk_db)
    with pytest.raises(ValueError, match="at least 10 characters"):
        review.record_resolution(fid, reviewer="A", rationale="short", treatment="use_a", db_path=desk_db)
    with pytest.raises(ValueError, match="valid resolution treatment"):
        review.record_resolution(fid, reviewer="A", rationale=good_reason, treatment="delete_both", db_path=desk_db)
    with pytest.raises(ValueError, match="accepted evidence"):
        review.record_resolution(
            fid, reviewer="A", rationale=good_reason, treatment="request_corrected_answer", db_path=desk_db,
        )
    with pytest.raises(ValueError, match="accepted evidence"):
        review.record_resolution(
            fid, reviewer="A", rationale=good_reason, treatment="request_corrected_answer",
            authoritative_side="c", db_path=desk_db,
        )
    assert db.list_resolutions(db_path=desk_db) == []

    # Non-conflict findings cannot use source-precedence treatments.
    _run(desk_db, "use_of_proceeds")
    gen_case = _case(desk_db, "generation_error")
    with pytest.raises(ValueError, match="not applicable"):
        review.record_resolution(
            gen_case["representative_finding_id"], reviewer="A", rationale=good_reason,
            treatment="use_a", db_path=desk_db,
        )

    res = review.record_resolution(
        fid, reviewer="A", rationale=good_reason, treatment="use_a", db_path=desk_db,
    )
    assert res is not None
    with pytest.raises(ValueError, match="already settled"):
        review.record_resolution(
            fid, reviewer="B", rationale=good_reason, treatment="use_b", db_path=desk_db,
        )


def test_non_conflict_resolution_validation_and_accept_unresolved(desk_db):
    _run(desk_db, "use_of_proceeds")
    case = _case(desk_db, "generation_error")
    fid = case["representative_finding_id"]
    assert {t["value"] for t in case["treatments"]} == {
        "request_corrected_answer", "accept_unresolved",
    }
    reason = "The answer changed committed wording and will be corrected from the source."
    with pytest.raises(ValueError, match="not applicable"):
        review.record_resolution(fid, reviewer="A", rationale=reason, treatment="use_a", db_path=desk_db)

    res = review.record_resolution(
        fid, reviewer="A", rationale=reason, treatment="accept_unresolved", db_path=desk_db,
    )
    assert res["status"] == "unresolved"
    assert res["rules_hash"]
    assert res["doc_ids"]
    assert res["case"]["evidence_sides"]
    assert db.get_finding(fid, db_path=desk_db)["decision"] == "block_and_escalate"


# --------------------------------------------------------------------------- retest diff
def test_corrected_answer_seed_retest_linkage_diff_and_immutability(desk_db):
    orig = _run(desk_db, "use_of_proceeds")
    case = _case(desk_db, "generation_error")
    fid = case["representative_finding_id"]
    old_row = db.get_finding(fid, db_path=desk_db)
    res = review.record_resolution(
        fid, reviewer="A. Reviewer",
        rationale="Restore the framework's 'intends to allocate' wording and cite the source sentence.",
        treatment="request_corrected_answer", db_path=desk_db,
    )
    assert res is not None
    assert "intends to allocate" in res["seeded_answer"]
    assert "[" in res["seeded_answer"] and "]" in res["seeded_answer"]
    assert "has allocated" not in res["seeded_answer"]

    updated = review.retest_resolution(res["id"], db_path=desk_db)
    assert updated is not None
    assert updated["retest_run_id"] is not None
    diff = updated["retest_diff"]
    assert diff["resolution_id"] == res["id"]
    assert diff["retest_of"] == int(orig.meta.id)
    orig_side = diff["original"]
    corr_side = diff["corrected"]
    assert "has allocated" in orig_side["claim_text"]
    assert "intends to allocate" in corr_side["claim_text"]
    assert orig_side["decision"] == "block_and_escalate"
    assert orig_side["severity"] == "S3"
    assert orig_side["score"] is not None and orig_side["score"] < 60
    assert corr_side["decision"] == "release"
    assert corr_side["severity"] == "S0"
    assert corr_side["status"] == "supported"
    assert corr_side["score"] == 100.0
    assert orig_side["evidence"] and corr_side["evidence"]
    assert all(sp["verified"] for sp in corr_side["evidence"])
    assert any(sp["quote"] and "intends to allocate" in sp["quote"] for sp in corr_side["evidence"])

    new_run = db.get_run(updated["retest_run_id"], db_path=desk_db)
    assert new_run is not None
    assert new_run.meta.retest_of == int(orig.meta.id)
    assert new_run.decision == "release"

    # Original finding and original decision stay untouched; remediation links the retest.
    now_row = db.get_finding(fid, db_path=desk_db)
    assert now_row["decision"] == old_row["decision"] == "block_and_escalate"
    assert now_row["result"]["decision"] == old_row["result"]["decision"] == "block_and_escalate"
    assert now_row["result"]["severity"] == "S3"
    rem = now_row["result"]["remediation"]
    assert rem["status"] == "retest_passed"
    assert rem["retest_run_id"] == int(new_run.meta.id)
    assert "intends to allocate" in (rem.get("retest_result") or "")

    detail = review.get_resolution_detail(res["id"], db_path=desk_db)
    assert detail["retest_run_id"] == int(new_run.meta.id)
    assert detail["links"]
    assert any(l["relation"] == "retest" and l["run_id"] == int(new_run.meta.id) for l in detail["links"])
    assert detail["affected_findings"][0]["remediation_status"] == "retest_passed"


def test_retest_requires_an_answer_and_missing_resolution_returns_none(desk_db):
    assert review.retest_resolution(99999, "anything", db_path=desk_db) is None
    _run(desk_db, "use_of_proceeds")
    case = _case(desk_db, "generation_error")
    # accept_unresolved has no seeded answer, so a blank answer cannot be retested.
    res = review.record_resolution(
        case["representative_finding_id"], reviewer="A",
        rationale="Holding unresolved until the issuer republishes the framework.",
        treatment="accept_unresolved", db_path=desk_db,
    )
    with pytest.raises(ValueError, match="Paste or seed"):
        review.retest_resolution(res["id"], "   ", db_path=desk_db)


def test_conflict_retest_uses_precedence_memory_and_marks_resolved_by_review(desk_db):
    orig = _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    res = review.record_resolution(
        case["representative_finding_id"], reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated allocation statement for FY2024.",
        treatment="use_a", db_path=desk_db,
    )
    updated = review.retest_resolution(res["id"], db_path=desk_db)
    diff = updated["retest_diff"]
    assert diff["original"]["decision"] == "hold_for_review"
    assert diff["corrected"]["decision"] == "release"
    assert diff["corrected"]["status"] == "supported"
    assert diff["corrected"]["resolved_by_review"] is True
    assert res["id"] in diff["corrected"]["resolution_ids"]
    assert "62%" in diff["corrected"]["claim_text"]
    assert diff["corrected"]["evidence"] and all(sp["verified"] for sp in diff["corrected"]["evidence"])

    original_row = db.get_finding(case["representative_finding_id"], db_path=desk_db)
    assert original_row["decision"] == "hold_for_review"
    assert original_row["result"]["remediation"]["status"] == "retest_passed"


# --------------------------------------------------------------------------- memory scope
def test_future_matching_conflict_is_resolved_by_review_with_link(desk_db):
    _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    fid = case["representative_finding_id"]
    res = review.record_resolution(
        fid, reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated allocation statement for FY2024.",
        treatment="use_a", db_path=desk_db,
    )

    future = _run(desk_db, "solar_share_conflict")
    assert future.decision == "release"
    claim = future.claims[0]
    assert claim.decision == "release" and claim.status == "supported"
    assert claim.resolved_by_review is True
    assert claim.resolution_ids == [res["id"]]
    assert claim.conflicts and claim.conflicts[0].resolved_by_review is True
    assert claim.conflicts[0].resolution_id == res["id"]
    assert "Resolved by review" in claim.rationale or "supersedes" in claim.rationale

    new_rows = db.get_run_findings(int(future.meta.id), db_path=desk_db)
    assert new_rows[0]["result"]["resolved_by_review"] is True
    links = db.get_resolution_links(resolution_id=res["id"], db_path=desk_db)
    recurrence = [l for l in links if l["relation"] == "resolved_by_review"]
    assert len(recurrence) == 1
    assert recurrence[0]["finding_id"] == new_rows[0]["id"]
    assert recurrence[0]["run_id"] == int(future.meta.id)

    metrics = review.product_metrics(db_path=desk_db)
    assert metrics["conflict_recurrence_count"] == 1
    assert metrics["conflict_recurrence_runs"] == 1
    assert metrics["conflict_recurrence_links"] == 1

    # Original finding remains held and unchanged.
    assert db.get_finding(fid, db_path=desk_db)["decision"] == "hold_for_review"


def test_future_citation_of_superseded_source_still_holds_with_link_note(desk_db):
    first = _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    review.record_resolution(
        case["representative_finding_id"], reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated allocation statement for FY2024.",
        treatment="use_a", db_path=desk_db,
    )
    impact_passage = next(
        p for p in first.passages if p.doc_id == "solfield_impact_2024" and p.page_no == 2
    )
    future = pipeline.run_pipeline(
        DEMO_BY_KEY["solar_share_conflict"]["question"],
        provider=MockProvider(), db_path=desk_db, save=True,
        answer_override=f"In 2024, 54% of net proceeds were allocated to solar projects [{impact_passage.marker}].",
    )
    assert future.decision == "hold_for_review"
    claim = future.claims[0]
    assert claim.resolved_by_review is False
    assert claim.resolution_ids == []
    assert claim.conflicts and claim.conflicts[0].resolved_by_review is False
    assert "superseded by resolution" in claim.conflicts[0].resolution_note


def test_precedence_rule_is_scoped_by_docs_values_years_version_and_hash(desk_db):
    first = _run(desk_db, "solar_share_conflict")
    case = _case(desk_db, "cross_document_conflict")
    res = review.record_resolution(
        case["representative_finding_id"], reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated allocation statement for FY2024.",
        treatment="use_a", db_path=desk_db,
    )
    raw = first.claims[0].conflicts[0]

    def fresh_conflict(**updates):
        c = Conflict.model_validate(raw.model_dump())
        c.resolved_by_review = False
        c.resolution_id = None
        c.resolution_note = ""
        return c.model_copy(update=updates)

    # Same scope matches.
    c = fresh_conflict()
    assert review.apply_resolution_memory([c], first.claims[0].claim.text, db_path=desk_db) == [res["id"]]
    assert c.resolved_by_review and c.resolution_id == res["id"]

    # Different values do not match.
    c = fresh_conflict(value_a="70%")
    assert review.apply_resolution_memory([c], first.claims[0].claim.text, db_path=desk_db) == []
    assert not c.resolved_by_review

    # Different year scope does not match.
    c = fresh_conflict(
        span_a=raw.span_a.model_copy(update={"quote": "In 2023, 62% of net proceeds were allocated to solar projects."}),
        span_b=raw.span_b.model_copy(update={"quote": "In 2023, 54% of net proceeds were allocated to solar projects."}),
    )
    assert review.apply_resolution_memory([c], "In 2023, 62% of net proceeds were allocated to solar projects.", db_path=desk_db) == []
    assert not c.resolved_by_review

    # Unrelated metric context does not match even with same docs and values.
    c = fresh_conflict(
        metric="Numeric figure: rooftop exclusion eligibility",
        span_a=raw.span_a.model_copy(update={"quote": "Rooftop solar is excluded from eligibility."}),
        span_b=raw.span_b.model_copy(update={"quote": "Rooftop solar is eligible for financing."}),
    )
    assert review.apply_resolution_memory([c], "Rooftop solar is excluded from eligibility.", db_path=desk_db) == []
    assert not c.resolved_by_review

    # A changed document version / hash expires the rule instead of applying silently.
    conn = db.connect(desk_db)
    try:
        conn.execute(
            "UPDATE documents SET version = ?, sha256 = ? WHERE doc_id = ?",
            ("ingest-v2-revised", "0" * 64, "solfield_impact_2024"),
        )
        conn.commit()
    finally:
        conn.close()
    after = _run(desk_db, "solar_share_conflict")
    assert after.decision == "hold_for_review"
    assert all(not c.resolved_by_review for c in after.claims)
    rule = db.list_precedence_rules(resolution_id=res["id"], db_path=desk_db)[0]
    assert rule["status"] == "expired"


# --------------------------------------------------------------------------- metrics
def test_product_metrics_time_override_recurrence_and_retest(desk_db):
    trap = _run(desk_db, "use_of_proceeds")
    _run(desk_db, "solar_share_conflict")
    trap_row = db.get_run_findings(int(trap.meta.id), db_path=desk_db)[0]
    db.add_override(
        trap_row["id"], "A. Reviewer",
        "Issuer confirmed the corrected framework wording and signed off the answer.",
        "release_with_warning", db_path=desk_db,
    )
    metrics0 = review.product_metrics(db_path=desk_db)
    assert metrics0["overrides_total"] == 1
    assert metrics0["overridden_findings"] == 1
    assert metrics0["override_rate"] == pytest.approx(1 / metrics0["findings_total"])
    assert metrics0["resolutions_count"] == 0
    assert metrics0["time_to_resolution_samples"] == 0
    assert metrics0["conflict_recurrence_count"] == 0
    assert metrics0["retest_total"] == 0 and metrics0["retest_pass_rate"] == 0.0

    case = _case(desk_db, "cross_document_conflict")
    two_hours_ago = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn = db.connect(desk_db)
    try:
        conn.execute(
            "UPDATE findings SET created_at = ? WHERE id = ?",
            (two_hours_ago, int(case["representative_finding_id"])),
        )
        conn.commit()
    finally:
        conn.close()

    res = review.record_resolution(
        case["representative_finding_id"], reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated allocation statement for FY2024.",
        treatment="use_a", db_path=desk_db,
    )
    review.retest_resolution(res["id"], db_path=desk_db)
    _run(desk_db, "solar_share_conflict")

    metrics = review.product_metrics(db_path=desk_db)
    assert metrics["resolutions_count"] == 1 and metrics["resolved_count"] == 1
    assert metrics["time_to_resolution_samples"] == 1
    assert 1.5 <= metrics["time_to_resolution_hours"] <= 3.0
    assert metrics["override_rate"] == pytest.approx(
        metrics["overridden_findings"] / metrics["findings_total"]
    )
    assert metrics["override_rate"] > 0
    # Both the corrected-answer retest and the later matching run reused memory.
    assert metrics["conflict_recurrence_count"] == 2
    assert metrics["conflict_recurrence_runs"] == 2
    assert metrics["retest_passed"] == 1 and metrics["retest_failed"] == 0
    assert metrics["retest_total"] == 1
    assert metrics["retest_pass_rate"] == 1.0
    assert metrics["resolution_retests"] == 1
    assert metrics["active_precedence_rules"] == 1

    triage = review.build_triage(db_path=desk_db)
    assert triage["metrics"]["conflict_recurrence_count"] == 2
    assert len(triage["resolutions"]) == 1
    assert len(triage["rules"]) == 1


# --------------------------------------------------------------------------- UI screens
def test_review_desk_and_side_by_side_resolution_ui(desk_client, desk_db):
    empty = desk_client.get("/review")
    html = empty.get_data(as_text=True)
    assert empty.status_code == 200
    for text in [
        "Review &amp; Resolution Desk", "Time to resolution", "Override rate",
        "Conflict recurrence", "Retest pass rate", "0 open case(s)",
        "No resolutions recorded yet", "No source-precedence rules yet",
        "Cross-document conflict", "Generation error", "Checker failure", "Missing citation",
    ]:
        assert text in html

    _run(desk_db, "solar_share_conflict")
    desk = desk_client.get("/review").get_data(as_text=True)
    assert "1 open case(s)" in desk
    assert "62%" in desk and "54%" in desk
    assert "Open side-by-side resolution" in desk

    case = _case(desk_db, "cross_document_conflict")
    fid = case["representative_finding_id"]
    page = desk_client.get(f"/review/case/{fid}")
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    for text in [
        "Side-by-side resolution", "Conflicting passages", "Document A", "Document B",
        "Document date", "As-of date", "Document SHA-256", "Page",
        "Allocation Report 2024", "Impact Report 2024",
        "Use document A", "Use document B", "Document A supersedes document B",
        "Document B supersedes document A", "Request corrected answer",
        "Accept as unresolved", "Record resolution",
    ]:
        assert text in html
    assert "62%" in html and "54%" in html
    assert case["sides"]["a"]["sha256"] in html
    assert case["sides"]["b"]["sha256"] in html
    assert "In 2024, 62% of net proceeds were allocated to solar projects." in html
    assert "In 2024, 54% of net proceeds were allocated to solar projects" in html

    # validation errors flash and do not persist a resolution
    bad = desk_client.post(
        f"/review/case/{fid}",
        data={"reviewer": "", "rationale": "The Allocation Report is authoritative for FY2024.", "treatment": "use_a"},
        follow_redirects=True,
    )
    assert "Reviewer name is required" in bad.get_data(as_text=True)
    assert db.list_resolutions(db_path=desk_db) == []
    bad2 = desk_client.post(
        f"/review/case/{fid}",
        data={"reviewer": "A. Reviewer", "rationale": "too short", "treatment": "use_a"},
        follow_redirects=True,
    )
    assert "at least 10 characters" in bad2.get_data(as_text=True)
    assert db.list_resolutions(db_path=desk_db) == []

    posted = desk_client.post(
        f"/review/case/{fid}",
        data={
            "reviewer": "A. Reviewer",
            "rationale": "The Allocation Report is the dedicated allocation statement for FY2024.",
            "treatment": "use_a",
        },
        follow_redirects=True,
    )
    html = posted.get_data(as_text=True)
    assert posted.status_code == 200
    assert "Resolution #1" in html
    assert "For FY2024 solar allocation, Allocation Report 2024 62% supersedes Impact Report 2024 54%" in html
    assert "A. Reviewer" in html
    assert "Before / after diff" in html
    assert "62% of net proceeds were allocated to solar projects" in html
    res = db.list_resolutions(db_path=desk_db)[0]

    # the case route redirects settled cases to the decision record
    again = desk_client.get(f"/review/case/{fid}")
    assert again.status_code == 302
    assert f"/review/resolution/{res['id']}" in again.headers["Location"]

    retested = desk_client.post(
        f"/review/resolution/{res['id']}/retest",
        data={"corrected_answer": res["seeded_answer"]},
        follow_redirects=True,
    )
    html = retested.get_data(as_text=True)
    assert retested.status_code == 200
    assert "Original finding" in html and "Corrected retest" in html
    assert "100.0" in html
    assert "Release" in html and "S0" in html
    assert "Resolved by review" in html
    assert "In 2024, 62% of net proceeds were allocated to solar projects." in html
    updated = db.get_resolution(res["id"], db_path=desk_db)
    assert updated["retest_run_id"] is not None
    assert f"Open retest run #{updated['retest_run_id']}" in html

    _run(desk_db, "solar_share_conflict")
    detail = desk_client.get(f"/review/resolution/{res['id']}").get_data(as_text=True)
    assert "Future findings resolved by this decision" in detail
    assert "Resolved by review" in detail
    desk = desk_client.get("/review").get_data(as_text=True)
    assert "Resolutions: 1" in desk and "Active precedence rules: 1" in desk
    assert f"/review/resolution/{res['id']}" in desk
    assert "Exact evidence spans" not in desk  # diff lives on the resolution screen

    rule_id = db.list_precedence_rules(db_path=desk_db)[0]["id"]
    expired = desk_client.post(f"/review/rule/{rule_id}/expire", follow_redirects=True)
    html = expired.get_data(as_text=True)
    assert "expired" in html.lower()
    assert db.list_precedence_rules(db_path=desk_db)[0]["status"] == "expired"
    future = _run(desk_db, "solar_share_conflict")
    assert future.decision == "hold_for_review"

    assert desk_client.get("/review/resolution/99999").status_code == 404
    assert desk_client.get("/review/case/99999").status_code == 404
    home = desk_client.get("/").get_data(as_text=True)
    assert 'href="/review"' in home


def test_review_case_ui_for_non_conflict_finding(desk_client, desk_db):
    _run(desk_db, "use_of_proceeds")
    case = _case(desk_db, "generation_error")
    page = desk_client.get(f"/review/case/{case['representative_finding_id']}")
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert "Accepted evidence candidates" in html
    assert "Request corrected answer" in html and "Accept as unresolved" in html
    assert "Use document A" not in html
    assert "has allocated the net proceeds" in html


# --------------------------------------------------------------------------- docs
def test_readme_is_ascii_only_and_has_no_em_dash():
    root = Path(__file__).resolve().parents[1]
    text = (root / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in text
    bad = sorted({ch for ch in text if ord(ch) > 127})
    assert bad == [], f"non-ASCII characters in README.md: {bad!r}"
