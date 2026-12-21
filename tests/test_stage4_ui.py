"""Stage 4: Flask screens (Ask, Evidence, Findings, Evaluation) and workflows."""
from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import pytest

from greenline import db, eval_dataset, eval_runner, pipeline
from greenline.demo_scripts import DEMO_BY_KEY
from greenline.llm import MockProvider


@pytest.fixture()
def ui_db(tmp_path, ingested_db):
    path = tmp_path / "ui.db"
    shutil.copy(ingested_db, path)
    return path


@pytest.fixture()
def client(ui_db, monkeypatch):
    monkeypatch.setenv("GREENLINE_DB", str(ui_db))
    monkeypatch.setenv("GREENLINE_PROVIDER", "mock")
    import app as app_module

    importlib.reload(app_module)
    app = app_module.create_app(db_path=ui_db, auto_ingest=False)
    app.config.update(TESTING=True, SECRET_KEY="test-secret")
    return app.test_client()


def _run_scenario(question: str, db_path: Path, answer: str | None = None) -> int:
    run = pipeline.run_pipeline(
        question, provider=MockProvider(), db_path=db_path,
        answer_override=answer, save=True,
    )
    return int(run.meta.id)


def _ask(client, question: str, answer: str = ""):
    return client.post(
        "/ask", data={"question": question, "answer": answer}, follow_redirects=True
    )


# --------------------------------------------------------------------------- shell
def test_index_and_navigation_shell(client):
    resp = client.get("/")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    for text in [
        "Green Bond Intelligence Platform", "Engineered for Proof.",
        "Modules", "Comparison", "Analytics", "Evaluation", "SYNTHETIC",
    ]:
        assert text in html
    # The hero pill is rendered uppercase by CSS.
    assert "uppercase" in html
    # navigation links exist
    for href in ['href="/ask"', 'href="/evidence"', 'href="/findings"', 'href="/evaluation"']:
        assert href in html


# --------------------------------------------------------------------------- Ask
def test_ask_post_creates_run_and_renders_claim_statuses(client, ui_db):
    scenario = DEMO_BY_KEY["use_of_proceeds"]
    resp = _ask(client, scenario["question"])
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "contradicted" in html
    assert "Block and escalate" in html
    assert "Status" in html and "Failure stage" in html
    assert "Evidence" in html
    runs = db.list_runs(db_path=ui_db)
    assert len(runs) == 1
    run = db.get_run(runs[0]["id"], db_path=ui_db)
    assert run is not None
    assert run.decision == "block_and_escalate" and run.severity == "S3"
    assert run.claims[0].status == "contradicted"
    assert run.claims[0].score is not None and run.claims[0].score < 60


def test_ask_validation_and_missing_run(client):
    bad = client.post("/ask", data={"question": "   "}, follow_redirects=True)
    assert bad.status_code == 200
    assert "Enter a question to verify" in bad.get_data(as_text=True)
    missing = client.get("/ask?run=99999", follow_redirects=True)
    assert missing.status_code == 200
    assert "was not found" in missing.get_data(as_text=True)


# --------------------------------------------------------------------------- Evidence
def test_evidence_shows_claim_source_span_highlights_and_differences(client, ui_db):
    scenario = DEMO_BY_KEY["use_of_proceeds"]
    run_id = _run_scenario(scenario["question"], ui_db)
    # Real call goes through the browser flow too, so verification matches the app.
    run = db.get_run(run_id, db_path=ui_db)
    resp = client.get(f"/evidence?run={run_id}")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "What was claimed" in html and "What the source says" in html
    assert "has allocated the net proceeds" in html
    assert '<mark class="hl hl-primary"' in html
    assert "Green Bond Framework" in html
    assert "Diff" in html or "Difference" in html or "Status" in html
    assert "Claim and source" in html
    claim = run.claims[0]
    assert claim.evidence and claim.evidence[0].verified
    assert claim.evidence[0].page_no == 2
    assert "intends to allocate" in claim.evidence[0].quote
    # Query missing params falls back to the latest run.
    resp2 = client.get("/evidence")
    assert resp2.status_code == 200
    assert "Block and escalate" in resp2.get_data(as_text=True)


def test_evidence_shows_source_conflict_not_silent_resolution(client, ui_db):
    scenario = DEMO_BY_KEY["solar_share_conflict"]
    run_id = _run_scenario(scenario["question"], ui_db)
    resp = client.get(f"/evidence?run={run_id}&claim=0")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "SOURCE CONFLICT" in html
    assert "62%" in html and "54%" in html
    assert "Allocation Report" in html and "Impact Report" in html
    assert "never silently resolved" in html


def test_evidence_for_answer_level_omission_finding(client, ui_db):
    scenario = DEMO_BY_KEY["solar_and_co2"]
    run_id = _run_scenario(scenario["question"], ui_db)
    rows = db.get_run_findings(run_id, db_path=ui_db)
    finding_rows = [r for r in rows if r["kind"] == "answer"]
    assert finding_rows and finding_rows[0]["status"] == "omission"
    resp = client.get(f"/evidence?finding={finding_rows[0]['id']}")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "Omission" in html or "omission" in html
    assert "212,000" in html
    assert "Claim and source" in html or "Back to" in html or "Findings" in html
    # A run that also has verifiable claims renders those claims; the
    # answer-level finding itself is reached through its finding link.
    claim_view = client.get(f"/evidence?run={run_id}")
    assert claim_view.status_code == 200
    cv = claim_view.get_data(as_text=True)
    assert "What was claimed" in cv and "62% of net proceeds" in cv


def test_evidence_404_for_unknown_records(client):
    assert client.get("/evidence?run=99999").status_code == 404
    assert client.get("/evidence?finding=99999").status_code == 404
    assert client.get("/no-such-page").status_code == 404


# --------------------------------------------------------------------------- Findings
def test_findings_register_filters_and_links(client, ui_db):
    trap = _run_scenario(DEMO_BY_KEY["use_of_proceeds"]["question"], ui_db)
    conflict = _run_scenario(DEMO_BY_KEY["solar_share_conflict"]["question"], ui_db)
    clean = _run_scenario(DEMO_BY_KEY["disbursed"]["question"], ui_db)

    all_html = client.get("/findings").get_data(as_text=True)
    assert "Every finding has an owner" in all_html
    assert "Reviewer override" in all_html
    assert f"/evidence?run={trap}&amp;claim=0" in all_html or f"/evidence?run={trap}&claim=0" in all_html
    assert "S3" in all_html and "S2" in all_html and "S0" in all_html

    sev = client.get("/findings?severity=S3&status=contradicted&change_type=Status").get_data(as_text=True)
    assert "has allocated the net proceeds" in sev
    assert "Rooftop solar" not in sev and "EUR 310 million" not in sev
    assert "Status" in sev

    stage = client.get("/findings?failure_stage=source_conflict").get_data(as_text=True)
    assert "62% of net proceeds" in stage
    assert "has allocated the net proceeds" not in stage
    assert "source_conflict" in stage or "Source conflict" in stage

    warning = client.get("/findings?decision=release_with_warning").get_data(as_text=True)
    assert "No findings match these filters" in warning

    run_filter = client.get(f"/findings?run={clean}").get_data(as_text=True)
    assert "EUR 310 million had been disbursed" in run_filter
    assert "has allocated the net proceeds" not in run_filter


def test_findings_override_requires_written_reason_and_is_audited(client, ui_db):
    trap = _run_scenario(DEMO_BY_KEY["use_of_proceeds"]["question"], ui_db)
    rows = db.get_run_findings(trap, db_path=ui_db)
    fid = rows[0]["id"]
    assert rows[0]["decision"] == "block_and_escalate"

    # missing reviewer
    r1 = client.post(
        f"/findings/{fid}/override",
        data={"reviewer": "", "reason": "Reviewed the corrected memo and attachments.", "decision": "release_with_warning"},
        follow_redirects=True,
    )
    assert r1.status_code == 200 and "Reviewer name is required" in r1.get_data(as_text=True)
    assert db.get_finding(fid, db_path=ui_db)["decision"] == "block_and_escalate"
    assert db.list_overrides(fid, db_path=ui_db) == []

    # reason too short
    r2 = client.post(
        f"/findings/{fid}/override",
        data={"reviewer": "A. Reviewer", "reason": "too short", "decision": "release_with_warning"},
        follow_redirects=True,
    )
    assert "at least 10 characters" in r2.get_data(as_text=True)
    assert db.list_overrides(fid, db_path=ui_db) == []

    # invalid decision
    r3 = client.post(
        f"/findings/{fid}/override",
        data={"reviewer": "A. Reviewer", "reason": "Reviewed the corrected memo and attachments.", "decision": "auto_approve"},
        follow_redirects=True,
    )
    assert "Choose a valid override decision" in r3.get_data(as_text=True)
    assert db.list_overrides(fid, db_path=ui_db) == []

    # valid override
    reason = "Source memo corrected and signed off by compliance; warning accepted."
    r4 = client.post(
        f"/findings/{fid}/override",
        data={"reviewer": "A. Reviewer", "reason": reason, "decision": "release_with_warning"},
        follow_redirects=True,
    )
    html = r4.get_data(as_text=True)
    assert r4.status_code == 200
    assert "Override recorded" in html
    row = db.get_finding(fid, db_path=ui_db)
    assert row["decision"] == "release_with_warning"
    assert row["result"]["remediation"]["original_decision"] == "block_and_escalate"
    assert row["result"]["remediation"]["overridden_by"] == "A. Reviewer"
    assert row["result"]["remediation"]["override_reason"] == reason
    run = db.get_run(trap, db_path=ui_db)
    assert run.decision == "release_with_warning"
    assert run.claims[0].decision == "release_with_warning"
    overrides = db.list_overrides(fid, db_path=ui_db)
    assert len(overrides) == 1 and overrides[0]["reason"] == reason and overrides[0]["reviewer"] == "A. Reviewer"
    assert reason in client.get("/findings").get_data(as_text=True)


# --------------------------------------------------------------------------- retest
def test_retest_route_creates_linked_run_and_closes_remediation(client, ui_db):
    scenario = DEMO_BY_KEY["use_of_proceeds"]
    trap = _run_scenario(scenario["question"], ui_db)
    run = db.get_run(trap, db_path=ui_db)
    marker = next(p.marker for p in run.passages if "intends to allocate" in p.text)
    corrected = (
        "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind projects "
        f"in Kenya and Vietnam [{marker}]."
    )
    missing = client.post(f"/retest/{trap}", data={"corrected_answer": "  "}, follow_redirects=True)
    assert "Paste the corrected answer" in missing.get_data(as_text=True)
    assert len(db.list_runs(db_path=ui_db)) == 1

    resp = client.post(f"/retest/{trap}", data={"corrected_answer": corrected}, follow_redirects=True)
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    assert "RETEST" in html
    assert "released" in html.lower() or "Release" in html
    runs = db.list_runs(db_path=ui_db)
    assert len(runs) == 2
    new_run = db.get_run(runs[0]["id"], db_path=ui_db)
    assert new_run.meta.retest_of == trap
    assert new_run.decision == "release" and new_run.claims[0].status == "supported"
    original = db.get_run(trap, db_path=ui_db)
    assert original.decision == "block_and_escalate"  # original decision is preserved
    rem = original.claims[0].remediation
    assert rem.status == "retest_passed"
    assert rem.retest_run_id == new_run.meta.id
    assert "intends to allocate" in (rem.retest_result or "")
    # Evidence page for the corrected run shows the verified span and hides retest prefill.
    ev = client.get(f"/evidence?run={new_run.meta.id}").get_data(as_text=True)
    assert '<mark class="hl hl-primary"' in ev and "Source wording" not in ev


# --------------------------------------------------------------------------- Evaluation
def test_evaluation_page_empty_state_then_report(client, ui_db, tmp_path):
    empty = client.get("/evaluation").get_data(as_text=True)
    assert "No evaluation report yet" in empty and "python scripts/run_eval.py" in empty

    ds_path = tmp_path / "dataset.json"
    eval_dataset.build_dataset(out_path=ds_path, db_path=ui_db)
    raw_bytes = ds_path.read_bytes()
    payload = json.loads(raw_bytes.decode("utf-8"))
    import hashlib

    payload["sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    payload["_path"] = str(ds_path)
    # Run the real harness on a small stratified slice for the screen test.
    picks = []
    seen_groups = set()
    for item in payload["items"]:
        if item["group"] not in seen_groups:
            seen_groups.add(item["group"])
            picks.append(item)
        if len(picks) >= 8:
            break
    payload["items"] = picks
    result = eval_runner.evaluate_dataset(payload, db_path=ui_db, provider=MockProvider(), save=True)
    assert result["eval_id"]

    html = client.get("/evaluation").get_data(as_text=True)
    assert "No evaluation report yet" not in html
    for text in [
        "MOCK MODE", "labels draft", "Citation exists only", "Single model judge",
        "GreenLine combined checks", "Missed S2/S3", "False alarms", "Review rate",
        "Mock-mode demonstration only", "does not establish", "not independently verified",
    ]:
        assert text in html
    assert f"{len(picks)} items" in html
