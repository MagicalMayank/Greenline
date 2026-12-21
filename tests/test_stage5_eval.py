"""Stage 5: draft-labelled evaluation dataset, harness, metric math, reports and CLI."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from greenline import config, db, eval_dataset, eval_runner, retrieve
from greenline.eval_dataset import V
from greenline.eval_runner import (
    METHOD_KEYS,
    MOCK_DISCLAIMER,
    _metrics_for,
    evaluate_dataset,
    is_flagged,
    render_markdown,
    run_eval,
)
from greenline.llm import MockProvider
from greenline.schemas import (
    CHANGE_TYPES,
    EvalItemResult,
    GoldLabel,
    MethodPrediction,
)

ROOT = Path(__file__).resolve().parents[1]

SLICE_IDS = [
    "dev-fw_use_proceeds-faithful",                       # supported S0
    "dev-alloc_disbursed-faithful_disbursed",             # supported S0
    "dev-fw_use_proceeds-status_upgrade",                 # contradicted S3 (certainty + status)
    "dev-fw_use_proceeds-scope_omitted",                  # altered S2 Scope (omission)
    "dev-icma_voluntary-mandatory",                       # contradicted S3 Certainty
    "dev-ifc_disbursed_commitments-full_disbursed",       # contradicted S3 Status + Number
    "dev-citation_solar_wrong-missing_citation",          # unverifiable S2 Citation mismatch
    "dev-alloc_solar_share-faithful_conflict",            # supported S2 source conflict
]

EXPECTED_IDS = set(SLICE_IDS)


# --------------------------------------------------------------------------- dataset
@pytest.fixture(scope="module")
def built_dataset(tmp_path_factory, ingested_db):
    out = tmp_path_factory.mktemp("evalset") / "dataset.json"
    payload = eval_dataset.build_dataset(out_path=out, db_path=ingested_db)
    return out, payload


def test_dataset_is_draft_labelled_balanced_and_covers_every_change_type(built_dataset):
    path, payload = built_dataset
    assert payload["label_origin"] == "draft-generated"
    assert payload["labels_verified"] is False
    assert "unverified" in payload["label_note"].lower()
    assert "test" in payload["split_policy"].lower()
    counts = payload["counts"]
    items = payload["items"]
    assert counts["total"] == len(items) >= 80
    assert counts["by_split"]["dev"] > 0 and counts["by_split"]["test"] > 0
    # Keep the two splits close so neither is a token few-shot sample.
    assert abs(counts["by_split"]["dev"] - counts["by_split"]["test"]) <= 10
    # Correct answers and both error families are represented.
    for kind in ("faithful", "natural_error", "planted_change"):
        assert counts["by_kind"][kind] >= 20
    # Every configured change type has at least one planted or natural example.
    for ct in CHANGE_TYPES:
        assert counts["by_change_type"][ct] >= 3, ct
    # Every claim is atomic: no citation markers, one sentence, no duplicate ids.
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))
    for it in items:
        assert it["label_origin"] == "draft-generated" and it["verified"] is False
        assert "[S" not in it["claim"]
        assert len(re.findall(r"[.!?](?:\s|$)", it["claim"])) == 1
        assert it["question"]
        assert it["cited_quote"] or it["cited_chunk_id"] is None
        assert it["label"]["status"] in ("supported", "altered", "contradicted", "unsupported", "unverifiable")
    # Labels obey the configured severity bands.
    for it in items:
        lb = it["label"]
        eval_dataset.validate_label(
            lb["status"], lb["change_types"], lb["severity"], lb["hard_fail"], it.get("notes", "")
        )


def test_dataset_variants_of_same_passage_stay_in_one_split(built_dataset):
    _path, payload = built_dataset
    keys_to_splits: dict[str, set[str]] = {}
    keys_to_cited: dict[str, set[str]] = {}
    for it in payload["items"]:
        key = it["group"].split(":", 1)[1]
        keys_to_splits.setdefault(key, set()).add(it["split"])
        keys_to_cited.setdefault(key, set()).add(it["cited_chunk_id"] or "")
    assert len(keys_to_splits) == 27
    assert all(len(s) == 1 for s in keys_to_splits.values())
    assert all(len(c) >= 1 for c in keys_to_cited.values())
    # A group shares one question and cited passage lineage.
    by_group: dict[str, set[str]] = {}
    for it in payload["items"]:
        by_group.setdefault(it["group"], set()).add(it["question"])
    assert all(len(q) == 1 for q in by_group.values())


def test_dataset_citations_resolve_in_real_top_k_retrieval(built_dataset, ingested_db):
    _path, payload = built_dataset
    retriever = retrieve.Retriever(db_path=ingested_db)
    cache: dict[str, set[str]] = {}
    for it in payload["items"]:
        if it["cited_chunk_id"] is None:
            continue
        q = it["question"]
        if q not in cache:
            cache[q] = {s.chunk.id for s in retriever.search(q, k=8)}
        assert it["cited_chunk_id"] in cache[q], it["id"]
        assert it["cited_doc_id"] and it["cited_page_no"] >= 1
    # The two planted missing-citation variants carry no citation on purpose.
    missing = [it["id"] for it in payload["items"] if it["cited_chunk_id"] is None]
    assert sorted(missing) == [
        "dev-citation_solar_wrong-missing_citation", "test-citation_disbursed_wrong-missing_citation",
    ]


def test_committed_dataset_file_is_valid_and_still_draft_labelled():
    path = ROOT / "data" / "eval" / "dataset.json"
    assert path.exists(), "run scripts/build_eval_dataset.py"
    data = eval_dataset.load_dataset(path)
    assert data["labels_verified"] is False and data["label_origin"] == "draft-generated"
    assert data["counts"]["total"] == len(data["items"]) >= 80
    assert data["sha256"]


def test_label_validation_rejects_incoherent_labels():
    with pytest.raises(ValueError):
        eval_dataset.validate_label("contradicted", ["Number or unit"], "S1", False)
    with pytest.raises(ValueError):
        eval_dataset.validate_label("supported", ["Scope"], "S0", False)
    with pytest.raises(ValueError):
        eval_dataset.validate_label("supported", [], "S2", False)  # only for displayed conflicts
    eval_dataset.validate_label("supported", [], "S2", False, "Displayed source conflict")
    with pytest.raises(ValueError):
        eval_dataset.validate_label("altered", [], "S2", False)
    with pytest.raises(ValueError):
        eval_dataset.validate_label("unverifiable", ["Citation mismatch"], "S0", False)
    with pytest.raises(ValueError):
        eval_dataset.validate_label("altered", ["Bogus type"], "S2", False)
    with pytest.raises(ValueError):
        eval_dataset.validate_label("supported", [], "S0", True)
    # Hard failures must be contradicted S3.
    eval_dataset.validate_label("contradicted", ["Status"], "S3", True)


def test_builder_rejects_markers_multi_sentence_claims_and_unretrieved_citations(ingested_db):
    base = dict(
        question="How does Solfield intend to use the net proceeds of its Green Bonds?",
        cited_chunk_id="solfield_framework_2023:p2:c1", support_chunk_id="solfield_framework_2023:p2:c1",
    )
    good = V("good", "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
                     "projects in Kenya and Vietnam.", "faithful", "supported", [], "S0", "Faithful.")
    bad_groups = [
        {
            "key": "bad_marker", "split": "dev", **base,
            "variants": [
                good,
                V("marker", "Solfield intends to allocate the net proceeds [S1] to eligible projects.",
                  "natural_error", "altered", ["Citation mismatch"], "S1", "Marker left in claim."),
                V("good", "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
                          "projects in Kenya and Vietnam.", "faithful", "supported", [], "S0", "Duplicate id."),
            ],
        },
        {
            "key": "bad_sentences", "split": "dev", **base,
            "variants": [
                good,
                V("two_sentences", "Solfield intends to allocate the proceeds. Eligible projects are in Kenya.",
                  "natural_error", "altered", ["Scope"], "S2", "Two sentences."),
            ],
        },
        {
            "key": "bad_citation", "split": "dev", **base,
            "variants": [
                good,
                V("unretrieved", "The financial close occurred by 31 December 2023.",
                  "planted_change", "contradicted", ["Number or unit"], "S3", "Wrong passage.",
                  hard=True, cited="icma_gbp_2022:p1:c0", support="icma_gbp_2022:p1:c0"),
            ],
        },
        {
            "key": "bad_label", "split": "dev", **base,
            "variants": [
                good,
                V("incoherent", "Solfield intends to allocate the proceeds.", "natural_error", "altered", ["Scope"], "S0", ""),
            ],
        },
        {
            "key": "bad_split", "split": "train", **base,
            "variants": [good, good],
        },
    ]
    items, errors = eval_dataset.build_items(bad_groups, ingested_db)
    joined = "\n".join(errors)
    assert "claim must not carry a citation marker" in joined
    assert "looks like multiple sentences" in joined
    assert "not in top-8" in joined
    assert "altered label needs change types and S1/S2" in joined
    assert "split must be dev or test" in joined
    assert "duplicate item id" in joined
    assert len(items) >= 1


# --------------------------------------------------------------------------- metrics
def _pred(status, severity, flagged, *, ct=None, ms=10.0):
    return MethodPrediction(
        status=status, severity=severity,
        decision={"S0": "release", "S1": "release_with_warning", "S2": "hold_for_review",
                  "S3": "block_and_escalate"}[severity],
        change_types=ct or [], flagged=flagged, correct=False, duration_ms=ms, detail="t",
    )


def _result(item_id, gold_status, gold_sev, gold_ct, pred, *, split="dev"):
    gold_flagged = is_flagged(
        gold_status,
        {"S0": "release", "S1": "release_with_warning", "S2": "hold_for_review",
         "S3": "block_and_escalate"}[gold_sev],
        config.load_rules(),
    )
    return EvalItemResult(
        item_id=item_id, split=split, group="g", claim="c", kind="planted_change",
        gold=GoldLabel(status=gold_status, change_types=gold_ct, severity=gold_sev,
                       hard_fail=(gold_status == "contradicted")),
        gold_flagged=gold_flagged, gold_severe=gold_sev in ("S2", "S3"),
        predictions={"m": pred},
    )


def test_metric_math_counts_percentages_and_lists_from_hand_built_predictions():
    rules = config.load_rules()
    results = [
        # FP: supported S0 gold, method flags it as altered S2.
        _result("fp", "supported", "S0", [], _pred("altered", "S2", True, ct=["Scope"], ms=20)),
        # TP: altered S2 gold, method flags.
        _result("tp", "altered", "S2", ["Scope"], _pred("altered", "S2", True, ct=["Scope"], ms=40)),
        # FN: contradicted S3 gold, method releases as supported.
        _result("fn", "contradicted", "S3", ["Number or unit"], _pred("supported", "S0", False, ms=0)),
        # TN: supported S0 gold, method does not flag.
        _result("tn", "supported", "S0", [], _pred("supported", "S0", False, ms=0)),
    ]
    items = {
        r.item_id: type("I", (), {"id": r.item_id})()
        for r in results
    }
    m = _metrics_for(results, "m", rules, items)
    assert (m.total, m.true_positives, m.false_positives, m.true_negatives, m.false_negatives) == (4, 1, 1, 1, 1)
    assert m.precision == pytest.approx(0.5) and m.recall == pytest.approx(0.5)
    assert m.false_alarm_rate == pytest.approx(0.5)       # 1 FP / 2 supported
    assert m.accuracy == pytest.approx(0.5)               # (TP + TN) / all
    assert m.review_rate == pytest.approx(0.5)            # 2 flagged / 4
    assert m.flagged == 2
    # Severe gold labels: altered S2 and contradicted S3.
    assert m.severe_total == 2 and m.missed_severe == 1
    assert m.status_correct == 2 and m.status_accuracy == pytest.approx(0.5)
    assert m.avg_ms == pytest.approx(15.0) and m.total_ms == pytest.approx(60.0)
    assert m.misses == ["fn"] and m.false_alarm_ids == ["fp"]
    assert m.by_change_type["Scope"] == {"total": 1, "flagged": 1}
    assert m.by_change_type["Number or unit"] == {"total": 1, "flagged": 0}
    assert m.by_change_type["Certainty"] == {"total": 0, "flagged": 0}
    assert m.by_severity["S0"] == {"total": 2, "flagged": 1}
    assert m.by_severity["S2"] == {"total": 1, "flagged": 1}
    assert m.by_severity["S3"] == {"total": 1, "flagged": 0}


# --------------------------------------------------------------------------- methods on a fixed slice
@pytest.fixture(scope="module")
def slice_eval(built_dataset, ingested_db, tmp_path_factory):
    _path, payload = built_dataset
    picked = [it for it in payload["items"] if it["id"] in EXPECTED_IDS]
    assert {it["id"] for it in picked} == EXPECTED_IDS
    data = {
        "label_note": payload["label_note"], "items": picked, "_path": "tests/slice.json",
    }
    work_db = tmp_path_factory.mktemp("evalslice") / "slice.db"
    import shutil

    shutil.copy(ingested_db, work_db)
    out = evaluate_dataset(data, db_path=work_db, provider=MockProvider(), save=True)
    return out, work_db


def test_citation_existence_only_flags_unresolvable_or_missing_citations(slice_eval):
    out, _db = slice_eval
    report = out["report"]
    m = report["methods"]["citation_exists"]
    assert (m["true_positives"], m["false_positives"], m["true_negatives"], m["false_negatives"]) == (1, 0, 2, 5)
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(1 / 6)
    assert m["recall"] < 0.5  # by construction it cannot see meaning changes
    by_id = {it["item_id"]: it for it in report["items"]}
    # A missing citation is held (unverifiable), never released.
    miss = by_id["dev-citation_solar_wrong-missing_citation"]["predictions"]["citation_exists"]
    assert miss["status"] == "unverifiable" and miss["severity"] == "S2"
    assert miss["flagged"] is True and "Citation mismatch" in miss["change_types"]
    # A wrong-but-existing citation is not caught by existence alone.
    status_up = by_id["dev-fw_use_proceeds-status_upgrade"]["predictions"]["citation_exists"]
    assert status_up["flagged"] is False and status_up["status"] == "supported"
    assert status_up["correct"] is False
    assert "no content check" in status_up["detail"].lower()


def test_single_model_judge_misses_scope_omission_status_and_conflict(slice_eval):
    out, _db = slice_eval
    report = out["report"]
    m = report["methods"]["single_judge"]
    # Caught: status upgrade, missing citation. Missed: scope omission, voluntary->mandatory,
    # full-disbursement contradiction, and the displayed source conflict.
    assert (m["true_positives"], m["false_positives"], m["true_negatives"], m["false_negatives"]) == (2, 0, 2, 4)
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(2 / 6)
    assert m["missed_severe"] == 4
    assert set(m["misses"]) == {
        "dev-fw_use_proceeds-scope_omitted", "dev-icma_voluntary-mandatory",
        "dev-ifc_disbursed_commitments-full_disbursed", "dev-alloc_solar_share-faithful_conflict",
    }
    assert m["false_alarm_ids"] == []
    by_id = {it["item_id"]: it for it in report["items"]}
    assert by_id["dev-fw_use_proceeds-scope_omitted"]["predictions"]["single_judge"]["status"] == "supported"
    assert by_id["dev-icma_voluntary-mandatory"]["predictions"]["single_judge"]["flagged"] is False


def test_combined_checks_flag_every_severe_defect_in_slice_without_false_alarms(slice_eval):
    out, _db = slice_eval
    report = out["report"]
    m = report["methods"]["greenline_combined"]
    assert (m["true_positives"], m["false_positives"], m["true_negatives"], m["false_negatives"]) == (6, 0, 2, 0)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["missed_severe"] == 0 and m["severe_total"] == 6
    assert m["false_alarm_ids"] == [] and m["misses"] == []
    assert m["status_correct"] == 8 and m["status_accuracy"] == 1.0
    by_id = {it["item_id"]: it for it in report["items"]}

    status_up = by_id["dev-fw_use_proceeds-status_upgrade"]["predictions"]["greenline_combined"]
    assert status_up["status"] == "contradicted" and status_up["severity"] == "S3"
    assert status_up["decision"] == "block_and_escalate"
    assert "Status" in status_up["change_types"]

    omitted = by_id["dev-fw_use_proceeds-scope_omitted"]["predictions"]["greenline_combined"]
    assert omitted["status"] == "altered" and omitted["severity"] == "S2"
    assert "Scope" in omitted["change_types"] and omitted["decision"] == "hold_for_review"

    full = by_id["dev-ifc_disbursed_commitments-full_disbursed"]["predictions"]["greenline_combined"]
    assert full["status"] == "contradicted" and "Number or unit" in full["change_types"]

    conflict = by_id["dev-alloc_solar_share-faithful_conflict"]["predictions"]["greenline_combined"]
    assert conflict["status"] == "supported" and conflict["severity"] == "S2" and conflict["flagged"] is True
    assert conflict["decision"] == "hold_for_review"

    missing = by_id["dev-citation_solar_wrong-missing_citation"]["predictions"]["greenline_combined"]
    assert missing["status"] == "unverifiable" and missing["severity"] == "S2" and missing["flagged"] is True


def test_report_persisted_has_disclaimers_breakdowns_raw_counts_and_markdown(slice_eval):
    out, work_db = slice_eval
    assert out["eval_id"]
    saved = db.get_latest_eval(db_path=work_db)
    assert saved is not None and saved["id"] == out["eval_id"]
    report = saved["report"]
    assert report["mode"] == "mock" and report["provider"] == "mock"
    assert report["labels_verified"] is False
    assert report["mock_disclaimer"] == MOCK_DISCLAIMER
    assert "do not establish accuracy" in MOCK_DISCLAIMER
    assert report["total_items"] == 8 and report["splits"] == {"dev": 8, "test": 0}
    assert set(report["methods"]) == set(METHOD_KEYS)
    assert report["by_change_type"]["Scope"]["total"] >= 1
    assert report["by_severity"]["S3"]["total"] >= 3
    for ct in ("Scope", "Status", "Number or unit", "Certainty", "Citation mismatch"):
        assert ct in report["by_change_type"]
        assert set(report["by_change_type"][ct]["by_method"]) == set(METHOD_KEYS)
    md = out["markdown"]
    assert md == saved["report_md"]
    assert "Labels verified: False (draft-generated" in md
    assert "Mode: mock" in md and "Mock-mode demonstration only" in md
    for text in ("Precision", "Recall", "False alarms", "Missed", "Review rate"):
        assert text.lower() in md.lower()
    # Raw counts appear beside percentages, e.g. "50.0% (1/2)" or "100.0% (6/6)".
    assert "100.0% (6/6)" in md
    assert "33.3% (2/6)" in md
    # Per change type and severity breakdowns are rendered with counts.
    assert "## Flag rate by draft change type" in md and "## Flag rate by draft severity" in md
    assert "do not establish accuracy on other documents, domains or models" in md
    assert "does not establish accuracy on other documents, domains or live models" in md
    # Re-rendering the validated report gives the same Markdown.
    from greenline.schemas import EvalReport

    assert render_markdown(EvalReport.model_validate(report), config.load_rules()) == md


def test_run_eval_cli_helper_writes_report_files(tmp_path, built_dataset, ingested_db):
    _path, full = built_dataset
    data_path = tmp_path / "dataset.json"
    # two faithful + one planted change to keep this CLI test quick
    keep = {"dev-fw_use_proceeds-faithful", "dev-fw_use_proceeds-status_upgrade", "dev-fw_financial_close-faithful"}
    payload = dict(full)
    payload["items"] = [it for it in full["items"] if it["id"] in keep]
    data_path.write_text(json.dumps(payload), encoding="utf-8")
    work_db = tmp_path / "cli.db"
    import shutil

    shutil.copy(ingested_db, work_db)
    out_dir = tmp_path / "out"
    res = run_eval(dataset_path=data_path, db_path=work_db, provider=MockProvider(), out_dir=out_dir, save=True)
    assert res["eval_id"]
    files = sorted(p.name for p in out_dir.iterdir())
    assert files == ["report.json", "report.md"]
    stored = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert stored["total_items"] == 3 and stored["dataset_sha"] and len(stored["dataset_sha"]) == 64
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Mode: mock" in md and "Mock-mode demonstration only" in md
    saved = db.get_latest_eval(db_path=work_db)
    assert saved["id"] == res["eval_id"] and saved["report"]["total_items"] == 3
