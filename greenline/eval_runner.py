"""Evaluation harness: score three checkers on the draft-labelled claim set.

Methods compared on the same items:
  * citation_exists    - flags only a missing or unresolvable citation marker.
  * single_judge       - one provider.compare_claim call against the cited passage.
  * greenline_combined - real retrieval, claim checks, conflict index and
                         whole-answer omission checks through the pipeline.

Positive means the method flags the claim for review or blocking. Labels in the
dataset are drafts marked unverified, and mock-mode output is a demonstration
of the harness rather than an accuracy claim about any live model.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config, db, ingest, pipeline, retrieve, scoring
from .conflicts import ConflictIndex
from .llm import get_provider
from .schemas import (
    CHANGE_TYPES,
    SEVERITIES,
    DatasetItem,
    EvalItemResult,
    EvalReport,
    GoldLabel,
    MethodMetrics,
    MethodPrediction,
)

ROOT = Path(__file__).resolve().parents[1]
METHOD_KEYS = ["citation_exists", "single_judge", "greenline_combined"]
METHOD_LABELS = {
    "citation_exists": "Citation existence only",
    "single_judge": "Single model judge",
    "greenline_combined": "GreenLine combined checks",
}
K_RETRIEVE = 8

MOCK_DISCLAIMER = (
    "Mock-mode demonstration only: predictions come from the deterministic mock provider, "
    "not a live language model. These numbers exercise the evaluation harness and do not "
    "establish accuracy on other documents, domains or models."
)
LIVE_DISCLAIMER = (
    "Single evaluation run on a small draft-labelled sample. Results are specific to this "
    "dataset, provider and model and do not establish accuracy on other documents or domains."
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def decision_for_label(label: GoldLabel, rules: dict) -> str:
    if label.hard_fail:
        return rules["decisions"]["hard_fail_decision"]
    return rules["decisions"][label.severity]


def is_flagged(status: str, decision: str, rules: dict) -> bool:
    ev = rules["evaluation"]
    return status in ev["flagged_statuses"] or decision in ev["flagged_decisions"]


def _prediction(
    *,
    status: str,
    severity: str,
    decision: str,
    change_types: list[str],
    duration_ms: float,
    detail: str,
    item: DatasetItem,
    rules: dict,
) -> MethodPrediction:
    flagged = is_flagged(status, decision, rules)
    gold_decision = decision_for_label(item.label, rules)
    gold_flagged = is_flagged(item.label.status, gold_decision, rules)
    correct = bool(
        flagged == gold_flagged
        and status == item.label.status
        and severity == item.label.severity
    )
    return MethodPrediction(
        status=status,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        change_types=[ct for ct in CHANGE_TYPES if ct in change_types],  # type: ignore[arg-type]
        flagged=flagged,
        correct=correct,
        duration_ms=round(duration_ms, 3),
        detail=detail[:500],
    )


def _unverifiable_no_citation(
    item: DatasetItem, rules: dict, detail: str, duration_ms: float = 0.0
) -> MethodPrediction:
    sev = rules["severity"]["by_status"]["unverifiable"]
    dec = rules["decisions"][sev]
    return _prediction(
        status="unverifiable",
        severity=sev,
        decision=dec,
        change_types=["Citation mismatch"],
        duration_ms=duration_ms,
        detail=detail,
        item=item,
        rules=rules,
    )


def _answer_with_marker(claim: str, marker: str | None) -> str:
    text = _clean(claim)
    if not marker:
        return text
    if text.endswith("."):
        return f"{text[:-1]} [{marker}]."
    return f"{text} [{marker}]."


def _marker_for(passages: list, chunk_id: str | None) -> str | None:
    if not chunk_id:
        return None
    for p in passages:
        if p.chunk_id == chunk_id:
            return p.marker
    return None


# =========================================================================== methods
def run_citation_exists(item: DatasetItem, passages: list, rules: dict) -> MethodPrediction:
    t0 = time.perf_counter()
    marker = _marker_for(passages, item.cited_chunk_id)
    if item.cited_chunk_id is None:
        return _unverifiable_no_citation(
            item, rules, "No citation marker is attached to the claim.", (time.perf_counter() - t0) * 1000
        )
    if marker is None:
        return _unverifiable_no_citation(
            item, rules, "The citation points to a passage that was not retrieved.", (time.perf_counter() - t0) * 1000
        )
    return _prediction(
        status="supported",
        severity="S0",
        decision=rules["decisions"]["S0"],
        change_types=[],
        duration_ms=(time.perf_counter() - t0) * 1000,
        detail="A citation marker exists and resolves to a retrieved passage; no content check is performed.",
        item=item,
        rules=rules,
    )


def run_single_judge(
    item: DatasetItem, passages: list, provider, rules: dict
) -> MethodPrediction:
    t0 = time.perf_counter()
    marker = _marker_for(passages, item.cited_chunk_id)
    if item.cited_chunk_id is None:
        return _unverifiable_no_citation(
            item, rules, "No cited passage exists for a single-judge comparison.", (time.perf_counter() - t0) * 1000
        )
    cited = next((p for p in passages if p.chunk_id == item.cited_chunk_id), None)
    if cited is None or marker is None:
        return _unverifiable_no_citation(
            item, rules, "The cited passage was not retrieved, so the judge has nothing to compare.",
            (time.perf_counter() - t0) * 1000,
        )
    try:
        verdict = provider.compare_claim(
            item.claim, cited.doc_title, cited.page_no, cited.text, related=[]
        )
        outcome = scoring.evaluate_claim(
            claim_text=item.claim,
            semantic=verdict,
            det_findings=[],
            conflicts=[],
            cited_ok=True,
            primary_sentence=cited.text,
            window_quote=cited.text,
            rules=rules,
        )
    except Exception as exc:  # noqa: BLE001 - checker error must hold
        sev = rules["severity"]["by_status"]["unverifiable"]
        dec = rules["decisions"][sev]
        return _prediction(
            status="unverifiable", severity=sev, decision=dec, change_types=[],
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"Single-judge checker failed: {type(exc).__name__}: {exc}",
            item=item, rules=rules,
        )
    return _prediction(
        status=outcome.status,
        severity=outcome.severity,
        decision=outcome.decision,
        change_types=list(outcome.change_types),
        duration_ms=(time.perf_counter() - t0) * 1000,
        detail=f"Single judge ({getattr(provider, 'model', 'unknown')}): {outcome.rationale}",
        item=item, rules=rules,
    )


def run_combined(
    item: DatasetItem,
    passages: list,
    provider,
    rules: dict,
    conflict_index: ConflictIndex | None,
    db_path: Path | str,
) -> MethodPrediction:
    t0 = time.perf_counter()
    marker = _marker_for(passages, item.cited_chunk_id)
    answer = _answer_with_marker(item.claim, marker)
    try:
        result = pipeline.analyze_answer(
            item.question,
            answer,
            passages,
            provider,
            db_path=db_path,
            conflict_index=conflict_index,
            dataset_version=str(item.label_origin),
            answer_mode="evaluation",
            rules=rules,
            save=False,
            apply_retest=False,
        )
    except Exception as exc:  # noqa: BLE001 - checker failure must hold
        sev = rules["severity"]["by_status"]["unverifiable"]
        dec = rules["decisions"][sev]
        return _prediction(
            status="unverifiable", severity=sev, decision=dec, change_types=[],
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail=f"Combined checker failed: {type(exc).__name__}: {exc}",
            item=item, rules=rules,
        )

    if not result.claims:
        sev = max([f.severity for f in result.findings] + ["S2"])  # type: ignore[list-item]
        dec = config.worst_decision(result.decision, rules["decisions"][sev])
        return _prediction(
            status="unverifiable", severity=sev, decision=dec, change_types=[],
            duration_ms=(time.perf_counter() - t0) * 1000,
            detail="The combined pipeline did not produce a claim result for this item.",
            item=item, rules=rules,
        )

    if len(result.claims) == 1:
        cr = result.claims[0]
    else:
        want = config.content_stems(item.claim)

        def overlap(claim_res) -> float:
            got = config.content_stems(claim_res.claim.text)
            return len(want & got) / max(len(want | got), 1)

        cr = max(result.claims, key=overlap)

    status = cr.status
    severity = cr.severity
    decision = cr.decision
    change_types = list(cr.change_types)
    detail_parts = [cr.rationale]

    # Whole-answer findings are part of the combined method. For a single-claim
    # dataset item an omission finding means that the claim, though accurate as
    # far as it goes, leaves out a material part of the requested answer.
    for finding in result.findings:
        severity = config.max_severity(severity, finding.severity)
        decision = config.worst_decision(decision, finding.decision)
        detail_parts.append(f"[{finding.kind}] {finding.detail}")
        if finding.kind == "omission":
            if status == "supported":
                status = "altered"
            if "Omission" not in change_types:
                change_types.append("Omission")
        elif finding.kind == "conflict":
            if status == "supported":
                status = "altered"
        elif finding.kind == "insufficient":
            if status == "supported":
                status = "unverifiable"

    return _prediction(
        status=status,
        severity=severity,
        decision=decision,
        change_types=change_types,
        duration_ms=(time.perf_counter() - t0) * 1000,
        detail=" ".join(p for p in detail_parts if p),
        item=item,
        rules=rules,
    )


# =========================================================================== metrics
def gold_flagged(item: DatasetItem, rules: dict) -> bool:
    return is_flagged(item.label.status, decision_for_label(item.label, rules), rules)


def _metrics_for(
    results: list[EvalItemResult], method: str, rules: dict, items_by_id: dict[str, DatasetItem]
) -> MethodMetrics:
    ev = rules["evaluation"]
    severe_set = set(ev["severe_severities"])
    tp = fp = tn = fn = 0
    flagged = 0
    missed_severe = severe_total = 0
    status_correct = 0
    total_ms = 0.0
    misses: list[str] = []
    false_alarm_ids: list[str] = []

    by_ct: dict[str, dict[str, int]] = {ct: {"total": 0, "flagged": 0} for ct in CHANGE_TYPES}
    by_sev: dict[str, dict[str, int]] = {sev: {"total": 0, "flagged": 0} for sev in SEVERITIES}

    for res in results:
        pred = res.predictions[method]
        gold = res.gold
        item = items_by_id[res.item_id]
        total_ms += pred.duration_ms
        if pred.flagged:
            flagged += 1
        if res.gold_flagged and pred.flagged:
            tp += 1
        elif not res.gold_flagged and pred.flagged:
            fp += 1
            false_alarm_ids.append(res.item_id)
        elif res.gold_flagged and not pred.flagged:
            fn += 1
            misses.append(res.item_id)
        else:
            tn += 1
        if gold.severity in severe_set:
            severe_total += 1
            if not pred.flagged:
                missed_severe += 1
        if pred.status == gold.status:
            status_correct += 1
        for ct in gold.change_types:
            by_ct[ct]["total"] += 1
            if pred.flagged:
                by_ct[ct]["flagged"] += 1
        by_sev[gold.severity]["total"] += 1
        if pred.flagged:
            by_sev[gold.severity]["flagged"] += 1

    total = len(results)
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    far = fp / (fp + tn) if (fp + tn) else None
    avg_ms = total_ms / total if total else 0.0
    return MethodMetrics(
        method=method,
        total=total,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        false_alarm_rate=far,
        missed_severe=missed_severe,
        severe_total=severe_total,
        review_rate=(flagged / total if total else 0.0),
        flagged=flagged,
        accuracy=((tp + tn) / total if total else 0.0),
        status_correct=status_correct,
        status_accuracy=(status_correct / total if total else 0.0),
        avg_ms=round(avg_ms, 3),
        total_ms=round(total_ms, 3),
        by_change_type=by_ct,
        by_severity=by_sev,
        misses=misses,
        false_alarm_ids=false_alarm_ids,
    )


def _combine_breakdown(
    results: list[EvalItemResult], rules: dict, field: str
) -> dict[str, dict[str, Any]]:
    ev = rules["evaluation"]
    severe_set = set(ev["severe_severities"])
    keys = list(CHANGE_TYPES) if field == "change_types" else list(SEVERITIES)
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        subset = []
        for res in results:
            gold = res.gold
            if field == "change_types" and key in gold.change_types:
                subset.append(res)
            elif field == "severity" and gold.severity == key:
                subset.append(res)
        if not subset:
            continue
        out[key] = {
            "total": len(subset),
            "by_method": {
                m: {"flagged": sum(1 for res in subset if res.predictions[m].flagged)}
                for m in METHOD_KEYS
            },
        }
    return out


def evaluate_dataset(
    dataset: dict[str, Any],
    *,
    db_path: Path | str,
    provider=None,
    save: bool = True,
    k: int = K_RETRIEVE,
) -> dict[str, Any]:
    """Run all three methods on a loaded dataset and return report, markdown and id."""
    db_path = Path(db_path)
    db.init_db(db_path)
    if not db.list_documents(db_path=db_path):
        ingest.ingest_all(reset=False, verbose=False, db_path=db_path)
    rules = config.load_rules()
    provider = provider or get_provider()
    raw_items = dataset.get("items", [])
    items = [DatasetItem.model_validate(x) for x in raw_items]
    if not items:
        raise ValueError("Evaluation dataset has no items.")

    retriever = retrieve.Retriever(db_path=db_path)
    passages_by_question: dict[str, list] = {}
    for item in items:
        if item.question not in passages_by_question:
            passages_by_question[item.question] = retrieve.scored_to_passages(
                retriever.search(item.question, k=k)
            )
    conflict_index = ConflictIndex(db_path)

    item_results: list[EvalItemResult] = []
    for item in items:
        passages = passages_by_question[item.question]
        retrieved_ids = {p.chunk_id for p in passages}
        if item.cited_chunk_id is not None and item.cited_chunk_id not in retrieved_ids:
            raise ValueError(
                f"{item.id}: cited chunk {item.cited_chunk_id} is not in top-{k} for its question"
            )
        if item.support_chunk_id is not None and item.support_chunk_id not in retrieved_ids:
            raise ValueError(
                f"{item.id}: support chunk {item.support_chunk_id} is not in top-{k} for its question"
            )

        preds: dict[str, MethodPrediction] = {
            "citation_exists": run_citation_exists(item, passages, rules),
            "single_judge": run_single_judge(item, passages, provider, rules),
            "greenline_combined": run_combined(
                item, passages, provider, rules, conflict_index, db_path
            ),
        }
        item_results.append(EvalItemResult(
            item_id=item.id,
            split=item.split,
            group=item.group,
            claim=item.claim,
            kind=item.kind,
            gold=item.label,
            gold_flagged=gold_flagged(item, rules),
            gold_severe=item.label.severity in set(rules["evaluation"]["severe_severities"]),
            predictions=preds,
        ))

    methods = {m: _metrics_for(item_results, m, rules, {i.id: i for i in items}) for m in METHOD_KEYS}
    splits = {
        "dev": sum(1 for i in items if i.split == "dev"),
        "test": sum(1 for i in items if i.split == "test"),
    }
    labels_verified = bool(raw_items) and all(bool(x.get("verified")) for x in raw_items)
    try:
        dataset_label = str(Path(dataset.get("_path", "data/eval/dataset.json")).resolve().relative_to(ROOT).as_posix())
    except Exception:  # noqa: BLE001
        dataset_label = str(dataset.get("_path", "data/eval/dataset.json"))
    label_note = dataset.get("label_note") or (
        "Labels are draft-generated and unverified; they were authored with the passages and must "
        "not be quoted as ground truth."
    )
    mock = getattr(provider, "mode", "mock") == "mock"

    report = EvalReport(
        created_at=_now(),
        provider=getattr(provider, "name", "unknown"),
        model=getattr(provider, "model", "unknown"),
        mode=getattr(provider, "mode", "mock"),
        dataset_path=dataset_label,
        dataset_sha=dataset.get("sha256", ""),
        rules_hash=config.rules_hash(rules),
        total_items=len(items),
        splits=splits,
        labels_verified=labels_verified,
        label_note=label_note,
        mock_disclaimer=MOCK_DISCLAIMER if mock else LIVE_DISCLAIMER,
        methods=methods,
        by_change_type=_combine_breakdown(item_results, rules, "change_types"),
        by_severity=_combine_breakdown(item_results, rules, "severity"),
        items=item_results,
    )
    report_dict = report.model_dump()
    markdown = render_markdown(report, rules)
    eval_id = None
    if save:
        eval_id = db.save_eval(report_dict, markdown, db_path=db_path)
        report_dict["id"] = eval_id
    return {
        "report": report_dict,
        "markdown": markdown,
        "eval_id": eval_id,
        "provider": provider,
    }


# =========================================================================== markdown
def _pct(num: int, den: int) -> str:
    return f"{num / den * 100:.1f}% ({num}/{den})" if den else "n/a (0/0)"


def _method_row(label: str, m: MethodMetrics) -> str:
    prec = f"{m.precision * 100:.1f}% ({m.true_positives}/{m.true_positives + m.false_positives})" if m.precision is not None else "n/a (0/0)"
    rec = f"{m.recall * 100:.1f}% ({m.true_positives}/{m.true_positives + m.false_negatives})" if m.recall is not None else "n/a (0/0)"
    far = f"{m.false_alarm_rate * 100:.1f}% ({m.false_positives}/{m.false_positives + m.true_negatives})" if m.false_alarm_rate is not None else "n/a (0/0)"
    return (
        f"| {label} | {m.total} | {m.true_positives} | {m.false_positives} | {m.true_negatives} | "
        f"{m.false_negatives} | {prec} | {rec} | {far} | {m.missed_severe}/{m.severe_total} | "
        f"{_pct(m.flagged, m.total)} | {_pct(m.status_correct, m.total)} | {m.avg_ms:.1f} |"
    )


def _subset_metrics(
    report: EvalReport, method: str, split: str | None, rules: dict
) -> MethodMetrics:
    items = [it for it in report.items if split is None or it.split == split]
    by_id: dict[str, DatasetItem] = {}
    for it in items:
        by_id[it.item_id] = DatasetItem(
            id=it.item_id, group=it.group, split=it.split, question="", claim=it.claim,
            kind=it.kind, label=it.gold,
        )
    return _metrics_for(items, method, rules, by_id)


def render_markdown(report: EvalReport, rules: dict) -> str:
    lines: list[str] = []
    lines.append("# GreenLine evaluation report")
    lines.append("")
    lines.append(f"- Created (UTC): {report.created_at}")
    lines.append(f"- Mode: {report.mode} | provider: {report.provider} | model: {report.model}")
    lines.append(f"- Dataset: {report.dataset_path} (sha256 {report.dataset_sha[:16]}...)")
    lines.append(
        f"- Items: {report.total_items} ({report.splits.get('dev', 0)} dev, {report.splits.get('test', 0)} test)"
    )
    lines.append(f"- Labels verified: {report.labels_verified} (draft-generated unless independently reviewed)")
    lines.append(f"- Rules hash: {report.rules_hash}")
    lines.append("")
    lines.append("## Disclaimers")
    lines.append("")
    lines.append(f"- **Mode note:** {report.mock_disclaimer}")
    lines.append(f"- **Label note:** {report.label_note}")
    lines.append("")
    lines.append("Positive means the method flags a claim for review or blocking (hold_for_review or block_and_escalate, or a non-supported status in the evaluation policy). Precision, recall, false-alarm rate and review rate always show raw counts beside percentages.")
    lines.append("")
    lines.append("## Overall results by method")
    lines.append("")
    lines.append("| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|")
    for mk in METHOD_KEYS:
        if mk in report.methods:
            lines.append(_method_row(METHOD_LABELS[mk], report.methods[mk]))
    lines.append("")
    lines.append("## Results by split")
    lines.append("")
    for split in ("dev", "test"):
        lines.append(f"### {split} split")
        lines.append("")
        lines.append("| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|")
        for mk in METHOD_KEYS:
            sm = _subset_metrics(report, mk, split, rules)
            lines.append(_method_row(METHOD_LABELS[mk], sm))
        lines.append("")
    lines.append("## Flag rate by draft change type")
    lines.append("")
    lines.append("| Change type | Items | " + " | ".join(METHOD_LABELS[m] for m in METHOD_KEYS) + " |")
    lines.append("|---|---:|" + "---|" * len(METHOD_KEYS))
    for ct in CHANGE_TYPES:
        cell = report.by_change_type.get(ct)
        if not cell:
            continue
        vals = []
        for mk in METHOD_KEYS:
            f = cell["by_method"].get(mk, {}).get("flagged", 0)
            vals.append(_pct(f, cell["total"]))
        lines.append(f"| {ct} | {cell['total']} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## Flag rate by draft severity")
    lines.append("")
    lines.append("| Severity | Items | " + " | ".join(METHOD_LABELS[m] for m in METHOD_KEYS) + " |")
    lines.append("|---|---:|" + "---|" * len(METHOD_KEYS))
    for sev in SEVERITIES:
        cell = report.by_severity.get(sev)
        if not cell:
            continue
        vals = []
        for mk in METHOD_KEYS:
            f = cell["by_method"].get(mk, {}).get("flagged", 0)
            vals.append(_pct(f, cell["total"]))
        lines.append(f"| {sev} | {cell['total']} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## Missed defects and false alarms")
    lines.append("")
    for mk in METHOD_KEYS:
        m = report.methods[mk]
        lines.append(f"### {METHOD_LABELS[mk]}")
        lines.append("")
        lines.append(f"- False negatives (missed defects): {len(m.misses)}")
        if m.misses:
            lines.append("  - " + ", ".join(m.misses))
        lines.append(f"- Missed S2/S3: {m.missed_severe} of {m.severe_total}")
        lines.append(f"- False alarms on supported claims: {len(m.false_alarm_ids)}")
        if m.false_alarm_ids:
            lines.append("  - " + ", ".join(m.false_alarm_ids))
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Variants of the same passage stay in the same group and the same split. Dev was used to debug the checks; test is reported once and not tuned against.")
    lines.append("- The dataset contains both a fictional, clearly marked synthetic issuer pack and public IFC and ICMA documents. Labels are draft-generated and unverified.")
    lines.append("- Single model judge sends the claim and the cited passage to one provider.compare_claim call without deterministic checks. Citation existence only checks that a marker resolves to a retrieved passage.")
    lines.append("- This prototype does not establish accuracy on other documents, domains or live models.")
    lines.append("")
    return "\n".join(lines)


# =========================================================================== convenience
def run_eval(
    *,
    dataset_path: Path | str,
    db_path: Path | str,
    provider=None,
    out_dir: Path | str | None = None,
    save: bool = True,
) -> dict[str, Any]:
    path = Path(dataset_path)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    import hashlib

    data["sha256"] = hashlib.sha256(raw).hexdigest()
    data["_path"] = str(path)
    result = evaluate_dataset(data, db_path=db_path, provider=provider, save=save)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(
            json.dumps(result["report"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out / "report.md").write_text(result["markdown"], encoding="utf-8")
    return result
