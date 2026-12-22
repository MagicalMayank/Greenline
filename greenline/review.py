"""Review & Resolution Desk service logic.

Sits on top of the existing findings, remediation, overrides, retest and
conflict index. Turns held / blocked findings into a triage queue grouped by
root cause, settles duplicate conflict cases once, records auditable
resolutions with a word-for-word source-precedence memory, seeds corrected
answers from accepted evidence and builds before/after retest diffs.

Original findings and their decisions are never rewritten here. A resolution
is a separate record linked to every affected finding.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from . import config, db
from .demo_scripts import DEMO_SCENARIOS

ROOT_CAUSES = (
    "cross_document_conflict",
    "generation_error",
    "checker_failure",
    "missing_citation",
)
ROOT_CAUSE_LABELS = {
    "cross_document_conflict": "Cross-document conflict",
    "generation_error": "Generation error",
    "checker_failure": "Checker failure",
    "missing_citation": "Missing citation",
}
ROOT_CAUSE_DESCRIPTIONS = {
    "cross_document_conflict": "Two documents state different values for the same metric and period. Duplicate conflicts share one case and one resolution.",
    "generation_error": "The answer changed meaning, left out material evidence, or failed to generate. Seed a corrected answer, retest and compare.",
    "checker_failure": "A parser or checker could not complete verification. The finding stays held until the check succeeds.",
    "missing_citation": "A claim cannot be linked to an exact source span because its citation is missing or invalid.",
}

TREATMENTS = (
    "use_a",
    "use_b",
    "supersede_a",
    "supersede_b",
    "request_corrected_answer",
    "accept_unresolved",
)
TREATMENT_LABELS = {
    "use_a": "Use document A",
    "use_b": "Use document B",
    "supersede_a": "Document A supersedes document B",
    "supersede_b": "Document B supersedes document A",
    "request_corrected_answer": "Request corrected answer",
    "accept_unresolved": "Accept as unresolved",
}
TREATMENT_DESCRIPTIONS = {
    "use_a": "Accept document A for this claim and record a scoped precedence rule.",
    "use_b": "Accept document B for this claim and record a scoped precedence rule.",
    "supersede_a": "Mark document B superseded by document A until a corrected version is issued.",
    "supersede_b": "Mark document A superseded by document B until a corrected version is issued.",
    "request_corrected_answer": "Pick accepted evidence, seed a corrected answer and retest it while recording the scoped precedence.",
    "accept_unresolved": "Record that the conflict or finding stays unresolved. No precedence rule is created.",
}
CITATION_CODES = {
    "citation_missing", "citation_unknown_marker", "citation_invalid",
    "cited_quarantined_chunk", "citation_mismatch", "citation_unsupported",
}
_METRIC_GENERIC = {
    "numeric", "figure", "checker", "flagged", "source", "conflict", "metric", "value", "values",
}
_TOPIC_GENERIC = _METRIC_GENERIC | {
    "net", "proceed", "proceeds", "project", "projects", "amount", "total",
}
_TOPIC_MAP = {
    "allocat": "allocation",
    "disburs": "disbursement",
    "exclud": "exclusion",
    "negat": "negation",
    "scop": "scope",
    "attribut": "attribution",
    "estimat": "estimate",
}


# =========================================================================== helpers
def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    raw = value.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _conflicts_of(row: dict) -> list[dict]:
    res = row.get("result") or {}
    return list(res.get("conflicts") or [])


def _evidence_of(row: dict) -> list[dict]:
    res = row.get("result") or {}
    return list(res.get("evidence") or [])


def _metric_tokens(metric: str | None) -> list[str]:
    tokens = set(re.findall(r"[a-z0-9]+", (metric or "").lower()))
    return sorted(tokens - _METRIC_GENERIC)


def _normalize_value(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").lower())


def classify_finding(row: dict) -> str:
    """Map one held / blocked finding row to one of four triage root causes."""
    res = row.get("result") or {}
    stage = (res.get("remediation") or {}).get("failure_stage") or row.get("failure_stage") or ""
    if row.get("kind") == "claim":
        codes = {str(f.get("code") or "") for f in (res.get("det_findings") or [])}
        markers = ((res.get("claim") or {}).get("citation_markers") or [])
        if res.get("conflicts") or stage == "source_conflict":
            return "cross_document_conflict"
        if stage == "retrieval" and (codes & CITATION_CODES or not markers):
            return "missing_citation"
        if stage == "generation":
            return "generation_error"
        if stage in ("checking", "parsing", "retrieval"):
            return "checker_failure"
        if res.get("status") == "unverifiable":
            return "missing_citation" if (codes & CITATION_CODES or not markers) else "checker_failure"
        return "generation_error"
    if row.get("status") == "conflict" or res.get("conflicts") or stage == "source_conflict":
        return "cross_document_conflict"
    if row.get("status") == "omission" or stage == "generation":
        return "generation_error"
    return "checker_failure"


def conflict_group_key(conflict: dict) -> str:
    """Stable key that groups duplicate conflicts across runs and claims.

    The key is direction-independent: citing the Allocation Report and citing
    the Impact Report for the same 62% vs 54% disagreement must land in one
    case. Years from both spans and the conflict metric keep periods apart.
    """
    pairs = sorted([
        f"{(conflict.get('span_a') or {}).get('doc_id', '')}={_normalize_value(conflict.get('value_a'))}",
        f"{(conflict.get('span_b') or {}).get('doc_id', '')}={_normalize_value(conflict.get('value_b'))}",
    ])
    year_blob = " ".join([
        str(conflict.get("metric") or ""),
        str((conflict.get("span_a") or {}).get("quote") or ""),
        str((conflict.get("span_b") or {}).get("quote") or ""),
    ])
    years = _years_in(year_blob)
    suffix = "|" + ",".join(str(y) for y in years) if years else ""
    return "conflict:" + "|".join(pairs) + suffix


def finding_group_key(row: dict) -> str:
    root = classify_finding(row)
    if root == "cross_document_conflict":
        confs = _conflicts_of(row)
        if confs:
            return conflict_group_key(confs[0])
    return f"{root}:finding:{row.get('id')}"


def short_doc_title(title: str | None) -> str:
    t = re.sub(r"\s*\(synthetic\)\s*", " ", title or "", flags=re.IGNORECASE)
    t = re.sub(r"^[^-]{1,70}\s+-\s+", "", t)
    t = re.sub(r"^Green Bond\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip(" -")
    return t or (title or "document")


def _years_in(text: str | None) -> list[int]:
    return sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", text or "")})


def _topic_from_metric(metric: str | None) -> str:
    tokens: list[str] = []
    for tok in re.findall(r"[a-z0-9]+", (metric or "").lower()):
        if tok in _TOPIC_GENERIC:
            continue
        mapped = _TOPIC_MAP.get(tok, tok)
        if mapped not in tokens:
            tokens.append(mapped)
    if not tokens:
        return "the disputed metric"
    if "allocation" in tokens:
        others = sorted(t for t in tokens if t != "allocation")
        return " ".join(others + ["allocation"]).strip() or "allocation"
    return " ".join(tokens)


def extract_as_of(doc_date: str | None, title: str | None = "", page_text: str | None = "") -> str:
    pattern = re.compile(
        r"\bas\s+(?:of|at)\s+([0-9]{1,2}\s+[A-Za-z]+\s+[0-9]{4}|[A-Za-z]+\s+[0-9]{1,2},?\s+[0-9]{4}|[0-9]{4})",
        re.IGNORECASE,
    )
    for blob in (doc_date or "", title or "", (page_text or "")[:2200]):
        m = pattern.search(blob)
        if m:
            return " ".join(m.group(1).split()).strip(",;)")
    return (doc_date or "").strip()


def _side_from_span(
    span: dict, value: str, *, db_path=None,
    doc_cache: dict[str, Any] | None = None,
    page_cache: dict[tuple[str, int], Any] | None = None,
) -> dict:
    doc_cache = doc_cache if doc_cache is not None else {}
    page_cache = page_cache if page_cache is not None else {}
    doc_id = str(span.get("doc_id") or "")
    page_no = int(span.get("page_no") or 0)
    if doc_id not in doc_cache:
        doc_cache[doc_id] = db.get_document(doc_id, db_path=db_path)
    doc = doc_cache.get(doc_id)
    key = (doc_id, page_no)
    if key not in page_cache:
        page_cache[key] = db.get_page(doc_id, page_no, db_path=db_path) if doc_id and page_no else None
    page = page_cache.get(key)
    title = (doc.title if doc else span.get("doc_title")) or doc_id
    doc_date = (doc.doc_date if doc else span.get("doc_date")) or ""
    return {
        "doc_id": doc_id,
        "doc_title": title,
        "doc_short": short_doc_title(title),
        "doc_date": doc_date,
        "as_of": extract_as_of(doc_date, title, page.text if page else ""),
        "sha256": (doc.sha256 if doc else "") or "",
        "version": (doc.version if doc else "") or "",
        "page_no": page_no,
        "chunk_id": str(span.get("chunk_id") or ""),
        "span_id": str(span.get("span_id") or ""),
        "quote": str(span.get("quote") or ""),
        "char_start": int(span.get("char_start") or 0),
        "char_end": int(span.get("char_end") or 0),
        "verified": bool(span.get("verified")),
        "role": str(span.get("role") or ""),
        "method": str(span.get("method") or ""),
        "note": str(span.get("note") or ""),
        "value": str(value or ""),
    }


def _questions_for_runs(run_ids: list[int], db_path=None) -> dict[int, str]:
    ids = [int(r) for r in run_ids if r is not None]
    if not ids:
        return {}
    conn = db.connect(db_path)
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(f"SELECT id, question FROM runs WHERE id IN ({q})", ids).fetchall()
        return {int(r["id"]): r["question"] for r in rows}
    finally:
        conn.close()


def _finding_brief(row: dict, questions: dict[int, str]) -> dict:
    res = row.get("result") or {}
    claim_text = ""
    if row.get("kind") == "claim":
        claim_text = ((res.get("claim") or {}).get("text") or row.get("claim_text") or "")
    detail = row.get("summary") or res.get("detail") or claim_text
    rem = res.get("remediation") or {}
    return {
        "id": int(row["id"]),
        "run_id": int(row["run_id"]),
        "idx": int(row.get("idx") or 0),
        "question": questions.get(int(row["run_id"]), ""),
        "kind": row.get("kind") or "",
        "status": row.get("status") or "",
        "severity": row.get("severity") or "",
        "decision": row.get("decision") or "",
        "claim_text": claim_text,
        "detail": detail,
        "failure_stage": rem.get("failure_stage") or row.get("failure_stage") or "",
        "created_at": row.get("created_at") or "",
        "remediation_status": rem.get("status") or "",
        "retest_run_id": rem.get("retest_run_id"),
    }


def _case_side_a_b(conflict: dict, db_path=None) -> dict:
    doc_cache: dict[str, Any] = {}
    page_cache: dict[tuple[str, int], Any] = {}
    return {
        "a": _side_from_span(conflict.get("span_a") or {}, conflict.get("value_a") or "",
                             db_path=db_path, doc_cache=doc_cache, page_cache=page_cache),
        "b": _side_from_span(conflict.get("span_b") or {}, conflict.get("value_b") or "",
                             db_path=db_path, doc_cache=doc_cache, page_cache=page_cache),
    }


def _evidence_sides(rows: list[dict], db_path=None) -> list[dict]:
    doc_cache: dict[str, Any] = {}
    page_cache: dict[tuple[str, int], Any] = {}
    seen: set[tuple] = set()
    out: list[dict] = []
    for row in rows:
        for span in _evidence_of(row):
            key = (span.get("doc_id"), span.get("page_no"), span.get("chunk_id"), span.get("quote"))
            if key in seen:
                continue
            seen.add(key)
            out.append(_side_from_span(span, "", db_path=db_path,
                                       doc_cache=doc_cache, page_cache=page_cache))
            if len(out) >= 4:
                return out
    return out


def build_case(
    finding_id: int, db_path=None, *, all_rows: list[dict] | None = None,
    link_map: dict[int, dict] | None = None,
) -> dict | None:
    row = db.get_finding(finding_id, db_path=db_path)
    if row is None:
        return None
    all_rows = all_rows if all_rows is not None else db.list_findings(db_path=db_path)
    link_map = link_map if link_map is not None else db.resolution_link_map(db_path=db_path)
    root = classify_finding(row)
    key = finding_group_key(row)
    row_link = link_map.get(int(row["id"]))
    row_res_id = int(row_link["resolution_id"]) if row_link else None
    group_rows = [
        r for r in all_rows
        if r.get("decision") in ("hold_for_review", "block_and_escalate")
        and finding_group_key(r) == key
        and (
            (row_res_id is None and int(r["id"]) not in link_map)
            or (row_res_id is not None and int(r["id"]) in link_map
                and int(link_map[int(r["id"])]["resolution_id"]) == row_res_id)
        )
    ]
    if row not in group_rows:
        if row.get("decision") in ("hold_for_review", "block_and_escalate"):
            group_rows.append(row)
        elif not group_rows:
            group_rows = [row]
    group_rows.sort(key=lambda r: int(r["id"]))
    rep = group_rows[0]
    questions = _questions_for_runs([int(r["run_id"]) for r in group_rows], db_path=db_path)
    findings = [_finding_brief(r, questions) for r in group_rows]
    claim_texts: list[str] = []
    for r in group_rows:
        text = ((r.get("result") or {}).get("claim") or {}).get("text") if r.get("kind") == "claim" else ""
        if text and text not in claim_texts:
            claim_texts.append(text)
    if not claim_texts:
        claim_texts = [findings[0]["detail"]] if findings else []
    conflicts = _conflicts_of(rep)
    conflict = conflicts[0] if conflicts else None
    has_conflict = root == "cross_document_conflict" and conflict is not None
    sides: dict | None = None
    evidence_sides: list[dict] = []
    metric = ""
    if has_conflict and conflict is not None:
        sides = _case_side_a_b(conflict, db_path=db_path)
        metric = conflict.get("metric") or ""
        doc_ids = sorted({sides["a"]["doc_id"], sides["b"]["doc_id"]} - {""})
    else:
        evidence_sides = _evidence_sides(group_rows, db_path=db_path)
        doc_ids = sorted({s["doc_id"] for s in evidence_sides if s.get("doc_id")})
    existing_ids = sorted({int(link_map[r["id"]]["resolution_id"]) for r in group_rows if r["id"] in link_map})
    if has_conflict:
        treatments = [
            {
                "value": t, "label": TREATMENT_LABELS[t], "description": TREATMENT_DESCRIPTIONS[t],
                "requires_side": t == "request_corrected_answer",
            }
            for t in TREATMENTS
        ]
    else:
        treatments = [
            {
                "value": t, "label": TREATMENT_LABELS[t], "description": TREATMENT_DESCRIPTIONS[t],
                "requires_side": False,
            }
            for t in ("request_corrected_answer", "accept_unresolved")
        ]
    questions_list: list[str] = []
    for f in findings:
        if f["question"] and f["question"] not in questions_list:
            questions_list.append(f["question"])
    return {
        "representative_finding_id": int(rep["id"]),
        "finding_ids": [int(r["id"]) for r in group_rows],
        "group_key": key,
        "root_cause": root,
        "root_label": ROOT_CAUSE_LABELS.get(root, root),
        "has_conflict": has_conflict,
        "conflict": conflict,
        "metric": metric,
        "claim_text": claim_texts[0] if claim_texts else "",
        "claim_texts": claim_texts,
        "question": questions_list[0] if questions_list else "",
        "questions": questions_list,
        "detail": findings[0]["detail"] if findings else "",
        "findings": findings,
        "run_ids": sorted({int(r["run_id"]) for r in group_rows}),
        "doc_ids": doc_ids,
        "sides": sides,
        "evidence_sides": evidence_sides,
        "treatments": treatments,
        "existing_resolution_ids": existing_ids,
        "existing_resolution_id": existing_ids[-1] if existing_ids else None,
        "resolved": bool(existing_ids),
    }


def build_triage(db_path=None) -> dict:
    all_rows = db.list_findings(db_path=db_path)
    link_map = db.resolution_link_map(db_path=db_path)
    resolutions = db.list_resolutions(db_path=db_path)
    rules = db.list_precedence_rules(db_path=db_path)
    held = [r for r in all_rows if r.get("decision") in ("hold_for_review", "block_and_escalate")]
    open_rows = [r for r in held if int(r["id"]) not in link_map]
    resolved_rows = [r for r in held if int(r["id"]) in link_map]

    grouped: dict[str, dict[str, list[dict]]] = {root: {} for root in ROOT_CAUSES}
    for row in open_rows:
        root = classify_finding(row)
        key = finding_group_key(row)
        grouped.setdefault(root, {}).setdefault(key, []).append(row)

    root_causes: list[dict] = []
    total_open_cases = 0
    for root in ROOT_CAUSES:
        cases: list[dict] = []
        keys = sorted(grouped.get(root, {}).keys(), key=lambda k: min(int(r["id"]) for r in grouped[root][k]))
        for key in keys:
            rows = grouped[root][key]
            rep_id = min(int(r["id"]) for r in rows)
            case = build_case(rep_id, db_path=db_path, all_rows=all_rows, link_map=link_map)
            if case is not None:
                cases.append(case)
        total_open_cases += len(cases)
        root_causes.append({
            "key": root,
            "label": ROOT_CAUSE_LABELS.get(root, root),
            "description": ROOT_CAUSE_DESCRIPTIONS.get(root, ""),
            "cases": cases,
            "finding_count": sum(len(c["finding_ids"]) for c in cases),
        })

    metrics = product_metrics(
        db_path=db_path, all_rows=all_rows, link_map=link_map,
        resolutions=resolutions, rules=rules,
    )
    for res in resolutions:
        res["affected_count"] = len(res.get("finding_ids") or [])
        res["has_retest"] = bool(res.get("retest_run_id"))
        res["treatment_label"] = TREATMENT_LABELS.get(res.get("treatment") or "", res.get("treatment") or "")
        res["root_label"] = ROOT_CAUSE_LABELS.get(res.get("root_cause") or "", res.get("root_cause") or "")
    return {
        "root_causes": root_causes,
        "open_rows": open_rows,
        "open_finding_count": len(open_rows),
        "open_case_count": total_open_cases,
        "resolved_finding_count": len(resolved_rows),
        "held_blocked_count": len(held),
        "resolutions": resolutions,
        "rules": rules,
        "metrics": metrics,
    }


# =========================================================================== resolution recording
def _scenario_for_question(question: str | None) -> dict | None:
    qn = " ".join((question or "").split()).lower()
    if not qn:
        return None
    for sc in DEMO_SCENARIOS:
        if " ".join(sc["question"].split()).lower() == qn:
            return sc
    return None


def _resolve_template(template: str, passages) -> str | None:
    out = template
    for needle in re.findall(r"\[\[(.+?)\]\]", template):
        marker = None
        for p in passages:
            if needle.lower() in config.normalize_text(p.text).lower():
                marker = p.marker
                break
        if marker is None:
            return None
        out = out.replace(f"[[{needle}]]", f"[{marker}]")
    return out


def _marker_for_side(side: dict, run) -> str:
    if run is None:
        return ""
    quote = config.normalize_text(side.get("quote") or "").lower()
    chunk_id = side.get("chunk_id") or ""
    doc_id = side.get("doc_id") or ""
    page_no = int(side.get("page_no") or 0)
    for p in run.passages:
        if chunk_id and p.chunk_id == chunk_id:
            return p.marker
    if quote:
        for p in run.passages:
            if quote in config.normalize_text(p.text).lower():
                return p.marker
    for p in run.passages:
        if doc_id and p.doc_id == doc_id and page_no and int(p.page_no) == page_no:
            return p.marker
    return ""


def _marker_for_text(text: str, run) -> str:
    if run is None or not text:
        return ""
    stems = config.content_stems(text)
    best = (0.0, "")
    for p in run.passages:
        score = config.jaccard(stems, config.content_stems(p.text))
        if score > best[0]:
            best = (score, p.marker)
    return best[1]


def _quote_with_marker(quote: str, side: dict, run) -> str:
    quote = " ".join((quote or "").split())
    if not quote:
        return ""
    marker = _marker_for_side(side, run)
    if not marker:
        return quote
    if quote[-1] in ".!?":
        return f"{quote[:-1]} [{marker}]{quote[-1]}"
    return f"{quote} [{marker}]"


def _accepted_evidence_side(case: dict) -> dict | None:
    sides = case.get("evidence_sides") or []
    for side in sides:
        if side.get("role") == "primary":
            return side
    return sides[0] if sides else None


def seed_corrected_answer(run, case: dict, accepted_side: str = "") -> str:
    """Build a corrected answer from the original question and accepted evidence."""
    if run is None:
        return ""
    if case.get("has_conflict") and accepted_side in ("a", "b"):
        side = ((case.get("sides") or {}).get(accepted_side)) or {}
        return _quote_with_marker(side.get("quote") or "", side, run)
    scenario = _scenario_for_question(run.meta.question)
    if scenario and scenario.get("corrected_answer"):
        resolved = _resolve_template(scenario["corrected_answer"], run.passages)
        if resolved:
            return resolved
    side = _accepted_evidence_side(case)
    if side is not None:
        seeded = _quote_with_marker(side.get("quote") or "", side, run)
        if seeded:
            return seeded
    claim_text = " ".join((case.get("claim_text") or "").split())
    if claim_text:
        marker = _marker_for_text(claim_text, run)
        if marker and f"[{marker}]" not in claim_text:
            return f"{claim_text} [{marker}]"
        return claim_text
    return run.meta.answer or ""


def build_precedence_statement(
    sides: dict, winner_side: str, years: list[int], metric: str,
) -> str:
    loser_side = "b" if winner_side == "a" else "a"
    winner = sides[winner_side]
    loser = sides[loser_side]
    period = f"FY{years[0]}" if years else "the stated period"
    topic = _topic_from_metric(metric)
    return (
        f"For {period} {topic}, {short_doc_title(winner.get('doc_title'))} "
        f"{winner.get('value')} supersedes {short_doc_title(loser.get('doc_title'))} "
        f"{loser.get('value')} until a corrected {short_doc_title(loser.get('doc_title'))} is issued."
    )


def record_resolution(
    finding_id: int, *, reviewer: str, rationale: str, treatment: str,
    authoritative_side: str = "", db_path=None,
) -> dict | None:
    """Validate and persist one auditable resolution for every finding in the case."""
    reviewer = (reviewer or "").strip()
    rationale = (rationale or "").strip()
    treatment = (treatment or "").strip()
    if not reviewer:
        raise ValueError("Reviewer name is required for a resolution.")
    if len(rationale) < 10:
        raise ValueError("A written rationale of at least 10 characters is required for a resolution.")
    if treatment not in TREATMENTS:
        raise ValueError("Choose a valid resolution treatment.")
    case = build_case(finding_id, db_path=db_path)
    if case is None:
        return None
    if case.get("existing_resolution_id"):
        raise ValueError(
            f"This case is already settled by resolution #{case['existing_resolution_id']}."
        )
    allowed = {t["value"] for t in case.get("treatments") or []}
    if treatment not in allowed:
        raise ValueError("That treatment is not applicable to this finding.")

    has_conflict = bool(case.get("has_conflict"))
    side = ""
    if has_conflict:
        if treatment in ("use_a", "supersede_a"):
            side = "a"
        elif treatment in ("use_b", "supersede_b"):
            side = "b"
        elif treatment == "request_corrected_answer":
            side = (authoritative_side or "").strip().lower()
            if side not in ("a", "b"):
                raise ValueError(
                    "Choose accepted evidence (document A or document B) before requesting a corrected answer."
                )
        elif treatment == "accept_unresolved":
            side = ""
    else:
        if treatment not in ("request_corrected_answer", "accept_unresolved"):
            raise ValueError("Source-precedence treatments apply only to cross-document conflicts.")
        side = ""

    status = "unresolved" if treatment == "accept_unresolved" else "resolved"
    created = db.now_iso()
    rules = config.load_rules()
    rules_hash = config.rules_hash(rules)
    claim_text = case.get("claim_text") or ""
    metric = case.get("metric") or ""
    sides = case.get("sides") or {}
    years = _years_in(" ".join([case.get("question") or "", claim_text] + [
        s.get("quote") or "" for s in sides.values()
    ]))
    winner = loser = None
    if has_conflict and side in ("a", "b"):
        winner = sides[side]
        loser = sides["b" if side == "a" else "a"]
        if not years:
            years = _years_in(" ".join([winner.get("doc_title") or "", loser.get("doc_title") or ""]))
    statement = ""
    if winner and loser and treatment != "accept_unresolved":
        statement = build_precedence_statement(sides, side, years, metric)

    rule = None
    if winner and loser and treatment != "accept_unresolved":
        tag_blob = " ".join(
            [metric, claim_text]
            + [str(s.get("quote") or "") for s in sides.values()]
        )
        tags = sorted(
            t for t in config.content_stems(tag_blob)
            if t not in _METRIC_GENERIC and not t.isdigit()
        )
        if not tags:
            tags = sorted(config.content_stems(claim_text))[:8]
        scope = {
            "metric_tags": tags,
            "years": years,
            "topic": _topic_from_metric(metric),
            "winner_doc_id": winner["doc_id"],
            "loser_doc_id": loser["doc_id"],
            "winner_value": winner["value"],
            "loser_value": loser["value"],
            "winner_version": winner["version"],
            "loser_version": loser["version"],
            "winner_sha256": winner["sha256"],
            "loser_sha256": loser["sha256"],
        }
        rule = {
            "created_at": created,
            "status": "active",
            "statement": statement,
            "metric_tags": tags,
            "years": years,
            "winner_doc_id": winner["doc_id"],
            "winner_version": winner["version"],
            "winner_sha256": winner["sha256"],
            "winner_value": winner["value"],
            "loser_doc_id": loser["doc_id"],
            "loser_version": loser["version"],
            "loser_sha256": loser["sha256"],
            "loser_value": loser["value"],
            "scope": scope,
        }

    seeded = ""
    if treatment != "accept_unresolved":
        orig_run_id = case["run_ids"][0] if case.get("run_ids") else None
        run = db.get_run(orig_run_id, db_path=db_path) if orig_run_id is not None else None
        seeded = seed_corrected_answer(run, case, side)

    links = []
    links_relation = "accepted_unresolved" if status == "unresolved" else "settled"
    for f in case.get("findings") or []:
        links.append({
            "finding_id": int(f["id"]),
            "run_id": int(f["run_id"]),
            "relation": links_relation,
            "created_at": created,
            "note": statement or "Accepted as unresolved by reviewer decision.",
        })
    record = {
        "created_at": created,
        "reviewer": reviewer,
        "rationale": rationale,
        "treatment": treatment,
        "root_cause": case["root_cause"],
        "group_key": case["group_key"],
        "status": status,
        "authoritative_side": side or None,
        "rules_hash": rules_hash,
        "question": case.get("question") or "",
        "claim_text": claim_text,
        "metric": metric,
        "case": case,
        "finding_ids": case["finding_ids"],
        "doc_ids": case["doc_ids"],
        "winner_doc_id": winner["doc_id"] if winner else None,
        "winner_value": winner["value"] if winner else None,
        "loser_doc_id": loser["doc_id"] if loser else None,
        "loser_value": loser["value"] if loser else None,
        "statement": statement,
        "seeded_answer": seeded or None,
    }
    resolution_id = db.save_resolution(record, links, rule=rule, db_path=db_path)
    return db.get_resolution(resolution_id, db_path=db_path)


# =========================================================================== precedence memory
def apply_resolution_memory(conflicts: list, claim_text: str, db_path=None) -> list[int]:
    """Mark matching future conflicts resolved-by-review using active scoped rules.

    A rule only applies while both involved document versions / hashes are
    unchanged and only when the claim cites the winning document and value.
    Citing the superseded source still holds and carries a note pointing at the
    resolution. Returns the resolution ids applied.
    """
    if not conflicts:
        return []
    rules = db.list_precedence_rules(active_only=True, db_path=db_path)
    if not rules:
        return []
    applied: list[int] = []
    doc_cache: dict[str, Any] = {}
    for conflict in conflicts:
        if getattr(conflict, "resolved_by_review", False):
            continue
        for rule in rules:
            wid = rule["winner_doc_id"]
            lid = rule["loser_doc_id"]
            if wid not in doc_cache:
                doc_cache[wid] = db.get_document(wid, db_path=db_path)
            if lid not in doc_cache:
                doc_cache[lid] = db.get_document(lid, db_path=db_path)
            wdoc = doc_cache.get(wid)
            ldoc = doc_cache.get(lid)
            if wdoc is None or ldoc is None:
                continue
            if (
                wdoc.version != rule["winner_version"] or wdoc.sha256 != rule["winner_sha256"]
                or ldoc.version != rule["loser_version"] or ldoc.sha256 != rule["loser_sha256"]
            ):
                db.deactivate_precedence_rule(int(rule["id"]), status="expired", db_path=db_path)
                continue
            va = _normalize_value(conflict.value_a)
            vb = _normalize_value(conflict.value_b)
            wv = _normalize_value(rule["winner_value"])
            lv = _normalize_value(rule["loser_value"])
            if (
                conflict.span_a.doc_id == wid and conflict.span_b.doc_id == lid
                and va == wv and vb == lv
            ):
                candidate_blob = " ".join([
                    conflict.metric, claim_text or "",
                    conflict.span_a.quote or "", conflict.span_b.quote or "",
                ])
                tags = {
                    config.stem(t) for t in config.content_stems(candidate_blob)
                    if not t.isdigit()
                }
                rule_tags = {
                    config.stem(t) for t in (rule.get("metric_tags") or [])
                    if not str(t).isdigit()
                }
                if rule_tags:
                    shared = len(tags & rule_tags)
                    union = len(tags | rule_tags) or 1
                    if shared == 0 or shared / union < 0.35:
                        continue
                rule_years = {int(y) for y in (rule.get("years") or [])}
                if rule_years:
                    cyears = set(_years_in(" ".join([
                        claim_text, conflict.span_a.quote, conflict.span_b.quote, conflict.metric,
                    ])))
                    if not (rule_years & cyears):
                        continue
                conflict.resolved_by_review = True
                conflict.resolution_id = int(rule["resolution_id"])
                conflict.resolution_note = rule.get("statement") or (
                    f"Resolved by review #{rule['resolution_id']}"
                )
                applied.append(int(rule["resolution_id"]))
                break
            if (
                conflict.span_a.doc_id == lid and conflict.span_b.doc_id == wid
                and va == lv and vb == wv and not conflict.resolution_note
            ):
                conflict.resolution_note = (
                    f"Cited source {short_doc_title(conflict.span_a.doc_title)} is superseded by "
                    f"resolution #{rule['resolution_id']}: {rule.get('statement') or ''}"
                ).strip()
    return sorted(set(applied))


# =========================================================================== resolution detail / retest
def _span_dict(span: Any, db_path=None) -> dict:
    if hasattr(span, "model_dump"):
        data = span.model_dump()
    elif isinstance(span, dict):
        data = dict(span)
    else:
        data = {}
    doc = db.get_document(str(data.get("doc_id") or ""), db_path=db_path)
    page = db.get_page(str(data.get("doc_id") or ""), int(data.get("page_no") or 0), db_path=db_path) \
        if data.get("doc_id") and data.get("page_no") else None
    title = (doc.title if doc else data.get("doc_title")) or data.get("doc_id") or ""
    doc_date = (doc.doc_date if doc else data.get("doc_date")) or ""
    return {
        "span_id": data.get("span_id") or "",
        "role": data.get("role") or "",
        "doc_id": data.get("doc_id") or "",
        "doc_title": title,
        "doc_short": short_doc_title(title),
        "doc_date": doc_date,
        "as_of": extract_as_of(doc_date, title, page.text if page else ""),
        "sha256": (doc.sha256 if doc else "") or "",
        "version": (doc.version if doc else "") or "",
        "page_no": int(data.get("page_no") or 0),
        "chunk_id": data.get("chunk_id") or "",
        "quote": data.get("quote") or "",
        "char_start": int(data.get("char_start") or 0),
        "char_end": int(data.get("char_end") or 0),
        "verified": bool(data.get("verified")),
        "method": data.get("method") or "",
        "note": data.get("note") or "",
    }


def _build_retest_diff(resolution: dict, finding_row: dict, new_run, db_path=None) -> dict:
    from . import pipeline  # local import avoids a circular module import

    orig = finding_row.get("result") or {}
    orig_run_id = int(finding_row["run_id"])
    orig_claim_text = ""
    if finding_row.get("kind") == "claim":
        orig_claim = orig.get("claim") or {}
        orig_claim_text = orig_claim.get("text") or finding_row.get("claim_text") or ""
        original = {
            "kind": "claim",
            "run_id": orig_run_id,
            "claim_text": orig_claim_text,
            "status": orig.get("status") or finding_row.get("status") or "",
            "severity": orig.get("severity") or finding_row.get("severity") or "",
            "decision": orig.get("decision") or finding_row.get("decision") or "",
            "score": orig.get("score"),
            "rationale": orig.get("rationale") or "",
            "change_types": orig.get("change_types") or [],
            "evidence": [_span_dict(s, db_path) for s in (orig.get("evidence") or [])],
            "resolved_by_review": bool(orig.get("resolved_by_review")),
        }
        cr = pipeline._best_retest_claim(
            orig_claim_text, int(orig_claim.get("index") or 0), new_run.claims
        )
        if cr is not None:
            corrected = {
                "kind": "claim",
                "run_id": int(new_run.meta.id),
                "claim_text": cr.claim.text,
                "status": cr.status,
                "severity": cr.severity,
                "decision": cr.decision,
                "score": cr.score,
                "rationale": cr.rationale,
                "change_types": list(cr.change_types),
                "evidence": [_span_dict(s, db_path) for s in cr.evidence],
                "resolved_by_review": bool(cr.resolved_by_review),
                "resolution_ids": list(cr.resolution_ids),
            }
        else:
            corrected = {
                "kind": "claim",
                "run_id": int(new_run.meta.id),
                "claim_text": "",
                "status": "not_found",
                "severity": new_run.severity,
                "decision": new_run.decision,
                "score": None,
                "rationale": "No matching claim was found in the corrected answer.",
                "change_types": [],
                "evidence": [],
                "resolved_by_review": False,
                "resolution_ids": [],
            }
    else:
        orig_kind = orig.get("kind") or finding_row.get("status") or ""
        original = {
            "kind": orig_kind,
            "run_id": orig_run_id,
            "claim_text": orig.get("detail") or finding_row.get("summary") or "",
            "detail": orig.get("detail") or finding_row.get("summary") or "",
            "status": orig_kind,
            "severity": orig.get("severity") or finding_row.get("severity") or "",
            "decision": orig.get("decision") or finding_row.get("decision") or "",
            "score": None,
            "rationale": orig.get("detail") or "",
            "change_types": [],
            "evidence": [_span_dict(s, db_path) for s in (orig.get("evidence") or [])],
            "resolved_by_review": bool(orig.get("resolved_by_review")),
        }
        remaining = next((f for f in new_run.findings if f.kind == orig_kind), None)
        if remaining is not None:
            corrected = {
                "kind": orig_kind,
                "run_id": int(new_run.meta.id),
                "claim_text": remaining.detail,
                "detail": remaining.detail,
                "status": remaining.kind,
                "severity": remaining.severity,
                "decision": remaining.decision,
                "score": None,
                "rationale": remaining.detail,
                "change_types": [],
                "evidence": [_span_dict(s, db_path) for s in remaining.evidence],
                "resolved_by_review": bool(remaining.resolved_by_review),
                "resolution_ids": list(remaining.resolution_ids),
            }
        else:
            corrected = {
                "kind": orig_kind,
                "run_id": int(new_run.meta.id),
                "claim_text": f"No remaining '{orig_kind}' finding in retest run #{new_run.meta.id}.",
                "detail": f"No remaining '{orig_kind}' finding in retest run #{new_run.meta.id}.",
                "status": "resolved",
                "severity": new_run.severity,
                "decision": new_run.decision,
                "score": None,
                "rationale": "The corrected answer no longer produces this answer-level finding.",
                "change_types": [],
                "evidence": [],
                "resolved_by_review": False,
                "resolution_ids": [],
            }
    return {
        "resolution_id": int(resolution["id"]),
        "retest_of": orig_run_id,
        "new_run_id": int(new_run.meta.id),
        "corrected_answer": new_run.meta.answer,
        "new_run_question": new_run.meta.question,
        "new_run_decision": new_run.decision,
        "new_run_severity": new_run.severity,
        "original": original,
        "corrected": corrected,
    }


def retest_resolution(
    resolution_id: int, corrected_answer: str = "", *, provider=None, db_path=None,
) -> dict | None:
    """Create a new verification run linked to the original finding and build the diff."""
    from . import pipeline  # local import avoids a circular module import
    from .llm import get_provider

    resolution = db.get_resolution(resolution_id, db_path=db_path)
    if resolution is None:
        return None
    answer = (corrected_answer or "").strip() or (resolution.get("seeded_answer") or "").strip()
    if not answer:
        raise ValueError(
            "Paste or seed a corrected answer from accepted evidence before retesting."
        )
    links = db.get_resolution_links(resolution_id=resolution_id, db_path=db_path)
    primary_links = [
        l for l in links if l.get("relation") in ("settled", "accepted_unresolved")
    ] or links
    if not primary_links:
        raise ValueError("This resolution has no linked finding to retest.")
    rows = []
    for link in primary_links:
        row = db.get_finding(int(link["finding_id"]), db_path=db_path)
        if row is not None:
            rows.append(row)
    if not rows:
        raise ValueError("The linked findings for this resolution no longer exist.")
    rows.sort(key=lambda r: (0 if r.get("kind") == "claim" else 1, int(r["id"])))
    orig_row = rows[0]
    new_run = pipeline.retest(
        int(orig_row["run_id"]), answer, provider=provider or get_provider(), db_path=db_path
    )
    diff = _build_retest_diff(resolution, orig_row, new_run, db_path=db_path)
    updated = db.update_resolution_retest(
        resolution_id, retest_answer=answer, retest_run_id=int(new_run.meta.id),
        retest_diff=diff, db_path=db_path,
    )
    new_rows = db.get_run_findings(int(new_run.meta.id), db_path=db_path)
    corrected_text = (diff.get("corrected") or {}).get("claim_text") or ""
    match = next(
        (r for r in new_rows if r.get("kind") == "claim" and r.get("claim_text") == corrected_text),
        None,
    )
    if match is not None:
        db.add_resolution_link(
            resolution_id, int(match["id"]), int(new_run.meta.id), "retest",
            note=f"Retest run #{new_run.meta.id} linked to resolution #{resolution_id}.",
            db_path=db_path,
        )
    return updated


def get_resolution_detail(resolution_id: int, db_path=None) -> dict | None:
    res = db.get_resolution(resolution_id, db_path=db_path)
    if res is None:
        return None
    links = db.get_resolution_links(resolution_id=resolution_id, db_path=db_path)
    rules = db.list_precedence_rules(resolution_id=resolution_id, db_path=db_path)
    questions = _questions_for_runs(
        sorted({int(l["run_id"]) for l in links}), db_path=db_path
    )
    affected: list[dict] = []
    for link in links:
        if link.get("relation") not in ("settled", "accepted_unresolved"):
            continue
        row = db.get_finding(int(link["finding_id"]), db_path=db_path)
        if row is None:
            continue
        brief = _finding_brief(row, questions)
        brief["link_relation"] = link.get("relation")
        affected.append(brief)
    res["links"] = links
    res["rules"] = rules
    res["affected_findings"] = affected
    res["recurrence_links"] = [l for l in links if l.get("relation") == "resolved_by_review"]
    res["retest_links"] = [l for l in links if l.get("relation") == "retest"]
    res["treatment_label"] = TREATMENT_LABELS.get(res.get("treatment") or "", res.get("treatment") or "")
    res["root_label"] = ROOT_CAUSE_LABELS.get(res.get("root_cause") or "", res.get("root_cause") or "")
    return res


# =========================================================================== product metrics
def product_metrics(
    db_path=None, *, all_rows: list[dict] | None = None,
    link_map: dict[int, dict] | None = None,
    resolutions: list[dict] | None = None,
    rules: list[dict] | None = None,
) -> dict:
    all_rows = all_rows if all_rows is not None else db.list_findings(db_path=db_path)
    link_map = link_map if link_map is not None else db.resolution_link_map(db_path=db_path)
    resolutions = resolutions if resolutions is not None else db.list_resolutions(db_path=db_path)
    rules = rules if rules is not None else db.list_precedence_rules(db_path=db_path)
    links = db.get_resolution_links(db_path=db_path)
    overrides = db.list_overrides(db_path=db_path)

    findings_by_id = {int(r["id"]): r for r in all_rows}
    held_blocked = [
        r for r in all_rows if r.get("decision") in ("hold_for_review", "block_and_escalate")
    ]
    open_held = [r for r in held_blocked if int(r["id"]) not in link_map]
    resolved_held = [r for r in held_blocked if int(r["id"]) in link_map]

    # time to resolution (hours between the earliest affected finding and the decision)
    hours_samples: list[float] = []
    for res in resolutions:
        created = _parse_dt(res.get("created_at"))
        if created is None:
            continue
        finding_times = []
        for fid in res.get("finding_ids") or []:
            row = findings_by_id.get(int(fid))
            if row is None:
                continue
            dt = _parse_dt(row.get("created_at"))
            if dt is not None:
                finding_times.append(dt)
        if finding_times:
            delta = (created - min(finding_times)).total_seconds() / 3600.0
            hours_samples.append(max(0.0, delta))
    avg_hours = round(sum(hours_samples) / len(hours_samples), 3) if hours_samples else 0.0

    # override rate: findings carrying at least one override / all findings on record
    overridden_ids = {int(o["finding_id"]) for o in overrides}
    total_findings = len(all_rows)
    override_rate = (len(overridden_ids) / total_findings) if total_findings else 0.0

    # conflict recurrence: future findings resolved by review memory
    recurrence_links = [l for l in links if l.get("relation") == "resolved_by_review"]
    recurrence_count = len({int(l["finding_id"]) for l in recurrence_links})
    recurrence_runs = len({int(l["run_id"]) for l in recurrence_links})

    # retest pass rate across every finding carrying a retest outcome
    retest_passed = 0
    retest_failed = 0
    for row in all_rows:
        rem = (row.get("result") or {}).get("remediation") or {}
        if rem.get("retest_run_id") is None:
            continue
        if rem.get("status") == "retest_passed":
            retest_passed += 1
        elif rem.get("status") == "retest_failed":
            retest_failed += 1
    retest_total = retest_passed + retest_failed
    retest_pass_rate = (retest_passed / retest_total) if retest_total else 0.0
    resolution_retests = len([r for r in resolutions if r.get("retest_run_id") is not None])

    return {
        "findings_total": total_findings,
        "held_blocked_findings": len(held_blocked),
        "open_held_blocked_findings": len(open_held),
        "resolved_held_blocked_findings": len(resolved_held),
        "resolutions_count": len(resolutions),
        "resolved_count": len([r for r in resolutions if r.get("status") == "resolved"]),
        "unresolved_count": len([r for r in resolutions if r.get("status") == "unresolved"]),
        "time_to_resolution_hours": avg_hours,
        "time_to_resolution_samples": len(hours_samples),
        "overrides_total": len(overrides),
        "overridden_findings": len(overridden_ids),
        "override_rate": override_rate,
        "conflict_recurrence_count": recurrence_count,
        "conflict_recurrence_runs": recurrence_runs,
        "conflict_recurrence_links": len(recurrence_links),
        "retest_passed": retest_passed,
        "retest_failed": retest_failed,
        "retest_total": retest_total,
        "retest_pass_rate": retest_pass_rate,
        "resolution_retests": resolution_retests,
        "active_precedence_rules": len([r for r in rules if r.get("status") == "active"]),
        "precedence_rules_total": len(rules),
    }
