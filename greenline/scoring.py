"""Scoring, severity, release decision and remediation for one claim."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .config import (
    load_rules,
    max_severity,
    due_date_for,
)
from .schemas import (
    CHANGE_TYPES,
    ClaimStatus,
    Conflict,
    Decision,
    DetFinding,
    Difference,
    DimensionScore,
    EvidenceSpan,
    FailureStage,
    Remediation,
    ScoreBreakdown,
    SemanticVerdict,
    Severity,
)
from .signals import (
    attribution_info,
    certainty_level,
    condition_cues,
    extract_quantities,
    negation_info,
    scope_info,
    status_stage,
)

DIMENSION_ORDER = ["evidence_support", "numbers", "certainty_status", "scope_exceptions", "attribution", "citation"]
CHANGE_PRIORITY = [
    "Status", "Exception or negation", "Number or unit", "Certainty", "Scope", "Time",
    "Omission", "Attribution", "Citation mismatch",
]


@dataclass
class Outcome:
    status: ClaimStatus
    change_types: list[str] = field(default_factory=list)
    severity: Severity = "S0"
    decision: Decision = "release"
    score: Optional[float] = None
    breakdown: Optional[ScoreBreakdown] = None
    differences: list[Difference] = field(default_factory=list)
    rationale: str = ""
    remediation: Optional[Remediation] = None
    failure_stage: Optional[FailureStage] = None


def _dim_note(findings: list[DetFinding]) -> str:
    return " ".join(f.detail for f in findings).strip()


def remediation_for(stage: FailureStage, severity: str, change_types: list[str], decision: str, rules: dict,
                    conflict: bool = False) -> Remediation:
    """Build the remediation record for a claim or answer-level finding."""
    ch = rules["channel"]
    if decision == "release":
        return Remediation(
            failure_stage=stage, suggested_fix="No action required; claim released and logged.",
            owner="—", due_date="", status="not_required",
        )
    fix = ch["suggested_fix"][stage]
    if conflict and stage == "source_conflict":
        fix = ch["suggested_fix"]["source_conflict"]
    elif change_types and not conflict:
        ordered = sorted([ct for ct in change_types if ct in CHANGE_PRIORITY], key=CHANGE_PRIORITY.index)
        if ordered and ordered[0] in ch["fix_by_change_type"] and not (
            stage == "generation" and ordered[0] == "Citation mismatch"
        ):
            fix = ch["fix_by_change_type"][ordered[0]]
            if stage == "retrieval" and ordered[0] == "Citation mismatch":
                fix = ch["suggested_fix"]["retrieval"]
    return Remediation(
        failure_stage=stage, suggested_fix=fix, owner=ch["owners"][stage],
        due_date=due_date_for(severity, rules), status="open",
    )


def _unverifiable(reason: str, stage: FailureStage, claim_text: str, primary_text: str, rules: dict,
                  semantic: SemanticVerdict | None = None) -> Outcome:
    dims_cfg = rules["scoring"]["dimensions"]
    dimensions = [
        DimensionScore(dimension=d, label=dims_cfg[d]["label"], weight=dims_cfg[d]["weight"],
                       rating=None, weighted=None, note="not scored: claim is unverifiable")
        for d in DIMENSION_ORDER
    ]
    breakdown = ScoreBreakdown(dimensions=dimensions, applicable_weight=0, score=None, hard_fail=False,
                               hard_fail_reasons=[])
    severity = rules["severity"]["by_status"]["unverifiable"]
    decision = rules["decisions"][severity]
    remediation = remediation_for(stage, severity, [], decision, rules)
    return Outcome(
        status="unverifiable", change_types=[], severity=severity, decision=decision, score=None,
        breakdown=breakdown,
        differences=[Difference(change_type=None, claimed=claim_text, source_says=primary_text or "—",
                                note=reason, severity=severity)],
        rationale=reason, remediation=remediation, failure_stage=stage,
    )


def evaluate_claim(
    *,
    claim_text: str,
    semantic: SemanticVerdict | None,
    det_findings: list[DetFinding],
    conflicts: list[Conflict],
    cited_ok: bool,
    primary_sentence: str,
    window_quote: str,
    rules: dict | None = None,
    semantic_error: str = "",
    semantic_verified: bool = True,
    unverifiable: tuple[FailureStage, str] | None = None,
) -> Outcome:
    rules = rules or load_rules()
    dims_cfg = rules["scoring"]["dimensions"]
    scope_label = " ".join(f.detail for f in det_findings)
    primary_text = primary_sentence or window_quote or ""

    # ---- paths that must never release silently
    if semantic_error or semantic is None:
        reason = f"Checker error: semantic comparison failed ({semantic_error or 'no verdict returned'}). Held for review."
        return _unverifiable(reason, "checking", claim_text, primary_text, rules)
    if unverifiable is not None:
        stage, reason = unverifiable
        return _unverifiable(reason, stage, claim_text, primary_text, rules, semantic)
    if not semantic_verified:
        reason = "Semantic checker quoted evidence that does not exist in the cited source; claim held for review."
        return _unverifiable(reason, "checking", claim_text, primary_text, rules, semantic)

    # ---- merge change types
    det_cts = [f.change_type for f in det_findings if f.change_type]
    all_cts = list(dict.fromkeys(det_cts + list(semantic.change_types)))
    ordered_cts = [ct for ct in CHANGE_TYPES if ct in all_cts]

    hard_codes = set(rules["scoring"].get("hard_fail", {}).get("codes", []))
    hard_det = [f for f in det_findings if f.hard_fail or f.code in hard_codes]
    rel = semantic.relation

    # ---- ratings per dimension
    ratings: dict[str, Optional[float]] = {d: None for d in DIMENSION_ORDER}
    notes: dict[str, str] = {d: "" for d in DIMENSION_ORDER}

    # 1. evidence_support
    ev = {"supports": 1.0, "partially_supports": 0.5, "contradicts": 0.0, "insufficient_evidence": 0.0}[rel]
    if hard_det:
        ev = 0.0
    ratings["evidence_support"] = ev
    notes["evidence_support"] = semantic.difference_summary or (
        "Cited evidence supports the core assertion." if rel == "supports" else "Cited evidence does not fully support the claim."
    )

    # 2. numbers
    num_findings = [f for f in det_findings if f.dimension == "numbers"]
    if num_findings:
        ratings["numbers"] = min(f.rating if f.rating is not None else 0.0 for f in num_findings)
        notes["numbers"] = _dim_note(num_findings)
    elif extract_quantities(claim_text):
        ratings["numbers"] = 1.0
        notes["numbers"] = "All claimed figures, units and periods match the source span."

    # 3. certainty_status
    cs_findings = [f for f in det_findings if f.dimension == "certainty_status"]
    if cs_findings:
        ratings["certainty_status"] = min(f.rating if f.rating is not None else 0.0 for f in cs_findings)
        notes["certainty_status"] = _dim_note(cs_findings)
    elif (
        certainty_level(claim_text, rules)[0] is not None
        or certainty_level(primary_sentence, rules)[0] is not None
        or status_stage(claim_text, rules)[0] is not None
        or status_stage(primary_sentence, rules)[0] is not None
    ):
        ratings["certainty_status"] = 1.0
        notes["certainty_status"] = "Modality and status wording match the source."

    # 4. scope_exceptions
    se_findings = [f for f in det_findings if f.dimension == "scope_exceptions"]
    if se_findings:
        ratings["scope_exceptions"] = min(f.rating if f.rating is not None else 0.0 for f in se_findings)
        notes["scope_exceptions"] = _dim_note(se_findings)
    else:
        has_scope = bool(scope_info(claim_text, rules) or scope_info(primary_sentence, rules))
        ni_src = negation_info(primary_sentence, rules)
        ni_cl = negation_info(claim_text, rules)
        has_exc = bool(ni_src["has_negation"] or ni_src["has_exception"] or ni_cl["has_negation"]
                       or condition_cues(primary_sentence, rules))
        if has_scope or has_exc:
            ratings["scope_exceptions"] = 1.0
            notes["scope_exceptions"] = "Scope, exceptions and conditions are preserved."

    # 5. attribution
    at_findings = [f for f in det_findings if f.dimension == "attribution"]
    if at_findings:
        ratings["attribution"] = min(f.rating if f.rating is not None else 0.0 for f in at_findings)
        notes["attribution"] = _dim_note(at_findings)
    else:
        sa = attribution_info(primary_sentence, rules)
        ca = attribution_info(claim_text, rules)
        if sa["cues"] or ca["cues"] or ca["overclaims"]:
            ratings["attribution"] = 1.0
            notes["attribution"] = "Attribution and hedging are preserved."

    # 6. citation
    cit_findings = [f for f in det_findings if f.dimension == "citation"]
    if cit_findings or not cited_ok:
        ratings["citation"] = 0.0
        notes["citation"] = _dim_note(cit_findings) or "Citation does not point to the supporting passage."
    else:
        ratings["citation"] = 1.0
        notes["citation"] = "Citation points to the aligned source passage."

    # ---- status
    if rel == "contradicts" or hard_det:
        status: ClaimStatus = "contradicted"
    elif rel == "insufficient_evidence":
        status = "unsupported"
    elif rel == "partially_supports" or ordered_cts:
        status = "altered"
    else:
        status = "supported"

    # ---- breakdown & score
    dims: list[DimensionScore] = []
    applicable_weight = 0.0
    weighted_sum = 0.0
    for d in DIMENSION_ORDER:
        w = int(dims_cfg[d]["weight"])
        r = ratings[d]
        weighted = None
        if r is not None:
            weighted = round(w * r, 3)
            applicable_weight += w
            weighted_sum += w * r
        dims.append(DimensionScore(dimension=d, label=dims_cfg[d]["label"], weight=w, rating=r,
                                   weighted=weighted, note=notes[d]))
    score = round(100.0 * weighted_sum / applicable_weight, 1) if applicable_weight > 0 else None
    score_floor = float(rules["scoring"]["score_fail_below"])
    score_failed = score is not None and score < score_floor

    hard_reasons: list[str] = []
    hard_statuses = set(rules["scoring"].get("hard_fail", {}).get("statuses", ["contradicted"]))
    if status in hard_statuses:
        hard_reasons.append("Contradiction: the claim conflicts with its cited source.")
    for f in hard_det:
        hard_reasons.append(f"{f.code}: {f.detail}")
    hard_fail = bool(hard_reasons)
    breakdown = ScoreBreakdown(
        dimensions=dims, applicable_weight=applicable_weight, score=score, hard_fail=hard_fail,
        hard_fail_reasons=hard_reasons,
    )

    # ---- severity (kept separate from the score)
    sev_rules = rules["severity"]
    candidates: list[str] = [sev_rules["by_status"][status], semantic.severity_hint]
    covered_cts = set(semantic.change_types)
    for f in det_findings:
        candidates.append(f.severity or sev_rules["by_change_type"].get(f.change_type, "S2"))
        if f.change_type:
            covered_cts.add(f.change_type)
    for ct in ordered_cts:
        if ct not in covered_cts:
            candidates.append(sev_rules["by_change_type"][ct])
    if conflicts:
        candidates.append("S2")
    severity = max_severity(*candidates)
    if hard_fail:
        severity = max_severity(severity, sev_rules["by_code"]["hard_fail_minimum"])
    if score_failed:
        severity = max_severity(severity, "S2")

    decision: Decision = rules["decisions"][severity]  # type: ignore[assignment]
    if hard_fail:
        decision = rules["decisions"]["hard_fail_decision"]  # type: ignore[assignment]
        severity = max_severity(severity, "S3")
    if conflicts and decision in ("release", "release_with_warning"):
        decision = rules["decisions"]["S2"]
        severity = max_severity(severity, "S2")

    # ---- failure stage
    codes = {f.code for f in det_findings}
    if status == "contradicted":
        stage: FailureStage = "generation"
    elif "citation_missing" in codes or "citation_unknown_marker" in codes:
        stage = "generation"
    elif "citation_mismatch" in codes or "citation_invalid" in codes:
        stage = "retrieval"
    elif status == "unsupported":
        stage = "generation"
    elif conflicts and status in ("supported", "altered") and not hard_fail and not det_cts:
        stage = "source_conflict"
    elif conflicts and status == "supported":
        stage = "source_conflict"
    else:
        stage = "generation"
    if conflicts and status == "supported":
        stage = "source_conflict"
    if conflicts and status in ("supported", "altered") and not det_cts and not hard_fail:
        stage = "source_conflict"

    remediation = remediation_for(stage, severity, ordered_cts, decision, rules,
                                  conflict=bool(conflicts and stage == "source_conflict"))

    # ---- differences for the side-by-side screen
    differences: list[Difference] = []
    for f in det_findings:
        differences.append(Difference(
            change_type=f.change_type, claimed=f.claimed_value or claim_text,
            source_says=f.source_value or primary_text, note=f.detail, severity=f.severity,
        ))
    if not det_findings and rel != "supports":
        differences.append(Difference(
            change_type=(semantic.change_types[0] if semantic.change_types else None),
            claimed=claim_text, source_says=primary_text, note=semantic.difference_summary,
            severity=semantic.severity_hint,
        ))
    if conflicts:
        for c in conflicts:
            differences.append(Difference(
                change_type=None, claimed=f"{c.value_a} ({c.span_a.doc_title}, p.{c.span_a.page_no})",
                source_says=f"{c.value_b} ({c.span_b.doc_title}, p.{c.span_b.page_no})",
                note=c.detail, severity="S2",
            ))

    # ---- human-readable rationale
    parts: list[str] = []
    if semantic.difference_summary:
        parts.append(semantic.difference_summary.strip())
    for f in det_findings:
        if f.detail and f.detail not in " ".join(parts):
            parts.append(f.detail)
    if conflicts:
        parts.append("Source conflict: " + "; ".join(c.detail for c in conflicts))
    if score_failed:
        parts.append(f"Score {score} is below the release floor {score_floor:g}.")
    if hard_fail:
        parts.append("Hard fail: " + "; ".join(hard_reasons))
    rationale = " ".join(parts) or "Supported by the exact cited source span; no material change detected."
    if len(rationale) > 600:
        rationale = rationale[:597].rstrip() + "…"

    return Outcome(
        status=status, change_types=ordered_cts, severity=severity, decision=decision, score=score,
        breakdown=breakdown, differences=differences, rationale=rationale, remediation=remediation,
        failure_stage=stage,
    )
