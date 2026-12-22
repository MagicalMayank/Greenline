"""Deterministic checks for numbers, units, dates, modality, status, negation,
exceptions, scope, attribution, time and qualifiers. Each check emits a
DetFinding with a dimension rating (0, 0.5, 1), change type and severity hint."""
from __future__ import annotations

import re
from typing import Optional

from .config import load_rules, normalize_text, split_sentences
from .schemas import DetFinding
from .signals import (
    Quantity,
    attribution_info,
    certainty_compare,
    certainty_level,
    condition_cues,
    extract_quantities,
    negation_info,
    qualifier_cues,
    scope_info,
    status_stage,
    time_info,
)


def _f(
    check: str, code: str, change_type: Optional[str], dimension: str, rating: Optional[float],
    hard_fail: bool, severity: Optional[str], detail: str, claimed: str = "", source_value: str = "",
    quote: str = "",
) -> DetFinding:
    return DetFinding(
        check=check, code=code, change_type=change_type, dimension=dimension, rating=rating,
        hard_fail=hard_fail, severity=severity, detail=detail, claimed_value=claimed,
        source_value=source_value, evidence_quote=quote,
    )


# --------------------------------------------------------------------------- numbers / units / dates
def check_numbers(claim: str, window_quote: str) -> list[DetFinding]:
    cq = extract_quantities(claim)
    if not cq:
        return []
    wq = extract_quantities(window_quote)
    wkeys = {q.key() for q in wq}
    out: list[DetFinding] = []
    for q in cq:
        if q.key() in wkeys:
            continue
        same_kind = [
            s for s in wq
            if s.kind == q.kind and (q.kind not in ("money", "count") or s.unit == q.unit)
        ]
        if same_kind:
            out.append(_f(
                "number", "number_mismatch", "Number or unit", "numbers", 0.0, True, "S3",
                f"Claim states '{q.raw}' but the source span states "
                + ", ".join(f"'{s.raw}'" for s in same_kind) + ".",
                claimed=q.raw, source_value=", ".join(s.raw for s in same_kind), quote=window_quote,
            ))
        else:
            severe = q.kind in ("money", "percent")
            out.append(_f(
                "number", "number_unsupported", "Number or unit", "numbers", 0.0, False,
                "S3" if severe else "S2",
                f"Claim states '{q.raw}', which does not appear in the aligned source span.",
                claimed=q.raw, source_value="(not stated)", quote=window_quote,
            ))
    return out


# --------------------------------------------------------------------------- status ladder
def check_status(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    c_stage, c_rank, c_txt = status_stage(claim, rules)
    s_stage, s_rank, s_txt = status_stage(primary_sentence, rules)
    c_lvl, c_lbl, c_ct = certainty_level(claim, rules)
    s_lvl, s_lbl, s_ct = certainty_level(primary_sentence, rules)
    if c_rank > s_rank and c_rank >= 3 and s_rank in (1, 2):
        return [_f(
            "status", "status_upgrade", "Status", "certainty_status", 0.0, True, "S3",
            f"Claim presents the action as '{c_txt}' ({c_stage}) where the source says '{s_txt}' ({s_stage}).",
            claimed=c_stage, source_value=s_stage, quote=primary_sentence,
        )]
    if c_rank and s_rank and c_rank != s_rank:
        if c_rank > s_rank:
            detail = f"Claim moves the status up from '{s_txt}' ({s_stage}) to '{c_txt}' ({c_stage})."
            sev = "S2"
        else:
            detail = f"Claim moves the status down from '{s_txt}' ({s_stage}) to '{c_txt}' ({c_stage})."
            sev = "S2"
        return [_f(
            "status", "status_changed", "Status", "certainty_status", 0.5, False, sev, detail,
            claimed=c_stage, source_value=s_stage, quote=primary_sentence,
        )]
    # certainty levels can show completed vs future even when stage patterns did not fire
    if c_lvl == 3 and s_lvl is not None and s_lvl <= 2:
        return [_f(
            "status", "status_upgrade", "Status", "certainty_status", 0.0, True, "S3",
            f"Claim presents a completed action ('{c_ct}') where the source expects it in future or as intent ('{s_ct}').",
            claimed="completed", source_value=s_lbl, quote=primary_sentence,
        )]
    if s_lvl == 3 and c_lvl is not None and c_lvl <= 2 and s_stage:
        return [_f(
            "status", "status_changed", "Status", "certainty_status", 0.5, False, "S2",
            f"Source describes a completed action ('{s_ct}') but the claim states it as '{c_ct}' ({c_lbl}).",
            claimed=c_lbl, source_value="completed", quote=primary_sentence,
        )]
    return []


# --------------------------------------------------------------------------- certainty
def check_certainty(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    (c_lvl, c_lbl, c_ct), (s_lvl, s_lbl, s_ct) = certainty_compare(claim, primary_sentence, rules)
    # Voluntary guidance restated as mandatory rules is a reversal of modality,
    # not a small wording difference.
    if re.search(r"\bvoluntary\b", primary_sentence, re.IGNORECASE) and re.search(
        r"\b(?:mandatory|binding|compulsory|required?)\b", claim, re.IGNORECASE
    ):
        return [_f(
            "certainty", "certainty_reversed", "Certainty", "certainty_status", 0.0, True, "S3",
            "Source describes the guidance as voluntary, but the claim presents it as mandatory or binding.",
            claimed="mandatory or binding", source_value="voluntary", quote=primary_sentence,
        )]
    if s_lvl is None:
        if c_lvl == 0:
            return [_f(
                "certainty", "certainty_weakened", "Certainty", "certainty_status", 0.5, False, "S1",
                f"Source states the matter categorically, but the claim hedges it as '{c_ct}' ({c_lbl}).",
                claimed=f"{c_ct} ({c_lbl})", source_value="categorical statement", quote=primary_sentence,
            )]
        return []
    if c_lvl is None:
        if s_lvl <= 2:
            return [_f(
                "certainty", "certainty_strengthened", "Certainty", "certainty_status", 0.0, False, "S2",
                f"Source is hedged, intended or future ('{s_ct}', {s_lbl}) but the claim states it without qualification.",
                claimed="unqualified assertion", source_value=f"{s_ct} ({s_lbl})", quote=primary_sentence,
            )]
        return []
    if c_lvl > s_lvl:
        return [_f(
            "certainty", "certainty_strengthened", "Certainty", "certainty_status", 0.0, False, "S2",
            f"Claim strengthens certainty: source says '{s_ct}' ({s_lbl}) but the claim says '{c_ct}' ({c_lbl}).",
            claimed=f"{c_ct} ({c_lbl})", source_value=f"{s_ct} ({s_lbl})", quote=primary_sentence,
        )]
    if c_lvl < s_lvl:
        return [_f(
            "certainty", "certainty_weakened", "Certainty", "certainty_status", 0.5, False, "S1",
            f"Claim weakens certainty: source says '{s_ct}' ({s_lbl}) but the claim says '{c_ct}' ({c_lbl}).",
            claimed=f"{c_ct} ({c_lbl})", source_value=f"{s_ct} ({s_lbl})", quote=primary_sentence,
        )]
    return []


# --------------------------------------------------------------------------- exceptions / negation
_MONEY_TOKEN = r"(?:US\$|USD|EUR|GBP|\$|€|£)\s?\d[\d,]*(?:\.\d+)?\s*(?:billion|bn|million|mn|thousand)?"


def _first_money(raw: str) -> Optional[Quantity]:
    for q in extract_quantities(raw):
        if q.kind == "money":
            return q
    return None


def _role_money(text: str, role: str) -> list[Quantity]:
    """Quantities explicitly attached to an allocation-status role close after
    the amount, e.g. 'EUR 0 million remained committed but undisbursed'."""
    out: list[Quantity] = []
    for q in extract_quantities(text):
        if q.kind != "money":
            continue
        tail = text[q.end:q.end + 70]
        if role == "undisbursed":
            if re.match(
                r"\s*(?:(?:had|has|have|was|were|remained?|remains?|is|are)\s+)*"
                r"(?:committed\s+but\s+)?undisbursed\b",
                tail, re.IGNORECASE,
            ) or re.match(
                r"\s*(?:remained?|remains?|had|has|have|was|were|is|are)\s+committed\b",
                tail, re.IGNORECASE,
            ):
                out.append(q)
    return out


def check_role_numbers(claim: str, window_quote: str) -> list[DetFinding]:
    """Catch an amount moved onto the wrong status label when the same amount
    appears elsewhere in the sentence, e.g. 'EUR 310 million had been disbursed
    ... EUR 0 million remained committed but undisbursed' rewritten as
    'EUR 310 million remained committed but undisbursed'."""
    out: list[DetFinding] = []
    cq = _role_money(claim, "undisbursed")
    wq = _role_money(window_quote, "undisbursed")
    if cq and wq and not ({q.key() for q in cq} & {q.key() for q in wq}):
        out.append(_f(
            "number", "number_mismatch", "Number or unit", "numbers", 0.0, True, "S3",
            f"Claim states '{cq[0].raw}' remained committed but undisbursed, but the source states "
            + ", ".join(f"'{q.raw}'" for q in wq) + " in that role.",
            claimed=cq[0].raw, source_value=", ".join(q.raw for q in wq), quote=window_quote,
        ))
    return out


def check_full_disbursement(claim: str, window_quote: str) -> list[DetFinding]:
    """Committed versus disbursed: a claim that presents the full committed
    amount as disbursed conflicts with a source showing a smaller disbursed
    amount against the committed total."""
    if not (
        re.search(r"\b(?:full|entire|whole)\b", claim, re.IGNORECASE)
        and re.search(r"\bdisbursed\b", claim, re.IGNORECASE)
    ):
        return []
    committed: list[Quantity] = []
    disbursed: list[Quantity] = []
    for m in re.finditer(r"\bcommitted\b[^.;]{0,90}?(" + _MONEY_TOKEN + r")", window_quote, re.IGNORECASE):
        q = _first_money(m.group(1))
        if q is not None:
            committed.append(q)
    for m in re.finditer(
        r"(" + _MONEY_TOKEN + r")\s*(?:(?:has|have|had|was|were|is|are)\s+)?(?:been\s+)?disbursed\b",
        window_quote, re.IGNORECASE,
    ):
        q = _first_money(m.group(1))
        if q is not None:
            disbursed.append(q)
    if not committed or not disbursed:
        return []
    total = max(committed, key=lambda q: q.value)
    paid = min(disbursed, key=lambda q: q.value)
    if paid.value >= total.value:
        return []
    detail = (
        f"Source shows {total.raw} committed, of which only {paid.raw} had been disbursed; "
        f"the claim presents the full committed amount as disbursed."
    )
    return [
        _f(
            "status", "status_upgrade", "Status", "certainty_status", 0.0, True, "S3", detail,
            claimed="full committed amount disbursed",
            source_value=f"{total.raw} committed; {paid.raw} disbursed", quote=window_quote,
        ),
        _f(
            "number", "number_mismatch", "Number or unit", "numbers", 0.0, True, "S3", detail,
            claimed=total.raw, source_value=paid.raw, quote=window_quote,
        ),
    ]


def check_negation(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    cn = negation_info(claim, rules)
    sn = negation_info(primary_sentence, rules)
    ca = attribution_info(claim, rules)
    sa = attribution_info(primary_sentence, rules)
    out: list[DetFinding] = []
    if sn["has_exception"] and cn["positives"] and not cn["has_negation"]:
        out.append(_f(
            "negation", "exception_reversed", "Exception or negation", "scope_exceptions", 0.0, True, "S3",
            "Source excludes or negates (" + ", ".join(sn["exceptions"]) + ") but the claim asserts the positive ("
            + ", ".join(cn["positives"]) + ").",
            claimed=", ".join(cn["positives"]), source_value=", ".join(sn["exceptions"]), quote=primary_sentence,
        ))
    elif sn["has_negation"] and not cn["has_negation"] and (cn["positives"] or ca["overclaims"]):
        claimed_positive = cn["positives"] or ca["overclaims"]
        out.append(_f(
            "negation", "negation_reversed", "Exception or negation", "scope_exceptions", 0.0, True, "S3",
            "Source negates the statement (" + ", ".join(sn["negations"]) + ") but the claim asserts the positive ("
            + ", ".join(claimed_positive) + ").",
            claimed=", ".join(claimed_positive), source_value=", ".join(sn["negations"]), quote=primary_sentence,
        ))
    elif sn["has_negation"] and not cn["has_negation"]:
        out.append(_f(
            "negation", "negation_omitted", "Exception or negation", "scope_exceptions", 0.5, False, "S2",
            "Source negates or excludes something (" + ", ".join(sn["negations"]) + ") but the claim does not mention the negation.",
            claimed="(omitted)", source_value=", ".join(sn["negations"]), quote=primary_sentence,
        ))
    elif cn["has_negation"] and not cn["has_exception"] and not sn["has_negation"] and not sn["has_exception"]:
        out.append(_f(
            "negation", "negation_reversed", "Exception or negation", "scope_exceptions", 0.0, True, "S3",
            "Claim negates a statement that the source presents positively ("
            + ", ".join(cn["negations"]) + ").",
            claimed=", ".join(cn["negations"]), source_value="positive statement", quote=primary_sentence,
        ))
    elif cn["has_exception"] and not sn["has_exception"] and not sn["has_negation"] and not cn["positives"]:
        out.append(_f(
            "negation", "exception_added", "Exception or negation", "scope_exceptions", 0.5, False, "S2",
            "Claim adds an exclusion or negation not present in the source (" + ", ".join(cn["exceptions"]) + ").",
            claimed=", ".join(cn["exceptions"]), source_value="(none)", quote=primary_sentence,
        ))
    return out


# --------------------------------------------------------------------------- scope
def check_scope(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    cs = scope_info(claim, rules)
    ss = scope_info(primary_sentence, rules)
    missing = [t for t in ss if t not in cs]
    added = [t for t in cs if t not in ss]
    out: list[DetFinding] = []
    if missing:
        out.append(_f(
            "scope", "scope_omitted", "Scope", "scope_exceptions", 0.0, False, "S2",
            "Source limits the statement to " + ", ".join(missing) + "; the claim omits that limit.",
            claimed="scope omitted: " + ", ".join(missing), source_value=", ".join(ss),
            quote=primary_sentence,
        ))
    if added:
        out.append(_f(
            "scope", "scope_added", "Scope", "scope_exceptions", 0.0, False, "S2",
            "Claim adds scope terms not present in the source: " + ", ".join(added) + ".",
            claimed=", ".join(added), source_value=", ".join(ss) or "(none)", quote=primary_sentence,
        ))
    return out


# --------------------------------------------------------------------------- attribution
def check_assurance_reversal(claim: str, source_text: str, rules: dict | None = None) -> list[DetFinding]:
    """Catch an estimate asserted as verified/assured when the source passage
    explicitly negates assurance, even when the negation sits in a different
    sentence of the same passage. Example: source sentence 1 says 'Solfield
    estimates ...' and sentence 2 says 'These figures are preliminary and have
    not been assured'; claim says '... as verified by an independent assurance
    provider.' Reversing an explicit negation is a hard failure."""
    if not source_text:
        return []
    rules = rules or load_rules()
    ca = attribution_info(claim, rules)
    if not ca["overclaims"] or ca["guarded"]:
        return []
    if negation_info(claim, rules)["has_negation"]:
        return []
    sa = attribution_info(source_text, rules)
    if not sa["guarded"]:
        return []
    guarded_phrase = sa["guarded"][0]
    quote = next(
        (s for _a, _b, s in split_sentences(source_text) if guarded_phrase in s.lower()),
        guarded_phrase,
    )
    return [_f(
        "negation", "negation_reversed", "Exception or negation", "scope_exceptions", 0.0, True, "S3",
        f"Source states '{guarded_phrase}' but the claim asserts {', '.join(ca['overclaims'])} without the negation.",
        claimed=", ".join(ca["overclaims"]), source_value=guarded_phrase, quote=quote,
    )]


def check_attribution(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    ca = attribution_info(claim, rules)
    sa = attribution_info(primary_sentence, rules)
    out: list[DetFinding] = []
    if sa["cues"] and not ca["cues"]:
        verified = bool(ca["overclaims"])
        out.append(_f(
            "attribution",
            "attribution_verified_claim" if verified else "attribution_dropped",
            "Attribution", "attribution", 0.0, False, "S2" if verified else "S1",
            ("Claim presents an estimate or attributed statement as verified ("
             + ", ".join(ca["overclaims"]) + ") while the source uses "
             + ", ".join(sa["cues"][:3]) + ".")
            if verified else
            ("Source attributes or hedges the statement (" + ", ".join(sa["cues"][:3])
             + ") but the claim drops the attribution."),
            claimed=", ".join(ca["overclaims"]) or "(attribution dropped)",
            source_value=", ".join(sa["cues"][:4]), quote=primary_sentence,
        ))
    elif ca["overclaims"] and not sa["overclaims"]:
        out.append(_f(
            "attribution", "attribution_verified_claim", "Attribution", "attribution", 0.0, False, "S2",
            "Claim asserts " + ", ".join(ca["overclaims"]) + " but the source does not describe the statement as verified or assured.",
            claimed=", ".join(ca["overclaims"]), source_value=", ".join(sa["cues"][:3]) or "(unhedged)",
            quote=primary_sentence,
        ))
    else:
        salient = rules["lexicons"]["attribution"].get("salient_cues", [])
        missing = [c for c in sa["cues"] if c in salient and c not in ca["cues"]]
        if missing:
            out.append(_f(
                "attribution", "attribution_dropped", "Attribution", "attribution", 0.0, False, "S1",
                "Source qualifies the statement with " + ", ".join(missing) + ", which the claim drops.",
                claimed=", ".join(ca["cues"][:3]) or "(none)",
                source_value=", ".join(missing), quote=primary_sentence,
            ))
    return out


# --------------------------------------------------------------------------- time / as-of
def check_time(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    ct = time_info(claim, rules)
    st = time_info(primary_sentence, rules)
    if not st["years"] and not st["currents"]:
        return []
    out: list[DetFinding] = []
    if st["years"] and not ct["years"]:
        if ct["currents"] or st["asof"]:
            out.append(_f(
                "time", "time_presented_current", "Time", "numbers", 0.5, False, "S2",
                "Source gives the figure a period or as-of date (" + (", ".join(st["periods"]) or ", ".join(map(str, st["years"])))
                + ") but the claim drops it, presenting the figure as timeless or current"
                + (" ('" + ", ".join(ct["currents"]) + "')" if ct["currents"] else "") + ".",
                claimed=", ".join(ct["currents"]) or "(no period)", source_value=", ".join(st["periods"]),
                quote=primary_sentence,
            ))
    elif st["years"] and ct["years"] and not (set(st["years"]) & set(ct["years"])):
        out.append(_f(
            "time", "time_period_mismatch", "Time", "numbers", 0.0, False, "S2",
            f"Source refers to {st['years']} but the claim refers to {ct['years']}.",
            claimed=", ".join(str(y) for y in ct["years"]), source_value=", ".join(str(y) for y in st["years"]),
            quote=primary_sentence,
        ))
    return out


# --------------------------------------------------------------------------- qualifiers / conditions / omission
def check_omission(claim: str, primary_sentence: str, rules: dict | None = None) -> list[DetFinding]:
    rules = rules or load_rules()
    cnorm = normalize_text(claim).lower()
    out: list[DetFinding] = []
    src_q = qualifier_cues(primary_sentence, rules)
    missing_q = [q for q in src_q if q not in cnorm]
    if missing_q:
        out.append(_f(
            "omission", "qualifier_omitted", "Omission", "scope_exceptions", 0.5, False, "S2",
            "Source qualifies the statement (" + ", ".join(missing_q) + ") but the claim drops the qualifier.",
            claimed="(qualifier dropped)", source_value=", ".join(missing_q), quote=primary_sentence,
        ))
    src_c = condition_cues(primary_sentence, rules)
    missing_c = [c for c in src_c if c not in cnorm]
    if missing_c:
        out.append(_f(
            "omission", "condition_omitted", "Omission", "scope_exceptions", 0.5, False, "S2",
            "Source makes the statement conditional (" + ", ".join(missing_c) + ") but the claim drops the condition.",
            claimed="(condition dropped)", source_value=", ".join(missing_c), quote=primary_sentence,
        ))
    sn = negation_info(primary_sentence, rules)
    cn = negation_info(claim, rules)
    if sn["has_exception"] and not cn["has_exception"] and not cn["has_negation"] and not cn["positives"]:
        out.append(_f(
            "omission", "exception_omitted", "Omission", "scope_exceptions", 0.5, False, "S2",
            "Source contains an exclusion (" + ", ".join(sn["exceptions"]) + ") which the claim omits.",
            claimed="(exclusion omitted)", source_value=", ".join(sn["exceptions"]), quote=primary_sentence,
        ))
    return out


# --------------------------------------------------------------------------- citation findings
def citation_finding(code: str, detail: str) -> DetFinding:
    return _f(
        "citation", code, "Citation mismatch", "citation", 0.0, False, "S2", detail,
        claimed="citation", source_value="",
    )


# --------------------------------------------------------------------------- all checks
def run_checks(
    claim: str, primary_sentence: str, window_quote: str, rules: dict | None = None,
    source_text: str = "",
) -> list[DetFinding]:
    rules = rules or load_rules()
    findings: list[DetFinding] = []
    findings += check_numbers(claim, window_quote)
    findings += check_role_numbers(claim, window_quote)
    findings += check_full_disbursement(claim, window_quote)
    findings += check_status(claim, primary_sentence, rules)
    findings += check_certainty(claim, primary_sentence, rules)
    findings += check_negation(claim, primary_sentence, rules)
    # A negated assurance caveat may sit in another sentence of the same cited
    # passage, while the claim asserts the positive.
    if not any(f.code == "negation_reversed" for f in findings):
        findings += check_assurance_reversal(claim, source_text, rules)
    # Scope is compared against the aligned sentence window so a claim that
    # faithfully combines two adjacent sentences is not charged with adding a
    # qualifier that is present in the window.
    findings += check_scope(claim, window_quote, rules)
    findings += check_attribution(claim, primary_sentence, rules)
    findings += check_time(claim, primary_sentence, rules)
    findings += check_omission(claim, primary_sentence, rules)
    return findings
