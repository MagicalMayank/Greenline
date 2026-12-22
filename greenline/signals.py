"""Deterministic signal extraction: quantities, modality, status, negation,
exceptions, conditions, attribution, time and scope. Pure functions over text
and the rules lexicons; shared by deterministic checks and the mock provider."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .config import has_pattern, load_rules, matches, normalize_text, split_sentences

# --------------------------------------------------------------------------- quantities


@dataclass(frozen=True)
class Quantity:
    kind: str          # money, percent, count, date, year
    value: float       # money in base units, percent as number, counts, year as number
    unit: str          # currency code, canonical unit, or ""
    raw: str
    start: int
    end: int

    def key(self) -> tuple:
        if self.kind == "percent":
            return ("percent", round(self.value, 4))
        if self.kind == "money":
            return ("money", round(self.value, 2), self.unit)
        if self.kind == "count":
            return ("count", round(self.value, 4), self.unit)
        return (self.kind, round(self.value, 4), self.unit)

    def display(self) -> str:
        if self.kind == "money":
            v = self.value
            if v >= 1e9:
                return f"{self.unit} {v / 1e9:g} billion"
            if v >= 1e6:
                return f"{self.unit} {v / 1e6:g} million"
            return f"{self.unit} {v:,.0f}"
        if self.kind == "percent":
            return f"{self.value:g}%"
        if self.kind == "year":
            return f"{int(self.value)}"
        if self.kind == "date":
            return self.raw
        return f"{self.value:g} {self.unit}".strip()


_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_CUR_MAP = {
    "us$": "USD", "usd": "USD", "$": "USD", "dollar": "USD", "dollars": "USD",
    "eur": "EUR", "€": "EUR", "euro": "EUR", "euros": "EUR",
    "gbp": "GBP", "£": "GBP", "pound": "GBP", "pounds": "GBP",
}
_MAG = {"billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3}
_COUNT_UNITS = [
    (r"tonnes?\s+of\s+(?:avoided\s+)?co2e", "t"), (r"tco2e", "t"), (r"tonnes?", "t"),
    (r"megawatts?", "mw"), (r"gigawatts?", "gw"), (r"mw", "mw"), (r"gw", "gw"),
    (r"projects?", "projects"), (r"accounts?", "accounts"), (r"bonds?", "bonds"),
]

_MONEY_RE = re.compile(
    r"(?P<cur>US\$|USD|EUR|GBP|\$|€|£)\s?(?P<num>\d[\d,]*(?:\.\d+)?)\s?"
    r"(?P<mag>billion|bn|million|mn|thousand)?(?![a-z])",
    re.IGNORECASE,
)
_MONEY_RE2 = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<mag>billion|bn|million|mn|thousand)\s+"
    r"(?P<cur>euros?|dollars?|pounds?|EUR|USD|GBP)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(?P<num>\d+(?:\.\d+)?)\s?(?:%|percent\b|per cent\b)", re.IGNORECASE)
_DATE_RE = re.compile(
    r"(?:(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+)?(?P<month>january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s+(?P<year>(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?\b")
_COUNT_RE = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>" + "|".join(u for u, _ in _COUNT_UNITS) + r")\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(?P<year>(?:19|20)\d{2})\b")
_FY_RE = re.compile(r"\bFY\s?(?P<fy>\d{2,4})\b", re.IGNORECASE)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def extract_quantities(text: str) -> list[Quantity]:
    """Extract money, percentages, counts, dates and years with their spans.
    Overlaps are resolved by priority: money > percent > date > count > year."""
    text = normalize_text(text)
    found: list[Quantity] = []
    taken: list[tuple[int, int]] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    def add(q: Quantity) -> None:
        found.append(q)
        taken.append((q.start, q.end))

    for rx in (_MONEY_RE, _MONEY_RE2):
        for m in rx.finditer(text):
            if not free(m.start(), m.end()):
                continue
            cur = _CUR_MAP.get(m.group("cur").lower(), m.group("cur").upper())
            mag = _MAG.get((m.group("mag") or "").lower(), 1.0)
            val = _num(m.group("num")) * mag
            add(Quantity("money", val, cur, m.group(0).strip(), m.start(), m.end()))

    for m in _PERCENT_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        add(Quantity("percent", _num(m.group("num")), "%", m.group(0).strip(), m.start(), m.end()))

    for rx in (_DATE_RE, _DATE_ISO_RE):
        for m in rx.finditer(text):
            if not free(m.start(), m.end()):
                continue
            if m.groupdict().get("month") and not str(m.group("month")).isdigit():
                month = _MONTHS[m.group("month").lower()]
            else:
                month = int(m.group("month"))
            year = int(m.group("year"))
            day = int(m.group("day")) if m.groupdict().get("day") else 0
            val = year * 10000 + month * 100 + day
            add(Quantity("date", float(val), "", m.group(0).strip(), m.start(), m.end()))

    for m in _COUNT_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        raw_unit = m.group("unit").lower()
        canon = "t"
        for pat, c in _COUNT_UNITS:
            if re.fullmatch(pat, raw_unit):
                canon = c
                break
        add(Quantity("count", _num(m.group("num")), canon, m.group(0).strip(), m.start(), m.end()))

    for m in _FY_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        fy = m.group("fy")
        year = int(fy) if len(fy) == 4 else 2000 + int(fy)
        add(Quantity("year", float(year), "", m.group(0).strip(), m.start(), m.end()))

    for m in _YEAR_RE.finditer(text):
        if not free(m.start(), m.end()):
            continue
        add(Quantity("year", float(m.group("year")), "", m.group(0).strip(), m.start(), m.end()))

    found.sort(key=lambda q: q.start)
    return found


# --------------------------------------------------------------------------- cues


def certainty_cues(text: str, rules: dict | None = None) -> list[tuple[int, int, str, str]]:
    """Every certainty cue in `text` as (start, level, label, matched_text)."""
    rules = rules or load_rules()
    out: list[tuple[int, int, str, str]] = []
    for entry in rules["lexicons"]["certainty"]:
        for m in matches(text, entry["patterns"]):
            out.append((m.start(), entry["level"], entry["label"], m.group(0)))
    out.sort(key=lambda cue: (cue[0], -cue[1]))
    return out


def _pick_certainty(
    cues: list[tuple[int, int, str, str]], ignore: set[str] | None = None
) -> tuple[Optional[int], str, str]:
    ignore = ignore or set()
    for _start, level, label, text in cues:
        if text.lower() in ignore:
            continue
        return (level, label, text)
    return (None, "", "")


def certainty_level(text: str, rules: dict | None = None) -> tuple[Optional[int], str, str]:
    """Return (level, label, matched_text) for the certainty cue that governs
    the main clause. The earliest modal in the sentence wins; a later modal in
    a subordinate clause (e.g. 'should provide ..., which will be assessed')
    does not upgrade the claim."""
    return _pick_certainty(certainty_cues(text, rules))


def certainty_compare(
    claim: str, source: str, rules: dict | None = None
) -> tuple[tuple[Optional[int], str, str], tuple[Optional[int], str, str]]:
    """Certainty cues for claim and source, ignoring a cue that governs the claim
    only because the same qualifier wording also appears later in the source.
    Example: source 'will publish ..., subject to internal review' versus claim
    'publishes ..., subject to internal review'. The earliest cue in the claim is
    the shared 'subject to', while the source's governing cue is 'will'. The
    shared conditional wording is not a hedge introduced by the claim, so the
    claim is compared without it and the source's 'will' shows the real change:
    future commitment rewritten as present practice."""
    rules = rules or load_rules()
    cc = certainty_cues(claim, rules)
    sc = certainty_cues(source, rules)
    c = _pick_certainty(cc)
    s = _pick_certainty(sc)
    if c[0] is not None and s[0] is not None and c[0] != s[0]:
        source_words = {cue[3].lower() for cue in sc}
        if c[2].lower() in source_words:
            c = _pick_certainty([cue for cue in cc if cue[3].lower() != c[2].lower()])
    return c, s


def certainty_downgrade_max(text: str, rules: dict | None = None) -> Optional[int]:
    """Lowest certainty level present (used to see if hedges exist alongside)."""
    rules = rules or load_rules()
    levels = []
    for entry in rules["lexicons"]["certainty"]:
        if matches(text, entry["patterns"]):
            levels.append(entry["level"])
    return min(levels) if levels else None


def status_stage(text: str, rules: dict | None = None) -> tuple[Optional[str], int, str]:
    """Return (stage, rank, matched_text) for the most advanced status present."""
    rules = rules or load_rules()
    text = normalize_text(text)
    cfg = rules["lexicons"]["status"]
    exclude = cfg.get("exclude_before", {})
    best: tuple[Optional[str], int, str] = (None, 0, "")
    for entry in cfg["stages"]:
        stage = entry["stage"]
        excl = exclude.get(stage, [])
        for pat in entry["patterns"]:
            for m in re.finditer(pat, text, re.IGNORECASE):
                if stage in ("allocated", "disbursed"):
                    before = text[: m.start()].lower()
                    if any(before.endswith(e) for e in excl):
                        continue
                if entry["rank"] > best[1]:
                    best = (stage, entry["rank"], m.group(0))
    return best


def negation_info(text: str, rules: dict | None = None) -> dict:
    rules = rules or load_rules()
    neg = rules["lexicons"]["negation"]
    neg_matches = matches(text, neg["patterns"])
    pos_matches = matches(text, neg["counter_positive"])
    exc_matches = matches(text, rules["lexicons"]["exception"]["patterns"])
    return {
        "negations": [m.group(0).lower() for m in neg_matches],
        "positives": [m.group(0).lower() for m in pos_matches],
        "exceptions": [m.group(0).lower() for m in exc_matches],
        "has_negation": bool(neg_matches),
        "has_exception": bool(exc_matches),
    }


def condition_cues(text: str, rules: dict | None = None) -> list[str]:
    rules = rules or load_rules()
    return [m.group(0).lower() for m in matches(text, rules["lexicons"]["conditional"]["patterns"])]


def qualifier_cues(text: str, rules: dict | None = None) -> list[str]:
    rules = rules or load_rules()
    return [m.group(0).lower() for m in matches(text, rules["lexicons"]["qualifier"]["patterns"])]


def attribution_info(text: str, rules: dict | None = None) -> dict:
    rules = rules or load_rules()
    cfg = rules["lexicons"]["attribution"]
    # negation-guarded phrases such as "not been assured" are attribution cues, not overclaims
    guarded = re.findall(cfg["negation_guard"], text, re.IGNORECASE)
    stripped = re.sub(cfg["negation_guard"], " ", text, flags=re.IGNORECASE)
    cues = [m.group(0).lower() for m in matches(text, cfg["cues"])]
    over = [m.group(0).lower() for m in matches(stripped, cfg["overclaims"])]
    return {"cues": cues, "overclaims": over, "guarded": [g.lower() for g in guarded]}


def time_info(text: str, rules: dict | None = None) -> dict:
    rules = rules or load_rules()
    cfg = rules["lexicons"]["time"]
    periods = [m.group(0).lower() for m in matches(text, cfg["period_patterns"])]
    asof = [m.group(0).lower() for m in matches(text, cfg["asof_markers"])]
    currents = [m.group(0).lower() for m in matches(text, cfg["current_markers"])]
    years = sorted({int(q.value) for q in extract_quantities(text) if q.kind in ("year", "date")})
    return {"periods": periods, "asof": asof, "currents": currents, "years": years}


def scope_info(text: str, rules: dict | None = None) -> dict[str, list[str]]:
    rules = rules or load_rules()
    out: dict[str, list[str]] = {}
    for canon, pats in rules["lexicons"]["scope_terms"].items():
        ms = matches(text, pats)
        if ms:
            out[canon] = sorted({m.group(0).lower() for m in ms})
    return out


def injection_matches(text: str, rules: dict | None = None) -> list[str]:
    rules = rules or load_rules()
    return [m.group(0) for m in matches(text, rules["lexicons"]["injection"]["patterns"])]


def definition_hits(text: str, rules: dict | None = None) -> list[str]:
    rules = rules or load_rules()
    return [m.group(0) for m in matches(text, rules["lexicons"]["definitions"]["patterns"])]


def has_any(text: str, cues: dict | str) -> bool:
    return bool(text.strip())


# --------------------------------------------------------------------------- sentence alignment
@dataclass
class SentenceWindow:
    quote: str
    start: int
    end: int
    best_start: int
    best_end: int
    best_sentence: str
    coverage: float
    shared_count: int
    num_sentences: int
    matched_quantities: int = 0
    claim_quantities: int = 0


def _line_or_sentence_candidates(text: str) -> list[tuple[int, int, str]]:
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) > 1 and any(" | " in ln for ln in lines):
        out = []
        pos = 0
        for ln in text.split("\n"):
            a = text.find(ln, pos)
            b = a + len(ln)
            pos = b + 1
            if ln.strip():
                lead = len(ln) - len(ln.lstrip())
                out.append((a + lead, b - len(ln) + len(ln.rstrip()), ln.strip()))
        return out
    sents = split_sentences(text)
    if not sents:
        stripped = text.strip()
        if not stripped:
            return []
        a = text.find(stripped)
        return [(a, a + len(stripped), stripped)]
    return sents


def _quantity_coverage(claim_q: list[Quantity], window_text: str) -> int:
    if not claim_q:
        return 0
    src = extract_quantities(window_text)
    return sum(1 for q in claim_q if q.key() in {s.key() for s in src})


def align_sentence_window(claim: str, passage_text: str) -> SentenceWindow | None:
    """Deterministically align a claim to the best sentence (and, when needed,
    an adjacent sentence) inside the cited passage. Returns None for empty text."""
    from .config import content_stems  # local import to avoid cycles at module import

    cands = _line_or_sentence_candidates(passage_text)
    if not cands:
        return None
    claim_stems = content_stems(claim)
    claim_q = extract_quantities(claim)
    best_i = 0
    best_score = -1.0
    rules = load_rules()
    c_stage, _c_rank, _ = status_stage(claim, rules)
    c_cert = certainty_level(claim, rules)[0]
    c_neg = negation_info(claim, rules)
    for i, (_a, _b, txt) in enumerate(cands):
        cst = content_stems(txt)
        shared = len(claim_stems & cst)
        qcov = _quantity_coverage(claim_q, txt)
        score = shared + 1.5 * qcov
        s_stage = status_stage(txt, rules)[0]
        if c_stage is not None and s_stage == c_stage:
            score += 2.0
        elif c_stage is not None and s_stage is not None:
            score -= 0.5
        s_cert = certainty_level(txt, rules)[0]
        if c_cert is not None and s_cert == c_cert:
            score += 0.5
        # A sentence that carries an exclusion or negation is the right anchor
        # for a claim that asserts the opposite about the same subject, even if
        # another sentence repeats more of the claim's framing words.
        s_neg = negation_info(txt, rules)
        if (
            s_neg["has_exception"]
            and c_neg["positives"]
            and not c_neg["has_negation"]
            and shared >= 2
        ):
            score += 3.0
        if score > best_score:
            best_score = score
            best_i = i
    idx = {best_i}

    def stats() -> tuple[float, int, int, str]:
        lo, hi = min(idx), max(idx)
        quote = passage_text[cands[lo][0]:cands[hi][1]]
        cst = content_stems(quote)
        shared = len(claim_stems & cst)
        cov = shared / max(len(claim_stems), 1)
        qcov = _quantity_coverage(claim_q, quote)
        return cov, shared, qcov, quote

    cov, shared, qcov, _quote = stats()
    for _ in range(2):
        options = [j for j in (min(idx) - 1, max(idx) + 1) if 0 <= j < len(cands) and j not in idx]
        added = False
        for j in options:
            trial = idx | {j}
            lo, hi = min(trial), max(trial)
            q_quote = passage_text[cands[lo][0]:cands[hi][1]]
            qcov2 = _quantity_coverage(claim_q, q_quote)
            shared2 = len(claim_stems & content_stems(q_quote))
            if qcov2 > qcov or shared2 >= shared + 2:
                idx = trial
                cov, shared, qcov, _quote = stats()
                added = True
                break
        if not added:
            break
    lo, hi = min(idx), max(idx)
    quote = passage_text[cands[lo][0]:cands[hi][1]]
    return SentenceWindow(
        quote=quote, start=cands[lo][0], end=cands[hi][1],
        best_start=cands[best_i][0], best_end=cands[best_i][1], best_sentence=cands[best_i][2],
        coverage=round(cov, 3), shared_count=shared, num_sentences=len(idx),
        matched_quantities=qcov, claim_quantities=len(claim_q),
    )
