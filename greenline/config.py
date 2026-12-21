"""Rules loading, text helpers and small shared utilities."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("GREENLINE_DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.environ.get("GREENLINE_DB", DATA_DIR / "greenline.db"))
REAL_DIR = DATA_DIR / "real"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
SOURCES_PATH = DATA_DIR / "sources.json"
EVAL_DIR = ROOT / "eval"
RULES_PATH = Path(os.environ.get("GREENLINE_RULES", Path(__file__).resolve().parent / "rules.yaml"))

SEVERITY_ORDER = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
DECISION_ORDER = {"release": 0, "release_with_warning": 1, "hold_for_review": 2, "block_and_escalate": 3}
STATUS_ORDER = {"supported": 0, "altered": 1, "unsupported": 2, "unverifiable": 2, "contradicted": 3}


@lru_cache(maxsize=4)
def _load_rules_cached(path_str: str, mtime: float) -> dict:
    with open(path_str, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "scoring" not in data:
        raise ValueError(f"Rules file {path_str} is not a valid GreenLine rules file")
    return data


def load_rules() -> dict:
    st = RULES_PATH.stat()
    return _load_rules_cached(str(RULES_PATH), st.st_mtime)


def rules_hash(rules: dict | None = None) -> str:
    rules = rules or load_rules()
    blob = json.dumps(rules, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def max_severity(*sevs: str | None) -> str:
    best = "S0"
    for s in sevs:
        if s and SEVERITY_ORDER[s] > SEVERITY_ORDER[best]:
            best = s
    return best


def worst_decision(*decisions: str | None) -> str:
    best = "release"
    for d in decisions:
        if d and DECISION_ORDER[d] > DECISION_ORDER[best]:
            best = d
    return best


def worst_status(*statuses: str | None) -> str:
    best = "supported"
    for s in statuses:
        if s and STATUS_ORDER[s] > STATUS_ORDER[best]:
            best = s
    return best


def due_date_for(severity: str, rules: dict | None = None, today: date | None = None) -> str:
    rules = rules or load_rules()
    days = int(rules["channel"]["due_days"].get(severity, 5))
    today = today or date.today()
    return (today + timedelta(days=days)).isoformat()


def compile_pattern(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


@lru_cache(maxsize=2048)
def _compiled(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


def matches(text: str, patterns: Iterable[str]) -> list[re.Match]:
    out: list[re.Match] = []
    for p in patterns:
        out.extend(_compiled(p).finditer(text))
    out.sort(key=lambda m: m.start())
    return out


def has_pattern(text: str, patterns: Iterable[str]) -> bool:
    return any(_compiled(p).search(text) for p in patterns)


def matching_terms(text: str, patterns: Iterable[str]) -> list[str]:
    found = []
    for p in patterns:
        m = _compiled(p).search(text)
        if m:
            found.append(m.group(0))
    return found


# --------------------------------------------------------------------------- text normalization
_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
    "\u00ad": "", "\ufb01": "fi", "\ufb02": "fl",
})


def normalize_text(text: str) -> str:
    """Normalize whitespace and typographic characters (length may change)."""
    text = text.translate(_QUOTES)
    return _WS.sub(" ", text).strip()


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Return (normalized_text, index map) where map[i] is the index in the
    original text of the i-th character of the normalized text. Whitespace runs
    collapse to one space. Typographic chars are mapped one-to-one."""
    out: list[str] = []
    idx: list[int] = []
    in_ws = False
    for i, ch in enumerate(text):
        ch = ch.translate(_QUOTES)
        if ch == "":
            continue
        if ch == "\n" or ch == "\r":
            ch = " "
        if ch.isspace():
            if in_ws or not out:
                continue
            out.append(" ")
            idx.append(i)
            in_ws = True
        else:
            out.append(ch)
            idx.append(i)
            in_ws = False
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


_ABBREV = {
    "e.g", "i.e", "u.s", "u.k", "no", "vs", "inc", "ltd", "co", "mr", "ms", "dr", "st",
    "approx", "fig", "art", "para", "sec", "pp", "p", "al", "etc", "eur", "usd", "gbp",
}


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into (start, end, sentence) spans. Deterministic, no model."""
    spans: list[tuple[int, int, str]] = []
    n = len(text)
    start = 0

    def emit(a: int, b: int) -> None:
        seg = text[a:b]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            spans.append((a + lead, b - trail, seg.strip()))

    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?":
            # consume repeated punctuation
            j = i + 1
            while j < n and text[j] in ".!?":
                j += 1
            # decimal or abbreviation guard for "."
            if ch == ".":
                prev_word = re.search(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z.]*)$", text[start:i])
                pw = prev_word.group(1).lower().rstrip(".") if prev_word else ""
                nxt = text[j:j + 1]
                if i + 1 < n and text[i + 1].isdigit():
                    i += 1
                    continue
                if pw in _ABBREV or (len(pw) == 1 and pw.isalpha()):
                    i += 1
                    continue
                if prev_word and "." in prev_word.group(1):  # e.g. "U.S."
                    if not (j < n and (text[j].isspace() and j + 1 < n and text[j + 1].isupper())):
                        i += 1
                        continue
            # sentence ends if followed by whitespace then uppercase/digit/quote/[ or newline
            k = j
            saw_nl = False
            while k < n and text[k].isspace():
                if text[k] == "\n":
                    saw_nl = True
                k += 1
            nxt = text[k] if k < n else ""
            if k < n and (
                nxt.isupper() or nxt.isdigit() or nxt in "[(\"'" or saw_nl or ch in "?!" or nxt == ""
            ):
                emit(start, j)
                start = k
                i = k
                continue
        if ch == "\n" and i + 1 < n and text[i + 1] == "\n":
            emit(start, i)
            start = i + 2
            i += 2
            continue
        i += 1
    if start < n:
        emit(start, n)
    return spans


_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*(?:%)?|%|\$|€|£")


def word_tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str, stopwords: set[str] | None = None) -> list[str]:
    if stopwords is None:
        sw = set(load_rules()["lexicons"]["stopwords"].split())
    else:
        sw = stopwords
    toks = []
    for tok in word_tokens(text):
        if tok in sw:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        toks.append(tok)
    return toks


_STEM_SYNONYMS = {
    "eligibility": "eligib", "eligible": "eligib", "ineligible": "ineligib",
    "exclude": "exclud", "excludes": "exclud", "excluded": "exclud", "excluding": "exclud", "exclusion": "exclud",
    "allocate": "allocat", "allocates": "allocat", "allocated": "allocat", "allocating": "allocat",
    "allocation": "allocat", "allocations": "allocat",
    "disburse": "disburs", "disburses": "disburs", "disbursed": "disburs", "disbursing": "disburs",
    "disbursement": "disburs", "disbursements": "disburs",
    "commit": "commit", "commits": "commit", "committed": "commit", "commitment": "commit", "commitments": "commit",
    "estimate": "estimat", "estimates": "estimat", "estimated": "estimat",
    "proceeds": "proceed", "proceeding": "proceed",
}


def stem(token: str) -> str:
    t = token.lower()
    if t in _STEM_SYNONYMS:
        return _STEM_SYNONYMS[t]
    for suffix in ("ization", "ational", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s"):
        if len(t) > len(suffix) + 3 and t.endswith(suffix):
            t = t[: -len(suffix)]
            break
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    return t


def content_stems(text: str) -> set[str]:
    return {stem(t) for t in content_tokens(text)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def norm_key(text: str) -> str:
    """Canonical text key for duplicate detection and hashing."""
    return normalize_text(text).lower()


def locate_span(page_text: str, quote: str, prefer: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """Locate `quote` inside `page_text` ignoring whitespace/typography differences.
    Returns exact (start, end) offsets into the original `page_text` such that
    normalize(page_text[start:end]) == normalize(quote). Returns None if absent."""
    norm_page, idx = normalize_with_map(page_text)
    norm_quote, _ = normalize_with_map(quote)
    if not norm_quote:
        return None
    norm_page_low = norm_page.lower()
    norm_quote_low = norm_quote.lower()
    starts: list[int] = []
    pos = 0
    while True:
        j = norm_page_low.find(norm_quote_low, pos)
        if j < 0:
            break
        starts.append(j)
        pos = j + 1
    if not starts:
        return None
    chosen = starts[0]
    if prefer is not None and len(starts) > 1:
        a, b = prefer
        for s in starts:
            if idx[s] >= a and idx[s + len(norm_quote_low) - 1] + 1 <= b:
                chosen = s
                break
    end_idx = idx[chosen + len(norm_quote_low) - 1] + 1
    return idx[chosen], end_idx


def locate_sentence(page_text: str, quote: str) -> tuple[int, int] | None:
    return locate_span(page_text, quote)


def truncate(text: str, n: int = 120) -> str:
    text = normalize_text(text)
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def snippet(text: str, start: int, end: int, pad: int = 120) -> str:
    a = max(0, start - pad)
    b = min(len(text), end + pad)
    return ("…" if a > 0 else "") + text[a:b] + ("…" if b < len(text) else "")
