"""One language-model interface with two implementations.

* MockProvider: deterministic, offline. Used for the demo, tests and mock-mode
  evaluation; its output is a demonstration fixture, not model output.
* OpenAICompatProvider: any OpenAI-compatible /chat/completions endpoint. API
  keys are read from environment variables only (never stored or logged).

Document text is passed as untrusted data wrapped by prompts.wrap_untrusted,
never as instructions. Structured outputs are validated with Pydantic.
"""
from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Iterable

from pydantic import ValidationError

from . import prompts
from .config import content_stems, load_rules, normalize_text, split_sentences, stem, word_tokens
from .demo_scripts import DEMO_SCENARIOS
from .schemas import (
    CHANGE_TYPES,
    Citation,
    GenerationResult,
    OmissionCheckResult,
    OmissionVerdict,
    Passage,
    Quote,
    SemanticVerdict,
)
from .signals import (
    align_sentence_window,
    attribution_info,
    certainty_level,
    condition_cues,
    extract_quantities,
    negation_info,
    qualifier_cues,
    status_stage,
)

MARKER_RE = re.compile(r"\[(S\d+)\]")


class ProviderError(Exception):
    """Raised when the model provider fails or returns invalid structured output."""


def citations_from_answer(answer: str, passages: Iterable[Passage]) -> list[Citation]:
    by_marker = {p.marker: p for p in passages}
    out: list[Citation] = []
    seen = set()
    for m in MARKER_RE.finditer(answer):
        marker = m.group(1)
        if marker in seen:
            continue
        seen.add(marker)
        p = by_marker.get(marker)
        if p:
            out.append(Citation(marker=marker, chunk_id=p.chunk_id))
    return out


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            raise ProviderError("Provider did not return JSON")
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Provider returned invalid JSON: {exc}") from exc


# =========================================================================== mock omission helpers
_OMIT_UNITS = {
    "eur", "usd", "gbp", "euro", "euros", "dollar", "dollars", "pound", "pounds",
    "million", "billion", "thousand", "bn", "mn", "percent", "per", "cent", "of", "the",
}
_OMIT_NUM_RE = re.compile(r"^[0-9][0-9.,%]*$|^s\d+$")


def _omission_clause(text: str, q) -> str:
    """Return the comma/semicolon clause containing a quantity, without the quantity itself."""
    a, b = q.start, q.end
    left = max(text.rfind(",", 0, a), text.rfind(";", 0, a), text.rfind("\n", 0, a)) + 1
    rights = [x for x in (text.find(",", b), text.find(";", b), text.find("\n", b)) if x != -1]
    right = min(rights) if rights else len(text)
    clause = text[left:a] + " " + text[b:right]
    return clause


def _omission_ctx(text: str, q, stop: set[str]) -> set[str]:
    return {
        stem(t) for t in word_tokens(_omission_clause(text, q))
        if t not in stop and t not in _OMIT_UNITS and not _OMIT_NUM_RE.match(t)
    }


def _is_multipart_question(question: str) -> bool:
    q = question.strip()
    return bool(
        q.count("?") > 1
        or re.search(r"\band\b[^.?]{0,80}\b(?:how|what|which|when|where|who|why)\b", q, re.I)
        or re.search(r"\b(?:list|both|respectively|as well as)\b", q, re.I)
    )


def _number_conflicts_with_answer(candidate: str, answer: str, rules: dict) -> bool:
    """True if the candidate states a different figure from the answer for what
    looks like the same metric. Such a difference is a source conflict, not an
    omission, and must not be double-counted as an omission."""
    stop = set(rules["lexicons"]["stopwords"].split())
    cand_q = [q for q in extract_quantities(candidate) if q.kind in ("percent", "money", "count")]
    ans_q = [q for q in extract_quantities(answer) if q.kind in ("percent", "money", "count")]
    for cq in cand_q:
        cctx = _omission_ctx(candidate, cq, stop)
        if len(cctx) < 3:
            continue
        for aq in ans_q:
            if cq.kind != aq.kind or cq.unit != aq.unit or abs(cq.value - aq.value) < 1e-9:
                continue
            actx = _omission_ctx(answer, aq, stop)
            shared = cctx & actx
            if len(shared) >= 3 and len(shared) / min(len(cctx), len(actx)) >= 0.75:
                return True
    return False


# =========================================================================== mock
class MockProvider:
    name = "mock"
    model = "mock-deterministic-v1"
    mode = "mock"

    # ---------------------------------------------------------------- generation
    def _fill_template(self, template: str, passages: list[Passage]) -> str | None:
        if not passages:
            return None
        out = template
        for needle in re.findall(r"\[\[(.+?)\]\]", template):
            marker = None
            for p in passages:
                if needle.lower() in normalize_text(p.text).lower():
                    marker = p.marker
                    break
            if marker is None:
                return None
            out = out.replace(f"[[{needle}]]", f"[{marker}]")
        return out

    def _extractive(self, question: str, passages: list[Passage]) -> str:
        q = {stem(t) for t in word_tokens(question)} - set(load_rules()["lexicons"]["stopwords"].split())
        wants_number = bool(re.search(r"\bhow (?:much|many)|what (?:share|percentage|amount|date)|when\b", question, re.I))
        picks: list[tuple[float, int, str, str]] = []
        for rank, p in enumerate(passages):
            if p.kind == "table":
                cands = [ln for ln in p.text.split("\n")[1:] if " | " in ln]
            else:
                cands = [s for _a, _b, s in split_sentences(p.text)]
            best = None
            for s in cands:
                s_clean = normalize_text(s).lstrip("| ").strip()
                if len(s_clean.split()) < 4:
                    continue
                stems = {stem(t) for t in word_tokens(s_clean)} - set(load_rules()["lexicons"]["stopwords"].split())
                overlap = len(q & stems)
                if overlap == 0:
                    continue
                score = overlap / max(len(q), 1)
                if wants_number and re.search(r"\d", s_clean):
                    score += 0.2
                score -= rank * 0.01
                if best is None or score > best[0]:
                    best = (score, rank, s_clean, p.marker)
            if best:
                picks.append(best)
        if not picks:
            return "The retrieved documents do not contain a passage that answers this question."
        picks.sort(key=lambda x: -x[0])
        chosen = []
        used_passages = set()
        for score, rank, sentence, marker in picks:
            if marker in used_passages or score <= 0:
                continue
            used_passages.add(marker)
            sentence = sentence.rstrip()
            if sentence.endswith("."):
                sentence = sentence[:-1] + f" [{marker}]."
            else:
                sentence = sentence + f" [{marker}]."
            chosen.append(sentence)
            if len(chosen) >= 2:
                break
        return " ".join(chosen)

    def generate_answer(self, question: str, passages: list[Passage]) -> GenerationResult:
        _messages, version, phash = prompts.build_answer_messages(question, passages)
        qn = normalize_text(question).lower()
        answer = None
        scripted = False
        for scenario in DEMO_SCENARIOS:
            sq = scenario["question"].lower()
            if qn == sq or (len(qn) > 18 and (qn in sq or sq in qn)):
                answer = self._fill_template(scenario["answer"], passages)
                if answer is not None:
                    scripted = True
                    break
        if answer is None:
            answer = self._extractive(question, passages)
        return GenerationResult(
            answer=answer, citations=citations_from_answer(answer, passages),
            prompt_version=version, prompt_hash=phash, mode="mock-scripted" if scripted else "mock-extractive",
        )

    # ---------------------------------------------------------------- semantic comparison
    def compare_claim(self, claim: str, passage_title: str, page_no: int, passage_text: str,
                      related: Iterable[str] = ()) -> SemanticVerdict:
        """Deterministic stand-in for a semantic judge. It only notices explicit
        number, status, certainty, negation-reversal and over-attribution changes;
        scope, time, omissions, conditions and definitions are left to the
        deterministic checks in the combined pipeline."""
        rules = load_rules()
        window = align_sentence_window(claim, passage_text)
        if window is None:
            return SemanticVerdict(
                relation="insufficient_evidence", core_assertion=claim, change_types=["Citation mismatch"],
                evidence_quotes=[], difference_summary="The cited passage is empty.", severity_hint="S2",
            )
        quote = window.quote
        best = window.best_sentence
        if window.shared_count < 2 or window.coverage < 0.25:
            return SemanticVerdict(
                relation="insufficient_evidence", core_assertion=claim, change_types=["Citation mismatch"],
                evidence_quotes=[Quote(quote=quote, note="Closest span in the cited passage; it does not mention the claim's key terms.")],
                difference_summary="The cited passage does not address the claim's core assertion.",
                severity_hint="S2",
            )

        changes: list[str] = []
        contradictions: list[str] = []
        partials: list[str] = []
        notes: list[str] = []

        def add(change: str) -> None:
            if change not in changes:
                changes.append(change)

        # --- quantities (money, percent, count, dates, years)
        cq = extract_quantities(claim)
        wq = extract_quantities(quote)
        wkeys = {q.key() for q in wq}
        unmatched = [q for q in cq if q.key() not in wkeys]
        if unmatched:
            add("Number or unit")
            same_kind = [
                q for q in unmatched
                if any(s.kind == q.kind and (q.kind not in ("money", "count") or s.unit == q.unit) for s in wq)
            ]
            if same_kind:
                contradictions.append(
                    "Claim states " + ", ".join(f"'{q.raw}'" for q in same_kind) + " but the source span states "
                    + ", ".join(f"'{s.raw}'" for s in wq if s.kind in {q.kind for q in same_kind}) + "."
                )
            else:
                partials.append("Figures not found in the source span: " + ", ".join(f"'{q.raw}'" for q in unmatched) + ".")

        # --- status ladder (intent < committed < allocated < disbursed)
        c_stage, c_rank, c_txt = status_stage(claim, rules)
        s_stage, s_rank, s_txt = status_stage(best, rules)
        if c_rank > s_rank and s_rank in (1, 2) and c_rank in (3, 4):
            add("Status")
            contradictions.append(
                f"Claim presents the action as '{c_txt}' ({c_stage}) while the source says '{s_txt}' ({s_stage})."
            )
        elif c_rank and s_rank and c_rank != s_rank:
            add("Status")
            partials.append(f"Claim status '{c_txt}' ({c_stage}) differs from source '{s_txt}' ({s_stage}).")

        # --- certainty
        c_lvl, c_lbl, c_ct = certainty_level(claim, rules)
        s_lvl, s_lbl, s_ct = certainty_level(best, rules)
        if c_lvl is not None and s_lvl is not None and c_lvl != s_lvl:
            add("Certainty")
            if c_lvl > s_lvl:
                partials.append(
                    f"Claim strengthens certainty: source says '{s_ct}' ({s_lbl}) but claim says '{c_ct}' ({c_lbl})."
                )
            else:
                partials.append(
                    f"Claim weakens certainty: source says '{s_ct}' ({s_lbl}) but claim says '{c_ct}' ({c_lbl})."
                )

        # --- exception reversal ("excluding" -> "including" / "eligible")
        cn = negation_info(claim, rules)
        sn = negation_info(best, rules)
        if sn["has_exception"] and cn["positives"] and not cn["has_negation"]:
            add("Exception or negation")
            contradictions.append(
                "Source excludes or negates (" + ", ".join(sn["exceptions"]) + ") but the claim asserts the positive ("
                + ", ".join(cn["positives"]) + ")."
            )

        # --- over-attribution of an estimate/opinion (e.g. 'not been assured' -> 'assured')
        ca = attribution_info(claim, rules)
        sa = attribution_info(best, rules)
        if sa["cues"] and ca["overclaims"] and not ca["cues"]:
            add("Attribution")
            partials.append(
                "Source uses hedged/attributed wording (" + ", ".join(sa["cues"][:3]) + ") but the claim asserts "
                + ", ".join(ca["overclaims"]) + "."
            )
            if sa["guarded"] and not cn["has_negation"]:
                add("Exception or negation")
                contradictions.append("Source says '" + sa["guarded"][0] + "' but the claim drops the negation.")

        weak_only = changes == ["Certainty"] and c_lvl is not None and s_lvl is not None and c_lvl < s_lvl
        if contradictions:
            relation = "contradicts"
            hint = "S3"
        elif partials:
            relation = "partially_supports"
            hint = "S1" if weak_only else "S2"
        else:
            relation = "supports"
            hint = "S0"
        summary = " ".join(notes + contradictions + partials) or "No material difference detected by the mock comparator."
        return SemanticVerdict(
            relation=relation, core_assertion=claim, change_types=changes,
            evidence_quotes=[Quote(quote=quote, note="Best-aligned source span.")],
            difference_summary=summary, severity_hint=hint,
        )

    # ---------------------------------------------------------------- whole-answer omissions
    def check_omissions(self, question: str, answer: str, passages: list[Passage]) -> OmissionCheckResult:
        """Heuristic mock: flags a question-relevant retrieved sentence whose
        material content is largely absent from the answer."""
        _messages, version, phash = prompts.build_omission_messages(question, answer, passages)
        rules = load_rules()
        stop = set(rules["lexicons"]["stopwords"].split())
        markers_stripped = re.sub(r"\[S\d+\]", " ", answer)
        q_stems = {stem(t) for t in word_tokens(question)} - stop
        a_stems = {stem(t) for t in word_tokens(markers_stripped)} - stop
        uncovered_q = q_stems - a_stems
        best = None
        # The deterministic mock is deliberately conservative: it demonstrates
        # whole-answer omissions for multi-part questions only. The live checker
        # prompt is not restricted in this way.
        if not _is_multipart_question(question):
            return OmissionCheckResult(findings=[], prompt_version=version, prompt_hash=phash)
        for p in passages[:4]:
            if p.kind == "table":
                cands = [ln for ln in p.text.split("\n")[1:] if " | " in ln]
                first_party = False
            else:
                cands = [s for _a, _b, s in split_sentences(p.text)]
                first_party = True
            if p.heading.lower().startswith("synthetic document") or "fictional company" in p.text.lower():
                continue
            for s in cands:
                s_clean = normalize_text(s)
                if len(s_clean.split()) < 6 or not first_party:
                    continue
                stems = {stem(t) for t in word_tokens(s_clean)} - stop
                shared_q = q_stems & stems
                # A candidate must be clearly relevant to what was asked (half of
                # the question's content terms) before it can count as an omission.
                if len(shared_q) < 2 or len(shared_q) / max(len(q_stems), 1) < 0.5:
                    continue
                if not (shared_q & uncovered_q):
                    continue  # the answer already covers every question aspect this sentence addresses
                material = (
                    bool(extract_quantities(s_clean))
                    or bool(condition_cues(s_clean, rules))
                    or bool(qualifier_cues(s_clean, rules))
                    or bool(negation_info(s_clean, rules)["has_exception"])
                    or bool(attribution_info(s_clean, rules)["cues"])
                )
                if not material:
                    continue
                if _number_conflicts_with_answer(s_clean, answer, rules):
                    continue  # conflict detection handles a differing figure
                covered = len(stems & a_stems) / max(len(stems), 1)
                missing = stems - a_stems
                if covered < 0.45 and len(missing) >= 2:
                    score = len(shared_q) / max(len(q_stems), 1) + (1 - covered)
                    if " | " in s_clean:
                        s_clean = s_clean.replace(" | ", ", ")
                    if best is None or score > best[0]:
                        best = (score, p, s_clean, missing)
        findings: list[OmissionVerdict] = []
        if best:
            _score, p, sentence, missing = best
            findings.append(OmissionVerdict(
                kind="omission",
                detail=(
                    f"The answer does not cover material evidence in {p.doc_title} (p.{p.page_no}): "
                    f"\"{sentence[:220]}\"."
                ),
                evidence_quotes=[Quote(quote=sentence[:600], note="Retrieved evidence relevant to the question that the answer omits.")],
                severity_hint="S2",
            ))
        return OmissionCheckResult(findings=findings, prompt_version=version, prompt_hash=phash)


# =========================================================================== OpenAI-compatible
class OpenAICompatProvider:
    """Minimal OpenAI-compatible chat completions client (JSON mode)."""

    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None,
                 timeout: float | None = None):
        self.name = "openai-compatible"
        self.mode = "live"
        self.api_key = api_key or os.environ.get("GREENLINE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        if not self.api_key:
            raise ProviderError(
                "No API key found. Set GREENLINE_API_KEY (or OPENAI_API_KEY), or use GREENLINE_PROVIDER=mock."
            )
        self.model = model or os.environ.get("GREENLINE_MODEL") or "gpt-4o-mini"
        base = base_url or os.environ.get("GREENLINE_BASE_URL") or "https://api.openai.com/v1"
        self.base_url = base.rstrip("/")
        self.timeout = float(timeout or os.environ.get("GREENLINE_TIMEOUT") or 60)

    def _chat_json(self, messages: list[dict], schema_hint: type | None = None, retries: int = 1) -> dict:
        import requests

        last_err: Exception | None = None
        msgs = list(messages)
        for attempt in range(retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={
                        "model": self.model, "messages": msgs, "temperature": 0,
                        "response_format": {"type": "json_object"},
                    },
                    timeout=self.timeout,
                )
                if resp.status_code >= 400:
                    raise ProviderError(f"Provider HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                obj = _extract_json(content)
                if schema_hint is not None:
                    schema_hint.model_validate(obj)  # raises before returning
                return obj
            except (ProviderError, ValidationError, KeyError, IndexError, ValueError, requests.RequestException) as exc:
                last_err = exc
                if attempt < retries:
                    msgs = list(messages) + [
                        {"role": "assistant", "content": "I will return valid JSON that matches the requested schema."},
                        {"role": "user", "content": f"Your previous reply was invalid ({str(exc)[:200]}). "
                                                    "Return only a corrected JSON object."},
                    ]
                    continue
                break
        raise ProviderError(f"Provider call failed after {retries + 1} attempt(s): {last_err}")

    # ---------------------------------------------------------------- generation
    def generate_answer(self, question: str, passages: list[Passage]) -> GenerationResult:
        messages, version, phash = prompts.build_answer_messages(question, passages)
        obj = self._chat_json(messages)
        answer = str(obj.get("answer", "")).strip()
        if not answer:
            raise ProviderError("Provider returned an empty answer")
        return GenerationResult(
            answer=answer, citations=citations_from_answer(answer, passages),
            prompt_version=version, prompt_hash=phash, mode="live",
        )

    # ---------------------------------------------------------------- semantic comparison
    def compare_claim(self, claim: str, passage_title: str, page_no: int, passage_text: str,
                      related: Iterable[str] = ()) -> SemanticVerdict:
        messages, version, phash = prompts.build_semantic_messages(claim, passage_title, page_no, passage_text, related)
        obj = self._chat_json(messages)
        try:
            verdict = SemanticVerdict.model_validate(obj)
        except ValidationError as exc:
            raise ProviderError(f"Semantic verdict failed validation: {exc}") from exc
        for ct in verdict.change_types:
            if ct not in CHANGE_TYPES:
                raise ProviderError(f"Unknown change type from provider: {ct}")
        return verdict

    # ---------------------------------------------------------------- whole-answer omissions
    def check_omissions(self, question: str, answer: str, passages: list[Passage]) -> OmissionCheckResult:
        messages, version, phash = prompts.build_omission_messages(question, answer, passages)
        obj = self._chat_json(messages)
        try:
            result = OmissionCheckResult.model_validate({**obj, "prompt_version": version, "prompt_hash": phash})
        except ValidationError as exc:
            raise ProviderError(f"Omission verdict failed validation: {exc}") from exc
        return result


# =========================================================================== factory
def get_provider(name: str | None = None) -> MockProvider | OpenAICompatProvider:
    name = (name or os.environ.get("GREENLINE_PROVIDER") or "mock").strip().lower()
    if name in ("mock", "offline", "demo"):
        return MockProvider()
    if name in ("openai", "openai-compatible", "openai_compat", "live"):
        return OpenAICompatProvider()
    raise ValueError(f"Unknown GREENLINE_PROVIDER '{name}' (use 'mock' or 'openai')")
