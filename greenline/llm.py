"""One language-model interface with two modes.

* MockProvider: deterministic, offline. Used for the demo, tests and mock-mode
  evaluation; its output is a demonstration fixture, not model output.
* OpenAICompatProvider with AnthropicProvider and AzureOpenAIProvider adapters:
  OpenAI-compatible chat completions, Anthropic's native Messages API and Azure
  OpenAI deployment URLs. Keys come from the environment or from an ephemeral
  browser-session connection held in server memory only (never stored or logged).

Document text is passed as untrusted data wrapped by prompts.wrap_untrusted,
never as instructions. Structured outputs are validated with Pydantic.
"""
from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlparse, urlsplit, urlunsplit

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
    certainty_compare,
    condition_cues,
    extract_quantities,
    negation_info,
    qualifier_cues,
    status_stage,
)

MARKER_RE = re.compile(r"\[(S\d+)\]")


# =========================================================================== provider catalog
# Each preset is static, safe to render in the UI and never contains credentials.
# `protocol` selects the wire adapter: "openai" (chat completions compatible),
# "anthropic" (native messages API) or "azure" (Azure OpenAI deployment URL).
PROVIDER_PRESETS: dict[str, dict] = {
    "openai": {
        "label": "OpenAI",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "o4-mini"],
        "requires_key": True,
        "key_hint": "sk-...",
        "hint": "Standard OpenAI API key. Model names change over time; type any model your account can use.",
        "docs_url": "https://platform.openai.com/api-keys",
    },
    "anthropic": {
        "label": "Anthropic",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com",
        "default_model": "claude-sonnet-4-20250514",
        "models": ["claude-sonnet-4-20250514", "claude-3-7-sonnet-latest", "claude-3-5-haiku-latest"],
        "requires_key": True,
        "key_hint": "sk-ant-...",
        "hint": "Uses the native Anthropic Messages API with the x-api-key header.",
        "docs_url": "https://console.anthropic.com/settings/keys",
    },
    "google": {
        "label": "Google Gemini",
        "protocol": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "requires_key": True,
        "key_hint": "AIza...",
        "hint": "Uses Gemini's OpenAI-compatible endpoint with a Gemini API key.",
        "docs_url": "https://aistudio.google.com/app/apikey",
    },
    "openrouter": {
        "label": "OpenRouter",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o-mini",
        "models": [
            "openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet",
            "google/gemini-2.0-flash-001", "meta-llama/llama-3.3-70b-instruct",
        ],
        "requires_key": True,
        "key_hint": "sk-or-...",
        "hint": "One key routes to many models; use the provider-prefixed model id.",
        "docs_url": "https://openrouter.ai/keys",
    },
    "groq": {
        "label": "Groq",
        "protocol": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "requires_key": True,
        "key_hint": "gsk_...",
        "hint": "Fast hosted inference through Groq's OpenAI-compatible endpoint.",
        "docs_url": "https://console.groq.com/keys",
    },
    "deepseek": {
        "label": "DeepSeek",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "requires_key": True,
        "key_hint": "sk-...",
        "hint": "DeepSeek's official OpenAI-compatible API.",
        "docs_url": "https://platform.deepseek.com/api_keys",
    },
    "mistral": {
        "label": "Mistral AI",
        "protocol": "openai",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "mistral-small-latest",
        "models": ["mistral-small-latest", "mistral-large-latest"],
        "requires_key": True,
        "key_hint": "Your Mistral API key",
        "hint": "Mistral's official OpenAI-compatible chat completions API.",
        "docs_url": "https://console.mistral.ai/api-keys",
    },
    "xai": {
        "label": "xAI",
        "protocol": "openai",
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-3-mini",
        "models": ["grok-3-mini", "grok-3", "grok-2-latest"],
        "requires_key": True,
        "key_hint": "xai-...",
        "hint": "xAI's OpenAI-compatible Grok API.",
        "docs_url": "https://console.x.ai",
    },
    "together": {
        "label": "Together AI",
        "protocol": "openai",
        "base_url": "https://api.together.xyz/v1",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "models": [
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "Qwen/Qwen2.5-72B-Instruct-Turbo",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
        ],
        "requires_key": True,
        "key_hint": "Your Together API key",
        "hint": "Hosted open models through Together's OpenAI-compatible endpoint.",
        "docs_url": "https://api.together.xyz/settings/api-keys",
    },
    "perplexity": {
        "label": "Perplexity",
        "protocol": "openai",
        "base_url": "https://api.perplexity.ai",
        "default_model": "sonar",
        "models": ["sonar", "sonar-pro"],
        "requires_key": True,
        "key_hint": "pplx-...",
        "hint": "Perplexity's chat completions API. Sonar models may search the web; document prompts still wrap source text as untrusted data.",
        "docs_url": "https://www.perplexity.ai/settings/api",
    },
    "fireworks": {
        "label": "Fireworks AI",
        "protocol": "openai",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "default_model": "accounts/fireworks/models/llama-v3p1-70b-instruct",
        "models": ["accounts/fireworks/models/llama-v3p1-70b-instruct"],
        "requires_key": True,
        "key_hint": "fw_...",
        "hint": "Serverless open models on Fireworks' OpenAI-compatible endpoint.",
        "docs_url": "https://fireworks.ai/account/api-keys",
    },
    "azure": {
        "label": "Azure OpenAI",
        "protocol": "azure",
        "base_url": "https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT",
        "default_model": "",
        "models": [],
        "requires_key": True,
        "key_hint": "Azure OpenAI key",
        "hint": "Paste the full deployment URL (ending in /openai/deployments/<deployment>). The api-version defaults to 2024-06-01; override it with a URL query parameter.",
        "docs_url": "https://learn.microsoft.com/azure/ai-services/openai/reference",
    },
    "ollama": {
        "label": "Ollama (local)",
        "protocol": "openai",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
        "models": ["llama3.2", "qwen2.5", "mistral", "deepseek-r1"],
        "requires_key": False,
        "key_hint": "Leave blank for local Ollama",
        "hint": "Ollama runs on the machine hosting GreenLine, not in the browser. Start it with `ollama serve` and pull the model first.",
        "docs_url": "https://github.com/ollama/ollama/blob/main/docs/api.md",
    },
    "lmstudio": {
        "label": "LM Studio (local)",
        "protocol": "openai",
        "base_url": "http://localhost:1234/v1",
        "default_model": "local-model",
        "models": [],
        "requires_key": False,
        "key_hint": "Leave blank for LM Studio",
        "hint": "Start LM Studio's local server on the host running GreenLine and load a model.",
        "docs_url": "https://lmstudio.ai/docs/app/api",
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "protocol": "openai",
        "base_url": "",
        "default_model": "",
        "models": [],
        "requires_key": False,
        "key_hint": "API key if your endpoint needs one",
        "hint": "Any server exposing /chat/completions. Enter the full base URL, for example https://host/v1, and the model id it expects.",
        "docs_url": "",
    },
}


def list_provider_presets() -> list[dict]:
    """Public, JSON-safe provider catalog for the connection screen."""
    return [{"id": pid, **preset} for pid, preset in PROVIDER_PRESETS.items()]


_ENV_KEY_FALLBACKS: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "azure": ("AZURE_OPENAI_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "together": ("TOGETHER_API_KEY",),
    "perplexity": ("PERPLEXITY_API_KEY",),
    "fireworks": ("FIREWORKS_API_KEY",),
}


def env_api_key_for(provider_id: str) -> str:
    """Return the first configured environment key for a provider id."""
    pid = (provider_id or "openai").strip().lower()
    if pid in ("openai-compatible", "openai_compat", "live"):
        pid = "openai"
    names = ["GREENLINE_API_KEY", *_ENV_KEY_FALLBACKS.get(pid, ()), "OPENAI_API_KEY"]
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def _redact(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "[redacted]")
    return text


def _validate_base_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Base URL is required.")
    if any(ch.isspace() or ord(ch) < 32 for ch in raw):
        raise ValueError("Base URL must not contain spaces or control characters.")
    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise ValueError(f"Base URL is not valid: {exc}") from exc
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Base URL must start with http:// or https:// and include a host.")
    if parsed.username or parsed.password:
        raise ValueError("Do not put credentials in the base URL; use the API key field.")
    secret_params = {
        "key", "api_key", "apikey", "api-key", "x-api-key",
        "token", "access_token", "authorization", "secret",
    }
    for key, _value in parse_qsl(parsed.query, keep_blank_values=True):
        if key.lower() in secret_params:
            raise ValueError("Do not put API keys or tokens in the base URL.")
    if parsed.fragment:
        raise ValueError("Base URL must not include a # fragment.")
    if raw.endswith("/") and not parsed.query:
        return raw[:-1]
    return raw


def _append_url_path(base: str, suffix: str) -> str:
    """Append a path suffix to a URL while preserving its query string."""
    parts = urlsplit(base)
    path = parts.path.rstrip("/") + suffix
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def normalize_connection_config(
    provider_id: str,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout: str | float | None = None,
) -> dict:
    """Validate and resolve a browser-supplied provider connection.

    Raises ValueError with a user-safe message. The returned dict includes the
    API key and must only live in server memory for the browser session (or be
    passed directly to a provider); callers must never render or persist it.
    """
    pid = (provider_id or "").strip().lower()
    preset = PROVIDER_PRESETS.get(pid)
    if preset is None:
        raise ValueError("Choose a supported provider from the list.")
    label = preset["label"]
    key = (api_key or "").strip()
    if preset.get("requires_key") and not key:
        raise ValueError(f"API key is required for {label}.")
    base = (base_url or "").strip() or str(preset.get("base_url") or "")
    if not base:
        raise ValueError(f"Base URL is required for {label}.")
    if "YOUR-RESOURCE" in base.upper() or "YOUR-DEPLOYMENT" in base.upper():
        raise ValueError("Replace YOUR-RESOURCE and YOUR-DEPLOYMENT in the Azure OpenAI deployment URL.")
    base = _validate_base_url(base)
    chosen_model = (model or "").strip() or str(preset.get("default_model") or "")
    if not chosen_model and pid == "azure":
        segments = [p for p in urlsplit(base).path.split("/") if p]
        lower = [p.lower() for p in segments]
        if "deployments" in lower:
            idx = lower.index("deployments")
            chosen_model = segments[idx + 1] if idx + 1 < len(segments) else ""
        if not chosen_model:
            chosen_model = segments[-1] if segments else "azure-deployment"
    if not chosen_model:
        raise ValueError(f"Model is required for {label}.")
    raw_timeout = timeout
    if raw_timeout is None or str(raw_timeout).strip() == "":
        raw_timeout = os.environ.get("GREENLINE_TIMEOUT") or 60
    try:
        timeout_val = float(raw_timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("Timeout must be a number of seconds between 5 and 300.") from exc
    if not (5 <= timeout_val <= 300):
        raise ValueError("Timeout must be between 5 and 300 seconds.")
    return {
        "provider_id": pid,
        "label": label,
        "protocol": preset["protocol"],
        "api_key": key,
        "model": chosen_model,
        "base_url": base,
        "timeout": timeout_val,
    }


def build_provider_from_config(config: dict):
    """Instantiate a provider from a normalized connection config dict."""
    pid = config["provider_id"]
    preset = PROVIDER_PRESETS.get(pid, {})
    kwargs = {
        "api_key": config.get("api_key") or "",
        "model": config["model"],
        "base_url": config["base_url"],
        "timeout": config.get("timeout") or 60,
        "provider_name": pid,
        "provider_label": config.get("label") or preset.get("label") or pid,
        "require_key": bool(preset.get("requires_key", False)),
    }
    protocol = config.get("protocol") or preset.get("protocol") or "openai"
    if protocol == "anthropic":
        return AnthropicProvider(**kwargs)
    if protocol == "azure":
        return AzureOpenAIProvider(**kwargs)
    return OpenAICompatProvider(**kwargs)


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

    # ---------------------------------------------------------------- connectivity probe
    def test_connection(self) -> dict:
        return {"ok": True, "provider": self.name, "model": self.model, "latency_ms": 0, "mock": True}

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
        (c_lvl, c_lbl, c_ct), (s_lvl, s_lbl, s_ct) = certainty_compare(claim, best, rules)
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


# =========================================================================== live providers
class OpenAICompatProvider:
    """OpenAI-compatible chat completions client with optional provider branding.

    Subclasses adapt the transport details for Anthropic's native Messages API
    and Azure OpenAI deployment URLs while sharing the prompts, validation and
    retry loop.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        provider_name: str = "openai-compatible",
        provider_label: str = "",
        require_key: bool = True,
    ):
        self.name = provider_name
        self.label = provider_label or provider_name
        self.mode = "live"
        if api_key is None:
            api_key = env_api_key_for("openai")
        self.api_key = (api_key or "").strip()
        self.require_key = require_key
        if require_key and not self.api_key:
            raise ProviderError(
                "No API key found. Enter one on the Connect screen, set GREENLINE_API_KEY "
                "(or OPENAI_API_KEY), or use GREENLINE_PROVIDER=mock."
            )
        self.model = model or os.environ.get("GREENLINE_MODEL") or "gpt-4o-mini"
        base = base_url or os.environ.get("GREENLINE_BASE_URL") or "https://api.openai.com/v1"
        try:
            self.base_url = _validate_base_url(base)
        except ValueError as exc:
            raise ProviderError(str(exc)) from exc
        self.timeout = float(timeout or os.environ.get("GREENLINE_TIMEOUT") or 60)

    # ---------------------------------------------------------------- transport hooks
    def _endpoint(self) -> str:
        return _append_url_path(self.base_url, "/chat/completions")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(
        self, messages: list[dict], *, include_response_format: bool = True,
        include_temperature: bool = True,
    ) -> dict:
        payload: dict = {"model": self.model, "messages": messages}
        if include_temperature:
            payload["temperature"] = 0
        if include_response_format:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _extract_reply_text(self, data: dict) -> str:
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "") if isinstance(part, dict) else part) for part in content
            )
        return str(content or "")

    def _request_json(self, messages: list[dict]) -> dict:
        import requests

        include_rf = True
        include_temp = True
        for _ in range(3):
            payload = self._payload(
                messages, include_response_format=include_rf, include_temperature=include_temp
            )
            try:
                resp = requests.post(
                    self._endpoint(), headers=self._headers(), json=payload, timeout=self.timeout
                )
            except requests.RequestException as exc:
                raise ProviderError(
                    f"Provider request failed: {_redact(str(exc), self.api_key)}"
                ) from exc
            if resp.status_code >= 400:
                body = _redact(resp.text[:300], self.api_key)
                low = body.lower()
                if (
                    include_rf and resp.status_code in (400, 404, 422)
                    and ("response_format" in low or "json_object" in low or "response format" in low)
                ):
                    include_rf = False
                    continue
                if (
                    include_temp and resp.status_code in (400, 422)
                    and "temperature" in low
                ):
                    include_temp = False
                    continue
                raise ProviderError(f"Provider HTTP {resp.status_code}: {body}")
            try:
                data = resp.json()
            except ValueError as exc:
                raise ProviderError("Provider returned a non-JSON HTTP response") from exc
            return _extract_json(self._extract_reply_text(data))
        raise ProviderError("Provider rejected the requested parameters")

    def _chat_json(self, messages: list[dict], schema_hint: type | None = None, retries: int = 1) -> dict:
        import requests

        last_err: Exception | None = None
        msgs = list(messages)
        for attempt in range(retries + 1):
            try:
                obj = self._request_json(msgs)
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

    def test_connection(self) -> dict:
        messages = [
            {"role": "system", "content": "You are a connectivity check for GreenLine. Return only a JSON object."},
            {"role": "user", "content": 'Return exactly this JSON object: {"ok": true}'},
        ]
        t0 = time.perf_counter()
        obj = self._chat_json(messages, retries=0)
        if not isinstance(obj, dict):
            raise ProviderError("Provider returned an unexpected JSON value.")
        return {
            "ok": True, "provider": self.name, "model": self.model,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
        }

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


class AnthropicProvider(OpenAICompatProvider):
    """Anthropic Messages API adapter (system message is top-level, x-api-key auth)."""

    DEFAULT_BASE = "https://api.anthropic.com"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        provider_name: str = "anthropic",
        provider_label: str = "Anthropic",
        require_key: bool = True,
    ):
        if api_key is None:
            api_key = env_api_key_for("anthropic")
        super().__init__(
            api_key=api_key,
            model=model or os.environ.get("GREENLINE_MODEL") or "claude-sonnet-4-20250514",
            base_url=base_url or self.DEFAULT_BASE,
            timeout=timeout,
            provider_name=provider_name,
            provider_label=provider_label,
            require_key=require_key,
        )
        self.anthropic_version = os.environ.get("GREENLINE_ANTHROPIC_VERSION", "2023-06-01")

    def _endpoint(self) -> str:
        parts = urlsplit(self.base_url)
        path = parts.path.rstrip("/")
        if not path.endswith("/messages"):
            path = f"{path}/messages" if path.endswith("/v1") else f"{path}/v1/messages"
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }

    def _payload(
        self, messages: list[dict], *, include_response_format: bool = True,
        include_temperature: bool = True,
    ) -> dict:
        system_parts: list[str] = []
        convo: list[dict] = []
        for m in messages:
            role = m.get("role")
            content = m.get("content")
            if role == "system":
                system_parts.append(str(content or ""))
            else:
                convo.append({
                    "role": "assistant" if role == "assistant" else "user",
                    "content": str(content or ""),
                })
        if not convo or convo[0]["role"] != "user":
            convo.insert(0, {"role": "user", "content": "Continue."})
        try:
            max_tokens = int(os.environ.get("GREENLINE_MAX_TOKENS") or 4096)
        except ValueError:
            max_tokens = 4096
        payload: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": convo,
        }
        if include_temperature:
            payload["temperature"] = 0
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        return payload

    def _extract_reply_text(self, data: dict) -> str:
        blocks = data.get("content") or []
        texts = [
            str(b.get("text") or "") for b in blocks
            if isinstance(b, dict) and (b.get("type") == "text" or "text" in b)
        ]
        if not texts:
            raise ProviderError("Anthropic returned no text content.")
        return "\n".join(texts)


class AzureOpenAIProvider(OpenAICompatProvider):
    """Azure OpenAI adapter: deployment URL plus api-key header and api-version."""

    DEFAULT_BASE = "https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        *,
        provider_name: str = "azure",
        provider_label: str = "Azure OpenAI",
        require_key: bool = True,
    ):
        if api_key is None:
            api_key = env_api_key_for("azure")
        super().__init__(
            api_key=api_key,
            model=model or os.environ.get("GREENLINE_MODEL") or "gpt-4o-mini",
            base_url=base_url or self.DEFAULT_BASE,
            timeout=timeout,
            provider_name=provider_name,
            provider_label=provider_label,
            require_key=require_key,
        )
        self.api_version = os.environ.get("GREENLINE_AZURE_API_VERSION") or "2024-06-01"

    def _endpoint(self) -> str:
        parts = urlsplit(self.base_url)
        path = parts.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path = f"{path}/chat/completions"
        query = dict(parse_qsl(parts.query, keep_blank_values=True))
        if not query.get("api-version"):
            query["api-version"] = self.api_version
        return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), ""))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    def _payload(
        self, messages: list[dict], *, include_response_format: bool = True,
        include_temperature: bool = True,
    ) -> dict:
        payload: dict = {"messages": messages}
        if include_temperature:
            payload["temperature"] = 0
        if include_response_format:
            payload["response_format"] = {"type": "json_object"}
        return payload


# =========================================================================== factory
def _provider_from_env(pid: str) -> OpenAICompatProvider:
    preset = PROVIDER_PRESETS[pid]
    key = env_api_key_for(pid)
    try:
        config = normalize_connection_config(
            pid,
            api_key=key,
            model=os.environ.get("GREENLINE_MODEL") or str(preset.get("default_model") or ""),
            base_url=os.environ.get("GREENLINE_BASE_URL") or str(preset.get("base_url") or ""),
            timeout=os.environ.get("GREENLINE_TIMEOUT"),
        )
    except ValueError as exc:
        raise ProviderError(str(exc)) from exc
    return build_provider_from_config(config)


def get_provider(name: str | None = None) -> MockProvider | OpenAICompatProvider:
    name = (name or os.environ.get("GREENLINE_PROVIDER") or "mock").strip().lower()
    if name in ("mock", "offline", "demo"):
        return MockProvider()
    if name in ("openai", "openai-compatible", "openai_compat", "live"):
        return OpenAICompatProvider()
    if name in PROVIDER_PRESETS:
        return _provider_from_env(name)
    raise ValueError(f"Unknown GREENLINE_PROVIDER '{name}' (use 'mock' or a supported provider id)")
