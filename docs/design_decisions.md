# Design decisions and assumptions

This note records the choices behind GreenLine and what is deliberately left open. The README is the user-facing document; this file is for reviewers of the prototype.

## Scope and assumptions

- The question is a research question: can a harness show, claim by claim, whether an answer preserves the meaning of its green bond sources? It is not a production compliance tool.
- Documents are English language green bond frameworks, issuance terms, allocation and impact reports, and principles. The checks and lexicons are tuned to that wording.
- Two public sources (IFC and ICMA) plus a fictional, stamped synthetic issuer pack are enough to exercise the pipeline without pretending to be a benchmark.
- The default provider is an offline mock so the demo and tests run with one command and no keys. Live models can be configured through server environment variables or through the browser Connect screen using the user's own API key; environment-driven OpenAI-compatible, Anthropic and Azure adapters are available.
- Every released claim must link to an exact source span and page. If the span cannot be verified, the claim is held as unverifiable instead of being released.

## Claim status semantics

| Status | Meaning |
|---|---|
| `supported` | Core assertion is supported by the cited passage, the quote is verified on the page, and no deterministic check fired |
| `altered` | Core assertion still holds but a change type applies: a non-fatal wording change, a dropped qualifier, an added scope term, or a wrong citation when another retrieved passage supports the claim |
| `contradicted` | The claim conflicts with the cited or retrieved source on a material point (status, number, negation, exception) |
| `unsupported` | The evidence does not address the claim |
| `unverifiable` | Verification could not complete: missing citation, missing or non-verbatim quote, poorly parsed page, checker exception or provider error |

`altered` with severity S1 covers minor wording changes (for example a dropped attribution cue). `altered` with S2 covers changes that could mislead analysis (scope, omission, softened certainty, wrong citation). A contradiction, status upgrade, number mismatch, reversed negation or reliance on an injected instruction is a hard failure and maps to `block_and_escalate` (S3).

## Scoring

- Six weighted dimensions: evidence support 35, numbers and units 20, certainty and status 15, scope and exceptions 15, attribution 5, citation 10.
- Ratings are 0, 0.5 or 1. A dimension that does not apply is removed and the remaining weights are rescaled to 100, so a faithful claim with no numbers can still score 100.
- A score below 60 cannot be released. Score and severity are separate: a claim can score 75 and still be blocked by a hard failure, or score 100 and still be held because its status is `supported` inside an unresolved source conflict.
- The answer takes the worst claim decision, and answer-level findings (omission, source conflict, insufficient check) can hold the answer even when every extracted claim passes.

## Conflicts

- The conflict index compares numeric metrics across documents for the same period and metric (for example 62% versus 54% of 2024 net proceeds allocated to solar).
- A conflict involving a claim forces at least S2 and `hold_for_review` with failure stage `source_conflict`. GreenLine never picks a winning value; a human does.
- If the cited passage contradicts a figure but another retrieved passage supports the claim and matches every figure, the claim is treated as a citation mismatch (held at S2) rather than a substantive contradiction, and the cross-document conflict is still reported.

## Failure stages and remediation

| Stage | When it applies | Owner |
|---|---|---|
| `source_conflict` | Two documents disagree on the same metric | Issuer reporting / disclosure team |
| `parsing` | Page or chunk parsed poorly, or quote offsets could not be located | Data ingestion engineer |
| `retrieval` | Cited passage not retrieved or citation missing | Retrieval owner |
| `generation` | Answer changed meaning relative to its source | Answer-generation owner |
| `checking` | Checker or provider failed, quote unverified | Verification checker owner |

Each unreleased finding gets a due date from `channel.due_days`, a suggested fix from the stage and change type, and a remediation status. Retesting a corrected answer creates a linked run and writes the outcome beside the original finding without rewriting the original decision. Overrides need a reviewer and a written reason of at least 10 characters and are stored in their own table and inside the finding remediation.

## Review and Resolution Desk

- Triage classifies every held or blocked finding into one of four root causes: `cross_document_conflict`, `generation_error`, `checker_failure` or `missing_citation`. The classification is derived from the finding kind, failure stage, citation markers and conflict index so the queue can be rebuilt from SQLite without hidden state.
- A cross-document conflict group key is canonical and direction-independent: sorted `doc_id=value` pairs plus years from both passages and the conflict metric. Citing the Allocation Report or the Impact Report for the same 62% versus 54% disagreement lands in the same group, and recording one resolution links every open finding in that group.
- A resolution is an additive `resolutions` row plus `resolution_links` rows. It stores reviewer, written rationale, timestamp, treatment, root cause, group key, status, authoritative side, `rules.yaml` hash, question, claim text, metric, full case snapshot, affected finding ids, document ids, winner/loser document and value, decision statement, seeded corrected answer, retest run id and before/after diff JSON. Original `findings` rows keep their original decision and result; only the existing remediation retest fields are updated when a retest runs.
- Treatments are `use_a`, `use_b`, `supersede_a`, `supersede_b`, `request_corrected_answer` and `accept_unresolved`. `request_corrected_answer` requires an accepted side (A or B). `accept_unresolved` creates no precedence rule and is stored with status `unresolved`.
- Corrected-answer seeding uses the original run question and accepted evidence: for a conflict it quotes the chosen passage with the verified citation marker; for other findings it uses the scripted scenario's corrected wording when its markers resolve against the retrieved passages, otherwise the primary accepted evidence span or original claim text.
- Resolution memory is a `precedence_rules` row scoped to winner/loser document ids, versions and SHA-256 hashes, metric tags (content stems from the claim, both conflicting passages and metric) and years. `apply_resolution_memory` runs during claim verification on the conflict list. If both document versions and hashes still match and the claim cites the winning side and value, the conflict is marked `resolved_by_review` with the resolution id and removed from scoring holds; a matching future finding is linked with `resolved_by_review` and the run releases if nothing else holds. If a future claim cites the superseded side it stays held and carries a note pointing to the decision. If a pinned document version or hash changes, the rule is deactivated as `expired` and the conflict holds again.
- Product metrics are computed from SQLite on each desk render: average time to resolution in hours, override rate (overridden findings / all findings), conflict recurrence (future findings and runs linked as `resolved_by_review`) and retest pass rate (passed / (passed + failed)), each with raw counts.

## Event log and reproducibility

- Every step emits an event with model and provider names, prompt text, document versions (doc id, sha256, page count) and a payload.
- The rules file hash is stored on every run and evaluation report.
- Ingestion is deterministic, so rebuilding `data/greenline.db` produces the same chunks and offsets.

## Prompt injection

- Text in a document that looks like an instruction to the model is flagged at ingest and stored with `injection_flag`.
- An injected chunk cannot support a released claim. The demo investor note page 2 is quarantined and the pipeline holds any claim that cites it.

## Evaluation

- The dataset builder validates every variant before writing: citation and support chunks must be in the top 8 retrieved passages for the question, claims must be atomic and free of citation markers, labels must satisfy the severity rules, and variants of the same passage stay in one split.
- Labels were authored alongside the passages and are draft quality. A separate read-only second-pass audit checked all 92 variants and corrected three inconsistent labels (see docs/label_audit.md); two dev-split findings also led to checker fixes in certainty comparison and cross-sentence assurance negation. The one test-split severity mismatch found by the audit was deliberately left unfixed so the test split remains untuned, and it is reported as a limitation. The dataset as a whole is small and built by the same author as the checks, so it is a sanity check rather than an unbiased benchmark.
- The flag rule counts altered, contradicted, unsupported and unverifiable (or hold / block decisions) as positives. Hard failures map to block. Missed S2/S3 counts severe items with no flag at all, not items flagged at a lower severity; status accuracy compares predicted and gold status only.
- Mock-mode results demonstrate that the harness runs and that different methods behave as expected on the draft set. They are not accuracy claims.
- Limitations observed while building the dataset are recorded in the item notes and remain in the draft labels. For example, a faithful restatement of the Impact Report's 54% is labelled `supported` S2 because the Allocation Report says 62% and the conflict policy holds it. The remaining test-split mismatch (`test-icma_estimated_impact-attribution_dropped`: predicted altered/Attribution/S1 against a corrected draft label of altered/Attribution+Certainty/S2) is under-rated on severity but correctly flagged; it was not tuned on.

## Live provider path

- Server-environment live mode is resolved by `get_provider()` from `GREENLINE_PROVIDER` (`openai`, `anthropic`, `azure` or a preset id), `GREENLINE_API_KEY` with provider-specific fallbacks (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AZURE_OPENAI_API_KEY`), `GREENLINE_MODEL`, `GREENLINE_BASE_URL` and `GREENLINE_TIMEOUT`.
- Shared prompts, JSON parsing and validation run through three adapters:
  - `OpenAICompatProvider`: JSON-mode chat completions used for grounded generation, semantic comparison and omission checks. If an endpoint rejects `response_format` or `temperature`, the client retries without the rejected parameter so local and OpenAI-compatible providers with narrower parameter support still work.
  - `AnthropicProvider`: native Messages API (`/v1/messages`, `x-api-key`, `anthropic-version`, top-level `system`, `max_tokens`).
  - `AzureOpenAIProvider`: deployment-based chat completions URL with `api-version`, `api-key` header and no `model` field in the request body. The deployment name can be derived from the URL when the model field is blank.
- Provider presets are static, credential-free metadata: OpenAI, Anthropic, Azure OpenAI, Google Gemini's OpenAI-compatible endpoint, OpenRouter, Groq, DeepSeek, Mistral, xAI, Together, Perplexity, Fireworks, Ollama, LM Studio and custom OpenAI-compatible endpoints. Hosted presets require a key; local presets allow an empty key; custom endpoints require a model and base URL. Base URLs must be http/https, must not embed credentials, secret query parameters, fragments or spaces. Timeouts must be between 5 and 300 seconds.
- `tests/test_live_provider.py` starts a local OpenAI-compatible stub HTTP server and verifies the full live path without calling a real model: request shape, bearer auth header, response parsing for all three call types, one retry after invalid JSON, held claims when the comparator or generator is unavailable, model names in the event log, API keys absent from the SQLite file and logged payloads, and a live-mode evaluation report that carries the live disclaimer. `tests/test_provider_connect.py` covers the presets, validation, Anthropic and Azure adapters and response-format fallback against local stubs.
- No live-model accuracy, latency or cost result is reported: no API key was configured in the build environment. Running `scripts/run_eval.py` with a real provider key writes a separate report under `data/eval/live/` and its own database so the committed mock-mode report is untouched.

## Browser model connections (Connect screen)

- `/connect` lets a user choose a provider preset or custom endpoint, edit model, base URL and timeout, and supply an API key. The browser mock action (`/connect/mock`) forces offline mock mode for that browser; `/connect/disconnect` clears both browser overrides and reverts to the server default.
- Keys are held only in a server-side, thread-safe in-memory `ConnectionStore` (`greenline/connections.py`). The browser receives only an opaque random token in an HttpOnly, SameSite=Lax cookie (`greenline_connection`), marked `Secure` on HTTPS or when `GREENLINE_COOKIE_SECURE=1`. The key never appears in cookies, HTML, flash messages, SQLite, events, logs or reports; provider errors are redacted before being flashed.
- Connection records expire after `GREENLINE_CONNECTION_TTL` seconds (default 12 hours, minimum 60). The store has a fixed maximum entry count with least-recently-used eviction. Saving a replacement connection creates the new token before deleting the old one, and a blank key field for the same provider keeps the existing key while rotating the token.
- Request provider resolution order: browser mock override first, then the opaque browser connection token, then the existing environment/mock `get_provider()` path. `/ask`, `/retest/<run_id>` and `/review/resolution/<id>/retest` all use this same request-time resolution, so a connected model drives generation, semantic comparison and omission checks while preserving exact-span validation and hold/block decisions.
- Connection responses send `Cache-Control: no-store`. The home header shows a status pill linked to Connect: live provider/model, live key missing, or mock mode with an optional browser override note.
- Prototype deployment caveats: process-memory sessions are forgotten on restart and are per worker, so multiple workers need sticky sessions or a single worker. Local endpoint presets run on the server host, not the user's machine. HTTPS and a non-debug deployment are expected before exposing this on a public host.

## Contradictions

- A claim is `contradicted` when the semantic comparator returns `contradicts` (different status, reversed negation/exception, different figure or opposite meaning) or any hard-fail deterministic check fires (`number_mismatch`, `status_upgrade`, `exception_reversed`, `negation_reversed`, `injection_instruction`). Contradiction status maps to S3 and `block_and_escalate` regardless of score.
- When the cited passage contradicts a figure but another retrieved passage supports the claim and matches every figure, the combined pipeline treats it as a citation mismatch (`altered`, S2, held) rather than a substantive contradiction and still reports the cross-document conflict. A claim that matches one document inside an unresolved cross-document conflict is held at S2 without being labelled contradicted.
- `docs/contradiction_analysis.md` reports the draft-dataset contradiction population (27 of 92 items, all S3 hard fails) and per-method behavior in mock mode. Those numbers are draft-labelled demonstrations, not accuracy claims.

## Known limitations and next steps

- Cross-document conflicts are never resolved silently by the pipeline. Resolution requires a named reviewer, a written rationale and an explicit treatment; any precedence memory created from that decision is scoped to pinned document versions and hashes and expires when they change.
- Lexicon-based checks are conservative and English-only; broader coverage would need more varied documents and independently reviewed labels.
- The mock comparator handles a fixed set of relation patterns. Live-model comparative results are not included.
- Chunking is heading and paragraph aware but not table-aware at the cell level; table text is preserved as context.
- Retrieval is BM25 only; hybrid or embedding retrieval is left as a configurable extension.
- The UI is server-rendered Flask with Tailwind from a CDN; it is a prototype, not a hardened deployment.
- Browser-supplied API keys are process-memory session state, not a multi-tenant secret store: they are lost on restart, require single-worker or sticky-session routing, and are intended for a local or trusted hosted prototype. There is no rate limiting or per-user quota, no encryption at rest because keys are never written at rest, and no protection against a server operator inspecting process memory.
