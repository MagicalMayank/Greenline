# Design decisions and assumptions

This note records the choices behind GreenLine and what is deliberately left open. The README is the user-facing document; this file is for reviewers of the prototype.

## Scope and assumptions

- The question is a research question: can a harness show, claim by claim, whether an answer preserves the meaning of its green bond sources? It is not a production compliance tool.
- Documents are English language green bond frameworks, issuance terms, allocation and impact reports, and principles. The checks and lexicons are tuned to that wording.
- Two public sources (IFC and ICMA) plus a fictional, stamped synthetic issuer pack are enough to exercise the pipeline without pretending to be a benchmark.
- The default provider is an offline mock so the demo and tests run with one command and no keys. A single OpenAI-compatible provider interface supports live models through environment variables only.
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

- The single live provider is `OpenAICompatProvider`: one JSON-mode chat completions client used for grounded generation, semantic comparison and omission checks. `get_provider()` reads `GREENLINE_PROVIDER`, `GREENLINE_API_KEY` (or `OPENAI_API_KEY`), `GREENLINE_MODEL`, `GREENLINE_BASE_URL` and `GREENLINE_TIMEOUT` from the environment.
- `tests/test_live_provider.py` starts a local OpenAI-compatible stub HTTP server and verifies the full live path without calling a real model: request shape, bearer auth header, response parsing for all three call types, one retry after invalid JSON, held claims when the comparator or generator is unavailable, model names in the event log, API keys absent from the SQLite file and logged payloads, and a live-mode evaluation report that carries the live disclaimer.
- No live-model accuracy, latency or cost result is reported: no API key was configured in the build environment. Running `scripts/run_eval.py` with a real provider key writes a separate report under `data/eval/live/` and its own database so the committed mock-mode report is untouched.

## Known limitations and next steps

- Lexicon-based checks are conservative and English-only; broader coverage would need more varied documents and independently reviewed labels.
- The mock comparator handles a fixed set of relation patterns. Live-model comparative results are not included.
- Chunking is heading and paragraph aware but not table-aware at the cell level; table text is preserved as context.
- Retrieval is BM25 only; hybrid or embedding retrieval is left as a configurable extension.
- The UI is server-rendered Flask with Tailwind from a CDN; it is a prototype, not a hardened deployment.
