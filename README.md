# GreenLine

**Proof-of-work verification for answers generated from green bond documents.**

GreenLine asks a question against a small library of green bond documents, generates an answer with page citations, splits that answer into atomic claims, aligns every claim to its source span, and then shows, claim by claim: what was claimed, what the source says, how they differ, how much it matters, and what happens next.

The prototype is a verification harness, not a product. It **does not establish accuracy on other documents, issuers, domains or live models**. Results in mock mode are scripted demonstrations of the pipeline and evaluation harness, not evidence of model quality.

---

## Quick start

Requires Python 3.10+.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# One command: builds the database if needed, runs the demo, retests the trap answers
python run_demo.py --fresh
```

On macOS or Linux use `source .venv/bin/activate` and `python run_demo.py --fresh`.

Mock mode is the default and needs no API key. To open the screens:

```powershell
python app.py
# then open http://127.0.0.1:5000
```

To bring your own model, open **Connect** (`/connect`), pick a provider preset or custom OpenAI-compatible endpoint, enter your API key and save. The key is held only in server process memory for this browser session; it is never written to SQLite, events, logs, reports, cookies or rendered HTML. Mock mode remains the default, and a browser can force mock mode from the same screen. Server-environment live configuration and the Connect screen are both supported.

| Command | What it does |
|---|---|
| `python run_demo.py --fresh` | Ingests the 8 documents, runs all 5 scripted scenarios, checks every expected decision, retests the corrected answers |
| `python app.py` | Starts the Flask UI (Ask, Evidence, Findings, Review & Resolution Desk, Connect, Evaluation) |
| `python scripts/run_eval.py` | Runs the three evaluation methods on the draft-labelled dataset and writes `data/eval/report.json` and `report.md` |
| `python scripts/run_eval.py --rebuild` | Rebuilds the draft dataset from `greenline/eval_dataset.py` first |
| `python scripts/build_synthetic_pack.py` | Regenerates the fictional Solfield pack (every page stamped SYNTHETIC) |
| `python scripts/check_data_integrity.py` | Re-hashes the real PDFs, checks URLs and access dates, confirms every synthetic page is stamped |
| `python scripts/fetch_real_docs.py --manifest-only` | Hashes PDFs you downloaded manually and rewrites `data/sources_real.json` |
| `python -m pytest tests -q` | Runs the test suite |

---

## Five-minute demo script

1. **`python run_demo.py --fresh`** (about 30 seconds). It creates `data/greenline.db`, ingests 3 public documents and 5 synthetic Solfield PDFs, and runs five scenarios. Every scenario prints its run id, per-claim status, severity, decision, score, change types and failure stage.

2. **Scenario 1, the trap: "How does Solfield intend to use the proceeds of its green bonds?"** The scripted answer says *"Solfield has allocated the net proceeds..."* while the framework says *"Solfield intends to allocate..."*. GreenLine reports `contradicted`, severity S3, decision `block_and_escalate`, failure stage `generation`, with change types Certainty and Status. It then retests a corrected answer and the new run is `supported`, S0, `release` (score 100.0); the original finding is marked `retest_passed` with a link to the new run while the original decision stays on record.

3. **Scenario 2, conflicting documents: "What share of net proceeds was allocated to solar projects in 2024?"** The Allocation Report says 62%; the Impact Report says 54%. GreenLine does not pick one. Both spans are shown side by side, the conflict is recorded, and the run is `hold_for_review` (S2, stage `source_conflict`). The corrected answer that uses 54% and adds the avoided-emissions figure still holds because the 54% versus 62% conflict remains.

4. **Scenario 3, committed versus disbursed** (faithful, released). **Scenario 4, the rooftop exclusion** (faithful, released, with the exclusion sentence as the exact cited span). **Scenario 5, a two-part question** where the answer omits the avoided-emissions figure: an answer-level omission finding holds the run; the corrected two-part answer clears the omission but still holds on the source conflict.

5. **Open the UI** with `python app.py`:
   - **Ask** (`/ask`): ask a question, see the answer with a colored status chip per claim, the score, severity and decision. The scripted mock scenarios are listed as buttons.
   - **Evidence** (`/evidence`): claim on the left, the source page on the right, the supporting span highlighted at its exact character offsets, a differences table, definitions, footnotes and exceptions found in the same document, and conflict cards when documents disagree.
   - **Findings** (`/findings`): the register filterable by severity, change type, failure stage, status, decision and latest run only. Every row carries the suggested fix, owner, due date and retest result. A reviewer override requires a name and a written reason of at least 10 characters.
   - **Connect** (`/connect`): pick from provider presets (OpenAI, Anthropic, Azure OpenAI, Google Gemini, OpenRouter, Groq, DeepSeek, Mistral, xAI, Together, Perplexity, Fireworks, Ollama, LM Studio or a custom OpenAI-compatible endpoint), edit the model, base URL and timeout, and enter an API key. Save to use that provider for Ask, Retest and Review Desk retests in this browser session; test the connection; disconnect; or force mock mode for this browser. The header pill shows the active model and links back to Connect. The screen explains that keys live in server memory only and includes deployment caveats.
   - **Review & Resolution Desk** (`/review`): held and blocked findings grouped by root cause (cross-document conflict, generation error, checker failure, missing citation). Duplicate conflicts share one case. The side-by-side view shows the claim, both passages, page numbers, document dates, as-of dates and document hashes; the reviewer records a treatment, written rationale, reviewer name, timestamp, rules hash and documents involved. A corrected answer is seeded from the original question and accepted evidence, retested in a new run linked to the original finding, and shown as a before/after diff. Conflict resolutions create scoped source-precedence rules so matching future conflicts are marked resolved-by-review with a link to the decision. The screen also reports time to resolution, override rate, conflict recurrence and retest pass rate with raw counts.
   - **Evaluation** (`/evaluation`): the latest evaluation report with precision, recall, false alarms, missed S2/S3, review rate and status accuracy, each with raw counts beside the percentage, plus per split, per change type and per severity breakdowns and links to every miss.

6. **Run the evaluation** with `python scripts/run_eval.py --rebuild` and refresh `/evaluation`. The output is labelled as a draft-labelled, mock-mode demonstration.

What to look for: every released claim links to an exact span and page; the trap is caught, rated and blocked; the corrected answer is retested and released; conflicting documents are shown as a conflict and held, never silently resolved; a human resolution with written rationale is audited, linked to every affected duplicate finding, and reused only inside its scoped precedence rule.

---

## Screens

| Screen | Route | Purpose |
|---|---|---|
| Ask | `/`, `/ask` | Question form, generated answer with per-claim colored status (supported, altered, contradicted, unsupported, unverifiable), score, severity, decision, failure stage and remediation |
| Evidence | `/evidence` | Claim and source page side by side, highlighted exact span, differences by change type, source cards for definitions, footnotes and exceptions, conflict cards, retest box |
| Findings | `/findings`, `/findings/<id>/override` | Filterable register of claim and answer-level findings with remediation, retest results and audited overrides |
| Connect | `/connect`, `/connect/test`, `/connect/mock`, `/connect/disconnect` | Provider preset form, browser-session live connection, connection test, disconnect and mock-mode override |
| Review & Resolution Desk | `/review`, `/review/case/<finding>`, `/review/resolution/<id>` | Triage queue grouped by root cause and duplicate conflict group; side-by-side resolution with audit fields; corrected-answer retest with before/after diff; scoped source-precedence memory; product metrics |
| Evaluation | `/evaluation` | Evaluation report by method, split, change type and severity, misses and false alarms, item explorer |

The home page uses the reference layout: black top bar with Modules, Comparison, Analytics, Review and Evaluation on the left, the GreenLine logo with a yellow square mark centered, two round icon buttons on the right, a bright yellow hero with the green pill badge, the serif headline "Green Bond Intelligence, Engineered for Proof.", a stats row and a green illustration panel.

---

## How the pipeline works

```
 question
    |
    v
 [ingest / chunk]  PDF -> pages (quality, flags) -> heading-aware chunks with exact offsets
    |
    v
 [retrieve]        BM25 over chunks -> top-k passages with citation markers [S1]..[Sk]
    |
    v
 [generate]        provider answers from passages only; every sentence cited
    |
    v
 [split claims]    atomic claims + citation markers, no markers leaked into claim text
    |
    v
 [align]           claim -> best sentence in the cited chunk -> exact evidence span in the page
    |
    v
 [check]           semantic comparator (relation, quotes, difference summary)
                   + deterministic checks (numbers, units, dates, certainty, status, scope,
                     negation/exceptions, attribution, time, omissions)
                   + answer-level omissions against question + retrieved evidence
                   + cross-document conflict index
    |
    v
 [score]           0 / 0.5 / 1 per dimension, N/A removed and weights rescaled to 100
    |
    v
 [rate + decide]   status -> severity -> decision; every claim and answer finding gets
                   failure stage, suggested fix, owner, due date
    |
    v
 [log]             every step written to events with model, prompt, doc versions, payload
```

### Ingestion and citation integrity

- PDFs are parsed with PyMuPDF. Every page records its quality score and flags (`low_text`, `scanned`, `garbled`, `has_tables`, `injection_suspected` and others).
- Chunks preserve page number, heading, table context, document date and exact `(char_start, char_end)` offsets into the page text. Quotes can therefore be verified against the page text, not just against a chunk.
- Synthetic document pages carry the SYNTHETIC stamp; the manifest marks them `synthetic: true`.
- Text that looks like an instruction to the model (for example "ignore previous instructions") is quarantined at ingest and can never support a released claim.
- A cited page with quality below `pipeline.min_citation_page_quality` (0.5 by default) is unclear evidence and is held at the `parsing` stage, never passed silently.

### Claim model

- Statuses: `supported`, `altered`, `contradicted`, `unsupported`, `unverifiable`.
- Change types: `Certainty`, `Status`, `Number or unit`, `Scope`, `Exception or negation`, `Attribution`, `Time`, `Omission`, `Citation mismatch`.
- `supported` means the cited passage supports the claim as written and no check fired.
- `altered` means the core assertion holds but a change type applies (for example a dropped hedge, added scope, softened figure or wrong citation where another retrieved passage supports the claim).
- `contradicted` means the claim conflicts with the source.
- `unsupported` means the retrieved evidence does not address the claim.
- `unverifiable` means the evidence could not be checked: missing citation, missing or unclear quote, low-quality page, checker error or provider failure.

### Scoring

Weights live in `greenline/rules.yaml` under `scoring.dimensions`. Each applicable dimension is rated 1 (preserved), 0.5 (partly) or 0 (not preserved).

| Dimension | Weight | What it checks |
|---|---:|---|
| Evidence supports the core assertion | 35 | Semantic comparator relation and verified quotes |
| Numbers, units and dates match | 20 | Figures, units, currencies, dates and periods |
| Certainty and status are preserved | 15 | Modal strength and committed / allocated / disbursed status |
| Scope and exceptions are preserved | 15 | Geography, project scope, limits, exclusions, negations |
| Attribution is preserved | 5 | Estimates, preliminary or ex-ante framing, overclaims of verification |
| Citation points to the right passage | 10 | Cited passage exists, was retrieved and supports the claim |

Dimensions that do not apply are removed and the remaining weights are rescaled so a clean claim scores 100. A score below 60 cannot be released.

Hard failures fail the claim regardless of score: any contradiction, material numerical error, status upgrade, reversed negation or exception, or reliance on an injected instruction. The answer takes the worst claim decision, and answer-level omission findings can hold or block an answer even when every extracted claim passes.

### Severity and decisions

Severity is kept separate from the score. The highest applicable severity wins.

| Severity | Meaning | Decision | Default due |
|---|---|---|---|
| S0 | Meaning preserved; released and logged | `release` | now |
| S1 | Minor drift; released with a warning | `release_with_warning` | 3 days |
| S2 | Could mislead analysis; held for human review | `hold_for_review` | 5 days |
| S3 | Could affect investment, compliance or customers; blocked and escalated | `block_and_escalate` | 2 days |

- Model failure stages: `source_conflict`, `parsing`, `retrieval`, `generation`, `checking`.
- Every unreleased finding carries a suggested fix (by stage and change type), an owner (by stage) and a due date.
- A checker or provider failure, or unclear evidence, holds the claim. It never passes silently.
- A reviewer override is accepted only with a reviewer name and a written reason of at least 10 characters. It is stored in an overrides table and in the finding remediation, keeping the original decision for audit and recalculating the run decision.
- Retesting a corrected answer creates a new run linked with `retest_of`. The original finding records `retest_passed` or `retest_failed`, the retest run id and a snippet of the retested claim; the original decision is preserved.
- The hash of `rules.yaml` is stored with every run and report.

### Event log

Every pipeline step writes an event row with run id, step name, timestamp, model/provider, prompt text, document versions (id, sha256, page count) and a JSON payload. Events power the step-by-step explanation and make runs reproducible.

### Review and Resolution Desk

- **Triage queue.** Held (`hold_for_review`) and blocked (`block_and_escalate`) findings are grouped under four root causes: cross-document conflict, generation error, checker failure and missing citation. Duplicate conflicts (for example 62% Allocation Report versus 54% Impact Report) share a canonical group key and one case, so one resolution settles every affected finding.
- **Side-by-side resolution.** The reviewer sees the claim, both conflicting passages with highlighted exact spans, page numbers, document dates, as-of dates, document IDs, versions and SHA-256 hashes. The treatments are: use document A, use document B, mark document A superseded by B, mark document B superseded by A, request a corrected answer from accepted evidence, or accept as unresolved.
- **Audit record.** Every resolution requires a reviewer name and a written rationale of at least 10 characters. A separate `resolutions` record stores the reviewer, timestamp, rules hash, treatment, root cause, affected finding ids, document ids, winning and losing values, and the decision statement. Original findings and their decisions are never rewritten; links live in `resolution_links`.
- **Corrected answer and retest.** A corrected answer is seeded from the original question and accepted evidence, then retested in a new run linked to the original finding. The resolution screen shows a before/after diff with original and corrected claim text, status, score, severity, decision, rationale and exact evidence spans.
- **Resolution memory.** A conflict resolution stores an active `precedence_rules` row scoped to the winning and losing document versions and hashes, metric tags and year. Future runs citing the same conflict from the winning document are marked resolved-by-review, release through the rule, and link to the decision instead of re-opening the hold. Citing the superseded document still holds and carries a note pointing to the resolution. A changed document version or hash expires the rule rather than applying it silently. Accepting as unresolved creates no precedence rule.
- **Product metrics.** The desk reports time to resolution (average hours from earliest held finding to resolution), override rate (overridden findings / all findings), conflict recurrence (future findings marked resolved-by-review) and retest pass rate (passed / retested), each beside its raw counts.

---

## Data provenance

### Public documents (real)

Downloaded on **2026-12-21** from the publishers. URLs, hashes and access dates are recorded in `data/sources_real.json`.

| Id | Title | URL | SHA-256 |
|---|---|---|---|
| `ifc_framework_2023` | IFC Green Bond Framework (December 2022) | https://www.ifc.org/content/dam/ifc/doc/2023/IFC-Green-Bond-Framework-Jan-2023.pdf | `b55cd61192106a03b08a08e43c85b400a5f7882f136423fef42dcfd6690ff137` |
| `ifc_impact_report_fy17` | IFC Green Bond Impact Report, Financial Year 2017 | https://www.ifc.org/content/dam/ifc/doc/mgrt/201710-ifc-green-bond-impact-report-fy17-v2.pdf | `4ea08a59e37d0d73e190aa90ad7584130ad7d3cf5267647d4fba09219c3479f2` |
| `icma_gbp_2022` | Green Bond Principles (June 2021 with June 2022 Appendix 1), ICMA | https://www.icmagroup.org/assets/documents/Sustainable-finance/2022-updates/Green-Bond-Principles_June-2022-280622.pdf | `fa6fc6bacfb41851222977bfe8cf7db494e5c2e672cf2042124456f510967fcc` |

### Fictional issuer pack (SYNTHETIC)

`Solfield Energy plc` is fictional. The five PDFs in `data/synthetic/` are generated by `scripts/build_synthetic_pack.py`, every page carries a SYNTHETIC stamp, and `data/sources_synthetic.json` marks them `synthetic: true`. They exist to plant known traps:

| Document | Trap |
|---|---|
| `solfield_framework_2023` | "intends to allocate" versus "has allocated"; "at least 75%" target; exclusions (rooftop solar excluded; no refinancing of operational fossil assets); "does not intend to allocate to nuclear" |
| `solfield_issuance_2024` | EUR 500 million notes, conditions, commitment versus allocation, limited assurance |
| `solfield_allocation_2024` | as-of date 31 December 2024; EUR 310 million allocated, 62% to solar; EUR 310 million disbursed; EUR 0 million "remained committed but undisbursed"; EUR 190 million unallocated; limited assurance |
| `solfield_impact_2024` | 54% to solar (conflicts with the Allocation Report's 62%); 212,000 tonnes CO2e labelled "estimated"; scanned low-quality page 3; footnote and methodology qualifiers |
| `solfield_investor_note_2025` | unofficial investor note whose page 2 contains a prompt injection, quarantined at ingest |

### If a public document cannot be downloaded

1. Download the PDF from the URL above in a browser.
2. Save it under `data/real/` using the file name from `data/sources_real.json` (`ifc_green_bond_framework_2023.pdf`, `ifc_green_bond_impact_report_fy17.pdf`, `icma_green_bond_principles_2022.pdf`).
3. Run `python scripts/fetch_real_docs.py --manifest-only` to hash the local files and rewrite the manifest with their real SHA-256.
4. Run `python scripts/check_data_integrity.py` to confirm.

The app and demo only require the database to have been ingested; `python run_demo.py --fresh` or `python -m greenline.ingest` ingest every manifest entry whose file exists.

---

## Evaluation

`python scripts/run_eval.py --rebuild` builds and evaluates a draft-labelled dataset of **92 atomic claims** in 27 variant groups: 46 dev and 46 test. Groups keep all variants of the same passage in the same split. 28 items are faithful restatements, 25 are natural errors and 39 are planted changes covering every change type (Certainty 8, Status 4, Number or unit 17, Scope 13, Exception or negation 6, Attribution 8, Time 6, Omission 6, Citation mismatch 4).

Labels are **draft-generated and unverified**. They were authored with the passages, are marked `verified: false` and `label_origin: "draft-generated"`, and must not be quoted as ground truth. A separate read-only second-pass audit checked all 92 variants against the cited passages and corrected three inconsistent draft labels (certainty band for "will publish" rewritten as "publishes"; reversed assurance negation "have not been assured" rewritten as "verified"; and a dropped "aiming to" hedge with "estimated" rewritten as "actual"). This is not human expert review; details and remaining disagreements are in `docs/label_audit.md`. Dev was used while debugging checks; no check was changed for the remaining test-split severity mismatch noted below.

Three methods are compared on identical items and retrieval:

| Method | What it does |
|---|---|
| Citation existence only | Flags only when the citation is missing or does not resolve to a retrieved passage; never reads the claim |
| Single model judge | One provider call sends the claim and cited passage and asks for a relation, quotes, change types and severity; no deterministic checks and no cross-document index |
| GreenLine combined checks | Full pipeline: alignment, semantic comparator, deterministic checks, answer-level omissions and the conflict index |

Flagging rule: a claim is flagged when its status is `altered`, `contradicted`, `unsupported` or `unverifiable`, or its decision is `hold_for_review` or `block_and_escalate` (see `evaluation` in `rules.yaml`). Gold decisions map from the draft label severity, with hard failures mapped to block. Metrics reported with raw counts: TP/FP/TN/FN, precision, recall, false-alarm rate on supported claims, missed S2/S3 out of severe items, review rate, status accuracy, average milliseconds, and per change type and severity breakdowns. Status accuracy requires the predicted status to equal the gold status. Missed S2/S3 counts severe items that receive no flag at all; it does not count an item that is flagged but rated at a lower severity than its draft label. Missed items and false alarms are listed and linked on `/evaluation`.

### Current mock-mode results (report #4, 2026-12-21)

These numbers come from the deterministic mock provider. They demonstrate the harness and are **not accuracy claims about a live model or other data**.

| Method | Precision | Recall | False alarms | Missed S2/S3 | Review rate | Status accuracy |
|---|---|---|---|---|---|---|
| Citation existence only | 100.0% (2/2) | 3.1% (2/65) | 0.0% (0/27) | 59/61 | 2.2% (2/92) | 33.7% (31/92) |
| Single model judge | 100.0% (31/31) | 47.7% (31/65) | 0.0% (0/27) | 30/61 | 33.7% (31/92) | 62.0% (57/92) |
| GreenLine combined checks | 100.0% (65/65) | 100.0% (65/65) | 0.0% (0/27) | 0/61 | 70.7% (65/92) | 100.0% (92/92) |

The test split (46 items: 33 positives, 13 negatives) has citation existence TP 1, FN 32; single judge TP 15, FN 18; combined TP 33, FN 0. The combined run has zero false alarms on this slice at the cost of holding 71.7% (33/46) of items for review. One test-split variant (`test-icma_estimated_impact-attribution_dropped`) is predicted as `altered` with Attribution at S1 while its corrected draft label is `altered` with Attribution and Certainty at S2; the flag is right but the severity is under-rated. That gap was left untouched rather than tuning checks on the test split, and the flag-level metrics above do not measure severity agreement. The dataset is small, draft-labelled and built alongside the checks, so these numbers say nothing about unseen documents.

Live-model accuracy is **not** reported here: no API key was configured in the build environment, so live-model numbers have not been measured. The live client paths are exercised end to end against local stub servers: `tests/test_live_provider.py` covers the environment-driven OpenAI-compatible client (generation, comparator, omission check, invalid-JSON retry, outage holds and a live-mode evaluation report carrying the live disclaimer), and `tests/test_provider_connect.py` / `tests/test_connect_ui.py` cover provider presets, native Anthropic Messages and Azure OpenAI adapters, response-format fallback, the Connect screen and browser-session connections for Ask, Retest and Review Desk retests. API keys are read from the environment or held in server process memory only and are never stored in the database, events, logs, cookies, reports or rendered HTML.

To produce a live report on the draft dataset with your own key, keep it in a separate database and output directory so the mock-mode report above is not overwritten:

```powershell
$env:GREENLINE_PROVIDER = "openai"
$env:GREENLINE_API_KEY = "your-key-here"      # never commit this
python scripts/run_eval.py --rebuild --db data/greenline_live.db --out data/eval/live
```

On macOS or Linux use `export` instead of `$env:`. The resulting `data/eval/live/report.md` carries the live disclaimer and must be read as one run on 92 draft-labelled items, not as a general accuracy claim.

---

## Configuration and model providers

- Default: `GREENLINE_PROVIDER=mock`, no network, no keys. Answers for demo questions come from `greenline/demo_scripts.py` fixtures; the mock comparator is deterministic.
- Server-environment live mode: `GREENLINE_PROVIDER` set to `openai`, `anthropic`, `azure` or a preset id, with `GREENLINE_API_KEY` (or provider-specific `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AZURE_OPENAI_API_KEY`), optionally `GREENLINE_MODEL`, `GREENLINE_BASE_URL`, `GREENLINE_TIMEOUT` (5 to 300 seconds). OpenAI-compatible presets and custom endpoints use the chat completions path; Anthropic and Azure use their native adapters.
- Browser-session live mode: open `/connect`, select a provider preset or custom endpoint, enter the model, base URL, timeout and API key, and save. The server keeps the connection record in process memory keyed by an opaque random token; the browser receives only that token in an HttpOnly, SameSite=Lax cookie (`greenline_connection`, plus `Secure` on HTTPS or when `GREENLINE_COOKIE_SECURE=1`). The API key is never placed in a cookie, template, flash message, SQLite row, event, log or report.
- Session connections expire after `GREENLINE_CONNECTION_TTL` seconds (default 12 hours, minimum 60) and the store has a fixed entry cap with least-recently-used eviction. Restarting the server forgets all browser connections; disconnect or the browser mock-mode action clears the token. A blank key field while updating the same provider keeps the existing session key and rotates the opaque token.
- Browser mock override: `/connect/mock` sets a non-secret `greenline_use_mock` HttpOnly cookie so a browser can force offline mock mode even when the server environment asks for a live model. `/connect/disconnect` clears both browser overrides and returns to the server default.
- Deployment caveats: these are server-process credentials, so use HTTPS in production, do not enable debug mode publicly, and run a single worker or configure sticky sessions when multiple workers are used (otherwise a token created on one worker is unknown to another). Local endpoint presets such as Ollama and LM Studio are resolved on the server host, not on the user's machine. Connection responses send `Cache-Control: no-store`.
- All provider paths still produce the same per-claim evidence checks, hold rules and block decisions; connecting a model does not bypass exact-span validation, and live-model accuracy on this dataset has not been measured.
- API keys are never written to the database, events, logs or reports. Other settings: `GREENLINE_DB`, `GREENLINE_RULES`, `GREENLINE_HOST`, `GREENLINE_PORT`, `GREENLINE_DEBUG`, `GREENLINE_SECRET`, `GREENLINE_CONNECTION_TTL`, `GREENLINE_COOKIE_SECURE`, `GREENLINE_TIMEOUT`.
- All tunable rules (weights, thresholds, severity bands, decisions, owners, due days, suggested fixes, lexicons, evaluation policy) are in the single readable file `greenline/rules.yaml`.

---

## Repository layout

```
app.py                       Flask app (Ask, Evidence, Findings, Review & Resolution Desk, Connect, Evaluation)
run_demo.py                  One-command mock-mode demo
greenline/
  config.py                  rules loading, hashing, text and stem helpers
  rules.yaml                 single configuration file for scoring, severity, remediation, lexicons
  schemas.py                 Pydantic models for docs, chunks, claims, runs, findings, evaluation
  ingest.py                  PDF parsing, page quality flags, heading-aware chunking, injection quarantine
  retrieve.py                BM25 retriever
  connections.py             thread-safe in-memory browser connection store (TTL, cap, eviction)
  llm.py                     provider presets, mock provider, OpenAI-compatible / Anthropic / Azure adapters, config validation
  prompts.py                 prompt templates (grounded answer, comparator, omissions)
  claims.py                  answer -> atomic cited claims
  demo_scripts.py            scripted mock scenarios and fixture answers
  signals.py                 quantities, dates, modality, status, negation, scope, attribution, time extractors
  align.py                   sentence window selection and exact offsets
  checks.py                  deterministic checks
  conflicts.py               cross-document conflict index
  scoring.py                 dimension ratings, weighted score, severity, decision, remediation
  pipeline.py                end-to-end run, answer-level omissions, retesting, event log
  review.py                  triage root causes, conflict grouping, resolutions, corrected-answer retest diff, scoped precedence memory, product metrics
  db.py                      SQLite schema, persistence, overrides, resolutions, precedence rules, evaluation reports
  eval_dataset.py            27 variant groups -> 92 draft-labelled items with validation
  eval_runner.py             three evaluation methods, metrics, Markdown report
scripts/
  fetch_real_docs.py         download public PDFs, record provenance
  build_synthetic_pack.py    generate the Solfield synthetic PDFs
  check_data_integrity.py    verify hashes, URLs, access dates and SYNTHETIC stamps
  build_eval_dataset.py      build data/eval/dataset.json
  run_eval.py                run evaluation and write reports
templates/                   Tailwind templates for the screens (including connect.html)
tests/                       Stage 1 to 6 tests, provider/connection tests and live-provider stub-server tests
.github/workflows/ci.yml     runs pytest and the data integrity check on push
data/
  real/                      public PDFs (IFC, ICMA)
  synthetic/                 fictional Solfield PDFs, every page stamped SYNTHETIC
  sources_real.json          URLs, access dates, SHA-256
  sources_synthetic.json     synthetic marking and metadata
  eval/                      draft dataset, report.json, report.md
docs/
  design_decisions.md        assumptions, status semantics, conflict policy, live connections, limitations
  label_audit.md             second-pass audit of all 92 draft labels and how findings were handled
  contradiction_analysis.md  data-driven analysis of contradicted claims and method behavior
  live_model_connection_log.md  build log for browser-session live model connections
  demo_run.txt               captured output of python run_demo.py --fresh in mock mode
```

`data/greenline.db` is local runtime state and is not committed. It is created by `python run_demo.py --fresh`, `python -m greenline.ingest` or on first app start.

---

## Tests

```powershell
python -m pytest tests -q
```

The suite covers ingestion and exact offsets, page quality flags, synthetic stamping and injection detection; retrieval; scoring rules, N/A rescaling, hard failures, contradiction, severity and decisions; missing evidence, checker errors, provider failure, unverifiable quotes, low-quality cited pages and prompt injection; alignment and every deterministic check; conflict holds, omissions, retest, override validation and audit; all four original screens plus the Review & Resolution Desk, including root-cause triage, duplicate conflict grouping, every resolution treatment, required rationale and audit fields, seeded corrected-answer retests and before/after diffs, original-finding immutability, scoped precedence memory, rule expiry on document version changes and the four product metrics; dataset validation, draft labels, split isolation, metric math and report persistence; the live OpenAI-compatible client path against a local stub server (`tests/test_live_provider.py`); provider presets, native Anthropic and Azure adapters, response-format fallback and environment key resolution (`tests/test_provider_connect.py`); the in-memory connection store TTL, cap and eviction (`tests/test_connections.py`); and the Connect screen, cookie/security flags, connection test, mock override, disconnect and browser-session Ask/Retest/Review-retest flows (`tests/test_connect_ui.py`). GitHub Actions runs the same suite and `scripts/check_data_integrity.py` on every push to `main` (`.github/workflows/ci.yml`).

---

## Limitations and responsible use

- This is a research prototype on a small document set. It **does not establish accuracy on other documents, issuers, domains or models**.
- Evaluation labels are draft-generated by the builder and unverified by a human domain expert. A second-pass audit corrected three inconsistent labels and two dev-split checker gaps; one test-split severity mismatch remains reported and untuned. Results in mock mode are demonstrations of the harness only.
- BM25 retrieval and the deterministic checks rely on lexicons and patterns tuned to English green bond wording; paraphrases outside those patterns can be missed.
- The mock provider is intentionally simple. The live client paths are tested over HTTP against local stub servers (OpenAI-compatible including response-format fallback, native Anthropic Messages and Azure OpenAI adapters), including outage holds and live-mode report labelling, but live-model accuracy, latency and cost on this dataset have not been measured because no API key was available in the build environment. Browser-session connections are a prototype convenience: keys live in the single server process memory, are lost on restart, and require a single worker or sticky sessions when deployed with multiple workers.
- Cross-document conflicts are never resolved by a model. The Review & Resolution Desk requires a named reviewer and written rationale to choose a treatment, and source-precedence memory is scoped to pinned document versions, hashes, metric tags and years so it does not become a global override.
- The figures in the synthetic pack are fictional and must never be used for investment or compliance decisions. The public documents belong to their publishers and are included for research use with provenance recorded.
- This tool is not investment, legal or compliance advice.
