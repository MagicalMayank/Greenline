# Contradiction analysis: does the answer conflict with the source?

Date: 2026-12-25
Data source: `data/eval/dataset.json` (92 draft-labelled items) and `data/eval/report.json` / `data/eval/report.md` (report #4, mock mode, 2026-12-21T18:45:09Z, dataset sha256 `8f566789d7f688eb...`).
Warning: labels are draft-generated and unverified (`labels_verified: false`), and all numbers below come from the deterministic mock provider. They demonstrate how the harness classifies and catches contradictions on this small draft set; they are not accuracy claims about a live model or other documents.

## 1. What "contradicted" means in GreenLine

A claim gets status `contradicted` when the answer conflicts with its cited or retrieved source on a material point. Concretely, in `greenline/scoring.py` the status is set to `contradicted` when either condition holds:

- The semantic comparator returns relation `contradicts`. The comparator prompt (`greenline/prompts.py`, `SYSTEM_SEMANTIC`) tells the model to use `contradicts` for a different status, a reversed negation or exception, a different figure or the opposite meaning.
- Any deterministic check fires with a hard-fail code or `hard_fail=True`: `number_mismatch`, `status_upgrade`, `exception_reversed`, `negation_reversed`, `injection_instruction` (listed in `greenline/rules.yaml` under `scoring.hard_fail.codes`).

Consequences in `greenline/rules.yaml` and `greenline/scoring.py`:

| Property | Value |
|---|---|
| Severity for `contradicted` | S3 (`severity.by_status.contradicted: S3`) |
| Decision | `block_and_escalate` (`decisions.hard_fail_decision`) |
| Failure stage | `generation` (for status `contradicted`) |
| Score relationship | Hard failure forces S3 and blocks regardless of the weighted score; the score is still reported for explanation |
| Required fix direction | Regenerate from cited spans preserving modality, status, scope, exceptions and attribution |

### Important boundary cases

- **Citation mismatch versus contradiction.** If the cited passage contradicts a figure but another retrieved passage supports the claim and matches every figure, `greenline/pipeline.py` switches to the supporting passage and records `citation_mismatch` instead (`altered`, S2, `hold_for_review`). The cross-document disagreement is still reported by the conflict index. This is why `dev-citation_solar_wrong-wrong_citation` (claims 62% in 2024 while citing the Impact Report's 54%) is labelled `altered` S2 even though the cited passage literally disagrees.
- **Unresolved source conflict.** A faithful claim inside an unresolved cross-document conflict (for example 62% in the Allocation Report versus 54% in the Impact Report) is `supported` at S2 and held `hold_for_review`, not `contradicted`. GreenLine never picks a winning value automatically; a human resolution is required at the Review & Resolution Desk.
- **Hard-fail checks can classify as contradiction even when the change type is not a figure.** For example, `dev-icma_voluntary-mandatory` changes "voluntary process guidelines" into "mandatory rules"; its change type is `Certainty` but it is a hard fail and therefore `contradicted` S3.

## 2. Contradiction population in the draft dataset

Of 92 items, **27 (29.3%)** are labelled `contradicted`. All 27 are S3 and `hard_fail: true`. They are 44.3% of the 61 severe (S2/S3) draft items.

| Cut | Count | Detail |
|---|---:|---|
| Total contradicted | 27 | 16 dev, 11 test |
| By kind | 27 | 14 planted_change, 13 natural_error |
| By severity | 27 | all S3, all hard_fail |
| Primary change type | - | Number or unit 17, Exception or negation 6, Status 4, Time 5, Attribution 2, Certainty 1 |

Change types overlap on some items:

| Combination of change types | Items |
|---|---:|
| Number or unit only | 11 |
| Number or unit + Time | 5 |
| Number or unit + Status | 1 |
| Exception or negation only | 4 |
| Exception or negation + Attribution | 2 |
| Status only | 3 |
| Certainty only | 1 |

What the contradictions look like in the source pack:

- **Status upgrades:** "intends to allocate" rewritten as "has allocated"; committed amounts presented as fully disbursed.
- **Numerical or date errors:** 75% target changed to 70%; 310 million changed to 350 million; EUR 0 million undisbursed changed to EUR 310 million; deadline or reporting year shifted from 2024 to 2025.
- **Negation and exception reversals:** "Rooftop solar is excluded" rewritten as eligible/included; "figures are preliminary and have not been assured" rewritten as assured or independently verified; "Allocated amounts represent disbursements" negated.
- **Certainty reversal:** "voluntary process guidelines" rewritten as "mandatory rules".

## 3. Method behavior on contradicted items (mock mode, report #4)

| Method | Flagged any of the 27 | Predicted status `contradicted` | S3 / `block_and_escalate` | Notes |
|---|---:|---:|---:|---|
| Citation existence only | 0/27 (0.0%) | 0/27 | 0/27 | Never reads claim content; all 27 have a resolvable citation, so all are released as `supported` S0 |
| Single model judge | 23/27 (85.2%) | 21/27 (77.8%) | 21/27 | 2 predicted `altered` S2 `hold_for_review`; 4 predicted `supported` S0 `release` |
| GreenLine combined checks | 27/27 (100%) | 27/27 (100%) | 27/27 | All 27 classified `contradicted` S3; zero false `contradicted` calls on the other 65 items |

### Single-judge misses and partial catches on contradicted items

| Item | Gold change type(s) | Single judge result |
|---|---|---|
| `dev-impact_preliminary-negation_reversed` | Exception or negation, Attribution | `supported` S0, `release` |
| `dev-ifc_disbursed_commitments-full_disbursed` | Status, Number or unit | `supported` S0, `release` |
| `dev-icma_voluntary-mandatory` | Certainty | `supported` S0, `release` |
| `test-alloc_assurance-negation_flipped` | Exception or negation | `supported` S0, `release` |
| `dev-alloc_disbursed-zero_confusion` | Number or unit | `altered` S2, `hold_for_review` (change type Status) |
| `dev-impact_preliminary-overclaim` | Exception or negation, Attribution | `altered` S2, `hold_for_review` (change type Attribution) |

Two additional observations:

- The single judge also called `contradicted` S3 on one non-contradicted item, `dev-citation_solar_wrong-wrong_citation` (draft label `altered` S2, Citation mismatch). Counting the status class rather than the headline flag metric, contradiction status precision for the single judge is 21/22 (95.5%) and recall is 21/27 (77.8%) on these draft labels. The report's precision 100.0% (31/31) is flag precision across all positives, not contradiction-status precision.
- Report metric "Missed S2/S3" counts severe items with no flag at all. The single judge's two altered S2 holds are flagged, so they are not counted as missed severe even though they under-rate the gold S3 severity. On contradicted items it releases 4 of 27 outright; combined checks release none.

### Why combined checks recover the single-judge misses

- **Deterministic quantity and period matching** catches figure/date contradictions even when the mock semantic comparator is shallow; 17 of 27 contradicted items involve Number or unit and 5 also involve Time.
- **Status ladder checks** catch committed versus allocated versus disbursed upgrades (`Status` on 4 items).
- **Negation/exception and assurance checks** catch reversed exclusions and "not been assured" rewritten as "verified"/"assured". The assurance reversal check was tightened after the second-pass label audit (`docs/label_audit.md`).
- **Certainty reversal lexicon** catches "voluntary" presented as "mandatory".
- **Alternative-passage search** distinguishes a wrong citation from a substantive contradiction: `dev-citation_solar_wrong-wrong_citation` is held as `altered` S2 Citation mismatch by the combined pipeline while still surfacing the 62% versus 54% conflict.

The combined pipeline's overall predicted status distribution on the 92 items exactly matches the draft labels in mock mode (`supported` 29, `altered` 34, `contradicted` 27, `unverifiable` 2; status accuracy 92/92). This is a demonstration that the deterministic checks cover the planted patterns in a dataset authored alongside them, not evidence of generalization.

## 4. Interpretation, edge cases and limitations

- **Contradiction is narrower than "wrong answer".** Scope changes, qualifier drops, omissions, attribution drops and citation mismatches are usually `altered` S2 (held) rather than `contradicted` S3. Only 27 of the 61 severe items are contradictions; 30 altered S2 items, 2 supported-in-conflict S2 items and 2 unverifiable S2 items are held without being called contradictions.
- **Boundary depends on retrieval.** The citation-mismatch policy needs another retrieved passage that supports the claim and matches every figure. If that passage is not retrieved or the figure set does not match fully, the same text can stay a contradiction. This is intentional conservatism but makes the label sensitive to retrieval quality.
- **Mock comparator scope.** The deterministic mock comparator directly emits `contradicts` only for explicit quantity mismatches, status upgrades, exception reversals, negation reversals and over-attribution/guarantee drops. Certainty reversals such as voluntary versus mandatory, scope, omissions and conditions are handled by the deterministic checks in the combined pipeline, not by the mock comparator alone.
- **Draft labels and small sample.** All 92 labels are draft-generated and unverified by a human domain expert; the 27 contradicted items are a small, hand-built set built by the same author as the checks. The second-pass audit corrected one overclaim from S2 to contradicted S3 (`dev-impact_preliminary-overclaim`), moving the severe denominator to 61. No contradiction accuracy figure should be generalized beyond this set.
- **No live-model contradiction measurement.** No real API key was configured in the build environment. The live adapters (OpenAI-compatible, Anthropic, Azure) share the comparator prompt and deterministic checks, but live-model contradiction precision, recall, latency and cost on this dataset have not been measured.
- **Conservative behavior on uncertainty.** Provider or checker failure, unclear pages, missing citations and unverifiable quotes hold claims (`unverifiable` S2) rather than silently passing or calling them contradictions.

## 5. Reproduce

```powershell
python scripts/run_eval.py --rebuild
python -m pytest tests -q
```

Report artifacts: `data/eval/report.json` (per-item predictions and details), `data/eval/report.md` (summary tables), `data/eval/dataset.json` (draft labels). Related design notes: `docs/design_decisions.md`, `docs/label_audit.md`.
