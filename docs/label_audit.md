# Second-pass label audit

**Date:** 2026-12-22
**Scope:** all 92 draft-labelled variants in `greenline/eval_dataset.py` (27 groups, dev and test splits), checked against the retrieved cited chunks, `source_quote` values and the severity rules in `greenline/rules.yaml`.
**Status:** a separate read-only review pass, not review by a human domain expert. Labels remain `labels_verified: false` with `label_origin: "draft-generated"` and must not be quoted as ground truth.

## Labels corrected

| Item | Draft label | Corrected label | Reason |
|---|---|---|---|
| `dev-fw_reporting_condition-certainty_strengthened` | altered, Certainty, S1 | altered, Certainty, S2 | Source says "will publish ... subject to internal review"; claim says "publishes ... subject to internal review". A firm future commitment rewritten as present practice is certainty strengthening, whose band is S2, not the S1 weakening band. |
| `dev-impact_preliminary-overclaim` | altered, Attribution, S2 | contradicted, Exception or negation + Attribution, S3, hard fail | Source says "These figures are preliminary and have not been assured"; claim says "as verified by an independent assurance provider". That reverses an explicit negation, which is a hard failure. |
| `test-icma_estimated_impact-attribution_dropped` | altered, Attribution, S1 | altered, Attribution + Certainty, S2 | Source says "aiming to improve insight into their estimated impact"; claim says "improve insight into their actual impact". Dropping "aiming to" turns an aim into an achieved effect (certainty strengthening, S2) in addition to dropping the attribution qualifier. |

Counts after correction: Certainty 8, Status 4, Number or unit 17, Scope 13, Exception or negation 6, Attribution 8, Time 6, Omission 6, Citation mismatch 4. The overclaim correction moves one item from S2 to S3, so the severe-item denominator in the evaluation report is 61.

## Checker changes for the two dev-split findings

- `signals.certainty_compare` and `checks.check_certainty`: a certainty cue that the claim only shares verbatim with the source (here "subject to internal review") is no longer treated as a hedge the claim introduced. The claim is compared using its remaining cues, so "will publish" versus "publishes" is reported as strengthening S2. `MockProvider.compare_claim` uses the same comparison.
- `checks.check_assurance_reversal`: when the cited chunk contains a negated assurance phrase (for example "not been assured") in any sentence and the claim asserts an assurance overclaim ("verified") without negation, a hard-fail `negation_reversed` (S3) is emitted alongside the Attribution finding. Previously this was only checked against the single best-aligned sentence.
- Regression tests: `tests/test_label_audit_regressions.py`.

## Residual gap left untuned

`test-icma_estimated_impact-attribution_dropped` is on the test split. After the label correction, the combined pipeline still predicts altered, Attribution, S1 for it: the status matches (`altered`) and the item is flagged, but the severity and change types understate the draft label (S2 with Certainty). The checks were deliberately not tuned against this test-split item. Flag-level metrics do not measure this severity gap; it is reported in the README and in `docs/design_decisions.md`.

## Group-level notes reviewed and left unchanged

- `citation_solar_wrong` and `citation_disbursed_wrong`: the group `cited_chunk_id` is deliberately the wrong citation while `source_quote` and `support_chunk_id` belong to the passage that actually supports the claim.
- `alloc_disbursed` and `issuance_condition`: `source_quote` is shorter than the cited chunk; the faithful variants rely only on wording present in the chunk and remain supported.
- `impact_preliminary-faithful_estimate`: the claim states the estimate but not the assurance caveat. It is a verbatim supported atomic claim, so it stays `supported` S0; the assurance half is addressed by the attribution and negation variants in the same group.
- `impact_solar_co2`: omission variants are labelled altered with Omission S2 because each item is the whole answer to a two-part question.
- `note_remaining`: cites `solfield_investor_note_2025:p2:c2`, which sits on the same page as the quarantined injection chunk `p2:c1`. The cited chunk itself is not injection-flagged and is retrieved, so its faithful label stays supported S0.
- `alloc_solar_share-faithful_conflict`: a verbatim restatement of the 62% sentence is labelled supported S2 because it is inside the displayed cross-document conflict with the 54% sentence; the special conflict policy holds it at S2.

## Effect on the evaluation report

Report #4 (2026-12-21T18:45:09Z, mock mode, dataset sha `8f566789d7f688eb...`) was rebuilt after the corrections and the two dev-split checker changes. Combined checks remain at precision 100.0% (65/65), recall 100.0% (65/65), 0/61 missed severe items and 100.0% (92/92) status accuracy. Single judge changed to precision 100.0% (31/31), recall 47.7% (31/65), 30/61 missed severe items and 62.0% (57/92) status accuracy. These are mock-mode demonstrations on draft-labelled data, not accuracy claims.
