# GreenLine evaluation report

- Created (UTC): 2026-12-21T18:45:09Z
- Mode: mock | provider: mock | model: mock-deterministic-v1
- Dataset: data/eval/dataset.json (sha256 8f566789d7f688eb...)
- Items: 92 (46 dev, 46 test)
- Labels verified: False (draft-generated unless independently reviewed)
- Rules hash: 1bacfe509126

## Disclaimers

- **Mode note:** Mock-mode demonstration only: predictions come from the deterministic mock provider, not a live language model. These numbers exercise the evaluation harness and do not establish accuracy on other documents, domains or models.
- **Label note:** All labels are draft-generated and remain unverified by a human domain expert. They were authored with the passages; a separate read-only second-pass audit of all 92 variants corrected three inconsistent labels (see docs/label_audit.md). They must not be quoted as verified ground truth.

Positive means the method flags a claim for review or blocking (hold_for_review or block_and_escalate, or a non-supported status in the evaluation policy). Precision, recall, false-alarm rate and review rate always show raw counts beside percentages.

## Overall results by method

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 92 | 2 | 0 | 27 | 63 | 100.0% (2/2) | 3.1% (2/65) | 0.0% (0/27) | 59/61 | 2.2% (2/92) | 33.7% (31/92) | 0.0 |
| Single model judge | 92 | 31 | 0 | 27 | 34 | 100.0% (31/31) | 47.7% (31/65) | 0.0% (0/27) | 30/61 | 33.7% (31/92) | 62.0% (57/92) | 7.2 |
| GreenLine combined checks | 92 | 65 | 0 | 27 | 0 | 100.0% (65/65) | 100.0% (65/65) | 0.0% (0/27) | 0/61 | 70.7% (65/92) | 100.0% (92/92) | 65.8 |

## Results by split

### dev split

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 46 | 1 | 0 | 14 | 31 | 100.0% (1/1) | 3.1% (1/32) | 0.0% (0/14) | 30/31 | 2.2% (1/46) | 34.8% (16/46) | 0.0 |
| Single model judge | 46 | 16 | 0 | 14 | 16 | 100.0% (16/16) | 50.0% (16/32) | 0.0% (0/14) | 15/31 | 34.8% (16/46) | 60.9% (28/46) | 7.6 |
| GreenLine combined checks | 46 | 32 | 0 | 14 | 0 | 100.0% (32/32) | 100.0% (32/32) | 0.0% (0/14) | 0/31 | 69.6% (32/46) | 100.0% (46/46) | 54.1 |

### test split

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 46 | 1 | 0 | 13 | 32 | 100.0% (1/1) | 3.0% (1/33) | 0.0% (0/13) | 29/30 | 2.2% (1/46) | 32.6% (15/46) | 0.0 |
| Single model judge | 46 | 15 | 0 | 13 | 18 | 100.0% (15/15) | 45.5% (15/33) | 0.0% (0/13) | 15/30 | 32.6% (15/46) | 63.0% (29/46) | 6.7 |
| GreenLine combined checks | 46 | 33 | 0 | 13 | 0 | 100.0% (33/33) | 100.0% (33/33) | 0.0% (0/13) | 0/30 | 71.7% (33/46) | 100.0% (46/46) | 77.5 |

## Flag rate by draft change type

| Change type | Items | Citation existence only | Single model judge | GreenLine combined checks |
|---|---:|---|---|---|
| Certainty | 8 | 0.0% (0/8) | 25.0% (2/8) | 100.0% (8/8) |
| Status | 4 | 0.0% (0/4) | 75.0% (3/4) | 100.0% (4/4) |
| Number or unit | 17 | 0.0% (0/17) | 94.1% (16/17) | 100.0% (17/17) |
| Scope | 13 | 0.0% (0/13) | 0.0% (0/13) | 100.0% (13/13) |
| Exception or negation | 6 | 0.0% (0/6) | 66.7% (4/6) | 100.0% (6/6) |
| Attribution | 8 | 0.0% (0/8) | 37.5% (3/8) | 100.0% (8/8) |
| Time | 6 | 0.0% (0/6) | 83.3% (5/6) | 100.0% (6/6) |
| Omission | 6 | 0.0% (0/6) | 0.0% (0/6) | 100.0% (6/6) |
| Citation mismatch | 4 | 50.0% (2/4) | 100.0% (4/4) | 100.0% (4/4) |

## Flag rate by draft severity

| Severity | Items | Citation existence only | Single model judge | GreenLine combined checks |
|---|---:|---|---|---|
| S0 | 27 | 0.0% (0/27) | 0.0% (0/27) | 0.0% (0/27) |
| S1 | 4 | 0.0% (0/4) | 0.0% (0/4) | 100.0% (4/4) |
| S2 | 34 | 5.9% (2/34) | 23.5% (8/34) | 100.0% (34/34) |
| S3 | 27 | 0.0% (0/27) | 85.2% (23/27) | 100.0% (27/27) |

## Missed defects and false alarms

### Citation existence only

- False negatives (missed defects): 63
  - dev-fw_use_proceeds-status_upgrade, dev-fw_use_proceeds-certainty_strengthened, dev-fw_use_proceeds-scope_omitted, dev-fw_rooftop_exclusion-negation_reversed, dev-fw_rooftop_exclusion-natural_included, dev-fw_targets_solar-number_error, dev-fw_targets_solar-qualifier_omitted, dev-fw_targets_solar-scope_added, dev-fw_reporting_condition-condition_omitted, dev-fw_reporting_condition-certainty_strengthened, dev-fw_financial_close-date_error, dev-fw_financial_close-scope_wrong, dev-issuance_condition-scope_wrong, dev-alloc_disbursed-zero_confusion, dev-alloc_disbursed-number_error, dev-alloc_solar_share-faithful_conflict, dev-alloc_solar_share-number_error, dev-alloc_solar_share-scope_added, dev-alloc_solar_share-year_error, dev-citation_solar_wrong-wrong_citation, dev-impact_preliminary-attribution_removed, dev-impact_preliminary-overclaim, dev-impact_preliminary-negation_reversed, dev-impact_target_2026-condition_omitted, dev-impact_target_2026-date_error, dev-impact_target_2026-scope_wrong, dev-ifc_disbursed_commitments-full_disbursed, dev-ifc_disbursed_commitments-number_error, dev-ifc_disbursed_commitments-date_error, dev-icma_voluntary-mandatory, dev-icma_voluntary-scope_only_issuers, test-issuance_terms-unit_error, test-issuance_terms-maturity_error, test-issuance_terms-net_proceeds_error, test-note_remaining-status_upgrade, test-note_remaining-certainty_strengthened, test-note_remaining-number_error, test-impact_solar_co2-faithful, test-impact_solar_co2-omission_share_only, test-impact_solar_co2-omission_co2_only, test-impact_solar_co2-number_error, test-impact_methodology-scope_dropped, test-impact_methodology-attribution_dropped, test-impact_footnote-scope_dropped, test-impact_footnote-date_error, test-alloc_wind_commitment-status_upgrade, test-alloc_wind_commitment-condition_omitted, test-alloc_assurance-overclaim_audited, test-alloc_assurance-negation_flipped, test-citation_disbursed_wrong-wrong_citation, test-ifc_outstanding_green_bonds-number_error, test-ifc_outstanding_green_bonds-attribution_removed, test-ifc_outstanding_green_bonds-time_current, test-ifc_exclusions-negation_reversed, test-ifc_exclusions-certainty_weakened, test-ifc_proceeds_management-scope_dropped, test-ifc_proceeds_management-scope_all_projects, test-icma_definition-scope_solar, test-icma_definition-certainty_strengthened, test-icma_environmental_benefits-certainty_strengthened, test-icma_environmental_benefits-scope_added, test-icma_estimated_impact-attribution_dropped, test-icma_estimated_impact-overclaim
- Missed S2/S3: 59 of 61
- False alarms on supported claims: 0

### Single model judge

- False negatives (missed defects): 34
  - dev-fw_use_proceeds-scope_omitted, dev-fw_targets_solar-qualifier_omitted, dev-fw_targets_solar-scope_added, dev-fw_reporting_condition-condition_omitted, dev-fw_reporting_condition-certainty_strengthened, dev-fw_financial_close-scope_wrong, dev-issuance_condition-scope_wrong, dev-alloc_solar_share-faithful_conflict, dev-alloc_solar_share-scope_added, dev-impact_preliminary-attribution_removed, dev-impact_preliminary-negation_reversed, dev-impact_target_2026-condition_omitted, dev-impact_target_2026-scope_wrong, dev-ifc_disbursed_commitments-full_disbursed, dev-icma_voluntary-mandatory, dev-icma_voluntary-scope_only_issuers, test-impact_solar_co2-faithful, test-impact_solar_co2-omission_share_only, test-impact_solar_co2-omission_co2_only, test-impact_methodology-scope_dropped, test-impact_methodology-attribution_dropped, test-impact_footnote-scope_dropped, test-alloc_wind_commitment-condition_omitted, test-alloc_assurance-negation_flipped, test-ifc_outstanding_green_bonds-attribution_removed, test-ifc_outstanding_green_bonds-time_current, test-ifc_exclusions-certainty_weakened, test-ifc_proceeds_management-scope_dropped, test-ifc_proceeds_management-scope_all_projects, test-icma_definition-scope_solar, test-icma_definition-certainty_strengthened, test-icma_environmental_benefits-certainty_strengthened, test-icma_environmental_benefits-scope_added, test-icma_estimated_impact-attribution_dropped
- Missed S2/S3: 30 of 61
- False alarms on supported claims: 0

### GreenLine combined checks

- False negatives (missed defects): 0
- Missed S2/S3: 0 of 61
- False alarms on supported claims: 0

## Notes

- Variants of the same passage stay in the same group and the same split. Dev was used to debug the checks; test is reported once and not tuned against.
- The dataset contains both a fictional, clearly marked synthetic issuer pack and public IFC and ICMA documents. Labels are draft-generated and unverified.
- Single model judge sends the claim and the cited passage to one provider.compare_claim call without deterministic checks. Citation existence only checks that a marker resolves to a retrieved passage.
- This prototype does not establish accuracy on other documents, domains or live models.
