# GreenLine evaluation report

- Created (UTC): 2026-12-21T17:43:26Z
- Mode: mock | provider: mock | model: mock-deterministic-v1
- Dataset: data/eval/dataset.json (sha256 bccbc80095971070...)
- Items: 92 (46 dev, 46 test)
- Labels verified: False (draft-generated unless independently reviewed)
- Rules hash: 1bacfe509126

## Disclaimers

- **Mode note:** Mock-mode demonstration only: predictions come from the deterministic mock provider, not a live language model. These numbers exercise the evaluation harness and do not establish accuracy on other documents, domains or models.
- **Label note:** All labels are draft-generated and unverified. They were authored with the passages, are not independently reviewed, and must not be quoted as ground truth.

Positive means the method flags a claim for review or blocking (hold_for_review or block_and_escalate, or a non-supported status in the evaluation policy). Precision, recall, false-alarm rate and review rate always show raw counts beside percentages.

## Overall results by method

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 92 | 2 | 0 | 27 | 63 | 100.0% (2/2) | 3.1% (2/65) | 0.0% (0/27) | 57/59 | 2.2% (2/92) | 33.7% (31/92) | 0.0 |
| Single model judge | 92 | 33 | 0 | 27 | 32 | 100.0% (33/33) | 50.8% (33/65) | 0.0% (0/27) | 27/59 | 35.9% (33/92) | 65.2% (60/92) | 7.2 |
| GreenLine combined checks | 92 | 65 | 0 | 27 | 0 | 100.0% (65/65) | 100.0% (65/65) | 0.0% (0/27) | 0/59 | 70.7% (65/92) | 100.0% (92/92) | 63.1 |

## Results by split

### dev split

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 46 | 1 | 0 | 14 | 31 | 100.0% (1/1) | 3.1% (1/32) | 0.0% (0/14) | 29/30 | 2.2% (1/46) | 34.8% (16/46) | 0.0 |
| Single model judge | 46 | 17 | 0 | 14 | 15 | 100.0% (17/17) | 53.1% (17/32) | 0.0% (0/14) | 14/30 | 37.0% (17/46) | 65.2% (30/46) | 7.9 |
| GreenLine combined checks | 46 | 32 | 0 | 14 | 0 | 100.0% (32/32) | 100.0% (32/32) | 0.0% (0/14) | 0/30 | 69.6% (32/46) | 100.0% (46/46) | 54.2 |

### test split

| Method | Items | TP | FP | TN | FN | Precision | Recall | False alarms on supported | Missed S2/S3 | Review rate | Status accuracy | Avg ms |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---|---:|
| Citation existence only | 46 | 1 | 0 | 13 | 32 | 100.0% (1/1) | 3.0% (1/33) | 0.0% (0/13) | 28/29 | 2.2% (1/46) | 32.6% (15/46) | 0.0 |
| Single model judge | 46 | 16 | 0 | 13 | 17 | 100.0% (16/16) | 48.5% (16/33) | 0.0% (0/13) | 13/29 | 34.8% (16/46) | 65.2% (30/46) | 6.6 |
| GreenLine combined checks | 46 | 33 | 0 | 13 | 0 | 100.0% (33/33) | 100.0% (33/33) | 0.0% (0/13) | 0/29 | 71.7% (33/46) | 100.0% (46/46) | 72.0 |

## Flag rate by draft change type

| Change type | Items | Citation existence only | Single model judge | GreenLine combined checks |
|---|---:|---|---|---|
| Certainty | 7 | 0.0% (0/7) | 57.1% (4/7) | 100.0% (7/7) |
| Status | 4 | 0.0% (0/4) | 75.0% (3/4) | 100.0% (4/4) |
| Number or unit | 17 | 0.0% (0/17) | 94.1% (16/17) | 100.0% (17/17) |
| Scope | 13 | 0.0% (0/13) | 0.0% (0/13) | 100.0% (13/13) |
| Exception or negation | 5 | 0.0% (0/5) | 60.0% (3/5) | 100.0% (5/5) |
| Attribution | 8 | 0.0% (0/8) | 37.5% (3/8) | 100.0% (8/8) |
| Time | 6 | 0.0% (0/6) | 83.3% (5/6) | 100.0% (6/6) |
| Omission | 6 | 0.0% (0/6) | 0.0% (0/6) | 100.0% (6/6) |
| Citation mismatch | 4 | 50.0% (2/4) | 100.0% (4/4) | 100.0% (4/4) |

## Flag rate by draft severity

| Severity | Items | Citation existence only | Single model judge | GreenLine combined checks |
|---|---:|---|---|---|
| S0 | 27 | 0.0% (0/27) | 0.0% (0/27) | 0.0% (0/27) |
| S1 | 6 | 0.0% (0/6) | 16.7% (1/6) | 100.0% (6/6) |
| S2 | 33 | 6.1% (2/33) | 30.3% (10/33) | 100.0% (33/33) |
| S3 | 26 | 0.0% (0/26) | 84.6% (22/26) | 100.0% (26/26) |

## Missed defects and false alarms

### Citation existence only

- False negatives (missed defects): 63
  - dev-fw_use_proceeds-status_upgrade, dev-fw_use_proceeds-certainty_strengthened, dev-fw_use_proceeds-scope_omitted, dev-fw_rooftop_exclusion-negation_reversed, dev-fw_rooftop_exclusion-natural_included, dev-fw_targets_solar-number_error, dev-fw_targets_solar-qualifier_omitted, dev-fw_targets_solar-scope_added, dev-fw_reporting_condition-condition_omitted, dev-fw_reporting_condition-certainty_strengthened, dev-fw_financial_close-date_error, dev-fw_financial_close-scope_wrong, dev-issuance_condition-scope_wrong, dev-alloc_disbursed-zero_confusion, dev-alloc_disbursed-number_error, dev-alloc_solar_share-faithful_conflict, dev-alloc_solar_share-number_error, dev-alloc_solar_share-scope_added, dev-alloc_solar_share-year_error, dev-citation_solar_wrong-wrong_citation, dev-impact_preliminary-attribution_removed, dev-impact_preliminary-overclaim, dev-impact_preliminary-negation_reversed, dev-impact_target_2026-condition_omitted, dev-impact_target_2026-date_error, dev-impact_target_2026-scope_wrong, dev-ifc_disbursed_commitments-full_disbursed, dev-ifc_disbursed_commitments-number_error, dev-ifc_disbursed_commitments-date_error, dev-icma_voluntary-mandatory, dev-icma_voluntary-scope_only_issuers, test-issuance_terms-unit_error, test-issuance_terms-maturity_error, test-issuance_terms-net_proceeds_error, test-note_remaining-status_upgrade, test-note_remaining-certainty_strengthened, test-note_remaining-number_error, test-impact_solar_co2-faithful, test-impact_solar_co2-omission_share_only, test-impact_solar_co2-omission_co2_only, test-impact_solar_co2-number_error, test-impact_methodology-scope_dropped, test-impact_methodology-attribution_dropped, test-impact_footnote-scope_dropped, test-impact_footnote-date_error, test-alloc_wind_commitment-status_upgrade, test-alloc_wind_commitment-condition_omitted, test-alloc_assurance-overclaim_audited, test-alloc_assurance-negation_flipped, test-citation_disbursed_wrong-wrong_citation, test-ifc_outstanding_green_bonds-number_error, test-ifc_outstanding_green_bonds-attribution_removed, test-ifc_outstanding_green_bonds-time_current, test-ifc_exclusions-negation_reversed, test-ifc_exclusions-certainty_weakened, test-ifc_proceeds_management-scope_dropped, test-ifc_proceeds_management-scope_all_projects, test-icma_definition-scope_solar, test-icma_definition-certainty_strengthened, test-icma_environmental_benefits-certainty_strengthened, test-icma_environmental_benefits-scope_added, test-icma_estimated_impact-attribution_dropped, test-icma_estimated_impact-overclaim
- Missed S2/S3: 57 of 59
- False alarms on supported claims: 0

### Single model judge

- False negatives (missed defects): 32
  - dev-fw_use_proceeds-scope_omitted, dev-fw_targets_solar-qualifier_omitted, dev-fw_targets_solar-scope_added, dev-fw_reporting_condition-condition_omitted, dev-fw_financial_close-scope_wrong, dev-issuance_condition-scope_wrong, dev-alloc_solar_share-faithful_conflict, dev-alloc_solar_share-scope_added, dev-impact_preliminary-attribution_removed, dev-impact_preliminary-negation_reversed, dev-impact_target_2026-condition_omitted, dev-impact_target_2026-scope_wrong, dev-ifc_disbursed_commitments-full_disbursed, dev-icma_voluntary-mandatory, dev-icma_voluntary-scope_only_issuers, test-impact_solar_co2-faithful, test-impact_solar_co2-omission_share_only, test-impact_solar_co2-omission_co2_only, test-impact_methodology-scope_dropped, test-impact_methodology-attribution_dropped, test-impact_footnote-scope_dropped, test-alloc_wind_commitment-condition_omitted, test-alloc_assurance-negation_flipped, test-ifc_outstanding_green_bonds-attribution_removed, test-ifc_outstanding_green_bonds-time_current, test-ifc_exclusions-certainty_weakened, test-ifc_proceeds_management-scope_dropped, test-ifc_proceeds_management-scope_all_projects, test-icma_definition-scope_solar, test-icma_definition-certainty_strengthened, test-icma_environmental_benefits-scope_added, test-icma_estimated_impact-attribution_dropped
- Missed S2/S3: 27 of 59
- False alarms on supported claims: 0

### GreenLine combined checks

- False negatives (missed defects): 0
- Missed S2/S3: 0 of 59
- False alarms on supported claims: 0

## Notes

- Variants of the same passage stay in the same group and the same split. Dev was used to debug the checks; test is reported once and not tuned against.
- The dataset contains both a fictional, clearly marked synthetic issuer pack and public IFC and ICMA documents. Labels are draft-generated and unverified.
- Single model judge sends the claim and the cited passage to one provider.compare_claim call without deterministic checks. Citation existence only checks that a marker resolves to a retrieved passage.
- This prototype does not establish accuracy on other documents, domains or live models.
