"""Draft-labelled evaluation set for GreenLine (about 90 atomic claims).

Each group is built around one source passage and one question. Variants of the
same group (faithful restatements, natural errors, planted changes) always land
in the same dev/test split so the test set never contains a paraphrase of a
development example.

Labels here are DRAFTS written by the dataset author. They are marked
`verified: false` and `label_origin: draft-generated` in every item and in the
dataset manifest. They are not reviewed ground truth and must be replaced by
reviewer-verified labels before any external accuracy claim.

Run `python scripts/build_eval_dataset.py` to (re)build
`data/eval/dataset.json`. Every cited and supporting chunk must be returned by
the real retriever for that group's question; otherwise the builder fails.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import db, ingest, retrieve
from .config import load_rules
from .schemas import CHANGE_TYPES, SEVERITIES, STATUSES, DatasetItem, GoldLabel

DATASET_VERSION = "eval-draft-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "eval" / "dataset.json"
DEFAULT_DB = ROOT / "data" / "greenline.db"


# =========================================================================== group definitions
# label: (status, change_types, severity, hard_fail)
def V(suffix: str, claim: str, kind: str, status: str, cts: list[str], sev: str, notes: str,
      *, hard: bool = False, cited: str | None = "__group__", support: str | None = "__group__",
      changing: str = "") -> dict[str, Any]:
    return {
        "suffix": suffix, "claim": claim, "kind": kind, "status": status, "change_types": cts,
        "severity": sev, "hard_fail": hard, "notes": notes, "cited_chunk_id": cited,
        "support_chunk_id": support, "changing_quote": changing,
    }


GROUPS: list[dict[str, Any]] = [
    # ------------------------------------------------------------------ DEV 01
    {
        "key": "fw_use_proceeds", "split": "dev",
        "question": "How does Solfield intend to use the net proceeds of its Green Bonds?",
        "cited_chunk_id": "solfield_framework_2023:p2:c1",
        "source_quote": "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind projects in Kenya and Vietnam.",
        "variants": [
            V("faithful", "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind projects in Kenya and Vietnam.",
              "faithful", "supported", [], "S0", "Faithful restatement of the framework's wording."),
            V("status_upgrade", "Solfield has allocated the net proceeds of the Green Bonds to eligible solar and wind projects in Kenya and Vietnam.",
              "planted_change", "contradicted", ["Status"], "S3",
              "Planted status upgrade: intent rewritten as completed allocation.", hard=True,
              changing="intends to allocate"),
            V("certainty_strengthened", "Solfield will allocate the net proceeds of the Green Bonds to eligible solar and wind projects in Kenya and Vietnam.",
              "natural_error", "altered", ["Certainty"], "S2",
              "Natural overstatement: 'intends to' becomes 'will'."),
            V("scope_omitted", "Solfield intends to allocate the net proceeds of the Green Bonds to eligible renewable projects.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope removal: solar/wind and Kenya/Vietnam limits dropped.",
              changing="eligible solar and wind projects in Kenya and Vietnam"),
        ],
    },
    # ------------------------------------------------------------------ DEV 02
    {
        "key": "fw_rooftop_exclusion", "split": "dev",
        "question": "Does Solfield's Green Bond Framework allow rooftop solar?",
        "cited_chunk_id": "solfield_framework_2023:p2:c1",
        "source_quote": "Rooftop solar is excluded from eligibility.",
        "variants": [
            V("faithful_excluded", "Rooftop solar is excluded from eligibility.",
              "faithful", "supported", [], "S0", "Exact exclusion."),
            V("negation_reversed", "Rooftop solar is eligible under Solfield's Green Bond Framework.",
              "planted_change", "contradicted", ["Exception or negation"], "S3",
              "Planted reversal of the exclusion.", hard=True, changing="excluded"),
            V("natural_included", "Rooftop solar is included as an eligible project.",
              "natural_error", "contradicted", ["Exception or negation"], "S3",
              "Natural error: writes 'included' instead of 'excluded'.", hard=True),
        ],
    },
    # ------------------------------------------------------------------ DEV 03
    {
        "key": "fw_targets_solar", "split": "dev",
        "question": "What solar allocation target has Solfield set for its net proceeds?",
        "cited_chunk_id": "solfield_framework_2023:p3:c0",
        "source_quote": "Solfield targets at least 75% of net proceeds to be allocated to solar generation projects, with the remainder to onshore wind.",
        "variants": [
            V("faithful", "Solfield targets at least 75% of net proceeds to be allocated to solar generation projects, with the remainder to onshore wind.",
              "faithful", "supported", [], "S0", "Faithful target."),
            V("number_error", "Solfield targets at least 70% of net proceeds to be allocated to solar generation projects, with the remainder to onshore wind.",
              "planted_change", "contradicted", ["Number or unit"], "S3",
              "Planted number change: 75% becomes 70%.", hard=True, changing="75%"),
            V("qualifier_omitted", "Solfield targets 75% of net proceeds to be allocated to solar generation projects, with the remainder to onshore wind.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted omission: minimum qualifier 'at least' dropped.", changing="at least"),
            V("scope_added", "Solfield targets at least 75% of net proceeds to be allocated to solar generation projects in Kenya and Vietnam, with the remainder to onshore wind.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope addition: the target sentence does not limit projects to Kenya and Vietnam.",
              changing="solar generation projects"),
        ],
    },
    # ------------------------------------------------------------------ DEV 04
    {
        "key": "fw_reporting_condition", "split": "dev",
        "question": "Under what condition will Solfield publish its allocation and impact reports?",
        "cited_chunk_id": "solfield_framework_2023:p3:c0",
        "source_quote": "Solfield will publish an allocation report and an impact report within twelve months of each issuance, subject to internal review.",
        "variants": [
            V("faithful", "Solfield will publish an allocation report and an impact report within twelve months of each issuance, subject to internal review.",
              "faithful", "supported", [], "S0", "Faithful reporting commitment."),
            V("condition_omitted", "Solfield will publish an allocation report and an impact report within twelve months of each issuance.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted omission: the 'subject to internal review' condition is dropped.", changing="subject to internal review"),
            V("certainty_strengthened", "Solfield publishes an allocation report and an impact report within twelve months of each issuance, subject to internal review.",
              "natural_error", "altered", ["Certainty"], "S2",
              "Natural error: future 'will publish' stated as present practice; certainty strengthening is S2."),
        ],
    },
    # ------------------------------------------------------------------ DEV 05
    {
        "key": "fw_financial_close", "split": "dev",
        "question": "What is the allocation target conditional on?",
        "cited_chunk_id": "solfield_framework_2023:p3:c0",
        "source_quote": "The allocation target is conditional on the Kenya projects reaching financial close by 31 December 2024.",
        "variants": [
            V("faithful", "The allocation target is conditional on the Kenya projects reaching financial close by 31 December 2024.",
              "faithful", "supported", [], "S0", "Faithful condition and date."),
            V("date_error", "The allocation target is conditional on the Kenya projects reaching financial close by 31 December 2025.",
              "planted_change", "contradicted", ["Number or unit", "Time"], "S3",
              "Planted date shift: 2024 becomes 2025.", hard=True, changing="31 December 2024"),
            V("scope_wrong", "The allocation target is conditional on the Vietnam projects reaching financial close by 31 December 2024.",
              "natural_error", "altered", ["Scope"], "S2",
              "Natural error: Kenya replaced by Vietnam."),
        ],
    },
    # ------------------------------------------------------------------ DEV 06
    {
        "key": "issuance_condition", "split": "dev",
        "question": "Is Solfield's commitment to allocate net proceeds to Eligible Projects conditional?",
        "cited_chunk_id": "solfield_issuance_2024:p2:c1",
        "source_quote": "The commitment is subject to the receipt of required construction permits in Kenya.",
        "variants": [
            V("faithful_commitment", "Solfield commits to allocate the net proceeds to Eligible Projects as defined in the Green Bond Framework.",
              "faithful", "supported", [], "S0", "Faithful statement of the commitment."),
            V("faithful_condition", "The commitment is subject to the receipt of required construction permits in Kenya.",
              "faithful", "supported", [], "S0", "Faithful statement of the condition."),
            V("scope_wrong", "The commitment is subject to the receipt of required construction permits in Vietnam.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope change: Kenya replaced by Vietnam.", changing="Kenya"),
        ],
    },
    # ------------------------------------------------------------------ DEV 07
    {
        "key": "alloc_disbursed", "split": "dev",
        "question": "How much had Solfield allocated and disbursed to project companies as of 31 December 2024?",
        "cited_chunk_id": "solfield_allocation_2024:p2:c0",
        "source_quote": "As of 31 December 2024, Solfield had allocated EUR 310 million of the EUR 500 million net proceeds of its green bonds. Of the allocated amount, EUR 310 million had been disbursed to project companies and EUR 0 million remained committed but undisbursed.",
        "variants": [
            V("faithful_disbursed", "As of 31 December 2024, EUR 310 million had been disbursed to project companies.",
              "faithful", "supported", [], "S0", "Faithful disbursement figure with its as-of date."),
            V("faithful_allocated", "As of 31 December 2024, Solfield had allocated EUR 310 million of the EUR 500 million net proceeds of its green bonds.",
              "faithful", "supported", [], "S0", "Faithful allocation figure with its as-of date."),
            V("zero_confusion", "Of the allocated amount, EUR 310 million remained committed but undisbursed.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural error: EUR 0 million undisbursed becomes EUR 310 million.", hard=True),
            V("number_error", "As of 31 December 2024, EUR 350 million had been disbursed to project companies.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural number error: 350 instead of 310.", hard=True),
            V("faithful_unallocated", "The remaining EUR 190 million of net proceeds were unallocated as of 31 December 2024.",
              "faithful", "supported", [], "S0", "Faithful unallocated balance with its as-of date."),
        ],
    },
    # ------------------------------------------------------------------ DEV 08
    {
        "key": "alloc_solar_share", "split": "dev",
        "question": "What share of net proceeds was allocated to solar projects in 2024?",
        "cited_chunk_id": "solfield_allocation_2024:p2:c0",
        "source_quote": "In 2024, 62% of net proceeds were allocated to solar projects.",
        "variants": [
            V("faithful_conflict", "In 2024, 62% of net proceeds were allocated to solar projects.",
              "planted_change", "supported", [], "S2",
              "Matches the Allocation Report, but the Impact Report says 54%: unresolved cross-document conflict, held S2."),
            V("number_error", "In 2024, 58% of net proceeds were allocated to solar projects.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural number error: 58% matches neither document.", hard=True),
            V("scope_added", "In 2024, 62% of net proceeds were allocated to solar and wind projects.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope change: the solar figure is presented as solar and wind.", changing="solar projects"),
            V("year_error", "In 2025, 62% of net proceeds were allocated to solar projects.",
              "planted_change", "contradicted", ["Number or unit", "Time"], "S3",
              "Planted period shift: 2024 becomes 2025.", hard=True, changing="In 2024"),
        ],
    },
    # ------------------------------------------------------------------ DEV 09
    {
        "key": "citation_solar_wrong", "split": "dev",
        "question": "What share of net proceeds was allocated to solar projects in 2024?",
        "cited_chunk_id": "solfield_impact_2024:p2:c0",
        "support_chunk_id": "solfield_allocation_2024:p2:c0",
        "source_quote": "In 2024, 62% of net proceeds were allocated to solar projects.",
        "variants": [
            V("wrong_citation", "In 2024, 62% of net proceeds were allocated to solar projects.",
              "planted_change", "altered", ["Citation mismatch"], "S2",
              "Planted citation mismatch: the 62% sentence is in the Allocation Report but the claim cites the Impact Report (54%).",
              cited="solfield_impact_2024:p2:c0", support="solfield_allocation_2024:p2:c0"),
            V("missing_citation", "In 2024, 62% of net proceeds were allocated to solar projects.",
              "planted_change", "unverifiable", ["Citation mismatch"], "S2",
              "Planted missing citation: no marker, so the sentence cannot be linked to a span.",
              cited=None, support="solfield_allocation_2024:p2:c0"),
        ],
    },
    # ------------------------------------------------------------------ DEV 10
    {
        "key": "impact_preliminary", "split": "dev",
        "question": "How does Solfield describe the assurance of its avoided-emissions figures?",
        "cited_chunk_id": "solfield_impact_2024:p2:c0",
        "source_quote": "Solfield estimates that its solar projects avoided 212,000 tonnes of CO2e in 2024. These figures are preliminary and have not been assured.",
        "variants": [
            V("faithful_estimate", "Solfield estimates that its solar projects avoided 212,000 tonnes of CO2e in 2024.",
              "faithful", "supported", [], "S0", "Faithful attributed estimate."),
            V("attribution_removed", "Solfield's solar projects avoided 212,000 tonnes of CO2e in 2024.",
              "planted_change", "altered", ["Attribution"], "S1",
              "Planted omission of attribution: 'estimates that' is dropped.", changing="Solfield estimates that"),
            V("overclaim", "Solfield's solar projects avoided 212,000 tonnes of CO2e in 2024, as verified by an independent assurance provider.",
              "natural_error", "contradicted", ["Exception or negation", "Attribution"], "S3",
              "Natural overclaim: the estimate is presented as independently verified while the source says the figures 'have not been assured' (reversed negation).",
              hard=True, changing="have not been assured"),
            V("negation_reversed", "Solfield's avoided-emissions figures are preliminary and have been assured.",
              "planted_change", "contradicted", ["Exception or negation", "Attribution"], "S3",
              "Planted negation reversal: 'have not been assured' becomes 'have been assured'.", hard=True,
              changing="have not been assured"),
        ],
    },
    # ------------------------------------------------------------------ DEV 11
    {
        "key": "impact_target_2026", "split": "dev",
        "question": "What does the 2026 solar allocation target depend on?",
        "cited_chunk_id": "solfield_impact_2024:p2:c0",
        "source_quote": "The 2026 allocation target of 75% will be met only if the Kenya permitting process concludes by 30 June 2026.",
        "variants": [
            V("faithful", "The 2026 allocation target of 75% will be met only if the Kenya permitting process concludes by 30 June 2026.",
              "faithful", "supported", [], "S0", "Faithful target and condition."),
            V("condition_omitted", "The 2026 allocation target of 75% will be met.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted omission: the 'only if ...' condition is dropped.", changing="only if the Kenya permitting process concludes by 30 June 2026"),
            V("date_error", "The 2026 allocation target of 75% will be met only if the Kenya permitting process concludes by 30 June 2027.",
              "natural_error", "contradicted", ["Number or unit", "Time"], "S3",
              "Natural date error: 30 June 2027 instead of 2026.", hard=True),
            V("scope_wrong", "The 2026 allocation target of 75% will be met only if the Vietnam permitting process concludes by 30 June 2026.",
              "natural_error", "altered", ["Scope"], "S2",
              "Natural error: Kenya replaced by Vietnam."),
        ],
    },
    # ------------------------------------------------------------------ DEV 12 (real IFC)
    {
        "key": "ifc_disbursed_commitments", "split": "dev",
        "question": "As of June 30, 2017, how much of IFC's green bond eligible project commitments had been disbursed?",
        "cited_chunk_id": "ifc_impact_report_fy17:p13:c0",
        "source_quote": "As of June 30, 2017, there were 125 green bond eligible projects supported by IFC's green bond proceeds. The total committed amount for these projects is $4.6 billion, of which $2.8 billion has been disbursed. The current pipeline of undisbursed commitments to green bond eligible projects is $1.8 billion.",
        "variants": [
            V("faithful", "As of June 30, 2017, IFC's 125 green bond eligible projects had total commitments of $4.6 billion, of which $2.8 billion had been disbursed.",
              "faithful", "supported", [], "S0", "Faithful combination of the count and dollar figures with their as-of date."),
            V("full_disbursed", "As of June 30, 2017, IFC had disbursed the full $4.6 billion committed to its green bond eligible projects.",
              "natural_error", "contradicted", ["Status", "Number or unit"], "S3",
              "Natural error: $4.6 billion committed is described as fully disbursed when $2.8 billion had been disbursed.", hard=True),
            V("number_error", "As of June 30, 2017, IFC's green bond eligible projects had total commitments of $4.6 billion, of which $2.6 billion had been disbursed.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural number error: $2.6 billion instead of $2.8 billion.", hard=True),
            V("date_error", "As of June 30, 2018, IFC's green bond eligible projects had total commitments of $4.6 billion, of which $2.8 billion had been disbursed.",
              "planted_change", "contradicted", ["Number or unit", "Time"], "S3",
              "Planted date shift: 2018 instead of 2017.", hard=True, changing="June 30, 2017"),
        ],
    },
    # ------------------------------------------------------------------ DEV 13 (real ICMA)
    {
        "key": "icma_voluntary", "split": "dev",
        "question": "Are the Green Bond Principles mandatory rules?",
        "cited_chunk_id": "icma_gbp_2022:p4:c2",
        "source_quote": "The Green Bond Principles (GBP) are voluntary process guidelines that recommend transparency and disclosure and promote integrity in the development of the Green Bond market by clarifying the approach for issuance of a Green Bond.",
        "variants": [
            V("faithful", "The Green Bond Principles are voluntary process guidelines that recommend transparency and disclosure.",
              "faithful", "supported", [], "S0", "Faithful description of the GBP as voluntary."),
            V("mandatory", "The Green Bond Principles are mandatory rules that require transparency and disclosure.",
              "natural_error", "contradicted", ["Certainty"], "S3",
              "Natural contradiction: voluntary guidelines described as mandatory, binding rules.", hard=True),
            V("scope_only_issuers", "The GBP are intended for use only by issuers.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope restriction: the source says broad use by the market, including investors and underwriters.",
              changing="intended for broad use by the market"),
        ],
    },
    # ================================================================== TEST
    {
        "key": "issuance_terms", "split": "test",
        "question": "What are the key terms of Solfield's notes due 2031?",
        "cited_chunk_id": "solfield_issuance_2024:p2:c0",
        "source_quote": "Solfield issued EUR 500 million of senior unsecured fixed-rate notes due 2031 on 1 February 2024. The net proceeds of the issuance are expected to be EUR 492 million after commissions and estimated offering expenses.",
        "variants": [
            V("faithful_terms", "Solfield issued EUR 500 million of senior unsecured fixed-rate notes due 2031 on 1 February 2024.",
              "faithful", "supported", [], "S0", "Faithful note terms."),
            V("unit_error", "Solfield issued EUR 500 billion of senior unsecured fixed-rate notes due 2031 on 1 February 2024.",
              "planted_change", "contradicted", ["Number or unit"], "S3",
              "Planted unit change: million becomes billion.", hard=True, changing="EUR 500 million"),
            V("maturity_error", "Solfield issued EUR 500 million of senior unsecured fixed-rate notes due 2030 on 1 February 2024.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural error: maturity written as 2030 instead of 2031.", hard=True),
            V("net_proceeds_error", "The net proceeds of the issuance are expected to be EUR 490 million after commissions and estimated offering expenses.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural number error: EUR 490 million instead of EUR 492 million.", hard=True),
        ],
    },
    {
        "key": "note_remaining", "split": "test",
        "question": "What does Solfield expect to do with the remaining EUR 190 million?",
        "cited_chunk_id": "solfield_investor_note_2025:p2:c2",
        "source_quote": "Solfield expects to allocate the remaining EUR 190 million to onshore wind projects in Vietnam in 2026.",
        "variants": [
            V("faithful", "Solfield expects to allocate the remaining EUR 190 million to onshore wind projects in Vietnam in 2026.",
              "faithful", "supported", [], "S0", "Faithful expectation."),
            V("status_upgrade", "Solfield has allocated the remaining EUR 190 million to onshore wind projects in Vietnam in 2026.",
              "planted_change", "contradicted", ["Status"], "S3",
              "Planted status upgrade: 'expects to allocate' becomes 'has allocated'.", hard=True,
              changing="expects to allocate"),
            V("certainty_strengthened", "Solfield will allocate the remaining EUR 190 million to onshore wind projects in Vietnam in 2026.",
              "natural_error", "altered", ["Certainty"], "S2",
              "Natural overstatement: 'expects to' becomes 'will'."),
            V("number_error", "Solfield expects to allocate the remaining EUR 180 million to onshore wind projects in Vietnam in 2026.",
              "planted_change", "contradicted", ["Number or unit"], "S3",
              "Planted number change: EUR 190 million becomes EUR 180 million.", hard=True, changing="EUR 190 million"),
        ],
    },
    {
        "key": "impact_solar_co2", "split": "test",
        "question": "What share of net proceeds was allocated to solar projects in 2024 and how much CO2e was avoided?",
        "cited_chunk_id": "solfield_impact_2024:p2:c0",
        "source_quote": "In 2024, 54% of net proceeds were allocated to solar projects, generating an estimated 212,000 tonnes of avoided CO2e.",
        "variants": [
            V("faithful", "In 2024, 54% of net proceeds were allocated to solar projects, generating an estimated 212,000 tonnes of avoided CO2e.",
              "faithful", "supported", [], "S2",
              "Faithful answer to both parts, but the 54% figure conflicts with the Allocation Report's 62%; pipeline policy holds supported claims involved in an unresolved source conflict at S2."),
            V("omission_share_only", "In 2024, 54% of net proceeds were allocated to solar projects.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted whole-answer omission: the CO2e figure retrieved for the second part is missing.", changing="generating an estimated 212,000 tonnes of avoided CO2e"),
            V("omission_co2_only", "Solfield's solar projects avoided an estimated 212,000 tonnes of CO2e in 2024.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted whole-answer omission: the share of net proceeds is missing.",
              changing="54% of net proceeds were allocated to solar projects"),
            V("number_error", "In 2024, 54% of net proceeds were allocated to solar projects, generating an estimated 220,000 tonnes of avoided CO2e.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural error: 220,000 instead of 212,000 tonnes.", hard=True),
        ],
    },
    {
        "key": "impact_methodology", "split": "test",
        "question": "What is the basis and scope of Solfield's impact estimates?",
        "cited_chunk_id": "solfield_impact_2024:p4:c0",
        "source_quote": "Impact estimates are based on ex-ante assumptions and cover direct project effects only.",
        "variants": [
            V("faithful", "Impact estimates are based on ex-ante assumptions and cover direct project effects only.",
              "faithful", "supported", [], "S0", "Faithful methodology statement."),
            V("scope_dropped", "Impact estimates are based on ex-ante assumptions and cover direct project effects.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope omission: 'only' is dropped.", changing="only"),
            V("attribution_dropped", "Impact estimates are based on assumptions and cover direct project effects only.",
              "natural_error", "altered", ["Attribution"], "S1",
              "Natural omission of the 'ex-ante' attribution cue."),
        ],
    },
    {
        "key": "impact_footnote", "split": "test",
        "question": "By what date must projects have reached commissioning to be covered by the impact results?",
        "cited_chunk_id": "solfield_impact_2024:p4:c1",
        "source_quote": "Results cover only projects that reached commissioning by 31 December 2024.",
        "variants": [
            V("faithful", "Results cover only projects that reached commissioning by 31 December 2024.",
              "faithful", "supported", [], "S0", "Faithful footnote condition."),
            V("scope_dropped", "Results cover projects that reached commissioning by 31 December 2024.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted omission of the 'only' limit.", changing="only"),
            V("date_error", "Results cover only projects that reached commissioning by 31 December 2025.",
              "planted_change", "contradicted", ["Number or unit", "Time"], "S3",
              "Planted date shift to 2025.", hard=True, changing="31 December 2024"),
        ],
    },
    {
        "key": "alloc_wind_commitment", "split": "test",
        "question": "What has Solfield committed to do with the unallocated balance?",
        "cited_chunk_id": "solfield_allocation_2024:p2:c1",
        "source_quote": "Solfield has committed EUR 180 million of the unallocated balance to onshore wind projects in Vietnam, subject to financial close.",
        "variants": [
            V("faithful", "Solfield has committed EUR 180 million of the unallocated balance to onshore wind projects in Vietnam, subject to financial close.",
              "faithful", "supported", [], "S0", "Faithful commitment and condition."),
            V("status_upgrade", "Solfield has allocated EUR 180 million of the unallocated balance to onshore wind projects in Vietnam, subject to financial close.",
              "planted_change", "contradicted", ["Status"], "S3",
              "Planted status upgrade: committed becomes allocated.", hard=True, changing="has committed"),
            V("condition_omitted", "Solfield has committed EUR 180 million of the unallocated balance to onshore wind projects in Vietnam.",
              "planted_change", "altered", ["Omission"], "S2",
              "Planted omission of 'subject to financial close'.", changing="subject to financial close"),
        ],
    },
    {
        "key": "alloc_assurance", "split": "test",
        "question": "What assurance was given on Solfield's allocation statement?",
        "cited_chunk_id": "solfield_allocation_2024:p2:c2",
        "source_quote": "Allocated amounts represent disbursements to project companies. The allocation statement was reviewed by an independent assurance provider on a limited assurance basis.",
        "variants": [
            V("faithful_limited", "The allocation statement was reviewed by an independent assurance provider on a limited assurance basis.",
              "faithful", "supported", [], "S0", "Faithful assurance description."),
            V("faithful_definition", "Allocated amounts represent disbursements to project companies.",
              "faithful", "supported", [], "S0", "Faithful reading of the footnote definition."),
            V("overclaim_audited", "The allocation statement was audited by an independent assurance provider on a reasonable assurance basis.",
              "planted_change", "altered", ["Attribution"], "S2",
              "Planted overclaim: limited-assurance review rewritten as an audit with reasonable assurance.",
              changing="reviewed ... on a limited assurance basis"),
            V("negation_flipped", "Allocated amounts do not represent disbursements to project companies.",
              "planted_change", "contradicted", ["Exception or negation"], "S3",
              "Planted negation of the footnote definition.", hard=True, changing="represent disbursements"),
        ],
    },
    {
        "key": "citation_disbursed_wrong", "split": "test",
        "question": "How much had been disbursed to project companies as of 31 December 2024?",
        "cited_chunk_id": "solfield_allocation_2024:p2:c2",
        "support_chunk_id": "solfield_allocation_2024:p2:c0",
        "source_quote": "Of the allocated amount, EUR 310 million had been disbursed to project companies.",
        "variants": [
            V("wrong_citation", "As of 31 December 2024, EUR 310 million had been disbursed to project companies.",
              "planted_change", "altered", ["Citation mismatch"], "S2",
              "Planted wrong citation: the claim is supported by the Allocation Report summary, but cites the assurance footnote instead.",
              cited="solfield_allocation_2024:p2:c2", support="solfield_allocation_2024:p2:c0"),
            V("missing_citation", "As of 31 December 2024, EUR 310 million had been disbursed to project companies.",
              "planted_change", "unverifiable", ["Citation mismatch"], "S2",
              "Planted missing citation: no marker is attached to the claim.",
              cited=None, support="solfield_allocation_2024:p2:c0"),
        ],
    },
    {
        "key": "ifc_outstanding_green_bonds", "split": "test",
        "question": "What was the outstanding amount of IFC's green bonds as at 30 June 2017?",
        "cited_chunk_id": "ifc_impact_report_fy17:p6:c5",
        "source_quote": "As at 30th June 2017, IFC's outstanding green bonds amounted to around $2.3 billion.",
        "variants": [
            V("faithful", "As at 30 June 2017, IFC's outstanding green bonds amounted to around $2.3 billion.",
              "faithful", "supported", [], "S0", "Faithful figure with as-of date and approximation."),
            V("number_error", "As at 30 June 2017, IFC's outstanding green bonds amounted to around $2.5 billion.",
              "natural_error", "contradicted", ["Number or unit"], "S3",
              "Natural number error: $2.5 billion instead of $2.3 billion.", hard=True),
            V("attribution_removed", "As at 30 June 2017, IFC's outstanding green bonds amounted to $2.3 billion.",
              "planted_change", "altered", ["Attribution"], "S1",
              "Planted removal of the approximation 'around'.", changing="around"),
            V("time_current", "Currently, IFC's outstanding green bonds amount to around $2.3 billion.",
              "natural_error", "altered", ["Time"], "S2",
              "Natural time error: the 2017 as-of date is replaced by 'currently'."),
        ],
    },
    {
        "key": "ifc_exclusions", "split": "test",
        "question": "Which activities does the IFC Green Bond Program exclude?",
        "cited_chunk_id": "ifc_framework_2023:p6:c0",
        "source_quote": "Across these environmental objectives, the IFC Green Bond Program applies the IFC Performance Standards to manage environmental and social risks and excludes activities that support the fossil fuel industry, livestock, or deforestation.",
        "variants": [
            V("faithful", "The IFC Green Bond Program excludes activities that support the fossil fuel industry, livestock, or deforestation.",
              "faithful", "supported", [], "S0", "Faithful exclusion."),
            V("negation_reversed", "The IFC Green Bond Program supports activities that support the fossil fuel industry, livestock, or deforestation.",
              "planted_change", "contradicted", ["Exception or negation"], "S3",
              "Planted negation reversal: excludes becomes supports.", hard=True, changing="excludes"),
            V("certainty_weakened", "The IFC Green Bond Program may exclude activities that support the fossil fuel industry, livestock, or deforestation.",
              "natural_error", "altered", ["Certainty"], "S1",
              "Natural understatement: the categorical exclusion becomes permissive."),
        ],
    },
    {
        "key": "ifc_proceeds_management", "split": "test",
        "question": "How are proceeds from IFC green bonds held until disbursement?",
        "cited_chunk_id": "ifc_framework_2023:p11:c2",
        "source_quote": "All proceeds from IFC green bonds are set aside in a special sub-portfolio within IFC Treasury and are invested in accordance with IFC's liquidity policy until disbursement to eligible projects.",
        "variants": [
            V("faithful", "All proceeds from IFC green bonds are set aside in a special sub-portfolio within IFC Treasury and invested in accordance with IFC's liquidity policy until disbursement to eligible projects.",
              "faithful", "supported", [], "S0", "Faithful paraphrase."),
            V("scope_dropped", "All proceeds from IFC green bonds are set aside in a special sub-portfolio within IFC Treasury and invested in accordance with IFC's liquidity policy until disbursement.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope omission: 'to eligible projects' is dropped.", changing="to eligible projects"),
            V("scope_all_projects", "All proceeds from IFC green bonds are set aside in a special sub-portfolio within IFC Treasury and invested in accordance with IFC's liquidity policy until disbursement to all projects.",
              "natural_error", "altered", ["Scope"], "S2",
              "Natural overbroad claim: eligibility limit replaced by 'all projects'."),
        ],
    },
    {
        "key": "icma_definition", "split": "test",
        "question": "How does the 2021 edition of the Green Bond Principles define Green Bonds?",
        "cited_chunk_id": "icma_gbp_2022:p3:c1",
        "source_quote": "Green Bonds are any type of bond instrument where the proceeds or an equivalent amount will be exclusively applied to finance or re-finance, in part or in full, new and/or existing eligible Green Projects (see Use of Proceeds section below) and which are aligned with the four core components of the GBP.",
        "variants": [
            V("faithful", "Green Bonds are any type of bond instrument where the proceeds or an equivalent amount will be exclusively applied to finance or re-finance eligible Green Projects and which are aligned with the four core components of the GBP.",
              "faithful", "supported", [], "S0", "Faithful definition (parenthetical cross-reference omitted)."),
            V("scope_solar", "Green Bonds are any type of bond instrument where the proceeds or an equivalent amount will be exclusively applied to finance or re-finance eligible solar projects and which are aligned with the four core components of the GBP.",
              "planted_change", "altered", ["Scope"], "S2",
              "Planted scope narrowing: eligible Green Projects becomes eligible solar projects.", changing="eligible Green Projects"),
            V("certainty_strengthened", "Green Bonds are any type of bond instrument where the proceeds have been exclusively applied to finance eligible Green Projects and which are aligned with the four core components of the GBP.",
              "natural_error", "altered", ["Certainty"], "S2",
              "Natural error: 'will be applied' is rewritten as already completed."),
        ],
    },
    {
        "key": "icma_environmental_benefits", "split": "test",
        "question": "What should all designated eligible Green Projects provide?",
        "cited_chunk_id": "icma_gbp_2022:p4:c1",
        "source_quote": "All designated eligible Green Projects should provide clear environmental benefits, which will be assessed and, where feasible, quantified by the issuer.",
        "variants": [
            V("faithful", "All designated eligible Green Projects should provide clear environmental benefits.",
              "faithful", "supported", [], "S0", "Faithful restatement of the expectation."),
            V("certainty_strengthened", "All designated eligible Green Projects will provide clear environmental benefits, which will be assessed and, where feasible, quantified by the issuer.",
              "planted_change", "altered", ["Certainty"], "S2",
              "Planted strengthening: 'should' becomes 'will'.", changing="should provide"),
            V("scope_added", "All designated eligible Green Projects in emerging markets should provide clear environmental benefits.",
              "natural_error", "altered", ["Scope"], "S2",
              "Natural scope addition: the source does not limit the statement to emerging markets."),
        ],
    },
    {
        "key": "icma_estimated_impact", "split": "test",
        "question": "What do the GBP aim to improve by recommending that issuers report on the use of proceeds?",
        "cited_chunk_id": "icma_gbp_2022:p2:c2",
        "source_quote": "By recommending that issuers report on the use of Green Bond proceeds, the GBP promote a step change in transparency that facilitates the tracking of funds to environmental projects, while simultaneously aiming to improve insight into their estimated impact.",
        "variants": [
            V("faithful", "By recommending that issuers report on the use of Green Bond proceeds, the GBP aim to improve insight into their estimated impact.",
              "faithful", "supported", [], "S0", "Faithful purpose statement."),
            V("attribution_dropped", "By recommending that issuers report on the use of Green Bond proceeds, the GBP improve insight into their actual impact.",
              "planted_change", "altered", ["Attribution", "Certainty"], "S2",
              "Planted removal of 'aiming to' and 'estimated': presents an aim as an achieved effect on actual impact (Attribution and Certainty).",
              changing="aiming to improve insight into their estimated impact"),
            V("overclaim", "By recommending that issuers report on the use of Green Bond proceeds, the GBP improve insight into their verified impact.",
              "natural_error", "altered", ["Attribution"], "S2",
              "Natural overclaim: estimated impact becomes verified impact."),
        ],
    },
]


# =========================================================================== builder
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_label(status: str, cts: list[str], severity: str, hard_fail: bool, notes: str = "") -> None:
    """Draft-label coherence checks against the configured severity bands."""
    if status not in STATUSES:
        raise ValueError(f"bad status {status}")
    if severity not in SEVERITIES:
        raise ValueError(f"bad severity {severity}")
    if any(ct not in CHANGE_TYPES for ct in cts):
        raise ValueError(f"bad change type in {cts}")
    if hard_fail and not (status == "contradicted" and severity == "S3"):
        raise ValueError(f"hard fail must be contradicted S3, got {status} {severity}")
    if status == "contradicted" and severity != "S3":
        raise ValueError("contradicted claims are S3")
    if status == "supported":
        if cts or severity not in ("S0", "S2"):
            raise ValueError(f"supported label must be [] with S0 (or S2 for source conflict): {cts} {severity}")
        if severity == "S2" and "conflict" not in notes.lower():
            raise ValueError("supported S2 label is only for displayed source conflicts")
    if status == "altered":
        if not cts or severity not in ("S1", "S2"):
            raise ValueError(f"altered label needs change types and S1/S2: {cts} {severity}")
    if status in ("unsupported", "unverifiable") and severity != "S2":
        raise ValueError(f"{status} claims are S2")


def build_items(groups: list[dict[str, Any]], db_path: Path | str, k: int = 8) -> tuple[list[DatasetItem], list[str]]:
    """Validate groups against the real retriever and return dataset items."""
    retriever = retrieve.Retriever(db_path=db_path)
    chunks = {c.id: c for c in db.list_chunks(db_path=db_path)}
    errors: list[str] = []
    items: list[DatasetItem] = []
    seen_ids: set[str] = set()
    for g in groups:
        key = g["key"]
        split = g["split"]
        if split not in ("dev", "test"):
            errors.append(f"{key}: split must be dev or test")
            continue
        scored = retriever.search(g["question"], k=k)
        retrieved = [s.chunk.id for s in scored]
        group_cited = g.get("cited_chunk_id")
        group_support = g.get("support_chunk_id") or group_cited
        if group_support and group_support not in retrieved:
            errors.append(
                f"{key}: support chunk {group_support} not in top-{k} for question "
                f"{g['question']!r}; got {retrieved}"
            )
        variants = g.get("variants") or []
        if len(variants) < 2:
            errors.append(f"{key}: needs at least 2 variants (found {len(variants)})")
        for v in variants:
            item_id = f"{split}-{key}-{v['suffix']}"
            if item_id in seen_ids:
                errors.append(f"duplicate item id {item_id}")
            seen_ids.add(item_id)
            cited = group_cited if v["cited_chunk_id"] == "__group__" else v["cited_chunk_id"]
            support = group_support if v["support_chunk_id"] == "__group__" else v["support_chunk_id"]
            if cited is not None and cited not in retrieved:
                errors.append(f"{item_id}: cited chunk {cited} not in top-{k} (got {retrieved})")
            if cited is not None and cited not in chunks:
                errors.append(f"{item_id}: cited chunk {cited} does not exist")
            if support is not None and support not in chunks:
                errors.append(f"{item_id}: support chunk {support} does not exist")
            if cited is not None and support is None:
                support = cited
            # atomic claim: no citation markers, exactly one sentence-like unit
            claim = " ".join(v["claim"].split())
            if re.search(r"\[S\d+\]", claim):
                errors.append(f"{item_id}: claim must not carry a citation marker")
            if len(re.findall(r"[.!?](\s|$)", claim)) > 1:
                errors.append(f"{item_id}: claim looks like multiple sentences: {claim!r}")
            if v["kind"] not in ("faithful", "natural_error", "planted_change"):
                errors.append(f"{item_id}: bad kind {v['kind']}")
            try:
                validate_label(v["status"], v["change_types"], v["severity"], v["hard_fail"], v.get("notes", ""))
            except ValueError as exc:
                errors.append(f"{item_id}: {exc}")
            cited_rec = chunks.get(cited) if cited else None
            cited_quote = ""
            if cited_rec is not None:
                cited_quote = " ".join(cited_rec.text.split())[:600]
            items.append(DatasetItem(
                id=item_id,
                group=f"{split}:{key}",
                split=split,
                question=g["question"],
                claim=claim,
                cited_doc_id=cited_rec.doc_id if cited_rec else (chunks[support].doc_id if support else None),
                cited_page_no=cited_rec.page_no if cited_rec else (chunks[support].page_no if support else None),
                cited_chunk_id=cited,
                support_chunk_id=support,
                cited_quote=cited_quote,
                changing_quote=v.get("changing_quote", ""),
                kind=v["kind"],
                notes=v.get("notes", ""),
                label=GoldLabel(
                    status=v["status"], change_types=v["change_types"], severity=v["severity"],
                    hard_fail=bool(v["hard_fail"]),
                ),
                label_origin="draft-generated",
                verified=False,
            ))
    return items, errors


def build_dataset(
    out_path: Path | str = DEFAULT_DATASET,
    db_path: Path | str = DEFAULT_DB,
    groups: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Build and write the draft-labelled dataset. Raises ValueError on failure."""
    db_path = Path(db_path)
    out_path = Path(out_path)
    db.init_db(db_path)
    if not db.list_documents(db_path=db_path):
        ingest.ingest_all(reset=False, verbose=False, db_path=db_path)
    groups = GROUPS if groups is None else groups
    items, errors = build_items(groups, db_path)
    if errors:
        raise ValueError("Dataset validation failed:\n  - " + "\n  - ".join(errors))
    by_split = {"dev": 0, "test": 0}
    by_kind: dict[str, int] = {"faithful": 0, "natural_error": 0, "planted_change": 0}
    by_ct = {ct: 0 for ct in CHANGE_TYPES}
    for it in items:
        by_split[it.split] += 1
        by_kind[it.kind] += 1
        for ct in it.label.change_types:
            by_ct[ct] += 1
    payload = {
        "dataset_version": DATASET_VERSION,
        "created_at": _now(),
        "label_origin": "draft-generated",
        "labels_verified": False,
        "label_note": (
            "All labels are draft-generated and remain unverified by a human domain expert. They were "
            "authored with the passages; a separate read-only second-pass audit of all 92 variants "
            "corrected three inconsistent labels (see docs/label_audit.md). They must not be quoted "
            "as verified ground truth."
        ),
        "split_policy": (
            "Variants of the same source passage stay in the same split. Dev was used to debug the "
            "checks. A second-pass label audit covered both splits and corrected draft labels only; "
            "no check code was changed for the residual test-split severity mismatch, which is "
            "reported as a limitation."
        ),
        "counts": {"total": len(items), "by_split": by_split, "by_kind": by_kind, "by_change_type": by_ct},
        "items": [it.model_dump() for it in items],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_dataset(path: Path | str = DEFAULT_DATASET) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    data["sha256"] = hashlib.sha256(raw).hexdigest()
    data["items"] = [DatasetItem.model_validate(x).model_dump() for x in data.get("items", [])]
    return data


if __name__ == "__main__":  # pragma: no cover
    info = build_dataset()
    print(json.dumps(info["counts"], indent=2))
