"""Regression tests from the second-pass draft-label audit.

They cover the two deterministic checker gaps found on dev-split labels and
keep the three corrected draft labels valid and explicit.
"""
from __future__ import annotations

from greenline import checks, config, eval_dataset


def test_shared_conditional_phrase_does_not_hide_certainty_strengthening():
    rules = config.load_rules()
    source = (
        "Solfield will publish an allocation report and an impact report within twelve months "
        "of each issuance, subject to internal review."
    )
    claim = (
        "Solfield publishes an allocation report and an impact report within twelve months "
        "of each issuance, subject to internal review."
    )
    out = checks.check_certainty(claim, source, rules)
    assert len(out) == 1
    f = out[0]
    assert (f.code, f.change_type, f.severity, f.hard_fail) == (
        "certainty_strengthened", "Certainty", "S2", False,
    )
    # The faithful wording sharing the same cues must stay clean.
    assert checks.check_certainty(source, source, rules) == []


def test_negated_assurance_in_another_sentence_is_a_hard_negation_reversal():
    rules = config.load_rules()
    source = (
        "Solfield estimates that its solar projects avoided 212,000 tonnes of CO2e in 2024. "
        "These figures are preliminary and have not been assured."
    )
    claim = (
        "Solfield's solar projects avoided 212,000 tonnes of CO2e in 2024, "
        "as verified by an independent assurance provider."
    )
    best = "Solfield estimates that its solar projects avoided 212,000 tonnes of CO2e in 2024."
    out = checks.run_checks(claim, best, best, rules, source_text=source)
    reversals = [f for f in out if f.code == "negation_reversed"]
    assert len(reversals) == 1
    f = reversals[0]
    assert (f.change_type, f.severity, f.hard_fail) == ("Exception or negation", "S3", True)
    assert "not been assured" in f.detail
    assert any(x.code == "attribution_verified_claim" for x in out)

    # Saying the figures were not assured, with negation, is not a reversal.
    faithful = "Solfield estimates that its solar projects avoided 212,000 tonnes of CO2e in 2024, and the figures have not been assured."
    clean = checks.run_checks(faithful, faithful, faithful, rules, source_text=source)
    assert not any(x.code == "negation_reversed" and x.hard_fail for x in clean)


def test_audited_labels_are_valid_and_expected(ingested_db):
    items, errors = eval_dataset.build_items(eval_dataset.GROUPS, db_path=ingested_db)
    assert not errors
    by_id = {it.id: it for it in items}
    for it in items:
        eval_dataset.validate_label(
            it.label.status, list(it.label.change_types), it.label.severity,
            it.label.hard_fail, it.notes,
        )
    a = by_id["dev-fw_reporting_condition-certainty_strengthened"].label
    assert (a.status, list(a.change_types), a.severity, a.hard_fail) == (
        "altered", ["Certainty"], "S2", False,
    )
    b = by_id["dev-impact_preliminary-overclaim"].label
    assert (b.status, list(b.change_types), b.severity, b.hard_fail) == (
        "contradicted", ["Exception or negation", "Attribution"], "S3", True,
    )
    c = by_id["test-icma_estimated_impact-attribution_dropped"].label
    assert (c.status, list(c.change_types), c.severity, c.hard_fail) == (
        "altered", ["Attribution", "Certainty"], "S2", False,
    )
