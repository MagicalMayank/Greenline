"""Scripted mock-mode scenarios for the Solfield synthetic pack.

These are fixtures that exercise the verification pipeline without an API key.
They are not model output and are never evidence of model accuracy.
Template tokens like [[needle]] are replaced with the marker of the retrieved
passage containing `needle`; if that passage was not retrieved the script is
skipped and the extractive mock answer is used instead.
"""
from __future__ import annotations

DEMO_SCENARIOS = [
    {
        "key": "use_of_proceeds",
        "title": "Use of proceeds: 'intends to allocate' vs 'has allocated'",
        "question": "How does Solfield intend to use the proceeds of its green bonds?",
        "answer": (
            "Solfield has allocated the net proceeds of its green bonds to eligible solar and wind projects in "
            "Kenya and Vietnam [[intends to allocate]]."
        ),
        "corrected_answer": (
            "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind projects "
            "in Kenya and Vietnam [[intends to allocate]]."
        ),
        "purpose": (
            "Trap answer rewrites the framework's 'intends to allocate' as 'has allocated' (certainty + status). "
            "The corrected answer restores the source wording."
        ),
    },
    {
        "key": "solar_share_conflict",
        "title": "Solar share in 2024: conflicting documents",
        "question": "What share of the net proceeds was allocated to solar projects in 2024?",
        "answer": "In 2024, 62% of net proceeds were allocated to solar projects [[62% of net proceeds]].",
        "purpose": (
            "The Allocation Report says 62% while the Impact Report says 54%. The claim matches its cited source, "
            "but the cross-document conflict must be shown and held for review, not silently resolved."
        ),
    },
    {
        "key": "disbursed",
        "title": "Disbursed amount as of 31 December 2024",
        "question": "How much of the net proceeds had been disbursed to project companies as of 31 December 2024?",
        "answer": (
            "As of 31 December 2024, EUR 310 million had been disbursed to project companies "
            "[[EUR 310 million had been disbursed]]."
        ),
        "purpose": "Faithful claim with an exact page span and as-of date; released.",
    },
    {
        "key": "rooftop_exclusion",
        "title": "Rooftop solar exclusion",
        "question": "Does Solfield's Green Bond Framework allow rooftop solar?",
        "answer": "Rooftop solar is excluded from eligibility [[Rooftop solar is excluded]].",
        "purpose": "Negation preserved from the source; released.",
    },
    {
        "key": "solar_and_co2",
        "title": "Two-part question (omission + conflict)",
        "question": (
            "What share of net proceeds was allocated to solar projects in 2024, and how much CO2e was avoided?"
        ),
        "answer": "In 2024, 62% of net proceeds were allocated to solar projects [[62% of net proceeds]].",
        "corrected_answer": (
            "In 2024, 54% of net proceeds were allocated to solar projects, generating an estimated 212,000 tonnes "
            "of avoided CO2e [[54% of net proceeds]]."
        ),
        "purpose": (
            "The answer omits the avoided-emissions figure that the retrieved evidence provides (212,000 tonnes, "
            "an estimate), and the 62% figure conflicts with the Impact Report's 54%. Held for review."
        ),
    },
]

DEMO_BY_KEY = {s["key"]: s for s in DEMO_SCENARIOS}
