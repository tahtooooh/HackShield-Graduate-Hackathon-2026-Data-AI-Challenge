"""Explainable fraud-review rules for the synthetic collision claims."""

from decimal import Decimal
import re

from vericlaim.evidence import find_evidence
from vericlaim.settings import FRAUD_REVIEW_THRESHOLD

AMOUNT_MISMATCH_WEIGHT = 0.4
EARLY_ESTIMATE_WEIGHT = 0.45
MINIMUM_AMOUNT_DIFFERENCE = Decimal("100")
RELATIVE_AMOUNT_TOLERANCE = Decimal("0.2")


_PART_TERMS = {
    "bumper": re.compile(r"\b(?:bumpers?|pare[- ]chocs?)\b", re.IGNORECASE),
    "door": re.compile(r"\b(?:doors?|portieres?|portières?)\b", re.IGNORECASE),
    "fender": re.compile(r"\b(?:fenders?|ailes?|wings?)\b", re.IGNORECASE),
}
_EXCLUSIVE_IMPACT = re.compile(
    r"\b(?:only|exclusively|uniquement|seulement)\b", re.IGNORECASE
)


def _find_amount_mismatches(store: dict, claimed_amount: dict) -> list[dict]:
    signals = []
    declared_amount = Decimal(str(claimed_amount["attributes"]["value"]))

    for estimate in find_evidence(store, "repair_amount"):
        estimate_amount = Decimal(str(estimate["attributes"]["value"]))
        tolerance = max(
            MINIMUM_AMOUNT_DIFFERENCE,
            estimate_amount * RELATIVE_AMOUNT_TOLERANCE,
        )
        if abs(declared_amount - estimate_amount) > tolerance:
            signals.append(
                {
                    "code": "amount_mismatch",
                    "contribution": AMOUNT_MISMATCH_WEIGHT,
                    "explanation": (
                        "The claimed amount differs materially from the repair estimate."
                    ),
                    "evidence_ids": [
                        claimed_amount["evidence_id"],
                        estimate["evidence_id"],
                    ],
                }
            )

    return signals


def _find_early_estimates(store: dict, incident_date: dict) -> list[dict]:
    signals = []
    for estimate in find_evidence(store, "repair_date"):
        if estimate["attributes"]["value"] < incident_date["attributes"]["value"]:
            signals.append(
                {
                    "code": "estimate_predates_incident",
                    "contribution": EARLY_ESTIMATE_WEIGHT,
                    "explanation": "The repair estimate predates the declared incident.",
                    "evidence_ids": [
                        incident_date["evidence_id"],
                        estimate["evidence_id"],
                    ],
                }
            )

    return signals


def _repair_area_conflict(store: dict) -> list[dict]:
    """Return evidence for a clear conflict in this prototype's limited vocabulary."""
    descriptions = find_evidence(store, "description")
    repair_areas = find_evidence(store, "repair_area")
    if len(descriptions) != 1 or not repair_areas:
        return []
    description = descriptions[0]["attributes"]["value"]
    if not _EXCLUSIVE_IMPACT.search(description) or re.search(
        r"\b(?:not only|pas seulement)\b", description, re.IGNORECASE
    ):
        return []

    declared = {
        part for part, pattern in _PART_TERMS.items() if pattern.search(description)
    }
    if len(declared) != 1:
        return []

    # An unfamiliar or matching estimate prevents a confident contradiction.
    for area in repair_areas:
        documented = {
            part
            for part, pattern in _PART_TERMS.items()
            if pattern.search(area["attributes"]["value"])
        }
        if not documented or not documented.isdisjoint(declared):
            return []
    return descriptions + repair_areas


def assess_fraud_and_consistency(store: dict) -> None:
    """Record supported contradictions without treating missing files as fraud."""
    event_types = find_evidence(store, "incident_type")
    if not event_types or event_types[0]["attributes"]["value"] != "collision":
        return

    incident_date = find_evidence(store, "incident_date")[0]
    claimed_amount = find_evidence(store, "claimed_amount")[0]
    signals = _find_amount_mismatches(store, claimed_amount)
    signals.extend(_find_early_estimates(store, incident_date))

    # Repeated documents showing the same issue must not inflate its weight.
    contributions = {signal["code"]: signal["contribution"] for signal in signals}
    score = round(min(1.0, sum(contributions.values())), 2)
    explanations = [signal["explanation"] for signal in signals]

    store["fraud"] = {
        "score": score,
        "signals": explanations,
        "signal_details": signals,
        "review_threshold": FRAUD_REVIEW_THRESHOLD,
        "method": "documented_heuristic_not_a_probability",
    }
    store["consistency"] = {
        "status": "inconsistent" if signals else "consistent",
        "issues": explanations.copy(),
    }

    conflicting_areas = _repair_area_conflict(store)
    if conflicting_areas:
        message = "The reported impact is limited to a different part than the repair estimate lists."
        store["consistency"]["status"] = "inconsistent"
        store["consistency"]["issues"].append(message)
        store["consistency"]["repair_area_conflict"] = {
            "explanation": message,
            "evidence_ids": [item["evidence_id"] for item in conflicting_areas],
        }
