"""Explainable fraud-review rules for the synthetic collision claims."""

from decimal import Decimal
import re

from vericlaim.evidence import add_evidence, find_evidence
from vericlaim.settings import FRAUD_REVIEW_THRESHOLD

AMOUNT_MISMATCH_WEIGHT = 0.4
EARLY_ESTIMATE_WEIGHT = 0.45
MINIMUM_AMOUNT_DIFFERENCE = Decimal("100")
RELATIVE_AMOUNT_TOLERANCE = Decimal("0.2")
MINIMUM_PHOTO_COVERAGE = 0.025
MINIMUM_PHOTO_PIXEL_SCORE = 0.55
PHOTO_DOMINANCE_RATIO = 1.5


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


def assess_photo_fraud_check(store: dict) -> None:
    """Record photo uncertainty separately from the advisory historical score."""
    events = find_evidence(store, "incident_type")
    if not events or events[0]["attributes"]["value"] != "collision":
        return

    reports = find_evidence(store, "reported_damage")
    photos = find_evidence(store, "damage_prediction")
    benchmarks = find_evidence(store, "fraud_benchmark")
    if not (reports or photos):
        return

    sources = reports + photos + benchmarks
    historical_flag = benchmarks[0]["attributes"]["flagged"] if benchmarks else None
    declared = reports[0]["attributes"] if len(reports) == 1 else None
    status = "unavailable"
    explanation = "The comparison needs one declared damage type and one analyzed photo."
    leading = None
    if len(photos) == 1:
        findings = photos[0]["attributes"]["findings"]
        credible = sorted(
            (item for item in findings
             if item["pixel_fraction"] >= MINIMUM_PHOTO_COVERAGE
             and item.get("mean_pixel_score", 0) >= MINIMUM_PHOTO_PIXEL_SCORE),
            key=lambda item: item["pixel_fraction"], reverse=True,
        )
        if not credible:
            status = "inconclusive"
            explanation = "The photo model found no sufficiently supported damage region."
        elif not declared:
            explanation = "The damage was analyzed, but no declared damage type was supplied for comparison."
        elif any(item["class_id"] == declared["value"] for item in credible):
            status = "supports_report"
            explanation = "The reported damage type appears among the photo model's stronger predictions."
        elif credible and (
            len(credible) == 1
            or credible[0]["pixel_fraction"] >= PHOTO_DOMINANCE_RATIO * credible[1]["pixel_fraction"]
        ):
            status = "possible_mismatch"
            leading = credible[0]
            explanation = (
                f"The strongest photo prediction is {leading['label'].lower()}. "
                f"The model found no strong region for the reported {declared['label'].lower()}."
            )
        else:
            status = "inconclusive"
            explanation = "The photo model found no clear alternative to the reported damage type."

    requires_review = status in {"possible_mismatch", "inconclusive"} or bool(declared and not photos)
    add_evidence(
        store,
        "ev-form-photo-fraud-check",
        "form",
        "photo-fraud-check",
        explanation,
        kind="photo_fraud_check",
        status=status,
        reported_label=declared["label"] if declared else None,
        leading_prediction=leading,
        historical_flag=historical_flag,
        requires_review=requires_review,
        evidence_ids=[item["evidence_id"] for item in sources],
    )
