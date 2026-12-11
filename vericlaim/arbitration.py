"""Make coverage decisions using validated evidence, never raw claim files."""

from copy import deepcopy

from vericlaim.evidence import find_evidence
from vericlaim.money import calculate_payment
from vericlaim.settings import FRAUD_REVIEW_THRESHOLD
from vericlaim.validation import validate_decision, validate_store


def _build_reason(
    text: str,
    evidence: list[dict],
    clause_ids: list[str],
    clauses: dict[str, dict],
) -> dict | None:
    # A missing clause must cause abstention, not an invented citation.
    if any(clause_id not in clauses for clause_id in clause_ids):
        return None

    references = [item["evidence_id"] for item in evidence]
    references.extend(clauses[clause_id]["evidence_id"] for clause_id in clause_ids)
    if not references:
        return None

    return {"text": text, "evidence_ids": list(dict.fromkeys(references))}


def _fallback_reason(store: dict) -> dict | None:
    available = (
        find_evidence(store, "incident_type")
        + find_evidence(store, "policy")
        + find_evidence(store, "incident_date")
        + find_evidence(store, "processing_error")
    )
    if not available:
        available = store["evidences"][:1]

    return _build_reason(
        "Available evidence or contract clauses are insufficient for an automatic decision.",
        available,
        [],
        {},
    )


def _build_decision(
    store: dict,
    reason: dict | None,
    decision: str = "undetermined",
    route: str = "human_review",
    eligible_amount: float | None = None,
) -> dict:
    if reason is None:
        decision, route, eligible_amount = "undetermined", "human_review", None
        reason = _fallback_reason(store)

    reasons = [reason] if reason else []
    citations = list(
        dict.fromkeys(
            evidence_id for item in reasons for evidence_id in item["evidence_ids"]
        )
    )
    evidence_by_id = {item["evidence_id"]: item for item in store["evidences"]}
    clause_citations = [
        evidence_by_id[evidence_id]["attributes"]["clause_id"]
        for evidence_id in citations
        if evidence_by_id[evidence_id].get("attributes", {}).get("kind") == "clause"
    ]

    needs_review = route != "automatic"
    fraud_score = store["fraud"]["score"]
    if fraud_score >= FRAUD_REVIEW_THRESHOLD:
        fraud_risk = "high"
    else:
        fraud_risk = "unknown" if needs_review else "low"

    confidence = 0.0
    if not needs_review:
        confidence = min(evidence_by_id[item]["confidence"] for item in citations)

    result = {
        "claim_id": store["claim_id"],
        "decision": decision,
        "route": route,
        "fraud_score": fraud_score,
        "fraud_risk": fraud_risk,
        "fraud_signals": deepcopy(store["fraud"].get("signal_details", [])),
        "eligible_amount_eur": eligible_amount,
        "citations": citations,
        "clause_citations": clause_citations,
        "confidence": confidence,
        "confidence_method": "minimum_source_confidence_not_a_calibrated_probability",
        "needs_human_review": needs_review,
        "explanation": " ".join(item["text"] for item in reasons),
        "reasons": reasons,
    }
    validate_decision(result, store)
    return result


def _decide_collision(store: dict, clauses: dict[str, dict]) -> dict:
    event = find_evidence(store, "incident_type")
    policy = find_evidence(store, "policy")
    dates = find_evidence(store, "incident_date")
    estimates = find_evidence(store, "repair_amount")
    terms = policy[0]["attributes"]
    incident_date = dates[0]["attributes"]["value"]

    if not terms["effective_from"] <= incident_date <= terms["effective_to"]:
        reason = _build_reason(
            "The incident is outside the policy effective dates.",
            dates + policy,
            ["C-01"],
            clauses,
        )
        return _build_decision(store, reason, decision="not_covered", route="automatic")

    if "collision_damage" not in terms["coverage"]:
        # C-01 does not define every product's coverage scope; ask for review.
        reason = _build_reason(
            "The supplied policy does not list collision coverage; confirm the product terms.",
            event + policy,
            ["C-01", "C-03"],
            clauses,
        )
        return _build_decision(store, reason)

    if not estimates:
        reason = _build_reason(
            "Repair evidence is missing; the amount cannot be validated.",
            find_evidence(store, "attachment_manifest"),
            ["C-03"],
            clauses,
        )
        return _build_decision(store, reason)

    estimate_amounts = {estimate["attributes"]["value"] for estimate in estimates}
    if len(estimate_amounts) > 1:
        reason = _build_reason(
            "Repair documents contain different amounts and require human review.",
            estimates,
            ["C-03"],
            clauses,
        )
        return _build_decision(store, reason)

    repair_conflict = store["consistency"].get("repair_area_conflict")
    if repair_conflict:
        supporting_ids = set(repair_conflict["evidence_ids"])
        reason = _build_reason(
            repair_conflict["explanation"],
            [
                item
                for item in store["evidences"]
                if item["evidence_id"] in supporting_ids
            ],
            ["C-01", "C-03"],
            clauses,
        )
        return _build_decision(store, reason)

    checks = find_evidence(store, "photo_fraud_check")
    if checks and checks[0]["attributes"]["requires_review"]:
        support = set(checks[0]["attributes"]["evidence_ids"])
        support.add(checks[0]["evidence_id"])
        reason = _build_reason(
            "Verify the reported damage. The photo model points to a different damage type and "
            "the historical fraud score reached its review threshold.",
            [item for item in store["evidences"] if item["evidence_id"] in support],
            ["C-01", "C-03"],
            clauses,
        )
        return _build_decision(store, reason)

    reason = _build_reason(
        "Collision coverage applies. The eligible repair amount is reduced by the policy deductible.",
        event + dates + policy + estimates,
        ["C-01", "C-05"],
        clauses,
    )
    if reason is None:
        return _build_decision(store, reason=None)

    payment = calculate_payment(
        estimates[0]["attributes"]["value"], terms["deductible_eur"]
    )
    return _build_decision(
        store,
        reason,
        decision="covered",
        route="automatic",
        eligible_amount=payment,
    )


def arbitrate(store: dict) -> dict:
    """Apply the synthetic policy rules to the EvidenceStore alone."""
    validate_store(store)
    clauses = {
        evidence["attributes"]["clause_id"]: evidence
        for evidence in find_evidence(store, "clause")
    }
    errors = find_evidence(store, "processing_error")
    event = find_evidence(store, "incident_type")

    # Input failures take precedence over automatic coverage or exclusion rules.
    if errors:
        reason = _build_reason(
            "The dossier has missing, invalid, or unreadable inputs and requires human review.",
            errors,
            ["C-03"] if "C-03" in clauses else [],
            clauses,
        )
        return _build_decision(store, reason)

    event_type = event[0]["attributes"]["value"] if event else None
    if event_type == "mechanical_failure":
        reason = _build_reason(
            "Mechanical failure without an insured collision is excluded.",
            event,
            ["C-02"],
            clauses,
        )
        return _build_decision(store, reason, decision="not_covered", route="automatic")

    if store["fraud"]["score"] >= FRAUD_REVIEW_THRESHOLD:
        supporting_ids = {
            evidence_id
            for signal in store["fraud"].get("signal_details", [])
            for evidence_id in signal["evidence_ids"]
        }
        supporting_evidence = [
            evidence
            for evidence in store["evidences"]
            if evidence["evidence_id"] in supporting_ids
        ]
        reason = _build_reason(
            "Material document contradictions require fraud review; they do not prove fraud.",
            supporting_evidence,
            ["C-01", "C-04"],
            clauses,
        )
        return _build_decision(store, reason, route="fraud_review")

    if (
        event_type == "collision"
        and find_evidence(store, "policy")
        and find_evidence(store, "incident_date")
    ):
        return _decide_collision(store, clauses)

    return _build_decision(store, reason=None)
