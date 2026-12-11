"""Schema checks and cross-reference checks for evidence and decisions."""

import json
import math

from jsonschema import Draft202012Validator

from vericlaim.evidence import find_evidence
from vericlaim.money import calculate_payment
from vericlaim.settings import PROJECT_ROOT


class InvalidOutput(ValueError):
    """Raised when an output cannot safely be used as a claim decision."""


class InvalidCitation(InvalidOutput):
    """Raised when a citation cannot be resolved to the evidence supporting it."""


def _load_validator(filename: str) -> Draft202012Validator:
    schema_path = PROJECT_ROOT / "contracts" / filename
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


# Load schemas once. Arbitration must not need file access while deciding a claim.
_STORE_VALIDATOR = _load_validator("evidence-store.schema.json")
_DECISION_VALIDATOR = _load_validator("decision.schema.json")


def validate_store(store: dict) -> None:
    """Reject invalid fields, duplicate IDs, and references to missing evidence."""
    schema_error = next(_STORE_VALIDATOR.iter_errors(store), None)
    if schema_error is not None:
        raise InvalidOutput(f"EvidenceStore schema rejected: {schema_error.message}")

    finite_confidences = all(
        math.isfinite(evidence["confidence"]) for evidence in store["evidences"]
    )
    if not math.isfinite(store["fraud"]["score"]) or not finite_confidences:
        raise InvalidOutput("Nonfinite numeric value in EvidenceStore.")

    evidence_ids = [evidence["evidence_id"] for evidence in store["evidences"]]
    known_ids = set(evidence_ids)
    if len(evidence_ids) != len(known_ids):
        raise InvalidOutput("Duplicate evidence_id in EvidenceStore.")

    for evidence in store["evidences"]:
        references = evidence.get("attributes", {}).get("evidence_ids", [])
        for reference in references:
            if reference not in known_ids:
                raise InvalidCitation(
                    f"Derived evidence cites missing evidence: {reference}"
                )

    for signal in store["fraud"].get("signal_details", []):
        references = signal.get("evidence_ids", [])
        if not references or not set(references) <= known_ids:
            raise InvalidCitation(
                "Fraud signal has missing or invalid evidence citations."
            )

    conflict = store["consistency"].get("repair_area_conflict")
    if conflict is not None:
        if not isinstance(conflict, dict) or not isinstance(
            conflict.get("explanation"), str
        ):
            raise InvalidOutput("Invalid repair-area conflict in EvidenceStore.")
        references = conflict.get("evidence_ids")
        if (
            not isinstance(references, list)
            or not references
            or any(
                not isinstance(reference, str) or reference not in known_ids
                for reference in references
            )
        ):
            raise InvalidCitation(
                "Repair-area conflict has missing or invalid evidence citations."
            )


def _validate_citations(decision: dict, store: dict) -> set[str]:
    known_ids = {evidence["evidence_id"] for evidence in store["evidences"]}
    cited_ids = set(decision["citations"])

    if not cited_ids or not cited_ids <= known_ids:
        raise InvalidCitation("Decision has missing or nonexistent evidence citations.")

    for reason in decision["reasons"]:
        references = reason.get("evidence_ids", [])
        if not references or not set(references) <= cited_ids:
            raise InvalidCitation(
                "Decision reason has missing or invalid evidence citations."
            )

    cited_clauses = {
        evidence["attributes"]["clause_id"]
        for evidence in find_evidence(store, "clause")
        if evidence["evidence_id"] in cited_ids
    }
    if set(decision["clause_citations"]) != cited_clauses:
        raise InvalidCitation(
            "Policy-clause citations do not match cited contract evidence."
        )

    return cited_clauses


def _validate_payment(decision: dict, store: dict, cited_clauses: set[str]) -> None:
    if decision["decision"] != "covered":
        if decision["eligible_amount_eur"] is not None:
            raise InvalidOutput(
                "An unresolved or declined claim cannot authorize payment."
            )
        return

    estimates = find_evidence(store, "repair_amount")
    policies = find_evidence(store, "policy")
    if not estimates or not policies or not {"C-01", "C-05"} <= cited_clauses:
        raise InvalidOutput(
            "A covered claim requires repair, policy and coverage-clause evidence."
        )

    expected_payment = calculate_payment(
        estimates[0]["attributes"]["value"],
        policies[0]["attributes"]["deductible_eur"],
    )
    if decision["eligible_amount_eur"] != expected_payment:
        raise InvalidOutput(
            "Eligible payment does not match the cited estimate and deductible."
        )


def validate_decision(decision: dict, store: dict) -> None:
    """Require valid citations, consistent routing, and an evidence-based payment."""
    schema_error = next(_DECISION_VALIDATOR.iter_errors(decision), None)
    if schema_error is not None:
        raise InvalidOutput(f"Decision schema rejected: {schema_error.message}")

    if not math.isfinite(decision["fraud_score"]) or not math.isfinite(
        decision["confidence"]
    ):
        raise InvalidOutput("Nonfinite numeric value in decision.")

    cited_clauses = _validate_citations(decision, store)
    if decision["claim_id"] != store["claim_id"]:
        raise InvalidOutput("Decision refers to another claim.")

    needs_review = decision["route"] != "automatic"
    if decision["needs_human_review"] != needs_review:
        raise InvalidOutput("Review flag contradicts decision routing.")
    if decision["decision"] == "undetermined" and not needs_review:
        raise InvalidOutput("An undetermined claim cannot be accepted automatically.")
    if decision["fraud_score"] != store["fraud"]["score"]:
        raise InvalidOutput("Decision fraud score differs from the EvidenceStore.")

    _validate_payment(decision, store, cited_clauses)
