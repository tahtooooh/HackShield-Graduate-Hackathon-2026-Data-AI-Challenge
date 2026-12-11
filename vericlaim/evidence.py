"""Helpers for building and querying the shared EvidenceStore."""

from typing import Any


def create_store(claim: Any) -> dict:
    """Create a store even when the incoming claim still needs validation."""
    claim_id = (
        claim.get("claim_id", "INVALID") if isinstance(claim, dict) else "INVALID"
    )

    return {
        "claim_id": claim_id if isinstance(claim_id, str) else "INVALID",
        "domain": "auto",
        "evidences": [],
        "fraud": {
            "score": 0.0,
            "signals": [],
            "signal_details": [],
            "method": "documented_heuristic_not_a_probability",
        },
        "consistency": {"status": "consistent", "issues": []},
        "processing_errors": [],
    }


def add_evidence(
    store: dict,
    evidence_id: str,
    source_type: str,
    source_ref: str,
    claim: str,
    *,
    confidence: float = 1.0,
    **attributes: Any,
) -> str:
    """Record one extracted fact together with its source and structured fields."""
    store["evidences"].append(
        {
            "evidence_id": evidence_id,
            "source_type": source_type,
            "source_ref": source_ref,
            "claim": claim,
            "confidence": confidence,
            "attributes": attributes,
        }
    )
    return evidence_id


def record_error(
    store: dict,
    state: str,
    message: str,
    source_ref: str = "input",
) -> None:
    """Keep failures observable and give the decision a citable review reason."""
    evidence_id = f"ev-error-{len(store['processing_errors']) + 1}"
    add_evidence(
        store,
        evidence_id,
        "form",
        source_ref,
        message,
        kind="processing_error",
        state=state,
    )
    store["processing_errors"].append(
        {"state": state, "message": message, "evidence_ids": [evidence_id]}
    )


def find_evidence(store: dict, kind: str) -> list[dict]:
    """Return facts of a given kind in their original extraction order."""
    return [
        evidence
        for evidence in store["evidences"]
        if evidence.get("attributes", {}).get("kind") == kind
    ]
