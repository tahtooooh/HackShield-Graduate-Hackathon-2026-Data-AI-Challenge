"""Run the starter cases and explore changes without editing the source data."""

from copy import deepcopy
import json
from pathlib import Path

from vericlaim.pipeline import process_claim
from vericlaim.settings import (
    DEFAULT_CLAIMS_PATH,
    DEFAULT_CONTRACT_PATH,
    DEFAULT_POLICIES_PATH,
)


def _load_cases() -> list[tuple[dict, dict]]:
    claims = json.loads(DEFAULT_CLAIMS_PATH.read_text(encoding="utf-8"))
    policies = json.loads(DEFAULT_POLICIES_PATH.read_text(encoding="utf-8"))
    policies_by_id = {policy["policy_id"]: policy for policy in policies}
    return [(claim, policies_by_id[claim["policy_id"]]) for claim in claims]


def run_baseline() -> list[dict]:
    """Process all four supplied cases before consulting any expected labels."""
    return [
        process_claim(
            claim,
            policy,
            DEFAULT_CLAIMS_PATH.parent,
            DEFAULT_CONTRACT_PATH,
            source_ref=DEFAULT_CLAIMS_PATH.name,
        )
        for claim, policy in _load_cases()
    ]


def run_experiment(
    claim_id: str = "CLM-SYN-001",
    *,
    claimed_amount: float | None = None,
    incident_date: str | None = None,
    deductible: float | None = None,
    omit_repair_estimate: bool = False,
) -> dict:
    """Change a copy of one case and retain the modified inputs with the output."""
    matching_cases = [case for case in _load_cases() if case[0]["claim_id"] == claim_id]
    if not matching_cases:
        raise ValueError(f"Unknown supplied claim: {claim_id}")

    claim, policy = deepcopy(matching_cases[0])
    # Experimental evidence must not pretend its changed values came from the original file.
    claim["claim_id"] += "-EXPERIMENT"
    policy["policy_id"] += "-EXPERIMENT"
    claim["policy_id"] = policy["policy_id"]

    if claimed_amount is not None:
        claim["estimated_amount_eur"] = claimed_amount
    if incident_date is not None:
        claim["incident"]["date"] = incident_date
    if deductible is not None:
        policy["deductible_eur"] = deductible
    if omit_repair_estimate:
        claim["attachments"] = [
            attachment
            for attachment in claim["attachments"]
            if Path(attachment).suffix.lower() not in {".txt", ".pdf"}
        ]

    output = process_claim(
        claim,
        policy,
        DEFAULT_CLAIMS_PATH.parent,
        DEFAULT_CONTRACT_PATH,
        source_ref="in-memory-experiment",
    )
    output["experiment"] = {
        "base_claim_id": claim_id,
        "claim": claim,
        "policy": policy,
        "note": "Modified copies; starter files are unchanged.",
    }
    return output


def run_rule_examples() -> dict[str, dict]:
    """Vary one input at a time so each rule's effect can be inspected."""
    return {
        "higher_claimed_amount": run_experiment(claimed_amount=9800),
        "estimate_before_incident": run_experiment(incident_date="2026-11-25"),
        "missing_repair_estimate": run_experiment(omit_repair_estimate=True),
        "larger_deductible": run_experiment(deductible=600),
        "outside_policy_dates": run_experiment(incident_date="2025-12-31"),
    }


def decision_table(outputs: list[dict]) -> str:
    """Format the important outputs for a terminal or notebook Markdown cell."""
    rows = [
        "| Claim | Coverage | Route | Fraud score | Payment EUR |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for output in outputs:
        decision = output["decision"]
        payment = decision["eligible_amount_eur"]
        payment_text = "not authorized" if payment is None else f"{payment:.2f}"
        rows.append(
            f"| {decision['claim_id']} | {decision['decision']} | {decision['route']} "
            f"| {decision['fraud_score']:.2f} | {payment_text} |"
        )
    return "\n".join(rows)
