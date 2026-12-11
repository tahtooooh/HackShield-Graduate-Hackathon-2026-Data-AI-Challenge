"""Command-line interface for running and evaluating the offline baseline."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from vericlaim.evaluation import evaluate_outputs, evaluation_passed
from vericlaim.pipeline import process_claim
from vericlaim.settings import (
    DEFAULT_CLAIMS_PATH,
    DEFAULT_CONTRACT_PATH,
    DEFAULT_POLICIES_PATH,
    DEFAULT_RESULTS_DIR,
)
from vericlaim.validation import InvalidCitation


def _reject_nonstandard_number(value: str) -> None:
    raise ValueError(f"Nonstandard JSON number: {value}")


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON and reject NaN and Infinity instead of accepting them silently."""
    return json.loads(
        path.read_text(encoding="utf-8-sig"),
        parse_constant=_reject_nonstandard_number,
    )


def save_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the supplied cases and measure the baseline without an API key."
    )
    parser.add_argument("command", choices=["run", "evaluate"])
    parser.add_argument("--claims", type=Path, default=DEFAULT_CLAIMS_PATH)
    parser.add_argument("--policies", type=Path, default=DEFAULT_POLICIES_PATH)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT_PATH)
    parser.add_argument("--claim-id", help="Process just one claim identifier.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args(argv)


def _load_claims(path: Path, claim_id: str | None) -> list[Any]:
    raw_claims = read_json(path)
    claims = raw_claims if isinstance(raw_claims, list) else [raw_claims]
    if claim_id:
        claims = [
            claim
            for claim in claims
            if isinstance(claim, dict) and claim.get("claim_id") == claim_id
        ]
    if not claims:
        raise ValueError("No matching claims were found.")

    identifiers = [claim.get("claim_id") for claim in claims if isinstance(claim, dict)]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Claim identifiers must be unique.")

    return claims


def _load_policies(path: Path) -> dict[str, dict]:
    policies = read_json(path)
    if not isinstance(policies, list):
        raise ValueError("The policies file must contain a JSON list.")

    for policy in policies:
        if not isinstance(policy, dict) or not isinstance(policy.get("policy_id"), str):
            raise ValueError("Each policy must be an object with a policy_id.")

    policies_by_id = {policy["policy_id"]: policy for policy in policies}
    if len(policies_by_id) != len(policies):
        raise ValueError("Policy identifiers must be unique.")

    return policies_by_id


def _process_claims(
    claims: list[Any],
    policies_by_id: dict[str, dict],
    claims_path: Path,
    contract_path: Path,
) -> list[dict]:
    outputs = []
    attachment_base = claims_path.resolve().parent

    for claim in claims:
        policy = None
        if isinstance(claim, dict):
            policy = claim.get("policy")
            if policy is None:
                policy = policies_by_id.get(claim.get("policy_id"))

        output = process_claim(
            claim,
            policy,
            attachment_base,
            contract_path,
            source_ref=claims_path.name,
        )
        outputs.append(output)

    return outputs


def _safe_claim_filename(claim_id: str) -> str:
    # Claim IDs are untrusted input and must never introduce path separators.
    characters = [
        (
            character
            if character.isascii() and (character.isalnum() or character in "-_")
            else "_"
        )
        for character in claim_id
    ]
    return "".join(characters)[:100] or "INVALID"


def _save_outputs(outputs: list[dict], output_directory: Path) -> None:
    claim_directory = output_directory / "claims"
    claim_directory.mkdir(parents=True, exist_ok=True)

    for index, output in enumerate(outputs, start=1):
        decision = output["decision"]
        claim_id = decision["claim_id"]
        filename = f"{index:02d}-{_safe_claim_filename(claim_id)}.json"
        save_json(claim_directory / filename, output)
        print(
            f"{claim_id}: {decision['decision']} / {decision['route']} "
            f"(risk={decision['fraud_score']:.2f}, {output['processing_time_ms']:.2f} ms)"
        )

    save_json(output_directory / "example-decision.json", outputs[0]["decision"])


def main(argv: list[str] | None = None) -> int:
    """Run a batch; return 1 for evaluation mismatches and 2 for invalid input/output."""
    args = _parse_arguments(argv)

    try:
        claims = _load_claims(args.claims, args.claim_id)
        policies_by_id = _load_policies(args.policies)
        outputs = _process_claims(claims, policies_by_id, args.claims, args.contract)
        _save_outputs(outputs, args.output)

        if args.command == "run":
            return 0

        # Read expected labels only after all decisions have been produced.
        expected_results = read_json(args.claims.parent / "expected-results.json")
        metrics = evaluate_outputs(outputs, expected_results)
        save_json(args.output / "metrics.json", metrics)
        print(
            f"Development decision accuracy: {metrics['decision_accuracy']:.0%}; "
            f"routing accuracy: {metrics['route_accuracy']:.0%}"
        )
        return 0 if evaluation_passed(metrics) else 1

    except (OSError, ValueError, KeyError, TypeError) as error:
        error_details = {
            "status": (
                "citation_invalid"
                if isinstance(error, InvalidCitation)
                else "invalid_input_or_output"
            ),
            "error_type": type(error).__name__,
            "message": str(error),
        }
        print(json.dumps(error_details), file=sys.stderr)
        return 2
