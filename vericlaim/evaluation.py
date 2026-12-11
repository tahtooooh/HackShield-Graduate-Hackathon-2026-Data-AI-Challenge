"""Compare completed decisions with the supplied development labels."""

import math
import statistics

from vericlaim.settings import FRAUD_REVIEW_THRESHOLD


def _compare_case(output: dict, expected: dict) -> dict:
    decision = output["decision"]
    required_clauses = set(expected["required_citations"])

    return {
        "claim_id": decision["claim_id"],
        "decision": decision["decision"],
        "expected_decision": expected["coverage_decision"],
        "route": decision["route"],
        "expected_route": expected["route"],
        "fraud_score": decision["fraud_score"],
        "decision_correct": decision["decision"] == expected["coverage_decision"],
        "route_correct": decision["route"] == expected["route"],
        "required_clauses_present": required_clauses
        <= set(decision["clause_citations"]),
        "processing_time_ms": output["processing_time_ms"],
    }


def _citation_existence_rate(outputs: list[dict]) -> float:
    citation_count = 0
    valid_count = 0

    for output in outputs:
        known_ids = {
            evidence["evidence_id"]
            for evidence in output["evidence_store"]["evidences"]
        }
        citations = output["decision"]["citations"]
        citation_count += len(citations)
        valid_count += sum(evidence_id in known_ids for evidence_id in citations)

    return valid_count / citation_count if citation_count else 0.0


def evaluate_outputs(outputs: list[dict], expected_results: list[dict]) -> dict:
    """Measure completed outputs without exposing expected labels to the pipeline."""
    expected_by_id = {expected["claim_id"]: expected for expected in expected_results}
    cases = [
        _compare_case(output, expected_by_id[output["decision"]["claim_id"]])
        for output in outputs
    ]
    case_count = len(cases)
    processing_times = sorted(case["processing_time_ms"] for case in cases)

    # Nearest-rank p95 is reported for reproducibility, despite the tiny sample.
    p95_index = math.ceil(0.95 * case_count) - 1

    return {
        "evaluation_set": "supplied_development_cases_not_an_independent_test_set",
        "case_count": case_count,
        "decision_accuracy": sum(case["decision_correct"] for case in cases)
        / case_count,
        "route_accuracy": sum(case["route_correct"] for case in cases) / case_count,
        "required_clause_rate": (
            sum(case["required_clauses_present"] for case in cases) / case_count
        ),
        "human_review_rate": sum(case["route"] != "automatic" for case in cases)
        / case_count,
        "citation_existence_rate": _citation_existence_rate(outputs),
        "mean_processing_time_ms": round(statistics.mean(processing_times), 3),
        "p95_processing_time_ms": processing_times[p95_index],
        "p95_method": "nearest_rank; only four development observations by default",
        "external_api_cost_usd_per_claim": 0.0,
        "local_compute_cost": "not measured",
        "fraud_review_threshold": FRAUD_REVIEW_THRESHOLD,
        "fraud_performance": (
            "Only synthetic risk/routing labels exist; no real-fraud performance claim."
        ),
        "limitations": [
            "No trained damage-image analysis or OCR.",
            "Only the supplied synthetic contract is supported.",
            "Separate held-out evaluation is still required.",
        ],
        "cases": cases,
    }


def evaluation_passed(metrics: dict) -> bool:
    """Require the expected decision, route, and policy clauses for every case."""
    return all(
        case["decision_correct"]
        and case["route_correct"]
        and case["required_clauses_present"]
        for case in metrics["cases"]
    )
