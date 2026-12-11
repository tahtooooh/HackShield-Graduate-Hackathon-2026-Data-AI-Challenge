"""Run the fixed sequence of extraction, checks, and evidence-only arbitration."""

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from vericlaim.arbitration import arbitrate
from vericlaim.evidence import add_evidence, create_store, record_error
from vericlaim.extraction import (
    extract_attachments,
    extract_contract_clauses,
    extract_form_and_policy,
)
from vericlaim.fraud import assess_fraud_and_consistency, assess_photo_fraud_check
from vericlaim.settings import FRAUD_REVIEW_THRESHOLD as FRAUD_THRESHOLD
from vericlaim.settings import PROJECT_ROOT as ROOT
from vericlaim.validation import InvalidOutput, validate_decision, validate_store

# Keep the original public imports available for callers and existing tests.
__all__ = [
    "FRAUD_THRESHOLD",
    "ROOT",
    "InvalidOutput",
    "arbitrate",
    "process_claim",
    "validate_decision",
    "validate_store",
]


def _run_stage(name: str, operation: Callable[[], bool | None], store: dict) -> dict:
    errors_before = len(store["processing_errors"])
    started = perf_counter()
    completed = operation()
    has_new_errors = completed is False or len(store["processing_errors"]) > errors_before

    return {
        "stage": name,
        "status": "error" if has_new_errors else "ok",
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }


def _record_fraud_benchmark(store: dict, predict: Callable[[], dict]) -> bool:
    try:
        prediction = predict()
    except (RuntimeError, ValueError) as error:
        add_evidence(
            store, "ev-form-fraud-benchmark", "form", "fraud-benchmark-profile",
            f"Historical fraud model failed: {error}", kind="fraud_benchmark_error",
        )
        record_error(store, "extraction_failed", "The requested historical benchmark failed.", "fraud-benchmark-profile")
        return False

    # Preserve the original historical score for the photo cross-check and audit.
    add_evidence(
        store, "ev-form-fraud-benchmark", "form", "fraud-benchmark-profile",
        f"Historical fraud model returned a score of {prediction['score']:.4f}.",
        kind="fraud_benchmark", **prediction,
    )
    return True


def process_claim(
    claim: Any,
    policy: dict | None,
    attachment_base: Path,
    contract_path: Path,
    source_ref: str = "claim.json",
    *,
    damage_predictor: Callable[[Path], dict] | None = None,
    fraud_predictor: Callable[[], dict] | None = None,
) -> dict:
    """Process a claim and return its evidence, decision, errors, and timing trace."""
    started = perf_counter()
    store = create_store(claim)

    # The workflow is defined in code; no model can skip a validation stage.
    stages = [
        (
            "validate_form_and_policy",
            partial(extract_form_and_policy, store, claim, policy, source_ref),
        ),
        (
            "extract_attachments",
            partial(extract_attachments, store, claim, attachment_base, damage_predictor),
        ),
        (
            "load_synthetic_policy_clauses",
            partial(extract_contract_clauses, store, contract_path),
        ),
        ("fraud_and_consistency", partial(assess_fraud_and_consistency, store)),
    ]
    if fraud_predictor is not None:
        stages.append(("fraud_benchmark", partial(_record_fraud_benchmark, store, fraud_predictor)))
    stages.append(("photo_fraud_check", partial(assess_photo_fraud_check, store)))
    trace = [_run_stage(name, operation, store) for name, operation in stages]

    if store["processing_errors"] and store["consistency"]["status"] == "consistent":
        store["consistency"]["status"] = "ambiguous"

    validate_store(store)
    decision = arbitrate(deepcopy(store))
    trace.append({"stage": "validate_evidence_and_arbitrate", "status": "ok"})

    return {
        "evidence_store": store,
        "decision": decision,
        "trace": trace,
        "processing_time_ms": round((perf_counter() - started) * 1000, 3),
        "external_api_cost_usd": 0.0,
    }
