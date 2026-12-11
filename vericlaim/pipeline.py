"""Run the fixed sequence of extraction, checks, and evidence-only arbitration."""

from collections.abc import Callable
from copy import deepcopy
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

from vericlaim.arbitration import arbitrate
from vericlaim.evidence import create_store
from vericlaim.extraction import (
    extract_attachments,
    extract_contract_clauses,
    extract_form_and_policy,
)
from vericlaim.fraud import assess_fraud_and_consistency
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


def _run_stage(name: str, operation: Callable[[], None], store: dict) -> dict:
    errors_before = len(store["processing_errors"])
    started = perf_counter()
    operation()
    has_new_errors = len(store["processing_errors"]) > errors_before

    return {
        "stage": name,
        "status": "error" if has_new_errors else "ok",
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }


def process_claim(
    claim: Any,
    policy: dict | None,
    attachment_base: Path,
    contract_path: Path,
    source_ref: str = "claim.json",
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
            partial(extract_attachments, store, claim, attachment_base),
        ),
        (
            "load_synthetic_policy_clauses",
            partial(extract_contract_clauses, store, contract_path),
        ),
        ("fraud_and_consistency", partial(assess_fraud_and_consistency, store)),
    ]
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
