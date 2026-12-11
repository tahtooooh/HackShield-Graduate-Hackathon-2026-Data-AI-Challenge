"""Regression tests for the supplied cases and the required failure handling."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from vericlaim.pipeline import (
    ROOT,
    InvalidOutput,
    arbitrate,
    process_claim,
    validate_decision,
    validate_store,
)
from vericlaim.validation import InvalidCitation

DATA = ROOT / "data/synthetic-dataset"
CONTRACT = DATA / "contracts/auto-policy-synthetic.md"
CLAIMS = json.loads((DATA / "claims.json").read_text(encoding="utf-8"))
POLICIES = {
    policy["policy_id"]: policy
    for policy in json.loads((DATA / "policies.json").read_text(encoding="utf-8"))
}
EXPECTED = json.loads((DATA / "expected-results.json").read_text(encoding="utf-8"))


def run_claim(
    index: int = 0,
    claim: dict | None = None,
    policy: dict | list | None = None,
    base: Path = DATA,
    contract: Path = CONTRACT,
) -> dict:
    """Use independent copies so one perturbation cannot change another test."""
    claim = deepcopy(CLAIMS[index]) if claim is None else claim
    policy = deepcopy(POLICIES[claim["policy_id"]]) if policy is None else policy
    return process_claim(claim, policy, base, contract)


class PipelineTests(unittest.TestCase):
    def test_supplied_cases_decisions_routes_and_clauses(self):
        for index, expected in enumerate(EXPECTED):
            with self.subTest(claim=expected["claim_id"]):
                output = run_claim(index)
                decision = output["decision"]
                self.assertEqual(decision["decision"], expected["coverage_decision"])
                self.assertEqual(decision["route"], expected["route"])
                self.assertEqual(decision["fraud_risk"], expected["fraud_risk"])
                self.assertTrue(
                    set(expected["required_citations"])
                    <= set(decision["clause_citations"])
                )
                validate_store(output["evidence_store"])
                validate_decision(decision, output["evidence_store"])

    def test_payment_applies_deductible(self):
        self.assertEqual(run_claim()["decision"]["eligible_amount_eur"], 1550)

    def test_arbitration_runs_when_raw_files_are_unavailable(self):
        store = run_claim()["evidence_store"]
        # Both convenient reads and direct file opens are forbidden at this boundary.
        with (
            patch("builtins.open", side_effect=AssertionError("Raw file access forbidden")),
            patch("io.open", side_effect=AssertionError("Raw file access forbidden")),
            patch.object(
                Path,
                "read_text",
                side_effect=AssertionError("Raw file access forbidden"),
            ),
            patch.object(
                Path, "open", side_effect=AssertionError("Raw file access forbidden")
            ),
        ):
            self.assertEqual(arbitrate(store)["decision"], "covered")

    def test_changed_identifier_does_not_change_analysis(self):
        claim = deepcopy(CLAIMS[2])
        claim["claim_id"] = "UNSEEN-IDENTIFIER"
        output = run_claim(2, claim=claim)
        self.assertEqual(output["decision"]["route"], "fraud_review")
        detected_signals = {
            signal["code"] for signal in output["decision"]["fraud_signals"]
        }
        self.assertEqual(
            detected_signals, {"amount_mismatch", "estimate_predates_incident"}
        )

    def test_missing_attachment_routes_to_review_without_implying_fraud(self):
        claim = deepcopy(CLAIMS[0])
        claim["attachments"][1] = "missing-estimate.txt"
        output = run_claim(claim=claim)
        self.assertEqual(output["decision"]["route"], "human_review")
        self.assertEqual(output["decision"]["fraud_score"], 0)
        self.assertTrue(output["evidence_store"]["processing_errors"])

    def test_unreadable_document_has_observable_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "broken.txt").write_bytes(b"\xff\xfe\xff")
            claim = deepcopy(CLAIMS[0])
            claim["attachments"] = ["broken.txt"]
            output = run_claim(claim=claim, base=base)
        self.assertEqual(output["decision"]["route"], "human_review")
        first_error = output["evidence_store"]["processing_errors"][0]
        self.assertEqual(first_error["state"], "extraction_failed")

    def test_empty_pdf_requires_review(self):
        from pypdf import PdfWriter

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            with (base / "empty.pdf").open("wb") as target:
                writer.write(target)
            claim = deepcopy(CLAIMS[0])
            claim["attachments"] = ["empty.pdf"]
            output = run_claim(claim=claim, base=base)
        self.assertEqual(output["decision"]["route"], "human_review")
        first_error = output["evidence_store"]["processing_errors"][0]
        self.assertIn("no readable text", first_error["message"])
        self.assertEqual(first_error["state"], "low_quality")

    def test_conflicting_repair_area_requires_human_review(self):
        claim = deepcopy(CLAIMS[0])
        claim["incident"]["description"] = "Front bumper impact only."

        output = run_claim(claim=claim)
        decision = output["decision"]

        self.assertEqual(decision["decision"], "undetermined")
        self.assertEqual(decision["route"], "human_review")
        self.assertEqual(decision["fraud_score"], 0)
        self.assertEqual(
            output["evidence_store"]["consistency"]["status"], "inconsistent"
        )
        self.assertIn("C-01", decision["clause_citations"])
        self.assertIn("ev-form-description", decision["citations"])
        self.assertIn("ev-document-2-repair-area", decision["citations"])

    def test_matching_repair_area_allows_automatic_decision(self):
        claim = deepcopy(CLAIMS[0])
        claim["incident"]["description"] = "Front door impact only."
        self.assertEqual(run_claim(claim=claim)["decision"]["route"], "automatic")

    def test_invalid_amount_is_rejected(self):
        for amount in [-1, True, "NaN", "Infinity", 12.345]:
            with self.subTest(amount=amount):
                claim = deepcopy(CLAIMS[0])
                claim["estimated_amount_eur"] = amount
                output = run_claim(claim=claim)
                self.assertEqual(output["decision"]["route"], "human_review")
                self.assertTrue(output["evidence_store"]["processing_errors"])

    def test_policy_identifier_mismatch_is_not_accepted(self):
        output = run_claim(policy=POLICIES["POL-SYN-AUTO-002"])
        self.assertEqual(output["decision"]["route"], "human_review")

    def test_non_object_policy_is_not_accepted(self):
        self.assertEqual(run_claim(policy=[])["decision"]["route"], "human_review")

    def test_out_of_period_incident_is_not_covered(self):
        claim = deepcopy(CLAIMS[0])
        claim["incident"]["date"] = "2025-12-31"
        output = run_claim(claim=claim)
        self.assertEqual(output["decision"]["decision"], "not_covered")
        self.assertIn("C-01", output["decision"]["clause_citations"])

    def test_payment_cannot_be_negative(self):
        policy = deepcopy(POLICIES["POL-SYN-AUTO-001"])
        policy["deductible_eur"] = 2000
        self.assertEqual(run_claim(policy=policy)["decision"]["eligible_amount_eur"], 0)

    def test_missing_clause_does_not_get_invented(self):
        with tempfile.TemporaryDirectory() as directory:
            contract = Path(directory) / "contract.md"
            text = CONTRACT.read_text(encoding="utf-8").split("## Clause C-05")[0]
            contract.write_text(text, encoding="utf-8")
            output = run_claim(contract=contract)
        self.assertEqual(output["decision"]["route"], "human_review")
        self.assertNotIn("C-05", output["decision"]["clause_citations"])

    def test_invented_citation_is_rejected(self):
        output = run_claim()
        output["decision"]["citations"].append("ev-invented-proof")
        with self.assertRaises(InvalidCitation):
            validate_decision(output["decision"], output["evidence_store"])

    def test_duplicate_evidence_id_is_rejected(self):
        store = run_claim()["evidence_store"]
        store["evidences"].append(deepcopy(store["evidences"][0]))
        with self.assertRaises(InvalidOutput):
            validate_store(store)

    def test_invalid_evidence_confidence_is_rejected(self):
        store = run_claim()["evidence_store"]
        store["evidences"][0]["confidence"] = 5
        with self.assertRaises(InvalidOutput):
            validate_store(store)

    def test_malformed_policy_evidence_is_rejected_before_arbitration(self):
        store = run_claim()["evidence_store"]
        policy = next(item for item in store["evidences"] if item["attributes"]["kind"] == "policy")
        policy["attributes"]["effective_to"] = "unknown"
        with self.assertRaises(InvalidOutput):
            arbitrate(store)

    def test_covered_decision_must_cite_its_repair_evidence(self):
        output = run_claim()
        decision = output["decision"]
        document = next(item for item in output["evidence_store"]["evidences"] if item["attributes"]["kind"] == "repair_amount")
        evidence_id = document["evidence_id"]
        decision["citations"].remove(evidence_id)
        for reason in decision["reasons"]:
            if evidence_id in reason["evidence_ids"]:
                reason["evidence_ids"].remove(evidence_id)
        with self.assertRaises(InvalidCitation):
            validate_decision(decision, output["evidence_store"])

    def test_wrong_payment_is_rejected(self):
        output = run_claim()
        output["decision"]["eligible_amount_eur"] = 1850
        with self.assertRaises(InvalidOutput):
            validate_decision(output["decision"], output["evidence_store"])

    def test_invalid_decision_schema_is_rejected(self):
        output = run_claim()
        output["decision"]["fraud_score"] = "low"
        with self.assertRaises(InvalidOutput):
            validate_decision(output["decision"], output["evidence_store"])

    def test_path_outside_data_directory_is_rejected(self):
        claim = deepcopy(CLAIMS[0])
        claim["attachments"] = [str(ROOT / ".env.example")]
        output = run_claim(claim=claim)
        self.assertEqual(output["decision"]["route"], "human_review")
        first_error = output["evidence_store"]["processing_errors"][0]
        self.assertIn("leaves the permitted", first_error["message"])


if __name__ == "__main__":
    unittest.main()
