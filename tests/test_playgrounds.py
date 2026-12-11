"""Check that experiments preserve source data and inspect annotations honestly."""

import json
from pathlib import Path
import tempfile
import unittest

from playgrounds.experiments import run_experiment, run_rule_examples
from playgrounds.vehide import inspect_dataset
from vericlaim.settings import DEFAULT_CLAIMS_PATH, DEFAULT_POLICIES_PATH


class ClaimExperimentTests(unittest.TestCase):
    def test_modified_claim_is_traceable_and_starter_files_are_unchanged(self):
        original_claims = DEFAULT_CLAIMS_PATH.read_bytes()
        original_policies = DEFAULT_POLICIES_PATH.read_bytes()

        output = run_experiment(claimed_amount=9800, incident_date="2026-11-25")

        self.assertEqual(output["decision"]["route"], "fraud_review")
        self.assertEqual(output["decision"]["fraud_score"], 0.85)
        self.assertTrue(output["decision"]["claim_id"].endswith("-EXPERIMENT"))
        self.assertEqual(output["experiment"]["claim"]["estimated_amount_eur"], 9800)
        amount_evidence = next(
            evidence
            for evidence in output["evidence_store"]["evidences"]
            if evidence["evidence_id"] == "ev-form-claimed-amount"
        )
        self.assertEqual(amount_evidence["source_ref"], "in-memory-experiment")
        self.assertEqual(DEFAULT_CLAIMS_PATH.read_bytes(), original_claims)
        self.assertEqual(DEFAULT_POLICIES_PATH.read_bytes(), original_policies)

    def test_rule_examples_keep_missing_evidence_separate_from_fraud(self):
        examples = run_rule_examples()

        missing = examples["missing_repair_estimate"]["decision"]
        self.assertEqual(missing["route"], "human_review")
        self.assertEqual(missing["fraud_score"], 0)
        self.assertEqual(missing["fraud_risk"], "unknown")
        self.assertEqual(
            examples["larger_deductible"]["decision"]["eligible_amount_eur"], 1250
        )
        self.assertEqual(
            examples["outside_policy_dates"]["decision"]["decision"], "not_covered"
        )


class DatasetInspectionTests(unittest.TestCase):
    def test_via_annotation_counts_and_attribute_names_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # The inspector inventories files; it does not certify image decoding.
            (root / "car.jpg").touch()
            annotations = {
                "_via_img_metadata": {
                    "car": {
                        "filename": "car.jpg",
                        "regions": [
                            {"region_attributes": {"damage": "scratch"}},
                            {"region_attributes": {"damage": "dent"}},
                        ],
                    }
                }
            }
            (root / "train.json").write_text(json.dumps(annotations), encoding="utf-8")

            report = inspect_dataset(root)

        self.assertEqual(report["status"], "files_found")
        self.assertEqual(report["image_count"], 1)
        self.assertEqual(report["annotations"][0]["format"], "via")
        self.assertEqual(report["annotations"][0]["region_count"], 2)
        self.assertEqual(report["annotations"][0]["region_attribute_keys"], ["damage"])

    def test_unreadable_annotations_are_visible_in_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.json").write_text("not JSON", encoding="utf-8")

            report = inspect_dataset(root)

        self.assertEqual(report["annotations"][0]["format"], "unreadable")
        self.assertIn("error", report["annotations"][0])

    def test_dataset_not_downloaded_is_reported_without_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            report = inspect_dataset(Path(directory) / "not-downloaded")

        self.assertEqual(report["status"], "waiting_for_extracted_dataset")
        self.assertEqual(report["image_count"], 0)
        self.assertEqual(report["annotation_file_count"], 0)


if __name__ == "__main__":
    unittest.main()
