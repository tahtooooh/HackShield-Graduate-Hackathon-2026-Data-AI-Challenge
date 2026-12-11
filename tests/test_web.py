"""Verify that the manual-testing API passes form and document edits to VeriClaim."""

from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from vericlaim.cli import read_json
from vericlaim.settings import DEFAULT_CLAIMS_PATH

PNG_MASK = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aY2kAAAAASUVORK5CYII="


@unittest.skipUnless(
    find_spec("flask") and find_spec("sqlalchemy"), "Install requirements-web.txt for web tests"
)
class WebTests(unittest.TestCase):
    def new_app(self, predictor=None, fraud_model=None, database_url="sqlite://"):
        from vericlaim.web import create_app

        app = create_app(predictor, reviewer_key="unit-test-only", fraud_model=fraud_model, database_url=database_url)
        self.addCleanup(app.extensions["claim_store"].engine.dispose)
        return app

    def setUp(self):
        self.app = self.new_app()
        self.client = self.app.test_client()
        response = self.client.get("/api/workspace")
        self.assertEqual(response.status_code, 200)
        self.claims = response.get_json()["claims"]

    def evaluate(self, claim, mode, additional_fields=None, *, reported_damage=None):
        fields = {
            "claim_id": claim["claim_id"],
            "policy_id": claim["policy_id"],
            "incident_date": claim["incident"]["date"],
            "incident_type": claim["incident"]["type"],
            "description": claim["incident"]["description"],
            "estimated_amount_eur": str(claim["estimated_amount_eur"]),
            "reported_damage": reported_damage,
        }
        return self.client.post(
            "/api/claims",
            data={
                "claim": json.dumps(fields),
                "sample_id": claim["claim_id"],
                "estimate_mode": mode,
                **(additional_fields or {}),
            },
        )

    def reviewer(self):
        client = self.app.test_client()
        response = client.post("/api/reviewer/session", json={"key": "unit-test-only"})
        self.assertEqual(response.status_code, 200)
        return client

    def assessment(self, submission):
        self.assertEqual(submission.status_code, 201)
        receipt = submission.get_json()["receipt"]
        response = self.reviewer().get(f"/api/reviewer/claims/{receipt}")
        self.assertEqual(response.status_code, 200)
        return response.get_json()["assessment"]

    def test_all_supplied_cases_match_the_expected_decision_and_route(self):
        expected_cases = {
            entry["claim_id"]: entry
            for entry in read_json(DEFAULT_CLAIMS_PATH.with_name("expected-results.json"))
        }
        self.assertEqual(
            {claim["claim_id"] for claim in self.claims}, expected_cases.keys()
        )
        for claim in self.claims:
            expected = expected_cases[claim["claim_id"]]
            with self.subTest(claim=claim["claim_id"]):
                decision = self.assessment(self.evaluate(claim, "sample"))["decision"]
                self.assertEqual(decision["decision"], expected["coverage_decision"])
                self.assertEqual(decision["route"], expected["route"])
                self.assertEqual(decision["fraud_risk"], expected["fraud_risk"])

    def test_removing_and_uploading_a_repair_estimate_changes_the_route(self):
        claim = self.claims[0]
        result = self.assessment(self.evaluate(claim, "none"))
        self.assertEqual(result["decision"]["route"], "human_review")

        fixture = DEFAULT_CLAIMS_PATH.parent.parent / "sample-claim" / "repair-estimate.txt"
        uploaded = (BytesIO(fixture.read_bytes()), "replacement.txt")
        result = self.assessment(self.evaluate(claim, "upload", {"estimate": uploaded}))
        decision = result["decision"]
        self.assertEqual(decision["route"], "automatic")
        self.assertEqual(decision["eligible_amount_eur"], 1550)

    def test_unsupported_repair_format_returns_a_json_error(self):
        uploaded = (BytesIO(b"unsupported file"), "estimate.csv")
        response = self.evaluate(self.claims[0], "upload", {"estimate": uploaded})
        self.assertEqual(response.status_code, 400)
        self.assertIn("PDF or TXT", response.get_json()["message"])

    def test_photo_without_a_configured_model_is_referred(self):
        photo = (BytesIO(b"photo"), "damage.jpg")
        response = self.evaluate(self.claims[0], "sample", {"photo": photo})
        assessment = self.assessment(response)
        self.assertEqual(assessment["decision"]["route"], "human_review")
        self.assertEqual(assessment["evidence_store"]["processing_errors"][0]["state"], "model_unavailable")
        self.assertFalse(self.client.get("/api/workspace").get_json()["photo_enabled"])

    @unittest.skipUnless(find_spec("torch"), "Install torch for checkpoint loading tests")
    def test_missing_and_invalid_checkpoints_disable_photo_inference(self):
        from vericlaim.web import _load_damage_predictor

        with TemporaryDirectory() as location:
            checkpoint = Path(location) / "bad.pt"
            with self.assertLogs("vericlaim.web", level="WARNING"):
                self.assertIsNone(_load_damage_predictor(checkpoint))
                checkpoint.write_bytes(b"Not a PyTorch archive.")
                self.assertIsNone(_load_damage_predictor(checkpoint))

    def test_corrupt_or_invalid_photo_analysis_is_referred(self):
        for prediction in (ValueError("Unreadable JPEG"), {"findings": []}):
            with self.subTest(prediction=prediction):
                predictor = Mock(side_effect=prediction) if isinstance(prediction, Exception) else Mock(return_value=prediction)
                self.app = self.new_app(predictor)
                self.client = self.app.test_client()
                response = self.evaluate(self.claims[0], "sample", {"photo": (BytesIO(b"broken"), "damage.jpg")})
                result = self.assessment(response)
                self.assertEqual(result["decision"]["route"], "human_review")
                errors = result["evidence_store"]["processing_errors"]
                self.assertEqual(errors[0]["state"], "extraction_failed")
                self.assertTrue(set(errors[0]["evidence_ids"]) <= set(result["decision"]["citations"]))

    def test_invalid_json_and_database_failure_do_not_create_a_receipt(self):
        from sqlalchemy.exc import SQLAlchemyError

        invalid = self.client.post("/api/claims", data={"claim": "{"})
        self.assertEqual(invalid.status_code, 400)
        with patch.object(self.app.extensions["claim_store"], "submit", side_effect=SQLAlchemyError):
            failed = self.evaluate(self.claims[0], "sample")
        self.assertEqual(failed.status_code, 503)
        self.assertNotIn("receipt", failed.get_json())

    def test_invalid_assessment_and_processing_failure_do_not_create_a_receipt(self):
        from vericlaim.validation import InvalidOutput

        for error, status in ((InvalidOutput("Invalid EvidenceStore"), 422), (RuntimeError("Processing stopped"), 500)):
            with self.subTest(status=status), self.assertLogs(self.app.logger, level="WARNING"):
                with patch("vericlaim.web._evaluate_form", side_effect=error):
                    result = self.evaluate(self.claims[0], "sample")
                self.assertEqual(result.status_code, status)
                self.assertNotIn("receipt", result.get_json())

    @unittest.skipUnless(find_spec("torch") and find_spec("PIL"), "Install photo inference dependencies")
    def test_photo_decoder_rejects_corrupt_and_tiny_images(self):
        from PIL import Image

        from vericlaim.vision import DamagePredictor

        # The input gate runs before inference, so the decoder needs no checkpoint here.
        predictor = DamagePredictor.__new__(DamagePredictor)
        predictor.size = 160
        self.app = self.new_app(predictor)
        self.client = self.app.test_client()
        tiny = BytesIO()
        Image.new("RGB", (16, 16)).save(tiny, format="PNG")
        for content, name, expected in ((b"broken", "broken.jpg", "readable JPEG or PNG"),
                                        (tiny.getvalue(), "tiny.png", "too small")):
            with self.subTest(name=name):
                response = self.evaluate(self.claims[0], "sample", {"photo": (BytesIO(content), name)})
                result = self.assessment(response)
                self.assertEqual(result["decision"]["route"], "human_review")
                self.assertIn(expected, result["evidence_store"]["processing_errors"][0]["message"])

    def test_review_persists_after_reopening_the_database(self):
        with TemporaryDirectory() as location:
            database_url = f"sqlite:///{(Path(location) / 'claims.db').as_posix()}"
            self.app = self.new_app(database_url=database_url)
            self.client = self.app.test_client()
            response = self.evaluate(self.claims[2], "sample")
            receipt = response.get_json()["receipt"]
            original = self.assessment(response)
            review = {"reviewer": "AP", "reason": "Estimate checked by reviewer.",
                      "outcome": "covered", "citations": original["decision"]["citations"][:1]}
            url = f"/api/reviewer/claims/{receipt}"
            self.assertEqual(self.reviewer().post(url + "/decision", json=review).status_code, 200)
            self.app.extensions["claim_store"].engine.dispose()
            self.app = self.new_app(database_url=database_url)
            self.client = self.app.test_client()
            reopened = self.reviewer().get(url).get_json()
            self.assertEqual(reopened["assessment"], original)
            self.assertEqual(reopened["review"]["reviewer"], "AP")
            self.assertTrue(reopened["review"]["decided_at"])
            self.assertEqual(self.client.get(f"/api/claims/{receipt}").get_json()["outcome"], "covered")
            self.app.extensions["claim_store"].engine.dispose()

    def test_photo_prediction_is_recorded_as_image_evidence(self):
        def predict(path):
            self.assertEqual(path.read_bytes(), b"demo photo bytes")
            return {
                "model": "Test checkpoint",
                "findings": [{"class_id": "mop_lom", "pixel_fraction": 0.12, "mean_pixel_score": 0.75}],
                "mask_png": PNG_MASK,
                "mean_pixel_score": 0.56,
            }

        self.app = self.new_app(predict)
        self.client = self.app.test_client()
        photo = (BytesIO(b"demo photo bytes"), "damage.jpg")
        response = self.evaluate(self.claims[0], "sample", {"photo": photo})
        result = self.assessment(response)
        evidence = next(
            entry for entry in result["evidence_store"]["evidences"]
            if entry["attributes"]["kind"] == "damage_prediction"
        )
        self.assertEqual(evidence["source_ref"], "damage.jpg")
        self.assertEqual(evidence["source_type"], "image")
        self.assertEqual(evidence["attributes"]["findings"][0]["label"], "Dent")
        self.assertEqual(result["decision"]["route"], "automatic")
        receipt = response.get_json()["receipt"]
        photo_url = f"/api/reviewer/claims/{receipt}/photo"
        self.assertEqual(self.client.get(photo_url).status_code, 401)
        self.assertEqual(self.reviewer().get(photo_url).data, b"demo photo bytes")

    def test_review_updates_claimant_status_without_exposing_internal_evidence(self):
        response = self.evaluate(self.claims[2], "sample")
        self.assertEqual(response.status_code, 201)
        receipt = response.get_json()["receipt"]
        tracking = f"/api/claims/{receipt}"
        review_url = f"/api/reviewer/claims/{receipt}"
        decision_url = f"{review_url}/decision"
        claimant = self.client.get(tracking).get_json()
        self.assertEqual(claimant["status"], "in_review")
        self.assertNotIn("route", claimant)
        self.assertNotIn("assessment", claimant)
        self.assertEqual(self.client.get(review_url).status_code, 401)
        self.assertEqual(self.client.post(decision_url, json={}).status_code, 401)

        reviewer = self.reviewer()
        pending = reviewer.get("/api/reviewer/claims?view=pending").get_json()["claims"]
        self.assertEqual([row["receipt"] for row in pending], [receipt])
        assessment = reviewer.get(review_url).get_json()["assessment"]
        self.assertEqual(assessment["decision"]["route"], "fraud_review")
        review = {
            "reviewer": "APOLLO",
            "outcome": "not_covered",
            "reason": "The repair estimate does not match this incident.",
            "citations": ["ev-made-up"],
        }
        self.assertEqual(reviewer.post(decision_url, json=review).status_code, 400)
        review["citations"] = assessment["decision"]["citations"][:1]
        self.assertEqual(reviewer.post(decision_url, json=review).status_code, 200)
        self.assertEqual(reviewer.post(decision_url, json=review).status_code, 409)
        self.assertEqual(reviewer.get(review_url).get_json()["assessment"], assessment)
        self.assertEqual(reviewer.get("/api/reviewer/claims?view=pending").get_json()["claims"], [])
        reviewed = reviewer.get("/api/reviewer/claims?view=reviewed").get_json()["claims"]
        self.assertEqual([row["receipt"] for row in reviewed], [receipt])
        claimant = self.client.get(tracking).get_json()
        self.assertEqual(claimant["status"], "decided")
        self.assertEqual(claimant["outcome"], review["outcome"])
        self.assertEqual(claimant["explanation"], review["reason"])
        self.assertNotIn("citations", claimant)

    def test_automatic_decisions_show_payment_and_cannot_be_overwritten(self):
        claimant = self.evaluate(self.claims[0], "sample").get_json()
        self.assertEqual(claimant["status"], "decided")
        self.assertEqual(claimant["eligible_amount_eur"], 1550)
        self.assertNotIn("fraud_score", claimant)
        response = self.reviewer().post(f"/api/reviewer/claims/{claimant['receipt']}/decision", json={})
        self.assertEqual(response.status_code, 409)

    def test_historical_fraud_score_is_visible_to_the_reviewer_but_cannot_change_the_route(self):
        profile = {"Fault": "Policy Holder"}
        model = Mock()
        model.validate.return_value = profile
        model.score.return_value = {
            "model": "Test benchmark", "score": 0.91, "threshold": 0.02,
            "flagged": True, "profile": profile,
        }
        self.app = self.new_app(fraud_model=model)
        self.client = self.app.test_client()
        response = self.evaluate(self.claims[1], "sample", {"fraud_profile": json.dumps(profile)})
        assessment = self.assessment(response)
        model.validate.assert_called_once_with(profile)
        model.score.assert_called_once_with(profile)
        self.assertEqual(assessment["decision"]["route"], "human_review")
        self.assertNotIn("assessment", response.get_json())
        evidence = next(item for item in assessment["evidence_store"]["evidences"]
                        if item["attributes"]["kind"] == "fraud_benchmark")
        self.assertEqual(evidence["attributes"]["score"], 0.91)
        receipt = response.get_json()["receipt"]
        decision = {
            "outcome": "covered", "reviewer": "APOLLO", "reason": "Claim reviewed.",
            "citations": [evidence["evidence_id"]],
        }
        self.assertEqual(self.reviewer().post(f"/api/reviewer/claims/{receipt}/decision", json=decision).status_code, 400)

    def test_fraud_profile_rejection_is_visible(self):
        profile = {"Fault": "Policy Holder"}
        model = Mock()
        model.validate.side_effect = ValueError("The fraud test requires a complete benchmark profile.")
        self.app = self.new_app(fraud_model=model)
        self.client = self.app.test_client()
        response = self.evaluate(self.claims[0], "sample", {"fraud_profile": json.dumps(profile)})
        self.assertEqual(response.status_code, 400)
        self.assertIn("complete benchmark profile", response.get_json()["message"])
        model.score.assert_not_called()

    def test_photo_discrepancy_requests_review_and_keeps_historical_score_advisory(self):
        profile = {"Fault": "Policy Holder"}
        model = Mock()
        model.validate.return_value = profile
        findings = [
            {"class_id": "vo_kinh", "label": "Broken glass", "pixel_fraction": 0.18, "mean_pixel_score": 0.83},
        ]

        def predict(_path):
            return {"model": "Test vision", "findings": findings, "mask_png": PNG_MASK, "mean_pixel_score": 0.56}

        self.app = self.new_app(predict, fraud_model=model)
        self.client = self.app.test_client()
        claim = self.claims[0]
        for reported, flagged, use_benchmark, expected_route, expected_status in (
            ("mop_lom", True, True, "human_review", "possible_mismatch"),
            ("mop_lom", False, True, "human_review", "possible_mismatch"),
            ("mop_lom", False, False, "human_review", "possible_mismatch"),
            ("vo_kinh", True, True, "automatic", "supports_report"),
            (None, True, True, "automatic", "unavailable"),
        ):
            with self.subTest(reported=reported, flagged=flagged, use_benchmark=use_benchmark):
                model.score.return_value = {
                    "model": "Test benchmark", "score": 0.05 if flagged else 0.01,
                    "threshold": 0.02, "flagged": flagged, "profile": profile,
                }
                files = {"photo": (BytesIO(b"demo photo"), "damage.jpg")}
                if use_benchmark:
                    files["fraud_profile"] = json.dumps(profile)
                response = self.evaluate(claim, "sample", files, reported_damage=reported)
                assessment = self.assessment(response)
                result = assessment["decision"]
                self.assertEqual(result["route"], expected_route)
                self.assertEqual(result["fraud_score"], 0)
                check = next(item for item in assessment["evidence_store"]["evidences"]
                             if item["attributes"]["kind"] == "photo_fraud_check")
                self.assertEqual(check["attributes"]["status"], expected_status)
                if expected_route == "human_review":
                    self.assertIsNone(result["eligible_amount_eur"])
                    self.assertTrue(set(check["attributes"]["evidence_ids"]) <= set(result["citations"]))
                    self.assertEqual(response.get_json()["status"], "in_review")

    def test_an_inconclusive_photo_leaves_document_fraud_review_intact(self):
        def predict(_path):
            return {"model": "Test vision", "findings": [], "mask_png": PNG_MASK, "mean_pixel_score": 0.56}

        self.app = self.new_app(predict)
        self.client = self.app.test_client()
        photo = {"photo": (BytesIO(b"demo photo"), "damage.jpg")}
        result = self.assessment(self.evaluate(self.claims[2], "sample", photo, reported_damage="vo_kinh"))
        self.assertEqual(result["decision"]["route"], "fraud_review")
        self.assertEqual(result["decision"]["fraud_score"], 0.85)
        evidence = next(item for item in result["evidence_store"]["evidences"]
                        if item["attributes"]["kind"] == "photo_fraud_check")
        self.assertEqual(evidence["attributes"]["status"], "inconclusive")
        ordinary = self.evaluate(self.claims[0], "sample", {"photo": (BytesIO(b"photo"), "damage.jpg")})
        self.assertEqual(self.assessment(ordinary)["decision"]["route"], "human_review")
