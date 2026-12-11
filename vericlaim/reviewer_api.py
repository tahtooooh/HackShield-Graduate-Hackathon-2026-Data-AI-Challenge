"""Reviewer-only access to the assessment and the final human decision."""

from io import BytesIO
from secrets import compare_digest

from flask import Blueprint, jsonify, request, send_file, session
from werkzeug.exceptions import BadRequest

from vericlaim.reviews import ClaimStore, utc_timestamp


def reviewer_routes(store: ClaimStore, reviewer_key: str) -> Blueprint:
    """Create reviewer routes protected by a local demo access key."""
    api = Blueprint("reviewer", __name__, url_prefix="/api/reviewer")

    @api.before_request
    def check_access():
        if request.endpoint != "reviewer.access" and not session.get("reviewer"):
            return jsonify(message="Sign in to the reviewer workspace."), 401

    @api.route("/session", methods=["GET", "POST", "DELETE"])
    def access():
        if request.method == "GET":
            return jsonify(signed_in=bool(session.get("reviewer")))
        if request.method == "DELETE":
            session.clear()
            return jsonify(signed_in=False)
        fields = request.get_json(silent=True)
        key = fields.get("key") if isinstance(fields, dict) else None
        if not isinstance(key, str) or not compare_digest(key.encode(), reviewer_key.encode()):
            return jsonify(message="Check your reviewer access key and try again."), 401
        session.clear()
        session["reviewer"] = True
        return jsonify(signed_in=True)

    @api.get("/claims")
    def queue():
        view = request.args.get("view", "pending")
        if view not in {"pending", "reviewed", "automatic"}:
            raise BadRequest("Choose a valid queue view.")
        return jsonify(claims=store.list(view))

    @api.get("/claims/<uuid:receipt>")
    def details(receipt):
        record = store.get(str(receipt))
        if record is None:
            return jsonify(message="Claim not found."), 404
        return jsonify(record)

    @api.get("/claims/<uuid:receipt>/photo")
    def photo(receipt):
        image = store.photo(str(receipt))
        if image is None:
            return jsonify(message="Photo not found."), 404
        return send_file(BytesIO(image["photo"]), mimetype=image["photo_type"], conditional=False)

    @api.post("/claims/<uuid:receipt>/decision")
    def decide(receipt):
        record = store.get(str(receipt))
        if record is None:
            return jsonify(message="Claim not found."), 404
        if record["review"] or record["route"] == "automatic":
            return jsonify(message="This claim already has a final decision."), 409

        fields = request.get_json(silent=True)
        if not isinstance(fields, dict):
            raise BadRequest("Provide the review decision as an object.")
        outcome, reason = fields.get("outcome"), fields.get("reason")
        reviewer, citations = fields.get("reviewer"), fields.get("citations")
        if outcome not in ("covered", "not_covered"):
            raise BadRequest("Select a coverage decision.")
        if not isinstance(reviewer, str) or not 1 <= len(reviewer.strip()) <= 80:
            raise BadRequest("Enter a reviewer name or initials.")
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 1200:
            raise BadRequest("Enter a decision reason for the claimant.")
        evidence = {
            entry["evidence_id"] for entry in record["assessment"]["evidence_store"]["evidences"]
            if entry["attributes"].get("kind") not in {"fraud_benchmark", "fraud_benchmark_error", "photo_fraud_check"}
        }
        if not isinstance(citations, list) or not citations or any(
            not isinstance(citation, str) or citation not in evidence for citation in citations
        ):
            raise BadRequest("Select at least one valid item of claim evidence.")

        review = {
            "outcome": outcome,
            "reason": reason.strip(),
            "reviewer": reviewer.strip(),
            "citations": list(dict.fromkeys(citations)),
            "decided_at": utc_timestamp(),
        }
        if not store.resolve(str(receipt), review):
            return jsonify(message="This claim already has a final decision."), 409
        return jsonify(review=review)

    return api
