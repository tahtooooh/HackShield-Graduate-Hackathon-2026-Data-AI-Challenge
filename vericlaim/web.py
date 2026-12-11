"""Serve the local React test workspace and its claim-processing API."""

import argparse
from collections.abc import Callable
from functools import partial
import json
from logging import getLogger
from os import environ
from pathlib import Path
from pickle import UnpicklingError
from secrets import token_hex, token_urlsafe
from shutil import copyfile
from tempfile import TemporaryDirectory

from flask import Flask, jsonify, request
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from vericlaim.cli import read_json
from vericlaim.fraud_model import FraudModel
from vericlaim.pipeline import process_claim
from vericlaim.reviewer_api import reviewer_routes
from vericlaim.reviews import ClaimStore, claimant_status
from vericlaim.settings import (
    DAMAGE_LABELS,
    DEFAULT_CLAIMS_PATH,
    DEFAULT_CONTRACT_PATH,
    DEFAULT_POLICIES_PATH,
    PHOTO_SUFFIXES,
    PROJECT_ROOT,
)
from vericlaim.validation import InvalidOutput


WEB_BUILD = PROJECT_ROOT / "web" / "dist"
LOCAL_STATE = PROJECT_ROOT / "runs"
ESTIMATE_SUFFIXES = {".pdf", ".txt"}
MAX_ATTACHMENT_BYTES = 8_000_000


def _sample_paths(sample: dict | None, include_estimate: bool) -> list[Path]:
    if sample is None:
        return []
    paths = [DEFAULT_CLAIMS_PATH.parent / ref for ref in sample["attachments"]]
    return [
        path
        for path in paths
        if include_estimate or path.suffix.lower() not in ESTIMATE_SUFFIXES
    ]


def _prepare_claim(fields: dict) -> dict:
    reported_damage = fields.get("reported_damage")
    return {
        "claim_id": fields.get("claim_id"),
        "domain": "auto",
        "policy_id": fields.get("policy_id"),
        "estimated_amount_eur": fields.get("estimated_amount_eur"),
        "incident": {
            "date": fields.get("incident_date"),
            "type": fields.get("incident_type"),
            "description": fields.get("description"),
            "reported_damage": None if reported_damage == "" else reported_damage,
        },
        "attachments": [],
    }


def _save_attachment(
    upload: FileStorage | None, directory: Path, suffixes: set[str] | frozenset[str], label: str
) -> str:
    if upload is None:
        raise BadRequest(f"Choose {label}.")
    filename = secure_filename(upload.filename or "")
    if Path(filename).suffix.lower() not in suffixes:
        raise BadRequest(f"Choose {label}.")
    destination = directory / filename
    upload.save(destination)
    if destination.stat().st_size > MAX_ATTACHMENT_BYTES:
        raise RequestEntityTooLarge()
    return filename


def _evaluate_form(
    samples: dict,
    policies: dict,
    damage_predictor: Callable[[Path], dict] | None,
    fraud_model: FraudModel | None,
) -> tuple[dict, bytes | None, str | None]:
    try:
        fields = json.loads(request.form.get("claim", ""))
    except ValueError as error:
        raise BadRequest("The claim form could not be read.") from error
    if not isinstance(fields, dict):
        raise BadRequest("The claim form must be an object.")

    fraud_predictor = None
    profile = request.form.get("fraud_profile")
    if profile is not None:
        if fraud_model is None:
            raise BadRequest("Start VeriClaim with a fraud checkpoint to run the historical benchmark.")
        try:
            normalized_profile = fraud_model.validate(json.loads(profile))
        except ValueError as error:
            raise BadRequest(str(error)) from error
        fraud_predictor = partial(fraud_model.score, normalized_profile)

    sample_id = request.form.get("sample_id", "")
    if sample_id and sample_id not in samples:
        raise BadRequest("Choose one of the supplied sample claims.")
    sample = samples.get(sample_id)
    mode = request.form.get("estimate_mode", "none")
    if mode not in {"sample", "none", "upload"}:
        raise BadRequest("Choose a supported repair estimate option.")
    if mode == "sample" and sample is None:
        raise BadRequest("Choose a sample claim before using its estimate.")

    claim = _prepare_claim(fields)
    policy_id = claim["policy_id"]
    if not isinstance(policy_id, str) or policy_id not in policies:
        raise BadRequest("Choose a synthetic policy from the list.")

    photo = request.files.get("photo")

    # Only server-selected fixture paths or multipart uploads become attachments.
    with TemporaryDirectory(prefix="vericlaim-web-") as directory:
        attachment_base = Path(directory)
        for path in _sample_paths(sample, mode == "sample"):
            copyfile(path, attachment_base / path.name)
            claim["attachments"].append(path.name)

        if mode == "upload":
            estimate_name = _save_attachment(
                request.files.get("estimate"),
                attachment_base,
                ESTIMATE_SUFFIXES,
                "a PDF or TXT repair estimate",
            )
            claim["attachments"].append(estimate_name)
        photo_name = None
        if photo is not None:
            photo_name = _save_attachment(
                photo, attachment_base, PHOTO_SUFFIXES, "a JPEG or PNG damage photo"
            )
            claim["attachments"].append(photo_name)

        assessment = process_claim(
            claim,
            policies[policy_id],
            attachment_base,
            DEFAULT_CONTRACT_PATH,
            source_ref="manual-claim-form",
            damage_predictor=damage_predictor,
            fraud_predictor=fraud_predictor,
        )
        has_photo_analysis = any(
            item["attributes"].get("kind") == "damage_prediction"
            for item in assessment["evidence_store"]["evidences"]
        )
        if photo_name and has_photo_analysis:
            content = (attachment_base / photo_name).read_bytes()
            content_type = "image/png" if content.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
            return assessment, content, content_type
        return assessment, None, None


def create_app(
    damage_predictor: Callable[[Path], dict] | None = None,
    *,
    fraud_model: FraudModel | None = None,
    database_url: str | URL = "sqlite://",
    reviewer_key: str | None = None,
) -> Flask:
    """Build the loopback demo app with the bundled synthetic cases."""
    app = Flask(__name__, static_folder=str(WEB_BUILD), static_url_path="")
    app.config.update(
        MAX_CONTENT_LENGTH=2 * MAX_ATTACHMENT_BYTES + 100_000,
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
        SECRET_KEY=token_hex(32),
        SESSION_COOKIE_NAME="vericlaim_reviewer",
        SESSION_COOKIE_SAMESITE="Strict",
    )
    store = ClaimStore(database_url)
    app.extensions["claim_store"] = store
    app.register_blueprint(reviewer_routes(store, reviewer_key or token_urlsafe(24)))
    samples = {case["claim_id"]: case for case in read_json(DEFAULT_CLAIMS_PATH)}
    policies = {policy["policy_id"]: policy for policy in read_json(DEFAULT_POLICIES_PATH)}

    @app.get("/")
    @app.get("/track")
    @app.get("/agent")
    def workspace():
        return app.send_static_file("index.html")

    @app.after_request
    def protect_responses(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/workspace")
    def inputs():
        return jsonify(
            claims=[
                {
                    **{key: value for key, value in case.items() if key != "attachments"},
                    "documents": [
                        path.name for path in _sample_paths(case, include_estimate=True)
                    ],
                }
                for case in samples.values()
            ],
            policies=list(policies.values()),
            photo_enabled=damage_predictor is not None,
            damage_types=[{"id": kind, "label": label} for kind, (label, _) in DAMAGE_LABELS.items()],
            fraud_model=fraud_model.describe() if fraud_model is not None else None,
        )

    @app.get("/api/health")
    def health():
        with store.engine.connect() as connection:
            connection.exec_driver_sql("SELECT 1")
        return jsonify(status="ok")

    @app.post("/api/claims")
    def submit():
        try:
            assessment, photo, photo_type = _evaluate_form(samples, policies, damage_predictor, fraud_model)
            return jsonify(claimant_status(store.submit(assessment, photo, photo_type))), 201
        except InvalidOutput as error:
            app.logger.warning("Decision rejected: %s", error)
            return jsonify(message="The assessment could not be validated. Please check the claim and retry."), 422

    @app.get("/api/claims/<uuid:receipt>")
    def track(receipt):
        record = store.get(str(receipt))
        if record is None:
            return jsonify(message="Check the tracking ID and try again."), 404
        return jsonify(claimant_status(record))

    @app.errorhandler(BadRequest)
    def bad_request(error):
        return jsonify(message=error.description), 400

    @app.errorhandler(RequestEntityTooLarge)
    def oversized_request(_error):
        return jsonify(message="Keep each attachment at or below 8 MB."), 413

    @app.errorhandler(SQLAlchemyError)
    def storage_unavailable(error):
        app.logger.error("Claim database operation failed: %s", type(error).__name__)
        return jsonify(message="The claim database is unavailable. Try again shortly."), 503

    @app.errorhandler(500)
    def processing_failed(_error):
        return jsonify(message="Claim processing failed. Please try again."), 500

    return app


def _local_reviewer_key() -> str:
    if environ.get("VERICLAIM_REVIEWER_KEY"):
        return environ["VERICLAIM_REVIEWER_KEY"]
    path = LOCAL_STATE / "reviewer-key.txt"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(token_hex(12) + "\n")
    except FileExistsError:
        pass
    return path.read_text(encoding="utf-8").strip()


def _database_url() -> str | URL:
    override = environ.get("VERICLAIM_DATABASE_URL")
    if override:
        return override
    if password_file := environ.get("VERICLAIM_DATABASE_PASSWORD_FILE"):
        return URL.create(
            "postgresql+psycopg",
            username="vericlaim",
            password=Path(password_file).read_text(encoding="utf-8").rstrip("\r\n"),
            host="db",
            database="vericlaim",
        )
    return f"sqlite:///{LOCAL_STATE / 'claims.db'}"


def _load_damage_predictor(checkpoint: Path | None):
    if checkpoint is None:
        return None
    try:
        from vericlaim.vision import DamagePredictor

        return DamagePredictor(checkpoint)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError, TypeError, EOFError, UnpicklingError) as error:
        getLogger(__name__).warning("Damage checkpoint unavailable (%s). Photos will be referred for review.", type(error).__name__)
        return None


def main() -> None:
    """Run the local server and serve the built frontend when available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--wsgi", action="store_true", help="Serve the app with Waitress.")
    parser.add_argument("--damage-model", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--fraud-model", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    damage_predictor = _load_damage_predictor(args.damage_model)
    fraud_model = None
    if args.fraud_model is not None:
        try:
            fraud_model = FraudModel(args.fraud_model)
            fraud_model.score(fraud_model.validate(fraud_model.describe()["example"]))
        except (OSError, ImportError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, EOFError, UnpicklingError) as error:
            getLogger(__name__).warning("Historical fraud benchmark unavailable (%s).", type(error).__name__)
            fraud_model = None
    LOCAL_STATE.mkdir(exist_ok=True)
    app = create_app(
        damage_predictor, fraud_model=fraud_model,
        database_url=_database_url(), reviewer_key=_local_reviewer_key(),
    )
    if args.wsgi:
        from waitress import serve

        serve(app, host=args.host, port=args.port, max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
    else:
        app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
