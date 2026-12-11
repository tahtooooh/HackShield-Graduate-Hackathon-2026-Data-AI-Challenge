"""Read claim inputs and turn their contents into source-linked evidence.

Only this part of the pipeline reads the raw claim files. SVG descriptions are
fixture metadata; they are not the output of a damage-detection model.
"""

from base64 import b64decode
from collections.abc import Callable
from datetime import date
from decimal import InvalidOperation
import math
from pathlib import Path
import re
from typing import Any
import unicodedata
import xml.etree.ElementTree as ET

from vericlaim.evidence import add_evidence, record_error
from vericlaim.money import parse_amount
from vericlaim.settings import DAMAGE_LABELS, PHOTO_SUFFIXES

AMOUNT_PATTERN = re.compile(
    r"(?:montant total ttc|total repair amount|total amount)\s*:\s*"
    r"([0-9]+(?:[.,][0-9]{1,2})?)\s*(?:eur|€)"
)
ESTIMATE_DATE_PATTERN = re.compile(
    r"(?:date du devis|estimate date)\s*:\s*(\d{4}-\d{2}-\d{2})"
)
CLAUSE_PATTERN = re.compile(
    r"^## Clause (C-\d+) - ([^\n]+)\n(.*?)(?=^## |\Z)",
    re.MULTILINE | re.DOTALL,
)


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text.lower())
    return "".join(
        character for character in normalized if not unicodedata.combining(character)
    )


def _extract_form(store: dict, claim: Any, source_ref: str) -> bool:
    try:
        if not isinstance(claim, dict):
            raise ValueError("Claim must be a JSON object.")
        if not isinstance(claim.get("claim_id"), str) or not claim["claim_id"].strip():
            raise ValueError("claim_id must be a nonempty string.")
        if claim.get("domain", "auto") != "auto":
            raise ValueError("Only automobile claims are supported.")

        incident = claim["incident"]
        incident_date = date.fromisoformat(incident["date"])
        description = incident["description"]
        if not isinstance(description, str) or not description.strip():
            raise ValueError("An incident description is required.")

        event_type = incident.get("type")
        if event_type is None:
            # The demo form predates the explicit incident.type field.
            if re.search(r"\b(collision|choc|impact)\b", _normalize_text(description)):
                event_type = "collision"
        if event_type is not None and not isinstance(event_type, str):
            raise ValueError("Incident type must be a string.")
        reported_damage = incident.get("reported_damage")
        if reported_damage is not None and (
            not isinstance(reported_damage, str) or reported_damage not in DAMAGE_LABELS
        ):
            raise ValueError("Choose a supported reported damage type.")

        amount = parse_amount(
            claim.get("estimated_amount_eur", incident.get("estimated_amount_eur"))
        )
        add_evidence(
            store,
            "ev-form-incident-date",
            "form",
            f"{source_ref}#/incident/date",
            f"The declared incident date is {incident_date}.",
            kind="incident_date",
            value=incident_date.isoformat(),
        )
        add_evidence(
            store,
            "ev-form-incident-type",
            "form",
            f"{source_ref}#/incident",
            f"The declared incident type is {event_type or 'unknown'}.",
            kind="incident_type",
            value=event_type or "unknown",
        )
        add_evidence(
            store,
            "ev-form-description",
            "form",
            f"{source_ref}#/incident/description",
            description,
            kind="description",
            value=description,
        )
        add_evidence(
            store,
            "ev-form-claimed-amount",
            "form",
            source_ref,
            f"The claimed repair amount is {amount:.2f} EUR.",
            kind="claimed_amount",
            value=amount,
        )
        if reported_damage is not None:
            label, _ = DAMAGE_LABELS[reported_damage]
            add_evidence(
                store,
                "ev-form-reported-damage",
                "form",
                f"{source_ref}#/incident/reported_damage",
                f"The claimant reports {label.lower()} as the main damage.",
                kind="reported_damage",
                value=reported_damage,
                label=label,
            )

        attachments = claim.get("attachments", [])
        if not isinstance(attachments, list):
            raise ValueError("attachments must be a list.")
        references = [
            attachment.get("path") if isinstance(attachment, dict) else attachment
            for attachment in attachments
        ]
        add_evidence(
            store,
            "ev-form-attachments",
            "form",
            f"{source_ref}#/attachments",
            f"The form lists these attachments: {references}.",
            kind="attachment_manifest",
            value=references,
        )
    except (KeyError, TypeError, ValueError, InvalidOperation) as error:
        record_error(store, "invalid_input", f"Invalid claim form: {error}", source_ref)
        return False

    return True


def _extract_policy(store: dict, claim: dict, policy: Any, source_ref: str) -> None:
    if policy is None:
        record_error(
            store, "invalid_input", "The insurance policy is missing.", source_ref
        )
        return

    try:
        if not isinstance(policy, dict):
            raise ValueError("Policy must be a JSON object.")

        declared_policy_id = claim.get("policy_id")
        embedded_policy = claim.get("policy", {})
        if declared_policy_id is None and isinstance(embedded_policy, dict):
            declared_policy_id = embedded_policy.get("policy_id")
        if not declared_policy_id or declared_policy_id != policy.get("policy_id"):
            raise ValueError("Claim and policy identifiers do not match.")

        coverage = policy["coverage"]
        if isinstance(coverage, str):
            coverage = [
                (
                    "collision_damage"
                    if _normalize_text(coverage) == "dommages collision"
                    else coverage
                )
            ]
        if not isinstance(coverage, list) or not all(
            isinstance(item, str) for item in coverage
        ):
            raise ValueError("Policy coverage must be a list of strings.")

        deductible = parse_amount(policy["deductible_eur"])
        effective_from = date.fromisoformat(policy["effective_from"])
        effective_to = date.fromisoformat(policy["effective_to"])
        if effective_from > effective_to:
            raise ValueError("Policy effective dates are reversed.")

        add_evidence(
            store,
            "ev-policy-terms",
            "contract",
            f"policy:{declared_policy_id}",
            f"Policy {declared_policy_id} covers {', '.join(coverage)} from "
            f"{effective_from} to {effective_to}; deductible {deductible:.2f} EUR.",
            kind="policy",
            policy_id=declared_policy_id,
            coverage=coverage,
            deductible_eur=deductible,
            effective_from=effective_from.isoformat(),
            effective_to=effective_to.isoformat(),
        )
    except (KeyError, TypeError, ValueError, InvalidOperation) as error:
        record_error(
            store, "invalid_input", f"Invalid or incomplete policy: {error}", "policy"
        )


def extract_form_and_policy(
    store: dict,
    claim: Any,
    policy: Any,
    source_ref: str,
) -> None:
    """Validate form fields before recording the policy associated with the claim."""
    if _extract_form(store, claim, source_ref):
        _extract_policy(store, claim, policy, source_ref)


class LowQualityDocument(ValueError):
    """The document can be opened but has no usable text."""


def _read_document_text(path: Path) -> tuple[str, str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text, "pdf_text_layer"

    return path.read_text(encoding="utf-8-sig"), "synthetic_text_fixture"


def _extract_repair_document(
    store: dict,
    path: Path,
    attachment_index: int,
    source_ref: str,
) -> None:
    text, extraction_method = _read_document_text(path)
    if not text.strip():
        raise LowQualityDocument(
            "Document has no readable text; OCR is not implemented."
        )

    normalized_text = _normalize_text(text)
    amount_match = AMOUNT_PATTERN.search(normalized_text)
    if amount_match is None:
        raise ValueError("No supported repair-estimate amount was found.")

    amount = parse_amount(amount_match.group(1).replace(",", "."))
    add_evidence(
        store,
        f"ev-document-{attachment_index}-amount",
        "pdf",
        source_ref,
        f"The repair document states a total of {amount:.2f} EUR.",
        kind="repair_amount",
        value=amount,
        extraction_method=extraction_method,
        original_format=path.suffix.lower(),
    )

    date_match = ESTIMATE_DATE_PATTERN.search(normalized_text)
    if date_match is not None:
        estimate_date = date.fromisoformat(date_match.group(1))
        add_evidence(
            store,
            f"ev-document-{attachment_index}-date",
            "pdf",
            source_ref,
            f"The repair document is dated {estimate_date}.",
            kind="repair_date",
            value=estimate_date.isoformat(),
            extraction_method=extraction_method,
        )

    for line in text.splitlines():
        field, separator, area = line.partition(":")
        if (
            separator
            and _normalize_text(field.strip()) in {"zone", "damage area", "repair area"}
            and area.strip()
        ):
            add_evidence(
                store,
                f"ev-document-{attachment_index}-repair-area",
                "pdf",
                source_ref,
                f"The repair document lists this area: {area.strip()}.",
                kind="repair_area",
                value=area.strip(),
                extraction_method=extraction_method,
            )
            break


def _extract_svg_metadata(
    store: dict,
    path: Path,
    attachment_index: int,
    source_ref: str,
) -> None:
    image = ET.fromstring(path.read_text(encoding="utf-8-sig"))
    description = " ".join(
        "".join(element.itertext())
        for element in image
        if element.tag.rsplit("}", 1)[-1] in {"title", "desc"}
    )
    add_evidence(
        store,
        f"ev-image-{attachment_index}-fixture-metadata",
        "image",
        source_ref,
        f"Synthetic SVG description (metadata only): {description}",
        kind="fixture_metadata",
        extraction_method="svg_metadata_only",
    )


def _extract_damage_photo(
    store: dict, path: Path, index: int, reference: str, predictor: Callable[[Path], dict]
) -> None:
    prediction = predictor(path)
    items = prediction["findings"]
    mask = prediction["mask_png"]
    model = prediction["model"]
    confidence = prediction["mean_pixel_score"]
    if not isinstance(model, str) or not model.strip() or not isinstance(items, list):
        raise ValueError("Invalid damage model output.")
    if not isinstance(mask, str) or len(mask) > 2_000_000 or not b64decode(mask, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The damage model did not return a valid PNG mask.")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("The damage model returned an invalid confidence score.")
    findings = []
    seen = set()
    for item in items:
        kind = item["class_id"]
        fraction = item["pixel_fraction"]
        score = item["mean_pixel_score"]
        if kind not in DAMAGE_LABELS or kind in seen or not (0 < fraction <= 1 and 0 <= score <= 1):
            raise ValueError("The damage model returned an invalid finding.")
        seen.add(kind)
        label, color = DAMAGE_LABELS[kind]
        findings.append({"class_id": kind, "label": label, "color": color, "pixel_fraction": fraction, "mean_pixel_score": score})
    labels = ", ".join(item["label"] for item in findings)
    evidence_id = f"ev-image-{index}-damage-prediction"
    add_evidence(
        store,
        evidence_id,
        "image",
        reference,
        f"Model-predicted photo labels: {labels or 'no damage pixels flagged'}.",
        confidence=confidence,
        kind="damage_prediction",
        model=model,
        image_size=prediction.get("image_size"),
        findings=findings,
        mask_png=mask,
        foreground_threshold=prediction.get("foreground_threshold", 0.0),
        horizontal_flip_tta=prediction.get("horizontal_flip_tta", False),
        class_score_cutoffs=prediction.get("class_score_cutoffs"),
        confidence_method="mean of the model's highest class score across image pixels",
    )


def extract_attachments(
    store: dict,
    claim: Any,
    attachment_base: Path,
    damage_predictor: Callable[[Path], dict] | None = None,
) -> None:
    """Process supported attachments and record individual failures for review."""
    attachments = claim.get("attachments", []) if isinstance(claim, dict) else []
    if not isinstance(attachments, list):
        return

    # Starter claims refer to a sibling sample-claim directory via ../ paths.
    allowed_root = attachment_base.resolve().parent
    for index, attachment in enumerate(attachments, start=1):
        reference = (
            attachment.get("path") if isinstance(attachment, dict) else attachment
        )
        if not isinstance(reference, str) or not reference.strip():
            record_error(store, "invalid_input", "An attachment has no valid path.")
            continue

        path = (attachment_base / reference).resolve()
        if not path.is_relative_to(allowed_root):
            record_error(
                store,
                "invalid_input",
                "Attachment path leaves the permitted data directory.",
                reference,
            )
            continue
        if not path.is_file():
            record_error(
                store, "invalid_input", f"Attachment is missing: {reference}", reference
            )
            continue

        try:
            if path.suffix.lower() in {".txt", ".pdf"}:
                _extract_repair_document(store, path, index, reference)
            elif path.suffix.lower() == ".svg":
                _extract_svg_metadata(store, path, index, reference)
            elif path.suffix.lower() in PHOTO_SUFFIXES:
                if damage_predictor is None:
                    record_error(store, "model_unavailable", "Damage photo analysis is unavailable. The photo requires manual verification.", reference)
                else:
                    _extract_damage_photo(store, path, index, reference, damage_predictor)
            else:
                record_error(
                    store,
                    "invalid_input",
                    f"Unsupported attachment format: {path.suffix}",
                    reference,
                )
        except LowQualityDocument as error:
            record_error(store, "low_quality", str(error), reference)
        except Exception as error:
            # Parser failures must leave a reviewable dossier, not abort the batch.
            record_error(
                store,
                "extraction_failed",
                f"Could not read {reference}: {type(error).__name__}: {error}",
                reference,
            )


def extract_contract_clauses(store: dict, contract_path: Path) -> None:
    """Load the numbered clauses of the supplied synthetic policy."""
    try:
        text = contract_path.read_text(encoding="utf-8-sig")
        sections = CLAUSE_PATTERN.findall(text)
        if not sections:
            raise ValueError("No supported synthetic contract clauses were found.")

        for clause_id, title, body in sections:
            add_evidence(
                store,
                f"ev-contract-{clause_id.lower()}",
                "contract",
                f"{contract_path.name}#{clause_id}",
                body.strip(),
                kind="clause",
                clause_id=clause_id,
                title=title.strip(),
            )
    except (OSError, UnicodeError, ValueError) as error:
        record_error(
            store,
            "extraction_failed",
            f"Contract extraction failed: {error}",
            contract_path.name,
        )
