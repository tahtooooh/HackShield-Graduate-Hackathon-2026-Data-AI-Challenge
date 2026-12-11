"""Inspect downloaded images and annotation structure before choosing a converter."""

import json
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _describe_annotations(path: Path, dataset_root: Path) -> dict:
    summary = {"path": path.relative_to(dataset_root).as_posix()}
    try:
        content = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(content, dict) and {"images", "annotations"} <= content.keys():
            summary.update(
                format="coco",
                image_records=len(content["images"]),
                region_count=len(content["annotations"]),
            )
            return summary

        metadata = (
            content.get("_via_img_metadata", content)
            if isinstance(content, dict)
            else {}
        )
        records = (
            [
                record
                for record in metadata.values()
                if isinstance(record, dict) and {"filename", "regions"} <= record.keys()
            ]
            if isinstance(metadata, dict)
            else []
        )
        if not records:
            summary.update(
                format="unknown", note="Inspect the schema before converting labels."
            )
            return summary

        regions = []
        for record in records:
            image_regions = record["regions"]
            regions.extend(
                image_regions.values()
                if isinstance(image_regions, dict)
                else image_regions
            )

        attribute_examples = [
            region["region_attributes"]
            for region in regions
            if isinstance(region, dict)
            and isinstance(region.get("region_attributes"), dict)
        ]
        summary.update(
            format="via",
            image_records=len(records),
            region_count=len(regions),
            region_attribute_keys=sorted(
                {key for attributes in attribute_examples for key in attributes}
            ),
            example_region_attributes=(
                attribute_examples[0] if attribute_examples else {}
            ),
        )
    except (OSError, UnicodeError, ValueError, TypeError) as error:
        summary.update(format="unreadable", error=str(error))

    return summary


def inspect_dataset(dataset_root: Path) -> dict:
    """Report actual local files; finding files does not certify training readiness."""
    image_paths = []
    annotation_paths = []
    if dataset_root.is_dir():
        for path in dataset_root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(path)
            elif path.suffix.lower() == ".json":
                annotation_paths.append(path)

    image_paths.sort()
    annotation_paths.sort()
    files_found = bool(image_paths and annotation_paths)
    return {
        "status": "files_found" if files_found else "waiting_for_extracted_dataset",
        "image_count": len(image_paths),
        "annotation_file_count": len(annotation_paths),
        "example_image": (
            image_paths[0].relative_to(dataset_root).as_posix() if image_paths else None
        ),
        "annotations": [
            _describe_annotations(path, dataset_root) for path in annotation_paths
        ],
        "next_step": (
            "Verify class names, image references, and train/validation separation before conversion."
            if files_found
            else "Extract VehiDE into data/vehide, then rerun this playground."
        ),
    }
