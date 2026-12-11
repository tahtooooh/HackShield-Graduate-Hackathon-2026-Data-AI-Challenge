"""Convert the supplied VehiDE polygons to YOLO segmentation labels."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import shutil

from PIL import Image

SPLITS = {
    "train": ("0Train_via_annos.json", "image"),
    "val": ("0Val_via_annos.json", "validation"),
}
CLASSES = ("be_den", "mat_bo_phan", "mop_lom", "rach", "thung", "tray_son", "vo_kinh")
CLASS_IDS = {name: index for index, name in enumerate(CLASSES)}


def _read_split(root: Path, split: str) -> list[tuple[Path, list]]:
    annotation_name, image_folder = SPLITS[split]
    annotations = json.loads((root / annotation_name).read_text(encoding="utf-8-sig"))
    if not isinstance(annotations, dict):
        raise ValueError(f"Expected a VIA image mapping for {split}.")
    annotations = annotations.get("_via_img_metadata", annotations)
    if not isinstance(annotations, dict):
        raise ValueError(f"Expected a VIA image mapping for {split}.")
    by_name = {}
    for path in (root / image_folder).rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if path.name in by_name:
                raise ValueError(f"Duplicate image filename in {split}: {path.name}")
            by_name[path.name] = path
    records = {}
    for key, annotation in annotations.items():
        name = annotation.get("filename", key)
        if name in records:
            raise ValueError(f"Multiple annotation entries for {name}.")
        regions = annotation["regions"]
        records[name] = list(regions.values()) if isinstance(regions, dict) else regions
    missing = [name for name in records if name not in by_name]
    if missing:
        raise ValueError(
            f"{split} has {len(missing)} missing images; first: {missing[0]}"
        )
    return [
        (by_name[name], records[name]) for name in sorted(records)
    ]


def _hash_image(path: Path) -> bytes:
    with path.open("rb") as image_file:
        return file_digest(image_file, "sha256").digest()


def _polygon_label(region: dict, width: int, height: int) -> tuple[str | None, bool]:
    shape = region.get("shape_attributes", region)
    classes = region.get("region_attributes", region)
    class_id = CLASS_IDS[classes["class"]]
    x = shape["all_points_x"] if "all_points_x" in shape else shape["all_x"]
    y = shape["all_points_y"] if "all_points_y" in shape else shape["all_y"]
    points = list(zip(x, y, strict=True))
    if any(not math.isfinite(px) or not math.isfinite(py) for px, py in points):
        raise ValueError("VIA polygon contains non-finite coordinates.")
    clipped = [(min(max(x, 0), width), min(max(y, 0), height)) for x, y in points]
    if len(set(clipped)) < 3:
        return None, clipped != points
    # Discard zero-area outlines after clipping annotation points at image edges.
    pairs = zip(clipped, clipped[1:] + clipped[:1])
    if sum(x1 * y2 - y1 * x2 for (x1, y1), (x2, y2) in pairs) == 0:
        return None, clipped != points
    coordinates = " ".join(f"{x / width:.7f} {y / height:.7f}" for x, y in clipped)
    return f"{class_id} {coordinates}", clipped != points


def _write_split(output: Path, split: str, records: list[tuple[Path, list]], *, skip_unreadable: bool = False) -> dict:
    image_dir = output / "images" / split
    label_dir = output / "labels" / split
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    counts = Counter()
    skipped = 0
    clipped = 0
    unreadable = []
    for path, regions in records:
        try:
            with Image.open(path) as image:
                # Masks and the runtime use the displayed EXIF orientation.
                width, height = image.size
                if image.getexif().get(274) in {5, 6, 7, 8}:
                    width, height = height, width
        except OSError:
            if not skip_unreadable:
                raise
            unreadable.append(path.name)
            continue
        lines = []
        for region in regions:
            label, adjusted = _polygon_label(region, width, height)
            clipped += adjusted
            if label is None:
                skipped += 1
                continue
            lines.append(label)
            counts[region["class"]] += 1
        if not lines:
            raise ValueError(f"No usable damage polygon in {path.name}")
        shutil.copyfile(path, image_dir / path.name)
        (label_dir / f"{path.stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    return {
        "images": len(records) - len(unreadable),
        "unreadable_images": unreadable,
        "instances_by_class": dict(sorted(counts.items())),
        "clipped_polygons": clipped,
        "skipped_degenerate_polygons": skipped,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/vehide"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=0, help="0 uses all images")
    parser.add_argument("--val-limit", type=int, default=0, help="0 uses all images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_limit, args.val_limit) < 0:
        parser.error("Image limits must be nonnegative.")
    if args.output.exists():
        parser.error(
            "Choose a new output directory so old labels cannot enter this run."
        )

    train = _read_split(args.source, "train")
    val = _read_split(args.source, "val")
    print(
        f"Checking exact duplicate files across {len(train)} train and {len(val)} validation images.",
        flush=True,
    )
    train_hashes = {_hash_image(path) for path, _ in train}
    clean_val = [
        (path, labels) for path, labels in val if _hash_image(path) not in train_hashes
    ]
    rng = random.Random(args.seed)
    rng.shuffle(train)
    rng.shuffle(clean_val)
    train = train[: args.train_limit or None]
    clean_val_count = len(clean_val)
    clean_val = clean_val[: args.val_limit or None]
    if not train or not clean_val:
        raise ValueError("Conversion requires images in both splits.")
    args.output.mkdir(parents=True)
    summary = {
        "seed": args.seed,
        "cross_split_exact_duplicate_images_excluded": len(val) - clean_val_count,
        "train": _write_split(args.output, "train", train),
        "val": _write_split(args.output, "val", clean_val),
    }
    yaml_config = {
        "path": args.output.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": list(CLASSES),
    }
    # JSON is a valid YAML subset and keeps preparation free of a YAML dependency.
    (args.output / "dataset.yaml").write_text(
        json.dumps(yaml_config, indent=2), encoding="utf-8"
    )
    (args.output / "preparation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
