"""Train a CPU baseline for pixel-level damage classification on VehiDE."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

from training.vehide_samples import load_sample

BACKGROUND = "background"


def _pixel_features(image: np.ndarray) -> np.ndarray:
    gray = image.mean(axis=2)
    channels = list(np.moveaxis(image, 2, 0))
    # Local color and edge cues give the forest some context around each pixel.
    for scale in (1, 3, 7):
        channels.append(gaussian_filter(gray, scale))
        channels.append(gaussian_gradient_magnitude(gray, scale))
    return np.stack(channels, axis=-1).reshape(-1, len(channels))


def _training_pixels(paths: list[Path], labels: Path, size: int, seed: int):
    rng = np.random.default_rng(seed)
    features = []
    targets = []
    for path in paths:
        image, mask = load_sample(path, labels / (path.stem + ".txt"), size)
        # Limit the number of pixels per class from a single image.
        selected = []
        for class_id in np.unique(mask):
            pixels = np.flatnonzero(mask == class_id)
            selected.extend(rng.choice(pixels, min(len(pixels), 96), replace=False))
        features.append(_pixel_features(image)[selected])
        targets.append(mask[selected])
    return np.concatenate(features), np.concatenate(targets)


def _measure(
    model, paths: list[Path], labels: Path, size: int, classes: list[str]
) -> dict:
    class_ids = np.arange(len(classes))
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    predict_times = []
    for path in paths:
        started = perf_counter()
        image, mask = load_sample(path, labels / (path.stem + ".txt"), size)
        predicted = model.predict(_pixel_features(image))
        predict_times.append((perf_counter() - started) * 1000)
        confusion += confusion_matrix(mask, predicted, labels=class_ids)
    correct = confusion.diagonal()
    total = confusion.sum(axis=0) + confusion.sum(axis=1) - correct
    iou = [float(hit / count) if count else None for hit, count in zip(correct, total)]
    damage_iou = [value for value in iou[1:] if value is not None]
    return {
        "damage_macro_iou": float(np.mean(damage_iou)),
        "pixel_accuracy": float(correct.sum() / confusion.sum()),
        "class_iou": dict(zip(classes, iou)),
        "pixel_confusion_matrix": confusion.tolist(),
        "mean_processing_ms_per_image": float(np.mean(predict_times)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Converted VehiDE directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")

    config = json.loads((args.data / "dataset.yaml").read_text(encoding="utf-8"))
    classes = [BACKGROUND, *config["names"]]
    train = sorted((args.data / "images/train").iterdir())
    validation = sorted((args.data / "images/val").iterdir())
    started = perf_counter()
    features, targets = _training_pixels(
        train, args.data / "labels/train", args.imgsz, 42
    )
    model = RandomForestClassifier(
        n_estimators=48, max_depth=14, n_jobs=2, random_state=42
    )
    model.fit(features, targets)
    train_seconds = perf_counter() - started
    report = {
        "model": "Random forest with multiscale color and edge features",
        "task": "Semantic segmentation at reduced resolution",
        "scope": "VehiDE pilot; overlapping polygons use the last annotation",
        "scikit_learn": version("scikit-learn"),
        "image_size": args.imgsz,
        "training_pixels": len(targets),
        "training_seconds": round(train_seconds, 2),
        "preparation": json.loads(
            (args.data / "preparation.json").read_text(encoding="utf-8")
        ),
        "validation": _measure(
            model, validation, args.data / "labels/val", args.imgsz, classes
        ),
    }
    args.output.mkdir(parents=True)
    joblib.dump(
        {"model": model, "classes": classes, "imgsz": args.imgsz},
        args.output / "damage.joblib",
        compress=3,
    )
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Damage macro IoU: {report['validation']['damage_macro_iou']:.3f}", flush=True
    )


if __name__ == "__main__":
    main()
