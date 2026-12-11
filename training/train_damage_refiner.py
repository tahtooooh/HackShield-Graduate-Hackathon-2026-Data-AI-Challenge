"""Train a CUDA pixel refiner on photos the frozen U-Net has never trained on."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb

from training.train_damage_unet import _segmentation_metrics
from training.vehide_samples import load_sample
from vericlaim.pixel_refiner import pixel_features
from vericlaim.vision import DamagePredictor


@torch.inference_mode()
def _predictions(predictor: DamagePredictor, root: Path, split: str, paths: list[Path]):
    for photo in paths:
        label = root / "labels" / split / photo.with_suffix(".txt").name
        try:
            pixels, mask = load_sample(photo, label, predictor.size, fast_jpeg=split == "train")
        except OSError:
            continue
        image = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
        yield image, predictor.probabilities(image), mask


def _choose_pixels(mask: np.ndarray, classes: int, random: np.random.Generator) -> np.ndarray:
    """Cover the entire frame and keep examples from smaller damage regions."""
    points = [random.choice(mask.size, 120, replace=False)]
    for label in range(1, classes):
        locations = np.flatnonzero(mask == label)
        if locations.size:
            points.append(random.choice(locations, min(90, locations.size), replace=False))
    return np.unique(np.concatenate(points))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--exclude-training", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photos", type=int, default=1200)
    parser.add_argument("--trees", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists() or args.photos < 1 or args.trees < 1:
        parser.error("Use a new output folder and positive photo and tree counts.")

    predictor = DamagePredictor(args.checkpoint)
    classes = len(predictor.classes)
    torch.set_num_threads(2)
    earlier = {path.name for path in (args.exclude_training / "images" / "train").iterdir()}
    pool = [path for path in sorted((args.data / "images" / "train").iterdir()) if path.name not in earlier]
    random = np.random.default_rng(42)
    if not pool:
        parser.error("The training split has no photos outside the excluded training set.")
    paths = [pool[index] for index in random.choice(len(pool), size=min(args.photos, len(pool)), replace=False)]
    pixels, labels = [], []
    for photo, scores, mask in _predictions(predictor, args.data, "train", paths):
        picked = _choose_pixels(mask, classes, random)
        pixels.append(pixel_features(photo, scores)[picked])
        labels.append(mask[picked])
        if len(labels) % 250 == 0:
            print(f"Collected labeled pixels from {len(labels)} training photos.", flush=True)
    photo_count = len(labels)
    X, y = np.concatenate(pixels), np.concatenate(labels)
    del pixels, labels
    print(f"Training a CUDA mask refiner on {len(y)} labeled pixels from {photo_count} photos.", flush=True)
    model = xgb.train({
        "tree_method": "hist", "device": "cuda", "objective": "multi:softprob", "num_class": classes,
        "max_bin": 64, "max_depth": 4, "eta": 0.1, "min_child_weight": 6,
        "subsample": 0.9, "colsample_bytree": 0.9, "seed": 42, "nthread": 3,
    }, xgb.QuantileDMatrix(X, label=y, max_bin=64), num_boost_round=args.trees)
    del X, y
    config = json.loads(model.save_config())
    device = config["learner"]["generic_param"]["device"]
    if not device.startswith("cuda"):
        raise RuntimeError("The mask refiner did not train on CUDA.")
    model.set_param({"device": "cpu", "nthread": 3})
    print(f"Training completed on {device}. Comparing blend settings on validation photos.", flush=True)

    candidates = [(blend, threshold) for blend in (0, 0.25, 0.5, 0.75, 1) for threshold in (0, 0.4, 0.5)]
    matrices = {candidate: np.zeros((classes, classes), dtype=np.int64) for candidate in candidates}
    paths = sorted((args.validation / "images" / "val").iterdir())
    count = 0
    for photo, scores, actual in _predictions(predictor, args.validation, "val", paths):
        probabilities = scores.movedim(1, -1).reshape(-1, classes).numpy()
        refined = model.inplace_predict(pixel_features(photo, scores))
        for blend, threshold in candidates:
            mixed = (1 - blend) * probabilities + blend * refined
            labels = mixed.argmax(axis=1)
            if threshold:
                labels[mixed.max(axis=1) < threshold] = 0
            pairs = classes * actual.astype(np.int64) + labels
            matrices[blend, threshold] += np.bincount(pairs, minlength=classes**2).reshape(classes, classes)
        count += 1
    if not count:
        raise ValueError("No readable validation photos.")
    results = {candidate: _segmentation_metrics(torch.from_numpy(matrix), predictor.classes)
               for candidate, matrix in matrices.items()}
    best = max(candidates, key=lambda candidate: results[candidate]["damage_macro_iou"])
    blend, threshold = best
    baseline = max(results[setting]["damage_macro_iou"] for setting in candidates if setting[0] == 0)

    args.output.mkdir(parents=True)
    model.save_model(args.output / "refiner.ubj")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["foreground_threshold"] = threshold
    if blend:
        checkpoint["pixel_refiner"] = {"file": "refiner.ubj", "blend": blend}
    torch.save(checkpoint, args.output / "best.pt")
    report = {
        "device": device, "training_photos": photo_count, "validation_photos": count,
        "selected_blend": blend, "selected_cutoff": threshold,
        "validation_macro_iou": results[best]["damage_macro_iou"], "baseline_validation_macro_iou": baseline,
        "candidates": [{"blend": b, "cutoff": t, "macro_iou": results[b, t]["damage_macro_iou"]}
                       for b, t in candidates],
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Validation selected blend {blend:.2f} and cutoff {threshold:.2f}, "
          f"damage macro IoU {results[best]['damage_macro_iou']:.2%} (baseline {baseline:.2%}).", flush=True)


if __name__ == "__main__":
    main()
