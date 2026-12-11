"""Compare saved damage models on the same VehiDE images."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from training.train_damage_unet import _dataset, _evaluate, _segmentation_metrics
from vericlaim.vision import DamagePredictor


def _unique_holdout(data: Path, excluded_data: Path) -> frozenset[str]:
    earlier = sorted((excluded_data / "images" / "val").iterdir())
    excluded_names = {path.name for path in earlier}
    seen = set()
    for path in earlier:
        with path.open("rb") as handle:
            seen.add(file_digest(handle, "sha256").digest())
    for path in sorted((data / "images" / "val").iterdir()):
        if path.name in excluded_names:
            continue
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").digest()
        if digest in seen:
            excluded_names.add(path.name)
        else:
            seen.add(digest)
    return frozenset(excluded_names)


@torch.inference_mode()
def _evaluate_predictor(predictor: DamagePredictor, loader: DataLoader) -> dict:
    classes = len(predictor.classes)
    confusion = torch.zeros((classes, classes), dtype=torch.int64)
    for photos, targets in loader:
        scores, labels = predictor.probabilities(photos).max(dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("The checkpoint produced non-finite validation scores.")
        labels = predictor.filter_labels(scores, labels)
        if labels.shape[-2:] != targets.shape[-2:]:
            labels = F.interpolate(labels[:, None].float(), size=targets.shape[-2:], mode="nearest")[:, 0].long()
        pairs = classes * targets.long().flatten() + labels.flatten()
        confusion += torch.bincount(pairs, minlength=classes**2).reshape(classes, classes)
    return _segmentation_metrics(confusion, predictor.classes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--exclude-validation", type=Path, help="Dataset used for checkpoint selection.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-size", type=int, help="Compare all predicted masks against labels at this size.")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.reference_size is not None and args.reference_size < 1:
        parser.error("The comparison reference size must be positive.")

    excluded = _unique_holdout(args.data, args.exclude_validation) if args.exclude_validation else frozenset()
    results = []
    datasets = {}

    def at_size(size):
        if size not in datasets:
            skipped = []
            dataset = _dataset(args.data, "val", size, skipped, excluded_names=excluded)
            datasets[size] = dataset, skipped
        return datasets[size]

    for checkpoint in args.checkpoints:
        predictor = DamagePredictor(checkpoint)
        dataset, skipped = at_size(predictor.size)
        if args.reference_size is not None and predictor.size != args.reference_size:
            reference, skipped_reference = at_size(args.reference_size)
            if skipped != skipped_reference:
                raise ValueError("The same photos must be readable at both comparison resolutions.")
            dataset = TensorDataset(dataset.tensors[0], reference.tensors[-1])
        loader = DataLoader(dataset, batch_size=8)
        if predictor.refiner is None and predictor.class_score_cutoffs is None:
            metrics = _evaluate(predictor.model, loader, predictor.classes,
                                predictor.foreground_threshold, flip_tta=predictor.horizontal_flip_tta)
        else:
            metrics = _evaluate_predictor(predictor, loader)
        results.append({
            "checkpoint": str(checkpoint), "model": predictor.name, "images": len(dataset),
            "unreadable_images": skipped, "foreground_threshold": predictor.foreground_threshold,
            "horizontal_flip_tta": predictor.horizontal_flip_tta, **metrics,
        })
        print(f"{predictor.name}: {len(dataset)} images, damage macro IoU {metrics['damage_macro_iou']:.2%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "dataset": str(args.data),
        "reference_size": args.reference_size,
        "excluded_validation_or_duplicate_images": len(excluded),
        "models": results,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
