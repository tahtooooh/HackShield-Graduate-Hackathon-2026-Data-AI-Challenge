"""Compare saved damage models on the same VehiDE images."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from torch.utils.data import DataLoader

from training.train_damage_unet import _dataset, _evaluate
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--exclude-validation", type=Path, help="Dataset used for checkpoint selection.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()

    excluded = _unique_holdout(args.data, args.exclude_validation) if args.exclude_validation else frozenset()
    results = []
    datasets = {}
    for checkpoint in args.checkpoints:
        predictor = DamagePredictor(checkpoint)
        if predictor.size not in datasets:
            skipped = []
            dataset = _dataset(args.data, "val", predictor.size, skipped, excluded_names=excluded)
            datasets[predictor.size] = dataset, skipped
        dataset, skipped = datasets[predictor.size]
        metrics = _evaluate(predictor.model, DataLoader(dataset, batch_size=8), predictor.classes,
                            predictor.foreground_threshold)
        results.append({
            "checkpoint": str(checkpoint), "model": predictor.name, "images": len(dataset),
            "unreadable_images": skipped, "foreground_threshold": predictor.foreground_threshold, **metrics,
        })
        print(f"{predictor.name}: {len(dataset)} images, damage macro IoU {metrics['damage_macro_iou']:.2%}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "dataset": str(args.data),
        "excluded_validation_or_duplicate_images": len(excluded),
        "models": results,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
