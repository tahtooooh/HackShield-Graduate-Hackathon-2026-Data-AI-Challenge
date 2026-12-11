"""Choose a damage-label confidence cutoff on validation photos only."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.train_damage_unet import _dataset, _evaluate_thresholds
from vericlaim.vision import DamagePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new path for the threshold-tuned checkpoint.")

    predictor = DamagePredictor(args.checkpoint)
    skipped = []
    dataset = _dataset(args.validation_data, "val", predictor.size, skipped)
    candidates = (0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)
    results = _evaluate_thresholds(predictor.model, DataLoader(dataset, batch_size=8), predictor.classes, candidates)
    selected = max(candidates, key=lambda threshold: results[threshold]["damage_macro_iou"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["foreground_threshold"] = selected
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    metrics = {
        "checkpoint": str(args.checkpoint), "validation_photos": len(dataset), "skipped": skipped,
        "selected_threshold": selected,
        "validation_macro_iou": {threshold: results[threshold]["damage_macro_iou"] for threshold in candidates},
    }
    args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Validation selected cutoff {selected:.2f}, macro IoU {results[selected]['damage_macro_iou']:.2%}.")


if __name__ == "__main__":
    main()
