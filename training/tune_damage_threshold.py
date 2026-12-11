"""Choose a damage-label confidence cutoff on validation photos only."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from training.train_damage_unet import _dataset, _evaluate_thresholds
from vericlaim.vision import DamagePredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-data", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--try-flip", action="store_true", help="Evaluate prediction averaging with a reflected photo.")
    parser.add_argument("--class-cutoffs", action="store_true", help="Select photo score cutoffs for each damage class.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new path for the threshold-tuned checkpoint.")

    predictor = DamagePredictor(args.checkpoint)
    if predictor.refiner is not None:
        parser.error("The mask refiner selects its own cutoff during training.")
    skipped = []
    dataset = _dataset(args.validation_data, "val", predictor.size, skipped)
    candidates = (0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)
    loader = DataLoader(dataset, batch_size=8)
    trials = {"plain": _evaluate_thresholds(predictor.model, loader, predictor.classes, candidates)}
    if args.try_flip:
        trials["flip"] = _evaluate_thresholds(predictor.model, loader, predictor.classes, candidates, flip_tta=True)
    selected_mode, selected = max(
        ((mode, threshold) for mode in trials for threshold in candidates),
        key=lambda entry: trials[entry[0]][entry[1]]["damage_macro_iou"],
    )
    selected_iou = trials[selected_mode][selected]["damage_macro_iou"]
    class_cutoffs = None
    if args.class_cutoffs:
        for mode, metrics in trials.items():
            thresholds = [0.0]
            ious = []
            for label in predictor.classes[1:]:
                scores = {threshold: result["class_iou"][label] for threshold, result in metrics.items()
                          if result["class_iou"][label] is not None}
                if scores:
                    cutoff = max(scores, key=lambda value: (scores[value], -abs(value - selected)))
                    ious.append(scores[cutoff])
                else:
                    cutoff = selected
                thresholds.append(cutoff)
            # A small minimum improvement avoids adopting a more complex operating point for a tie.
            if ious and mean(ious) > selected_iou + 0.001:
                selected_mode, selected_iou, class_cutoffs = mode, mean(ious), thresholds
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["foreground_threshold"] = selected
    checkpoint["horizontal_flip_tta"] = selected_mode == "flip"
    if class_cutoffs is not None:
        checkpoint["class_score_cutoffs"] = class_cutoffs
    else:
        checkpoint.pop("class_score_cutoffs", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    metrics = {
        "checkpoint": str(args.checkpoint), "validation_photos": len(dataset), "skipped": skipped,
        "selected_threshold": selected,
        "selected_mode": selected_mode,
        "selected_class_cutoffs": dict(zip(predictor.classes, class_cutoffs)) if class_cutoffs else None,
        "selected_validation_macro_iou": selected_iou,
        "validation_macro_iou": {
            mode: {threshold: results[threshold]["damage_macro_iou"] for threshold in candidates}
            for mode, results in trials.items()
        },
    }
    args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    setting = "per-class cutoffs" if class_cutoffs else f"cutoff {selected:.2f}"
    print(f"Validation selected {selected_mode} with {setting}, macro IoU {selected_iou:.2%}.")


if __name__ == "__main__":
    main()
