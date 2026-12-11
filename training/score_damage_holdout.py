"""Measure frozen checkpoints and save visual errors on the same final test set."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from training.prepare_vehide import CLASSES, _hash_image
from training.train_damage_unet import _segmentation_metrics
from training.vehide_samples import load_sample
from vericlaim.settings import DAMAGE_LABELS
from vericlaim.vision import DamagePredictor


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _save_example(path, photo, truth, prediction, label, classes):
    width = photo.shape[1]
    canvas = Image.new("RGB", (3 * width, photo.shape[0] + 38), "#f6f8fb")
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), label, fill="#182640")
    for index, (heading, mask) in enumerate((("Photo", None), ("Annotation", truth), ("Prediction", prediction))):
        draw.text((index * width + 5, 21), heading, fill="#182640")
        pixels = photo.copy()
        if mask is not None:
            for class_id, kind in enumerate(classes[1:], 1):
                selected = mask == class_id
                color = np.array(tuple(bytes.fromhex(DAMAGE_LABELS[kind][1][1:]))) / 255
                pixels[selected] = 0.48 * pixels[selected] + 0.52 * color
        canvas.paste(Image.fromarray(np.rint(pixels * 255).astype(np.uint8)), (index * width, 38))
    canvas.save(path)


@torch.inference_mode()
def _evaluate(checkpoint, records, reference_size, output, prefix):
    predictor = DamagePredictor(checkpoint)
    classes = predictor.classes
    if list(classes) != ["background", *CLASSES]:
        raise ValueError("Checkpoint class order does not match the reference masks.")
    predictor.probabilities(torch.zeros((1, 3, predictor.size, predictor.size)))
    class_count = len(classes)
    confusion = torch.zeros((class_count, class_count), dtype=torch.int64)
    times = []
    worst = {}
    for photo, labels, reference_pixels, truth in records:
        pixels = reference_pixels if reference_size == predictor.size else load_sample(photo, labels, predictor.size)[0]
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
        started = perf_counter()
        scores, predicted = predictor.probabilities(tensor).max(dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite prediction in final evaluation.")
        predicted = predictor.filter_labels(scores, predicted)
        times.append((perf_counter() - started) * 1000)
        if predictor.size != reference_size:
            predicted = F.interpolate(predicted[:, None].float(), (reference_size, reference_size), mode="nearest")[:, 0].long()
        mask = predicted[0].numpy()
        counts = np.bincount((class_count * truth.astype(np.int64) + mask).ravel(), minlength=class_count ** 2)
        confusion += torch.from_numpy(counts.reshape(class_count, class_count))
        wrong = mask != truth
        errors = {"false_positive": int((wrong & (mask != 0)).sum()),
                  "false_negative": int((wrong & (truth != 0)).sum())}
        for error, count in errors.items():
            if count and (error not in worst or count > worst[error][0]):
                worst[error] = (count, photo.name, reference_pixels, truth, mask)

    metrics = _segmentation_metrics(confusion, classes)
    per_class = {}
    for index, label in enumerate(classes):
        true_positive = confusion[index, index].item()
        actual = confusion[index].sum().item()
        predicted = confusion[:, index].sum().item()
        per_class[label] = {
            "precision": _ratio(true_positive, predicted), "recall": _ratio(true_positive, actual),
            "dice_f1": _ratio(2 * true_positive, actual + predicted), "iou": metrics["class_iou"][label],
            "actual_pixels": actual, "predicted_pixels": predicted,
        }
    dice = [per_class[label]["dice_f1"] for label in classes[1:] if per_class[label]["dice_f1"] is not None]
    examples = {}
    for error, (count, name, image, truth, mask) in worst.items():
        overlay = f"{prefix}-{error}.png"
        _save_example(output / overlay, image, truth, mask, f"{error.replace('_', ' ')} · {count} pixels", classes)
        examples[error] = {"image": name, "pixels": count, "overlay": overlay}
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest, "model_input_px": predictor.size,
        "global_cutoff": predictor.foreground_threshold, "class_cutoffs": predictor.class_score_cutoffs,
        "flip_averaging": predictor.horizontal_flip_tta, "damage_macro_dice_f1": float(np.mean(dice)),
        "per_class": per_class, "error_examples": examples,
        "cpu_inference_ms": {"mean": float(np.mean(times)), "p95": float(np.percentile(times, 95))},
        **metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    if args.size < 16 or args.output.exists():
        parser.error("Use a comparison size of at least 16 pixels and a new output directory.")

    manifest = json.loads((args.split / "holdout.json").read_text(encoding="utf-8"))
    skipped = list(manifest["conversion"]["unreadable_images"])
    records = []
    for item in manifest["final_test"]:
        name = item["image"]
        if name in skipped:
            continue
        photo = args.split / "images/test" / name
        labels = args.split / "labels/test" / photo.with_suffix(".txt").name
        if _hash_image(photo).hex() != item["sha256"] or not labels.is_file():
            raise ValueError(f"Final-test inputs differ from the manifest: {name}.")
        try:
            pixels, target = load_sample(photo, labels, args.size)
        except OSError:
            skipped.append(name)
            continue
        records.append((photo, labels, pixels, target.reshape(args.size, args.size)))
    if not records:
        raise ValueError("No readable final-test photos.")

    args.output.mkdir(parents=True)
    report = {
        "split": "held_out_final", "seed": manifest["seed"], "reference_mask_px": args.size,
        "images_evaluated": len(records), "images_skipped": len(skipped), "skipped": skipped,
        "timing_scope": "Warm CPU forward pass, flip averaging and cutoffs, excluding image I/O and overlay encoding.",
        "models": [_evaluate(path, records, args.size, args.output, f"model-{index}")
                   for index, path in enumerate(args.checkpoints, 1)],
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for model in report["models"]:
        print(f"{model['checkpoint']}: IoU {model['damage_macro_iou']:.2%}, Dice {model['damage_macro_dice_f1']:.2%}")


if __name__ == "__main__":
    main()
