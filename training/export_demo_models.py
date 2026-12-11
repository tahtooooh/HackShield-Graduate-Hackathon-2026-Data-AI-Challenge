"""Package the selected model checkpoints and the fraud model's runtime metadata."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from training.train_damage_unet import TransferDamageUNet, frozen_encoder_prefixes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--damage", type=Path, required=True)
    parser.add_argument("--fraud", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    photo_path = args.output / "damage.pt"
    fraud_path = args.output / "fraud.joblib"
    metadata_path = fraud_path.with_suffix(".json")
    refiner_path = args.output / "refiner.ubj"
    if any(path.exists() for path in (photo_path, fraud_path, metadata_path, refiner_path)):
        parser.error("Choose an output folder without existing demo model files.")
    if args.fraud.suffix.lower() != ".joblib":
        parser.error("Choose a saved scikit-learn fraud checkpoint.")

    saved = torch.load(args.damage, map_location="cpu", weights_only=True)
    if saved.get("encoder") != "resnet18":
        parser.error("The demo damage checkpoint must use the ResNet-18 encoder.")
    state = saved["state_dict"]
    original = TransferDamageUNet(len(saved["classes"]), pretrained=True).state_dict()
    if state.keys() != original.keys():
        parser.error("Choose the full training checkpoint for the damage model.")
    prefixes = frozen_encoder_prefixes(saved)
    frozen_keys = {key for key in original if key.startswith(prefixes)}
    if any(not torch.equal(original[key], state[key]) for key in frozen_keys):
        parser.error("The early encoder blocks differ from the official TorchVision weights.")

    report = json.loads(args.fraud.with_name("metrics.json").read_text(encoding="utf-8"))
    metadata = {key: report[key] for key in ("model", "features", "threshold", "training_rows")}

    runtime_keys = (
        "classes", "image_size", "encoder", "fine_tuned_encoder", "fine_tuned_encoder_stages",
        "foreground_threshold", "horizontal_flip_tta", "class_score_cutoffs",
    )
    compact = {key: saved[key] for key in runtime_keys if key in saved}
    compact["state_dict"] = {key: value for key, value in state.items() if key not in frozen_keys}
    compact["frozen_encoder_weights"] = "IMAGENET1K_V1"
    refinement = saved.get("pixel_refiner")
    refiner_source = args.damage.with_name(refinement["file"]) if refinement else None
    if refiner_source is not None and not refiner_source.is_file():
        parser.error("The damage checkpoint's refinement model is missing.")

    args.output.mkdir(parents=True, exist_ok=True)
    if refiner_source is not None:
        copyfile(refiner_source, refiner_path)
        compact["pixel_refiner"] = {**refinement, "file": refiner_path.name}
    torch.save(compact, photo_path)
    copyfile(args.fraud, fraud_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
