"""Package the selected model checkpoints and the fraud model's runtime metadata."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from training.train_damage_unet import FROZEN_ENCODER_PREFIXES, TransferDamageUNet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--damage", type=Path, required=True)
    parser.add_argument("--fraud", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    photo_path = args.output / "damage.pt"
    fraud_path = args.output / "fraud.joblib"
    metadata_path = fraud_path.with_suffix(".json")
    if any(path.exists() for path in (photo_path, fraud_path, metadata_path)):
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
    frozen_keys = {key for key in original if key.startswith(FROZEN_ENCODER_PREFIXES)}
    if any(not torch.equal(original[key], state[key]) for key in frozen_keys):
        parser.error("The early encoder blocks differ from the official TorchVision weights.")

    report = json.loads(args.fraud.with_name("metrics.json").read_text(encoding="utf-8"))
    metadata = {key: report[key] for key in ("model", "features", "threshold", "training_rows")}

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {key: value for key, value in state.items() if key not in frozen_keys},
        "classes": saved["classes"],
        "image_size": saved["image_size"],
        "encoder": saved["encoder"],
        "fine_tuned_encoder": saved["fine_tuned_encoder"],
        "foreground_threshold": saved["foreground_threshold"],
        "frozen_encoder_weights": "IMAGENET1K_V1",
    }, photo_path)
    copyfile(args.fraud, fraud_path)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
