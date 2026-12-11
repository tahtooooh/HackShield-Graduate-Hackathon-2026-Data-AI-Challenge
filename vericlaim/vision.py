"""Run the local VehiDE U-Net checkpoint on one vehicle photo."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from vericlaim.damage_network import DamageUNet, TransferDamageUNet, frozen_encoder_prefixes
from vericlaim.settings import DAMAGE_LABELS


class DamagePredictor:
    """Load a trained model once and summarize its per-pixel predictions."""

    def __init__(self, checkpoint: Path) -> None:
        torch.set_num_threads(3)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.classes = saved["classes"]
        self.size = saved["image_size"]
        self.foreground_threshold = float(saved.get("foreground_threshold", 0.0))
        self.horizontal_flip_tta = bool(saved.get("horizontal_flip_tta", False))
        cutoffs = saved.get("class_score_cutoffs")
        self.class_score_cutoffs = tuple(float(value) for value in cutoffs) if cutoffs is not None else None
        if not 0 <= self.foreground_threshold < 1:
            raise ValueError("The checkpoint has an invalid foreground threshold.")
        if self.class_score_cutoffs is not None and (
            len(self.class_score_cutoffs) != len(self.classes)
            or any(not 0 <= value < 1 for value in self.class_score_cutoffs)
        ):
            raise ValueError("The checkpoint has an invalid set of per-class cutoffs.")
        if (
            len(self.classes) != len(DAMAGE_LABELS) + 1
            or self.classes[0] != "background"
            or set(self.classes[1:]) != DAMAGE_LABELS.keys()
        ):
            raise ValueError("The checkpoint does not use the expected VehiDE damage classes.")
        if self.size < 16 or self.size % 4:
            raise ValueError("The checkpoint does not specify a supported input size.")
        encoder = saved.get("encoder", "compact")
        frozen_weights = saved.get("frozen_encoder_weights")
        if frozen_weights is not None and (encoder != "resnet18" or frozen_weights != "IMAGENET1K_V1"):
            raise ValueError("The checkpoint specifies an unsupported set of frozen encoder weights.")
        if encoder == "resnet18":
            self.model = TransferDamageUNet(len(self.classes), pretrained=frozen_weights is not None)
            self.name = ("VehiDE fine-tuned ResNet-18 U-Net" if saved.get("fine_tuned_encoder")
                         else "VehiDE ResNet-18 U-Net")
        elif encoder == "compact":
            self.model = DamageUNet(len(self.classes))
            self.name = "VehiDE Compact U-Net"
        else:
            raise ValueError(f"Unsupported checkpoint encoder: {encoder}.")
        if frozen_weights is None:
            self.model.load_state_dict(saved["state_dict"])
        else:
            # Rebuild the unchanged blocks from the named TorchVision artifact.
            prefixes = frozen_encoder_prefixes(saved)
            frozen_keys = {name for name in self.model.state_dict() if name.startswith(prefixes)}
            trained_keys = self.model.state_dict().keys() - frozen_keys
            if saved["state_dict"].keys() != trained_keys:
                raise ValueError("The checkpoint must include exactly the trained model layers.")
            self.model.load_state_dict(saved["state_dict"], strict=False)
        self.model.eval()
        self.refiner = None
        refinement = saved.get("pixel_refiner")
        if refinement:
            from vericlaim.pixel_refiner import PixelRefiner

            self.refiner = PixelRefiner(checkpoint.with_name(refinement["file"]), refinement["blend"])
            self.name += " with GPU-trained mask refinement"

    def probabilities(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.model(images)
        if self.horizontal_flip_tta:
            logits = (logits + self.model(images.flip(-1)).flip(-1)) * 0.5
        scores = logits.softmax(dim=1)
        return self.refiner(images, scores) if self.refiner is not None else scores

    def filter_labels(self, scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.class_score_cutoffs is not None:
            cutoffs = scores.new_tensor(self.class_score_cutoffs)
            return labels.masked_fill(scores < cutoffs[labels], 0)
        return labels.masked_fill(scores < self.foreground_threshold, 0) if self.foreground_threshold else labels

    @torch.inference_mode()
    def __call__(self, path: Path) -> dict:
        try:
            with Image.open(path, formats=("JPEG", "PNG")) as original:
                if original.width * original.height > 30_000_000:
                    raise ValueError("The damage photo must be at most 30 megapixels.")
                if min(original.size) < 64:
                    raise ValueError("The damage photo is too small. Use at least 64 pixels on each side.")
                photo = ImageOps.exif_transpose(original).convert("RGB")
                photo = photo.resize((self.size, self.size))
                if all(low == high for low, high in photo.getextrema()):
                    raise ValueError("The damage photo is a uniform color and cannot be assessed.")
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError("The damage photo must be a readable JPEG or PNG.") from error

        # Match the RGB scaling, orientation, and resize used during training.
        pixels = np.asarray(photo, dtype=np.float32) / 255
        inputs = torch.from_numpy(pixels.transpose(2, 0, 1)).unsqueeze(0)
        scores, labels = self.probabilities(inputs).max(dim=1)
        if not torch.isfinite(scores).all():
            raise ValueError("The damage model returned invalid pixel scores.")
        labels = self.filter_labels(scores, labels)
        mask = labels[0].numpy()
        pixel_scores = scores[0].numpy()
        overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
        findings = []
        for index, damage_class in enumerate(self.classes[1:], start=1):
            selection = mask == index
            if not selection.any():
                continue
            label, color = DAMAGE_LABELS[damage_class]
            findings.append(
                {
                    "class_id": damage_class,
                    "label": label,
                    "color": color,
                    "pixel_fraction": float(selection.mean()),
                    "mean_pixel_score": float(pixel_scores[selection].mean()),
                }
            )
            overlay[selection] = (*bytes.fromhex(color[1:]), 150)

        png = BytesIO()
        Image.fromarray(overlay).save(png, format="PNG")
        return {
            "model": self.name,
            "image_size": self.size,
            "findings": sorted(findings, key=lambda item: -item["pixel_fraction"]),
            "mask_png": b64encode(png.getvalue()).decode("ascii"),
            "mean_pixel_score": float(scores.mean()),
            "foreground_threshold": self.foreground_threshold,
            "horizontal_flip_tta": self.horizontal_flip_tta,
            "class_score_cutoffs": dict(zip(self.classes, self.class_score_cutoffs)) if self.class_score_cutoffs else None,
        }
