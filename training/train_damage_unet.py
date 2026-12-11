"""Train or fine-tune a U-Net on VehiDE with PyTorch."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from training.vehide_samples import load_sample

FROZEN_ENCODER_PREFIXES = ("encoder.0.", "encoder.1.")


def frozen_encoder_prefixes(checkpoint: dict) -> tuple[str, ...]:
    """Identify the encoder stages a compact checkpoint can omit."""
    if checkpoint.get("fine_tuned_encoder_stages") == [1, 2]:
        return ("encoder.0.",)
    return FROZEN_ENCODER_PREFIXES


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class DamageUNet(nn.Module):
    """Predict one damage category or background for each image pixel."""

    def __init__(self, class_count: int) -> None:
        super().__init__()
        self.first = _block(3, 12)
        self.second = _block(12, 24)
        self.center = _block(24, 48)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.decoder_second = _block(48 + 24, 24)
        self.decoder_first = _block(24 + 12, 12)
        self.output = nn.Conv2d(12, class_count, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        first = self.first(image)
        second = self.second(self.pool(first))
        center = self.center(self.pool(second))
        decoder = self.decoder_second(torch.cat((self.up(center), second), dim=1))
        decoder = self.decoder_first(torch.cat((self.up(decoder), first), dim=1))
        return self.output(decoder)


class TransferDamageUNet(nn.Module):
    """Fuse pretrained ResNet-18 features at three image scales."""

    def __init__(self, class_count: int, pretrained: bool = False) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.ModuleList([
            nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool, encoder.layer1),
            encoder.layer2,
            encoder.layer3,
        ])
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.deep = nn.Conv2d(256, 64, 1)
        self.middle = _block(64 + 128, 48)
        self.shallow = _block(48 + 64, 32)
        self.output = nn.Conv2d(32, class_count, 1)

    @torch.no_grad()
    def encode_frozen_blocks(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.encoder[0].eval()
        self.encoder[1].eval()
        shallow = self.encoder[0]((image - self.mean) / self.std)
        return shallow, self.encoder[1](shallow)

    def encode(self, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
        shallow, middle = self.encode_frozen_blocks(image)
        return shallow, middle, self.encoder[2](middle)

    def decode(self, shallow: torch.Tensor, middle: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
        def upsample(tensor, reference):
            return F.interpolate(tensor, size=reference.shape[-2:], mode="bilinear", align_corners=False)

        middle_output = self.middle(torch.cat((upsample(self.deep(deep.float()), middle), middle.float()), dim=1))
        shallow_output = self.shallow(torch.cat((upsample(middle_output, shallow), shallow.float()), dim=1))
        return F.interpolate(self.output(shallow_output), scale_factor=4, mode="bilinear", align_corners=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.decode(*self.encode(image))

    def forward_from_frozen_blocks(self, shallow: torch.Tensor, middle: torch.Tensor) -> torch.Tensor:
        deep = self.encoder[2](middle.float())
        return self.decode(shallow, middle, deep)


def _dataset(
    root: Path, split: str, size: int, unreadable: list[str] | None = None,
    *, excluded_names: frozenset[str] = frozenset(), compact_storage: bool = False,
) -> TensorDataset:
    paths = sorted(path for path in (root / "images" / split).iterdir() if path.name not in excluded_names)
    image_dtype = np.uint8 if compact_storage else np.float32
    images = np.empty((len(paths), 3, size, size), dtype=image_dtype)
    masks = np.empty((len(paths), size, size), dtype=np.uint8)
    count = 0
    for path in paths:
        label = root / "labels" / split / path.with_suffix(".txt").name
        if not label.is_file():
            raise FileNotFoundError(label)
        try:
            image, mask = load_sample(path, label, size)
        except OSError:
            if unreadable is None:
                raise
            unreadable.append(path.name)
            continue
        if compact_storage:
            image = np.rint(image * 255).astype(np.uint8)
        images[count] = image.transpose(2, 0, 1)
        masks[count] = mask.reshape(size, size)
        count += 1
    if count == 0:
        raise ValueError(f"No readable {split} images in {root}.")
    return TensorDataset(torch.from_numpy(images[:count]), torch.from_numpy(masks[:count]))


@torch.no_grad()
def _cache_features(model: TransferDamageUNet, dataset: TensorDataset, fine_tune_encoder: bool = False) -> TensorDataset:
    """Cache the frozen layers while leaving the fine-tuned block in the training loop."""
    model.eval()
    encode = model.encode_frozen_blocks if fine_tune_encoder else model.encode
    features = []
    offset = 0
    for images, _ in DataLoader(dataset, batch_size=16):
        inputs = images.float().div_(255) if images.dtype == torch.uint8 else images
        batch = encode(inputs)
        if not features:
            features = [torch.empty((len(dataset), *tensor.shape[1:]), dtype=torch.float16) for tensor in batch]
        for cached, tensor in zip(features, batch, strict=True):
            cached[offset:offset + len(images)].copy_(tensor)
        offset += len(images)
    return TensorDataset(*features, dataset.tensors[-1])


def _forward(model: nn.Module, inputs: list[torch.Tensor]) -> torch.Tensor:
    if len(inputs) == 1:
        return model(inputs[0])
    if len(inputs) == 2:
        return model.forward_from_frozen_blocks(*inputs)
    return model.decode(*inputs)


def _segmentation_metrics(confusion: torch.Tensor, classes: list[str]) -> dict:
    correct = confusion.diagonal()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - correct
    iou = [float(hit / total) if total else None for hit, total in zip(correct, union)]
    return {
        "damage_macro_iou": float(
            np.mean([value for value in iou[1:] if value is not None])
        ),
        "class_iou": dict(zip(classes, iou)),
        "pixel_accuracy": float(correct.sum() / confusion.sum()),
        "pixel_confusion_matrix": confusion.tolist(),
    }


@torch.inference_mode()
def _evaluate_thresholds(
    model: nn.Module, loader: DataLoader, classes: list[str], thresholds: tuple[float, ...],
    *, flip_tta: bool = False,
) -> dict[float, dict]:
    """Score confidence cutoffs on the same set of predicted masks."""
    model.eval()
    count = len(classes)
    confusion = {threshold: torch.zeros((count, count), dtype=torch.int64) for threshold in thresholds}
    for *inputs, targets in loader:
        logits = _forward(model, inputs)
        if flip_tta:
            flipped = _forward(model, [tensor.flip(-1) for tensor in inputs]).flip(-1)
            logits = (logits + flipped) * 0.5
        if not torch.isfinite(logits).all():
            raise ValueError("The checkpoint produced non-finite validation scores.")
        if thresholds == (0.0,):
            scores, predicted = None, logits.argmax(dim=1)
        else:
            scores, predicted = logits.softmax(dim=1).max(dim=1)
        actual = count * targets.long().flatten()
        for threshold in thresholds:
            labels = predicted.masked_fill(scores < threshold, 0) if threshold else predicted
            if labels.shape[-2:] != targets.shape[-2:]:
                labels = F.interpolate(labels[:, None].float(), size=targets.shape[-2:], mode="nearest")[:, 0].long()
            pairs = actual + labels.flatten()
            confusion[threshold] += torch.bincount(pairs, minlength=count**2).reshape(count, count)
    return {threshold: _segmentation_metrics(matrix, classes) for threshold, matrix in confusion.items()}


def _evaluate(model: nn.Module, loader: DataLoader, classes: list[str], threshold: float = 0.0,
              *, flip_tta: bool = False) -> dict:
    return _evaluate_thresholds(model, loader, classes, (threshold,), flip_tta=flip_tta)[threshold]


def _foreground_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = logits.softmax(dim=1)[:, 1:]
    masks = F.one_hot(targets, num_classes=logits.shape[1]).movedim(-1, 1)[:, 1:]
    dimensions = (0, 2, 3)
    totals = masks.sum(dim=dimensions)
    present = totals > 0
    intersection = (probabilities * masks).sum(dim=dimensions)[present]
    union = (probabilities.sum(dim=dimensions) + totals)[present]
    # Give each present damage class equal influence, regardless of pixel count.
    return 1 - ((2 * intersection + 1) / (union + 1)).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, help="Select checkpoints on a fixed external validation folder.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    parser.add_argument("--encoder", choices=("compact", "resnet18"), default="compact")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--init-checkpoint", type=Path, help="Warm-start from a compatible damage checkpoint.")
    parser.add_argument("--fine-tune-encoder", action="store_true", help="Train the final ResNet block with the decoder.")
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or args.imgsz < 16 or args.imgsz % 4:
        parser.error(
            "Use a new output folder, positive epochs and an image size divisible by four."
        )
    if not 0 <= args.dice_weight <= 1:
        parser.error("Dice weight must be between 0 and 1.")
    if args.threads < 1 or (args.encoder == "resnet18" and args.imgsz % 16):
        parser.error("Use positive thread counts and a size divisible by 16 with ResNet-18.")
    if args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("Use a positive batch size and learning rate.")
    if args.fine_tune_encoder and (args.encoder != "resnet18" or args.init_checkpoint is None):
        parser.error("Encoder fine-tuning requires a ResNet-18 checkpoint.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    config = json.loads((args.data / "dataset.yaml").read_text(encoding="utf-8"))
    classes = ["background", *config["names"]]
    started = perf_counter()
    unreadable_train, unreadable_validation = [], []
    compact = args.encoder == "resnet18"
    train = _dataset(args.data, "train", args.imgsz, unreadable_train, compact_storage=compact)
    validation_root = args.validation_data or args.data
    validation = _dataset(validation_root, "val", args.imgsz, unreadable_validation, compact_storage=compact)
    print(f"Loaded {len(train)} training and {len(validation)} checkpoint-selection images.", flush=True)
    if args.encoder == "resnet18":
        model_name = "Fine-tuned ResNet-18 U-Net" if args.fine_tune_encoder else "ResNet-18 U-Net"
        model = TransferDamageUNet(len(classes), pretrained=args.init_checkpoint is None)
    else:
        model_name = "Compact U-Net"
        model = DamageUNet(len(classes))
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["classes"] != classes or checkpoint.get("encoder", "compact") != args.encoder:
            parser.error("The checkpoint architecture and class order must match this training run.")
        model.load_state_dict(checkpoint["state_dict"])
    encoder_parameters = []
    if args.fine_tune_encoder:
        model.encoder[2].requires_grad_(True)
        encoder_parameters = list(model.encoder[2].parameters())
    if args.encoder == "resnet18":
        print("Caching frozen ResNet-18 encoder features.", flush=True)
        train = _cache_features(model, train, args.fine_tune_encoder)
        validation = _cache_features(model, validation, args.fine_tune_encoder)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)

    counts = sum(torch.bincount(masks.long().flatten(), minlength=len(classes)) for masks in train.tensors[-1].split(64))
    # Estimate class weights from training masks only. Background otherwise dominates.
    loss_function = nn.CrossEntropyLoss(weight=counts.clamp_min(1).float().rsqrt())
    encoder_ids = {id(weight) for weight in encoder_parameters}
    groups = [{"params": [weight for weight in model.parameters() if weight.requires_grad and id(weight) not in encoder_ids]}]
    if encoder_parameters:
        groups.append({"params": encoder_parameters, "lr": args.learning_rate / 5})
    optimizer = torch.optim.AdamW(groups, lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.fine_tune_encoder else None
    args.output.mkdir(parents=True)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for *inputs, masks in train_loader:
            optimizer.zero_grad()
            if args.encoder == "resnet18" and torch.rand(()).item() < 0.5:
                inputs = [feature.flip(-1) for feature in inputs]
                masks = masks.flip(-1)
            targets = masks.long()
            logits = _forward(model, inputs)
            loss = loss_function(logits, targets)
            if args.dice_weight and targets.any():
                loss = loss + args.dice_weight * _foreground_dice_loss(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        metrics = _evaluate(model, val_loader, classes)
        score = metrics["damage_macro_iou"]
        history.append(
            {
                "epoch": epoch,
                "loss": running_loss / len(train_loader),
                "damage_macro_iou": score,
            }
        )
        if best is None or score > best["damage_macro_iou"]:
            best = {"epoch": epoch, **metrics}
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": args.imgsz,
                    "encoder": args.encoder,
                    "fine_tuned_encoder": args.fine_tune_encoder,
                },
                args.output / "best.pt",
            )
        print(
            f"Epoch {epoch}/{args.epochs}: validation damage macro IoU={score:.4f}",
            flush=True,
        )
        if scheduler is not None:
            scheduler.step()

    report = {
        "model": model_name,
        "scope": "VehiDE semantic segmentation; validation was used to select the checkpoint",
        "torch": torch.__version__,
        "device": "cpu",
        "training_seconds": round(perf_counter() - started, 2),
        "image_size": args.imgsz,
        "foreground_dice_weight": args.dice_weight,
        "initialized_from": str(args.init_checkpoint) if args.init_checkpoint else None,
        "trained_last_encoder_block": args.fine_tune_encoder,
        "validation_folder": str(validation_root),
        "validation_images": len(validation),
        "training_images": len(train),
        "unreadable_training_images": unreadable_train,
        "unreadable_validation_images": unreadable_validation,
        "preparation": json.loads(
            (args.data / "preparation.json").read_text(encoding="utf-8")
        ),
        "best_validation": best,
        "epochs": history,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
