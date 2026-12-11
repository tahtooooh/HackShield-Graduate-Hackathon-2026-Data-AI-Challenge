"""Train a compact U-Net on VehiDE with plain PyTorch."""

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


def _dataset(root: Path, split: str, size: int) -> TensorDataset:
    paths = sorted((root / "images" / split).iterdir())
    images = np.empty((len(paths), 3, size, size), dtype=np.float32)
    masks = np.empty((len(paths), size, size), dtype=np.uint8)
    for index, path in enumerate(paths):
        label = root / "labels" / split / path.with_suffix(".txt").name
        image, mask = load_sample(path, label, size)
        images[index] = image.transpose(2, 0, 1)
        masks[index] = mask.reshape(size, size)
    return TensorDataset(torch.from_numpy(images), torch.from_numpy(masks))


@torch.inference_mode()
def _evaluate(model: DamageUNet, loader: DataLoader, classes: list[str]) -> dict:
    model.eval()
    count = len(classes)
    confusion = torch.zeros((count, count), dtype=torch.int64)
    for images, targets in loader:
        predicted = model(images).argmax(dim=1)
        pairs = count * targets.to(torch.int64).flatten() + predicted.flatten()
        confusion += torch.bincount(pairs, minlength=count**2).reshape(count, count)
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or args.imgsz < 16 or args.imgsz % 4:
        parser.error(
            "Use a new output folder, positive epochs and an image size divisible by four."
        )
    if not 0 <= args.dice_weight <= 1:
        parser.error("Dice weight must be between 0 and 1.")
    torch.set_num_threads(3)
    torch.manual_seed(42)
    config = json.loads((args.data / "dataset.yaml").read_text(encoding="utf-8"))
    classes = ["background", *config["names"]]
    started = perf_counter()
    train = _dataset(args.data, "train", args.imgsz)
    validation = _dataset(args.data, "val", args.imgsz)
    train_loader = DataLoader(train, batch_size=8, shuffle=True)
    val_loader = DataLoader(validation, batch_size=8)

    model = DamageUNet(len(classes))
    counts = torch.bincount(
        train.tensors[1].to(torch.int64).flatten(), minlength=len(classes)
    )
    # Estimate class weights from training masks only. Background otherwise dominates.
    loss_function = nn.CrossEntropyLoss(weight=counts.clamp_min(1).float().rsqrt())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    args.output.mkdir(parents=True)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            optimizer.zero_grad()
            targets = masks.long()
            logits = model(images)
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
                },
                args.output / "best.pt",
            )
        print(
            f"Epoch {epoch}/{args.epochs}: validation damage macro IoU={score:.4f}",
            flush=True,
        )

    report = {
        "model": "Compact U-Net",
        "scope": "VehiDE pilot semantic segmentation; validation was used to select the checkpoint",
        "torch": torch.__version__,
        "device": "cpu",
        "training_seconds": round(perf_counter() - started, 2),
        "image_size": args.imgsz,
        "foreground_dice_weight": args.dice_weight,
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
