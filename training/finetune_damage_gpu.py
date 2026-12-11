"""Fine-tune the damage decoder and last two ResNet stages on a small NVIDIA GPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from training.train_damage_unet import TransferDamageUNet, _segmentation_metrics


class CachedPhotos(Dataset):
    """Read just the requested photos from a disk-backed cache."""

    def __init__(self, root: Path, split: str, count: int):
        self.images = np.load(root / f"{split}-images.npy", mmap_mode="r")
        self.masks = np.load(root / f"{split}-masks.npy", mmap_mode="r")
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return torch.from_numpy(self.images[index].copy()), torch.from_numpy(self.masks[index].copy())


def _augment(images: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same spatial transform to the photo and its annotation."""
    count = images.shape[0]
    device = images.device
    spatial = torch.rand(count, 4, device=device)
    angle = (spatial[:, 0] - 0.5) * 0.24
    scale = 0.87 + 0.26 * spatial[:, 1]
    zoom_cos, zoom_sin = scale * angle.cos(), scale * angle.sin()
    direction = (torch.rand(count, device=device) > 0.5).to(images.dtype) * 2 - 1
    transform = torch.stack((
        zoom_cos * direction, -zoom_sin, (spatial[:, 2] - 0.5) * 0.14,
        zoom_sin * direction, zoom_cos, (spatial[:, 3] - 0.5) * 0.14,
    ), dim=1).view(count, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, mode="bilinear", align_corners=False)
    masks = F.grid_sample(masks[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0].long()
    brightness = 0.85 + 0.3 * torch.rand(count, 1, 1, 1, device=device)
    contrast = 0.85 + 0.3 * torch.rand(count, 1, 1, 1, device=device)
    return ((images - 0.5) * contrast + 0.5).mul(brightness).clamp_(0, 1), masks


def _forward_training(model: TransferDamageUNet, photos: torch.Tensor, stages: int) -> torch.Tensor:
    if stages == 1:
        return model(photos)
    # The unchanged first encoder stage can skip gradient computation.
    with torch.no_grad():
        first = model.encoder[0]((photos - model.mean) / model.std)
    middle = model.encoder[1](first)
    return model.decode(first, middle, model.encoder[2](middle))


def _dice(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    labels = F.one_hot(masks, num_classes=logits.shape[1]).movedim(-1, 1)[:, 1:].float()
    scores = logits.float().softmax(dim=1)[:, 1:]
    dimensions = (0, 2, 3)
    actual_areas = labels.sum(dimensions)
    present = (actual_areas > 0).float()
    overlap = (scores * labels).sum(dimensions)
    loss = 1 - (2 * overlap + 1) / (scores.sum(dimensions) + actual_areas + 1)
    return (present * loss).sum() / present.sum().clamp_min(1)


@torch.inference_mode()
def _validate(model: TransferDamageUNet, loader: DataLoader, classes: list[str], device: str) -> dict:
    model.eval()
    count = len(classes)
    confusion = torch.zeros((count, count), dtype=torch.int64, device=device)
    for photos, targets in loader:
        photos = photos.to(device, non_blocking=True).float().div_(255)
        targets = targets.to(device, non_blocking=True).long()
        logits = model(photos)
        if not torch.isfinite(logits).all():
            raise ValueError("The model produced non-finite validation scores.")
        predicted = logits.argmax(dim=1)
        pairs = count * targets.flatten() + predicted.flatten()
        confusion += torch.bincount(pairs, minlength=count**2).reshape(count, count)
    return _segmentation_metrics(confusion.cpu(), classes)


def _save(path: Path, checkpoint: dict) -> None:
    pending = path.with_suffix(".tmp")
    torch.save(checkpoint, pending)
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=0, help="Stop after this many validation epochs without improvement. Zero disables it.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.00045)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--encoder-stages", choices=(1, 2), type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-train-photos", type=int, help="Train on a deterministic subset for a warm-up run.")
    parser.add_argument("--max-batches", type=int, help="Limit batches for a memory smoke test.")
    args = parser.parse_args()
    if args.output.exists() != args.resume:
        parser.error("Choose a new output directory or resume an existing run.")
    if min(args.epochs, args.batch_size, args.accumulate, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("Training sizes and learning rate must be positive.")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("The smoke-test batch count must be positive.")
    if args.max_train_photos is not None and args.max_train_photos < 1:
        parser.error("The warm-up photo count must be positive.")
    if args.patience < 0:
        parser.error("Patience cannot be negative.")
    using_cuda = args.device == "cuda"
    mixed_precision = args.precision == "fp16"
    if using_cuda and not torch.cuda.is_available():
        parser.error("Start this trainer with a CUDA-enabled PyTorch environment.")
    if mixed_precision and not using_cuda:
        parser.error("Use CUDA for the FP16 training option.")

    manifest = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    classes, size = manifest["classes"], manifest["size"]
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    if initial.get("encoder") != "resnet18" or initial["classes"] != classes:
        parser.error("The initial checkpoint must match the cache class order and ResNet-18 architecture.")
    model = TransferDamageUNet(len(classes))
    model.load_state_dict(initial["state_dict"])
    tuned_stages = set(initial.get("fine_tuned_encoder_stages", ()))
    tuned_stages.update(range(3 - args.encoder_stages, 3))
    model.encoder[-args.encoder_stages:].requires_grad_(True)
    model = model.to(args.device, memory_format=torch.channels_last)
    del initial

    encoder_ids = {id(weight) for weight in model.encoder.parameters()}
    decoder = [weight for weight in model.parameters() if id(weight) not in encoder_ids]
    parameter_groups = [
        {"params": decoder},
        {"params": model.encoder[2].parameters(), "lr": args.learning_rate / 4},
    ]
    if args.encoder_stages == 2:
        parameter_groups.append({"params": model.encoder[1].parameters(), "lr": args.learning_rate / 8})
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.learning_rate, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(args.device, enabled=mixed_precision)
    weights = torch.tensor(manifest["train"]["class_pixels"], dtype=torch.float32, device=args.device).clamp_min(1).pow(-0.35)
    loss_function = nn.CrossEntropyLoss(weight=weights)

    train = CachedPhotos(args.cache, "train", manifest["train"]["images"])
    if args.max_train_photos is not None and args.max_train_photos < len(train):
        indices = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))[:args.max_train_photos]
        train = Subset(train, indices.tolist())
    validation = CachedPhotos(args.cache, "val", manifest["val"]["images"])
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=using_cuda)
    val_loader = DataLoader(validation, batch_size=args.batch_size, pin_memory=using_cuda)
    batches = min(len(train_loader), args.max_batches or len(train_loader))
    start_epoch, best, history = 1, None, []
    if args.resume:
        checkpoint = torch.load(args.output / "last.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("seed", 42) != args.seed:
            parser.error("Resume with the seed used for the original training run.")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        torch.set_rng_state(checkpoint["random_state"])
        if using_cuda and checkpoint["cuda_random_state"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_random_state"])
        start_epoch, best, history = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["history"]
        del checkpoint
    args.output.mkdir(parents=True, exist_ok=True)
    if start_epoch > args.epochs:
        parser.error("This run already reached the requested number of epochs.")

    compute = torch.cuda.get_device_name(0) if using_cuda else "CPU"
    precision = "FP16 AMP" if mixed_precision else "FP32"
    print(f"{compute}: {len(train)} training photos at {size}px, {batches} batches per epoch, {precision}.", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = perf_counter()
        model.train()
        model.encoder[0].eval()
        if args.encoder_stages == 1:
            model.encoder[1].eval()
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=args.device)
        for batch, (photos, masks) in enumerate(train_loader, start=1):
            photos = photos.to(args.device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            masks = masks.to(args.device, non_blocking=True)
            photos, masks = _augment(photos, masks)
            with torch.amp.autocast(args.device, enabled=mixed_precision):
                logits = _forward_training(model, photos, args.encoder_stages)
                loss = loss_function(logits, masks) + _dice(logits, masks)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss in epoch {epoch}, batch {batch}, using {precision}.")
            group_size = min(args.accumulate, batches - ((batch - 1) // args.accumulate) * args.accumulate)
            scaler.scale(loss / group_size).backward()
            if batch % args.accumulate == 0 or batch == batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += loss.detach()
            if batch == 1 or batch % 100 == 0:
                elapsed = perf_counter() - started
                memory = f", peak GPU allocation {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if using_cuda else ""
                print(f"Epoch {epoch}: {batch}/{batches} batches, {elapsed:.0f}s{memory}.", flush=True)
            if batch == batches:
                break

        metrics = _validate(model, val_loader, classes, args.device)
        entry = {
            "epoch": epoch,
            "mean_loss": total_loss.item() / batches,
            "train_and_validation_seconds": round(perf_counter() - started, 1),
            **metrics,
        }
        history.append(entry)
        weights = {
            "state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
            "classes": classes, "image_size": size, "encoder": "resnet18", "fine_tuned_encoder": True,
            "fine_tuned_encoder_stages": sorted(tuned_stages),
            "seed": args.seed,
        }
        current = metrics["damage_macro_iou"]
        if best is None or current > best["damage_macro_iou"]:
            best = entry
            _save(args.output / "best.pt", weights)
        scheduler.step()
        _save(args.output / "last.pt", {
            **weights, "epoch": epoch, "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict(),
            "random_state": torch.get_rng_state(),
            "cuda_random_state": torch.cuda.get_rng_state() if using_cuda else None,
            "best": best, "history": history,
        })
        report = {
            "model": f"ResNet-18 U-Net, decoder and last {args.encoder_stages} encoder stages fine-tuned",
            "device": compute, "precision": precision, "size": size, "training_images": len(train),
            "seed": args.seed, "patience": args.patience,
            "validation_images": len(validation), "batches_per_epoch": batches,
            "peak_allocated_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20) if using_cuda else None,
            "validation_best": best, "epochs": history,
        }
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        curve = ["epoch,training_loss,calibration_damage_macro_iou"]
        curve.extend(f"{item['epoch']},{item['mean_loss']},{item['damage_macro_iou']}" for item in history)
        (args.output / "curve.csv").write_text("\n".join(curve) + "\n", encoding="utf-8")
        print(f"Epoch {epoch}/{args.epochs}: validation damage macro IoU {current:.2%}, "
              f"epoch time {perf_counter() - started:.0f}s.", flush=True)
        if args.patience and epoch - best["epoch"] >= args.patience:
            print(f"Early stop after {args.patience} epochs without improvement.", flush=True)
            break


if __name__ == "__main__":
    main()
