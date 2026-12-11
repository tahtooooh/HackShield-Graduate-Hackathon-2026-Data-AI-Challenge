"""Fine-tune YOLO26n-seg and save metrics for the selected validation split."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--weights", default="runs/pretrained/yolo26n-seg.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "Choose a new output directory so previous checkpoints are preserved."
        )

    import torch
    from ultralytics import YOLO

    if args.device != "cpu" and not torch.cuda.is_available():
        parser.error("The installed PyTorch does not have access to a CUDA GPU.")
    torch.set_num_threads(args.threads)
    weights = Path(args.weights).resolve()
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    start = perf_counter()
    results = model.train(
        data=str(args.data.resolve()),
        project=str(args.output.resolve().parent),
        name=args.output.name,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        seed=42,
        plots=False,
        pretrained=True,
        # Scheduled warmup is long relative to a short training experiment.
        warmup_epochs=min(1.0, args.epochs / 4),
    )
    save_dir = Path(model.trainer.save_dir)
    elapsed = perf_counter() - start
    report = {
        "model": "YOLO26n-seg",
        "ultralytics": version("ultralytics"),
        "torch": torch.__version__,
        "device": args.device,
        "epochs_requested": args.epochs,
        "image_size": args.imgsz,
        "training_seconds": round(elapsed, 2),
        "preparation": json.loads(
            args.data.with_name("preparation.json").read_text(encoding="utf-8")
        ),
        "validation_metrics": {
            key: float(value) for key, value in results.results_dict.items()
        },
        "best_checkpoint": "weights/best.pt",
    }
    with (save_dir / "results.csv").open(encoding="utf-8", newline="") as result_file:
        report["epochs_completed"] = sum(1 for _ in csv.DictReader(result_file))
    (save_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
