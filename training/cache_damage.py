"""Resize VehiDE images and masks into a compact disk-backed training cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from training.vehide_samples import load_sample


def _cache_split(source: Path, split: str, destination: Path, size: int, workers: int) -> dict:
    entries = sorted((source / "images" / split).iterdir())
    images = np.lib.format.open_memmap(destination / f"{split}-images.npy", mode="w+",
                                       dtype=np.uint8, shape=(len(entries), 3, size, size))
    masks = np.lib.format.open_memmap(destination / f"{split}-masks.npy", mode="w+",
                                      dtype=np.uint8, shape=(len(entries), size, size))
    skipped = []
    class_pixels = np.zeros(8, dtype=np.int64)
    count = 0

    def load(path: Path):
        label = source / "labels" / split / path.with_suffix(".txt").name
        if not label.is_file():
            raise FileNotFoundError(label)
        try:
            return load_sample(path, label, size, fast_jpeg=(split == "train"))
        except OSError:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(entries), 64):
            batch = entries[offset:offset + 64]
            for path, example in zip(batch, pool.map(load, batch), strict=True):
                if example is None:
                    skipped.append(path.name)
                    continue
                image, mask = example
                images[count] = np.rint(image.transpose(2, 0, 1) * 255).astype(np.uint8)
                masks[count] = mask.reshape(size, size)
                class_pixels += np.bincount(mask, minlength=len(class_pixels))
                count += 1
            if offset % 1024 == 0:
                print(f"{split}: processed {offset + len(batch)}/{len(entries)} photos", flush=True)
    images.flush()
    masks.flush()
    if count == 0:
        raise ValueError(f"No readable photos in {source / 'images' / split}.")
    return {"source": str(source), "images": count, "skipped": skipped, "class_pixels": class_pixels.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--validation-data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.size < 32 or args.size % 16 or args.workers < 1:
        parser.error("Use a new cache directory, at least one worker, and a size divisible by 16.")
    config = json.loads((args.train_data / "dataset.yaml").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    report = {"size": args.size, "classes": ["background", *config["names"]]}
    for source, split in ((args.train_data, "train"), (args.validation_data, "val")):
        report[split] = _cache_split(source, split, args.output, args.size, args.workers)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Cached {report['train']['images']} train and {report['val']['images']} validation photos.", flush=True)


if __name__ == "__main__":
    main()
