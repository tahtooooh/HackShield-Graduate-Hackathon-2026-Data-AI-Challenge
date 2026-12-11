"""Freeze a VehiDE final test split outside the older experiment windows."""

import argparse
import json
from pathlib import Path
import random

from training.prepare_vehide import _hash_image, _read_split, _write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/vehide"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-count", type=int, default=256)
    args = parser.parse_args()
    if args.output.exists() or args.test_count < 1:
        parser.error("Choose a new output directory and a positive test count.")

    train = _read_split(args.source, "train")
    validation = _read_split(args.source, "val")
    training_hashes = {path.name: _hash_image(path) for path, _ in train}
    validation_hashes = {path.name: _hash_image(path) for path, _ in validation}
    seen = set(training_hashes.values())
    distinct_from_training = [item for item in validation if validation_hashes[item[0].name] not in seen]

    # Replay the original shuffle before reserving all images used by prior runs.
    seed = 42
    rng = random.Random(seed)
    rng.shuffle(train)
    rng.shuffle(distinct_from_training)
    earlier, remaining = distinct_from_training[:704], distinct_from_training[704:]
    if len(earlier) != 704:
        raise ValueError("The dataset does not contain the expected earlier validation window.")
    reserved_hashes = {validation_hashes[path.name] for path, _ in earlier}
    seen.update(reserved_hashes)

    selected = []
    for path, regions in remaining:
        digest = validation_hashes[path.name]
        if path.name not in training_hashes and digest not in seen:
            selected.append((path, regions))
            seen.add(digest)
        if len(selected) == args.test_count:
            break
    if len(selected) != args.test_count:
        raise ValueError("Too few previously unused, distinct validation photos.")

    summary = _write_split(args.output, "test", selected, skip_unreadable=True)
    manifest = {
        "seed": seed,
        "training_count": len(training_hashes),
        "training_validation_byte_duplicates_excluded": len(validation) - len(distinct_from_training),
        "calibration_window": [path.name for path, _ in earlier[:256]],
        "reserved_previous_evaluation_window": [path.name for path, _ in earlier],
        "final_test": [{"image": path.name, "sha256": validation_hashes[path.name].hex()} for path, _ in selected],
        "conversion": summary,
    }
    (args.output / "holdout.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {len(selected)} final-test photos outside the 704-photo prior window.")


if __name__ == "__main__":
    main()
