"""Read converted VehiDE images and rasterize damage polygons into class masks."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def load_sample(path: Path, labels: Path, size: int, *, fast_jpeg: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return an RGB image in [0, 1] and a flat class mask with background ID 0."""
    with Image.open(path) as original:
        if fast_jpeg and original.format == "JPEG":
            original.draft("RGB", (size * 2, size * 2))
        image = ImageOps.exif_transpose(original).convert("RGB").resize((size, size))
    mask = Image.new("L", (size, size))
    draw = ImageDraw.Draw(mask)
    for line in labels.read_text(encoding="utf-8").splitlines():
        index, *coordinates = line.split()
        points = [float(value) * size for value in coordinates]
        draw.polygon(list(zip(points[::2], points[1::2])), fill=int(index) + 1)
    return np.asarray(image, dtype=np.float32) / 255, np.asarray(mask).ravel()
