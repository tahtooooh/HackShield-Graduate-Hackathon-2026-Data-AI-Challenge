"""Refine segmentation using a pixel classifier trained on annotated photos."""

from pathlib import Path

import torch
from torch.nn import functional as F


def pixel_features(photos: torch.Tensor, scores: torch.Tensor):
    """Combine the U-Net scores, nearby predictions and the visible colors."""
    near = F.avg_pool2d(scores, 5, stride=1, padding=2, count_include_pad=False)
    area = F.avg_pool2d(scores, 13, stride=1, padding=6, count_include_pad=False)
    local_color = F.avg_pool2d(photos, 5, stride=1, padding=2, count_include_pad=False)
    features = torch.cat((scores, near, area, photos, photos - local_color), dim=1)
    return features.movedim(1, -1).reshape(-1, features.shape[1]).contiguous().numpy()


class PixelRefiner:
    """Load the GPU-trained refinement trees for CPU inference."""

    def __init__(self, path: Path, blend: float):
        import xgboost as xgb

        if not 0 < blend <= 1:
            raise ValueError("The mask-refinement blend must be between zero and one.")
        self.model = xgb.Booster(params={"device": "cpu", "nthread": 3})
        self.model.load_model(path)
        self.model.set_param({"device": "cpu", "nthread": 3})
        self.blend = blend

    def __call__(self, photos: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        batch, classes, height, width = scores.shape
        corrected = torch.from_numpy(self.model.inplace_predict(pixel_features(photos, scores)))
        corrected = corrected.reshape(batch, height, width, classes).movedim(-1, 1)
        return torch.lerp(scores, corrected, self.blend)
