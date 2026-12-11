"""PyTorch network definitions shared by damage training and CPU inference."""

import torch
from torch import nn
from torch.nn import functional as F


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
