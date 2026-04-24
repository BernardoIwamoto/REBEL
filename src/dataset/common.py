from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DatasetMetadata:
    name: str
    task: str
    target_key: str
    num_input_channels: int
    num_classes: int | None = None
    input_scale_divisor: float = 1.0


class ResizeSample:
    def __init__(self, size: tuple[int, int] = (224, 224)):
        self.size = size

    def __call__(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        image = sample["image"]
        sample["image"] = F.interpolate(
            image.unsqueeze(0),
            size=self.size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        if "mask" in sample:
            mask = sample["mask"].float().unsqueeze(0).unsqueeze(0)
            sample["mask"] = F.interpolate(
                mask,
                size=self.size,
                mode="nearest",
            ).squeeze(0).squeeze(0).long()

        return sample


def dominant_label(mask: torch.Tensor, ignore_values: tuple[int, ...] = (255,)) -> torch.Tensor:
    flat = mask.reshape(-1).long()

    for value in ignore_values:
        flat = flat[flat != value]

    if flat.numel() == 0:
        return torch.tensor(0, dtype=torch.long)

    values, counts = torch.unique(flat, return_counts=True)
    return values[counts.argmax()].long()


def ensure_transform(
    transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None,
) -> Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None:
    return transform
