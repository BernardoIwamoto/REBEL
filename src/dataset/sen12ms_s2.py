from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, Subset
from torchgeo.datasets import SEN12MS

from src.dataset.common import ResizeSample, dominant_label


S2_BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)


class SEN12MSS2Dataset(Dataset):
    def __init__(
        self,
        root: str = "data/sen12ms",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
        val_ratio: float = 0.2,
        seed: int = 42,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split deve ser train, val ou test.")

        self.transform = ResizeSample(image_size)

        if split == "test":
            base_dataset = SEN12MS(root=root, split="test", bands=S2_BANDS, transforms=None)
            self.dataset: Dataset = base_dataset
        else:
            base_dataset = SEN12MS(root=root, split="train", bands=S2_BANDS, transforms=None)
            val_size = int(len(base_dataset) * val_ratio)
            train_size = len(base_dataset) - val_size

            generator = torch.Generator().manual_seed(seed)
            train_subset, val_subset = torch.utils.data.random_split(
                base_dataset,
                [train_size, val_size],
                generator=generator,
            )
            self.dataset = train_subset if split == "train" else val_subset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        sample = self.transform(sample)
        sample["label"] = dominant_label(sample["mask"])
        return sample
