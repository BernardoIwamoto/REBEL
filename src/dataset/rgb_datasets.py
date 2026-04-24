from __future__ import annotations

from typing import Callable

import torch
from torch.utils.data import Dataset, random_split
from torchgeo.datasets import EuroSAT
from torchvision.datasets import CIFAR10, Flowers102, GTSRB
from torchvision.transforms import functional as TF


def _resize_tensor(image: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    return TF.resize(image, image_size, antialias=True)


def _to_tensor(image) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    if tensor.dtype != torch.float32:
        tensor = tensor.float()
    return tensor


class EuroSATRGBDataset(Dataset):
    RGB_INDICES = [3, 2, 1]

    def __init__(
        self,
        root: str = "data",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
    ):
        self.dataset = EuroSAT(root=root, split=split, download=True)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        image = sample["image"][self.RGB_INDICES].float()
        image = _resize_tensor(image, self.image_size)
        return {"image": image, "label": sample["label"].long()}


class CIFAR10Dataset(Dataset):
    def __init__(
        self,
        root: str = "data/cifar10",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.image_size = image_size

        if split == "test":
            self.dataset = CIFAR10(root=root, train=False, download=True)
            self.indices = None
        else:
            base = CIFAR10(root=root, train=True, download=True)
            val_size = int(len(base) * val_ratio)
            train_size = len(base) - val_size
            generator = torch.Generator().manual_seed(seed)
            train_subset, val_subset = random_split(base, [train_size, val_size], generator=generator)
            self.dataset = train_subset if split == "train" else val_subset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[index]
        image = _resize_tensor(_to_tensor(image), self.image_size)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}


class Flowers102Dataset(Dataset):
    def __init__(
        self,
        root: str = "data/flowers102",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
    ):
        self.dataset = Flowers102(root=root, split=split, download=True)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[index]
        image = _resize_tensor(_to_tensor(image), self.image_size)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}


class GTSRBDataset(Dataset):
    def __init__(
        self,
        root: str = "data/gtsrb",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.image_size = image_size

        if split == "test":
            self.dataset = GTSRB(root=root, split="test", download=True)
        else:
            base = GTSRB(root=root, split="train", download=True)
            val_size = int(len(base) * val_ratio)
            train_size = len(base) - val_size
            generator = torch.Generator().manual_seed(seed)
            train_subset, val_subset = random_split(base, [train_size, val_size], generator=generator)
            self.dataset = train_subset if split == "train" else val_subset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, label = self.dataset[index]
        image = _resize_tensor(_to_tensor(image), self.image_size)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}
