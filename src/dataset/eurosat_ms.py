from torchgeo.datasets import EuroSAT
from torch.utils.data import random_split
import torchvision.transforms as T

import torch.nn.functional as F

class ResizeSample:
    def __init__(self, size=(224, 224)):
        self.size = size

    def __call__(self, sample):
        image = sample["image"]  # (C, H, W)

        image = F.interpolate(
            image.unsqueeze(0),
            size=self.size,
            mode="bilinear",
            align_corners=False
        ).squeeze(0)

        sample["image"] = image
        return sample

def load_eurosat_ms(root: str = "data", val_ratio: float = 0.2):

    transform = ResizeSample((224, 224))

    dataset = EuroSAT(
        root=root,
        download=True,
        split="train",
        transforms=transform,

    )

    total_size = len(dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    return train_set, val_set