from torch.utils.data import random_split
from torchgeo.datasets import EuroSAT

from src.dataset.common import ResizeSample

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
