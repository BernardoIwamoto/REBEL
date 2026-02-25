from torchgeo.datasets import EuroSAT
from torch.utils.data import random_split


def load_eurosat_ms(root: str = "data", val_ratio: float = 0.2):

    dataset = EuroSAT(
        root=root,
        download=True,
        split="train",
    )

    total_size = len(dataset)
    val_size = int(total_size * val_ratio)
    train_size = total_size - val_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    return train_set, val_set