from torchvision.datasets import EuroSAT
from torchvision import transforms
from torch.utils.data import Dataset
import torch


def get_eurosat_dataset(root: str, train: bool = True):
    """
    Load EuroSAT dataset with basic preprocessing.
    """
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = EuroSAT(
        root=root,
        download=True,
        transform=transform
    )

    return dataset
