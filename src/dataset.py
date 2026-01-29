import json
from torch.utils.data import Subset
from torchvision.datasets import EuroSAT
from torchvision import transforms

def load_eurosat_split(split_path: str, root: str = "data"):
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    dataset = EuroSAT(
        root=root,
        download=False,
        transform=transform
    )

    with open(split_path, "r") as f:
        split = json.load(f)

    train_set = Subset(dataset, split["train_indices"])
    test_set = Subset(dataset, split["test_indices"])

    return train_set, test_set
