import json
from torch.utils.data import Subset
from torchvision.datasets import EuroSAT
from torchvision import transforms

def load_eurosat_split(split_path: str, root: str = "data"):

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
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
