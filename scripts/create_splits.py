import torch
import random
from collections import defaultdict
from torchvision.datasets import EuroSAT
from torchvision import transforms
from pathlib import Path
import json


SEED = 42
TRAIN_SAMPLES_PER_CLASS = 10


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    dataset = EuroSAT(
        root="data",
        download=True,
        transform=transforms.ToTensor()
    )

    class_to_indices = defaultdict(list)

    for idx, (_, label) in enumerate(dataset):
        class_to_indices[label].append(idx)

    train_indices = []
    test_indices = []

    for label, indices in class_to_indices.items():
        random.shuffle(indices)

        train_indices.extend(indices[:TRAIN_SAMPLES_PER_CLASS])
        test_indices.extend(indices[TRAIN_SAMPLES_PER_CLASS:])

    split = {
        "seed": SEED,
        "train_samples_per_class": TRAIN_SAMPLES_PER_CLASS,
        "train_indices": train_indices,
        "test_indices": test_indices,
    }

    Path("configs").mkdir(exist_ok=True)
    with open("configs/eurosat_split.json", "w") as f:
        json.dump(split, f, indent=2)

    print("Split saved to configs/eurosat_split.json")
    print(f"Train size: {len(train_indices)}")
    print(f"Test size: {len(test_indices)}")


if __name__ == "__main__":
    main()
