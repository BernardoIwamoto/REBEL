import time

import kornia.augmentation as K
import torch
from torch.utils.data import DataLoader
from torchgeo.datasets import EuroSAT

from src.models.global_backbone import GlobalBackbone


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
FEATURES_DIR = "features"

BACKBONE_NAMES = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    "vit_16_small_mae",
    "vit_16_dino",
    "resnet50_softcon",
]

RUN_NAME = "__".join(BACKBONE_NAMES)


def extract_split(backbone, dataloader, split_name):
    features = []
    labels = []

    resize = K.Resize((224, 224))

    backbone.eval()
    start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            x = batch["image"].float().to(DEVICE) / 10000.0
            x = resize(x)
            y = batch["label"]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

    elapsed = time.time() - start

    features = torch.cat(features)
    labels = torch.cat(labels)

    torch.save(features, f"{FEATURES_DIR}/features_global_{RUN_NAME}_{split_name}.pt")
    torch.save(labels, f"{FEATURES_DIR}/labels_global_{RUN_NAME}_{split_name}.pt")

    print(f"{split_name} saved:")
    print(f"  Features: {features.shape}")
    print(f"  Labels:   {labels.shape}")
    print(f"  Tempo:    {elapsed:.2f}s ({elapsed / 60:.2f} min)")


def main():
    train_dataset = EuroSAT(
        root="data",
        split="train",
        download=True,
    )

    val_dataset = EuroSAT(
        root="data",
        split="val",
        download=True,
    )

    test_dataset = EuroSAT(
        root="data",
        split="test",
        download=True,
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = GlobalBackbone(BACKBONE_NAMES).to(DEVICE)

    print("Backbones:", ", ".join(BACKBONE_NAMES))
    print("Feature dims:", backbone.feature_dims)
    print("Concat dim:", backbone.feature_dim)

    extract_split(backbone, train_loader, "train")
    extract_split(backbone, val_loader, "val")
    extract_split(backbone, test_loader, "test")


if __name__ == "__main__":
    main()
