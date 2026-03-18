# scripts/extract_features.py

import torch
from torch.utils.data import DataLoader
from torchgeo.datasets import EuroSAT
from src.utils.factory import get_backbone
import kornia.augmentation as K

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
BACKBONE_NAME = "vit_16_small_mae"  # trocar aqui para OFFLINE

def extract_split(backbone, dataloader, split_name):
    features = []
    labels = []

    resize = K.Resize((224, 224))

    backbone.eval()

    with torch.no_grad():
        for batch in dataloader:
            x = batch["image"].float().to(DEVICE) / 10000.0  # normalização
            x = resize(x)                                     # resize 64x64 → 224x224
            y = batch["label"]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

    features = torch.cat(features)
    labels = torch.cat(labels)

    torch.save(features, f"features/features_{BACKBONE_NAME}_{split_name}.pt")
    torch.save(labels, f"features/labels_{BACKBONE_NAME}_{split_name}.pt")

    print(f"{split_name} saved:")
    print("  Features:", features.shape)
    print("  Labels:", labels.shape)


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

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = get_backbone(BACKBONE_NAME).to(DEVICE)

    extract_split(backbone, train_loader, "train")
    extract_split(backbone, val_loader, "val")


if __name__ == "__main__":
    main()