# scripts/extract_features.py

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchgeo.datasets import EuroSAT
from src.backbones.factory import get_backbone

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
BACKBONE_NAME = "resnet_moco"  # troque aqui

def extract_split(backbone, dataloader, split_name):
    features = []
    labels = []

    backbone.eval()

    with torch.no_grad():
        for batch in dataloader:
            x = batch["image"].to(DEVICE)
            y = batch["label"]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

    features = torch.cat(features)
    labels = torch.cat(labels)

    torch.save(features, f"features_{BACKBONE_NAME}_{split_name}.pt")
    torch.save(labels, f"labels_{BACKBONE_NAME}_{split_name}.pt")

    print(f"{split_name} saved:")
    print("Features:", features.shape)
    print("Labels:", labels.shape)


def main():

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
    ])

    train_dataset = EuroSAT(
        root="data",
        split="train",
        download=True,
        transforms=transform
    )

    val_dataset = EuroSAT(
        root="data",
        split="val",
        download=True,
        transforms=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = get_backbone(BACKBONE_NAME).to(DEVICE)

    extract_split(backbone, train_loader, "train")
    extract_split(backbone, val_loader, "val")


if __name__ == "__main__":
    main()