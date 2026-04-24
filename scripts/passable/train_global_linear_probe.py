import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset.eurosat_ms import load_eurosat_ms
from src.models.global_backbone import GlobalBackbone
from src.models.linear_probe import LinearProbeModel


BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_CLASSES = 10
SEED = 42

BACKBONE_NAMES = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    "vit_16_small_mae",
    "vit_16_dino",
    "resnet50_softcon",
]

RUN_NAME = "__".join(BACKBONE_NAMES)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].float().to(device) / 10000.0
            labels = batch["label"].to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set, val_set = load_eurosat_ms()

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

    backbone = GlobalBackbone(BACKBONE_NAMES).to(device)
    model = LinearProbeModel(backbone, NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Backbones:", ", ".join(BACKBONE_NAMES))
    print("Feature dims:", backbone.feature_dims)
    print("Concat dim:", backbone.feature_dim)
    print("Total params:", total_params)
    print("Trainable params:", trainable_params)

    best_acc = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "backbone_names": BACKBONE_NAMES,
        "feature_dims": backbone.feature_dims,
        "concat_dim": backbone.feature_dim,
    }

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in train_loader:
            images = batch["image"].float().to(device) / 10000.0
            labels = batch["label"].to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"Paths/best_global_linear_probe_{RUN_NAME}.pth")

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    torch.save(history, f"Paths/history_global_linear_probe_{RUN_NAME}.pt")

    print(f"\nBest Validation Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
