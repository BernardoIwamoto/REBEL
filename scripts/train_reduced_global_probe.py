import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset.eurosat_ms import load_eurosat_ms
from src.models.reduced_global_backbone import ReducedGlobalBackbone
from src.models.reduced_global_probe import ReducedGlobalProbeModel


BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_CLASSES = 10
SEED = 42
PROJ_DIM = 128
PROJECTOR_HIDDEN_DIM = 384
DROPOUT = 0.3

BACKBONE_NAMES = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    "vit_16_small_mae",
    "vit_16_dino",
    "resnet50_softcon",
]

EXPERIMENT_NAME = "reduced_global_default_backbones"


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

    backbone = ReducedGlobalBackbone(
        backbone_names=BACKBONE_NAMES,
        proj_dim=PROJ_DIM,
        hidden_dim=PROJECTOR_HIDDEN_DIM,
        dropout=DROPOUT,
    ).to(device)
    model = ReducedGlobalProbeModel(backbone, NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Experiment:", EXPERIMENT_NAME)
    print("Backbones:", ", ".join(BACKBONE_NAMES))
    print("Raw feature dims:", backbone.raw_feature_dims)
    print("Projected feature dims:", backbone.projected_feature_dims)
    print("Concat dim:", backbone.feature_dim)
    print("Total params:", total_params)
    print("Trainable params:", trainable_params)

    best_acc = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "backbone_names": BACKBONE_NAMES,
        "raw_feature_dims": backbone.raw_feature_dims,
        "projected_feature_dims": backbone.projected_feature_dims,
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
            torch.save(model.state_dict(), f"Paths/best_{EXPERIMENT_NAME}.pth")

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    torch.save(history, f"Paths/history_{EXPERIMENT_NAME}.pt")

    print(f"\nBest Validation Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
