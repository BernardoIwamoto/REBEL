import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import random
import numpy as np
import os

# CONFIG
BATCH_SIZE  = 128
EPOCHS      = 50
LR          = 1e-3
NUM_CLASSES = 10
SEED        = 42
DROPOUT     = 0.3

FEATURES_DIR = "features"

BACKBONES = [
    {"name": "vit_14_small_dino_softcon", "feature_dim": 384},
    {"name": "vit_14_base_dino_softcon",  "feature_dim": 768},
    {"name": "vit_16_large_fgmae",         "feature_dim": 1024},
    {"name": "vit_14_huge_mae",           "feature_dim": 1280},
    {"name": "vit_14_huge_fgmae",         "feature_dim": 1280},
    {"name": "resnet50_softcon",          "feature_dim": 2048},
]

PROJ_DIM   = 128                        # saída de cada FC individual
CONCAT_DIM = PROJ_DIM * len(BACKBONES)  # 640


# ARQUITETURA

class BackboneProjector(nn.Module):
    """FC individual por backbone: feature_dim → 256 → 128"""
    def __init__(self, feature_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 384),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(384, PROJ_DIM),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class MVNet(nn.Module):
    """FC individual por backbone + FC final sobre a concatenação"""
    def __init__(self, backbones_cfg, num_classes):
        super().__init__()

        # Um projector por backbone
        self.projectors = nn.ModuleList([
            BackboneProjector(cfg["feature_dim"])
            for cfg in backbones_cfg
        ])

        # FC final
        self.classifier = nn.Sequential(
            nn.Linear(CONCAT_DIM, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, num_classes),
        )

    def forward(self, features_list):
        # features_list: lista de tensores [B, feature_dim], um por backbone
        projected = [
            projector(x)
            for projector, x in zip(self.projectors, features_list)
        ]
        concat = torch.cat(projected, dim=1)  # [B, 640]
        return self.classifier(concat)


# UTILS

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_features(split):
    features = [
        torch.load(os.path.join(FEATURES_DIR, f"features_{cfg['name']}_{split}.pt"))
        for cfg in BACKBONES
    ]
    labels = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONES[0]['name']}_{split}.pt"))
    return features, labels


def make_loader(features_list, labels, shuffle):
    dataset = TensorDataset(*features_list, labels)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def evaluate(model, loader):
    model.eval()
    correct    = 0
    total      = 0
    total_loss = 0
    criterion  = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in loader:
            # últimos elemento é o label, os anteriores são as features
            *features, y = batch
            features = [f.to(device) for f in features]
            y        = y.to(device)

            logits      = model(features)
            loss        = criterion(logits, y)
            total_loss += loss.item()

            preds    = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)

    return total_loss / len(loader), correct / total


# MAIN

set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():

    # Carrega features
    train_features, train_labels = load_features("train")
    val_features,   val_labels   = load_features("val")
    test_features,  test_labels  = load_features("test")

    train_loader = make_loader(train_features, train_labels, shuffle=True)
    val_loader   = make_loader(val_features,   val_labels,   shuffle=False)
    test_loader  = make_loader(test_features,  test_labels,  shuffle=False)

    # Modelo
    model     = MVNet(BACKBONES, NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:     {total_params}")
    print(f"Trainable params: {trainable_params}")
    print(f"Concat dim:       {CONCAT_DIM}")

    best_val_acc = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for batch in train_loader:
            *features, y = batch
            features = [f.to(device) for f in features]
            y        = y.to(device)

            logits = model(features)
            loss   = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "Paths/best_fusion_mvnet.pth")

        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Avaliação final no teste
    model.load_state_dict(torch.load("Paths/best_fusion_mvnet.pth", map_location=device))
    _, test_acc = evaluate(model, test_loader)

    torch.save(history, "Paths/history_fusion_mvnet.pt")

    print(f"\nBest Val Acc: {best_val_acc:.4f}")
    print(f"Test Acc:     {test_acc:.4f}")


if __name__ == "__main__":
    main()