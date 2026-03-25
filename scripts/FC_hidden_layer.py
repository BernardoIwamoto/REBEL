import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import random
import numpy as np
import os

# CONFIG
BATCH_SIZE  = 128
EPOCHS      = 30
LR          = 1e-3
NUM_CLASSES = 10
SEED        = 42
HIDDEN_DIM  = 512
DROPOUT     = 0.3

FEATURES_DIR = "features"

BACKBONES = [
    {"name": "vit_14_small_dino_softcon", "feature_dim": 384},
    {"name": "vit_14_base_dino_softcon",  "feature_dim": 768},
    {"name": "vit_14_huge_mae",           "feature_dim": 1280},
    {"name": "vit_14_huge_fgmae",         "feature_dim": 1280},
    {"name": "resnet50_softcon",          "feature_dim": 2048},
]

CONCAT_DIM = sum(cfg["feature_dim"] for cfg in BACKBONES)  # 5760

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_concat_features(split):
    parts = [
        torch.load(os.path.join(FEATURES_DIR, f"features_{cfg['name']}_{split}.pt"))
        for cfg in BACKBONES
    ]
    return torch.cat(parts, dim=1)  # [N, 5760]


def evaluate(model, loader):
    model.eval()
    correct    = 0
    total      = 0
    total_loss = 0
    criterion  = nn.CrossEntropyLoss()

    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            logits  = model(x)
            loss    = criterion(logits, y)
            total_loss += loss.item()
            preds   = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)

    return total_loss / len(loader), correct / total


def main():

    # Carrega e concatena features
    train_features = load_concat_features("train")
    train_labels   = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONES[0]['name']}_train.pt"))

    val_features   = load_concat_features("val")
    val_labels     = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONES[0]['name']}_val.pt"))

    test_features  = load_concat_features("test")
    test_labels    = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONES[0]['name']}_test.pt"))

    print(f"Concat dim: {train_features.shape[1]}")

    train_loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(TensorDataset(val_features,   val_labels),   batch_size=BATCH_SIZE)
    test_loader  = DataLoader(TensorDataset(test_features,  test_labels),  batch_size=BATCH_SIZE)

    # Modelo — FC com camada oculta
    model = nn.Sequential(
        nn.Linear(CONCAT_DIM, HIDDEN_DIM),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN_DIM, NUM_CLASSES),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    best_val_acc = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y   = x.to(device), y.to(device)
            logits  = model(x)
            loss    = criterion(logits, y)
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
            torch.save(model.state_dict(), "Paths/best_fusion_fc.pth")

        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Avaliação final no teste
    model.load_state_dict(torch.load("Paths/best_fusion_fc.pth", map_location=device))
    _, test_acc = evaluate(model, test_loader)

    torch.save(history, "Paths/history_fusion_fc.pt")

    print(f"\nBest Val Acc:  {best_val_acc:.4f}")
    print(f"Test Acc:      {test_acc:.4f}")


if __name__ == "__main__":
    main()

    ''''
Concat dim: 5760
Trainable params: 2954762
Epoch 1 | Train Loss: 0.4202 | Val Loss: 0.1417 | Val Acc: 0.9583
Epoch 2 | Train Loss: 0.1469 | Val Loss: 0.1033 | Val Acc: 0.9641
Epoch 3 | Train Loss: 0.1155 | Val Loss: 0.1113 | Val Acc: 0.9633
Epoch 4 | Train Loss: 0.1048 | Val Loss: 0.0944 | Val Acc: 0.9687
Epoch 5 | Train Loss: 0.0949 | Val Loss: 0.1157 | Val Acc: 0.9619
Epoch 6 | Train Loss: 0.0840 | Val Loss: 0.0968 | Val Acc: 0.9680
Epoch 7 | Train Loss: 0.0784 | Val Loss: 0.0999 | Val Acc: 0.9676
Epoch 8 | Train Loss: 0.0729 | Val Loss: 0.0805 | Val Acc: 0.9737
Epoch 9 | Train Loss: 0.0752 | Val Loss: 0.0733 | Val Acc: 0.9756
Epoch 10 | Train Loss: 0.0694 | Val Loss: 0.0697 | Val Acc: 0.9770
Epoch 11 | Train Loss: 0.0694 | Val Loss: 0.0778 | Val Acc: 0.9763
Epoch 12 | Train Loss: 0.0676 | Val Loss: 0.0751 | Val Acc: 0.9772
Epoch 13 | Train Loss: 0.0693 | Val Loss: 0.0795 | Val Acc: 0.9744
Epoch 14 | Train Loss: 0.0576 | Val Loss: 0.0826 | Val Acc: 0.9754
Epoch 15 | Train Loss: 0.0621 | Val Loss: 0.0669 | Val Acc: 0.9780
Epoch 16 | Train Loss: 0.0585 | Val Loss: 0.0730 | Val Acc: 0.9741
Epoch 17 | Train Loss: 0.0600 | Val Loss: 0.0693 | Val Acc: 0.9783
Epoch 18 | Train Loss: 0.0483 | Val Loss: 0.0628 | Val Acc: 0.9802
Epoch 19 | Train Loss: 0.0529 | Val Loss: 0.0617 | Val Acc: 0.9791
Epoch 20 | Train Loss: 0.0490 | Val Loss: 0.0677 | Val Acc: 0.9776
Epoch 21 | Train Loss: 0.0441 | Val Loss: 0.0629 | Val Acc: 0.9806
Epoch 22 | Train Loss: 0.0489 | Val Loss: 0.0640 | Val Acc: 0.9824
Epoch 23 | Train Loss: 0.0511 | Val Loss: 0.0723 | Val Acc: 0.9754
Epoch 24 | Train Loss: 0.0510 | Val Loss: 0.0681 | Val Acc: 0.9793
Epoch 25 | Train Loss: 0.0465 | Val Loss: 0.0621 | Val Acc: 0.9826
Epoch 26 | Train Loss: 0.0461 | Val Loss: 0.0573 | Val Acc: 0.9820
Epoch 27 | Train Loss: 0.0508 | Val Loss: 0.0799 | Val Acc: 0.9767
Epoch 28 | Train Loss: 0.0473 | Val Loss: 0.0625 | Val Acc: 0.9822
Epoch 29 | Train Loss: 0.0512 | Val Loss: 0.0668 | Val Acc: 0.9817
Epoch 30 | Train Loss: 0.0515 | Val Loss: 0.0687 | Val Acc: 0.9817
Epoch 31 | Train Loss: 0.0504 | Val Loss: 0.0589 | Val Acc: 0.9824
Epoch 32 | Train Loss: 0.0447 | Val Loss: 0.0703 | Val Acc: 0.9787
Epoch 33 | Train Loss: 0.0460 | Val Loss: 0.0782 | Val Acc: 0.9783
Epoch 34 | Train Loss: 0.0490 | Val Loss: 0.0562 | Val Acc: 0.9830
Epoch 35 | Train Loss: 0.0369 | Val Loss: 0.0568 | Val Acc: 0.9830
Epoch 36 | Train Loss: 0.0343 | Val Loss: 0.0622 | Val Acc: 0.9848
Epoch 37 | Train Loss: 0.0402 | Val Loss: 0.0537 | Val Acc: 0.9841
Epoch 38 | Train Loss: 0.0447 | Val Loss: 0.0599 | Val Acc: 0.9820
Epoch 39 | Train Loss: 0.0460 | Val Loss: 0.0757 | Val Acc: 0.9776
Epoch 40 | Train Loss: 0.0358 | Val Loss: 0.0819 | Val Acc: 0.9765
Epoch 41 | Train Loss: 0.0388 | Val Loss: 0.0663 | Val Acc: 0.9826
Epoch 42 | Train Loss: 0.0337 | Val Loss: 0.0735 | Val Acc: 0.9826
Epoch 43 | Train Loss: 0.0357 | Val Loss: 0.0699 | Val Acc: 0.9826
Epoch 44 | Train Loss: 0.0419 | Val Loss: 0.0674 | Val Acc: 0.9835
Epoch 45 | Train Loss: 0.0349 | Val Loss: 0.0689 | Val Acc: 0.9817
Epoch 46 | Train Loss: 0.0286 | Val Loss: 0.0707 | Val Acc: 0.9809
Epoch 47 | Train Loss: 0.0265 | Val Loss: 0.0625 | Val Acc: 0.9844
Epoch 48 | Train Loss: 0.0309 | Val Loss: 0.0732 | Val Acc: 0.9806
Epoch 49 | Train Loss: 0.0381 | Val Loss: 0.0726 | Val Acc: 0.9800
Epoch 50 | Train Loss: 0.0352 | Val Loss: 0.0756 | Val Acc: 0.9798

Best Val Acc:  0.9848
Test Acc:      0.9861
    '''