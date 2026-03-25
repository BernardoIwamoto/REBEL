import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import random
import numpy as np
import os

# CONFIG
BATCH_SIZE = 128
EPOCHS     = 30
LR         = 1e-3
NUM_CLASSES = 10
SEED        = 42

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
    correct = 0
    total   = 0
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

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

    # Modelo — linear simples
    model = nn.Linear(CONCAT_DIM, NUM_CLASSES).to(device)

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
            torch.save(model.state_dict(), "Paths/best_fusion_linear.pth")

        print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

    # Avaliação final no teste
    model.load_state_dict(torch.load("Paths/best_fusion_linear.pth", map_location=device))
    _, test_acc = evaluate(model, test_loader)

    torch.save(history, "Paths/history_fusion_linear.pt")

    print(f"\nBest Val Acc:  {best_val_acc:.4f}")
    print(f"Test Acc:      {test_acc:.4f}")


if __name__ == "__main__":
    main()

    ''''
Concat dim: 5760
Trainable params: 57610
Epoch 1 | Train Loss: 0.3729 | Val Loss: 0.1705 | Val Acc: 0.9502
Epoch 2 | Train Loss: 0.1235 | Val Loss: 0.1174 | Val Acc: 0.9669
Epoch 3 | Train Loss: 0.1000 | Val Loss: 0.0955 | Val Acc: 0.9672
Epoch 4 | Train Loss: 0.0798 | Val Loss: 0.0788 | Val Acc: 0.9754
Epoch 5 | Train Loss: 0.0691 | Val Loss: 0.0798 | Val Acc: 0.9748
Epoch 6 | Train Loss: 0.0615 | Val Loss: 0.0903 | Val Acc: 0.9711
Epoch 7 | Train Loss: 0.0565 | Val Loss: 0.0862 | Val Acc: 0.9741
Epoch 8 | Train Loss: 0.0495 | Val Loss: 0.0840 | Val Acc: 0.9722
Epoch 9 | Train Loss: 0.0432 | Val Loss: 0.0636 | Val Acc: 0.9794
Epoch 10 | Train Loss: 0.0417 | Val Loss: 0.0609 | Val Acc: 0.9785
Epoch 11 | Train Loss: 0.0388 | Val Loss: 0.0639 | Val Acc: 0.9815
Epoch 12 | Train Loss: 0.0371 | Val Loss: 0.0605 | Val Acc: 0.9804
Epoch 13 | Train Loss: 0.0358 | Val Loss: 0.0702 | Val Acc: 0.9778
Epoch 14 | Train Loss: 0.0322 | Val Loss: 0.0572 | Val Acc: 0.9822
Epoch 15 | Train Loss: 0.0289 | Val Loss: 0.0609 | Val Acc: 0.9809
Epoch 16 | Train Loss: 0.0251 | Val Loss: 0.0599 | Val Acc: 0.9800
Epoch 17 | Train Loss: 0.0276 | Val Loss: 0.0613 | Val Acc: 0.9802
Epoch 18 | Train Loss: 0.0237 | Val Loss: 0.0614 | Val Acc: 0.9802
Epoch 19 | Train Loss: 0.0205 | Val Loss: 0.0634 | Val Acc: 0.9796
Epoch 20 | Train Loss: 0.0235 | Val Loss: 0.0570 | Val Acc: 0.9819
Epoch 21 | Train Loss: 0.0181 | Val Loss: 0.0580 | Val Acc: 0.9809
Epoch 22 | Train Loss: 0.0215 | Val Loss: 0.0625 | Val Acc: 0.9793
Epoch 23 | Train Loss: 0.0172 | Val Loss: 0.0585 | Val Acc: 0.9793
Epoch 24 | Train Loss: 0.0168 | Val Loss: 0.0562 | Val Acc: 0.9831
Epoch 25 | Train Loss: 0.0243 | Val Loss: 0.0919 | Val Acc: 0.9722
Epoch 26 | Train Loss: 0.0224 | Val Loss: 0.0572 | Val Acc: 0.9831
Epoch 27 | Train Loss: 0.0144 | Val Loss: 0.0591 | Val Acc: 0.9817
Epoch 28 | Train Loss: 0.0139 | Val Loss: 0.0602 | Val Acc: 0.9828
Epoch 29 | Train Loss: 0.0131 | Val Loss: 0.0614 | Val Acc: 0.9824
Epoch 30 | Train Loss: 0.0148 | Val Loss: 0.0624 | Val Acc: 0.9817
Epoch 31 | Train Loss: 0.0137 | Val Loss: 0.0558 | Val Acc: 0.9824
Epoch 32 | Train Loss: 0.0088 | Val Loss: 0.0633 | Val Acc: 0.9806
Epoch 33 | Train Loss: 0.0137 | Val Loss: 0.0608 | Val Acc: 0.9831
Epoch 34 | Train Loss: 0.0110 | Val Loss: 0.0522 | Val Acc: 0.9852
Epoch 35 | Train Loss: 0.0094 | Val Loss: 0.0612 | Val Acc: 0.9820
Epoch 36 | Train Loss: 0.0150 | Val Loss: 0.0732 | Val Acc: 0.9800
Epoch 37 | Train Loss: 0.0073 | Val Loss: 0.0654 | Val Acc: 0.9807
Epoch 38 | Train Loss: 0.0069 | Val Loss: 0.0570 | Val Acc: 0.9831
Epoch 39 | Train Loss: 0.0099 | Val Loss: 0.0600 | Val Acc: 0.9817
Epoch 40 | Train Loss: 0.0050 | Val Loss: 0.0534 | Val Acc: 0.9848
Epoch 41 | Train Loss: 0.0064 | Val Loss: 0.0620 | Val Acc: 0.9833
Epoch 42 | Train Loss: 0.0101 | Val Loss: 0.0622 | Val Acc: 0.9830
Epoch 43 | Train Loss: 0.0111 | Val Loss: 0.0561 | Val Acc: 0.9852
Epoch 44 | Train Loss: 0.0048 | Val Loss: 0.0607 | Val Acc: 0.9809
Epoch 45 | Train Loss: 0.0099 | Val Loss: 0.0611 | Val Acc: 0.9826
Epoch 46 | Train Loss: 0.0049 | Val Loss: 0.0609 | Val Acc: 0.9819
Epoch 47 | Train Loss: 0.0057 | Val Loss: 0.0738 | Val Acc: 0.9807
Epoch 48 | Train Loss: 0.0065 | Val Loss: 0.0662 | Val Acc: 0.9809
Epoch 49 | Train Loss: 0.0060 | Val Loss: 0.0547 | Val Acc: 0.9848
Epoch 50 | Train Loss: 0.0065 | Val Loss: 0.0678 | Val Acc: 0.9796

Best Val Acc:  0.9852
Test Acc:      0.9848
    '''