# scripts/train_linear_probe_offline.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import random
import numpy as np
import os

# CONFIG

BATCH_SIZE = 128
EPOCHS = 30
LR = 1e-3
NUM_CLASSES = 10
SEED = 42

BACKBONE_NAME = "resnet18_moco"  # deve bater com nome usado usado na factory

FEATURES_DIR = "features"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# LOAD FEATURES

train_features = torch.load(os.path.join(FEATURES_DIR, f"features_{BACKBONE_NAME}_train.pt"))
train_labels   = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONE_NAME}_train.pt"))

val_features   = torch.load(os.path.join(FEATURES_DIR, f"features_{BACKBONE_NAME}_val.pt"))
val_labels     = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONE_NAME}_val.pt"))

test_features  = torch.load(os.path.join(FEATURES_DIR, f"features_{BACKBONE_NAME}_test.pt"))
test_labels    = torch.load(os.path.join(FEATURES_DIR, f"labels_{BACKBONE_NAME}_test.pt"))

feature_dim = train_features.shape[1]

train_dataset = TensorDataset(train_features, train_labels)
val_dataset   = TensorDataset(val_features,   val_labels)
test_dataset  = TensorDataset(test_features,  test_labels)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE)

# MODELO

model = nn.Linear(feature_dim, NUM_CLASSES).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("Total params:", total_params)
print("Trainable params:", trainable_params)
print("Feature dim:", feature_dim)

# TREINO

best_acc = 0

history = {
    "train_loss": [],
    "val_loss":   [],
    "val_acc":    [],
}

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss   = criterion(logits, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    # Validacao
    model.eval()
    correct  = 0
    total    = 0
    val_loss = 0

    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss   = criterion(logits, y)

            val_loss += loss.item()

            preds    = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total   += y.size(0)

    val_loss = val_loss / len(val_loader)
    val_acc  = correct / total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(
            model.state_dict(),
            f"Paths/best_linear_probe_offline_{BACKBONE_NAME}.pth"
        )

    print(
        f"Epoch {epoch+1} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

# Avaliação final no teste — carrega o melhor modelo salvo
model.load_state_dict(
    torch.load(f"Paths/best_linear_probe_offline_{BACKBONE_NAME}.pth", map_location=device)
)
model.eval()

correct = 0
total   = 0

with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)

        logits   = model(x)
        preds    = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total   += y.size(0)

test_acc = correct / total

# Salva o histórico de treino para plotar depois
torch.save(
    history,
    f"Paths/history_linear_probe_offline_{BACKBONE_NAME}.pt"
)

print(f"\nBest Validation Accuracy: {best_acc:.4f}")
print(f"Test Accuracy:            {test_acc:.4f}")