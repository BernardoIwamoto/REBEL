#from src.backbones.resnet50_s2_dino import ResNet50S2DINO
from src.utils.factory import get_backbone
from src.models.linear_probe import LinearProbeModel
from src.dataset.eurosat_ms import load_eurosat_ms

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import random
import numpy as np

# CONFIG

BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
NUM_CLASSES = 10
SEED = 42

#backbone config -> colocar o nome q está na factory
BACKBONE_NAME = "vit_mae"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_set, val_set = load_eurosat_ms()

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)

backbone = get_backbone(BACKBONE_NAME).to(device)
model = LinearProbeModel(backbone, NUM_CLASSES).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("Total params:", total_params)
print("Trainable params:", trainable_params)

best_acc = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "val_acc": [],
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

    model.eval()

    correct = 0
    total = 0
    val_loss = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].float().to(device) / 10000.0
            labels = batch["label"].to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            val_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = val_loss / len(val_loader)
    val_acc = correct / total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), f"best_{BACKBONE_NAME}.pth")

    print(
        f"Epoch {epoch+1} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

# salva o historico de treino
torch.save(history, f"history_{BACKBONE_NAME}.pt")

print(f"\nBest Validation Accuracy: {best_acc:.4f}")