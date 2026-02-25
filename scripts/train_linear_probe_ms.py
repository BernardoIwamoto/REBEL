#substituir de acordo com o backbone escolhido
#from src.backbones.croma import CROMABackbone
from src.backbones.resnet50_s2_dino import ResNet50S2DINO
from src.models.linear_probe import LinearProbeModel
from src.dataset.eurosat_ms import load_eurosat_ms

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_set, val_set = load_eurosat_ms()

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32)

num_classes = 10

#substituir pelo backbone escolhido
#backbone = CROMABackbone().to(device)
backbone = ResNet50S2DINO().to(device)

model = LinearProbeModel(backbone, num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

epochs = 5

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("Total params:", total_params)
print("Trainable params:", trainable_params)

for epoch in range(epochs):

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

val_acc = correct / total

best_acc = 0

if val_acc > best_acc:
    best_acc = val_acc
    torch.save(model.state_dict(), "best_resnet_dino_linear.pth")

print(
    f"Epoch {epoch+1} | "
    f"Train Loss: {total_loss/len(train_loader):.4f} | "
    f"Val Loss: {val_loss/len(val_loader):.4f} | "
    f"Val Acc: {val_acc:.4f}"
)