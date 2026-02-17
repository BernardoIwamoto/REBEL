import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from torchvision.datasets import EuroSAT
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Dataset
# =========================

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
])

train_dataset = EuroSAT(root="data", download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

num_classes = 10  # EuroSAT

# =========================
# Backbone (ResNet50)
# =========================

backbone = resnet50(weights="IMAGENET1K_V1")

# Remove camada final
feature_dim = backbone.fc.in_features
backbone.fc = nn.Identity()

backbone.to(device)

# =========================
# Linear Probe Model
# =========================

from src.models.linear_probe import LinearProbeModel

model = LinearProbeModel(backbone, feature_dim, num_classes)
model.to(device)

# =========================
# Loss + Optimizer
# =========================

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

# =========================
# Treino
# =========================

epochs = 5

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# =========================
# Avaliação
# =========================

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in train_loader:
        images = images.to(device)

        logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu()

        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average="macro")
recall = recall_score(all_labels, all_preds, average="macro")
f1 = f1_score(all_labels, all_preds, average="macro")

print("\n===== RESULTADOS =====")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
