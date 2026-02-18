from src.backbones.croma import CROMABackbone
from src.models.linear_probe import LinearProbeModel
from src.data.eurosat_ms import load_eurosat_ms

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_set, val_set = load_eurosat_ms()

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32)

num_classes = 10

backbone = CROMABackbone().to(device)

model = LinearProbeModel(backbone, num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

epochs = 5


for epoch in range(epochs):

    model.train()
    total_loss = 0

    for batch in train_loader:
        images = batch["image"].float().to(device) / 10000.0
        labels = batch["label"].to(device)

        print("Feature dim:", backbone.feature_dim)
        print("Input shape:", images.shape)


        logits = model(images)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
