import torch
import matplotlib.pyplot as plt

BACKBONE_NAME = "resnet50_softcon"

history = torch.load(f"Paths/history_linear_probe_offline_{BACKBONE_NAME}.pt")

epochs = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(12, 4))

# Loss
plt.subplot(1, 2, 1)
plt.plot(epochs, history["train_loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"],   label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title(f"Loss — {BACKBONE_NAME}")
plt.legend()

# Acurácia
plt.subplot(1, 2, 2)
plt.plot(epochs, history["val_acc"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Val Accuracy — {BACKBONE_NAME}")
plt.legend()

plt.tight_layout()
plt.savefig(f"Paths/history_{BACKBONE_NAME}.png", dpi=150)
plt.show()