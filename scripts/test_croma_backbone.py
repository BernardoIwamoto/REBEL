import torch
from src.backbones.croma import CROMABackbone

backbone = CROMABackbone()

x = torch.randn(2, 3, 224, 224)
features = backbone(x)

print("Features shape:", features.shape)
print("Feature dim:", backbone.feature_dim)
print("Trainable params:", sum(p.requires_grad for p in backbone.parameters()))
