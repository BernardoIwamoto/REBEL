import torch
from src.backbones.dummy import DummyBackbone

backbone = DummyBackbone()

x = torch.randn(4, 3, 64, 64)
features = backbone(x)

print("Input shape:", x.shape)
print("Features shape:", features.shape)
print("Feature dim:", backbone.feature_dim)

print("Trainable params:", sum(p.requires_grad for p in backbone.parameters()))
