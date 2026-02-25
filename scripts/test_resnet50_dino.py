import torch
from src.backbones.resnet50_s2_dino import ResNet50S2DINO

model = ResNet50S2DINO()

dummy = torch.randn(4, 13, 64, 64)

with torch.no_grad():
    out = model.forward_features(dummy)

print(out.shape)
print("Feature dim:", model.feature_dim)