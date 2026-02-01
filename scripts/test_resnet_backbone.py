import torch
from src.backbones.resnet50 import ResNet50Backbone

if __name__ == "__main__":
    backbone = ResNet50Backbone()

    x = torch.randn(2, 3, 64, 64)
    feats = backbone.forward_features(x)

    print("Trainable params:", sum(p.requires_grad for p in backbone.parameters()))
    print("Feature shape:", feats.shape)
