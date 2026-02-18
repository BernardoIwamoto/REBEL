import torch
import torch.nn as nn


class LinearProbeModel(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()

        self.backbone = backbone

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.classifier = nn.Linear(backbone.feature_dim, num_classes)

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone.forward_features(x)

        logits = self.classifier(features)
        return logits
