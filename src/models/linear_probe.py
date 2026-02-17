import torch
import torch.nn as nn


class LinearProbeModel(nn.Module):
    def __init__(self, backbone, feature_dim, num_classes):
        super().__init__()

        self.backbone = backbone

        # Congela backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Classificador linear
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)

        logits = self.classifier(features)
        return logits
