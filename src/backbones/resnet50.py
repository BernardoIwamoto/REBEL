import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from src.backbones.base import Backbone


class ResNet50Backbone(Backbone):
    # ResNet50 backbone for feature extraction on EuroSAT.

    def __init__(self):
        super().__init__()

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

        # Remove classifier head
        self.feature_extractor = nn.Sequential(*list(model.children())[:-1])

        # Freeze backbone
        for p in self.feature_extractor.parameters():
            p.requires_grad = False

        self.feature_extractor.eval()
        self._feature_dim = 2048

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        x = x.flatten(1)
        return x

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
