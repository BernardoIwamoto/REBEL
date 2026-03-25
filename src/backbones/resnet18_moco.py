import torch
import torch.nn as nn
from torchgeo.models import resnet18, ResNet18_Weights

from .base import Backbone


class ResNet18S2MOCO(Backbone):
    def __init__(self):
        super().__init__()

        weights = ResNet18_Weights.SENTINEL2_ALL_MOCO
        model = resnet18(weights=weights)

        # Remove classification head
        model.fc = nn.Identity()

        self.model = model
        self._feature_dim = 512

        for param in self.model.parameters():
            param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim