import torch
import torch.nn as nn
from src.backbones.base import Backbone


class DummyBackbone(Backbone):
    # Dummy backbone that flattens the input image. Used for testing feature extraction pipeline.

    def __init__(self):
        super().__init__()
        self.encoder = nn.Flatten()
        self._feature_dim = 3 * 64 * 64

        for p in self.parameters():
            p.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
