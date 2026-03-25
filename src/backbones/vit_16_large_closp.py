import torch
import torch.nn as nn
from torchgeo.models import vit_large_patch16_224, ViTLarge16_Weights
from .base import Backbone


class ViTCLOSPlargeS2(Backbone):
    def __init__(self):
        super().__init__()

        weights = ViTLarge16_Weights.SENTINEL2_ALL_CLOSP
        self.model = vit_large_patch16_224(weights=weights)

        if hasattr(self.model, "head"):
            self.model.head = nn.Identity()
        elif hasattr(self.model, "fc"):
            self.model.fc = nn.Identity()

        self.model.eval()
        self._feature_dim = self.model.num_features  # 384

        for param in self.model.parameters():
            param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim