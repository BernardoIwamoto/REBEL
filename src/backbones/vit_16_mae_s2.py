import torch
import torch.nn as nn
from torchgeo.models import vit_base_patch16_224, ViTBase16_Weights
from src.backbones.base import Backbone


class ViTMAES2(Backbone):

    def __init__(self):
        super().__init__()

        # Carrega modelo ViT Base16 com pesos MAE
        weights = ViTBase16_Weights.SENTINEL2_ALL_MAE

        self.model = vit_base_patch16_224(weights=weights)

        # Remove a cabeça de classificação (se presente)
        if hasattr(self.model, "head"):
            self.model.head = nn.Identity()
        elif hasattr(self.model, "fc"):
            self.model.fc = nn.Identity()

        self.model.eval()

        # Embedding dimension
        self._feature_dim = self.model.num_features  # normalmente 768 para vit_base_patch16

        for param in self.model.parameters():
            param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Chamando o modelo ViT para extrair features
        return self.model(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim