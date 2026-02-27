import torch
import torch.nn as nn
from torchgeo.models import ViTBase14_DINOv2_Weights, vit_base_patch14_224
from src.backbones.base import Backbone

class ViTDINO(Backbone):

    def __init__(self):
        super().__init__()

        # Carrega modelo ViT Base14 com pesos DINOv2
        weights = ViTBase14_DINOv2_Weights.SENTINEL2_ALL_SOFTCON

        self.model = vit_base_patch14_224(weights=weights)

        # Remove a cabeça de classificação
        if hasattr(self.model, "head"):
            self.model.head = nn.Identity()
        elif hasattr(self.model, "fc"):
            self.model.fc = nn.Identity()

        self.model.eval()

        # Embedding dimension
        self._feature_dim = self.model.num_features  # normalmente 768 para vit_base_patch14

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Chamando o modelo ViT para extrair features
        return self.model(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim