import torch
from torchgeo.models import CROMA
from src.backbones.base import Backbone


class CROMABackbone(Backbone):

    def __init__(self):
        super().__init__()

        # Carrega modelo CROMA
        self.model = CROMA()

        # Congela
        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

        # Inferir dimensão corretamente com 13 bandas
        with torch.no_grad():
            dummy = torch.zeros(1, 13, 64, 64)
            out = self.model(dummy)

        # Alguns modelos retornam dict
        if isinstance(out, dict):
            out = out["features"] if "features" in out else list(out.values())[0]

        self._feature_dim = out.shape[1]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)

        if isinstance(out, dict):
            out = out["features"] if "features" in out else list(out.values())[0]

        return out

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
