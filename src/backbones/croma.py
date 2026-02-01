import torch
from torchgeo.models import CROMA
from src.backbones.base import Backbone


class CROMABackbone(Backbone):
    """
    CROMA backbone wrapper for VIBES-style evaluation.
    """

    def __init__(self):
        super().__init__()

        self.model = CROMA()

        # Freeze backbone
        for p in self.model.parameters():
            p.requires_grad = False

        self.model.eval()

        # ---- infer feature dimension safely ----
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 64, 64)  # EuroSAT shape
            out = self.model(dummy)

        self._feature_dim = out.shape[1]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
