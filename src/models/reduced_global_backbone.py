import torch
import torch.nn as nn

from src.backbones.base import Backbone
from src.utils.factory import get_backbone


def make_safe_module_name(name: str) -> str:
    return name.replace(".", "__")


class BackboneProjector(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, proj_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReducedGlobalBackbone(Backbone):
    def __init__(
        self,
        backbone_names: list[str],
        proj_dim: int = 128,
        hidden_dim: int = 384,
        dropout: float = 0.3,
    ):
        super().__init__()

        if not backbone_names:
            raise ValueError("A lista de backbones nao pode ser vazia.")

        self.backbone_names = backbone_names
        self.module_names = {
            name: make_safe_module_name(name)
            for name in backbone_names
        }
        self.backbones = nn.ModuleDict({
            self.module_names[name]: get_backbone(name)
            for name in backbone_names
        })

        self.projectors = nn.ModuleDict({
            self.module_names[name]: BackboneProjector(
                feature_dim=self.backbones[self.module_names[name]].feature_dim,
                hidden_dim=hidden_dim,
                proj_dim=proj_dim,
                dropout=dropout,
            )
            for name in self.backbone_names
        })

        self._raw_feature_dims = {
            name: self.backbones[self.module_names[name]].feature_dim
            for name in self.backbone_names
        }
        self._projected_feature_dims = {
            name: proj_dim
            for name in self.backbone_names
        }
        self._feature_dim = proj_dim * len(self.backbone_names)

        for backbone in self.backbones.values():
            backbone.eval()
            for param in backbone.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        projected_features = []

        for name in self.backbone_names:
            module_name = self.module_names[name]
            features = self.backbones[module_name].forward_features(x)
            projected = self.projectors[module_name](features)
            projected_features.append(projected)

        return torch.cat(projected_features, dim=1)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def raw_feature_dims(self) -> dict[str, int]:
        return dict(self._raw_feature_dims)

    @property
    def projected_feature_dims(self) -> dict[str, int]:
        return dict(self._projected_feature_dims)
