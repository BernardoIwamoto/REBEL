import torch
import torch.nn as nn

from src.backbones.base import Backbone
from src.utils.factory import get_backbone


def make_safe_module_name(name: str) -> str:
    return name.replace(".", "__")


class GlobalBackbone(Backbone):
    def __init__(self, backbone_names: list[str]):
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

        self._feature_dims = {
            name: self.backbones[self.module_names[name]].feature_dim
            for name in self.backbone_names
        }
        self._feature_dim = sum(self._feature_dims.values())

        for backbone in self.backbones.values():
            backbone.eval()
            for param in backbone.parameters():
                param.requires_grad = False

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = [
            self.backbones[self.module_names[name]].forward_features(x)
            for name in self.backbone_names
        ]
        return torch.cat(features, dim=1)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def feature_dims(self) -> dict[str, int]:
        return dict(self._feature_dims)
