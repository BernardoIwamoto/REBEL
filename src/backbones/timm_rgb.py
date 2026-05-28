from __future__ import annotations

import torch
import torch.nn.functional as F

from src.backbones.base import Backbone


class TimmRGBBackbone(Backbone):
    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()

        import timm

        self.model_name = model_name
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self._feature_dim = int(getattr(self.model, "num_features"))
        input_size = getattr(self.model, "pretrained_cfg", {}).get("input_size", (3, 224, 224))
        self.input_size = (int(input_size[-2]), int(input_size[-1]))

    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            raise TypeError(f"Tipo de feature nao suportado para {self.model_name}: {type(features)}")

        if features.ndim == 4:
            return F.adaptive_avg_pool2d(features, output_size=1).flatten(1)

        if features.ndim == 3:
            return features.mean(dim=1)

        if features.ndim == 2:
            return features

        raise ValueError(
            f"Shape de feature nao suportado para {self.model_name}: {tuple(features.shape)}"
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model.forward_features(x)

        if hasattr(self.model, "forward_head"):
            try:
                pre_logits = self.model.forward_head(features, pre_logits=True)
                if isinstance(pre_logits, torch.Tensor) and pre_logits.ndim == 2:
                    return pre_logits
            except TypeError:
                pass

        return self._normalize_features(features)

    @property
    def feature_dim(self) -> int:
        return self._feature_dim
