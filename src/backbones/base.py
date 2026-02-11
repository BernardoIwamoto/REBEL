from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class Backbone(nn.Module, ABC):

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)
