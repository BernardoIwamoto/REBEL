from abc import ABC, abstractmethod
import torch
import torch.nn as nn


class Backbone(nn.Module, ABC):
    """
    Abstract base class for all backbones.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature vectors from input images.

        Args:
            x: Tensor of shape [B, C, H, W]

        Returns:
            Tensor of shape [B, D]
        """
        pass

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """
        Dimensionality of the output feature vector.
        """
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Alias for forward_features.
        """
        return self.forward_features(x)
