import torch
import torch.nn as nn


class FeatureProjector(nn.Module):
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


class ProjectedFeatureFusionModel(nn.Module):
    def __init__(
        self,
        feature_dims: list[int],
        num_classes: int,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.2,
        final_hidden_dim: int | None = None,
    ):
        super().__init__()

        self.feature_dims = feature_dims
        self.proj_dim = proj_dim
        self.concat_dim = proj_dim * len(feature_dims)

        self.projectors = nn.ModuleList(
            [
                FeatureProjector(
                    feature_dim=feature_dim,
                    hidden_dim=hidden_dim,
                    proj_dim=proj_dim,
                    dropout=dropout,
                )
                for feature_dim in feature_dims
            ]
        )

        if final_hidden_dim is None:
            self.classifier = nn.Linear(self.concat_dim, num_classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self.concat_dim, final_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(final_hidden_dim, num_classes),
            )

    def forward(self, features_list: list[torch.Tensor]) -> torch.Tensor:
        projected = [
            projector(features)
            for projector, features in zip(self.projectors, features_list)
        ]
        concat = torch.cat(projected, dim=1)
        return self.classifier(concat)


class DirectFeatureFusionModel(nn.Module):
    def __init__(
        self,
        feature_dims: list[int],
        num_classes: int,
        dropout: float = 0.2,
        final_hidden_dim: int = 512,
    ):
        super().__init__()

        self.feature_dims = feature_dims
        self.proj_dim = 0
        self.concat_dim = sum(feature_dims)
        self.classifier = nn.Sequential(
            nn.Linear(self.concat_dim, final_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_hidden_dim, num_classes),
        )

    def forward(self, features_list: list[torch.Tensor]) -> torch.Tensor:
        concat = torch.cat(features_list, dim=1)
        return self.classifier(concat)
