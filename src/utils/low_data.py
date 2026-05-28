from __future__ import annotations

import torch


def select_samples_per_class_indices(
    labels: torch.Tensor,
    samples_per_class: int,
    seed: int,
) -> torch.Tensor:
    if samples_per_class <= 0:
        return torch.arange(labels.numel(), dtype=torch.long)

    labels = labels.reshape(-1).long().cpu()
    generator = torch.Generator().manual_seed(seed)
    selected_indices = []

    for class_value in torch.unique(labels, sorted=True):
        class_indices = torch.nonzero(labels == class_value, as_tuple=False).flatten()
        if class_indices.numel() < samples_per_class:
            raise ValueError(
                f"Classe {int(class_value.item())} tem apenas {class_indices.numel()} "
                f"amostras, mas {samples_per_class} foram solicitadas."
            )

        permutation = torch.randperm(class_indices.numel(), generator=generator)
        selected_indices.append(class_indices[permutation[:samples_per_class]])

    return torch.cat(selected_indices).sort().values


def build_low_data_suffix(samples_per_class: int) -> str:
    if samples_per_class <= 0:
        return ""
    return f"{samples_per_class}shot"
