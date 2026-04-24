from __future__ import annotations


def build_single_feature_stem(dataset_name: str, backbone_name: str) -> str:
    dataset_name = dataset_name.lower()
    if dataset_name == "eurosat":
        return backbone_name
    return f"{dataset_name}_{backbone_name}"


def build_global_feature_stem(dataset_name: str, experiment_name: str) -> str:
    dataset_name = dataset_name.lower()
    if dataset_name == "eurosat":
        return experiment_name
    return f"{dataset_name}_{experiment_name}"
