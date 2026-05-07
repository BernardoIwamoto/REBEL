from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneMetadata:
    model_name: str
    family: str
    architecture_group: str
    pretraining_group: str
    avg_time_seconds: float
    avg_test_acc: float
    families_passed: tuple[str, ...]


def infer_family(model_name: str) -> str:
    return model_name.split(".")[0]


def infer_architecture_group(model_name: str) -> str:
    name = model_name.lower()

    if any(token in name for token in ["tiny_vit", "vit_", "vit-", "vit"]):
        return "vit"
    if name.startswith("eva") or "dinov2" in name or name.startswith("beit") or name.startswith("deit"):
        return "vit"
    if name.startswith("cait") or name.startswith("xcit") or name.startswith("convit"):
        return "transformer_variant"
    if name.startswith("resnet") or name.startswith("resnext"):
        return "resnet"
    if name.startswith("regnet"):
        return "regnet"
    if name.startswith("convnext"):
        return "convnext"
    if name.startswith("coatnet") or name.startswith("coat"):
        return "coat_family"
    if name.startswith("caformer"):
        return "caformer"
    if name.startswith("convformer"):
        return "convformer"
    if name.startswith("botnet"):
        return "botnet"
    if name.startswith("convmixer"):
        return "convmixer"
    if name.startswith("gmlp"):
        return "mlp"
    if name.startswith("sequencer"):
        return "sequencer"
    return "other"


def infer_pretraining_group(model_name: str) -> str:
    name = model_name.lower()

    if "dinov2" in name:
        return "dinov2"
    if "metaclip" in name:
        return "metaclip"
    if "laion" in name:
        return "laion_clip"
    if "datacomp" in name or "dfn" in name:
        return "datacomp"
    if "webli" in name or "siglip" in name:
        return "webli_siglip"
    if "in22k" in name and "ft_in1k" in name:
        return "imagenet22k_ft_in1k"
    if "in22k" in name:
        return "imagenet22k"
    if "in12k" in name:
        return "imagenet12k"
    if "in1k" in name:
        return "imagenet1k"
    return "other"


def diversity_gain(existing: list[BackboneMetadata], candidate: BackboneMetadata) -> int:
    if not existing:
        return 3

    families = {item.family for item in existing}
    arch_groups = {item.architecture_group for item in existing}
    pretraining_groups = {item.pretraining_group for item in existing}

    gain = 0
    if candidate.family not in families:
        gain += 1
    if candidate.architecture_group not in arch_groups:
        gain += 1
    if candidate.pretraining_group not in pretraining_groups:
        gain += 1
    return gain


def candidate_score(existing: list[BackboneMetadata], candidate: BackboneMetadata) -> tuple[float, float, float, str]:
    gain = diversity_gain(existing, candidate)
    diversity_term = float(gain)
    performance_term = candidate.avg_test_acc * 0.5
    cost_term = candidate.avg_time_seconds
    return (
        -(diversity_term + performance_term - cost_term),
        candidate.avg_time_seconds,
        -candidate.avg_test_acc,
        candidate.model_name,
    )
