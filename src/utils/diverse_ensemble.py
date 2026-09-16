from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneMetadata:
    model_name: str
    family: str
    architecture_group: str
    pretraining_group: str
    avg_time_seconds: float
    max_time_seconds: float
    avg_test_acc_report: float = 0.0
    families_available: tuple[str, ...] = ()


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
    # BUGFIX (Tarefa 3C, revisao WACV): "in21k" e "in22k" sao ambas convencoes
    # de nomenclatura do timm para o mesmo dataset de pretraining (ImageNet-21k/22k),
    # mas so "in22k" era reconhecido antes -- "in21k" caia no fallback "other".
    if ("in22k" in name or "in21k" in name) and "ft_in1k" in name:
        return "imagenet22k_ft_in1k"
    if "in22k" in name or "in21k" in name:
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


def candidate_score(existing: list[BackboneMetadata], candidate: BackboneMetadata) -> tuple[int, int, int, int, int, int, float, float, str]:
    if not existing:
        return (
            0,
            0,
            0,
            0,
            0,
            0,
            candidate.avg_time_seconds,
            candidate.max_time_seconds,
            candidate.model_name,
        )

    architecture_groups = [item.architecture_group for item in existing]
    pretraining_groups = [item.pretraining_group for item in existing]
    families = [item.family for item in existing]

    architecture_seen = candidate.architecture_group in architecture_groups
    pretraining_seen = candidate.pretraining_group in pretraining_groups
    family_seen = candidate.family in families

    architecture_repeat_count = sum(group == candidate.architecture_group for group in architecture_groups)
    pretraining_repeat_count = sum(group == candidate.pretraining_group for group in pretraining_groups)
    family_repeat_count = sum(group == candidate.family for group in families)

    return (
        1 if architecture_seen else 0,
        architecture_repeat_count,
        1 if pretraining_seen else 0,
        pretraining_repeat_count,
        1 if family_seen else 0,
        family_repeat_count,
        candidate.avg_time_seconds,
        candidate.max_time_seconds,
        candidate.model_name,
    )


def candidate_score_additive(existing: list[BackboneMetadata], candidate: BackboneMetadata) -> tuple[int, float, float, str]:
    """
    Criterio de selecao guloso que trata architecture_group e pretraining_group
    como igualmente importantes, somando a contagem de repeticao dos dois
    eixos em um unico escore (em vez da prioridade hierarquica de
    candidate_score, que sempre resolve empates por arquitetura antes de
    considerar pretraining -- o que na pratica deixa a arquitetura dominar
    e o pretraining ficar concentrado em imagenet1k, que e o regime mais
    comum no pool). Nao usa family (por pedido explicito: maximizar so
    architecture_group e pretraining_group).
    """
    if not existing:
        return (0, candidate.avg_time_seconds, candidate.max_time_seconds, candidate.model_name)

    architecture_groups = [item.architecture_group for item in existing]
    pretraining_groups = [item.pretraining_group for item in existing]

    architecture_repeat_count = sum(group == candidate.architecture_group for group in architecture_groups)
    pretraining_repeat_count = sum(group == candidate.pretraining_group for group in pretraining_groups)

    combined_repeat_count = architecture_repeat_count + pretraining_repeat_count

    return (
        combined_repeat_count,
        candidate.avg_time_seconds,
        candidate.max_time_seconds,
        candidate.model_name,
    )


def candidate_score_pretraining_first(existing: list[BackboneMetadata], candidate: BackboneMetadata) -> tuple[int, int, int, int, int, int, float, float, str]:
    if not existing:
        return (
            0,
            0,
            0,
            0,
            0,
            0,
            candidate.avg_time_seconds,
            candidate.max_time_seconds,
            candidate.model_name,
        )

    architecture_groups = [item.architecture_group for item in existing]
    pretraining_groups = [item.pretraining_group for item in existing]
    families = [item.family for item in existing]

    architecture_seen = candidate.architecture_group in architecture_groups
    pretraining_seen = candidate.pretraining_group in pretraining_groups
    family_seen = candidate.family in families

    architecture_repeat_count = sum(group == candidate.architecture_group for group in architecture_groups)
    pretraining_repeat_count = sum(group == candidate.pretraining_group for group in pretraining_groups)
    family_repeat_count = sum(group == candidate.family for group in families)

    return (
        1 if pretraining_seen else 0,
        pretraining_repeat_count,
        1 if architecture_seen else 0,
        architecture_repeat_count,
        1 if family_seen else 0,
        family_repeat_count,
        candidate.avg_time_seconds,
        candidate.max_time_seconds,
        candidate.model_name,
    )

def candidate_score_pretraining_only(selected, candidate):
    """
    Score considerando apenas diversidade de pretraining_group.
    Ignora architecture_group e family completamente.
    """
    seen_pretraining_groups = {member.pretraining_group for member in selected}

    is_new_pretraining_group = candidate.pretraining_group not in seen_pretraining_groups
    pretraining_repetition_count = sum(
        1 for member in selected if member.pretraining_group == candidate.pretraining_group
    )

    return (
        0 if is_new_pretraining_group else 1,   # prioriza grupo de pretraining nunca visto
        pretraining_repetition_count,             # menos repetido = melhor
        candidate.avg_time_seconds,                # tiebreaker final: mais rápido
    )