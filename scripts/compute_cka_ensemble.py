"""
compute_cka_ensemble.py

Calcula Centered Kernel Alignment (CKA) entre pares de backbones do
ensemble, usando as features finais JA EXTRAIDAS e salvas em disco
(features/features_{stem}_{split}.pt), sem nenhum forward pass novo.

Motivacao: o criterio de selecao de diversidade do REBEL usa metadados
(architecture_group, pretraining_group) como PROXY de diversidade
representacional. CKA mede diretamente a similaridade entre as
representacoes finais de dois backbones nos mesmos exemplos, permitindo
verificar empiricamente se backbones rotulados como "diversos" pelo
metadado realmente produzem features pouco correlacionadas (baixo CKA),
e se backbones do mesmo architecture_group/pretraining_group produzem
features mais redundantes (alto CKA). Isso conecta com a decomposicao
de ambiguidade de Krogh & Vedelsby (1995): maior ambiguidade entre
membros do ensemble (= menor CKA par-a-par) tende a favorecer ganhos de
ensemble.

CKA e calculado sobre a representacao FINAL de cada backbone (o vetor
de features ja extraido), nao camada-a-camada -- decisao necessaria
porque os backbones tem arquiteturas heterogeneas (CNN, ViT, MLP-Mixer)
sem correspondencia natural de camadas intermediarias entre eles.

Formula (linear CKA, Kornblith et al. 2019):
    CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
onde X e Y sao matrizes de features centradas (media zero por coluna),
com shape (n_samples, d_features).

Uso:
    python scripts/compute_cka_ensemble.py \
        --ensemble-json Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json \
        --ensemble-name ensemble_10_backbones \
        --dataset cifar10 \
        --split test

Gera:
    cka_{ensemble_name}_{dataset}_{split}_summary.csv  (matriz par-a-par em formato long)
    cka_{ensemble_name}_{dataset}_{split}_matrix.csv    (matriz par-a-par em formato wide)
"""

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.feature_paths import build_single_feature_stem


FEATURES_DIR = Path("features")
DEFAULT_ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
DEFAULT_OUTPUT_DIR = Path("Paths/cka")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compute pairwise linear CKA between backbones of an ensemble, "
            "using already-extracted final-layer features."
        )
    )
    parser.add_argument("--ensemble-json", type=Path, default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument(
        "--ensemble-name",
        required=True,
        help="Nome do ensemble no JSON, ex: ensemble_10_backbones.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset cujas features serao usadas (ex: cifar10, gtsrb, flowers102, eurosat_rgb).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("train", "val", "test"),
        help="Split cujas features serao usadas para o calculo de CKA.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help=(
            "Numero maximo de amostras usadas no calculo de CKA (subamostragem "
            "aleatoria com seed fixa se o split tiver mais exemplos que isso). "
            "CKA e O(n^2) em memoria via produto interno, entao splits grandes "
            "(ex: CIFAR10 test=10000) sao subamostrados por padrao."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_ensemble_backbones(ensemble_json: Path, ensemble_name: str) -> list[str]:
    with open(ensemble_json, encoding="utf-8") as f:
        ensembles = json.load(f)

    for ensemble in ensembles:
        if ensemble["ensemble_name"] == ensemble_name:
            return ensemble["backbone_names"]

    raise ValueError(f"Ensemble '{ensemble_name}' nao encontrado em {ensemble_json}")


def load_backbone_features(dataset_name: str, backbone_name: str, split: str) -> torch.Tensor:
    stem = build_single_feature_stem(dataset_name, backbone_name)
    path = FEATURES_DIR / f"features_{stem}_{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Features nao encontradas para {backbone_name} em {dataset_name}/{split}: {path}"
        )
    return torch.load(path)


def subsample_indices(n_total: int, max_samples: int, seed: int) -> torch.Tensor:
    if n_total <= max_samples:
        return torch.arange(n_total)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator)
    return perm[:max_samples]


def center_columns(features: torch.Tensor) -> torch.Tensor:
    """Centraliza cada coluna (feature) em torno da media zero."""
    return features - features.mean(dim=0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """
    Linear CKA entre duas matrizes de features (n_samples, d_features),
    seguindo Kornblith et al. (2019), "Similarity of Neural Network
    Representations Revisited".

    CKA(X, Y) = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)

    Implementado via produto de Gram (n x n) para evitar problemas quando
    d_features difere entre X e Y -- formulacao equivalente e mais estavel
    numericamente quando n_samples < d_features.
    """
    x = center_columns(x.double())
    y = center_columns(y.double())

    gram_x = x @ x.T
    gram_y = y @ y.T

    hsic_xy = (gram_x * gram_y).sum()
    hsic_xx = (gram_x * gram_x).sum()
    hsic_yy = (gram_y * gram_y).sum()

    denom = torch.sqrt(hsic_xx * hsic_yy)
    if denom == 0:
        return float("nan")

    return (hsic_xy / denom).item()


def append_long_row(output_csv: Path, row: dict, fieldnames: list[str]):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_matrix_csv(output_csv: Path, backbone_names: list[str], cka_matrix: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([""] + backbone_names)
        for row_name in backbone_names:
            row = [row_name]
            for col_name in backbone_names:
                if row_name == col_name:
                    row.append(1.0)
                else:
                    key = tuple(sorted((row_name, col_name)))
                    row.append(cka_matrix[key])
            writer.writerow(row)


def main():
    args = parse_args()
    backbone_names = load_ensemble_backbones(args.ensemble_json, args.ensemble_name)

    print(f"Ensemble: {args.ensemble_name} ({len(backbone_names)} backbones)")
    print(f"Dataset: {args.dataset} | Split: {args.split}")
    for name in backbone_names:
        print(f"  - {name}")

    features_by_backbone = {}
    n_total = None
    for backbone_name in backbone_names:
        features = load_backbone_features(args.dataset, backbone_name, args.split)
        if n_total is None:
            n_total = features.shape[0]
        elif features.shape[0] != n_total:
            raise ValueError(
                f"Numero de amostras inconsistente: {backbone_name} tem "
                f"{features.shape[0]}, esperado {n_total}."
            )
        features_by_backbone[backbone_name] = features

    indices = subsample_indices(n_total, args.max_samples, args.seed)
    print(f"\nUsando {len(indices)} de {n_total} amostras do split '{args.split}'.")

    for backbone_name in features_by_backbone:
        features_by_backbone[backbone_name] = features_by_backbone[backbone_name][indices]

    output_long_csv = (
        args.output_dir / f"cka_{args.ensemble_name}_{args.dataset}_{args.split}_summary.csv"
    )
    output_matrix_csv = (
        args.output_dir / f"cka_{args.ensemble_name}_{args.dataset}_{args.split}_matrix.csv"
    )
    fieldnames = ["ensemble_name", "dataset", "split", "backbone_a", "backbone_b", "cka"]

    cka_matrix = {}
    print("\nCalculando CKA par-a-par...")
    for backbone_a, backbone_b in combinations(backbone_names, 2):
        cka_value = linear_cka(
            features_by_backbone[backbone_a],
            features_by_backbone[backbone_b],
        )
        key = tuple(sorted((backbone_a, backbone_b)))
        cka_matrix[key] = cka_value

        print(f"  CKA({backbone_a}, {backbone_b}) = {cka_value:.4f}")
        append_long_row(
            output_long_csv,
            {
                "ensemble_name": args.ensemble_name,
                "dataset": args.dataset,
                "split": args.split,
                "backbone_a": backbone_a,
                "backbone_b": backbone_b,
                "cka": cka_value,
            },
            fieldnames,
        )

    write_matrix_csv(output_matrix_csv, backbone_names, cka_matrix)

    all_values = list(cka_matrix.values())
    print(f"\nCKA medio entre todos os pares: {sum(all_values)/len(all_values):.4f}")
    print(f"CKA minimo (par mais diverso): {min(all_values):.4f}")
    print(f"CKA maximo (par mais redundante): {max(all_values):.4f}")
    print(f"\nResumo (long format) salvo em: {output_long_csv}")
    print(f"Matriz (wide format) salva em: {output_matrix_csv}")


if __name__ == "__main__":
    main()