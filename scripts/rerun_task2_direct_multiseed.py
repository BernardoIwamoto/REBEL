"""
Script auxiliar de auditoria (nao faz parte do pipeline original do paper).

Objetivo: fechar a Tarefa 2 da revisao WACV -- rodar a variante "direct
concatenation" do ensemble E9 (a mesma configuracao da linha "Direct
concatenation" da Table 4) com as MESMAS 3 seeds de treino usadas nas
Tables 2-3 (42, 123, 7), para permitir comparacao direta.

A seed 42 ja existe em ablation_projection_v2_summary.csv (nao e re-rodada
aqui). Este script roda apenas as seeds 123 e 7, nos 4 datasets, regime full,
e grava em um CSV NOVO e separado (nao sobrescreve nenhum resultado
existente).
"""
import csv
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ablation_projection import load_ensemble_backbones, ensure_features
from scripts.train_projected_global_probe_offline import run_for_dataset

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
ENSEMBLE_NAME = "ensemble_9_backbones"
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
TRAIN_SEEDS = (123, 7)
OUTPUT_CSV = Path("ablation_projection_direct_multiseed_summary.csv")
FIELDNAMES = ["fusion_type", "d_p", "dataset", "regime", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def make_training_args(train_seed: int):
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type="direct",
        proj_dim=0,
        hidden_dim=512,
        final_hidden_dim=512,
        dropout=0.2,
        batch_size=128,
        epochs=60,
        lr=1e-3,
        seed=train_seed,
        use_codecarbon=False,
        device="auto",
        train_samples_per_class=0,  # regime "full"
        skip_feature_finite_check=False,
    )


def append_row(row: dict):
    write_header = not OUTPUT_CSV.exists()
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    backbone_names = load_ensemble_backbones(ENSEMBLE_JSON, ENSEMBLE_NAME)
    print(f"Ensemble {ENSEMBLE_NAME}: {', '.join(backbone_names)}")

    args_for_features = Namespace(
        use_codecarbon=False,
        compile_feature_backbones=False,
        force_feature_extraction=False,
        skip_feature_extraction=True,
        feature_batch_size=64,
    )
    ensure_features(args_for_features, backbone_names)

    for train_seed in TRAIN_SEEDS:
        training_args = make_training_args(train_seed)
        for dataset_name in DATASETS:
            ensemble_run_name = f"task2_recheck_{ENSEMBLE_NAME}_direct_seed{train_seed}"
            print(f"\n=== dataset={dataset_name} train_seed={train_seed} fusion=direct ===")
            result = run_for_dataset(training_args, dataset_name, backbone_names, ensemble_run_name)
            row = {
                "fusion_type": "direct_concat",
                "d_p": 0,
                "dataset": dataset_name,
                "regime": "full",
                "train_seed": train_seed,
                "test_acc": result["test_acc"],
                "f1_macro": result["f1_macro"],
                "f1_weighted": result["f1_weighted"],
            }
            append_row(row)
            print(f"test_acc={result['test_acc']:.4f}")

    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
