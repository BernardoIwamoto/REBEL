"""
Script auxiliar de auditoria (Tarefa 7 da revisao WACV) -- nao faz parte do
pipeline original do paper.

Amostra mais 5 ensembles aleatorios (sample_seed 5-9), usando EXATAMENTE a
mesma funcao de amostragem (select_random) e o mesmo pool fixo B_light
(snapshot) usados para gerar os sample_seeds 0-4 ja existentes em
ablation_diversity_strategy_v3_direct_summary.csv, para chegar a 10 sorteios
aleatorios independentes no total.

Atualizacao: os 5 sorteios novos agora tambem rodam com 3 seeds de treino (42, 123, 7).
Historico: a 1a versao usava so 1 seed (42) por sorteio, com a seguinte simplificacao: usa apenas 1 seed de
treino (42) por sorteio, em vez de 3, para controlar custo computacional. Os
5 sorteios ja existentes (seeds 0-4) usam 3 seeds de treino cada; os 5 novos
(seeds 5-9) usam 1 seed de treino cada. Essa assimetria fica documentada no
relatorio.
"""
import csv
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ablation_diversity_strategy import (
    load_lightweight_pool_fixed,
    select_random,
    ensure_features,
)
from scripts.train_projected_global_probe_offline import run_for_dataset

POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
SNAPSHOT_JSON = Path("Paths/vibes_backbone_selection/b_light_snapshot.json")
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
K = 9
LIGHTWEIGHT_POOL_SIZE = 80
NEW_SAMPLE_SEEDS = (5, 6, 7, 8, 9)
TRAIN_SEEDS = (42, 123, 7)
OUTPUT_CSV = Path("task7_random_extra_seeds_summary.csv")
FIELDNAMES = ["strategy", "dataset", "regime", "sample_seed", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def make_training_args(train_seed):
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
        train_samples_per_class=0,  # regime full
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
    args_for_pool = Namespace(
        pool_csv=POOL_CSV,
        snapshot_json=SNAPSHOT_JSON,
        lightweight_pool_size=LIGHTWEIGHT_POOL_SIZE,
    )
    lightweight_pool = load_lightweight_pool_fixed(args_for_pool)
    print(f"B_light pool size: {len(lightweight_pool)}")

    strategy_specs = []
    for sample_seed in NEW_SAMPLE_SEEDS:
        backbones = select_random(lightweight_pool, K, sample_seed)
        strategy_specs.append((sample_seed, backbones))
        print(f"sample_seed={sample_seed}: {', '.join(backbones)}")

    args_for_features = Namespace(
        use_codecarbon=False,
        compile_feature_backbones=False,
        force_feature_extraction=False,
        skip_feature_extraction=False,  # extrai automaticamente se faltar
        feature_batch_size=32,
    )
    all_backbones = sorted({b for _, backbones in strategy_specs for b in backbones})
    strategy_specs_for_extraction = [("Random", seed, backbones) for seed, backbones in strategy_specs]
    ensure_features(args_for_features, DATASETS, strategy_specs_for_extraction)

    done = set()
    if OUTPUT_CSV.exists():
        with open(OUTPUT_CSV, newline="", encoding="utf-8") as fh:
            done = {(r["sample_seed"], r["dataset"], r["train_seed"]) for r in csv.DictReader(fh)}
    for train_seed in TRAIN_SEEDS:
        training_args = make_training_args(train_seed)
        for sample_seed, backbones in strategy_specs:
            ensemble_name = f"task7_random_extra_k{K}_sampleseed{sample_seed}"
            for dataset_name in DATASETS:
                if (str(sample_seed), dataset_name, str(train_seed)) in done:
                    continue
                print(f"=== sample_seed={sample_seed} dataset={dataset_name} train_seed={train_seed} ===")
                result = run_for_dataset(training_args, dataset_name, backbones, ensemble_name)
                append_row({
                    "strategy": "Random",
                    "dataset": dataset_name,
                    "regime": "full",
                    "sample_seed": sample_seed,
                    "train_seed": train_seed,
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                })
                print(f"test_acc={result['test_acc']:.4f}")

    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
