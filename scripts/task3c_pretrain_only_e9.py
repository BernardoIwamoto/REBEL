"""
Script auxiliar de auditoria (Tarefa 3C, revisao WACV) -- nao faz parte do
pipeline original do paper.

Re-roda a linha "Pretraining only" da Table 3 (axis="pretrain_only", K=9) com
o bugfix do in21k/in22k ja aplicado em infer_pretraining_group, usando
EXATAMENTE a mesma logica de selecao de scripts/run_ablation_diversity_axes.py
(select_single_axis sobre a coluna 'pretraining_group', que ja vem corrigida
do lightweight_candidate_pool.csv regenerado).

3 seeds de treino (42, 123, 7), full + 10-shot, 4 datasets, fusao direta
(mesmo protocolo das Tables 2-3). Nao extrai features (todas ja em cache,
verificado antes de iniciar).
"""
import csv
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import run_for_dataset

POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
CANDIDATE_POOL_SIZE = 80
K = 9
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
TRAIN_SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
OUTPUT_CSV = Path("task3c_pretrain_only_e9_fixed_summary.csv")
FIELDNAMES = ["axis", "dataset", "regime", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def select_single_axis(rows, k, axis):
    rows = sorted(
        rows,
        key=lambda row: (float(row["avg_family_time_seconds"]), float(row["max_family_time_seconds"]), row["model_name"]),
    )
    selected, remaining = [], rows[:]
    while remaining and len(selected) < k:
        existing_values = [row[axis] for row in selected]

        def score(row):
            value = row[axis]
            repeat_count = sum(v == value for v in existing_values)
            return (
                1 if value in existing_values else 0,
                repeat_count,
                float(row["avg_family_time_seconds"]),
                float(row["max_family_time_seconds"]),
                row["model_name"],
            )

        candidate = min(remaining, key=score)
        selected.append(candidate)
        remaining = [r for r in remaining if r["model_name"] != candidate["model_name"]]
    return [r["model_name"] for r in selected]


def make_training_args(train_seed: int, train_samples_per_class: int):
    return Namespace(
        ensemble_json=None, ensemble_name=None, backbones=None,
        fusion_type="direct", proj_dim=0, hidden_dim=512, final_hidden_dim=512,
        dropout=0.2, batch_size=128, epochs=60, lr=1e-3, seed=train_seed,
        use_codecarbon=False, device="auto", train_samples_per_class=train_samples_per_class,
        skip_feature_finite_check=False,
    )


def append_row(row: dict):
    write_header = not OUTPUT_CSV.exists()
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def load_existing_keys():
    if not OUTPUT_CSV.exists():
        return set()
    with open(OUTPUT_CSV, newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["regime"], r["train_seed"]) for r in csv.DictReader(f)}


def main():
    with open(POOL_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows_sorted = sorted(rows, key=lambda r: (float(r["avg_family_time_seconds"]), float(r["max_family_time_seconds"]), r["model_name"]))
    pool80 = rows_sorted[:CANDIDATE_POOL_SIZE]

    backbones = select_single_axis(pool80, K, "pretraining_group")
    print(f"pretrain_only E9 (corrigido): {', '.join(backbones)}")

    existing = load_existing_keys()
    for train_seed in TRAIN_SEEDS:
        for regime_name, spc in REGIMES:
            for dataset_name in DATASETS:
                key = (dataset_name, regime_name, str(train_seed))
                if key in existing:
                    print(f"Skip (ja feito): {key}")
                    continue
                args = make_training_args(train_seed, spc)
                print(f"\n=== pretrain_only dataset={dataset_name} regime={regime_name} seed={train_seed} ===")
                result = run_for_dataset(args, dataset_name, backbones, "task3c_pretrain_only_e9_fixed")
                row = {
                    "axis": "pretrain_only",
                    "dataset": dataset_name,
                    "regime": regime_name,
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
