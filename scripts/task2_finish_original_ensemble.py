"""
Script auxiliar de auditoria (Tarefa 2, revisao WACV) -- nao faz parte do
pipeline original do paper.

Fecha a Tarefa 2 para o ensemble OFICIAL (original, augreg_in21k na posicao
2 -- mantido apos os testes da Tarefa 3C): completa as 3 seeds de treino
(42, 123, 7) para as 5 variantes de fusao da Table 4 (direct_concat,
proj64, proj128, proj256, proj512), full + 10-shot, 4 datasets.

Reaproveita o que ja existe (nao roda de novo):
  - seed=42, todas as variantes, ambos os regimes: ja em
    ablation_projection_v2_summary.csv
  - seed=123, direct_concat, regime full: ja em
    ablation_projection_direct_multiseed_summary_OBSOLETO_prefix_ensemble.csv
    (o rotulo "OBSOLETO" estava errado -- esse dado e sobre o ensemble
    original, que e o oficial; o nome do arquivo fica como esta por
    rastreabilidade, mas o conteudo e reaproveitado aqui)

Roda so o que falta (76 combinacoes) e consolida tudo em um unico CSV novo:
  task2_table4_original_ensemble_3seed_summary.csv (120 linhas ao final:
  5 variantes x 3 seeds x 2 regimes x 4 datasets)
"""
import csv
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_ablation_projection import load_ensemble_backbones
from scripts.train_projected_global_probe_offline import run_for_dataset

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
ENSEMBLE_NAME = "ensemble_9_backbones"
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
TRAIN_SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
VARIANTS = (("direct_concat", "direct", 0), ("projected", "projected", 64), ("projected", "projected", 128),
            ("projected", "projected", 256), ("projected", "projected", 512))
OUTPUT_CSV = Path("task2_table4_original_ensemble_3seed_summary.csv")
FIELDNAMES = ["fusion_type", "d_p", "dataset", "regime", "train_seed", "test_acc", "f1_macro", "f1_weighted"]

SEED42_SOURCE = Path("ablation_projection_v2_summary.csv")
SEED123_PARTIAL_SOURCE = Path("ablation_projection_direct_multiseed_summary_OBSOLETO_prefix_ensemble.csv")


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
        return {(r["fusion_type"], r["d_p"], r["dataset"], r["regime"], r["train_seed"]) for r in csv.DictReader(f)}


def seed_up_from_existing_sources():
    """Copia pro CSV consolidado os dados de seed=42 (todas variantes) e
    seed=123 (direct_concat, regime full) que ja existem em arquivos antigos,
    se ainda nao estiverem no CSV consolidado."""
    existing = load_existing_keys()

    if SEED42_SOURCE.exists():
        with open(SEED42_SOURCE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["fusion_type"], r["d_p"], r["dataset"], r["regime"], "42")
                if key not in existing:
                    append_row({
                        "fusion_type": r["fusion_type"], "d_p": r["d_p"], "dataset": r["dataset"],
                        "regime": r["regime"], "train_seed": 42,
                        "test_acc": r["test_acc"], "f1_macro": r["f1_macro"], "f1_weighted": r["f1_weighted"],
                    })
                    existing.add(key)

    if SEED123_PARTIAL_SOURCE.exists():
        with open(SEED123_PARTIAL_SOURCE, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["fusion_type"], r["d_p"], r["dataset"], r["regime"], r["train_seed"])
                if key not in existing:
                    append_row({
                        "fusion_type": r["fusion_type"], "d_p": r["d_p"], "dataset": r["dataset"],
                        "regime": r["regime"], "train_seed": r["train_seed"],
                        "test_acc": r["test_acc"], "f1_macro": r["f1_macro"], "f1_weighted": r["f1_weighted"],
                    })
                    existing.add(key)


def make_training_args(fusion_type: str, proj_dim: int, train_seed: int, train_samples_per_class: int):
    return Namespace(
        ensemble_json=None, ensemble_name=None, backbones=None,
        fusion_type=fusion_type, proj_dim=proj_dim, hidden_dim=512, final_hidden_dim=512,
        dropout=0.2, batch_size=128, epochs=60, lr=1e-3, seed=train_seed,
        use_codecarbon=False, device="auto", train_samples_per_class=train_samples_per_class,
        skip_feature_finite_check=False,
    )


def main():
    seed_up_from_existing_sources()

    backbones = load_ensemble_backbones(ENSEMBLE_JSON, ENSEMBLE_NAME)
    print(f"E9 original (oficial): {', '.join(backbones)}")

    existing = load_existing_keys()
    for fusion_label, fusion_type, proj_dim in VARIANTS:
        for train_seed in TRAIN_SEEDS:
            for regime_name, spc in REGIMES:
                for dataset_name in DATASETS:
                    key = (fusion_label, str(proj_dim), dataset_name, regime_name, str(train_seed))
                    if key in existing:
                        print(f"Skip (ja feito): {key}")
                        continue
                    args = make_training_args(fusion_type, proj_dim, train_seed, spc)
                    ensemble_run_name = f"task2_finish_original_e9_{fusion_label}{proj_dim if proj_dim else ''}"
                    print(f"\n=== {fusion_label} d_p={proj_dim} dataset={dataset_name} regime={regime_name} seed={train_seed} ===")
                    result = run_for_dataset(args, dataset_name, backbones, ensemble_run_name)
                    row = {
                        "fusion_type": fusion_label, "d_p": proj_dim, "dataset": dataset_name,
                        "regime": regime_name, "train_seed": train_seed,
                        "test_acc": result["test_acc"], "f1_macro": result["f1_macro"], "f1_weighted": result["f1_weighted"],
                    }
                    append_row(row)
                    existing.add(key)
                    print(f"test_acc={result['test_acc']:.4f}")

    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
