"""
Script auxiliar de auditoria (Tarefas 2+3C combinadas, revisao WACV) -- nao
faz parte do pipeline original do paper.

Re-roda as 4 variantes "projected" (d_p=64,128,256,512) da Table 4 sobre o
E9 JA CORRIGIDO (bugfix in21k/in22k, ensemble_9_backbones regenerado em
Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json),
com as 3 seeds de treino (42, 123, 7) -- unificando o protocolo estatistico
com Tables 2-3, full + 10-shot, 4 datasets.

A variante "direct_concat" (d_p=0) NAO e re-rodada aqui: ela e coberta pelo
proprio scripts/run_all_axes_direct_e4_to_e10.py (ensemble_size=9), que ja
roda fusion_type="direct" sobre o mesmo E9 corrigido -- rodar de novo aqui
seria trabalho duplicado.

IMPORTANTE: qualquer resultado anterior em
ablation_projection_direct_multiseed_summary.csv (gerado antes do bugfix da
Tarefa 3C) usa o E9 ERRADO (pre-fix) e deve ser DESCARTADO, nao reaproveitado.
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
PROJ_DIMS = (64, 128, 256, 512)
OUTPUT_CSV = Path("task3d_table4_projected_multiseed_ADDITIVE_summary.csv")
FIELDNAMES = ["fusion_type", "d_p", "dataset", "regime", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def make_training_args(train_seed: int, proj_dim: int, train_samples_per_class: int):
    return Namespace(
        ensemble_json=None, ensemble_name=None, backbones=None,
        fusion_type="projected", proj_dim=proj_dim, hidden_dim=512, final_hidden_dim=512,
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
        return {(r["d_p"], r["dataset"], r["regime"], r["train_seed"]) for r in csv.DictReader(f)}


def main():
    backbones = load_ensemble_backbones(ENSEMBLE_JSON, ENSEMBLE_NAME)
    print(f"E9 corrigido: {', '.join(backbones)}")

    existing = load_existing_keys()
    for proj_dim in PROJ_DIMS:
        for train_seed in TRAIN_SEEDS:
            for regime_name, spc in REGIMES:
                for dataset_name in DATASETS:
                    key = (str(proj_dim), dataset_name, regime_name, str(train_seed))
                    if key in existing:
                        print(f"Skip (ja feito): {key}")
                        continue
                    args = make_training_args(train_seed, proj_dim, spc)
                    ensemble_run_name = f"task3c_ablation_projection_e9fixed_proj{proj_dim}"
                    print(f"\n=== proj{proj_dim} dataset={dataset_name} regime={regime_name} seed={train_seed} ===")
                    result = run_for_dataset(args, dataset_name, backbones, ensemble_run_name)
                    row = {
                        "fusion_type": "projected",
                        "d_p": proj_dim,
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
