"""
run_multiseed_criteria_comparison.py

Orquestra a comparacao final entre os tres criterios de selecao de ensemble
(all_axes, pretraining_first, pretrain_only) cruzados com os dois tipos de
fusao (direct, projected), em K=9, nos dois regimes (full, 10-shot), com
multiplas seeds de treino para verificar significancia estatistica.

Logica geral, replicando o padrao ja usado em scripts como
run_ablation_diversity_axes.py e run_pretraining_first_ensembles.py:

1. Carrega/constroi a lista de backbones de cada criterio (K=9), restrita ao
   pool leve top-80 mais rapido (mesmo pool usado em todo o projeto).
2. Garante que as features de cada backbone envolvido estejam extraidas para
   os quatro datasets (cifar10, gtsrb, flowers102, eurosat_rgb), pulando
   backbones cujas features train/val/test ja existem em disco.
3. Para cada (criterio, fusao, regime, dataset, seed), treina o fusion model
   via train_projected_global_probe_offline.run_for_dataset e salva uma linha
   de resultado em um CSV de resumo, com logica de resume (pula combinacoes
   ja completas).

IMPORTANTE sobre seeds: a seed afeta APENAS o treino do fusion model
(inicializacao de pesos, shuffle do DataLoader, e a escolha das amostras de
treino no regime 10-shot via select_samples_per_class_indices). A selecao dos
backbones por cada criterio guloso e deterministica e NAO depende da seed --
os backbones de um dado criterio sao os mesmos nas 3 seeds.
"""

import argparse
import csv
import sys
from argparse import Namespace
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_features import run_dataset_extraction
from scripts.train_projected_global_probe_offline import run_for_dataset
from src.dataset.registry import SUPPORTED_DATASETS
from src.utils.diverse_ensemble import BackboneMetadata, candidate_score
from src.utils.feature_paths import build_single_feature_stem


# ---------------------------------------------------------------------------
# Configuracao padrao
# ---------------------------------------------------------------------------

DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_PRETRAINING_FIRST_JSON = Path(
    "Paths/vibes_backbone_selection/diverse_ensembles_pretraining_first/diverse_ensembles.json"
)
DEFAULT_OUTPUT_CSV = Path("multiseed_criteria_comparison_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
FEATURES_DIR = Path("features")

K = 9
CANDIDATE_POOL_SIZE = 80
SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
FUSION_TYPES = ("direct", "projected")
CRITERIA = ("all_axes", "pretraining_first", "pretrain_only")

FIELDNAMES = [
    "criterion",
    "fusion_type",
    "dataset",
    "regime",
    "seed",
    "ensemble_name",
    "run_name",
    "test_acc",
    "f1_macro",
    "f1_weighted",
]


# ---------------------------------------------------------------------------
# Argumentos de linha de comando
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compara all_axes, pretraining_first e pretrain_only (K=9), cada um com "
            "fusao direct e projected, em full e 10-shot, com 3 seeds de treino."
        )
    )
    parser.add_argument("--pool-csv", type=Path, default=DEFAULT_POOL_CSV)
    parser.add_argument(
        "--pretraining-first-json",
        type=Path,
        default=DEFAULT_PRETRAINING_FIRST_JSON,
        help="JSON ja existente com os ensembles pretraining_first (gerado previamente).",
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--candidate-pool-size", type=int, default=CANDIDATE_POOL_SIZE)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument(
        "--criteria",
        nargs="+",
        choices=CRITERIA,
        default=list(CRITERIA),
    )
    parser.add_argument(
        "--fusion-types",
        nargs="+",
        choices=FUSION_TYPES,
        default=list(FUSION_TYPES),
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=[regime for regime, _ in REGIMES],
        default=[regime for regime, _ in REGIMES],
    )
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--final-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--force-feature-extraction", action="store_true")
    parser.add_argument("--compile-feature-backbones", action="store_true")
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument("--skip-feature-finite-check", action="store_true")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Carregamento do pool e construcao dos criterios de selecao
# ---------------------------------------------------------------------------

def load_lightweight_pool(pool_csv: Path):
    with open(pool_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Candidate pool is empty: {pool_csv}")

    required_columns = {
        "model_name",
        "family",
        "architecture_group",
        "pretraining_group",
        "avg_family_time_seconds",
        "max_family_time_seconds",
        "avg_test_acc_report",
        "families_available_list",
    }
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(f"{pool_csv} is missing columns: {sorted(missing_columns)}")

    return rows


def restrict_to_lightweight_pool(pool_rows: list[dict], candidate_pool_size: int):
    """
    Ordena por tempo medio (depois maximo, depois nome) e corta para os N
    candidatos mais rapidos. Este e o pool B_light usado em TODO o projeto --
    e o mesmo corte aplicado em build_diverse_ensembles.py.
    """
    sorted_rows = sorted(
        pool_rows,
        key=lambda row: (
            float(row["avg_family_time_seconds"]),
            float(row["max_family_time_seconds"]),
            row["model_name"],
        ),
    )
    return sorted_rows[:candidate_pool_size]


def row_to_metadata(row: dict) -> BackboneMetadata:
    return BackboneMetadata(
        model_name=row["model_name"],
        family=row["family"],
        architecture_group=row["architecture_group"],
        pretraining_group=row["pretraining_group"],
        avg_time_seconds=float(row["avg_family_time_seconds"]),
        max_time_seconds=float(row["max_family_time_seconds"]),
        avg_test_acc_report=float(row["avg_test_acc_report"]),
        families_available=(
            tuple(row["families_available_list"].split("|"))
            if row["families_available_list"]
            else tuple()
        ),
    )


def candidate_score_pretrain_only(selected: list[BackboneMetadata], candidate: BackboneMetadata):
    """
    Score considerando APENAS diversidade de pretraining_group. Ignora
    completamente architecture_group e family. Mesma logica usada para gerar
    pretraining_only_ensemble_9_backbones (validado anteriormente).
    """
    seen_pretraining_groups = {member.pretraining_group for member in selected}
    is_new_pretraining_group = candidate.pretraining_group not in seen_pretraining_groups
    repeat_count = sum(
        1 for member in selected if member.pretraining_group == candidate.pretraining_group
    )
    return (
        0 if is_new_pretraining_group else 1,
        repeat_count,
        candidate.avg_time_seconds,
        candidate.max_time_seconds,
        candidate.model_name,
    )


def build_greedy_order(pool_rows_restricted: list[dict], k: int, score_fn):
    """
    Constroi a ordem gulosa cumulativa de tamanho k a partir do pool JA
    restrito ao top-N mais rapido, usando a funcao de score fornecida.
    Deterministico: nao depende de seed.
    """
    candidates = [row_to_metadata(row) for row in pool_rows_restricted]
    selected: list[BackboneMetadata] = []
    remaining = candidates[:]

    while remaining and len(selected) < k:
        best = min(remaining, key=lambda item: score_fn(selected, item))
        selected.append(best)
        remaining = [item for item in remaining if item.model_name != best.model_name]

    return [item.model_name for item in selected]


def load_pretraining_first_backbones(json_path: Path, k: int) -> list[str]:
    """
    Le o JSON ja existente de ensembles pretraining_first e retorna a lista de
    backbones do ensemble de tamanho k.
    """
    import json

    with open(json_path, encoding="utf-8") as f:
        ensembles = json.load(f)

    for ensemble in ensembles:
        if int(ensemble["size"]) == k:
            return ensemble["backbone_names"]

    available_sizes = sorted(int(e["size"]) for e in ensembles)
    raise ValueError(
        f"Nenhum ensemble pretraining_first de tamanho {k} encontrado em {json_path}. "
        f"Tamanhos disponiveis: {available_sizes}"
    )


def build_all_criteria_backbones(args) -> dict[str, list[str]]:
    """
    Retorna um dict {criterion_name: [backbone_names]} com exatamente os
    backbones de cada criterio, todos com tamanho K=args.k, todos restritos ao
    pool leve top-N mais rapido.
    """
    pool_rows = load_lightweight_pool(args.pool_csv)
    pool_restricted = restrict_to_lightweight_pool(pool_rows, args.candidate_pool_size)

    if len(pool_restricted) < args.k:
        raise ValueError(
            f"O pool restrito tem {len(pool_restricted)} candidatos, "
            f"mas K={args.k} foi solicitado."
        )

    backbones_by_criterion: dict[str, list[str]] = {}

    if "all_axes" in args.criteria:
        backbones_by_criterion["all_axes"] = build_greedy_order(
            pool_restricted, args.k, candidate_score
        )

    if "pretrain_only" in args.criteria:
        backbones_by_criterion["pretrain_only"] = build_greedy_order(
            pool_restricted, args.k, candidate_score_pretrain_only
        )

    if "pretraining_first" in args.criteria:
        backbones_by_criterion["pretraining_first"] = load_pretraining_first_backbones(
            args.pretraining_first_json, args.k
        )

    return backbones_by_criterion


# ---------------------------------------------------------------------------
# Extracao de features (pula o que ja existe)
# ---------------------------------------------------------------------------

def split_feature_paths(dataset_name: str, backbone_name: str):
    stem = build_single_feature_stem(dataset_name, backbone_name)
    return [
        FEATURES_DIR / f"features_{stem}_{split}.pt" for split in ("train", "val", "test")
    ] + [
        FEATURES_DIR / f"labels_{stem}_{split}.pt" for split in ("train", "val", "test")
    ]


def features_are_available(dataset_name: str, backbone_name: str) -> bool:
    return all(
        path.exists() and path.stat().st_size > 0
        for path in split_feature_paths(dataset_name, backbone_name)
    )


def ensure_features(args, backbones_by_criterion: dict[str, list[str]]):
    """
    Extrai features apenas para os backbones que ainda nao tem features
    salvas em disco para um dado dataset. Une os backbones de todos os
    criterios antes de checar, para nao extrair o mesmo backbone duas vezes
    quando ele aparece em mais de um criterio (ex.: xcit_nano_12_p16_384
    aparece em todos os tres).
    """
    if args.skip_feature_extraction:
        print("Extracao de features pulada por --skip-feature-extraction.")
        return

    unique_backbones = sorted(
        {backbone for backbones in backbones_by_criterion.values() for backbone in backbones}
    )

    print(f"\nTotal de backbones unicos entre todos os criterios: {len(unique_backbones)}")

    for dataset_name in args.datasets:
        pending = [
            backbone_name
            for backbone_name in unique_backbones
            if args.force_feature_extraction or not features_are_available(dataset_name, backbone_name)
        ]
        ready = [b for b in unique_backbones if b not in pending]

        print(f"\n[{dataset_name}] backbones ja extraidos e reaproveitados: {len(ready)}")
        for name in ready:
            print(f"  - {name}")

        if not pending:
            print(f"[{dataset_name}] nenhum backbone novo precisa ser extraido.")
            continue

        print(f"[{dataset_name}] backbones que serao extraidos agora: {len(pending)}")
        for name in pending:
            print(f"  - {name}")

        for backbone_name in pending:
            extraction_args = Namespace(
                backbone_name=backbone_name,
                dataset=dataset_name,
                datasets=None,
                all_rgb_datasets=False,
                data_root=None,
                use_codecarbon=args.use_codecarbon,
                compile=args.compile_feature_backbones,
                splits=["train", "val", "test"],
                force=args.force_feature_extraction,
                batch_size=args.feature_batch_size,
            )
            run_dataset_extraction(extraction_args, dataset_name)


# ---------------------------------------------------------------------------
# Treino do fusion model
# ---------------------------------------------------------------------------

def selected_regimes(args):
    regime_map = dict(REGIMES)
    return [(name, regime_map[name]) for name in args.regimes]


def make_training_args(args, fusion_type: str, seed: int, train_samples_per_class: int) -> Namespace:
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type=fusion_type,
        proj_dim=args.proj_dim if fusion_type == "projected" else 0,
        hidden_dim=args.hidden_dim,
        final_hidden_dim=args.final_hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=seed,
        use_codecarbon=args.use_codecarbon,
        device=args.device,
        train_samples_per_class=train_samples_per_class,
        skip_feature_finite_check=args.skip_feature_finite_check,
    )


# ---------------------------------------------------------------------------
# CSV de resultados com logica de resume
# ---------------------------------------------------------------------------

def row_key(row: dict):
    return (
        row["criterion"],
        row["fusion_type"],
        row["dataset"],
        row["regime"],
        str(row["seed"]),
    )


def load_existing_rows(output_csv: Path) -> list[dict]:
    if not output_csv.exists():
        return []

    with open(output_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if rows:
        missing = set(FIELDNAMES) - set(rows[0])
        if missing:
            raise ValueError(f"{output_csv} esta faltando colunas de resume: {sorted(missing)}")

    return rows


def append_summary_row(output_csv: Path, row: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------

def run(args):
    backbones_by_criterion = build_all_criteria_backbones(args)

    print("\n" + "=" * 70)
    print("Backbones selecionados por criterio (K={}):".format(args.k))
    print("=" * 70)
    for criterion_name, backbone_names in backbones_by_criterion.items():
        print(f"\n[{criterion_name}]")
        for name in backbone_names:
            print(f"  - {name}")

    ensure_features(args, backbones_by_criterion)

    existing_rows = load_existing_rows(args.output_csv)
    completed_keys = {row_key(row) for row in existing_rows}
    if existing_rows:
        print(
            f"\nResume habilitado: {len(completed_keys)} combinacoes ja completas "
            f"encontradas em {args.output_csv}."
        )

    regimes = selected_regimes(args)
    total_combos = (
        len(backbones_by_criterion)
        * len(args.fusion_types)
        * len(regimes)
        * len(args.datasets)
        * len(args.seeds)
    )
    print(f"\nTotal de combinacoes (criterio x fusao x regime x dataset x seed): {total_combos}")

    print("\n" + "=" * 70)
    print("Fase de treino")
    print("=" * 70)

    for criterion_name, backbone_names in backbones_by_criterion.items():
        ensemble_name = f"{criterion_name}_k{args.k}"

        for fusion_type, (regime, train_samples_per_class), seed in product(
            args.fusion_types, regimes, args.seeds
        ):
            training_args = make_training_args(args, fusion_type, seed, train_samples_per_class)

            for dataset_name in args.datasets:
                expected_key = (criterion_name, fusion_type, dataset_name, regime, str(seed))
                if expected_key in completed_keys:
                    print(
                        "Pulando combinacao ja completa: "
                        f"criterion={criterion_name}, fusion={fusion_type}, "
                        f"dataset={dataset_name}, regime={regime}, seed={seed}"
                    )
                    continue

                result = run_for_dataset(
                    training_args, dataset_name, backbone_names, ensemble_name
                )
                row = {
                    "criterion": criterion_name,
                    "fusion_type": fusion_type,
                    "dataset": dataset_name,
                    "regime": regime,
                    "seed": seed,
                    "ensemble_name": ensemble_name,
                    "run_name": result["run_name"],
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                }
                append_summary_row(args.output_csv, row)
                completed_keys.add(row_key(row))

    print(f"\nResumo final salvo em: {args.output_csv}")


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()