"""
run_axis_reduction_experiment.py

Experimento adicional solicitado em resposta ao comentario do professor
(Joris Guerin): ele observou que `architecture_group` e `family` podem
carregar informacao redundante, e sugeriu testar um criterio com apenas
duas dimensoes de diversidade (architecture + pretraining), removendo
`family` inteiramente -- nao apenas como prioridade mais baixa, mas
removendo-o por completo do criterio de score.

Este script compara tres criterios de selecao, todos K=9, todos
restritos ao mesmo pool leve (top-80 mais rapido), todos avaliados com
fusao direct concat (a fusao vencedora confirmada no experimento
anterior), em full dataset e 10-shot, com 3 seeds de treino (42, 123, 7):

1. all_axes        -- arquitetura -> pretraining -> family -> tempo
                       (criterio atual do paper, 3 eixos)
2. arch_pretrain    -- arquitetura -> pretraining -> tempo
                       (novo: 2 eixos, family removido completamente)
3. pretrain_only    -- apenas pretraining -> tempo
                       (ja testado antes, incluido aqui para comparacao
                       direta sob as mesmas condicoes deste experimento)

IMPORTANTE sobre seeds: a seed afeta apenas o treino do fusion model
(inicializacao de pesos, shuffle do DataLoader, selecao das amostras de
treino no regime 10-shot). A construcao gulosa de cada criterio e
deterministica e identica nas 3 seeds.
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
from src.utils.diverse_ensemble import (
    BackboneMetadata,
    candidate_score,
    candidate_score_pretraining_only,
)
from src.utils.feature_paths import build_single_feature_stem


# ---------------------------------------------------------------------------
# Configuracao padrao
# ---------------------------------------------------------------------------

DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_OUTPUT_CSV = Path("axis_reduction_experiment_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
FEATURES_DIR = Path("features")

K = 9
CANDIDATE_POOL_SIZE = 80
SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
CRITERIA = ("all_axes", "arch_pretrain", "pretrain_only")

# NOTA: all_axes e pretrain_only, nesta MESMA configuracao exata (pool top-80,
# fusao direct, seeds 42/123/7, K=9), ja foram rodados anteriormente. Como a
# selecao gulosa e deterministica e nada na configuracao mudou, rodar de novo
# produziria os mesmos backbones e os mesmos resultados (a menos de ruido de
# hardware/nao-determinismo de GPU, ja contemplado no desvio padrao observado).
# Por isso o default abaixo roda APENAS o criterio genuinamente novo
# (arch_pretrain). Os outros dois ficam disponiveis via --criteria para quem
# quiser reproduzir do zero ou conferir consistencia.
DEFAULT_CRITERIA = ("arch_pretrain",)

FIELDNAMES = [
    "criterion",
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
# Nova funcao de score: architecture + pretraining, SEM family
# ---------------------------------------------------------------------------

def candidate_score_arch_pretrain(
    existing: list[BackboneMetadata], candidate: BackboneMetadata
) -> tuple[int, int, int, int, float, float, str]:
    """
    Score de diversidade considerando APENAS architecture_group e
    pretraining_group, nesta ordem de prioridade. `family` nao aparece
    em nenhuma posicao da tupla -- removido por completo, nao apenas
    deprioritizado. Isto responde diretamente a observacao de que
    architecture_group e family podem carregar informacao redundante.

    Prioriza, em ordem:
      1. arquitetura nunca vista
      2. menor repeticao de arquitetura
      3. pretraining nunca visto
      4. menor repeticao de pretraining
      5. tempo medio (tiebreaker)
      6. tempo maximo (tiebreaker final)
      7. nome do modelo (desempate deterministico)
    """
    if not existing:
        return (0, 0, 0, 0, candidate.avg_time_seconds, candidate.max_time_seconds, candidate.model_name)

    architecture_groups = [item.architecture_group for item in existing]
    pretraining_groups = [item.pretraining_group for item in existing]

    architecture_seen = candidate.architecture_group in architecture_groups
    pretraining_seen = candidate.pretraining_group in pretraining_groups

    architecture_repeat_count = sum(
        group == candidate.architecture_group for group in architecture_groups
    )
    pretraining_repeat_count = sum(
        group == candidate.pretraining_group for group in pretraining_groups
    )

    return (
        1 if architecture_seen else 0,
        architecture_repeat_count,
        1 if pretraining_seen else 0,
        pretraining_repeat_count,
        candidate.avg_time_seconds,
        candidate.max_time_seconds,
        candidate.model_name,
    )


# ---------------------------------------------------------------------------
# Argumentos de linha de comando
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compara all_axes (3 eixos), arch_pretrain (2 eixos, sem family) e "
            "pretrain_only (1 eixo), K=9, fusao direct concat, 3 seeds, full e 10-shot."
        )
    )
    parser.add_argument("--pool-csv", type=Path, default=DEFAULT_POOL_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--candidate-pool-size", type=int, default=CANDIDATE_POOL_SIZE)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--criteria", nargs="+", choices=CRITERIA, default=list(DEFAULT_CRITERIA))
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=[regime for regime, _ in REGIMES],
        default=[regime for regime, _ in REGIMES],
    )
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
    candidatos mais rapidos. ESTE E O CORTE CRITICO QUE FALTAVA NO SCRIPT
    DE ABLATION DE EIXOS ANTERIOR -- aplicado aqui antes de qualquer
    funcao de score, garantindo que os tres criterios operem exatamente
    sobre o mesmo B_light de 80 candidatos.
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


def build_greedy_order(pool_rows_restricted: list[dict], k: int, score_fn):
    """
    Constroi a ordem gulosa cumulativa de tamanho k a partir do pool JA
    restrito ao top-N mais rapido. Deterministico: nao depende de seed.
    """
    candidates = [row_to_metadata(row) for row in pool_rows_restricted]
    selected: list[BackboneMetadata] = []
    remaining = candidates[:]

    while remaining and len(selected) < k:
        best = min(remaining, key=lambda item: score_fn(selected, item))
        selected.append(best)
        remaining = [item for item in remaining if item.model_name != best.model_name]

    return [item.model_name for item in selected]


def build_all_criteria_backbones(args) -> dict[str, list[str]]:
    """
    Retorna {criterion_name: [backbone_names]}, todos de tamanho K=args.k,
    todos restritos ao MESMO pool leve top-N mais rapido.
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

    if "arch_pretrain" in args.criteria:
        backbones_by_criterion["arch_pretrain"] = build_greedy_order(
            pool_restricted, args.k, candidate_score_arch_pretrain
        )

    if "pretrain_only" in args.criteria:
        backbones_by_criterion["pretrain_only"] = build_greedy_order(
            pool_restricted, args.k, candidate_score_pretraining_only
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
    if args.skip_feature_extraction:
        print("Extracao de features pulada por --skip-feature-extraction.")
        return

    unique_backbones = sorted(
        {backbone for backbones in backbones_by_criterion.values() for backbone in backbones}
    )

    print(f"\nTotal de backbones unicos entre os criterios testados: {len(unique_backbones)}")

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
# Treino do fusion model (sempre direct concat neste experimento)
# ---------------------------------------------------------------------------

def selected_regimes(args):
    regime_map = dict(REGIMES)
    return [(name, regime_map[name]) for name in args.regimes]


def make_training_args(args, seed: int, train_samples_per_class: int) -> Namespace:
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type="direct",
        proj_dim=0,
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
    return (row["criterion"], row["dataset"], row["regime"], str(row["seed"]))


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
    print(f"Backbones selecionados por criterio (K={args.k}, pool top-{args.candidate_pool_size}):")
    print("=" * 70)
    for criterion_name, backbone_names in backbones_by_criterion.items():
        print(f"\n[{criterion_name}]")
        for name in backbone_names:
            print(f"  - {name}")

    # Checagem explicita: arch_pretrain e all_axes selecionam os MESMOS
    # backbones? Sempre computamos all_axes aqui apenas para esta comparacao
    # impressa (sem treinar), mesmo que all_axes nao esteja em args.criteria --
    # isso responde diretamente a pergunta do professor sem gastar tempo de
    # treino re-rodando um criterio que ja temos resultados salvos.
    pool_rows_for_check = load_lightweight_pool(args.pool_csv)
    pool_restricted_for_check = restrict_to_lightweight_pool(pool_rows_for_check, args.candidate_pool_size)
    all_axes_backbones_for_check = build_greedy_order(
        pool_restricted_for_check, args.k, candidate_score
    )

    if "arch_pretrain" in backbones_by_criterion:
        same_selection = set(all_axes_backbones_for_check) == set(
            backbones_by_criterion["arch_pretrain"]
        )
        print(
            "\n[checagem] all_axes (3 eixos, ja rodado anteriormente) e "
            "arch_pretrain (2 eixos, novo) selecionam o MESMO conjunto de "
            f"backbones? {same_selection}"
        )
        print(f"  all_axes:      {sorted(all_axes_backbones_for_check)}")
        print(f"  arch_pretrain: {sorted(backbones_by_criterion['arch_pretrain'])}")
        if not same_selection:
            only_all_axes = set(all_axes_backbones_for_check) - set(
                backbones_by_criterion["arch_pretrain"]
            )
            only_arch_pretrain = set(backbones_by_criterion["arch_pretrain"]) - set(
                all_axes_backbones_for_check
            )
            print(f"  Apenas em all_axes: {sorted(only_all_axes)}")
            print(f"  Apenas em arch_pretrain: {sorted(only_arch_pretrain)}")

    ensure_features(args, backbones_by_criterion)

    existing_rows = load_existing_rows(args.output_csv)
    completed_keys = {row_key(row) for row in existing_rows}
    if existing_rows:
        print(
            f"\nResume habilitado: {len(completed_keys)} combinacoes ja completas "
            f"encontradas em {args.output_csv}."
        )

    regimes = selected_regimes(args)
    total_combos = len(backbones_by_criterion) * len(regimes) * len(args.datasets) * len(args.seeds)
    print(f"\nTotal de combinacoes (criterio x regime x dataset x seed): {total_combos}")

    print("\n" + "=" * 70)
    print("Fase de treino (fusao: direct concat, fixo)")
    print("=" * 70)

    for criterion_name, backbone_names in backbones_by_criterion.items():
        ensemble_name = f"{criterion_name}_k{args.k}_axisreduction"

        for (regime, train_samples_per_class), seed in product(regimes, args.seeds):
            training_args = make_training_args(args, seed, train_samples_per_class)

            for dataset_name in args.datasets:
                expected_key = (criterion_name, dataset_name, regime, str(seed))
                if expected_key in completed_keys:
                    print(
                        "Pulando combinacao ja completa: "
                        f"criterion={criterion_name}, dataset={dataset_name}, "
                        f"regime={regime}, seed={seed}"
                    )
                    continue

                result = run_for_dataset(
                    training_args, dataset_name, backbone_names, ensemble_name
                )
                row = {
                    "criterion": criterion_name,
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