import argparse
import csv
import json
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
from src.utils.diverse_ensemble import BackboneMetadata, candidate_score_additive
from src.utils.feature_paths import build_single_feature_stem


DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_SNAPSHOT_JSON = Path("Paths/vibes_backbone_selection/b_light_snapshot.json")
DEFAULT_OUTPUT_CSV = Path("ablation_diversity_axis_v3_direct_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
FEATURES_DIR = Path("features")
K = 9
CANDIDATE_POOL_SIZE = 80  # NOVO: restricao a B_light, antes ausente neste script
DEFAULT_SEEDS = (42, 123, 7)  # NOVO: multiplas seeds, antes apenas uma
REGIMES = (("full", 0), ("10-shot", 10))

FIELDNAMES = ["axis", "dataset", "regime", "seed", "test_acc", "f1_macro", "f1_weighted"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run single-axis diversity ablations for K=9 lightweight ensembles (pool restricted, direct fusion)."
    )
    parser.add_argument("--pool-csv", type=Path, default=DEFAULT_POOL_CSV)
    parser.add_argument(
        "--snapshot-json",
        type=Path,
        default=DEFAULT_SNAPSHOT_JSON,
        help=(
            "JSON com a lista FIXA de B_light (gerado por snapshot_lightweight_pool.py). "
            "Se existir, e usado em vez de recalcular o top-N do pool-csv."
        ),
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=CANDIDATE_POOL_SIZE,
        help="Tamanho de B_light: quantidade de candidatos mais rapidos considerados antes de aplicar diversidade.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--final-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=[regime for regime, _ in REGIMES],
        default=[regime for regime, _ in REGIMES],
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--force-feature-extraction", action="store_true")
    parser.add_argument("--compile-feature-backbones", action="store_true")
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument("--skip-feature-finite-check", action="store_true")
    return parser.parse_args()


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
    NOVO: restringe o pool aos N mais rapidos (B_light) ANTES de aplicar
    qualquer criterio de diversidade.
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


def load_lightweight_pool_fixed(args):
    """
    Carrega B_light de forma DETERMINISTICA entre execucoes: prefere o
    snapshot fixo (se existir) sobre recalcular do pool-csv, garantindo
    que all_axes/arch_only/pretrain_only/family_only sejam comparados
    contra exatamente o mesmo conjunto de candidatos usado por
    Greedy-Fast e Random no script de strategy.
    """
    if args.snapshot_json.exists():
        with open(args.snapshot_json, encoding="utf-8") as f:
            snapshot = json.load(f)
        print(
            f"Usando snapshot FIXO de B_light: {args.snapshot_json} "
            f"({len(snapshot['rows'])} candidatos)."
        )
        if int(snapshot["candidate_pool_size"]) != args.candidate_pool_size:
            raise ValueError(
                f"Snapshot tem candidate_pool_size={snapshot['candidate_pool_size']}, "
                f"mas --candidate-pool-size={args.candidate_pool_size} foi solicitado."
            )
        return snapshot["rows"]

    print(
        "AVISO: nenhum snapshot fixo encontrado em "
        f"{args.snapshot_json}. Recalculando B_light a partir de "
        f"{args.pool_csv}. Recomenda-se rodar "
        "scripts/snapshot_lightweight_pool.py primeiro."
    )
    pool_rows = load_lightweight_pool(args.pool_csv)
    return restrict_to_lightweight_pool(pool_rows, args.candidate_pool_size)


def row_to_metadata(row: dict):
    return BackboneMetadata(
        model_name=row["model_name"],
        family=row["family"],
        architecture_group=row["architecture_group"],
        pretraining_group=row["pretraining_group"],
        avg_time_seconds=float(row["avg_family_time_seconds"]),
        max_time_seconds=float(row["max_family_time_seconds"]),
        avg_test_acc_report=float(row["avg_test_acc_report"]),
        families_available=tuple(row["families_available_list"].split("|")) if row["families_available_list"] else tuple(),
    )


def select_all_axes(pool_rows_restricted: list[dict], k: int):
    """Recebe o pool JA restrito (B_light), nao o pool completo."""
    remaining = [row_to_metadata(row) for row in pool_rows_restricted]
    selected: list[BackboneMetadata] = []

    while remaining and len(selected) < k:
        candidate = min(remaining, key=lambda item: candidate_score_additive(selected, item))
        selected.append(candidate)
        remaining = [item for item in remaining if item.model_name != candidate.model_name]

    return [item.model_name for item in selected]


def select_single_axis(pool_rows_restricted: list[dict], k: int, axis: str):
    """Recebe o pool JA restrito (B_light), nao o pool completo."""
    rows = sorted(
        pool_rows_restricted,
        key=lambda row: (
            float(row["avg_family_time_seconds"]),
            float(row["max_family_time_seconds"]),
            row["model_name"],
        ),
    )
    selected = []
    remaining = rows[:]

    while remaining and len(selected) < k:
        existing_values = [row[axis] for row in selected]

        def score(row):
            value = row[axis]
            repeat_count = sum(existing_value == value for existing_value in existing_values)
            return (
                1 if value in existing_values else 0,
                repeat_count,
                float(row["avg_family_time_seconds"]),
                float(row["max_family_time_seconds"]),
                row["model_name"],
            )

        candidate = min(remaining, key=score)
        selected.append(candidate)
        remaining = [row for row in remaining if row["model_name"] != candidate["model_name"]]

    return [row["model_name"] for row in selected]


def require_pool_size(pool_rows: list[dict], k: int):
    if len(pool_rows) < k:
        raise ValueError(f"Candidate pool has {len(pool_rows)} models, but K={k} was requested.")


def split_feature_paths(dataset_name: str, backbone_name: str):
    stem = build_single_feature_stem(dataset_name, backbone_name)
    return [
        FEATURES_DIR / f"features_{stem}_{split}.pt" for split in ("train", "val", "test")
    ] + [
        FEATURES_DIR / f"labels_{stem}_{split}.pt" for split in ("train", "val", "test")
    ]


def features_are_available(dataset_name: str, backbone_name: str):
    return all(path.exists() and path.stat().st_size > 0 for path in split_feature_paths(dataset_name, backbone_name))


def ensure_features(args, strategy_specs: list[tuple[str, list[str]]]):
    if args.skip_feature_extraction:
        return

    unique_backbones = sorted({backbone for _, backbones in strategy_specs for backbone in backbones})
    for dataset_name in args.datasets:
        for backbone_name in unique_backbones:
            if not args.force_feature_extraction and features_are_available(dataset_name, backbone_name):
                continue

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


def selected_regimes(args):
    regime_map = dict(REGIMES)
    return [(name, regime_map[name]) for name in args.regimes]


def make_training_args(args, seed: int, train_samples_per_class: int):
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type="direct",  # CORRIGIDO: era "projected"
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


def append_ablation_row(output_csv: Path, row: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def row_key(row: dict):
    return (row["axis"], row["dataset"], row["regime"], str(row["seed"]))


def load_existing_rows(output_csv: Path):
    if not output_csv.exists():
        return []

    with open(output_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if rows:
        missing = set(FIELDNAMES) - set(rows[0])
        if missing:
            raise ValueError(f"{output_csv} is missing resume columns: {sorted(missing)}")

    return rows


def run(args):
    # CORRECAO CRITICA: usa snapshot fixo se disponivel, garantindo o
    # MESMO B_light usado por Greedy-Fast/Random no script de strategy.
    pool_restricted = load_lightweight_pool_fixed(args)
    require_pool_size(pool_restricted, args.k)

    print(
        f"Pool restrito a B_light: {len(pool_restricted)} candidatos."
    )

    strategy_specs = [
        ("all_axes", select_all_axes(pool_restricted, args.k)),
        ("arch_only", select_single_axis(pool_restricted, args.k, "architecture_group")),
        ("pretrain_only", select_single_axis(pool_restricted, args.k, "pretraining_group")),
        ("family_only", select_single_axis(pool_restricted, args.k, "family")),
    ]

    print("\nDiversity-axis ablation selections (B_light-restricted, direct fusion):")
    for axis_name, backbone_names in strategy_specs:
        print(f"- {axis_name}: {', '.join(backbone_names)}")

    existing_rows = load_existing_rows(args.output_csv)
    completed_keys = {row_key(row) for row in existing_rows}
    if existing_rows:
        print(
            f"\nDiversity-axis resume enabled: found {len(completed_keys)} completed rows "
            f"in {args.output_csv}."
        )

    ensure_features(args, strategy_specs)

    regimes = selected_regimes(args)
    total_combos = len(strategy_specs) * len(regimes) * len(args.datasets) * len(args.seeds)
    print(f"\nTotal de combinacoes (axis x regime x dataset x seed): {total_combos}")

    for axis_name, backbone_names in strategy_specs:
        ensemble_name = f"ablation_{axis_name}_k{args.k}_v3direct"

        for (regime, train_samples_per_class), seed in product(regimes, args.seeds):
            training_args = make_training_args(args, seed, train_samples_per_class)

            for dataset_name in args.datasets:
                expected_key = (axis_name, dataset_name, regime, str(seed))
                if expected_key in completed_keys:
                    print(
                        "Skipping completed diversity-axis run: "
                        f"axis={axis_name}, dataset={dataset_name}, regime={regime}, seed={seed}"
                    )
                    continue

                result = run_for_dataset(training_args, dataset_name, backbone_names, ensemble_name)
                row = {
                    "axis": axis_name,
                    "dataset": dataset_name,
                    "regime": regime,
                    "seed": seed,
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                }
                append_ablation_row(args.output_csv, row)
                completed_keys.add(row_key(row))

    print(f"\nAblation summary saved to: {args.output_csv}")


def main():
    run(parse_args())


if __name__ == "__main__":
    main()