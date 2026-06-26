import argparse
import csv
import json
import random
import sys
from argparse import Namespace
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_ablation_diversity_axes, run_ablation_projection
from scripts.extract_features import run_dataset_extraction
from scripts.train_projected_global_probe_offline import run_for_dataset
from src.dataset.registry import SUPPORTED_DATASETS
from src.utils.feature_paths import build_single_feature_stem


DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_SNAPSHOT_JSON = Path("Paths/vibes_backbone_selection/b_light_snapshot.json")
DEFAULT_OUTPUT_CSV = Path("ablation_diversity_strategy_v3_direct_summary.csv")
DEFAULT_PROJECTION_OUTPUT_CSV = Path("ablation_projection_v2_summary.csv")
DEFAULT_AXIS_OUTPUT_CSV = Path("ablation_diversity_axis_v3_direct_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
DEFAULT_RANDOM_SEEDS = (0, 1, 2, 3, 4)
DEFAULT_TRAIN_SEEDS = (42, 123, 7)  # NOVO: seeds de treino, separadas das seeds de amostragem do Random
DEFAULT_ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
DEFAULT_ENSEMBLE_NAME = "ensemble_9_backbones"
FEATURES_DIR = Path("features")
K = 9
LIGHTWEIGHT_POOL_SIZE = 80
REGIMES = (("full", 0), ("10-shot", 10))

FIELDNAMES = ["strategy", "dataset", "regime", "sample_seed", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run Greedy-Fast and Random ensemble ablations with direct concat fusion."
        )
    )
    parser.add_argument("--pool-csv", type=Path, default=DEFAULT_POOL_CSV)
    parser.add_argument(
        "--snapshot-json",
        type=Path,
        default=DEFAULT_SNAPSHOT_JSON,
        help=(
            "JSON com a lista FIXA de B_light (gerado por snapshot_lightweight_pool.py). "
            "Se existir, e usado em vez de recalcular o top-N do pool-csv, garantindo que "
            "todas as ablations comparem estrategias sobre exatamente o mesmo conjunto de "
            "80 candidatos, mesmo que o pool-csv tenha sido regenerado entre execucoes."
        ),
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--projection-output-csv", type=Path, default=DEFAULT_PROJECTION_OUTPUT_CSV)
    parser.add_argument("--axis-output-csv", type=Path, default=DEFAULT_AXIS_OUTPUT_CSV)
    parser.add_argument("--ensemble-json", type=Path, default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument("--ensemble-name", default=DEFAULT_ENSEMBLE_NAME)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument(
        "--random-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_RANDOM_SEEDS),
        help="Seeds usadas para AMOSTRAR backbones na estrategia Random (selecao do ensemble, nao do treino).",
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_TRAIN_SEEDS),
        help="Seeds usadas para TREINAR o fusion model (inicializacao, shuffle, 10-shot sampling).",
    )
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--lightweight-pool-size", type=int, default=LIGHTWEIGHT_POOL_SIZE)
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
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--force-feature-extraction", action="store_true")
    parser.add_argument("--compile-feature-backbones", action="store_true")
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument("--skip-feature-finite-check", action="store_true")
    parser.add_argument(
        "--skip-followup-ablations",
        action="store_true",
        help="Run only the strategy ablation, without projection and diversity-axis follow-ups.",
    )
    return parser.parse_args()


def load_lightweight_pool(pool_csv: Path):
    with open(pool_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(f"Candidate pool is empty: {pool_csv}")

    required_columns = {"model_name", "avg_family_time_seconds"}
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(f"{pool_csv} is missing columns: {sorted(missing_columns)}")

    return rows


def select_greedy_fast(pool_rows: list[dict], k: int):
    return [row["model_name"] for row in pool_rows[:k]]


def select_random(pool_rows: list[dict], k: int, seed: int):
    model_names = [row["model_name"] for row in pool_rows]
    return random.Random(seed).sample(model_names, k)


def require_pool_size(pool_rows: list[dict], k: int):
    if len(pool_rows) < k:
        raise ValueError(f"Candidate pool has {len(pool_rows)} models, but K={k} was requested.")


def select_lightweight_pool(pool_rows: list[dict], pool_size: int):
    if len(pool_rows) < pool_size:
        raise ValueError(
            f"Candidate pool has {len(pool_rows)} models, but top-{pool_size} was requested."
        )
    return sorted(
        pool_rows,
        key=lambda row: (
            float(row["avg_family_time_seconds"]),
            row["model_name"],
        ),
    )[:pool_size]


def load_lightweight_pool_fixed(args):
    """
    Carrega B_light de forma DETERMINISTICA entre execucoes:
    1. Se --snapshot-json existir, usa a lista FIXA salva nele (preferido).
    2. Caso contrario, recalcula do pool-csv e AVISA explicitamente que o
       resultado pode nao ser identico a execucoes anteriores se o CSV
       tiver sido regenerado.
    """
    if args.snapshot_json.exists():
        with open(args.snapshot_json, encoding="utf-8") as f:
            snapshot = json.load(f)
        print(
            f"Usando snapshot FIXO de B_light: {args.snapshot_json} "
            f"({len(snapshot['rows'])} candidatos, gerado a partir de "
            f"{snapshot['source_csv']})."
        )
        if int(snapshot["candidate_pool_size"]) != args.lightweight_pool_size:
            raise ValueError(
                f"Snapshot tem candidate_pool_size={snapshot['candidate_pool_size']}, "
                f"mas --lightweight-pool-size={args.lightweight_pool_size} foi solicitado. "
                "Gere um novo snapshot ou ajuste o argumento."
            )
        return snapshot["rows"]

    print(
        "AVISO: nenhum snapshot fixo encontrado em "
        f"{args.snapshot_json}. Recalculando B_light a partir de "
        f"{args.pool_csv} -- isso pode produzir um pool DIFERENTE de "
        "execucoes anteriores se o CSV de pool tiver sido regenerado "
        "(tempos de extracao podem ter mudado a fronteira do top-N). "
        "Recomenda-se rodar scripts/snapshot_lightweight_pool.py primeiro."
    )
    pool_rows = load_lightweight_pool(args.pool_csv)
    return select_lightweight_pool(pool_rows, args.lightweight_pool_size)


def selected_regimes(args):
    regime_map = dict(REGIMES)
    return [(name, regime_map[name]) for name in args.regimes]


def print_and_validate_selections(
    lightweight_pool: list[dict],
    strategy_specs: list[tuple[str, int, list[str]]],
):
    lightweight_names = [row["model_name"] for row in lightweight_pool]
    lightweight_set = set(lightweight_names)

    print(f"\nB_light top-{len(lightweight_pool)} backbones:")
    for index, row in enumerate(lightweight_pool, start=1):
        print(
            f"{index:02d}. {row['model_name']} "
            f"(avg_time={float(row['avg_family_time_seconds']):.6f}s)"
        )

    print("\nAblation strategy selections:")
    outside = []
    for strategy, seed, backbone_names in strategy_specs:
        print(f"- {strategy} sample_seed={seed}: {', '.join(backbone_names)}")
        outside.extend(
            (strategy, seed, backbone)
            for backbone in backbone_names
            if backbone not in lightweight_set
        )

    if outside:
        formatted = "; ".join(
            f"{strategy} seed={seed}: {backbone}"
            for strategy, seed, backbone in outside
        )
        raise ValueError(f"Selection contains backbones outside B_light: {formatted}")

    print("Validation: all selected backbones are inside B_light.")


def split_feature_paths(dataset_name: str, backbone_name: str):
    stem = build_single_feature_stem(dataset_name, backbone_name)
    return [
        FEATURES_DIR / f"features_{stem}_{split}.pt" for split in ("train", "val", "test")
    ] + [
        FEATURES_DIR / f"labels_{stem}_{split}.pt" for split in ("train", "val", "test")
    ]


def features_are_available(dataset_name: str, backbone_name: str):
    return all(path.exists() and path.stat().st_size > 0 for path in split_feature_paths(dataset_name, backbone_name))


def ensure_features(args, datasets: list[str], strategy_specs: list[tuple[str, int, list[str]]]):
    if args.skip_feature_extraction:
        print("Feature extraction skipped by --skip-feature-extraction")
        return

    backbone_slots = [
        (strategy, seed, backbone)
        for strategy, seed, backbones in strategy_specs
        for backbone in backbones
    ]
    total_backbone_slots = len(backbone_slots)
    completed_backbones = set()

    print(
        "Feature extraction queue: "
        f"{total_backbone_slots} selected backbone slots "
        f"({len(set(backbone for _, _, backbone in backbone_slots))} unique backbones) "
        f"x {len(datasets)} datasets"
    )

    for slot_idx, (strategy, seed, backbone_name) in enumerate(backbone_slots, start=1):
        slot_label = f"[{slot_idx}/{total_backbone_slots}] {strategy} sample_seed={seed} backbone={backbone_name}"

        if backbone_name in completed_backbones:
            print(f"{slot_label} already handled in an earlier slot; checking datasets only.")

        for dataset_name in datasets:
            progress_label = f"{slot_label} dataset={dataset_name}"
            if not args.force_feature_extraction and features_are_available(dataset_name, backbone_name):
                print(f"{progress_label} - features already available, skipping extraction.")
                continue

            print(f"{progress_label} - extracting features...")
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

        completed_backbones.add(backbone_name)


def make_training_args(args, train_seed: int, train_samples_per_class: int):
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
        seed=train_seed,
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
    return (row["strategy"], row["dataset"], row["regime"], str(row["sample_seed"]), str(row["train_seed"]))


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


def run_strategy_ablation(args):
    lightweight_pool = load_lightweight_pool_fixed(args)
    require_pool_size(lightweight_pool, args.k)

    greedy_backbones = select_greedy_fast(lightweight_pool, args.k)
    strategy_specs = [("Greedy-Fast", 0, greedy_backbones)]
    for sample_seed in args.random_seeds:
        strategy_specs.append(("Random", sample_seed, select_random(lightweight_pool, args.k, sample_seed)))

    print_and_validate_selections(lightweight_pool, strategy_specs)

    existing_rows = load_existing_rows(args.output_csv)
    completed_keys = {row_key(row) for row in existing_rows}
    if existing_rows:
        print(
            f"\nResume enabled: found {len(completed_keys)} completed result rows "
            f"in {args.output_csv}."
        )

    ensure_features(args, args.datasets, strategy_specs)

    regimes = selected_regimes(args)
    total_combos = len(strategy_specs) * len(regimes) * len(args.datasets) * len(args.train_seeds)
    print(f"\nTotal de combinacoes (strategy x regime x dataset x train_seed): {total_combos}")

    for strategy, sample_seed, backbone_names in strategy_specs:
        strategy_slug = strategy.lower().replace("-", "_")
        ensemble_name = f"ablation_v3direct_{strategy_slug}_top{args.lightweight_pool_size}_k{args.k}_sampleseed{sample_seed}"

        for (regime, train_samples_per_class), train_seed in product(regimes, args.train_seeds):
            training_args = make_training_args(args, train_seed, train_samples_per_class)

            for dataset_name in args.datasets:
                expected_key = (strategy, dataset_name, regime, str(sample_seed), str(train_seed))
                if expected_key in completed_keys:
                    print(
                        "Skipping completed run: "
                        f"strategy={strategy}, dataset={dataset_name}, "
                        f"regime={regime}, sample_seed={sample_seed}, train_seed={train_seed}"
                    )
                    continue

                result = run_for_dataset(training_args, dataset_name, backbone_names, ensemble_name)
                row = {
                    "strategy": strategy,
                    "dataset": dataset_name,
                    "regime": regime,
                    "sample_seed": sample_seed,
                    "train_seed": train_seed,
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                }
                append_ablation_row(args.output_csv, row)
                completed_keys.add(row_key(row))

    print(f"\nAblation summary saved to: {args.output_csv}")


def make_axis_args(args):
    return Namespace(
        pool_csv=args.pool_csv,
        snapshot_json=args.snapshot_json,
        output_csv=args.axis_output_csv,
        datasets=args.datasets,
        k=args.k,
        candidate_pool_size=args.lightweight_pool_size,
        seeds=args.train_seeds,
        hidden_dim=args.hidden_dim,
        final_hidden_dim=args.final_hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        regimes=args.regimes,
        device=args.device,
        feature_batch_size=args.feature_batch_size,
        skip_feature_extraction=args.skip_feature_extraction,
        force_feature_extraction=args.force_feature_extraction,
        compile_feature_backbones=args.compile_feature_backbones,
        use_codecarbon=args.use_codecarbon,
        skip_feature_finite_check=args.skip_feature_finite_check,
    )


def main():
    args = parse_args()
    run_strategy_ablation(args)

    if args.skip_followup_ablations:
        print("Follow-up ablations skipped by --skip-followup-ablations.")
        return

    print("\n=== Running diversity-axis ablation (B_light-restricted, direct fusion) ===")
    run_ablation_diversity_axes.run(make_axis_args(args))

    print(
        "\n=== Projection ablation already correct from previous run "
        f"({DEFAULT_PROJECTION_OUTPUT_CSV}); not re-running. ==="
    )


if __name__ == "__main__":
    main()