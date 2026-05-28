import argparse
import csv
import random
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_features import run_dataset_extraction
from scripts.train_projected_global_probe_offline import run_for_dataset
from src.dataset.registry import SUPPORTED_DATASETS
from src.utils.feature_paths import build_single_feature_stem


DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_OUTPUT_CSV = Path("ablation_diversity_strategy_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
DEFAULT_RANDOM_SEEDS = (0, 1, 2, 3, 4)
FEATURES_DIR = Path("features")
K = 9


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run Greedy-Fast and Random ensemble ablations with the projected "
            "global offline fusion protocol."
        )
    )
    parser.add_argument("--pool-csv", type=Path, default=DEFAULT_POOL_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--random-seeds", nargs="+", type=int, default=list(DEFAULT_RANDOM_SEEDS))
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--final-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train-samples-per-class", type=int, default=10)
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

    required_columns = {"model_name", "avg_family_time_seconds"}
    missing_columns = required_columns - set(rows[0])
    if missing_columns:
        raise ValueError(f"{pool_csv} is missing columns: {sorted(missing_columns)}")

    return rows


def select_greedy_fast(pool_rows: list[dict], k: int):
    sorted_rows = sorted(pool_rows, key=lambda row: float(row["avg_family_time_seconds"]))
    return [row["model_name"] for row in sorted_rows[:k]]


def select_random(pool_rows: list[dict], k: int, seed: int):
    model_names = [row["model_name"] for row in pool_rows]
    return random.Random(seed).sample(model_names, k)


def require_pool_size(pool_rows: list[dict], k: int):
    if len(pool_rows) < k:
        raise ValueError(f"Candidate pool has {len(pool_rows)} models, but K={k} was requested.")


def split_feature_paths(dataset_name: str, backbone_name: str):
    stem = build_single_feature_stem(dataset_name, backbone_name)
    return [
        FEATURES_DIR / f"features_{stem}_{split}.pt"
        for split in ("train", "val", "test")
    ] + [
        FEATURES_DIR / f"labels_{stem}_{split}.pt"
        for split in ("train", "val", "test")
    ]


def features_are_available(dataset_name: str, backbone_name: str):
    return all(path.exists() and path.stat().st_size > 0 for path in split_feature_paths(dataset_name, backbone_name))


def ensure_features(args, datasets: list[str], strategy_specs: list[tuple[str, int, list[str]]]):
    if args.skip_feature_extraction:
        return

    unique_backbones = sorted({backbone for _, _, backbones in strategy_specs for backbone in backbones})
    for dataset_name in datasets:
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


def make_training_args(args, seed: int):
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        final_hidden_dim=args.final_hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=seed,
        use_codecarbon=args.use_codecarbon,
        device=args.device,
        train_samples_per_class=args.train_samples_per_class,
        skip_feature_finite_check=args.skip_feature_finite_check,
    )


def append_ablation_row(output_csv: Path, row: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["strategy", "dataset", "seed", "test_acc", "f1_macro", "f1_weighted"]
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_mean_rows(output_csv: Path, rows: list[dict]):
    grouped = {}
    for row in rows:
        if row["strategy"] != "Random":
            continue
        grouped.setdefault(row["dataset"], []).append(row)

    for dataset_name, dataset_rows in grouped.items():
        append_ablation_row(
            output_csv,
            {
                "strategy": "Random",
                "dataset": dataset_name,
                "seed": "mean",
                "test_acc": sum(float(row["test_acc"]) for row in dataset_rows) / len(dataset_rows),
                "f1_macro": sum(float(row["f1_macro"]) for row in dataset_rows) / len(dataset_rows),
                "f1_weighted": sum(float(row["f1_weighted"]) for row in dataset_rows) / len(dataset_rows),
            },
        )


def main():
    args = parse_args()
    pool_rows = load_lightweight_pool(args.pool_csv)
    require_pool_size(pool_rows, args.k)

    greedy_backbones = select_greedy_fast(pool_rows, args.k)
    strategy_specs = [("Greedy-Fast", 0, greedy_backbones)]
    for seed in args.random_seeds:
        strategy_specs.append(("Random", seed, select_random(pool_rows, args.k, seed)))

    print("Ablation strategy selections:")
    for strategy, seed, backbone_names in strategy_specs:
        print(f"- {strategy} seed={seed}: {', '.join(backbone_names)}")

    if args.output_csv.exists():
        args.output_csv.unlink()

    ensure_features(args, args.datasets, strategy_specs)

    result_rows = []
    for strategy, seed, backbone_names in strategy_specs:
        strategy_slug = strategy.lower().replace("-", "_")
        ensemble_name = f"ablation_{strategy_slug}_k{args.k}_seed{seed}"
        training_args = make_training_args(args, seed)
        for dataset_name in args.datasets:
            result = run_for_dataset(training_args, dataset_name, backbone_names, ensemble_name)
            row = {
                "strategy": strategy,
                "dataset": dataset_name,
                "seed": seed,
                "test_acc": result["test_acc"],
                "f1_macro": result["f1_macro"],
                "f1_weighted": result["f1_weighted"],
            }
            result_rows.append(row)
            append_ablation_row(args.output_csv, row)

    write_mean_rows(args.output_csv, result_rows)
    print(f"Ablation summary saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
