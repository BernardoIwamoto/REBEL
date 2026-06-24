import argparse
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.extract_ensemble_features import run_for_dataset as extract_for_dataset
from scripts.train_projected_global_probe_offline import run_for_dataset as train_for_dataset
from src.dataset.registry import SUPPORTED_DATASETS


DEFAULT_ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles_pretraining_only/diverse_ensembles.json")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
DEFAULT_OUTPUT_CSV = Path("pretraining_only_ensembles_projected_summary.csv")
REGIMES = (("full", 0), ("10-shot", 10))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract features and train all pretraining-first ensembles "
            "from E4 to E10 on full and 10-shot regimes."
        )
    )
    parser.add_argument("--ensemble-json", type=Path, default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--min-ensemble-size", type=int, default=4)
    parser.add_argument("--max-ensemble-size", type=int, default=10)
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--compile-feature-backbones", action="store_true")
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-feature-finite-check", action="store_true")
    return parser.parse_args()


def load_ensembles(path: Path, min_size: int, max_size: int):
    with open(path, encoding="utf-8") as f:
        ensembles = json.load(f)

    selected = [
        ensemble
        for ensemble in ensembles
        if min_size <= int(ensemble["size"]) <= max_size
    ]
    return sorted(selected, key=lambda ensemble: int(ensemble["size"]))


def selected_regimes(args):
    regime_map = dict(REGIMES)
    return [(name, regime_map[name]) for name in args.regimes]


def load_existing_rows(output_csv: Path):
    if not output_csv.exists():
        return []

    with open(output_csv, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_key(row: dict):
    return (row["ensemble_name"], row["dataset"], row["regime"], str(row["seed"]))


def append_summary_row(output_csv: Path, row: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ensemble_name",
        "ensemble_size",
        "dataset",
        "regime",
        "seed",
        "run_name",
        "test_acc",
        "f1_macro",
        "f1_weighted",
    ]
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def make_extract_args(args, ensemble_name: str):
    return Namespace(
        dataset=None,
        data_root=args.data_root,
        ensemble_json=str(args.ensemble_json),
        ensemble_name=ensemble_name,
        compile=args.compile_feature_backbones,
        use_codecarbon=args.use_codecarbon,
    )


def make_training_args(args, train_samples_per_class: int):
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type="projected",
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        final_hidden_dim=args.final_hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        use_codecarbon=args.use_codecarbon,
        device=args.device,
        train_samples_per_class=train_samples_per_class,
        skip_feature_finite_check=args.skip_feature_finite_check,
    )


def main():
    args = parse_args()
    ensembles = load_ensembles(args.ensemble_json, args.min_ensemble_size, args.max_ensemble_size)
    if not ensembles:
        raise SystemExit(f"No ensembles found in {args.ensemble_json}")

    print("Pretraining-only ensembles in queue:")
    for ensemble in ensembles:
        print(f"- {ensemble['ensemble_name']} size={ensemble['size']}")

    if not args.skip_feature_extraction:
        print("\n=== Feature extraction phase ===")
        for ensemble in ensembles:
            extract_args = make_extract_args(args, ensemble["ensemble_name"])
            for dataset_name in args.datasets:
                extract_for_dataset(extract_args, dataset_name, ensemble["backbone_names"])

    if args.skip_training:
        print("Training skipped by --skip-training.")
        return

    existing_rows = load_existing_rows(args.output_csv)
    completed_keys = {row_key(row) for row in existing_rows}
    if existing_rows:
        print(f"\nResume enabled: found {len(completed_keys)} completed training rows in {args.output_csv}.")

    print("\n=== Training phase ===")
    for ensemble in ensembles:
        ensemble_name = ensemble["ensemble_name"]
        backbone_names = ensemble["backbone_names"]
        for regime, train_samples_per_class in selected_regimes(args):
            training_args = make_training_args(args, train_samples_per_class)
            for dataset_name in args.datasets:
                expected_key = (ensemble_name, dataset_name, regime, str(args.seed))
                if expected_key in completed_keys:
                    print(
                        "Skipping completed training: "
                        f"ensemble={ensemble_name}, dataset={dataset_name}, regime={regime}"
                    )
                    continue

                result = train_for_dataset(training_args, dataset_name, backbone_names, ensemble_name)
                row = {
                    "ensemble_name": ensemble_name,
                    "ensemble_size": ensemble["size"],
                    "dataset": dataset_name,
                    "regime": regime,
                    "seed": args.seed,
                    "run_name": result["run_name"],
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                }
                append_summary_row(args.output_csv, row)
                completed_keys.add(row_key(row))

    print(f"Pretraining-only summary saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
