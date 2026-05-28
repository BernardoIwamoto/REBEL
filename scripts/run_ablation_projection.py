import argparse
import csv
import json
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


DEFAULT_ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
DEFAULT_OUTPUT_CSV = Path("ablation_projection_summary.csv")
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
DEFAULT_ENSEMBLE_NAME = "ensemble_9_backbones"
FEATURES_DIR = Path("features")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run fusion projection ablations for the existing Ensemble-9 composition."
    )
    parser.add_argument("--ensemble-json", type=Path, default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument("--ensemble-name", default=DEFAULT_ENSEMBLE_NAME)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--final-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples-per-class", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=64)
    parser.add_argument("--skip-feature-extraction", action="store_true")
    parser.add_argument("--force-feature-extraction", action="store_true")
    parser.add_argument("--compile-feature-backbones", action="store_true")
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument("--skip-feature-finite-check", action="store_true")
    return parser.parse_args()


def load_ensemble_backbones(ensemble_json: Path, ensemble_name: str):
    with open(ensemble_json, encoding="utf-8") as f:
        ensembles = json.load(f)

    for ensemble in ensembles:
        if ensemble["ensemble_name"] == ensemble_name:
            return ensemble["backbone_names"]

    raise ValueError(f"Ensemble '{ensemble_name}' not found in {ensemble_json}")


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


def ensure_features(args, backbone_names: list[str]):
    if args.skip_feature_extraction:
        return

    for dataset_name in args.datasets:
        for backbone_name in backbone_names:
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


def make_training_args(args, fusion_type: str, proj_dim: int):
    return Namespace(
        ensemble_json=None,
        ensemble_name=None,
        backbones=None,
        fusion_type=fusion_type,
        proj_dim=proj_dim,
        hidden_dim=args.hidden_dim,
        final_hidden_dim=args.final_hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        use_codecarbon=args.use_codecarbon,
        device=args.device,
        train_samples_per_class=args.train_samples_per_class,
        skip_feature_finite_check=args.skip_feature_finite_check,
    )


def append_ablation_row(output_csv: Path, row: dict):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["fusion_type", "d_p", "dataset", "test_acc", "f1_macro", "f1_weighted"]
    write_header = not output_csv.exists()
    with open(output_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    backbone_names = load_ensemble_backbones(args.ensemble_json, args.ensemble_name)
    variants = [
        ("direct_concat", "direct", 0),
        ("projected", "projected", 64),
        ("projected", "projected", 128),
        ("projected", "projected", 256),
        ("projected", "projected", 512),
    ]

    print(f"Projection ablation uses {args.ensemble_name}:")
    print(", ".join(backbone_names))

    if args.output_csv.exists():
        args.output_csv.unlink()

    ensure_features(args, backbone_names)

    for fusion_label, fusion_type, proj_dim in variants:
        variant_name = "direct" if fusion_type == "direct" else f"proj{proj_dim}"
        ensemble_name = f"ablation_projection_{args.ensemble_name}_{variant_name}"
        training_args = make_training_args(args, fusion_type, proj_dim)

        for dataset_name in args.datasets:
            result = run_for_dataset(training_args, dataset_name, backbone_names, ensemble_name)
            append_ablation_row(
                args.output_csv,
                {
                    "fusion_type": fusion_label,
                    "d_p": proj_dim,
                    "dataset": dataset_name,
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                },
            )

    print(f"Ablation summary saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
