import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch


SUMMARY_PATH = Path("Paths/experiment_summary.csv")
SUPPORTED_DATASETS = ("eurosat_rgb", "cifar10", "flowers102", "gtsrb")
SUPPORTED_EXPERIMENT_TYPES = ("single_backbone_offline", "projected_global_offline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reroda em regime low-data os experimentos ja presentes no experiment_summary.csv."
    )
    parser.add_argument("--summary", default=str(SUMMARY_PATH))
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default=None)
    parser.add_argument(
        "--only",
        choices=("all", "single", "ensemble"),
        default="all",
        help="Filtra quais tipos de experimento rerodar.",
    )
    parser.add_argument("--train-samples-per-class", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=None,
        help="Repassa o dispositivo para os scripts de treino.",
    )
    parser.add_argument(
        "--no-skip-completed",
        action="store_true",
        help="Reroda mesmo quando o run_name low-data ja existe no summary.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Interrompe a fila na primeira falha.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def infer_dataset(run_name: str) -> str | None:
    for dataset_name in SUPPORTED_DATASETS:
        if run_name == dataset_name or run_name.startswith(f"{dataset_name}_"):
            return dataset_name
    return None


def low_data_suffix(samples_per_class: int) -> str:
    if samples_per_class <= 0:
        return ""
    return f"{samples_per_class}shot"


def target_run_name(experiment: dict, samples_per_class: int) -> str:
    suffix = low_data_suffix(samples_per_class)
    if experiment["experiment_type"] == "single_backbone_offline":
        base = f"{experiment['dataset_name']}_{experiment['model_name']}"
    else:
        base = f"{experiment['dataset_name']}_{experiment['model_name']}_proj256_offline"
    return f"{base}_{suffix}" if suffix else base


def load_completed_run_names(summary_path: Path) -> set[str]:
    if not summary_path.exists():
        return set()

    with open(summary_path, newline="", encoding="utf-8") as f:
        return {row.get("run_name", "") for row in csv.DictReader(f)}


def target_history_path(experiment: dict, run_name: str) -> Path:
    if experiment["experiment_type"] == "single_backbone_offline":
        return Path("Paths") / f"history_linear_probe_offline_{run_name}.pt"
    return Path("Paths") / f"history_projected_global_probe_offline_{run_name}.pt"


def completed_run_is_valid(experiment: dict, run_name: str, expected_epochs: int) -> bool:
    history_path = target_history_path(experiment, run_name)
    if not history_path.exists():
        return False

    try:
        history = torch.load(history_path, map_location="cpu")
    except Exception:
        return False

    val_acc = history.get("val_acc", [])
    return len(val_acc) >= expected_epochs


def load_experiments(
    summary_path: Path,
    dataset_filter: str | None,
    only: str,
    samples_per_class: int,
    skip_completed: bool,
    expected_epochs: int,
):
    if not summary_path.exists():
        raise FileNotFoundError(f"Resumo nao encontrado: {summary_path}")

    experiments = []
    seen = set()
    completed_run_names = load_completed_run_names(summary_path)

    with open(summary_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            experiment_type = row.get("experiment_type", "")
            run_name = row.get("run_name", "")
            model_name = row.get("model_name", "")

            if experiment_type not in SUPPORTED_EXPERIMENT_TYPES:
                continue
            if "shot" in run_name:
                continue

            dataset_name = infer_dataset(run_name)
            if dataset_name is None:
                continue
            if dataset_filter and dataset_name != dataset_filter:
                continue
            if only == "single" and experiment_type != "single_backbone_offline":
                continue
            if only == "ensemble" and experiment_type != "projected_global_offline":
                continue

            key = (experiment_type, dataset_name, model_name, row.get("backbones", ""))
            if key in seen:
                continue
            seen.add(key)

            experiment = {
                "experiment_type": experiment_type,
                "dataset_name": dataset_name,
                "model_name": model_name,
            }
            if skip_completed:
                run_name = target_run_name(experiment, samples_per_class)
                if (
                    run_name in completed_run_names
                    and completed_run_is_valid(experiment, run_name, expected_epochs)
                ):
                    continue

            experiments.append(experiment)

    return experiments


def build_command(
    experiment: dict,
    samples_per_class: int,
    epochs: int | None,
    device: str | None,
):
    if experiment["experiment_type"] == "single_backbone_offline":
        cmd = [
            sys.executable,
            "-m",
            "scripts.train_linear_probe_offline",
            "--dataset",
            experiment["dataset_name"],
            "--backbone-name",
            experiment["model_name"],
            "--train-samples-per-class",
            str(samples_per_class),
        ]
    else:
        cmd = [
            sys.executable,
            "-m",
            "scripts.train_projected_global_probe_offline",
            "--dataset",
            experiment["dataset_name"],
            "--ensemble-name",
            experiment["model_name"],
            "--train-samples-per-class",
            str(samples_per_class),
        ]

    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if device is not None:
        cmd.extend(["--device", device])

    return cmd


def main():
    args = parse_args()
    experiments = load_experiments(
        Path(args.summary),
        args.dataset,
        args.only,
        samples_per_class=args.train_samples_per_class,
        skip_completed=not args.no_skip_completed,
        expected_epochs=args.epochs or 60,
    )

    print(f"Experimentos na fila: {len(experiments)}")
    failures = []
    for index, experiment in enumerate(experiments, start=1):
        cmd = build_command(experiment, args.train_samples_per_class, args.epochs, args.device)
        print(f"\n[{index}/{len(experiments)}] {' '.join(cmd)}")
        if args.dry_run:
            continue

        result = subprocess.run(cmd)
        if result.returncode != 0:
            failures.append((experiment, result.returncode))
            print(
                f"Falha em {experiment['dataset_name']} / {experiment['model_name']} "
                f"(exit={result.returncode})."
            )
            if args.fail_fast:
                raise SystemExit(result.returncode)

    if failures:
        print("\nFalhas:")
        for experiment, returncode in failures:
            print(
                f"  - {experiment['dataset_name']} / {experiment['model_name']} "
                f"({experiment['experiment_type']}): exit={returncode}"
            )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
