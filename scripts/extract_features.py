import argparse
import json
import time
import warnings
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.registry import SUPPORTED_DATASETS, get_dataset_metadata, load_dataset_split
from src.utils.factory import get_backbone
from src.utils.feature_paths import build_single_feature_stem
from src.utils.tracking import build_emissions_tracker

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
BACKBONE_NAME = "vit_16_dino"  
FEATURES_DIR = "features"
REPORTS_DIR = Path("Paths")
ALL_SPLITS = ("train", "val", "test")
RGB_DATASETS = ("eurosat_rgb", "flowers102", "cifar10", "gtsrb")

warnings.filterwarnings(
    "ignore",
    message=r".*align should be passed as Python or NumPy boolean.*",
    category=Warning,
    module=r"torchvision\.datasets\.cifar",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone-name",
        default=BACKBONE_NAME,
        help="Nome do backbone cujas features serao extraidas.",
    )
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="eurosat",
        help="Dataset usado na extracao.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=SUPPORTED_DATASETS,
        default=None,
        help="Lista de datasets para extrair em sequencia. Sobrescreve --dataset.",
    )
    parser.add_argument(
        "--all-rgb-datasets",
        action="store_true",
        help="Extrai em sequencia os quatro datasets RGB: eurosat_rgb, flowers102, cifar10 e gtsrb.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root opcional do dataset. Se vazio, usa o padrao do loader.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Usa torch.compile no backbone antes da extracao.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=ALL_SPLITS,
        default=list(ALL_SPLITS),
        help="Splits a extrair. Use, por exemplo, --splits test para rodar apenas teste.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reextrai mesmo quando os arquivos de features e labels ja existem.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size usado na extracao.",
    )
    return parser.parse_args()


def get_split_paths(feature_stem, split_name):
    features_dir = Path(FEATURES_DIR)
    return {
        "features": features_dir / f"features_{feature_stem}_{split_name}.pt",
        "labels": features_dir / f"labels_{feature_stem}_{split_name}.pt",
    }


def load_existing_report(feature_stem):
    report_path = REPORTS_DIR / f"extract_features_{feature_stem}.json"
    if not report_path.exists():
        return None

    with open(report_path, encoding="utf-8") as f:
        return json.load(f)


def existing_split_report(feature_stem, split_name, previous_report=None):
    paths = get_split_paths(feature_stem, split_name)
    if not all(path.exists() and path.stat().st_size > 0 for path in paths.values()):
        return None

    print(f"{split_name} skipped: arquivos existentes encontrados.")
    print(f"  Features: {paths['features']}")
    print(f"  Labels:   {paths['labels']}")

    previous_split = None
    if previous_report is not None:
        previous_split = previous_report.get("splits", {}).get(split_name)

    if previous_split and previous_split.get("elapsed_seconds", 0.0) > 0.0:
        report = dict(previous_split)
        report["features_path"] = str(paths["features"])
        report["labels_path"] = str(paths["labels"])
        report["skipped_existing"] = True
        return report

    return {
        "split_name": split_name,
        "features_path": str(paths["features"]),
        "labels_path": str(paths["labels"]),
        "elapsed_seconds": 0.0,
        "elapsed_minutes": 0.0,
        "skipped_existing": True,
    }


def extract_split(backbone, dataloader, split_name, feature_stem, target_key, input_scale_divisor):
    features = []
    labels = []

    backbone.eval()

    start = time.time()
    num_batches = len(dataloader)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader, start=1):
            x = batch["image"].float().to(DEVICE) / input_scale_divisor
            y = batch[target_key]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

            if batch_idx == 1 or batch_idx == num_batches or batch_idx % 25 == 0:
                elapsed_so_far = time.time() - start
                print(
                    f"{split_name}: batch {batch_idx}/{num_batches} "
                    f"({elapsed_so_far/60:.2f} min)"
                )

    elapsed = time.time() - start

    features = torch.cat(features)
    labels = torch.cat(labels)

    Path(FEATURES_DIR).mkdir(exist_ok=True)
    paths = get_split_paths(feature_stem, split_name)
    torch.save(features, paths["features"])
    torch.save(labels, paths["labels"])

    print(f"{split_name} saved:")
    print(f"  Features: {features.shape}")
    print(f"  Labels:   {labels.shape}")
    print(f"  Tempo:    {elapsed:.2f}s ({elapsed/60:.2f} min)")

    return {
        "split_name": split_name,
        "features_shape": list(features.shape),
        "labels_shape": list(labels.shape),
        "features_path": str(paths["features"]),
        "labels_path": str(paths["labels"]),
        "elapsed_seconds": elapsed,
        "elapsed_minutes": elapsed / 60.0,
        "skipped_existing": False,
    }


def is_cuda_out_of_memory(error):
    return isinstance(error, torch.OutOfMemoryError) or "CUDA out of memory" in str(error)


def extract_split_with_auto_batch(
    backbone,
    dataset,
    split_name,
    feature_stem,
    target_key,
    input_scale_divisor,
    initial_batch_size,
):
    batch_size = initial_batch_size

    while True:
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        try:
            if batch_size != initial_batch_size:
                print(f"{split_name}: retrying with batch size {batch_size}")
            return extract_split(
                backbone,
                dataloader,
                split_name,
                feature_stem,
                target_key,
                input_scale_divisor,
            )
        except RuntimeError as error:
            if not is_cuda_out_of_memory(error) or batch_size == 1:
                raise

            next_batch_size = max(1, batch_size // 2)
            print(
                f"{split_name}: CUDA out of memory with batch size {batch_size}; "
                f"reducing to {next_batch_size} and retrying."
            )
            batch_size = next_batch_size
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def save_report(feature_stem, backbone_name, report_data):
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / f"extract_features_{feature_stem}.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    if not all(split in report_data["splits"] for split in ALL_SPLITS):
        print(f"Relatorio parcial salvo em: {report_path}")
        print("Resumo CSV nao atualizado porque nem todos os splits foram solicitados nesta execucao.")
        return

    if any(split_report.get("elapsed_seconds", 0.0) <= 0.0 for split_report in report_data["splits"].values()):
        print(f"Relatorio salvo em: {report_path}")
        print("Resumo CSV nao atualizado porque um ou mais splits nao tem tempo real salvo.")
        return

    total_seconds = (
        report_data["splits"]["train"]["elapsed_seconds"]
        + report_data["splits"]["val"]["elapsed_seconds"]
        + report_data["splits"]["test"]["elapsed_seconds"]
    )

    summary_path = REPORTS_DIR / "extract_features_summary.csv"
    row = {
        "dataset_name": report_data["dataset_name"],
        "backbone_name": backbone_name,
        "train_seconds": report_data["splits"]["train"]["elapsed_seconds"],
        "val_seconds": report_data["splits"]["val"]["elapsed_seconds"],
        "test_seconds": report_data["splits"]["test"]["elapsed_seconds"],
        "train_minutes": report_data["splits"]["train"]["elapsed_minutes"],
        "val_minutes": report_data["splits"]["val"]["elapsed_minutes"],
        "test_minutes": report_data["splits"]["test"]["elapsed_minutes"],
        "total_seconds": total_seconds,
        "total_minutes": total_seconds / 60.0,
        "device": report_data["device"],
        "compiled": report_data["compiled"],
    }

    fieldnames = list(row.keys())
    write_header = not summary_path.exists()

    import csv

    existing_rows = []
    if summary_path.exists():
        with open(summary_path, newline="", encoding="utf-8") as csvfile:
            reader = csv.reader(csvfile)
            existing_rows = [
                existing_row
                for existing_row in reader
                if not (
                    len(existing_row) >= 2
                    and existing_row[0] == report_data["dataset_name"]
                    and existing_row[1] == backbone_name
                )
            ]

    with open(summary_path, "w", newline="", encoding="utf-8") as csvfile:
        raw_writer = csv.writer(csvfile)
        if existing_rows:
            raw_writer.writerows(existing_rows)
        elif write_header:
            raw_writer.writerow(fieldnames)

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writerow(row)


def run_dataset_extraction(args, dataset_name):
    backbone_name = args.backbone_name
    metadata = get_dataset_metadata(dataset_name)
    feature_stem = build_single_feature_stem(dataset_name, backbone_name)
    requested_splits = tuple(dict.fromkeys(args.splits))
    previous_report = load_existing_report(feature_stem)
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"extract_features_{feature_stem}",
    )

    if tracker is not None:
        tracker.start()

    print("Dataset:", dataset_name)
    print("Task:", metadata.task)
    print("Backbone:", backbone_name)
    print("Device:", DEVICE)
    print("torch.compile:", args.compile)
    print("Splits:", ", ".join(requested_splits))
    print("Batch size:", args.batch_size)
    print("Input scale divisor:", metadata.input_scale_divisor)

    split_reports = {}
    splits_to_extract = []
    for split_name in requested_splits:
        if not args.force:
            existing_report = existing_split_report(feature_stem, split_name, previous_report)
            if existing_report is not None:
                split_reports[split_name] = existing_report
                continue
        splits_to_extract.append(split_name)

    backbone = None
    if splits_to_extract:
        backbone = get_backbone(backbone_name).to(DEVICE)
        if args.compile:
            backbone = torch.compile(backbone)

    image_size = getattr(backbone, "input_size", (224, 224)) if backbone is not None else (224, 224)

    for split_name in requested_splits:
        if split_name in split_reports:
            continue

        dataset = load_dataset_split(dataset_name, split_name, root=args.data_root, image_size=image_size)
        split_reports[split_name] = extract_split_with_auto_batch(
            backbone,
            dataset,
            split_name,
            feature_stem,
            metadata.target_key,
            metadata.input_scale_divisor,
            args.batch_size,
        )

    emissions = tracker.stop() if tracker is not None else None
    report_data = {
        "dataset_name": dataset_name,
        "task": metadata.task,
        "backbone_name": backbone_name,
        "device": DEVICE,
        "compiled": args.compile,
        "requested_splits": list(requested_splits),
        "emissions_kg_co2eq": emissions,
        "splits": split_reports,
    }
    save_report(feature_stem, backbone_name, report_data)

    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")


def resolve_datasets(args):
    if args.all_rgb_datasets:
        return RGB_DATASETS
    if args.datasets:
        return tuple(dict.fromkeys(args.datasets))
    return (args.dataset,)


def main():
    args = parse_args()
    datasets = resolve_datasets(args)

    print("Datasets na fila:", ", ".join(datasets))
    for index, dataset_name in enumerate(datasets, start=1):
        print(f"\n[{index}/{len(datasets)}] Iniciando dataset: {dataset_name}")
        run_dataset_extraction(args, dataset_name)


if __name__ == "__main__":
    main()
