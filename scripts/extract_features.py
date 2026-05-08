import argparse
import json
import time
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
BATCH_SIZE = 64
BACKBONE_NAME = "vit_16_dino"  
FEATURES_DIR = "features"
REPORTS_DIR = Path("Paths")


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
    return parser.parse_args()

def extract_split(backbone, dataloader, split_name, feature_stem, target_key, input_scale_divisor):
    features = []
    labels = []

    backbone.eval()

    start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            x = batch["image"].float().to(DEVICE) / input_scale_divisor
            y = batch[target_key]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

    elapsed = time.time() - start

    features = torch.cat(features)
    labels = torch.cat(labels)

    Path(FEATURES_DIR).mkdir(exist_ok=True)
    torch.save(features, f"{FEATURES_DIR}/features_{feature_stem}_{split_name}.pt")
    torch.save(labels, f"{FEATURES_DIR}/labels_{feature_stem}_{split_name}.pt")

    print(f"{split_name} saved:")
    print(f"  Features: {features.shape}")
    print(f"  Labels:   {labels.shape}")
    print(f"  Tempo:    {elapsed:.2f}s ({elapsed/60:.2f} min)")

    return {
        "split_name": split_name,
        "features_shape": list(features.shape),
        "labels_shape": list(labels.shape),
        "elapsed_seconds": elapsed,
        "elapsed_minutes": elapsed / 60.0,
    }


def save_report(backbone_name, report_data):
    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / f"extract_features_{backbone_name}.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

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
    with open(summary_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    backbone_name = args.backbone_name
    dataset_name = args.dataset
    metadata = get_dataset_metadata(dataset_name)
    feature_stem = build_single_feature_stem(dataset_name, backbone_name)
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"extract_features_{feature_stem}",
    )

    if tracker is not None:
        tracker.start()

    train_dataset = load_dataset_split(dataset_name, "train", root=args.data_root)
    val_dataset = load_dataset_split(dataset_name, "val", root=args.data_root)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = get_backbone(backbone_name).to(DEVICE)
    if args.compile:
        backbone = torch.compile(backbone)

    print("Dataset:", dataset_name)
    print("Task:", metadata.task)
    print("Backbone:", backbone_name)
    print("Device:", DEVICE)
    print("torch.compile:", args.compile)
    print("Input scale divisor:", metadata.input_scale_divisor)

    train_report = extract_split(
        backbone, train_loader, "train", feature_stem, metadata.target_key, metadata.input_scale_divisor
    )
    val_report = extract_split(
        backbone, val_loader, "val", feature_stem, metadata.target_key, metadata.input_scale_divisor
    )

    test_dataset = load_dataset_split(dataset_name, "test", root=args.data_root)

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = get_backbone(backbone_name).to(DEVICE)
    if args.compile:
        backbone = torch.compile(backbone)

    test_report = extract_split(
        backbone, test_loader, "test", feature_stem, metadata.target_key, metadata.input_scale_divisor
    )

    emissions = tracker.stop() if tracker is not None else None
    report_data = {
        "dataset_name": dataset_name,
        "task": metadata.task,
        "backbone_name": backbone_name,
        "device": DEVICE,
        "compiled": args.compile,
        "emissions_kg_co2eq": emissions,
        "splits": {
            "train": train_report,
            "val": val_report,
            "test": test_report,
        },
    }
    save_report(backbone_name, report_data)

    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")


if __name__ == "__main__":
    main()
