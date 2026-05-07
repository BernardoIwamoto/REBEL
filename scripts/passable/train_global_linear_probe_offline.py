import os
import argparse
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset.registry import SUPPORTED_DATASETS
from src.utils.experiment_reporting import (
    append_summary_row,
    collect_predictions,
    compute_classification_metrics,
    write_detailed_report,
)
from src.utils.feature_paths import build_global_feature_stem
from src.utils.tracking import build_emissions_tracker


BATCH_SIZE = 128
EPOCHS = 60
LR = 1e-3
SEED = 42

FEATURES_DIR = "features"

BACKBONE_NAMES = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    #"vit_16_small_mae",
    #"vit_16_dino",
    "resnet50_softcon",
    # "resnet50_moco",
    # "resnet50_closp",
    # "resnet50_geoclosp",
    # "resnet50_decur",
    # "vit_16_moco",
    # "vit_16_closp",
    # "resnet50_dino",
]

FEATURES_RUN_NAME = "global_vit14smallsoftcon_vit16smallfgmae_resnet18moco_resnet50softcon"
EXPERIMENT_NAME = "global_vit14smallsoftcon_vit16smallfgmae_resnet18moco_vit16dino_resnet50softcon"
REPORT_PATH = f"Paths/report_global_linear_probe_offline_{EXPERIMENT_NAME}.txt"
REPORT_JSON_PATH = f"Paths/report_global_linear_probe_offline_{EXPERIMENT_NAME}.json"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="eurosat",
        help="Dataset das features globais extraidas.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    return parser.parse_args()


def remap_labels(*label_tensors):
    unique_values = torch.unique(torch.cat([labels.reshape(-1).long() for labels in label_tensors]))
    mapping = {int(value.item()): idx for idx, value in enumerate(unique_values)}

    remapped = []
    for labels in label_tensors:
        out = torch.empty_like(labels, dtype=torch.long)
        for original_value, mapped_value in mapping.items():
            out[labels == original_value] = mapped_value
        remapped.append(out)

    return remapped, mapping


def load_split(dataset_name, split_name):
    feature_stem = build_global_feature_stem(dataset_name, FEATURES_RUN_NAME)
    features = torch.load(
        os.path.join(FEATURES_DIR, f"features_global_{feature_stem}_{split_name}.pt")
    )
    labels = torch.load(
        os.path.join(FEATURES_DIR, f"labels_global_{feature_stem}_{split_name}.pt")
    )
    return features, labels


def evaluate(model, loader, criterion, device):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / len(loader), correct / total


def main():
    args = parse_args()
    set_seed(SEED)
    dataset_name = args.dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"train_global_linear_probe_offline_{build_global_feature_stem(dataset_name, EXPERIMENT_NAME)}",
    )

    if tracker is not None:
        tracker.start()

    train_features, train_labels = load_split(dataset_name, "train")
    val_features, val_labels = load_split(dataset_name, "val")
    test_features, test_labels = load_split(dataset_name, "test")

    (train_labels, val_labels, test_labels), label_mapping = remap_labels(
        train_labels,
        val_labels,
        test_labels,
    )
    num_classes = len(label_mapping)

    feature_dim = train_features.shape[1]

    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_features, val_labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(test_features, test_labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = nn.Linear(feature_dim, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Dataset:", dataset_name)
    print("Run name:", EXPERIMENT_NAME)
    print("Feature dim:", feature_dim)
    print("Total params:", total_params)
    print("Trainable params:", trainable_params)
    print("Num classes:", num_classes)

    best_acc = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "backbone_names": BACKBONE_NAMES,
        "feature_dim": feature_dim,
    }

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                f"Paths/best_global_linear_probe_offline_{EXPERIMENT_NAME}.pth",
            )

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model.load_state_dict(
        torch.load(
            f"Paths/best_global_linear_probe_offline_{EXPERIMENT_NAME}.pth",
            map_location=device,
        )
    )
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    test_acc = correct / total

    test_preds, test_labels_cpu = collect_predictions(model, test_loader, device)
    test_metrics = compute_classification_metrics(test_preds, test_labels_cpu, num_classes)

    torch.save(
        history,
        f"Paths/history_global_linear_probe_offline_{EXPERIMENT_NAME}.pt",
    )

    report_data = {
        "run_name": EXPERIMENT_NAME,
        "experiment_type": "global_offline",
        "model_name": "global_backbone",
        "dataset_name": dataset_name,
        "backbone_names": BACKBONE_NAMES,
        "feature_dim": feature_dim,
        "linear_probe_total_params": total_params,
        "linear_probe_trainable_params": trainable_params,
        "manual_fields": {
            "feature_extraction_time": "PREENCHER_MANUALMENTE",
            "backbone_total_params": "PREENCHER_MANUALMENTE",
            "backbone_trainable_params": "PREENCHER_MANUALMENTE",
            "notes": "Adicionar aqui detalhes extras do experimento, se necessario.",
        },
        "label_mapping": label_mapping,
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "test_metrics": test_metrics,
    }

    write_detailed_report(report_data, REPORT_PATH, REPORT_JSON_PATH)
    append_summary_row(report_data)

    emissions = tracker.stop() if tracker is not None else None

    print(f"\nBest Validation Accuracy: {best_acc:.4f}")
    print(f"Test Accuracy:            {test_acc:.4f}")
    print(f"Report saved to:          {REPORT_PATH}")
    print(f"JSON report saved to:     {REPORT_JSON_PATH}")
    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")


if __name__ == "__main__":
    main()
