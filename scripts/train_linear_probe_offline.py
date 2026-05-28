import argparse
import random
import os
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.experiment_reporting import (
    append_summary_row,
    collect_predictions,
    compute_classification_metrics,
    write_detailed_report,
)
from src.utils.feature_paths import build_single_feature_stem
from src.utils.low_data import build_low_data_suffix, select_samples_per_class_indices
from src.utils.tracking import build_emissions_tracker

# CONFIG

BATCH_SIZE = 128
EPOCHS = 60
LR = 1e-3
SEED = 42

FEATURES_DIR = "features"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone-name",
        default="resnet18_moco",
        help="Nome do backbone cujas features ja foram extraidas.",
    )
    parser.add_argument(
        "--dataset",
        default="eurosat",
        help="Dataset das features ja extraidas.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    parser.add_argument(
        "--train-samples-per-class",
        type=int,
        default=10,
        help="Numero de amostras de treino por classe. Use 0 para usar todas.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo usado no treino.",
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


def main():
    args = parse_args()
    backbone_name = args.backbone_name
    dataset_name = args.dataset.lower()
    feature_stem = build_single_feature_stem(dataset_name, backbone_name)
    low_data_suffix = build_low_data_suffix(args.train_samples_per_class)
    run_name = f"{feature_stem}_{low_data_suffix}" if low_data_suffix else feature_stem
    report_path = f"Paths/report_linear_probe_offline_{run_name}.txt"
    report_json_path = f"Paths/report_linear_probe_offline_{run_name}.json"

    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"train_linear_probe_offline_{run_name}",
    )

    if tracker is not None:
        tracker.start()

    train_features = torch.load(os.path.join(FEATURES_DIR, f"features_{feature_stem}_train.pt"))
    train_labels = torch.load(os.path.join(FEATURES_DIR, f"labels_{feature_stem}_train.pt"))

    val_features = torch.load(os.path.join(FEATURES_DIR, f"features_{feature_stem}_val.pt"))
    val_labels = torch.load(os.path.join(FEATURES_DIR, f"labels_{feature_stem}_val.pt"))

    test_features = torch.load(os.path.join(FEATURES_DIR, f"features_{feature_stem}_test.pt"))
    test_labels = torch.load(os.path.join(FEATURES_DIR, f"labels_{feature_stem}_test.pt"))

    (train_labels, val_labels, test_labels), label_mapping = remap_labels(
        train_labels,
        val_labels,
        test_labels,
    )
    num_classes = len(label_mapping)

    train_indices = select_samples_per_class_indices(
        train_labels,
        samples_per_class=args.train_samples_per_class,
        seed=args.seed,
    )
    train_features = train_features[train_indices]
    train_labels = train_labels[train_indices]

    feature_dim = train_features.shape[1]

    train_dataset = TensorDataset(train_features, train_labels)
    val_dataset = TensorDataset(val_features, val_labels)
    test_dataset = TensorDataset(test_features, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    model = nn.Linear(feature_dim, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Dataset:", dataset_name)
    print("Backbone:", backbone_name)
    print("Total params:", total_params)
    print("Trainable params:", trainable_params)
    print("Feature dim:", feature_dim)
    print("Num classes:", num_classes)
    print("Train samples per class:", args.train_samples_per_class or "all")
    print("Train samples used:", train_labels.numel())

    best_acc = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(args.epochs):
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

        model.eval()
        correct = 0
        total = 0
        val_loss = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item()

                preds = torch.argmax(logits, dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = correct / total

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                model.state_dict(),
                f"Paths/best_linear_probe_offline_{run_name}.pth"
            )

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model.load_state_dict(
        torch.load(f"Paths/best_linear_probe_offline_{run_name}.pth", map_location=device)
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
        f"Paths/history_linear_probe_offline_{run_name}.pt"
    )

    report_data = {
        "run_name": run_name,
        "experiment_type": "single_backbone_offline",
        "model_name": backbone_name,
        "dataset_name": dataset_name,
        "backbone_names": [backbone_name],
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
        "low_data": {
            "train_samples_per_class": args.train_samples_per_class,
            "train_samples_used": int(train_labels.numel()),
            "seed": args.seed,
        },
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "test_metrics": test_metrics,
    }

    write_detailed_report(report_data, report_path, report_json_path)
    append_summary_row(report_data)

    emissions = tracker.stop() if tracker is not None else None

    print(f"\nBest Validation Accuracy: {best_acc:.4f}")
    print(f"Test Accuracy:            {test_acc:.4f}")
    print(f"Report saved to:          {report_path}")
    print(f"JSON report saved to:     {report_json_path}")
    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")


if __name__ == "__main__":
    main()
