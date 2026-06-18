import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.projected_feature_fusion import DirectFeatureFusionModel, ProjectedFeatureFusionModel
from src.utils.experiment_reporting import (
    append_summary_row as append_experiment_summary,
    collect_predictions,
    compute_classification_metrics,
    write_detailed_report,
)
from src.utils.feature_paths import build_single_feature_stem
from src.utils.low_data import build_low_data_suffix, select_samples_per_class_indices
from src.utils.tracking import build_emissions_tracker


DEFAULT_ENSEMBLE_JSON = "Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json"
FEATURES_DIR = "features"
DEFAULT_RGB_DATASETS = ["eurosat_rgb", "cifar10", "flowers102", "gtsrb"]
SUMMARY_CSV_PATH = Path("train_projected_global_probe_offline_summary.csv")
EXTRACTION_SUMMARY_CSV_PATH = Path("extract_ensemble_features_summary.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina offline a fusao projetada usando features ja extraidas dos backbones."
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--ensemble-json", default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument("--ensemble-name", default=None)
    parser.add_argument("--backbones", nargs="*", default=None)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument(
        "--fusion-type",
        choices=("projected", "direct"),
        default="projected",
        help="Tipo de fusao offline: projetores por backbone ou concatenacao direta.",
    )
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--final-hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-codecarbon", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Dispositivo usado no treino.",
    )
    parser.add_argument(
        "--train-samples-per-class",
        type=int,
        default=10,
        help="Numero de amostras de treino por classe. Use 0 para usar todas.",
    )
    parser.add_argument(
        "--skip-feature-finite-check",
        action="store_true",
        help="Pula a verificacao de NaN/Inf nas features carregadas.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_ensemble_backbones(args):
    if args.backbones:
        return args.backbones, "custom_backbones"

    if args.ensemble_name:
        with open(args.ensemble_json, encoding="utf-8") as f:
            ensembles = json.load(f)
        for ensemble in ensembles:
            if ensemble["ensemble_name"] == args.ensemble_name:
                return ensemble["backbone_names"], args.ensemble_name
        raise ValueError(f"Ensemble '{args.ensemble_name}' nao encontrado em {args.ensemble_json}")

    raise ValueError("Informe --backbones ou --ensemble-name.")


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


def _load_tensor(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")
    return torch.load(path)


def _validate_backbone_split_tensors(
    backbone_name: str,
    split_name: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    check_finite: bool,
):
    if features.ndim != 2:
        raise ValueError(
            f"Features de {backbone_name}/{split_name} deveriam ser 2D, "
            f"mas vieram com shape {tuple(features.shape)}."
        )

    if labels.ndim != 1:
        raise ValueError(
            f"Labels de {backbone_name}/{split_name} deveriam ser 1D, "
            f"mas vieram com shape {tuple(labels.shape)}."
        )

    if features.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Numero de amostras inconsistente em {backbone_name}/{split_name}: "
            f"features={features.shape[0]}, labels={labels.shape[0]}."
        )

    if check_finite and not torch.isfinite(features).all():
        raise ValueError(f"Features de {backbone_name}/{split_name} contem NaN ou Inf.")


def _assert_same_labels(
    reference_backbone: str,
    reference_labels: torch.Tensor,
    backbone_name: str,
    labels: torch.Tensor,
    split_name: str,
):
    if labels.shape != reference_labels.shape:
        raise ValueError(
            f"Labels com shapes diferentes no split {split_name}: "
            f"{reference_backbone}={tuple(reference_labels.shape)}, "
            f"{backbone_name}={tuple(labels.shape)}."
        )

    if not torch.equal(labels, reference_labels):
        mismatch = labels != reference_labels
        mismatch_count = int(mismatch.sum().item())
        first_indices = mismatch.nonzero(as_tuple=False).flatten()[:10].tolist()
        raise ValueError(
            f"Labels desalinhadas no split {split_name}: {backbone_name} difere de "
            f"{reference_backbone} em {mismatch_count} posicoes. "
            f"Primeiros indices: {first_indices}."
        )


def load_features_for_split(
    dataset_name: str,
    backbone_names: list[str],
    split_name: str,
    check_finite: bool = True,
):
    features = []
    labels = None
    reference_backbone = None

    for backbone_name in backbone_names:
        feature_stem = build_single_feature_stem(dataset_name, backbone_name)
        features_path = os.path.join(FEATURES_DIR, f"features_{feature_stem}_{split_name}.pt")
        labels_path = os.path.join(FEATURES_DIR, f"labels_{feature_stem}_{split_name}.pt")
        backbone_features = _load_tensor(features_path)
        backbone_labels = _load_tensor(labels_path).long()

        _validate_backbone_split_tensors(
            backbone_name=backbone_name,
            split_name=split_name,
            features=backbone_features,
            labels=backbone_labels,
            check_finite=check_finite,
        )

        features.append(backbone_features)
        if labels is None:
            labels = backbone_labels
            reference_backbone = backbone_name
        else:
            _assert_same_labels(
                reference_backbone=reference_backbone,
                reference_labels=labels,
                backbone_name=backbone_name,
                labels=backbone_labels,
                split_name=split_name,
            )

    if labels is None:
        raise RuntimeError(f"Nenhuma feature foi carregada para o split {split_name}.")

    return features, labels


def validate_feature_dims_across_splits(
    backbone_names: list[str],
    train_features: list[torch.Tensor],
    val_features: list[torch.Tensor],
    test_features: list[torch.Tensor],
):
    for backbone_name, train, val, test in zip(
        backbone_names,
        train_features,
        val_features,
        test_features,
    ):
        dims = (train.shape[1], val.shape[1], test.shape[1])
        if len(set(dims)) != 1:
            raise ValueError(
                f"Dimensao de features inconsistente para {backbone_name}: "
                f"train={dims[0]}, val={dims[1]}, test={dims[2]}."
            )


def print_split_sanity_summary(split_name: str, features: list[torch.Tensor], labels: torch.Tensor):
    feature_shapes = [tuple(feature.shape) for feature in features]
    unique_labels = torch.unique(labels).numel()
    print(
        f"Sanity {split_name}: samples={labels.shape[0]}, "
        f"classes={unique_labels}, feature_shapes={feature_shapes}"
    )


def make_loader(features_list, labels, batch_size: int, shuffle: bool):
    dataset = TensorDataset(*features_list, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            *features, y = batch
            features = [feature.to(device) for feature in features]
            y = y.to(device)

            logits = model(features)
            loss = criterion(logits, y)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / len(loader), correct / total


def collect_predictions_for_fusion(model, loader, device):
    model.eval()
    preds = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            *features, y = batch
            features = [feature.to(device) for feature in features]
            logits = model(features)
            preds.append(torch.argmax(logits, dim=1).cpu())
            labels.append(y.cpu())

    return torch.cat(preds), torch.cat(labels)


def append_run_summary_row(row: dict):
    SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not SUMMARY_CSV_PATH.exists():
        with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    with open(SUMMARY_CSV_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_rows = list(reader)
        existing_fields = reader.fieldnames or []

    fieldnames = list(existing_fields)
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

    with open(SUMMARY_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)
        writer.writerow(row)


def lookup_extraction_time(dataset_name: str, ensemble_name: str):
    if not EXTRACTION_SUMMARY_CSV_PATH.exists():
        return "", ""

    with open(EXTRACTION_SUMMARY_CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in reversed(rows):
        if row["dataset_name"] == dataset_name and row["ensemble_name"] == ensemble_name:
            return row["total_elapsed_seconds"], row["total_elapsed_minutes"]

    return "", ""


def run_for_dataset(args, dataset_name: str, backbone_names: list[str], ensemble_name: str):
    set_seed(args.seed)
    low_data_suffix = build_low_data_suffix(args.train_samples_per_class)
    fusion_type = getattr(args, "fusion_type", "projected")
    proj_dim = getattr(args, "proj_dim", 256)
    fusion_suffix = f"proj{proj_dim}" if fusion_type == "projected" else "direct"
    run_name = f"{dataset_name}_{ensemble_name}_{fusion_suffix}_offline"
    if low_data_suffix:
        run_name = f"{run_name}_{low_data_suffix}"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"train_projected_global_probe_offline_{run_name}",
    )

    if tracker is not None:
        tracker.start()

    check_finite = not args.skip_feature_finite_check
    train_features, train_labels = load_features_for_split(
        dataset_name,
        backbone_names,
        "train",
        check_finite=check_finite,
    )
    val_features, val_labels = load_features_for_split(
        dataset_name,
        backbone_names,
        "val",
        check_finite=check_finite,
    )
    test_features, test_labels = load_features_for_split(
        dataset_name,
        backbone_names,
        "test",
        check_finite=check_finite,
    )
    validate_feature_dims_across_splits(
        backbone_names,
        train_features,
        val_features,
        test_features,
    )
    print_split_sanity_summary("train", train_features, train_labels)
    print_split_sanity_summary("val", val_features, val_labels)
    print_split_sanity_summary("test", test_features, test_labels)

    (train_labels, val_labels, test_labels), label_mapping = remap_labels(
        train_labels,
        val_labels,
        test_labels,
    )
    num_classes = len(label_mapping)

    feature_dims = [features.shape[1] for features in train_features]

    train_indices = select_samples_per_class_indices(
        train_labels,
        samples_per_class=args.train_samples_per_class,
        seed=args.seed,
    )
    train_features = [features[train_indices] for features in train_features]
    train_labels = train_labels[train_indices]

    train_loader = make_loader(train_features, train_labels, args.batch_size, shuffle=True)
    val_loader = make_loader(val_features, val_labels, args.batch_size, shuffle=False)
    test_loader = make_loader(test_features, test_labels, args.batch_size, shuffle=False)

    if fusion_type == "direct":
        model = DirectFeatureFusionModel(
            feature_dims=feature_dims,
            num_classes=num_classes,
            dropout=args.dropout,
            final_hidden_dim=args.final_hidden_dim,
        ).to(device)
    else:
        model = ProjectedFeatureFusionModel(
            feature_dims=feature_dims,
            num_classes=num_classes,
            proj_dim=proj_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            final_hidden_dim=args.final_hidden_dim,
        ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Dataset:", dataset_name)
    print("Ensemble:", ensemble_name)
    print("Run name:", run_name)
    print("Backbones:", ", ".join(backbone_names))
    print("Feature dims:", feature_dims)
    print("Fusion type:", fusion_type)
    print("Projected dim per backbone:", proj_dim if fusion_type == "projected" else 0)
    print("Final concat dim:", model.concat_dim)
    print("Num classes:", num_classes)
    print("Train samples per class:", args.train_samples_per_class or "all")
    print("Train samples used:", train_labels.numel())
    print("Total params:", total_params)
    print("Trainable params:", trainable_params)

    best_acc = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "backbone_names": backbone_names,
        "feature_dims": feature_dims,
        "fusion_type": fusion_type,
        "proj_dim": proj_dim if fusion_type == "projected" else 0,
        "concat_dim": model.concat_dim,
        "low_data": {
            "train_samples_per_class": args.train_samples_per_class,
            "train_samples_used": int(train_labels.numel()),
            "seed": args.seed,
        },
        "consistency_checks": {
            "labels_aligned_between_backbones": True,
            "feature_rows_match_labels": True,
            "feature_dims_match_across_splits": True,
            "feature_finite_check": check_finite,
        },
    }

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            *features, y = batch
            features = [feature.to(device) for feature in features]
            y = y.to(device)

            logits = model(features)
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
                f"Paths/best_projected_global_probe_offline_{run_name}.pth",
            )

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    model.load_state_dict(
        torch.load(
            f"Paths/best_projected_global_probe_offline_{run_name}.pth",
            map_location=device,
        )
    )
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for batch in test_loader:
            *features, y = batch
            features = [feature.to(device) for feature in features]
            y = y.to(device)

            logits = model(features)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    test_acc = correct / total
    test_preds, test_labels_cpu = collect_predictions_for_fusion(model, test_loader, device)
    test_metrics = compute_classification_metrics(test_preds, test_labels_cpu, num_classes)

    torch.save(
        history,
        f"Paths/history_projected_global_probe_offline_{run_name}.pt",
    )

    extraction_seconds, extraction_minutes = lookup_extraction_time(dataset_name, ensemble_name)
    feature_extraction_time = extraction_seconds if extraction_seconds != "" else "PREENCHER_MANUALMENTE"

    report_path = f"Paths/report_projected_global_probe_offline_{run_name}.txt"
    report_json_path = f"Paths/report_projected_global_probe_offline_{run_name}.json"
    report_data = {
        "run_name": run_name,
        "experiment_type": "projected_global_offline",
        "model_name": ensemble_name,
        "dataset_name": dataset_name,
        "backbone_names": backbone_names,
        "feature_dim": model.concat_dim,
        "fusion_type": fusion_type,
        "linear_probe_total_params": total_params,
        "linear_probe_trainable_params": trainable_params,
        "manual_fields": {
            "feature_extraction_time": feature_extraction_time,
            "backbone_total_params": "PREENCHER_MANUALMENTE",
            "backbone_trainable_params": "0 (backbones congelados)",
            "notes": "Fusao offline com projetores por backbone e classificador final.",
        },
        "label_mapping": label_mapping,
        "low_data": history["low_data"],
        "final_train_loss": history["train_loss"][-1],
        "final_val_loss": history["val_loss"][-1],
        "best_val_acc": best_acc,
        "test_acc": test_acc,
        "test_metrics": test_metrics,
        "consistency_checks": history["consistency_checks"],
    }

    write_detailed_report(report_data, report_path, report_json_path)
    append_experiment_summary(report_data)

    emissions = tracker.stop() if tracker is not None else None

    append_run_summary_row(
        {
            "dataset_name": dataset_name,
            "ensemble_name": ensemble_name,
            "run_name": run_name,
            "ensemble_size": len(backbone_names),
            "fusion_type": fusion_type,
            "proj_dim": proj_dim if fusion_type == "projected" else 0,
            "concat_dim": model.concat_dim,
            "num_classes": num_classes,
            "train_samples_per_class": args.train_samples_per_class,
            "train_samples_used": int(train_labels.numel()),
            "best_val_acc": best_acc,
            "test_acc": test_acc,
            "precision_macro": test_metrics["precision_macro"],
            "recall_macro": test_metrics["recall_macro"],
            "f1_macro": test_metrics["f1_macro"],
            "precision_weighted": test_metrics["precision_weighted"],
            "recall_weighted": test_metrics["recall_weighted"],
            "f1_weighted": test_metrics["f1_weighted"],
            "feature_extraction_total_seconds": extraction_seconds,
            "feature_extraction_total_minutes": extraction_minutes,
        }
    )

    print(f"\nBest Validation Accuracy: {best_acc:.4f}")
    print(f"Test Accuracy:            {test_acc:.4f}")
    print(f"Report saved to:          {report_path}")
    print(f"JSON report saved to:     {report_json_path}")
    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")

    return {
        "dataset_name": dataset_name,
        "ensemble_name": ensemble_name,
        "run_name": run_name,
        "seed": args.seed,
        "test_acc": test_acc,
        "f1_macro": test_metrics["f1_macro"],
        "f1_weighted": test_metrics["f1_weighted"],
        "test_metrics": test_metrics,
    }


def main():
    args = parse_args()
    backbone_names, ensemble_name = load_ensemble_backbones(args)
    dataset_names = [args.dataset.lower()] if args.dataset else DEFAULT_RGB_DATASETS

    for dataset_name in dataset_names:
        run_for_dataset(args, dataset_name, backbone_names, ensemble_name)


if __name__ == "__main__":
    main()
