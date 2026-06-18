import csv
import json
import os
from pathlib import Path

import torch


SUMMARY_CSV_PATH = "experiment_summary.csv"
SUMMARY_JSONL_PATH = "experiment_summary.jsonl"


def build_confusion_matrix(preds, labels, num_classes):
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    for true_label, pred_label in zip(labels, preds):
        confusion[true_label.long(), pred_label.long()] += 1

    return confusion


def compute_classification_metrics(preds, labels, num_classes):
    confusion = build_confusion_matrix(preds, labels, num_classes)

    true_positives = confusion.diag().to(torch.float64)
    false_positives = confusion.sum(dim=0).to(torch.float64) - true_positives
    false_negatives = confusion.sum(dim=1).to(torch.float64) - true_positives
    support = confusion.sum(dim=1).to(torch.float64)
    total = support.sum()

    precision_per_class = true_positives / (true_positives + false_positives).clamp_min(1.0)
    recall_per_class = true_positives / (true_positives + false_negatives).clamp_min(1.0)
    f1_per_class = 2 * precision_per_class * recall_per_class / (
        precision_per_class + recall_per_class
    ).clamp_min(1e-12)

    weights = support / total.clamp_min(1.0)

    metrics = {
        "accuracy": (preds == labels).to(torch.float64).mean().item(),
        "precision_macro": precision_per_class.mean().item(),
        "recall_macro": recall_per_class.mean().item(),
        "f1_macro": f1_per_class.mean().item(),
        "precision_weighted": (precision_per_class * weights).sum().item(),
        "recall_weighted": (recall_per_class * weights).sum().item(),
        "f1_weighted": (f1_per_class * weights).sum().item(),
        "confusion_matrix": confusion.tolist(),
        "per_class": [],
    }

    for class_idx in range(num_classes):
        metrics["per_class"].append({
            "class_index": class_idx,
            "support": int(support[class_idx].item()),
            "true_positives": int(true_positives[class_idx].item()),
            "false_positives": int(false_positives[class_idx].item()),
            "false_negatives": int(false_negatives[class_idx].item()),
            "precision": precision_per_class[class_idx].item(),
            "recall": recall_per_class[class_idx].item(),
            "f1": f1_per_class[class_idx].item(),
        })

    return metrics


def collect_predictions(model, loader, device):
    model.eval()
    preds = []
    labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)

            preds.append(torch.argmax(logits, dim=1).cpu())
            labels.append(y.cpu())

    return torch.cat(preds), torch.cat(labels)


def write_detailed_report(report_data, txt_path, json_path):
    lines = [
        f"Experiment type: {report_data['experiment_type']}",
        f"Model name: {report_data['model_name']}",
        f"Run name: {report_data['run_name']}",
        f"Backbones: {', '.join(report_data['backbone_names'])}",
        f"Feature dim: {report_data['feature_dim']}",
        f"Linear probe total params: {report_data['linear_probe_total_params']}",
        f"Linear probe trainable params: {report_data['linear_probe_trainable_params']}",
        f"Feature extraction time: {report_data['manual_fields']['feature_extraction_time']}",
        f"Backbone total params: {report_data['manual_fields']['backbone_total_params']}",
        f"Backbone trainable params: {report_data['manual_fields']['backbone_trainable_params']}",
        f"Notes: {report_data['manual_fields']['notes']}",
        "",
        "Final metrics:",
        f"  Train loss: {report_data['final_train_loss']:.4f}",
        f"  Val loss: {report_data['final_val_loss']:.4f}",
        f"  Best val acc: {report_data['best_val_acc']:.4f}",
        f"  Test acc: {report_data['test_metrics']['accuracy']:.4f}",
        f"  Test precision macro: {report_data['test_metrics']['precision_macro']:.4f}",
        f"  Test recall macro: {report_data['test_metrics']['recall_macro']:.4f}",
        f"  Test f1 macro: {report_data['test_metrics']['f1_macro']:.4f}",
        f"  Test precision weighted: {report_data['test_metrics']['precision_weighted']:.4f}",
        f"  Test recall weighted: {report_data['test_metrics']['recall_weighted']:.4f}",
        f"  Test f1 weighted: {report_data['test_metrics']['f1_weighted']:.4f}",
        "",
        "Per-class metrics:",
    ]

    for class_metrics in report_data["test_metrics"]["per_class"]:
        lines.append(
            "  "
            f"Class {class_metrics['class_index']}: "
            f"support={class_metrics['support']} | "
            f"TP={class_metrics['true_positives']} | "
            f"FP={class_metrics['false_positives']} | "
            f"FN={class_metrics['false_negatives']} | "
            f"precision={class_metrics['precision']:.4f} | "
            f"recall={class_metrics['recall']:.4f} | "
            f"f1={class_metrics['f1']:.4f}"
        )

    lines.extend([
        "",
        "Confusion matrix:",
    ])

    for row in report_data["test_metrics"]["confusion_matrix"]:
        lines.append("  " + " ".join(str(value) for value in row))

    with open(txt_path, "w", encoding="utf-8") as report_file:
        report_file.write("\n".join(lines) + "\n")

    with open(json_path, "w", encoding="utf-8") as report_file:
        json.dump(report_data, report_file, indent=2)


def append_summary_row(report_data):
    summary_parent = Path(SUMMARY_CSV_PATH).parent
    if str(summary_parent) != ".":
        summary_parent.mkdir(parents=True, exist_ok=True)

    row = {
        "experiment_type": report_data["experiment_type"],
        "model_name": report_data["model_name"],
        "run_name": report_data["run_name"],
        "backbones": "|".join(report_data["backbone_names"]),
        "feature_dim": report_data["feature_dim"],
        "linear_probe_total_params": report_data["linear_probe_total_params"],
        "linear_probe_trainable_params": report_data["linear_probe_trainable_params"],
        "feature_extraction_time": report_data["manual_fields"]["feature_extraction_time"],
        "backbone_total_params": report_data["manual_fields"]["backbone_total_params"],
        "backbone_trainable_params": report_data["manual_fields"]["backbone_trainable_params"],
        "final_train_loss": report_data["final_train_loss"],
        "final_val_loss": report_data["final_val_loss"],
        "best_val_acc": report_data["best_val_acc"],
        "test_acc": report_data["test_metrics"]["accuracy"],
        "precision_macro": report_data["test_metrics"]["precision_macro"],
        "recall_macro": report_data["test_metrics"]["recall_macro"],
        "f1_macro": report_data["test_metrics"]["f1_macro"],
        "precision_weighted": report_data["test_metrics"]["precision_weighted"],
        "recall_weighted": report_data["test_metrics"]["recall_weighted"],
        "f1_weighted": report_data["test_metrics"]["f1_weighted"],
        "notes": report_data["manual_fields"]["notes"],
    }

    file_exists = os.path.exists(SUMMARY_CSV_PATH)
    with open(SUMMARY_CSV_PATH, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    with open(SUMMARY_JSONL_PATH, "a", encoding="utf-8") as jsonl_file:
        jsonl_file.write(json.dumps(row) + "\n")
