import csv
import os
from pathlib import Path

MPLCONFIGDIR = Path("Paths/.matplotlib")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPLCONFIGDIR.resolve())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TABLE_PATH = Path("Paths/model_comparison_table.csv")
OUTPUT_DIR = Path("Paths/scatter_plots")


def load_rows():
    with open(TABLE_PATH, newline="", encoding="utf-8") as csvfile:
        rows = list(csv.DictReader(csvfile))

    parsed = []
    for row in rows:
        parsed.append({
            "run_name": row["run_name"],
            "feature_dim": int(row["feature_dim"]) if row["feature_dim"] else None,
            "backbone_total_params": int(row["backbone_total_params"]) if row["backbone_total_params"] else None,
            "best_val_acc": float(row["best_val_acc"]) if row["best_val_acc"] else None,
            "test_acc": float(row["test_acc"]) if row["test_acc"] else None,
            "flops_per_forward": int(row["flops_per_forward"]) if row["flops_per_forward"] else None,
            "avg_image_time_ms": float(row["avg_image_time_ms"]) if row["avg_image_time_ms"] else None,
            "throughput_images_per_second": float(row["throughput_images_per_second"]) if row["throughput_images_per_second"] else None,
        })

    return parsed


def save_scatter(rows, x_key, y_key, title, filename, x_label, y_label, log_x=False, log_y=False):
    filtered = [
        row for row in rows
        if row[x_key] is not None and row[y_key] is not None
    ]

    if not filtered:
        return

    plt.figure(figsize=(10, 7))

    for row in filtered:
        x = row[x_key]
        y = row[y_key]
        plt.scatter(x, y, s=80)
        plt.annotate(
            row["run_name"],
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )

    if log_x:
        plt.xscale("log")
    if log_y:
        plt.yscale("log")

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    rows = load_rows()

    save_scatter(
        rows,
        x_key="backbone_total_params",
        y_key="flops_per_forward",
        title="Num Params vs FLOPs",
        filename="num_params_vs_flops.png",
        x_label="Backbone total params",
        y_label="FLOPs per forward",
        log_x=True,
        log_y=True,
    )

    save_scatter(
        rows,
        x_key="backbone_total_params",
        y_key="avg_image_time_ms",
        title="Num Params vs Inference Time",
        filename="num_params_vs_time.png",
        x_label="Backbone total params",
        y_label="Average inference time (ms/img)",
        log_x=True,
        log_y=True,
    )

    save_scatter(
        rows,
        x_key="avg_image_time_ms",
        y_key="flops_per_forward",
        title="Inference Time vs FLOPs",
        filename="time_vs_flops.png",
        x_label="Average inference time (ms/img)",
        y_label="FLOPs per forward",
        log_x=True,
        log_y=True,
    )

    save_scatter(
        rows,
        x_key="avg_image_time_ms",
        y_key="test_acc",
        title="Inference Time vs Test Accuracy",
        filename="time_vs_test_acc.png",
        x_label="Average inference time (ms/img)",
        y_label="Test accuracy",
        log_x=True,
        log_y=False,
    )

    save_scatter(
        rows,
        x_key="flops_per_forward",
        y_key="test_acc",
        title="FLOPs vs Test Accuracy",
        filename="flops_vs_test_acc.png",
        x_label="FLOPs per forward",
        y_label="Test accuracy",
        log_x=True,
        log_y=False,
    )

    save_scatter(
        rows,
        x_key="backbone_total_params",
        y_key="test_acc",
        title="Num Params vs Test Accuracy",
        filename="num_params_vs_test_acc.png",
        x_label="Backbone total params",
        y_label="Test accuracy",
        log_x=True,
        log_y=False,
    )

    print(f"Scatter plots salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
