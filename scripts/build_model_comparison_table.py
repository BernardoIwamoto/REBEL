import csv
import json
from pathlib import Path


PATHS_DIR = Path("Paths")
EXPERIMENT_SUMMARY_PATH = PATHS_DIR / "experiment_summary.csv"
BACKBONE_PARAMS_PATH = PATHS_DIR / "backbone_params.csv"
OUTPUT_CSV_PATH = PATHS_DIR / "model_comparison_table.csv"
OUTPUT_MD_PATH = PATHS_DIR / "model_comparison_table.md"


def load_experiment_rows():
    if not EXPERIMENT_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {EXPERIMENT_SUMMARY_PATH}")

    with open(EXPERIMENT_SUMMARY_PATH, newline="", encoding="utf-8") as csvfile:
        return list(csv.DictReader(csvfile))


def to_float(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def select_best_experiments(rows):
    best_by_run = {}

    for row in rows:
        run_name = row["run_name"]
        score = to_float(row, "test_acc")

        if run_name not in best_by_run or score > to_float(best_by_run[run_name], "test_acc"):
            best_by_run[run_name] = row

    return best_by_run


def load_inference_reports():
    reports_by_name = {}
    reports_by_backbones = {}

    for path in PATHS_DIR.glob("inference_*.json"):
        with open(path, encoding="utf-8") as f:
            report = json.load(f)

        model_name = report["model_name"]
        report_model_name = report.get("report_model_name", model_name)
        backbone_signature = "|".join(report.get("backbone_names", []))

        for key in {model_name, report_model_name}:
            current = reports_by_name.get(key)
            if current is None or report["num_images_measured"] > current["num_images_measured"]:
                reports_by_name[key] = report

        current = reports_by_backbones.get(backbone_signature)
        if current is None or report["num_images_measured"] > current["num_images_measured"]:
            reports_by_backbones[backbone_signature] = report

    return reports_by_name, reports_by_backbones


def load_backbone_params():
    if not BACKBONE_PARAMS_PATH.exists():
        return {}

    with open(BACKBONE_PARAMS_PATH, newline="", encoding="utf-8") as csvfile:
        rows = list(csv.DictReader(csvfile))

    return {
        row["run_name"]: row["backbone_total_params"]
        for row in rows
    }


def build_rows(best_experiments, inference_reports_by_name, inference_reports_by_backbones, backbone_params):
    rows = []

    for run_name, row in sorted(best_experiments.items()):
        backbone_signature = row["backbones"]
        inference = inference_reports_by_name.get(run_name)
        if inference is None:
            inference = inference_reports_by_backbones.get(backbone_signature)

        rows.append({
            "run_name": run_name,
            "feature_dim": row["feature_dim"],
            "backbones": row["backbones"],
            "backbone_total_params": backbone_params.get(
                run_name,
                backbone_params.get(backbone_signature.replace("|", "__"), row["backbone_total_params"])
            ),
            "best_val_acc": row["best_val_acc"],
            "test_acc": row["test_acc"],
            "flops_per_forward": inference["flops_per_forward"] if inference else "",
            "avg_image_time_ms": inference["avg_image_time_ms"] if inference else "",
            "throughput_images_per_second": inference["throughput_images_per_second"] if inference else "",
        })

    return rows


def write_csv(rows):
    fieldnames = [
        "run_name",
        "feature_dim",
        "backbones",
        "backbone_total_params",
        "best_val_acc",
        "test_acc",
        "flops_per_forward",
        "avg_image_time_ms",
        "throughput_images_per_second",
    ]

    with open(OUTPUT_CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=4):
    if value in ("", None):
        return ""

    if isinstance(value, int):
        return str(value)

    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value

    return f"{value:.{digits}f}"


def write_markdown(rows):
    headers = [
        "Model",
        "Feature Dim",
        "Backbone Params",
        "Best Val Acc",
        "Test Acc",
        "FLOPs",
        "Inference ms/img",
        "Throughput img/s",
    ]

    lines = [
        "# Model Comparison Table",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join([
                row["run_name"],
                row["feature_dim"],
                row["backbone_total_params"],
                fmt(row["best_val_acc"]),
                fmt(row["test_acc"]),
                fmt(row["flops_per_forward"]),
                fmt(row["avg_image_time_ms"], digits=3),
                fmt(row["throughput_images_per_second"], digits=3),
            ]) + " |"
        )

    with open(OUTPUT_MD_PATH, "w", encoding="utf-8") as mdfile:
        mdfile.write("\n".join(lines) + "\n")


def main():
    experiment_rows = load_experiment_rows()
    best_experiments = select_best_experiments(experiment_rows)
    inference_reports_by_name, inference_reports_by_backbones = load_inference_reports()
    backbone_params = load_backbone_params()
    rows = build_rows(best_experiments, inference_reports_by_name, inference_reports_by_backbones, backbone_params)

    rows.sort(
        key=lambda row: float(row["test_acc"]) if row["test_acc"] not in ("", None) else -1,
        reverse=True,
    )

    write_csv(rows)
    write_markdown(rows)

    print(f"Tabela CSV salva em: {OUTPUT_CSV_PATH}")
    print(f"Tabela Markdown salva em: {OUTPUT_MD_PATH}")
    print("Observacao: colunas de inferencia/FLOPs ficam vazias para modelos que ainda nao tiveram benchmark rodado.")


if __name__ == "__main__":
    main()
