import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.diverse_ensemble import (
    infer_architecture_group,
    infer_family,
    infer_pretraining_group,
)


DEFAULT_TOP_K = 10
DEFAULT_REQUIRED_FAMILIES = 4


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Consolida os resultados antigos do VIBES priorizando tempo. "
            "Nao usa qualquer filtro por acuracia para montar o pool leve."
        )
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Pasta com os CSVs antigos do VIBES.",
    )
    parser.add_argument(
        "--output-dir",
        default="Paths/vibes_backbone_selection",
        help="Pasta onde os rankings consolidados serao salvos.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Quantidade de backbones a destacar no topo do ranking leve.",
    )
    parser.add_argument(
        "--required-families",
        type=int,
        default=DEFAULT_REQUIRED_FAMILIES,
        help=(
            "Quantidade minima de familias em que o backbone precisa aparecer "
            "para entrar no pool principal do ensemble."
        ),
    )
    return parser.parse_args()


def dataset_family_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    if stem.startswith("flowers102"):
        return "flowers102"
    if stem.startswith("cifar10"):
        return "cifar10"
    if stem.startswith("eurosat"):
        return "eurosat"
    if stem.startswith("gtsrb"):
        return "gtsrb"
    return stem.split("_")[0]


def read_results(results_dir: Path):
    rows = []
    for path in sorted(results_dir.glob("*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "dataset_file": path.name,
                        "dataset_family": dataset_family_from_filename(path.name),
                        "model_name": row["model_name"],
                        "classifier": row["classifier"],
                        "score_val": float(row["score_val_1"]),
                        "score_test": float(row["score_test_1"]),
                        "time_seconds": float(row["time_1"]),
                    }
                )
    return rows


def choose_fastest_per_csv(rows):
    best = {}
    for row in rows:
        key = (row["dataset_file"], row["model_name"])
        current = best.get(key)
        candidate_rank = (row["time_seconds"], row["classifier"], -row["score_test"], -row["score_val"])
        if current is None or candidate_rank < (
            current["time_seconds"],
            current["classifier"],
            -current["score_test"],
            -current["score_val"],
        ):
            best[key] = row
    return list(best.values())


def aggregate_per_family(fastest_per_csv_rows):
    grouped = defaultdict(list)
    for row in fastest_per_csv_rows:
        grouped[(row["dataset_family"], row["model_name"])].append(row)

    aggregated = []
    for (dataset_family, model_name), rows in grouped.items():
        rows = sorted(rows, key=lambda item: item["dataset_file"])
        avg_time = sum(row["time_seconds"] for row in rows) / len(rows)
        avg_test = sum(row["score_test"] for row in rows) / len(rows)
        avg_val = sum(row["score_val"] for row in rows) / len(rows)
        aggregated.append(
            {
                "dataset_family": dataset_family,
                "model_name": model_name,
                "family": infer_family(model_name),
                "architecture_group": infer_architecture_group(model_name),
                "pretraining_group": infer_pretraining_group(model_name),
                "dataset_files_count": len(rows),
                "dataset_files": "|".join(row["dataset_file"] for row in rows),
                "classifiers_used": "|".join(row["classifier"] for row in rows),
                "avg_time_seconds": avg_time,
                "min_time_seconds": min(row["time_seconds"] for row in rows),
                "max_time_seconds": max(row["time_seconds"] for row in rows),
                "avg_test_acc_report": avg_test,
                "avg_val_acc_report": avg_val,
            }
        )

    return sorted(
        aggregated,
        key=lambda row: (
            row["dataset_family"],
            row["avg_time_seconds"],
            row["min_time_seconds"],
            row["model_name"],
        ),
    )


def build_model_to_family_rows(per_family_rows):
    grouped = defaultdict(dict)
    families = set()
    for row in per_family_rows:
        grouped[row["model_name"]][row["dataset_family"]] = row
        families.add(row["dataset_family"])
    return grouped, sorted(families)


def build_fastest_per_family(per_family_rows):
    grouped = defaultdict(list)
    for row in per_family_rows:
        grouped[row["dataset_family"]].append(row)

    fastest_rows = []
    for dataset_family, rows in sorted(grouped.items()):
        winner = min(
            rows,
            key=lambda row: (row["avg_time_seconds"], row["min_time_seconds"], row["model_name"]),
        )
        fastest_rows.append({"rank": 1, **winner})
    return fastest_rows


def build_overall_time_rows(model_to_family_rows, families):
    rows = []
    for model_name, family_rows in model_to_family_rows.items():
        available = [family_rows[family] for family in families if family in family_rows]
        if not available:
            continue

        family_times = {row["dataset_family"]: row["avg_time_seconds"] for row in available}
        avg_time = sum(family_times.values()) / len(family_times)
        min_time = min(family_times.values())
        max_time = max(family_times.values())
        rows.append(
            {
                "model_name": model_name,
                "family": infer_family(model_name),
                "architecture_group": infer_architecture_group(model_name),
                "pretraining_group": infer_pretraining_group(model_name),
                "families_available": len(available),
                "families_available_list": "|".join(sorted(family_times)),
                "avg_family_time_seconds": avg_time,
                "min_family_time_seconds": min_time,
                "max_family_time_seconds": max_time,
                "avg_test_acc_report": sum(row["avg_test_acc_report"] for row in available) / len(available),
                "avg_val_acc_report": sum(row["avg_val_acc_report"] for row in available) / len(available),
                "time_cifar10_seconds": family_times.get("cifar10", ""),
                "time_eurosat_seconds": family_times.get("eurosat", ""),
                "time_flowers102_seconds": family_times.get("flowers102", ""),
                "time_gtsrb_seconds": family_times.get("gtsrb", ""),
            }
        )

    return sorted(
        rows,
        key=lambda row: (
            -row["families_available"],
            row["avg_family_time_seconds"],
            row["max_family_time_seconds"],
            row["model_name"],
        ),
    )


def build_lightweight_candidate_pool(overall_rows, required_families):
    filtered = [row for row in overall_rows if row["families_available"] >= required_families]
    return sorted(
        filtered,
        key=lambda row: (
            row["avg_family_time_seconds"],
            row["max_family_time_seconds"],
            row["model_name"],
        ),
    )


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown_summary(path: Path, families, top_k, fastest_rows, pool_rows):
    lines = [
        "# VIBES Lightweight Backbone Ranking",
        "",
        "This ranking is intentionally driven by time first.",
        "No accuracy threshold is used to build the lightweight pool for the ensembles.",
        "",
        f"- Dataset families: `{', '.join(families)}`",
        f"- Top lightweight backbones highlighted: `{top_k}`",
        "",
        "## Fastest Backbone Per Dataset Family",
        "",
        "| Dataset Family | Backbone | Avg Time (s) | Architecture | Pretraining |",
        "| --- | --- | --- | --- | --- |",
    ]

    for row in fastest_rows:
        lines.append(
            f"| {row['dataset_family']} | {row['model_name']} | "
            f"{float(row['avg_time_seconds']):.6f} | {row['architecture_group']} | {row['pretraining_group']} |"
        )

    lines.extend(
        [
            "",
            "## Top Lightweight Candidate Pool",
            "",
            "| Rank | Backbone | Families | Avg Family Time (s) | Max Family Time (s) | Architecture | Pretraining |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for rank, row in enumerate(pool_rows[:top_k], start=1):
        lines.append(
            f"| {rank} | {row['model_name']} | {row['families_available_list']} | "
            f"{float(row['avg_family_time_seconds']):.6f} | {float(row['max_family_time_seconds']):.6f} | "
            f"{row['architecture_group']} | {row['pretraining_group']} |"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    rows = read_results(results_dir)
    if not rows:
        raise SystemExit(f"Nenhum CSV encontrado em {results_dir}")

    fastest_per_csv = choose_fastest_per_csv(rows)
    per_family_rows = aggregate_per_family(fastest_per_csv)
    model_to_family_rows, families = build_model_to_family_rows(per_family_rows)
    fastest_rows = build_fastest_per_family(per_family_rows)
    overall_rows = build_overall_time_rows(model_to_family_rows, families)
    lightweight_pool = build_lightweight_candidate_pool(overall_rows, args.required_families)

    fastest_per_csv_fields = [
        "dataset_file",
        "dataset_family",
        "model_name",
        "classifier",
        "score_val",
        "score_test",
        "time_seconds",
    ]
    family_fields = [
        "dataset_family",
        "model_name",
        "family",
        "architecture_group",
        "pretraining_group",
        "dataset_files_count",
        "dataset_files",
        "classifiers_used",
        "avg_time_seconds",
        "min_time_seconds",
        "max_time_seconds",
        "avg_test_acc_report",
        "avg_val_acc_report",
    ]
    overall_fields = [
        "model_name",
        "family",
        "architecture_group",
        "pretraining_group",
        "families_available",
        "families_available_list",
        "avg_family_time_seconds",
        "min_family_time_seconds",
        "max_family_time_seconds",
        "avg_test_acc_report",
        "avg_val_acc_report",
        "time_cifar10_seconds",
        "time_eurosat_seconds",
        "time_flowers102_seconds",
        "time_gtsrb_seconds",
    ]

    write_csv(output_dir / "fastest_per_csv.csv", fastest_per_csv, fastest_per_csv_fields)
    write_csv(output_dir / "fastest_per_family.csv", per_family_rows, family_fields)
    write_csv(output_dir / "fastest_backbone_per_dataset_family.csv", fastest_rows, ["rank", *family_fields])
    write_csv(output_dir / "overall_time_ranking.csv", overall_rows, overall_fields)
    write_csv(output_dir / "lightweight_candidate_pool.csv", lightweight_pool, overall_fields)
    write_csv(output_dir / f"top_{args.top_k}_lightweight_backbones.csv", lightweight_pool[: args.top_k], overall_fields)

    write_markdown_summary(
        output_dir / "README.md",
        families,
        args.top_k,
        fastest_rows,
        lightweight_pool,
    )

    print(f"Resultados salvos em: {output_dir}")
    print(f"Familias consideradas: {', '.join(families)}")
    print(f"Pool leve principal: {output_dir / 'lightweight_candidate_pool.csv'}")
    print(f"Top {args.top_k}: {output_dir / f'top_{args.top_k}_lightweight_backbones.csv'}")


if __name__ == "__main__":
    main()
