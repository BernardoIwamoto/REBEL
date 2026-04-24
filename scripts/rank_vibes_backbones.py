import argparse
import csv
from collections import defaultdict
from pathlib import Path


DEFAULT_MIN_TEST_ACC = 0.85
DEFAULT_TOP_K = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Consolida os resultados antigos do VIBES para escolher backbones "
            "leves e bons candidatos ao ensemble geral."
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
        "--min-test-acc",
        type=float,
        default=DEFAULT_MIN_TEST_ACC,
        help="Acuracia minima de teste para considerar um backbone viavel.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Quantidade de backbones na shortlist final.",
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


def choose_best_per_csv(rows):
    best = {}
    for row in rows:
        key = (row["dataset_file"], row["model_name"])
        current = best.get(key)
        candidate_rank = (row["score_test"], row["score_val"], -row["time_seconds"])
        if current is None or candidate_rank > (
            current["score_test"],
            current["score_val"],
            -current["time_seconds"],
        ):
            best[key] = row
    return list(best.values())


def choose_best_per_family(rows):
    best = {}
    for row in rows:
        key = (row["dataset_family"], row["model_name"])
        current = best.get(key)
        candidate_rank = (row["score_test"], row["score_val"], -row["time_seconds"])
        if current is None or candidate_rank > (
            current["score_test"],
            current["score_val"],
            -current["time_seconds"],
        ):
            best[key] = row
    return list(best.values())


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_model_to_family_rows(best_per_family_rows):
    grouped = defaultdict(dict)
    families = set()
    for row in best_per_family_rows:
        grouped[row["model_name"]][row["dataset_family"]] = row
        families.add(row["dataset_family"])
    return grouped, sorted(families)


def build_actual_best_per_family(best_per_family_rows):
    best_rows = []
    grouped = defaultdict(list)
    for row in best_per_family_rows:
        grouped[row["dataset_family"]].append(row)

    for dataset_family, rows in sorted(grouped.items()):
        winner = max(
            rows,
            key=lambda row: (row["score_test"], row["score_val"], -row["time_seconds"]),
        )
        best_rows.append(
            {
                "target_dataset_family": dataset_family,
                "selected_model_name": winner["model_name"],
                "selection_rule": "best_on_target_dataset",
                "selected_classifier": winner["classifier"],
                "selected_from_families": dataset_family,
                "selected_avg_test": winner["score_test"],
                "selected_avg_val": winner["score_val"],
                "selected_avg_time_seconds": winner["time_seconds"],
                "target_test_acc": winner["score_test"],
                "target_val_acc": winner["score_val"],
                "target_time_seconds": winner["time_seconds"],
            }
        )

    return best_rows


def build_overall_model_rows(model_to_family_rows, families, min_test_acc):
    rows = []
    for model_name, family_rows in model_to_family_rows.items():
        available_rows = [family_rows[family] for family in families if family in family_rows]
        if not available_rows:
            continue

        avg_test = sum(row["score_test"] for row in available_rows) / len(available_rows)
        avg_val = sum(row["score_val"] for row in available_rows) / len(available_rows)
        avg_time = sum(row["time_seconds"] for row in available_rows) / len(available_rows)
        min_test = min(row["score_test"] for row in available_rows)
        families_passing = sorted(
            row["dataset_family"]
            for row in available_rows
            if row["score_test"] >= min_test_acc
        )

        rows.append(
            {
                "model_name": model_name,
                "families_available": len(available_rows),
                "families_passing_threshold": len(families_passing),
                "families_passed": "|".join(families_passing),
                "avg_test_acc": avg_test,
                "avg_val_acc": avg_val,
                "avg_time_seconds": avg_time,
                "min_test_acc": min_test,
            }
        )

    return sorted(
        rows,
        key=lambda row: (-row["avg_test_acc"], row["avg_time_seconds"], -row["families_passing_threshold"], row["model_name"]),
    )


def build_best_overall_per_target(overall_rows, model_to_family_rows, families):
    if not overall_rows:
        return []

    best_overall = overall_rows[0]["model_name"]
    rows = []
    for target_family in families:
        target_row = model_to_family_rows[best_overall][target_family]
        rows.append(
            {
                "target_dataset_family": target_family,
                "selected_model_name": best_overall,
                "selection_rule": "best_overall_average_on_all_families",
                "selected_classifier": target_row["classifier"],
                "selected_from_families": "|".join(families),
                "selected_avg_test": overall_rows[0]["avg_test_acc"],
                "selected_avg_val": overall_rows[0]["avg_val_acc"],
                "selected_avg_time_seconds": overall_rows[0]["avg_time_seconds"],
                "target_test_acc": target_row["score_test"],
                "target_val_acc": target_row["score_val"],
                "target_time_seconds": target_row["time_seconds"],
            }
        )
    return rows


def build_leave_one_out_rankings(model_to_family_rows, families, min_test_acc):
    ranking_rows = []
    best_rows = []

    for target_family in families:
        source_families = [family for family in families if family != target_family]
        candidates = []

        for model_name, family_rows in model_to_family_rows.items():
            if target_family not in family_rows:
                continue
            if any(source_family not in family_rows for source_family in source_families):
                continue

            source_rows = [family_rows[source_family] for source_family in source_families]
            source_scores = [row["score_test"] for row in source_rows]
            source_vals = [row["score_val"] for row in source_rows]
            source_times = [row["time_seconds"] for row in source_rows]

            passes_threshold = min(source_scores) >= min_test_acc
            candidate = {
                "target_dataset_family": target_family,
                "selected_model_name": model_name,
                "selected_classifier": family_rows[target_family]["classifier"],
                "source_families": "|".join(source_families),
                "source_avg_test_acc": sum(source_scores) / len(source_scores),
                "source_avg_val_acc": sum(source_vals) / len(source_vals),
                "source_avg_time_seconds": sum(source_times) / len(source_times),
                "source_min_test_acc": min(source_scores),
                "passes_threshold_on_all_source_families": passes_threshold,
                "target_test_acc": family_rows[target_family]["score_test"],
                "target_val_acc": family_rows[target_family]["score_val"],
                "target_time_seconds": family_rows[target_family]["time_seconds"],
            }
            candidates.append(candidate)

        ranked_candidates = sorted(
            candidates,
            key=lambda row: (
                not row["passes_threshold_on_all_source_families"],
                -row["source_avg_test_acc"],
                row["source_avg_time_seconds"],
                row["selected_model_name"],
            ),
        )

        for rank, row in enumerate(ranked_candidates, start=1):
            ranking_rows.append({"rank": rank, **row})

        if ranked_candidates:
            best_candidate = ranked_candidates[0]
            best_rows.append(
                {
                    "target_dataset_family": target_family,
                    "selected_model_name": best_candidate["selected_model_name"],
                    "selection_rule": "best_average_on_other_three_families",
                    "selected_classifier": best_candidate["selected_classifier"],
                    "selected_from_families": best_candidate["source_families"],
                    "selected_avg_test": best_candidate["source_avg_test_acc"],
                    "selected_avg_val": best_candidate["source_avg_val_acc"],
                    "selected_avg_time_seconds": best_candidate["source_avg_time_seconds"],
                    "target_test_acc": best_candidate["target_test_acc"],
                    "target_val_acc": best_candidate["target_val_acc"],
                    "target_time_seconds": best_candidate["target_time_seconds"],
                }
            )

    return ranking_rows, best_rows


def build_ensemble_candidates(model_to_family_rows, families, min_test_acc):
    rows = []
    for model_name, family_rows in model_to_family_rows.items():
        available_rows = [family_rows[family] for family in families if family in family_rows]
        if not available_rows:
            continue

        families_passing = sorted(
            row["dataset_family"]
            for row in available_rows
            if row["score_test"] >= min_test_acc
        )
        if len(families_passing) < len(families) - 1:
            continue

        passing_rows = [row for row in available_rows if row["score_test"] >= min_test_acc]
        rows.append(
            {
                "model_name": model_name,
                "families_passing_threshold": len(families_passing),
                "families_passed": "|".join(families_passing),
                "avg_test_acc_passing": sum(row["score_test"] for row in passing_rows) / len(passing_rows),
                "avg_val_acc_passing": sum(row["score_val"] for row in passing_rows) / len(passing_rows),
                "avg_time_seconds_passing": sum(row["time_seconds"] for row in passing_rows) / len(passing_rows),
                "min_test_acc_passing": min(row["score_test"] for row in passing_rows),
                "max_test_acc_passing": max(row["score_test"] for row in passing_rows),
            }
        )

    return sorted(
        rows,
        key=lambda row: (
            row["avg_time_seconds_passing"],
            -row["avg_test_acc_passing"],
            -row["families_passing_threshold"],
            row["model_name"],
        ),
    )


def write_markdown_summary(
    path: Path,
    min_test_acc: float,
    top_k: int,
    actual_best_rows,
    overall_rows,
    best_overall_per_target_rows,
    leave_one_out_best_rows,
    ensemble_candidates,
):
    best_overall_model = overall_rows[0] if overall_rows else None

    lines = [
        "# VIBES Backbone Selection",
        "",
        f"- Minimum test accuracy threshold: `{min_test_acc:.2f}`",
        f"- Shortlist size for ensemble candidates: `{top_k}`",
        "",
        "## Goal",
        "",
        "This consolidation supports the new experimental story:",
        "1. Compare the ensemble against the best backbone for each dataset.",
        "2. Compare the ensemble against the best fixed backbone overall.",
        "3. Compare the ensemble against the best backbone chosen without seeing the target dataset, using only the other datasets.",
        "",
        "## Best backbone on each target dataset",
        "",
        "| Dataset | Backbone | Test Acc | Time (s) |",
        "| --- | --- | --- | --- |",
    ]

    for row in actual_best_rows:
        lines.append(
            f"| {row['target_dataset_family']} | {row['selected_model_name']} | "
            f"{float(row['target_test_acc']):.4f} | {float(row['target_time_seconds']):.6f} |"
        )

    lines.extend([
        "",
        "## Best overall fixed backbone",
        "",
    ])

    if best_overall_model is not None:
        lines.extend(
            [
                f"- Backbone: `{best_overall_model['model_name']}`",
                f"- Average test accuracy on the 4 families: `{float(best_overall_model['avg_test_acc']):.4f}`",
                f"- Average inference time: `{float(best_overall_model['avg_time_seconds']):.6f}` seconds",
                f"- Families above threshold: `{best_overall_model['families_passed']}`",
            ]
        )
    else:
        lines.append("- No overall model found.")

    lines.extend([
        "",
        "## Leave-One-Dataset-Out choice",
        "",
        "| Target Dataset | Selected Backbone | Avg Test on Other 3 | Target Test Acc | Target Time (s) |",
        "| --- | --- | --- | --- | --- |",
    ])

    for row in leave_one_out_best_rows:
        lines.append(
            f"| {row['target_dataset_family']} | {row['selected_model_name']} | "
            f"{float(row['selected_avg_test']):.4f} | {float(row['target_test_acc']):.4f} | "
            f"{float(row['target_time_seconds']):.6f} |"
        )

    lines.extend([
        "",
        "## Top ensemble candidates",
        "",
        "| Rank | Backbone | Families Passed | Avg Test (Passing) | Avg Time (Passing, s) |",
        "| --- | --- | --- | --- | --- |",
    ])

    for idx, row in enumerate(ensemble_candidates[:top_k], start=1):
        lines.append(
            f"| {idx} | {row['model_name']} | {row['families_passed']} | "
            f"{float(row['avg_test_acc_passing']):.4f} | {float(row['avg_time_seconds_passing']):.6f} |"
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

    best_per_csv = choose_best_per_csv(rows)
    best_per_family = choose_best_per_family(best_per_csv)
    model_to_family_rows, families = build_model_to_family_rows(best_per_family)

    actual_best_rows = build_actual_best_per_family(best_per_family)
    overall_rows = build_overall_model_rows(model_to_family_rows, families, args.min_test_acc)
    best_overall_per_target_rows = build_best_overall_per_target(overall_rows, model_to_family_rows, families)
    leave_one_out_rankings, leave_one_out_best_rows = build_leave_one_out_rankings(
        model_to_family_rows,
        families,
        args.min_test_acc,
    )
    ensemble_candidates = build_ensemble_candidates(model_to_family_rows, families, args.min_test_acc)

    best_per_fields = [
        "dataset_file",
        "dataset_family",
        "model_name",
        "classifier",
        "score_val",
        "score_test",
        "time_seconds",
    ]
    selection_fields = [
        "target_dataset_family",
        "selected_model_name",
        "selection_rule",
        "selected_classifier",
        "selected_from_families",
        "selected_avg_test",
        "selected_avg_val",
        "selected_avg_time_seconds",
        "target_test_acc",
        "target_val_acc",
        "target_time_seconds",
    ]
    overall_fields = [
        "model_name",
        "families_available",
        "families_passing_threshold",
        "families_passed",
        "avg_test_acc",
        "avg_val_acc",
        "avg_time_seconds",
        "min_test_acc",
    ]
    loo_ranking_fields = [
        "target_dataset_family",
        "rank",
        "selected_model_name",
        "selected_classifier",
        "source_families",
        "source_avg_test_acc",
        "source_avg_val_acc",
        "source_avg_time_seconds",
        "source_min_test_acc",
        "passes_threshold_on_all_source_families",
        "target_test_acc",
        "target_val_acc",
        "target_time_seconds",
    ]
    ensemble_fields = [
        "model_name",
        "families_passing_threshold",
        "families_passed",
        "avg_test_acc_passing",
        "avg_val_acc_passing",
        "avg_time_seconds_passing",
        "min_test_acc_passing",
        "max_test_acc_passing",
    ]

    write_csv(output_dir / "best_per_csv.csv", best_per_csv, best_per_fields)
    write_csv(output_dir / "best_per_family.csv", best_per_family, best_per_fields)
    write_csv(output_dir / "best_backbone_per_dataset.csv", actual_best_rows, selection_fields)
    write_csv(output_dir / "overall_model_ranking.csv", overall_rows, overall_fields)
    write_csv(output_dir / "best_overall_backbone_per_dataset.csv", best_overall_per_target_rows, selection_fields)
    write_csv(output_dir / "leave_one_out_ranking.csv", leave_one_out_rankings, loo_ranking_fields)
    write_csv(output_dir / "best_leave_one_out_backbone_per_dataset.csv", leave_one_out_best_rows, selection_fields)
    write_csv(output_dir / "ensemble_candidates.csv", ensemble_candidates, ensemble_fields)
    write_csv(output_dir / f"top_{args.top_k}_ensemble_candidates.csv", ensemble_candidates[:args.top_k], ensemble_fields)

    write_markdown_summary(
        output_dir / "README.md",
        args.min_test_acc,
        args.top_k,
        actual_best_rows,
        overall_rows,
        best_overall_per_target_rows,
        leave_one_out_best_rows,
        ensemble_candidates,
    )

    print(f"Resultados salvos em: {output_dir}")
    print(f"Threshold de teste usado: {args.min_test_acc:.2f}")
    print(f"Datasets considerados: {', '.join(families)}")
    print("Arquivos principais:")
    print(f"  - {output_dir / 'best_backbone_per_dataset.csv'}")
    print(f"  - {output_dir / 'overall_model_ranking.csv'}")
    print(f"  - {output_dir / 'best_overall_backbone_per_dataset.csv'}")
    print(f"  - {output_dir / 'leave_one_out_ranking.csv'}")
    print(f"  - {output_dir / 'best_leave_one_out_backbone_per_dataset.csv'}")
    print(f"  - {output_dir / f'top_{args.top_k}_ensemble_candidates.csv'}")
    print(f"  - {output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
