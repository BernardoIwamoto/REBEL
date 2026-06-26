import csv
import json
from pathlib import Path

DEFAULT_POOL_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
DEFAULT_OUTPUT_JSON = Path("Paths/vibes_backbone_selection/b_light_snapshot.json")
CANDIDATE_POOL_SIZE = 80


def load_pool(pool_csv: Path):
    with open(pool_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Candidate pool is empty: {pool_csv}")
    return rows


def restrict_to_lightweight_pool(pool_rows: list[dict], candidate_pool_size: int):
    sorted_rows = sorted(
        pool_rows,
        key=lambda row: (
            float(row["avg_family_time_seconds"]),
            float(row["max_family_time_seconds"]),
            row["model_name"],
        ),
    )
    return sorted_rows[:candidate_pool_size]


def main():
    pool_rows = load_pool(DEFAULT_POOL_CSV)
    restricted = restrict_to_lightweight_pool(pool_rows, CANDIDATE_POOL_SIZE)

    snapshot = {
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "source_csv": str(DEFAULT_POOL_CSV),
        "source_csv_row_count": len(pool_rows),
        "backbone_names": [row["model_name"] for row in restricted],
        "rows": [
            {
                "model_name": row["model_name"],
                "family": row["family"],
                "architecture_group": row["architecture_group"],
                "pretraining_group": row["pretraining_group"],
                "avg_family_time_seconds": row["avg_family_time_seconds"],
                "max_family_time_seconds": row["max_family_time_seconds"],
                "avg_test_acc_report": row["avg_test_acc_report"],
                "families_available_list": row["families_available_list"],
            }
            for row in restricted
        ],
    }

    DEFAULT_OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    print(f"B_light snapshot salvo em: {DEFAULT_OUTPUT_JSON}")
    print(f"Total de candidatos no CSV fonte: {len(pool_rows)}")
    print(f"Total de candidatos no snapshot (top-{CANDIDATE_POOL_SIZE}): {len(restricted)}")
    print("\nBackbones no snapshot:")
    for i, name in enumerate(snapshot["backbone_names"], start=1):
        print(f"  {i:02d}. {name}")


if __name__ == "__main__":
    main()