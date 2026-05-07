import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.diverse_ensemble import (
    BackboneMetadata,
    candidate_score,
    infer_architecture_group,
    infer_family,
    infer_pretraining_group,
)


DEFAULT_INPUT = "Paths/vibes_backbone_selection/ensemble_candidates.csv"
DEFAULT_OUTPUT_DIR = "Paths/vibes_backbone_selection/diverse_ensembles"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Constroi ensembles diversos de 4 a 10 backbones a partir dos candidatos do VIBES."
    )
    parser.add_argument("--input-csv", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=80,
        help="Quantidade de candidatos mais baratos considerados na busca gulosa.",
    )
    return parser.parse_args()


def load_candidates(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    metadata = []
    for row in rows:
        metadata.append(
            BackboneMetadata(
                model_name=row["model_name"],
                family=infer_family(row["model_name"]),
                architecture_group=infer_architecture_group(row["model_name"]),
                pretraining_group=infer_pretraining_group(row["model_name"]),
                avg_time_seconds=float(row["avg_time_seconds_passing"]),
                avg_test_acc=float(row["avg_test_acc_passing"]),
                families_passed=tuple(row["families_passed"].split("|")) if row["families_passed"] else tuple(),
            )
        )
    return metadata


def build_one_ensemble(candidates: list[BackboneMetadata], size: int):
    selected: list[BackboneMetadata] = []
    remaining = candidates[:]

    while remaining and len(selected) < size:
        best_candidate = min(
            remaining,
            key=lambda candidate: candidate_score(selected, candidate),
        )
        selected.append(best_candidate)
        remaining = [candidate for candidate in remaining if candidate.model_name != best_candidate.model_name]

    return selected


def summarize_ensemble(name: str, members: list[BackboneMetadata]):
    avg_time = sum(member.avg_time_seconds for member in members) / len(members)
    avg_test = sum(member.avg_test_acc for member in members) / len(members)
    return {
        "ensemble_name": name,
        "size": len(members),
        "avg_member_time_seconds": avg_time,
        "avg_member_test_acc": avg_test,
        "families": sorted({member.family for member in members}),
        "architecture_groups": sorted({member.architecture_group for member in members}),
        "pretraining_groups": sorted({member.pretraining_group for member in members}),
        "backbone_names": [member.model_name for member in members],
        "members": [
            {
                "model_name": member.model_name,
                "family": member.family,
                "architecture_group": member.architecture_group,
                "pretraining_group": member.pretraining_group,
                "avg_time_seconds": member.avg_time_seconds,
                "avg_test_acc": member.avg_test_acc,
                "families_passed": list(member.families_passed),
            }
            for member in members
        ],
    }


def write_markdown(path: Path, ensembles: list[dict]):
    lines = [
        "# Diverse Ensembles",
        "",
        "These ensembles prioritize diversity across architecture, family, and pretraining while keeping member cost low.",
        "",
    ]

    for ensemble in ensembles:
        lines.extend(
            [
                f"## {ensemble['ensemble_name']}",
                "",
                f"- Size: `{ensemble['size']}`",
                f"- Avg member time: `{ensemble['avg_member_time_seconds']:.6f}` seconds",
                f"- Avg member test acc: `{ensemble['avg_member_test_acc']:.4f}`",
                f"- Architecture groups: `{', '.join(ensemble['architecture_groups'])}`",
                f"- Pretraining groups: `{', '.join(ensemble['pretraining_groups'])}`",
                "",
                "| Backbone | Family | Architecture | Pretraining | Avg Time (s) | Avg Test Acc |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for member in ensemble["members"]:
            lines.append(
                f"| {member['model_name']} | {member['family']} | {member['architecture_group']} | "
                f"{member['pretraining_group']} | {member['avg_time_seconds']:.6f} | {member['avg_test_acc']:.4f} |"
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    input_path = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = load_candidates(input_path)
    candidates = sorted(candidates, key=lambda item: (item.avg_time_seconds, -item.avg_test_acc, item.model_name))
    pool = candidates[: args.candidate_pool_size]

    ensembles = []
    for size in range(4, 11):
        members = build_one_ensemble(pool, size)
        ensembles.append(summarize_ensemble(f"ensemble_{size}_backbones", members))

    json_path = output_dir / "diverse_ensembles.json"
    md_path = output_dir / "diverse_ensembles.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ensembles, f, indent=2)

    write_markdown(md_path, ensembles)

    print(f"Ensembles salvos em: {json_path}")
    print(f"Resumo salvo em:    {md_path}")
    for ensemble in ensembles:
        print(
            f"- {ensemble['ensemble_name']}: size={ensemble['size']}, "
            f"avg_time={ensemble['avg_member_time_seconds']:.6f}, "
            f"architectures={','.join(ensemble['architecture_groups'])}"
        )


if __name__ == "__main__":
    main()
