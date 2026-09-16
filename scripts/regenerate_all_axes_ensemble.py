"""
Script auxiliar de auditoria (Tarefa 3C, revisao WACV) -- nao faz parte do
pipeline original do paper.

Regenera Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json
(E4-E10, criterio "all_axes" = candidate_score, arquitetura->pretraining->familia)
usando o lightweight_candidate_pool.csv JA CORRIGIDO (bugfix do in21k/in22k em
infer_pretraining_group). Mesma logica de build_diverse_ensembles.py, mas usando
candidate_score em vez de candidate_score_pretraining_only (que e o hardcoded
naquele script). O arquivo original (pre-fix) foi salvo em
Paths/vibes_backbone_selection/_prebug_backup_2026-09-15/ antes desta execucao.
"""
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.diverse_ensemble import BackboneMetadata, candidate_score_additive
from scripts.build_diverse_ensembles import summarize_ensemble, write_markdown

INPUT_CSV = Path("Paths/vibes_backbone_selection/lightweight_candidate_pool.csv")
OUTPUT_DIR = Path("Paths/vibes_backbone_selection/diverse_ensembles")
CANDIDATE_POOL_SIZE = 80
MAX_ENSEMBLE_SIZE = 10


def load_candidates(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    metadata = []
    for row in rows:
        metadata.append(
            BackboneMetadata(
                model_name=row["model_name"],
                family=row["family"],
                architecture_group=row["architecture_group"],
                pretraining_group=row["pretraining_group"],
                avg_time_seconds=float(row["avg_family_time_seconds"]),
                max_time_seconds=float(row["max_family_time_seconds"]),
                avg_test_acc_report=float(row["avg_test_acc_report"]),
                families_available=tuple(row["families_available_list"].split("|")) if row["families_available_list"] else tuple(),
            )
        )
    return metadata


def build_greedy_order(candidates, max_size):
    selected = []
    remaining = candidates[:]
    while remaining and len(selected) < max_size:
        best_candidate = min(remaining, key=lambda candidate: candidate_score_additive(selected, candidate))
        selected.append(best_candidate)
        remaining = [c for c in remaining if c.model_name != best_candidate.model_name]
    return selected


def main():
    candidates = load_candidates(INPUT_CSV)
    candidates = sorted(candidates, key=lambda item: (item.avg_time_seconds, item.max_time_seconds, item.model_name))
    pool = candidates[:CANDIDATE_POOL_SIZE]
    greedy_order = build_greedy_order(pool, MAX_ENSEMBLE_SIZE)

    ensembles = []
    for size in range(4, min(MAX_ENSEMBLE_SIZE, len(greedy_order)) + 1):
        members = greedy_order[:size]
        ensembles.append(summarize_ensemble(f"ensemble_{size}_backbones", members))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "diverse_ensembles.json"
    md_path = OUTPUT_DIR / "diverse_ensembles.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ensembles, f, indent=2)
    write_markdown(md_path, ensembles)

    print(f"Ensembles salvos em: {json_path}")
    print(f"Resumo salvo em:    {md_path}")
    for ensemble in ensembles:
        print(
            f"- {ensemble['ensemble_name']}: size={ensemble['size']}, "
            f"architectures={','.join(ensemble['architecture_groups'])}, "
            f"pretrainings={','.join(ensemble['pretraining_groups'])}"
        )
        print(f"  backbones: {', '.join(ensemble['backbone_names'])}")


if __name__ == "__main__":
    main()
