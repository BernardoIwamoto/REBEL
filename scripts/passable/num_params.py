import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.factory import (
    ALL_BACKBONE_NAMES,
    GLOBAL_BACKBONE_DEFAULT,
    get_backbone,
    get_global_backbone,
)

OUTPUT_PATH = "Paths/backbone_params.csv"


def measure_params(backbone):
    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    return total_params, trainable_params


def main():
    rows = []

    print("Medindo parametros de todos os backbones...")

    total = 0
    for nome in ALL_BACKBONE_NAMES:
        backbone = get_backbone(nome)
        total_params, trainable_params = measure_params(backbone)
        rows.append({
            "run_name": nome,
            "backbone_total_params": total_params,
            "backbone_trainable_params": trainable_params,
        })
        print(f"{nome}: {total_params:,} params")
        total += total_params

    global_backbone = get_global_backbone()
    global_total_params, global_trainable_params = measure_params(global_backbone)
    global_run_name = "__".join(GLOBAL_BACKBONE_DEFAULT)
    rows.append({
        "run_name": global_run_name,
        "backbone_total_params": global_total_params,
        "backbone_trainable_params": global_trainable_params,
    })

    print(f"\nglobal_default ({', '.join(GLOBAL_BACKBONE_DEFAULT)}): {global_total_params:,} params")
    print(f"\nTotal agregado: {total:,} params")

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(
            csvfile,
            fieldnames=["run_name", "backbone_total_params", "backbone_trainable_params"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nRelatorio salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
