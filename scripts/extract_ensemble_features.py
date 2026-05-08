import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.feature_paths import build_single_feature_stem


DEFAULT_ENSEMBLE_JSON = "Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extrai features de todos os backbones de um ensemble salvo em JSON."
    )
    parser.add_argument(
        "--dataset",
        default="cifar10",
        help="Dataset usado na extracao.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root opcional do dataset.",
    )
    parser.add_argument(
        "--ensemble-json",
        default=DEFAULT_ENSEMBLE_JSON,
        help="Arquivo JSON com os ensembles diversos.",
    )
    parser.add_argument(
        "--ensemble-name",
        required=True,
        help="Nome do ensemble a ser extraido, por exemplo ensemble_4_backbones.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Usa torch.compile durante a extracao.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se disponivel.",
    )
    return parser.parse_args()


def load_ensemble_backbones(ensemble_json: str, ensemble_name: str) -> list[str]:
    path = Path(ensemble_json)
    with open(path, encoding="utf-8") as f:
        ensembles = json.load(f)

    for ensemble in ensembles:
        if ensemble["ensemble_name"] == ensemble_name:
            return ensemble["backbone_names"]

    raise ValueError(f"Ensemble '{ensemble_name}' nao encontrado em {ensemble_json}")


def backbone_features_ready(dataset_name: str, backbone_name: str) -> bool:
    feature_stem = build_single_feature_stem(dataset_name, backbone_name)
    required_paths = [
        Path(f"features/features_{feature_stem}_train.pt"),
        Path(f"features/labels_{feature_stem}_train.pt"),
        Path(f"features/features_{feature_stem}_val.pt"),
        Path(f"features/labels_{feature_stem}_val.pt"),
        Path(f"features/features_{feature_stem}_test.pt"),
        Path(f"features/labels_{feature_stem}_test.pt"),
    ]
    return all(path.exists() for path in required_paths)


def main():
    args = parse_args()
    backbone_names = load_ensemble_backbones(args.ensemble_json, args.ensemble_name)
    pending_backbones = [
        backbone_name
        for backbone_name in backbone_names
        if not backbone_features_ready(args.dataset, backbone_name)
    ]
    ready_backbones = [
        backbone_name
        for backbone_name in backbone_names
        if backbone_name not in pending_backbones
    ]

    print("Dataset:", args.dataset)
    print("Ensemble:", args.ensemble_name)
    print("Backbones do ensemble:")
    for name in backbone_names:
        print(f"  - {name}")

    if ready_backbones:
        print("\nBackbones ja extraidos e que serao reaproveitados:")
        for name in ready_backbones:
            print(f"  - {name}")

    if not pending_backbones:
        print("\nNenhum backbone novo precisa ser extraido.")
        print("Todos os arquivos train/val/test ja existem para esse ensemble.")
        return

    print("\nBackbones que ainda precisam de extracao:")
    for name in pending_backbones:
        print(f"  - {name}")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    project_root = str(PROJECT_ROOT)
    env["PYTHONPATH"] = (
        f"{project_root}:{existing_pythonpath}"
        if existing_pythonpath
        else project_root
    )

    cmd = [
        sys.executable,
        "scripts/run_all_extract_features.py",
        "--dataset",
        args.dataset,
        "--backbones",
        *pending_backbones,
    ]

    if args.data_root:
        cmd.extend(["--data-root", args.data_root])
    if args.compile:
        cmd.append("--compile")
    if args.use_codecarbon:
        cmd.append("--use-codecarbon")

    subprocess.run(cmd, check=True, env=env)

    print("\nExtracao do ensemble concluida.")
    print(f"Backbones reaproveitados: {len(ready_backbones)}")
    print(f"Backbones extraidos agora: {len(pending_backbones)}")
    print(f"Resumo salvo em: Paths/extract_features_summary.csv")


if __name__ == "__main__":
    main()
