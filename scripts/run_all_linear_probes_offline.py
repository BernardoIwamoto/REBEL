import argparse
import os
import subprocess
from pathlib import Path


FEATURES_DIR = Path("features")
TRAIN_SUFFIX = "_train.pt"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="*",
        help="Lista opcional de backbones para rodar. Se vazio, descobre automaticamente pelas features extraidas.",
    )
    parser.add_argument(
        "--dataset",
        default="eurosat",
        help="Dataset das features extraidas.",
    )
    return parser.parse_args()


def discover_backbones(dataset_name: str):
    names = []
    dataset_name = dataset_name.lower()
    prefix = "features_" if dataset_name == "eurosat" else f"features_{dataset_name}_"

    for path in sorted(FEATURES_DIR.glob(f"{prefix}*{TRAIN_SUFFIX}")):
        name = path.name[len(prefix):-len(TRAIN_SUFFIX)]
        if name.startswith("global_"):
            continue
        val_path = FEATURES_DIR / f"{prefix}{name}_val.pt"
        test_path = FEATURES_DIR / f"{prefix}{name}_test.pt"

        if val_path.exists() and test_path.exists():
            names.append(name)

    return names


def main():
    args = parse_args()
    backbones = args.backbones if args.backbones else discover_backbones(args.dataset)

    if not backbones:
        raise SystemExit("Nenhum backbone com features train/val/test foi encontrado em features/.")

    print("Backbones que serao executados:")
    for name in backbones:
        print(f"  - {name}")

    for idx, backbone_name in enumerate(backbones, start=1):
        print(f"\n[{idx}/{len(backbones)}] Rodando {backbone_name}...")
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")
        project_root = str(Path.cwd())
        env["PYTHONPATH"] = (
            f"{project_root}:{existing_pythonpath}"
            if existing_pythonpath
            else project_root
        )
        subprocess.run(
            [
                "python3",
                "scripts/train_linear_probe_offline.py",
                "--backbone-name",
                backbone_name,
                "--dataset",
                args.dataset,
            ],
            check=True,
            env=env,
        )

    print("\nTodos os experimentos offline terminaram.")
    print("Resumo unificado salvo em: Paths/experiment_summary.csv")


if __name__ == "__main__":
    main()
