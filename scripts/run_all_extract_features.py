import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.factory import ALL_BACKBONE_NAMES


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="*",
        help="Lista opcional de backbones para rodar. Se vazio, roda todos os backbones individuais conhecidos.",
    )
    parser.add_argument(
        "--dataset",
        default="eurosat",
        help="Dataset usado na extracao.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root opcional do dataset.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Usa torch.compile na extracao.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    backbones = args.backbones if args.backbones else ALL_BACKBONE_NAMES

    if not backbones:
        raise SystemExit("Nenhum backbone foi informado para extracao.")

    print("Backbones que serao extraidos:")
    for name in backbones:
        print(f"  - {name}")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    project_root = str(Path.cwd())
    env["PYTHONPATH"] = (
        f"{project_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else project_root
    )
    python_executable = sys.executable or "python"

    for idx, backbone_name in enumerate(backbones, start=1):
        print(f"\n[{idx}/{len(backbones)}] Extraindo {backbone_name}...")
        cmd = [
            python_executable,
            "scripts/extract_features.py",
            "--dataset",
            args.dataset,
            "--backbone-name",
            backbone_name,
        ]
        if args.data_root:
            cmd.extend(["--data-root", args.data_root])
        if args.compile:
            cmd.append("--compile")
        if args.use_codecarbon:
            cmd.append("--use-codecarbon")

        subprocess.run(cmd, check=True, env=env)

    print("\nTodas as extracoes terminaram.")
    print("Resumo salvo em: Paths/extract_features_summary.csv")


if __name__ == "__main__":
    main()
