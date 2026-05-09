import argparse
import csv
from pathlib import Path


DEFAULT_INPUT = "Paths/vibes_backbone_selection/top_10_lightweight_backbones.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Lista os candidatos leves atuais ao ensemble geral a partir do ranking por tempo."
    )
    parser.add_argument(
        "--input-csv",
        default=DEFAULT_INPUT,
        help="CSV com os candidatos do ensemble.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Quantidade de nomes a imprimir.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.input_csv)

    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    selected = rows[: args.top_k]

    print("Backbones candidatos ao ensemble:")
    for row in selected:
        print(f"- {row['model_name']}")

    print("\nLista em formato de argumento:")
    print(" ".join(row["model_name"] for row in selected))


if __name__ == "__main__":
    main()
