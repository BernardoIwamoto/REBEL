"""
plot_params_vs_accuracy.py

Gera uma figura estatica (PDF, para inclusao direta no LaTeX via
\\includegraphics) mostrando numero de parametros (eixo X, escala log)
vs average test accuracy (eixo Y) para:

  1. O ensemble REBEL (E10), com seu total de parametros somados.
  2. Backbones individuais isoparametricos (wide_resnet50_2 e outros
     candidatos na mesma faixa de tamanho), avaliados sob o MESMO
     protocolo (frozen features + classificador, mesmos 4 datasets).

Este script NAO roda nenhum experimento -- ele apenas le um CSV de
resultados ja existente (no formato dos summary CSVs usados no resto
do projeto, ex: train_projected_global_probe_offline_summary.csv ou
similar) e um dicionario de contagem de parametros, e plota a figura.

Formato esperado do CSV de entrada (uma linha por modelo, ja agregada
nos 4 datasets -- se o CSV tiver uma linha por dataset, o script agrega
automaticamente pela media):
    model_name, dataset, test_acc[, regime]

Uso:
    python scripts/plot_params_vs_accuracy.py \\
        --results-csv Paths/isoparametric_results_summary.csv \\
        --regime full \\
        --output Paths/figures/params_vs_accuracy_full.pdf
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


DEFAULT_RESULTS_CSV = Path("Paths/isoparametric_results_summary.csv")
DEFAULT_OUTPUT = Path("Paths/figures/params_vs_accuracy.pdf")

# Parametros e nome de exibicao de cada modelo.
# REBEL_E10 e calculado automaticamente a partir da soma dos backbones
# individuais (ver REBEL_BACKBONE_PARAMS abaixo); os demais sao fixos.
#
# ATENCAO: estes valores de parametros sao os UNICOS confirmados no
# projeto at\u00e9 o momento (via timm.create_model + contagem direta de
# p.numel()). Para qualquer modelo adicional, confirme a contagem exata
# antes de adicionar a este dicionario -- nao foram inventados valores
# para modelos ainda nao verificados.
MODEL_PARAMS = {
    "wide_resnet50_2.racm_in1k": 68_883_240,
    "convnext_small.fb_in22k": 66_250_417,
    "deit3_base_patch16_224.fb_in1k": 86_585_320,
    "swin_small_patch4_window7_224.ms_in22k": 65_632_987,
}

REBEL_BACKBONE_PARAMS = {
    "xcit_nano_12_p16_384.fb_dist_in1k": 3_053_224,
    "vit_tiny_patch16_224.augreg_in21k": 9_740_115,
    "coat_tiny.in1k": 5_498_540,
    "convnextv2_atto.fcmae": 3_387_400,
    "efficientformerv2_s0.snap_dist_in1k": 3_600_256,
    "gmlp_s16_224.ra3_in1k": 19_422_656,
    "eva02_tiny_patch14_224.mim_in22k": 5_502_144,
    "xcit_nano_12_p16_224.fb_in1k": 3_053_224,
    "coat_mini.in1k": 10_337_004,
    "dla46_c.in1k": 1_301_400,
}

REBEL_LABEL = "REBEL (Ensemble-10)"
REBEL_TOTAL_PARAMS = sum(REBEL_BACKBONE_PARAMS.values())

DISPLAY_NAMES = {
    "wide_resnet50_2.racm_in1k": "WideResNet-50-2",
    "convnext_small.fb_in22k": "ConvNeXt-Small",
    "deit3_base_patch16_224.fb_in1k": "DeiT3-Base",
    "swin_small_patch4_window7_224.ms_in22k": "Swin-Small",
}

# ---------------------------------------------------------------------------
# Dados auto-contidos: todos os pontos confirmados nesta conversa, ja
# agregados (media das 4 datasets), para os casos em que nao existe um
# CSV externo de resultados. Usado quando --results-csv nao for passado
# ou nao existir. NENHUM valor aqui foi inventado -- vem diretamente dos
# resultados reportados em experiment_summary.csv linha a linha.
# ---------------------------------------------------------------------------
BUILT_IN_RESULTS = {
    "full": {
        "ensemble_10_backbones": [0.9445, 0.9590, 0.9726, 0.7801],  # cifar10, eurosat_rgb, flowers102, gtsrb
        "wide_resnet50_2.racm_in1k": [0.9132, 0.8985, 0.7831, 0.7900],
        "convnext_small.fb_in22k": [0.9566, 0.9648, 0.9941, 0.8101],
        "deit3_base_patch16_224.fb_in1k": [0.9483, 0.9439, 0.7951, 0.7663],
        "swin_small_patch4_window7_224.ms_in22k": [0.9534, 0.9572, 0.9911, 0.7723],
    },
    "10-shot": {
        "ensemble_10_backbones": [0.8432, 0.7970, 0.9726, 0.4859],
        "wide_resnet50_2.racm_in1k": [0.7883, 0.7006, 0.7831, 0.4949],
        "convnext_small.fb_in22k": [0.9190, 0.8100, 0.9941, 0.5056],
        "deit3_base_patch16_224.fb_in1k": [0.8765, 0.7474, 0.7951, 0.4174],
        "swin_small_patch4_window7_224.ms_in22k": [0.9044, 0.7478, 0.9911, 0.4530],
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot total parameters vs average test accuracy (static figure for LaTeX)."
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=None,
        help=(
            "CSV externo de resultados (formato: model_name,dataset,test_acc[,regime]). "
            "Se omitido ou inexistente, usa os dados auto-contidos em BUILT_IN_RESULTS "
            "(os mesmos numeros ja confirmados e discutidos nesta conversa)."
        ),
    )
    parser.add_argument(
        "--rebel-model-name",
        default="ensemble_10_backbones",
        help="Valor de model_name no CSV correspondente ao ensemble REBEL E10.",
    )
    parser.add_argument(
        "--regime",
        default="full",
        choices=("full", "10-shot"),
        help="Qual regime filtrar do CSV, se a coluna 'regime' existir.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--extra-model-params",
        nargs="*",
        default=[],
        help=(
            "Pares model_name=params para adicionar/sobrescrever o dicionario "
            "MODEL_PARAMS sem editar o script, ex: "
            "--extra-model-params convnext_small.fb_in22k=50223688"
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_avg_accuracy_built_in(regime: str) -> dict[str, float]:
    """
    Retorna {model_name: avg_test_acc} a partir dos dados auto-contidos
    em BUILT_IN_RESULTS (media simples das 4 datasets: cifar10, eurosat_rgb,
    flowers102, gtsrb).

    AVISO conhecido: para 10-shot, os valores de Flowers102 para
    convnext_small, deit3_base e swin_small sao IDENTICOS aos do regime
    full. Isso reflete uma caracteristica confirmada do split oficial do
    Flowers102 (torchvision): o split de treino oficial ja tem apenas
    ~10 amostras por classe, logo pedir --train-samples-per-class 10 nao
    reduz o conjunto de treino -- nao e um erro de calculo deste script,
    e uma propriedade do dataset que deve ser documentada no paper.
    """
    if regime not in BUILT_IN_RESULTS:
        raise ValueError(
            f"Regime '{regime}' nao disponivel nos dados auto-contidos. "
            f"Disponiveis: {list(BUILT_IN_RESULTS.keys())}"
        )

    return {
        model_name: sum(values) / len(values)
        for model_name, values in BUILT_IN_RESULTS[regime].items()
    }


def load_avg_accuracy(results_csv: Path, regime: str) -> dict[str, float]:
    """
    Le o CSV de resultados e retorna {model_name: avg_test_acc}, com a
    media calculada sobre todas as linhas daquele model_name (uma linha
    por dataset, tipicamente 4 linhas por modelo).
    """
    if not results_csv.exists():
        raise FileNotFoundError(f"CSV de resultados nao encontrado: {results_csv}")

    sums: dict[str, float] = {}
    counts: dict[str, int] = {}

    with open(results_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "model_name" not in reader.fieldnames or "test_acc" not in reader.fieldnames:
            raise ValueError(
                f"{results_csv} precisa ter ao menos as colunas 'model_name' e 'test_acc'. "
                f"Colunas encontradas: {reader.fieldnames}"
            )
        has_regime_column = "regime" in reader.fieldnames

        for row in reader:
            if has_regime_column and row["regime"] != regime:
                continue

            model_name = row["model_name"]
            test_acc = float(row["test_acc"])
            sums[model_name] = sums.get(model_name, 0.0) + test_acc
            counts[model_name] = counts.get(model_name, 0) + 1

    if not sums:
        raise ValueError(
            f"Nenhuma linha encontrada em {results_csv} para regime='{regime}'. "
            "Verifique o valor de --regime ou se o CSV tem a coluna 'regime'."
        )

    return {name: sums[name] / counts[name] for name in sums}


def parse_extra_model_params(pairs: list[str]) -> dict[str, int]:
    extra = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(
                f"Formato invalido para --extra-model-params: '{pair}'. "
                "Use model_name=params, ex: convnext_small.fb_in22k=50223688"
            )
        name, params_str = pair.split("=", 1)
        extra[name] = int(params_str)
    return extra


def build_plot_points(
    avg_accuracy: dict[str, float],
    model_params: dict[str, int],
    rebel_model_name: str,
):
    """
    Retorna lista de (label, params, accuracy, is_rebel) para plotagem.
    Modelos presentes em avg_accuracy mas sem contagem de parametros
    conhecida sao reportados e excluidos do grafico (nao sao inventados).
    """
    points = []
    missing_params = []

    for model_name, accuracy in avg_accuracy.items():
        if model_name == rebel_model_name:
            label = REBEL_LABEL
            params = REBEL_TOTAL_PARAMS
            is_rebel = True
        elif model_name in model_params:
            label = DISPLAY_NAMES.get(model_name, model_name)
            params = model_params[model_name]
            is_rebel = False
        else:
            missing_params.append(model_name)
            continue

        points.append((label, params, accuracy, is_rebel))

    return points, missing_params


def plot_params_vs_accuracy(points: list[tuple[str, int, float, bool]], output_path: Path, dpi: int):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    rebel_points = [p for p in points if p[3]]
    other_points = [p for p in points if not p[3]]

    for label, params, accuracy, _ in other_points:
        ax.scatter(params, accuracy, s=70, color="#4C72B0", zorder=3)
        ax.annotate(
            label,
            (params, accuracy),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    for label, params, accuracy, _ in rebel_points:
        ax.scatter(
            params, accuracy, s=110, color="#C44E52", marker="*", zorder=4,
            edgecolors="black", linewidths=0.6,
        )
        ax.annotate(
            label,
            (params, accuracy),
            textcoords="offset points",
            xytext=(8, -10),
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Total parameters (log scale)")
    ax.set_ylabel("Average test accuracy (%)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"Figura salva em: {output_path}")


def main():
    args = parse_args()

    if args.results_csv is not None and args.results_csv.exists():
        print(f"Lendo resultados de CSV externo: {args.results_csv}")
        avg_accuracy = load_avg_accuracy(args.results_csv, args.regime)
    else:
        if args.results_csv is not None:
            print(
                f"AVISO: --results-csv apontado ({args.results_csv}) nao existe. "
                "Usando dados auto-contidos (BUILT_IN_RESULTS) em vez disso."
            )
        else:
            print("Nenhum --results-csv fornecido. Usando dados auto-contidos (BUILT_IN_RESULTS).")
            if args.regime == "10-shot":
                print(
                    "AVISO: para 10-shot, Flowers102 tem o mesmo valor para "
                    "convnext_small/deit3_base/swin_small que no regime full -- "
                    "isso reflete o split oficial do Flowers102 ja ter ~10 "
                    "amostras/classe no treino, nao um erro de calculo."
                )
        avg_accuracy = load_avg_accuracy_built_in(args.regime)

    print("Average accuracy por modelo (regime={}):".format(args.regime))
    for name, acc in avg_accuracy.items():
        print(f"  {name}: {acc*100:.2f}%" if acc <= 1.0 else f"  {name}: {acc:.2f}%")

    model_params = dict(MODEL_PARAMS)
    model_params.update(parse_extra_model_params(args.extra_model_params))

    points, missing_params = build_plot_points(avg_accuracy, model_params, args.rebel_model_name)

    if missing_params:
        print(
            "\nAVISO: os seguintes modelos tem accuracy no CSV mas NAO tem "
            "contagem de parametros conhecida, e foram EXCLUIDOS do grafico "
            "(nenhum valor foi inventado):"
        )
        for name in missing_params:
            print(f"  - {name}")
        print(
            "Para incluir, confirme a contagem exata via "
            "'sum(p.numel() for p in timm.create_model(name).parameters())' "
            "e passe via --extra-model-params name=params, ou adicione ao "
            "dicionario MODEL_PARAMS no topo do script."
        )

    if not points:
        raise SystemExit("Nenhum ponto valido para plotar. Verifique o CSV e os parametros.")

    # Normaliza accuracy para porcentagem se vier como fracao (0-1)
    normalized_points = [
        (label, params, acc * 100 if acc <= 1.0 else acc, is_rebel)
        for label, params, acc, is_rebel in points
    ]

    print("\nPontos a serem plotados:")
    for label, params, acc, is_rebel in normalized_points:
        marker = "[REBEL]" if is_rebel else ""
        print(f"  {label:<30} {params/1e6:>7.2f}M params  {acc:.2f}%  {marker}")

    plot_params_vs_accuracy(normalized_points, args.output, args.dpi)


if __name__ == "__main__":
    main()