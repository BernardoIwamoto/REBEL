"""
run_isoparametric_sweep.py

Orquestra, de forma totalmente autonoma (sem supervisao), a verificacao
de parametros, extracao de features e treino de varios backbones
candidatos a comparacao isoparametrica com os ensembles E4 a E10.

NADA E ASSUMIDO SOBRE A CONTAGEM DE PARAMETROS DOS CANDIDATOS: antes de
extrair ou treinar qualquer coisa, o script instancia cada candidato via
timm.create_model(name, pretrained=False) e conta os parametros reais
(sum(p.numel() for p in model.parameters())). Apenas candidatos cuja
contagem real cai dentro de uma tolerancia (default +-15%) do alvo do
ensemble correspondente sao efetivamente extraidos e treinados. Os que
ficam fora da tolerancia sao logados e PULADOS -- nunca treinados a
toa, e nunca reportados com um numero de parametros estimado/inventado.

Para cada candidato aprovado, o script roda:
  1. Extracao de features offline (reaproveitando se ja existirem)
     nos datasets escolhidos (default: os 4 do projeto).
  2. Treino do linear probe (script train_linear_probe_offline.py,
     reaproveitando a mesma logica de set_seed/Adam/60 epochs/best-val
     checkpoint) no regime FULL apenas (train-samples-per-class=0),
     conforme solicitado.

Tudo e registrado em um CSV de resumo com resume automatico: se o
processo for interrompido e re-executado, ele pula combinacoes
(model_name, dataset) ja completas.

Uso (basta rodar uma vez, sem necessidade de supervisao):
    python scripts/run_isoparametric_sweep.py

Gera:
    Paths/isoparametric_sweep_param_check.csv   (todos os candidatos, aprovados ou nao, com params reais)
    Paths/isoparametric_sweep_results.csv        (resultados de accuracy dos candidatos APROVADOS)
"""

import argparse
import csv
import sys
from pathlib import Path

import timm
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Alvos de parametros por tamanho de ensemble (calculados a partir da soma
# real dos backbones de cada ensemble, ja confirmados no projeto).
# ---------------------------------------------------------------------------
ENSEMBLE_PARAM_TARGETS = {
    "E4": 21_679_279,
    "E5": 25_279_535,
    "E6": 44_702_191,
    "E7": 50_204_335,
    "E8": 53_257_559,
}

# ---------------------------------------------------------------------------
# Candidatos por faixa de tamanho. Lista DELIBERADAMENTE generosa (4-5 por
# faixa, cobrindo uma dispersao ampla de tamanho estimado) porque as
# estimativas de parametros usadas para propor esta lista vem de memoria
# de arquitetura/literatura publica, NAO de contagem confirmada. O script
# decide na hora, via contagem real, quais ficam dentro da tolerancia.
# Repetir um candidato em duas faixas adjacentes nao é um erro: se ele
# cair dentro da tolerancia de mais de um target, sera usado para todos
# em que se qualificar.
# ---------------------------------------------------------------------------
CANDIDATES_BY_TARGET = {
    "E4": [
        "resnet34.a1_in1k",
        "resnet26.bt_in1k",
        "regnety_032.pycls_in1k",
        "convnext_atto.d2_in1k",
        "mobilenetv3_large_100.ra_in1k",
    ],
    "E5": [
        "resnet50.a1_in1k",
        "seresnet50.a1_in1k",
        "resnet50d.a1_in1k",
        "regnety_040.pycls_in1k",
        "densenet169.tv_in1k",
    ],
    "E6": [
        "resnet101.a1_in1k",
        "densenet201.tv_in1k",
        "regnety_080.pycls_in1k",
        "resnext50_32x4d.a1_in1k",
        "convnext_tiny.fb_in22k",
    ],
    "E7": [
        "resnext101_32x4d.gluon_in1k",
        "regnety_064.ra3_in1k",
        "wide_resnet101_2.tv_in1k",
        "seresnext50_32x4d.a1_in1k",
        "resnet101d.ra2_in1k",
    ],
    "E8": [
        "resnet152.a1_in1k",
        "regnety_080.ra3_in1k",
        "densenet161.tv_in1k",
        "seresnext101_32x4d.gluon_in1k",
        "resnext101_64x4d.tv_in1k",
    ],
}

DEFAULT_TOLERANCE = 0.15  # +-15% do target
DEFAULT_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")

PARAM_CHECK_CSV = Path("Paths/isoparametric_sweep_param_check.csv")
RESULTS_CSV = Path("Paths/isoparametric_sweep_results.csv")
PARAM_CHECK_FIELDNAMES = ["candidate_name", "target_ensemble", "target_params", "real_params", "ratio", "approved"]
RESULTS_FIELDNAMES = ["candidate_name", "target_ensemble", "real_params", "dataset", "test_acc", "f1_macro", "f1_weighted"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Verifica parametros reais de candidatos isoparametricos para E4-E8, "
            "extrai features e treina apenas os aprovados, sem supervisao."
        )
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--skip-feature-extraction",
        action="store_true",
        help="Assume que as features dos candidatos aprovados ja existem.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Passo 1: verificacao real de parametros (sem nenhuma estimativa)
# ---------------------------------------------------------------------------

def count_params_real(model_name: str) -> int | None:
    """
    Instancia o modelo via timm (pretrained=False, so a arquitetura) e
    conta os parametros reais. Retorna None se o modelo nao existir no
    timm ou falhar ao instanciar -- nesse caso o candidato e descartado
    e logado, nunca assumido.
    """
    try:
        model = timm.create_model(model_name, pretrained=False)
    except Exception as exc:
        print(f"  [ERRO] Nao foi possivel instanciar '{model_name}' via timm: {exc}")
        return None

    n_params = sum(p.numel() for p in model.parameters())
    del model
    return n_params


def check_all_candidates(tolerance: float) -> dict[str, list[tuple[str, int]]]:
    """
    Para cada faixa de target, verifica todos os candidatos propostos e
    retorna apenas {target_ensemble: [(candidate_name, real_params), ...]}
    para os que caem dentro da tolerancia. Registra TODOS os candidatos
    (aprovados ou nao) em PARAM_CHECK_CSV para auditoria posterior.
    """
    approved_by_target: dict[str, list[tuple[str, int]]] = {target: [] for target in ENSEMBLE_PARAM_TARGETS}
    already_checked: dict[str, int | None] = {}

    PARAM_CHECK_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not PARAM_CHECK_CSV.exists()
    with open(PARAM_CHECK_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PARAM_CHECK_FIELDNAMES)
        if write_header:
            writer.writeheader()

        for target_ensemble, candidate_names in CANDIDATES_BY_TARGET.items():
            target_params = ENSEMBLE_PARAM_TARGETS[target_ensemble]
            print(f"\n=== Verificando candidatos para {target_ensemble} (target={target_params:,} params) ===")

            for candidate_name in candidate_names:
                if candidate_name not in already_checked:
                    print(f"  Instanciando {candidate_name} via timm para contagem real de parametros...")
                    already_checked[candidate_name] = count_params_real(candidate_name)

                real_params = already_checked[candidate_name]

                if real_params is None:
                    writer.writerow({
                        "candidate_name": candidate_name,
                        "target_ensemble": target_ensemble,
                        "target_params": target_params,
                        "real_params": "",
                        "ratio": "",
                        "approved": False,
                    })
                    continue

                ratio = real_params / target_params
                approved = abs(ratio - 1.0) <= tolerance

                print(
                    f"    {candidate_name}: {real_params:,} params "
                    f"(ratio={ratio:.2f}x) -> {'APROVADO' if approved else 'rejeitado (fora da tolerancia)'}"
                )

                writer.writerow({
                    "candidate_name": candidate_name,
                    "target_ensemble": target_ensemble,
                    "target_params": target_params,
                    "real_params": real_params,
                    "ratio": round(ratio, 4),
                    "approved": approved,
                })

                if approved:
                    approved_by_target[target_ensemble].append((candidate_name, real_params))

    return approved_by_target


# ---------------------------------------------------------------------------
# Passo 2: extracao de features (reaproveita scripts existentes do projeto)
# ---------------------------------------------------------------------------

def features_are_available(dataset_name: str, backbone_name: str) -> bool:
    from src.utils.feature_paths import build_single_feature_stem

    stem = build_single_feature_stem(dataset_name, backbone_name)
    features_dir = Path("features")
    required = [
        features_dir / f"features_{stem}_{split}.pt" for split in ("train", "val", "test")
    ] + [
        features_dir / f"labels_{stem}_{split}.pt" for split in ("train", "val", "test")
    ]
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def extract_features_for_candidate(candidate_name: str, dataset_name: str, device: str):
    """
    Reaproveita o script de extracao individual ja existente no projeto
    (scripts/extract_features.py ou scripts/run_all_extract_features.py),
    chamado via subprocess para isolar falhas de um candidato sem
    interromper o restante do sweep.
    """
    import subprocess
    import os

    if features_are_available(dataset_name, candidate_name):
        print(f"    Features ja existem para {candidate_name}/{dataset_name}, pulando extracao.")
        return True

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    python_executable = sys.executable or "python"

    cmd = [
        python_executable,
        "-m", "scripts.extract_features",
        "--backbone-name", candidate_name,
        "--dataset", dataset_name,
    ]

    print(f"    Extraindo features: {candidate_name} / {dataset_name} ...")
    try:
        subprocess.run(cmd, check=True, env=env, cwd=str(PROJECT_ROOT))
        return True
    except subprocess.CalledProcessError as exc:
        print(f"    [ERRO] Falha na extracao de {candidate_name}/{dataset_name}: {exc}")
        return False


# ---------------------------------------------------------------------------
# Passo 3: treino (reaproveita o linear probe offline existente)
# ---------------------------------------------------------------------------

def load_existing_results() -> set[tuple[str, str]]:
    if not RESULTS_CSV.exists():
        return set()
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {(row["candidate_name"], row["dataset"]) for row in rows}


def append_result_row(row: dict):
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def train_candidate(candidate_name: str, dataset_name: str, device: str):
    """
    Reaproveita o script train_linear_probe_offline.py ja existente,
    via subprocess, no regime FULL (train-samples-per-class=0), pois o
    professor solicitou comparacao apenas no cenario full.
    """
    import subprocess
    import os
    import json

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    python_executable = sys.executable or "python"

    cmd = [
        python_executable,
        "-m", "scripts.train_linear_probe_offline",
        "--backbone-name", candidate_name,
        "--dataset", dataset_name,
        "--train-samples-per-class", "0",
        "--device", device,
    ]

    print(f"    Treinando linear probe: {candidate_name} / {dataset_name} (full dataset) ...")
    try:
        subprocess.run(cmd, check=True, env=env, cwd=str(PROJECT_ROOT))
    except subprocess.CalledProcessError as exc:
        print(f"    [ERRO] Falha no treino de {candidate_name}/{dataset_name}: {exc}")
        return None

    report_path = PROJECT_ROOT / "Paths" / f"report_linear_probe_offline_{dataset_name}_{candidate_name}.json"
    if not report_path.exists():
        print(f"    [ERRO] Report esperado nao encontrado: {report_path}")
        return None

    with open(report_path, encoding="utf-8") as f:
        report_data = json.load(f)

    test_metrics = report_data.get("test_metrics", {})
    return {
        "test_acc": report_data.get("test_acc"),
        "f1_macro": test_metrics.get("f1_macro"),
        "f1_weighted": test_metrics.get("f1_weighted"),
    }


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else (
        "cpu" if args.device == "auto" else args.device
    )

    print("=" * 70)
    print("FASE 1: Verificacao real de parametros (timm.create_model)")
    print("=" * 70)
    approved_by_target = check_all_candidates(args.tolerance)

    print("\n" + "=" * 70)
    print("RESUMO DE CANDIDATOS APROVADOS")
    print("=" * 70)
    any_approved = False
    for target_ensemble, approved_list in approved_by_target.items():
        if approved_list:
            any_approved = True
            print(f"\n{target_ensemble} (target={ENSEMBLE_PARAM_TARGETS[target_ensemble]:,}):")
            for name, params in approved_list:
                print(f"  - {name}: {params:,} params")
        else:
            print(f"\n{target_ensemble}: NENHUM candidato aprovado dentro da tolerancia de {args.tolerance*100:.0f}%.")

    if not any_approved:
        print(
            "\nNenhum candidato foi aprovado em nenhuma faixa. Revise "
            f"{PARAM_CHECK_CSV} para ver as contagens reais e ajustar a "
            "lista de candidatos ou a tolerancia."
        )
        return

    print("\n" + "=" * 70)
    print("FASE 2 e 3: Extracao de features + Treino (apenas aprovados, regime full)")
    print("=" * 70)

    existing_results = load_existing_results()
    if existing_results:
        print(f"Resume habilitado: {len(existing_results)} combinacoes (candidate, dataset) ja completas.")

    for target_ensemble, approved_list in approved_by_target.items():
        for candidate_name, real_params in approved_list:
            print(f"\n--- {candidate_name} (aprovado para {target_ensemble}, {real_params:,} params) ---")

            for dataset_name in args.datasets:
                if (candidate_name, dataset_name) in existing_results:
                    print(f"  Pulando {candidate_name}/{dataset_name}: ja completo.")
                    continue

                if not args.skip_feature_extraction:
                    extracted_ok = extract_features_for_candidate(candidate_name, dataset_name, device)
                    if not extracted_ok:
                        print(f"  Pulando treino de {candidate_name}/{dataset_name} por falha na extracao.")
                        continue

                result = train_candidate(candidate_name, dataset_name, device)
                if result is None:
                    print(f"  Treino de {candidate_name}/{dataset_name} falhou; nao registrado.")
                    continue

                append_result_row({
                    "candidate_name": candidate_name,
                    "target_ensemble": target_ensemble,
                    "real_params": real_params,
                    "dataset": dataset_name,
                    "test_acc": result["test_acc"],
                    "f1_macro": result["f1_macro"],
                    "f1_weighted": result["f1_weighted"],
                })
                existing_results.add((candidate_name, dataset_name))

    print(f"\nVerificacao de parametros completa: {PARAM_CHECK_CSV}")
    print(f"Resultados de treino completos: {RESULTS_CSV}")
    print(
        "\nIMPORTANTE: revise PARAM_CHECK_CSV ao retornar -- candidatos "
        "rejeitados por estarem fora da tolerancia estao listados ali "
        "com a contagem REAL de parametros, para eventual substituicao "
        "manual caso uma faixa tenha ficado sem nenhum candidato aprovado."
    )


if __name__ == "__main__":
    main()