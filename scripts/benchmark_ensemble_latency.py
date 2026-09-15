"""
Script auxiliar de auditoria (Tarefa 4 da revisao WACV) -- nao faz parte do
pipeline original do paper.

Mede a latencia wall-clock end-to-end do REBEL para os tamanhos de ensemble
E4, E6, E8, E10: soma sequencial do forward_features() de cada backbone (na
resolucao nativa de cada um, igual ao pipeline real de extracao offline em
scripts/extract_features.py) + forward do classificador MLP de fusao direta
(DirectFeatureFusionModel), no mesmo batch size usado no treino (128).

Cada "repeticao" mede o forward completo do ensemble (todos os backbones em
sequencia + classificador). Reporta media e desvio-padrao em milissegundos
por batch e por imagem, ao longo de --num-reps repeticoes, apos --warmup
repeticoes de aquecimento.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.projected_feature_fusion import DirectFeatureFusionModel
from src.utils.factory import get_backbone

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
NUM_CLASSES_FOR_TIMING = 10  # irrelevante para latencia; so precisa existir


def load_ensemble(ensemble_json: Path, ensemble_name: str) -> list[str]:
    with open(ensemble_json, encoding="utf-8") as f:
        ensembles = json.load(f)
    for ensemble in ensembles:
        if ensemble["ensemble_name"] == ensemble_name:
            return ensemble["backbone_names"]
    raise ValueError(f"Ensemble '{ensemble_name}' nao encontrado em {ensemble_json}")


def benchmark_ensemble(backbone_names: list[str], batch_size: int, device: torch.device, warmup: int, num_reps: int):
    backbones = []
    inputs = []
    feature_dims = []

    for name in backbone_names:
        backbone = get_backbone(name).to(device)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad = False
        h, w = backbone.input_size
        dummy = torch.randn(batch_size, 3, h, w, device=device)
        backbones.append(backbone)
        inputs.append(dummy)
        feature_dims.append(backbone.feature_dim)

    concat_dim = sum(feature_dims)
    classifier = DirectFeatureFusionModel(
        feature_dims=feature_dims,
        num_classes=NUM_CLASSES_FOR_TIMING,
        dropout=0.2,
        final_hidden_dim=512,
    ).to(device)
    classifier.eval()

    def full_forward():
        with torch.no_grad():
            feats = [backbone.forward_features(x) for backbone, x in zip(backbones, inputs)]
            logits = classifier(feats)
        return logits

    # warmup
    for _ in range(warmup):
        full_forward()
        if device.type == "cuda":
            torch.cuda.synchronize()

    times_ms = []
    for _ in range(num_reps):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        full_forward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        times_ms.append((end - start) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0

    total_params = sum(p.numel() for backbone in backbones for p in backbone.parameters())
    total_params += sum(p.numel() for p in classifier.parameters())

    return {
        "ensemble_size": len(backbone_names),
        "backbone_names": backbone_names,
        "batch_size": batch_size,
        "num_reps": num_reps,
        "warmup": warmup,
        "concat_dim": concat_dim,
        "total_params": total_params,
        "mean_batch_latency_ms": mean_ms,
        "std_batch_latency_ms": std_ms,
        "mean_image_latency_ms": mean_ms / batch_size,
        "std_image_latency_ms": std_ms / batch_size,
        "throughput_images_per_second": batch_size / (mean_ms / 1000.0),
        "raw_batch_times_ms": times_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-names", nargs="+", default=[
        "ensemble_4_backbones", "ensemble_6_backbones", "ensemble_8_backbones", "ensemble_10_backbones",
    ])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-reps", type=int, default=30)
    parser.add_argument("--output-json", type=Path, default=Path("ensemble_latency_benchmark.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    results = []
    for ensemble_name in args.ensemble_names:
        backbone_names = load_ensemble(ENSEMBLE_JSON, ensemble_name)
        print(f"\n=== {ensemble_name} ({len(backbone_names)} backbones) ===")
        print(", ".join(backbone_names))
        result = benchmark_ensemble(backbone_names, args.batch_size, device, args.warmup, args.num_reps)
        result["ensemble_name"] = ensemble_name
        results.append(result)
        print(
            f"mean batch latency: {result['mean_batch_latency_ms']:.3f} ms "
            f"(std {result['std_batch_latency_ms']:.3f} ms) | "
            f"mean image latency: {result['mean_image_latency_ms']:.4f} ms | "
            f"throughput: {result['throughput_images_per_second']:.2f} img/s | "
            f"total_params: {result['total_params']:,}"
        )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to: {args.output_json}")


if __name__ == "__main__":
    main()
