"""
Script auxiliar de auditoria (Tarefa 8, parte de memoria, revisao WACV).

Mede o pico de memoria de GPU durante a inferencia do ensemble REBEL para
E4, E6, E8, E10 (ensemble original oficial), batch size 128, reaproveitando
a mesma montagem de scripts/benchmark_ensemble_latency.py (backbones em
sequencia na resolucao nativa + classificador MLP de fusao direta).

Reporta, por tamanho de ensemble:
  - pico de memoria alocada (torch.cuda.max_memory_allocated), em MB
  - memoria ocupada so pelos pesos (antes de qualquer forward), em MB
"""
import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark_ensemble_latency import ENSEMBLE_JSON, load_ensemble
from src.models.projected_feature_fusion import DirectFeatureFusionModel
from src.utils.factory import get_backbone


def measure(backbone_names, batch_size, device, reps):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    backbones, inputs, dims = [], [], []
    for name in backbone_names:
        b = get_backbone(name).to(device).eval()
        for p in b.parameters():
            p.requires_grad = False
        h, w = b.input_size
        backbones.append(b)
        inputs.append(torch.randn(batch_size, 3, h, w, device=device))
        dims.append(b.feature_dim)
    head = DirectFeatureFusionModel(feature_dims=dims, num_classes=10, dropout=0.2, final_hidden_dim=512).to(device).eval()

    weights_mb = (torch.cuda.memory_allocated() - base) / 1024**2
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(reps):
            head([b.forward_features(x) for b, x in zip(backbones, inputs)])
            torch.cuda.synchronize()

    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    del backbones, inputs, head
    torch.cuda.empty_cache()
    return weights_mb, peak_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-names", nargs="+", default=[
        "ensemble_4_backbones", "ensemble_6_backbones", "ensemble_8_backbones", "ensemble_10_backbones"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=Path("ensemble_memory_benchmark.json"))
    args = parser.parse_args()

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    results = []
    for name in args.ensemble_names:
        names = load_ensemble(ENSEMBLE_JSON, name)
        weights_mb, peak_mb = measure(names, args.batch_size, device, args.reps)
        results.append({"ensemble_name": name, "ensemble_size": len(names), "batch_size": args.batch_size,
                        "weights_mb": weights_mb, "peak_mb": peak_mb})
        print(f"{name}: pesos={weights_mb:.1f} MB  pico={peak_mb:.1f} MB")

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved to:", args.output_json)


if __name__ == "__main__":
    main()
