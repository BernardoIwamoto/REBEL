"""
Script auxiliar de auditoria (Tarefa 5 da revisao WACV) -- nao faz parte do
pipeline original do paper. Nao modifica nenhum arquivo de modelo existente
(src/models/projected_feature_fusion.py) para nao arriscar alterar o
comportamento de nenhum resultado ja publicado; define sua propria classe de
classificador localmente.

Varia a capacidade do classificador MLP de fusao (mantendo o ensemble fixo em
E9, fusao direta) e reporta acuracia em CIFAR-10 e Flowers-102:
  - "linear": nn.Linear(concat_dim, num_classes) -- sem camada oculta
  - hidden=128, 512, 1024: Linear -> ReLU -> Dropout(0.2) -> Linear

A configuracao hidden=512 e a default do paper; nesta versao ela tambem e
re-treinada aqui (3 seeds: 42, 123, 7) para comparacao like-for-like com as demais.
"""
import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import (
    load_features_for_split,
    make_loader,
    remap_labels,
    set_seed,
)
from src.utils.low_data import select_samples_per_class_indices

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
ENSEMBLE_NAME = "ensemble_9_backbones"
DATASETS = ("cifar10", "flowers102")
SEEDS = (42, 123, 7)
EPOCHS = 60
LR = 1e-3
BATCH_SIZE = 128
DROPOUT = 0.2
OUTPUT_CSV = Path("task5_mlp_capacity_3seeds_summary.csv")


class ConfigurableClassifier(nn.Module):
    def __init__(self, concat_dim: int, num_classes: int, hidden_dim: int | None, dropout: float):
        super().__init__()
        if hidden_dim is None:
            self.net = nn.Linear(concat_dim, num_classes)
        else:
            self.net = nn.Sequential(
                nn.Linear(concat_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, features_list):
        concat = torch.cat(features_list, dim=1)
        return self.net(concat)


def load_ensemble_backbones(ensemble_json: Path, ensemble_name: str):
    import json

    with open(ensemble_json, encoding="utf-8") as f:
        ensembles = json.load(f)
    for ensemble in ensembles:
        if ensemble["ensemble_name"] == ensemble_name:
            return ensemble["backbone_names"]
    raise ValueError(f"Ensemble '{ensemble_name}' nao encontrado.")


def run_one_config(dataset_name: str, backbone_names: list[str], hidden_dim: int | None, device: torch.device, SEED: int):
    set_seed(SEED)

    train_features, train_labels = load_features_for_split(dataset_name, backbone_names, "train", check_finite=True)
    val_features, val_labels = load_features_for_split(dataset_name, backbone_names, "val", check_finite=True)
    test_features, test_labels = load_features_for_split(dataset_name, backbone_names, "test", check_finite=True)

    (train_labels, val_labels, test_labels), label_mapping = remap_labels(train_labels, val_labels, test_labels)
    num_classes = len(label_mapping)
    feature_dims = [f.shape[1] for f in train_features]
    concat_dim = sum(feature_dims)

    # regime "full": todas as amostras de treino (train_samples_per_class=0)
    train_indices = select_samples_per_class_indices(train_labels, samples_per_class=0, seed=SEED)
    train_features = [f[train_indices] for f in train_features]
    train_labels = train_labels[train_indices]

    train_loader = make_loader(train_features, train_labels, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(val_features, val_labels, BATCH_SIZE, shuffle=False)
    test_loader = make_loader(test_features, test_labels, BATCH_SIZE, shuffle=False)

    model = ConfigurableClassifier(concat_dim, num_classes, hidden_dim, DROPOUT).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    total_params = sum(p.numel() for p in model.parameters())

    best_val_acc = -1.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            *xs, y = batch
            xs = [x.to(device) for x in xs]
            y = y.to(device)
            logits = model(xs)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                *xs, y = batch
                xs = [x.to(device) for x in xs]
                y = y.to(device)
                logits = model(xs)
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            *xs, y = batch
            xs = [x.to(device) for x in xs]
            y = y.to(device)
            logits = model(xs)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    test_acc = correct / total

    return test_acc, total_params


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone_names = load_ensemble_backbones(ENSEMBLE_JSON, ENSEMBLE_NAME)
    print(f"Ensemble: {ENSEMBLE_NAME} ({len(backbone_names)} backbones)")

    configs = [("linear", None), ("hidden_128", 128), ("hidden_512", 512), ("hidden_1024", 1024)]

    fieldnames = ["config", "hidden_dim", "dataset", "train_seed", "test_acc", "total_params"]
    done = set()
    if OUTPUT_CSV.exists():
        with open(OUTPUT_CSV, newline="", encoding="utf-8") as f:
            done = {(r["config"], r["dataset"], r["train_seed"]) for r in csv.DictReader(f)}
    write_header = not OUTPUT_CSV.exists()
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for seed in SEEDS:
            for config_name, hidden_dim in configs:
                for dataset_name in DATASETS:
                    if (config_name, dataset_name, str(seed)) in done:
                        continue
                    print(f"\n=== {config_name} | dataset={dataset_name} | seed={seed} ===")
                    test_acc, total_params = run_one_config(dataset_name, backbone_names, hidden_dim, device, seed)
                    print(f"test_acc={test_acc:.4f} total_params={total_params:,}")
                    writer.writerow({
                        "config": config_name,
                        "hidden_dim": hidden_dim if hidden_dim is not None else 0,
                        "dataset": dataset_name,
                        "train_seed": seed,
                        "test_acc": test_acc,
                        "total_params": total_params,
                    })
                    f.flush()

    print(f"\nSaved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
