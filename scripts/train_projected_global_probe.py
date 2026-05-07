import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.registry import SUPPORTED_DATASETS, get_dataset_metadata, load_dataset_split
from src.models.reduced_global_backbone import ReducedGlobalBackbone
from src.models.reduced_global_probe import ReducedGlobalProbeModel


DEFAULT_ENSEMBLE_JSON = "Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Treina o modelo global com FCs por backbone e classificador final."
    )
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, default="cifar10")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--ensemble-json", default=DEFAULT_ENSEMBLE_JSON)
    parser.add_argument("--ensemble-name", default=None)
    parser.add_argument("--backbones", nargs="*", default=None)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_ensemble_backbones(args):
    if args.backbones:
        return args.backbones, "custom_backbones"

    if args.ensemble_name:
        with open(args.ensemble_json, encoding="utf-8") as f:
            ensembles = json.load(f)
        for ensemble in ensembles:
            if ensemble["ensemble_name"] == args.ensemble_name:
                return ensemble["backbone_names"], args.ensemble_name
        raise ValueError(f"Ensemble '{args.ensemble_name}' nao encontrado em {args.ensemble_json}")

    raise ValueError("Informe --backbones ou --ensemble-name.")


def infer_num_classes(dataset, target_key: str) -> int:
    labels = set()
    for sample in dataset:
        labels.add(int(sample[target_key]))
    return len(labels)


def evaluate(model, loader, criterion, device, input_scale_divisor: float):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in loader:
            x = batch["image"].float().to(device) / input_scale_divisor
            y = batch["label"].to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return total_loss / len(loader), correct / total


def main():
    args = parse_args()
    set_seed(args.seed)

    backbone_names, ensemble_name = load_ensemble_backbones(args)
    metadata = get_dataset_metadata(args.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = load_dataset_split(args.dataset, "train", root=args.data_root)
    val_dataset = load_dataset_split(args.dataset, "val", root=args.data_root)

    num_classes = metadata.num_classes or infer_num_classes(train_dataset, metadata.target_key)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    backbone = ReducedGlobalBackbone(
        backbone_names=backbone_names,
        proj_dim=args.proj_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    model = ReducedGlobalProbeModel(backbone, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
    )

    experiment_name = f"{args.dataset}_{ensemble_name}_proj{args.proj_dim}"
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print("Dataset:", args.dataset)
    print("Ensemble:", ensemble_name)
    print("Backbones:", ", ".join(backbone_names))
    print("Projected dim per backbone:", args.proj_dim)
    print("Final concat dim:", backbone.feature_dim)
    print("Num classes:", num_classes)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            x = batch["image"].float().to(device) / metadata.input_scale_divisor
            y = batch["label"].to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, metadata.input_scale_divisor)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"Paths/best_{experiment_name}.pth")

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    torch.save(history, f"Paths/history_{experiment_name}.pt")
    print(f"\nBest Validation Accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
