import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.dataset.registry import SUPPORTED_DATASETS, get_dataset_metadata, load_dataset_split
from src.models.global_backbone import GlobalBackbone
from src.utils.feature_paths import build_global_feature_stem
from src.utils.tracking import build_emissions_tracker


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
FEATURES_DIR = "features"

BACKBONE_NAMES = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    #"vit_16_small_mae",
    #"vit_16_dino",
    "resnet50_softcon",
    # "resnet50_moco",
    # "resnet50_closp",
    # "resnet50_geoclosp",
    # "resnet50_decur",
    # "vit_16_moco",
    # "vit_16_closp",
    # "resnet50_dino",
]

EXPERIMENT_NAME = "global_vit14smallsoftcon_vit16smallfgmae_resnet18moco_resnet50softcon"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="eurosat",
        help="Dataset usado na extracao global.",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="Root opcional do dataset.",
    )
    parser.add_argument(
        "--use-codecarbon",
        action="store_true",
        help="Ativa CodeCarbon se a biblioteca estiver instalada.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Usa torch.compile no backbone global antes da extracao.",
    )
    return parser.parse_args()


def extract_split(backbone, dataloader, split_name, feature_stem, target_key, input_scale_divisor):
    features = []
    labels = []

    backbone.eval()
    start = time.time()

    with torch.no_grad():
        for batch in dataloader:
            x = batch["image"].float().to(DEVICE) / input_scale_divisor
            y = batch[target_key]

            z = backbone.forward_features(x)

            features.append(z.cpu())
            labels.append(y)

    elapsed = time.time() - start

    features = torch.cat(features)
    labels = torch.cat(labels)

    Path(FEATURES_DIR).mkdir(exist_ok=True)
    torch.save(features, f"{FEATURES_DIR}/features_global_{feature_stem}_{split_name}.pt")
    torch.save(labels, f"{FEATURES_DIR}/labels_global_{feature_stem}_{split_name}.pt")

    print(f"{split_name} saved:")
    print(f"  Features: {features.shape}")
    print(f"  Labels:   {labels.shape}")
    print(f"  Tempo:    {elapsed:.2f}s ({elapsed / 60:.2f} min)")


def main():
    args = parse_args()
    dataset_name = args.dataset
    metadata = get_dataset_metadata(dataset_name)
    feature_stem = build_global_feature_stem(dataset_name, EXPERIMENT_NAME)
    tracker = build_emissions_tracker(
        enabled=args.use_codecarbon,
        output_dir="Paths",
        project_name=f"extract_global_features_{feature_stem}",
    )

    if tracker is not None:
        tracker.start()

    train_dataset = load_dataset_split(dataset_name, "train", root=args.data_root)
    val_dataset = load_dataset_split(dataset_name, "val", root=args.data_root)
    test_dataset = load_dataset_split(dataset_name, "test", root=args.data_root)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    backbone = GlobalBackbone(BACKBONE_NAMES).to(DEVICE)
    if args.compile:
        backbone = torch.compile(backbone)

    print("Dataset:", dataset_name)
    print("Task:", metadata.task)
    print("Backbones:", ", ".join(BACKBONE_NAMES))
    print("Feature dims:", backbone.feature_dims)
    print("Concat dim:", backbone.feature_dim)
    print("Input scale divisor:", metadata.input_scale_divisor)

    extract_split(backbone, train_loader, "train", feature_stem, metadata.target_key, metadata.input_scale_divisor)
    extract_split(backbone, val_loader, "val", feature_stem, metadata.target_key, metadata.input_scale_divisor)
    extract_split(backbone, test_loader, "test", feature_stem, metadata.target_key, metadata.input_scale_divisor)

    emissions = tracker.stop() if tracker is not None else None
    if emissions is not None:
        print(f"CodeCarbon emissions (kg CO2eq): {emissions}")


if __name__ == "__main__":
    main()
