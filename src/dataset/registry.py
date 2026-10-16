from __future__ import annotations

from torchgeo.datasets import EuroSAT

from src.dataset.cloud_mask import Sentinel2CloudMaskDataset
from src.dataset.common import DatasetMetadata, ResizeSample
from src.dataset.rgb_datasets import (
    CIFAR10Dataset,
    EuroSATRGBDataset,
    DTDDataset,
    FGVCAircraftDataset,
    Flowers102Dataset,
    GTSRBDataset,
    OxfordPetDataset,
)
from src.dataset.sen12ms_s2 import SEN12MSS2Dataset


SUPPORTED_DATASETS = (
    "eurosat",
    "eurosat_rgb",
    "cifar10",
    "flowers102",
    "gtsrb",
    "fgvc_aircraft",
    "oxford_pet",
    "dtd",
    "sen12ms",
    "cloud_mask",
)


def get_dataset_metadata(dataset_name: str) -> DatasetMetadata:
    dataset_name = dataset_name.lower()

    if dataset_name == "eurosat":
        return DatasetMetadata(
            name="eurosat",
            task="classification",
            target_key="label",
            num_input_channels=13,
            num_classes=10,
            input_scale_divisor=10000.0,
        )

    if dataset_name == "eurosat_rgb":
        return DatasetMetadata(
            name="eurosat_rgb",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=10,
            input_scale_divisor=10000.0,
        )

    if dataset_name == "cifar10":
        return DatasetMetadata(
            name="cifar10",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=10,
            input_scale_divisor=1.0,
        )

    if dataset_name == "flowers102":
        return DatasetMetadata(
            name="flowers102",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=102,
            input_scale_divisor=1.0,
        )

    if dataset_name == "gtsrb":
        return DatasetMetadata(
            name="gtsrb",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=43,
            input_scale_divisor=1.0,
        )

    if dataset_name == "fgvc_aircraft":
        return DatasetMetadata(
            name="fgvc_aircraft",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=100,
            input_scale_divisor=1.0,
        )

    if dataset_name == "oxford_pet":
        return DatasetMetadata(
            name="oxford_pet",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=37,
            input_scale_divisor=1.0,
        )

    if dataset_name == "dtd":
        return DatasetMetadata(
            name="dtd",
            task="classification",
            target_key="label",
            num_input_channels=3,
            num_classes=47,
            input_scale_divisor=1.0,
        )

    if dataset_name == "sen12ms":
        return DatasetMetadata(
            name="sen12ms",
            task="segmentation_with_patch_label",
            target_key="label",
            num_input_channels=13,
            num_classes=None,
            input_scale_divisor=10000.0,
        )

    if dataset_name == "cloud_mask":
        return DatasetMetadata(
            name="cloud_mask",
            task="segmentation_with_patch_label",
            target_key="label",
            num_input_channels=13,
            num_classes=None,
            input_scale_divisor=10000.0,
        )

    raise ValueError(f"Dataset '{dataset_name}' nao suportado.")


def load_dataset_split(
    dataset_name: str,
    split: str,
    root: str | None = None,
    image_size: tuple[int, int] = (224, 224),
):
    dataset_name = dataset_name.lower()

    if dataset_name == "eurosat":
        return EuroSAT(
            root=root or "data",
            split=split,
            download=True,
            transforms=ResizeSample(image_size),
        )

    if dataset_name == "eurosat_rgb":
        return EuroSATRGBDataset(
            root=root or "data",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "cifar10":
        return CIFAR10Dataset(
            root=root or "data/cifar10",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "flowers102":
        return Flowers102Dataset(
            root=root or "data/flowers102",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "gtsrb":
        return GTSRBDataset(
            root=root or "data/gtsrb",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "fgvc_aircraft":
        return FGVCAircraftDataset(
            root=root or "data/fgvc_aircraft",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "oxford_pet":
        return OxfordPetDataset(
            root=root or "data/oxford_pet",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "dtd":
        return DTDDataset(
            root=root or "data/dtd",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "sen12ms":
        return SEN12MSS2Dataset(
            root=root or "data/sen12ms",
            split=split,
            image_size=image_size,
        )

    if dataset_name == "cloud_mask":
        return Sentinel2CloudMaskDataset(
            root=root or "data/cloud_mask",
            split=split,
            image_size=image_size,
        )

    raise ValueError(f"Dataset '{dataset_name}' nao suportado.")
