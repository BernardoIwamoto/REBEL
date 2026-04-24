from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.dataset.common import ResizeSample, dominant_label


IMAGE_EXTENSIONS = (".tif", ".tiff", ".npy", ".pt")
MASK_EXTENSIONS = (".tif", ".tiff", ".png", ".npy", ".pt")


def _read_image(path: Path) -> torch.Tensor:
    if path.suffix.lower() in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            array = src.read()
        return torch.from_numpy(array)

    if path.suffix.lower() == ".npy":
        array = np.load(path)
        tensor = torch.from_numpy(array)
    elif path.suffix.lower() == ".pt":
        tensor = torch.load(path, map_location="cpu")
    else:
        raise ValueError(f"Formato de imagem nao suportado: {path}")

    if tensor.ndim == 3 and tensor.shape[0] not in {13, 14} and tensor.shape[-1] in {13, 14}:
        tensor = tensor.permute(2, 0, 1)

    if tensor.ndim != 3:
        raise ValueError(f"Esperava tensor 3D para imagem, mas recebi {tuple(tensor.shape)} em {path}")

    if tensor.shape[0] > 13:
        tensor = tensor[:13]

    if tensor.shape[0] != 13:
        raise ValueError(f"Esperava 13 bandas, mas encontrei {tensor.shape[0]} em {path}")

    return tensor


def _read_mask(path: Path) -> torch.Tensor:
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        with rasterio.open(path) as src:
            array = src.read(1)
        return torch.from_numpy(array).long()

    if suffix == ".png":
        return torch.from_numpy(np.array(Image.open(path))).long()

    if suffix == ".npy":
        return torch.from_numpy(np.load(path)).long()

    if suffix == ".pt":
        return torch.load(path, map_location="cpu").long()

    raise ValueError(f"Formato de mascara nao suportado: {path}")


def _collect_files(root: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for ext in extensions:
        for path in root.rglob(f"*{ext}"):
            files[path.stem] = path
    return files


class Sentinel2CloudMaskDataset(Dataset):
    def __init__(
        self,
        root: str = "data/cloud_mask",
        split: str = "train",
        image_size: tuple[int, int] = (224, 224),
        seed: int = 42,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split deve ser train, val ou test.")

        root_path = Path(root)
        image_root = root_path / "subscenes"
        mask_root = root_path / "masks"

        if not image_root.exists() or not mask_root.exists():
            raise FileNotFoundError(
                "Esperava encontrar as pastas 'subscenes/' e 'masks/' dentro do root do cloud mask."
            )

        image_files = _collect_files(image_root, IMAGE_EXTENSIONS)
        mask_files = _collect_files(mask_root, MASK_EXTENSIONS)

        common_ids = sorted(set(image_files) & set(mask_files))
        if not common_ids:
            raise RuntimeError("Nenhum par imagem/mascara foi encontrado no dataset cloud mask.")

        generator = torch.Generator().manual_seed(seed)
        permutation = torch.randperm(len(common_ids), generator=generator).tolist()
        ordered_ids = [common_ids[idx] for idx in permutation]

        train_end = int(len(ordered_ids) * train_ratio)
        val_end = train_end + int(len(ordered_ids) * val_ratio)

        split_ids = {
            "train": ordered_ids[:train_end],
            "val": ordered_ids[train_end:val_end],
            "test": ordered_ids[val_end:],
        }

        self.samples = [
            (image_files[sample_id], mask_files[sample_id], sample_id)
            for sample_id in split_ids[split]
        ]
        self.transform = ResizeSample(image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, mask_path, sample_id = self.samples[index]
        sample = {
            "image": _read_image(image_path),
            "mask": _read_mask(mask_path),
            "sample_id": sample_id,
        }
        sample = self.transform(sample)
        sample["label"] = dominant_label(sample["mask"])
        return sample
