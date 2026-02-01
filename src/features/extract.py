import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def extract_features(
    backbone,
    dataset,
    batch_size: int = 64,
    num_workers: int = 0,
    device: str = "cpu",
):
    """
    Extract frozen features from a dataset using a backbone.

    Returns:
        X: Tensor [N, D]
        y: Tensor [N]
    """
    backbone.eval()
    backbone.to(device)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    features = []
    labels = []

    for x, y in tqdm(loader, desc="Extracting features"):
        x = x.to(device)
        feats = backbone.forward_features(x)

        features.append(feats.cpu())
        labels.append(y)

    X = torch.cat(features, dim=0)
    y = torch.cat(labels, dim=0)

    return X, y
