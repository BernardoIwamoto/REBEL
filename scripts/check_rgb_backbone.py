import argparse

import torch

from src.utils.factory import get_backbone


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sanity check para um backbone RGB do VIBES via timm."
    )
    parser.add_argument(
        "--backbone-name",
        required=True,
        help="Nome do backbone exatamente como aparece nos CSVs do VIBES.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Tamanho espacial da imagem dummy.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model = get_backbone(args.backbone_name)
    dummy = torch.randn(2, 3, args.image_size, args.image_size)

    with torch.no_grad():
        features = model.forward_features(dummy)

    print("Backbone:", args.backbone_name)
    print("Feature dim:", model.feature_dim)
    print("Output shape:", tuple(features.shape))


if __name__ == "__main__":
    main()
