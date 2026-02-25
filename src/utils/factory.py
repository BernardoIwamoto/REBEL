# src/utils/factory.py

from src.backbones.resnet50_s2_dino import ResNet50S2DINO

# Se já tiver criado o vit_mae_s2.py
try:
    from src.backbones.vit_mae_s2 import ViTMAES2
except ImportError:
    ViTMAES2 = None


def get_backbone(name: str):
    name = name.lower()

    if name == "resnet_dino":
        return ResNet50S2DINO()

    elif name == "vit_mae":
        if ViTMAES2 is None:
            raise ImportError("ViTMAES2 não encontrado.")
        return ViTMAES2()

    else:
        raise ValueError(f"Backbone '{name}' não suportado.")