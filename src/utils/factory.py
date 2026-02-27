from src.backbones.resnet50_s2_dino import ResNet50S2DINO
from src.backbones.resnet50_s2_moco import ResNet50S2MOCO
from src.backbones.vit_mae_s2 import ViTMAES2
from src.backbones.vit_fgmae import ViTFGMAES2



def get_backbone(name: str):
    name = name.lower()

    if name == "resnet_dino":
        return ResNet50S2DINO()

    elif name == "vit_mae":
        return ViTMAES2()
    
    elif name == "resnet_moco":
        return ResNet50S2MOCO()
    
    elif name == "vit_fgmae":
        return ViTFGMAES2()

    else:
        raise ValueError(f"Backbone '{name}' não suportado.")