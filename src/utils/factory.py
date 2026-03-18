from src.backbones.resnet50_s2_dino import ResNet50S2DINO
from src.backbones.resnet50_s2_moco import ResNet50S2MOCO
from src.backbones.vit_16_mae_s2 import ViTMAES2
from src.backbones.vit_16_fgmae import ViTFGMAES2
from src.backbones.vit_small_16_closp import ViTClospS2
from src.backbones.vit_16_small_fgmae import ViTFGMAEsmallS2
from src.backbones.vit_16_small_mae import ViTMAESsmall2
from src.backbones.vit_16_large_closp import ViTCLOSPlargeS2
from src.backbones.vit_16_large_fgmae import ViTFGMAElargeS2
from src.backbones.vit_16_large_mae import ViTMAElargeS2
from src.backbones.vit_16_moco import ViTMocoS2
from src.backbones.vit_16_dino import ViTDinoS2




def get_backbone(name: str):
    name = name.lower()

    if name == "resnet50_dino":
        return ResNet50S2DINO()

    elif name == "vit_16_mae":
        return ViTMAES2()
    
    elif name == "resnet50_moco":
        return ResNet50S2MOCO()
    
    elif name == "vit_16_fgmae":
        return ViTFGMAES2()
    
    elif name == "vit_16_closp":
        return ViTClospS2()
    
    elif name == "vit_16_large_closp":
        return ViTCLOSPlargeS2()
    
    elif name == "vit_16_small_mae":
        return ViTMAESsmall2()
    
    elif name == "vit_16_small_fgmae":
        return ViTFGMAEsmallS2()
    
    elif name == "vit_16_large_mae":
        return ViTMAElargeS2()
    
    elif name == "vit_16_large_fgmae":
        return ViTFGMAElargeS2()
    
    elif name == "vit_16_moco":
        return ViTMocoS2()
    
    elif name == "vit_16_dino":
        return ViTDinoS2()

    else:
        raise ValueError(f"Backbone '{name}' não suportado.")