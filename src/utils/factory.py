from src.backbones.resnet50_s2_dino import ResNet50S2DINO
from src.backbones.resnet50_s2_moco import ResNet50S2MOCO
from src.backbones.vit_14_small_dino_softcon import ViTDINOSmallSOFTCON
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
from src.backbones.vit_14_small_dino_softcon import ViTDINOSmallSOFTCON
from src.backbones.vit_14_base_dino_softcon import ViTDINOBaseSOFTCON
from src.backbones.vit_14_huge_fgmae import ViTHugeFGMAE
from src.backbones.vit_14_huge_mae import ViTHugeMAE
from src.backbones.resnet50_softcon import ResNet50S2SOFTCON
from src.backbones.resnet50_closp import ResNet50S2CLOSP
from src.backbones.resnet50_geoclosp import ResNet50S2GEOCLOSP
from src.backbones.resnet50_decur import ResNet50S2DECUR
from src.backbones.resnet18_moco import ResNet18S2MOCO


ALL_BACKBONE_NAMES = [
    "resnet18_moco",
    "resnet50_closp",
    "resnet50_decur",
    "resnet50_dino",
    "resnet50_geoclosp",
    "resnet50_moco",
    "resnet50_softcon",
    "vit_14_base_dino_softcon",
    "vit_14_huge_fgmae",
    "vit_14_huge_mae",
    "vit_14_small_dino_softcon",
    "vit_16_closp",
    "vit_16_dino",
    "vit_16_fgmae",
    "vit_16_large_closp",
    "vit_16_large_fgmae",
    "vit_16_large_mae",
    "vit_16_mae",
    "vit_16_moco",
    "vit_16_small_fgmae",
    "vit_16_small_mae",
]


GLOBAL_BACKBONE_DEFAULT = [
    "vit_14_small_dino_softcon",
    "vit_16_small_fgmae",
    "resnet18_moco",
    "vit_16_small_mae",
    "vit_16_dino",
    "resnet50_softcon",
]


def get_global_backbone(backbone_names=None):
    from src.models.global_backbone import GlobalBackbone

    backbone_names = backbone_names or GLOBAL_BACKBONE_DEFAULT
    return GlobalBackbone(backbone_names)


def is_timm_model_name(name: str) -> bool:
    try:
        import timm
    except ImportError:
        return False

    return name in timm.list_models(pretrained=True)


def get_timm_backbone(name: str):
    from src.backbones.timm_rgb import TimmRGBBackbone

    return TimmRGBBackbone(name)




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

    elif name == "vit_14_huge_mae":
        return ViTHugeMAE()
    
    elif name == "vit_14_huge_fgmae":
        return ViTHugeFGMAE()
    
    elif name == "vit_14_base_dino_softcon":
        return ViTDINOBaseSOFTCON()
    
    elif name == "vit_14_small_dino_softcon":
        return ViTDINOSmallSOFTCON()
    
    elif name == "resnet50_softcon":
        return ResNet50S2SOFTCON()
    
    elif name == "resnet50_closp":
        return ResNet50S2CLOSP()
    
    elif name == "resnet50_geoclosp":
        return ResNet50S2GEOCLOSP()
    
    elif name == "resnet50_decur":
        return ResNet50S2DECUR()
    
    elif name == "resnet18_moco":
        return ResNet18S2MOCO()

    elif is_timm_model_name(name):
        return get_timm_backbone(name)
    
    else:
        raise ValueError(f"Backbone '{name}' não suportado.")
