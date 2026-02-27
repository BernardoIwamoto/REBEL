from src.backbones.resnet50_s2_moco import ResNet50S2MOCO
import torch

model = ResNet50S2MOCO()
dummy = torch.randn(2, 13, 224, 224)  # agora tudo padronizado para 224
out = model.forward_features(dummy)

print(out.shape)
print(model.feature_dim)