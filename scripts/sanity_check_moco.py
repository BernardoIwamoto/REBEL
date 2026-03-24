from src.backbones.vit_14_huge_mae import ViTHugeMAE

import torch

model = ViTHugeMAE()
dummy = torch.randn(2, 13, 224, 224)  # agora tudo padronizado para 224
out = model.forward_features(dummy)

print(out.shape)
print(model.feature_dim)