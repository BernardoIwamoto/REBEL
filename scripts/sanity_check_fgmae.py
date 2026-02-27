from src.backbones.vit_fgmae import ViTFGMAES2
import torch

model = ViTFGMAES2()
dummy = torch.randn(2, 13, 224, 224)
out = model.forward_features(dummy)

print(out.shape)
print(model.feature_dim)   
