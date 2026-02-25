import torch
from torchgeo.models import resnet50, ResNet50_Weights

# Seleciona os pesos Sentinel-2 DINO
weights = ResNet50_Weights.SENTINEL2_ALL_DINO

# Instancia o modelo
model = resnet50(weights=weights)

# Coloca em modo avaliação
model.eval()

#print(model)

# print("Meta:")
# for k, v in weights.meta.items():
#     print(k, ":", v)

# Remove temporariamente a camada fc
model.fc = torch.nn.Identity()

dummy = torch.randn(2, 13, 64, 64)

with torch.no_grad():
    out = model(dummy)

print("Embedding shape:", out.shape)