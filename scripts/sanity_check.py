import torch
import torchvision
import torchgeo
import sklearn

print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("TorchGeo:", torchgeo.__version__)
print("CUDA available:", torch.cuda.is_available())
