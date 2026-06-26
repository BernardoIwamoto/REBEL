import torch
features = torch.load("features/features_flowers102_vit_huge_patch14_clip_quickgelu_224.metaclip_2pt5b_train.pt")
labels = torch.load("features/labels_flowers102_vit_huge_patch14_clip_quickgelu_224.metaclip_2pt5b_train.pt")
print("Total amostras de treino:", labels.shape[0])
print("Classes:", torch.unique(labels).numel())
print("Amostras por classe (média):", labels.shape[0] / torch.unique(labels).numel())

# contagem exata por classe
import collections
counts = collections.Counter(labels.tolist())
print("Min:", min(counts.values()), "Max:", max(counts.values()))