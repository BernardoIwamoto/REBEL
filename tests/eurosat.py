from torchgeo.datasets import EuroSAT

dataset = EuroSAT(root="data", split="train", download=True)

sample = dataset[0]

print(type(sample))
print(sample.keys())
print(sample["image"].shape)