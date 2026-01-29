from src.dataset import load_eurosat_split

train_set, test_set = load_eurosat_split("configs/eurosat_split.json")

print("Train size:", len(train_set))
print("Test size:", len(test_set))

x, y = train_set[0]
print("Sample shape:", x.shape)
print("Label:", y)
