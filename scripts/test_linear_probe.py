from src.dataset import load_eurosat_split
from src.backbones.dummy import DummyBackbone
from src.features.extract import extract_features
from src.classifiers.linear import train_linear_probe

SPLIT_PATH = "configs/eurosat_split.json"

# Dataset
train_ds, test_ds = load_eurosat_split(SPLIT_PATH)

# Backbone
backbone = DummyBackbone()

# Feature extraction
X_train, y_train = extract_features(backbone, train_ds, batch_size=16)
X_test, y_test = extract_features(backbone, test_ds, batch_size=16)

# Convert to numpy (sklearn requirement)
X_train = X_train.numpy()
y_train = y_train.numpy()
X_test = X_test.numpy()
y_test = y_test.numpy()

# Linear probe
acc = train_linear_probe(X_train, y_train, X_test, y_test)

print(f"Linear probe accuracy: {acc:.4f}")
