from src.dataset import load_eurosat_split
from src.backbones.dummy import DummyBackbone
from src.features.extract import extract_features
from src.backbones.resnet50 import ResNet50Backbone


SPLIT_PATH = "configs/eurosat_split.json"

# Dataset
train_ds, test_ds = load_eurosat_split(SPLIT_PATH)
'''
# Backbone
backbone = DummyBackbone()
'''

backbone = ResNet50Backbone()

# Extract
X_train, y_train = extract_features(backbone, train_ds, batch_size=16)
X_test, y_test = extract_features(backbone, test_ds, batch_size=16)

print("Train features:", X_train.shape, y_train.shape)
print("Test features:", X_test.shape, y_test.shape)
