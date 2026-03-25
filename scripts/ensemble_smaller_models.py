import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 10
FEATURES_DIR = "features"

# MODELOS PEQUENOS
BACKBONES = [
    {"name": "resnet18_moco",            "feature_dim": 512,  "val_acc": 0.8774},
    {"name": "vit_14_small_dino_softcon","feature_dim": 384,  "val_acc": 0.9561},
    {"name": "vit_16_small_fgmae",       "feature_dim": 384,  "val_acc": 0.9128},
    {"name": "vit_16_small_mae",         "feature_dim": 384,  "val_acc": 0.8552},
    {"name": "vit_16_closp",             "feature_dim": 384,  "val_acc": 0.8315},
    {"name": "vit_16_moco",              "feature_dim": 384,  "val_acc": 0.8096},
    {"name": "vit_16_dino",              "feature_dim": 384,  "val_acc": 0.8526},
]


def load_classifier(feature_dim, pth_path):
    model = nn.Linear(feature_dim, NUM_CLASSES)
    model.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    model.eval()
    model.to(DEVICE)
    return model


def get_probabilities(classifier, features):
    dataset = TensorDataset(features)
    loader = DataLoader(dataset, batch_size=128)

    probs_list = []
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(DEVICE)
            logits = classifier(x)
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs.cpu())

    return torch.cat(probs_list, dim=0)  # [N, 10]


def evaluate(preds, labels):
    correct = (preds == labels).sum().item()
    return correct / len(labels)


def run_ensemble(all_probs, labels, split_name):
    # Soft voting simples
    stacked    = torch.stack(all_probs, dim=0)
    mean_probs = stacked.mean(dim=0)
    simple_acc = evaluate(torch.argmax(mean_probs, dim=1), labels)

    # Soft voting ponderado
    weights = torch.tensor([cfg["val_acc"] for cfg in BACKBONES])
    weights = weights / weights.sum()
    weights = weights.view(-1, 1, 1)
    weighted_probs = (stacked * weights).sum(dim=0)
    weighted_acc   = evaluate(torch.argmax(weighted_probs, dim=1), labels)

    print(f"  Ensemble simples   [{split_name}]: {simple_acc:.4f}")
    print(f"  Ensemble ponderado [{split_name}]: {weighted_acc:.4f}")

    return simple_acc, weighted_acc


def main():

    val_labels  = torch.load(f"{FEATURES_DIR}/labels_{BACKBONES[0]['name']}_val.pt")
    test_labels = torch.load(f"{FEATURES_DIR}/labels_{BACKBONES[0]['name']}_test.pt")

    val_probs  = []
    test_probs = []

    print("Acurácias individuais — modelos pequenos:")

    for cfg in BACKBONES:
        name        = cfg["name"]
        feature_dim = cfg["feature_dim"]
        pth_path    = f"Paths/best_linear_probe_offline_{name}.pth"

        classifier = load_classifier(feature_dim, pth_path)

        # Val
        val_features = torch.load(f"{FEATURES_DIR}/features_{name}_val.pt")
        vp = get_probabilities(classifier, val_features)
        val_probs.append(vp)
        val_acc = evaluate(torch.argmax(vp, dim=1), val_labels)

        # Test
        test_features = torch.load(f"{FEATURES_DIR}/features_{name}_test.pt")
        tp = get_probabilities(classifier, test_features)
        test_probs.append(tp)
        test_acc = evaluate(torch.argmax(tp, dim=1), test_labels)

        print(f"  {name}: Val = {val_acc:.4f} | Test = {test_acc:.4f}")

    print("Ensemble — modelos pequenos:")

    run_ensemble(val_probs,  val_labels,  "val")
    run_ensemble(test_probs, test_labels, "test")

    best = max(BACKBONES, key=lambda x: x["val_acc"])
    print(f"\nMelhor modelo pequeno individual (val): {best['name']} — {best['val_acc']:.4f}")
    print("\nReferência — modelos grandes individuais:")
    print("  vit_14_huge_mae:   Val = 0.9583 | Test = 0.9626")
    print("  vit_14_huge_fgmae: Val = 0.9691 | Test = 0.9691")


if __name__ == "__main__":
    main()