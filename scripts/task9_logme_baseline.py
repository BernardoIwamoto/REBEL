"""
Tarefa 9 (revisao WACV): baseline de backbone-selection da literatura (LogME,
Bao et al. 2022) sob as mesmas condicoes do REBEL.

Para cada dataset alvo: pontua cada backbone do pool B_light (80) que tenha
features extraidas usando LogME sobre as features do split de treino (evidencia
bayesiana de uma regressao linear features -> one-hot dos rotulos, media sobre
classes), seleciona os K=9 de maior score e treina o MESMO classificador MLP de
fusao direta (mesmo protocolo: Adam 1e-3, 60 epocas, batch 128, seeds 42/123/7,
regime full). Custo de busca = numero de backbones pontuados no dataset alvo
(= numero de avaliacoes) e tempo de pontuacao. REBEL = 0 avaliacoes no alvo.

LIMITACAO: so entram backbones com features ja extraidas nos 4 datasets (o
restante do pool de 80 nao tem features; extrair levaria horas).
"""
import csv
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import load_features_for_split, run_for_dataset

SNAPSHOT = Path("Paths/vibes_backbone_selection/b_light_snapshot.json")
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
K = 9
SEEDS = (42, 123, 7)
SCORES_JSON = Path("task9_logme_scores.json")
RESULTS_CSV = Path("task9_logme_baseline_summary.csv")
FIELDS = ["dataset", "train_seed", "test_acc", "f1_macro", "f1_weighted"]


def each_evidence(y_, f, fh, v, s, vh, N, D):
    """Ponto de ponto fixo de Bao et al. (LogME): evidencia log por amostra."""
    epsilon = 1e-5
    alpha, beta = 1.0, 1.0
    lam = alpha / beta
    tmp = vh @ (f @ np.ascontiguousarray(y_))
    for _ in range(11):
        gamma = (s / (s + lam)).sum()
        m = v @ (tmp * beta / (alpha + beta * s))
        alpha_de = (m * m).sum()
        alpha = gamma / (alpha_de + epsilon)
        beta_de = ((y_ - fh @ m) ** 2).sum()
        beta = (N - gamma) / (beta_de + epsilon)
        new_lam = alpha / beta
        if np.abs(new_lam - lam) / lam < 0.01:
            break
        lam = new_lam
    evidence = (D / 2.0 * np.log(alpha) + N / 2.0 * np.log(beta)
                - 0.5 * np.sum(np.log(alpha + beta * s))
                - beta / 2.0 * beta_de - alpha / 2.0 * alpha_de
                - N / 2.0 * np.log(2 * np.pi))
    return evidence / N


def logme(features: np.ndarray, labels: np.ndarray) -> float:
    f = features.astype(np.float64)
    N, D = f.shape
    classes, y_idx = np.unique(labels, return_inverse=True)
    K_ = len(classes)
    Y = np.eye(K_)[y_idx]
    s, v = np.linalg.eigh(f.T @ f)
    s = s.clip(min=0.0)
    fh = f
    ft = f.T
    vh = v.T
    ev = [each_evidence(Y[:, i], ft, fh, v, s, vh, N, D) for i in range(K_)]
    return float(np.mean(ev))


def has_features(ds, name):
    return all(os.path.exists(f"features/features_{ds}_{name}_{s}.pt") for s in ("train", "val", "test"))


def append(row):
    new = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    pool = json.load(open(SNAPSHOT, encoding="utf-8"))["backbone_names"]
    scores = json.load(open(SCORES_JSON)) if SCORES_JSON.exists() else {}
    done = set()
    if RESULTS_CSV.exists():
        done = {(r["dataset"], r["train_seed"]) for r in csv.DictReader(open(RESULTS_CSV, encoding="utf-8"))}

    for ds in DATASETS:
        if ds not in scores:
            avail = [n for n in pool if has_features(ds, n)]
            print(f"[{ds}] pontuando {len(avail)}/{len(pool)} backbones com LogME...")
            t0 = time.time()
            ds_scores = {}
            for n in avail:
                feats, labels = load_features_for_split(ds, [n], "train", check_finite=True)
                ds_scores[n] = logme(feats[0].numpy(), labels.numpy())
            scores[ds] = {"scores": ds_scores, "n_evaluated": len(avail), "pool_size": len(pool),
                          "seconds": time.time() - t0}
            json.dump(scores, open(SCORES_JSON, "w"), indent=2)
        ranked = sorted(scores[ds]["scores"].items(), key=lambda kv: -kv[1])
        selected = [n for n, _ in ranked[:K]]
        print(f"[{ds}] top-{K} LogME: {selected}")
        scores[ds]["selected"] = selected
        json.dump(scores, open(SCORES_JSON, "w"), indent=2)

        for seed in SEEDS:
            if (ds, str(seed)) in done:
                continue
            args = Namespace(ensemble_json=None, ensemble_name=None, backbones=None, fusion_type="direct",
                             proj_dim=0, hidden_dim=512, final_hidden_dim=512, dropout=0.2, batch_size=128,
                             epochs=60, lr=1e-3, seed=seed, use_codecarbon=False, device="auto",
                             train_samples_per_class=0, skip_feature_finite_check=False)
            res = run_for_dataset(args, ds, selected, f"task9_logme_top{K}")
            append({"dataset": ds, "train_seed": seed, "test_acc": res["test_acc"],
                    "f1_macro": res["f1_macro"], "f1_weighted": res["f1_weighted"]})
            print(f"[{ds}] seed={seed} test_acc={res['test_acc']:.4f}")


if __name__ == "__main__":
    main()
