"""
Tarefa 11 (revisao WACV): fusao alem de concatenacao direta -- fusao leve por
atencao entre os "tokens" dos backbones, sobre o E9 original oficial.

Modelo (AttentionFusion):
  1. cada backbone i: Linear(d_i -> d_tok) vira 1 token (B, 9, d_tok)
  2. 1 camada de multi-head self-attention entre os tokens dos backbones
     (4 cabecas, dropout 0.1) com residual + LayerNorm
  3. flatten (9*d_tok) -> Linear(., 512) -> ReLU -> Dropout(0.2) -> Linear(512, C)
Mesmo protocolo de treino do resto do paper (Adam 1e-3, 60 epocas, batch 128,
melhor val acc, seeds 42/123/7), full + 10-shot, 4 datasets.
Comparacao com concat direta e projecao d_p=256 vem da Table 4 (CSV da Tarefa 2).
"""
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import (
    load_features_for_split, make_loader, remap_labels, set_seed)
from src.utils.low_data import select_samples_per_class_indices

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
ENSEMBLE_NAME = "ensemble_9_backbones"
DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
D_TOK, HEADS = 128, 4
OUT = Path("task11_attention_fusion_summary.csv")
FIELDS = ["dataset", "regime", "train_seed", "test_acc", "total_params", "extra_params_vs_direct"]


class AttentionFusion(nn.Module):
    def __init__(self, dims, num_classes, d_tok=D_TOK, heads=HEADS, hidden=512, dropout=0.2):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, d_tok) for d in dims])
        self.attn = nn.MultiheadAttention(d_tok, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d_tok)
        self.head = nn.Sequential(nn.Linear(len(dims) * d_tok, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, num_classes))

    def forward(self, feats):
        t = torch.stack([p(f) for p, f in zip(self.proj, feats)], dim=1)
        a, _ = self.attn(t, t, t)
        t = self.norm(t + a)
        return self.head(t.flatten(1))


def run(ds, names, seed, spc, device):
    set_seed(seed)
    tr, trl = load_features_for_split(ds, names, "train")
    va, val = load_features_for_split(ds, names, "val")
    te, tel = load_features_for_split(ds, names, "test")
    (trl, val, tel), mapping = remap_labels(trl, val, tel)
    C = len(mapping)
    dims = [f.shape[1] for f in tr]
    idx = select_samples_per_class_indices(trl, samples_per_class=spc, seed=seed)
    tr = [f[idx] for f in tr]
    trl = trl[idx]
    tl, vl, sl = (make_loader(tr, trl, 128, True), make_loader(va, val, 128, False), make_loader(te, tel, 128, False))
    model = AttentionFusion(dims, C).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    direct_params = sum(dims) * 512 + 512 + 512 * C + C
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    def acc(loader):
        model.eval()
        ok = n = 0
        with torch.no_grad():
            for b in loader:
                *xs, y = b
                p = model([x.to(device) for x in xs]).argmax(1).cpu()
                ok += (p == y).sum().item()
                n += y.numel()
        return ok / n

    best, state = -1, None
    for _ in range(60):
        model.train()
        for b in tl:
            *xs, y = b
            loss = crit(model([x.to(device) for x in xs]), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = acc(vl)
        if v > best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return acc(sl), n_params, n_params - direct_params


def main():
    ens = {e["ensemble_name"]: e["backbone_names"] for e in json.load(open(ENSEMBLE_JSON, encoding="utf-8"))}
    names = ens[ENSEMBLE_NAME]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = set()
    if OUT.exists():
        done = {(r["dataset"], r["regime"], r["train_seed"]) for r in csv.DictReader(open(OUT, encoding="utf-8"))}
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for seed in SEEDS:
            for rname, spc in REGIMES:
                for ds in DATASETS:
                    if (ds, rname, str(seed)) in done:
                        continue
                    a, n, extra = run(ds, names, seed, spc, device)
                    w.writerow({"dataset": ds, "regime": rname, "train_seed": seed, "test_acc": a,
                                "total_params": n, "extra_params_vs_direct": extra})
                    fh.flush()
                    print(f"{ds} {rname} seed={seed} acc={a:.4f} params={n:,} (+{extra:,} vs direct)")


if __name__ == "__main__":
    main()
