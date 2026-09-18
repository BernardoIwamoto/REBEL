"""
Tarefa 12 (revisao WACV): avaliacao em dataset mais dificil que os "toy
benchmarks" -- FGVC-Aircraft (100 variantes de aviao, fine-grained).

1) Extracao: cada imagem e decodificada UMA vez e passa por todos os backbones
   do lote (E9 original + 2 individuais parameter-matched). Pre-processamento
   identico ao pipeline (scripts/extract_features.py): imagem original ->
   TF.resize(antialias) direto para a resolucao nativa de cada backbone, fp32,
   sem normalizacao (input_scale_divisor=1.0). Salva nos mesmos arquivos
   features/features_fgvc_aircraft_<backbone>_<split>.pt.
2) Treino (offline, sobre as features): REBEL E9 (concat direta + MLP 512, mesmo
   protocolo do paper), e os backbones individuais com (a) linear probe
   (protocolo da Secao 5.1) e (b) a mesma MLP do REBEL. 3 seeds, full + 10-shot.
"""
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import (
    load_features_for_split, make_loader, remap_labels, run_for_dataset, set_seed)
from src.dataset.rgb_datasets import FGVCAircraftDataset
from src.utils.factory import get_backbone
from src.utils.feature_paths import build_single_feature_stem
from src.utils.low_data import select_samples_per_class_indices

DS = "fgvc_aircraft"
ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
INDIVIDUALS = ["resnet152.a1_in1k", "convnext_tiny.fb_in22k"]
SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
OUT = Path("task12_aircraft_summary.csv")
FIELDS = ["model", "head", "regime", "train_seed", "test_acc", "backbone_params"]
SPLITS = ("train", "val", "test")


def feat_paths(name, split):
    stem = build_single_feature_stem(DS, name)
    return Path(f"features/features_{stem}_{split}.pt"), Path(f"features/labels_{stem}_{split}.pt")


class MultiResDataset(Dataset):
    def __init__(self, base, sizes):
        self.base, self.sizes = base, sizes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        raw, label = self.base.get_raw(i)
        return {f"{h}x{w}": TF.resize(raw, (h, w), antialias=True) for (h, w) in self.sizes}, label


def extract(names, device):
    todo = {s: [n for n in names if not all(p.exists() for p in feat_paths(n, s))] for s in SPLITS}
    all_todo = sorted({n for v in todo.values() for n in v})
    if not all_todo:
        print("Extracao: nada a fazer (tudo em cache).")
        return
    bbs = {n: get_backbone(n).to(device).eval() for n in all_todo}
    for s in SPLITS:
        ns = todo[s]
        if not ns:
            continue
        sizes = sorted({tuple(bbs[n].input_size) for n in ns})
        loader = DataLoader(MultiResDataset(FGVCAircraftDataset(split=s), sizes), batch_size=32,
                            shuffle=False, num_workers=4)
        feats = {n: [] for n in ns}
        labels = []
        with torch.no_grad():
            for bi, (imgs, y) in enumerate(loader, 1):
                for n in ns:
                    h, w = bbs[n].input_size
                    feats[n].append(bbs[n].forward_features(imgs[f"{h}x{w}"].float().to(device)).cpu())
                labels.append(y)
                if bi % 25 == 0:
                    print(f"[{s}] batch {bi}/{len(loader)}", flush=True)
        y = torch.cat(labels).long()
        Path("features").mkdir(exist_ok=True)
        for n in ns:
            fp, lp = feat_paths(n, s)
            torch.save(torch.cat(feats[n]), fp)
            torch.save(y, lp)
        print(f"[{s}] salvo: {len(y)} amostras, {len(ns)} backbones", flush=True)
    del bbs
    torch.cuda.empty_cache()


def linear_probe(name, seed, spc, device):
    set_seed(seed)
    tr, trl = load_features_for_split(DS, [name], "train")
    va, val = load_features_for_split(DS, [name], "val")
    te, tel = load_features_for_split(DS, [name], "test")
    (trl, val, tel), mp = remap_labels(trl, val, tel)
    idx = select_samples_per_class_indices(trl, samples_per_class=spc, seed=seed)
    tr, trl = [tr[0][idx]], trl[idx]
    tl, vl, sl = make_loader(tr, trl, 128, True), make_loader(va, val, 128, False), make_loader(te, tel, 128, False)
    model = nn.Linear(tr[0].shape[1], len(mp)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    def acc(loader):
        model.eval()
        ok = n = 0
        with torch.no_grad():
            for x, y in loader:
                ok += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
                n += y.numel()
        return ok / n

    best, state = -1, None
    for _ in range(60):
        model.train()
        for x, y in tl:
            loss = crit(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = acc(vl)
        if v > best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return acc(sl)


def train_args(seed, spc):
    return Namespace(ensemble_json=None, ensemble_name=None, backbones=None, fusion_type="direct", proj_dim=0,
                     hidden_dim=512, final_hidden_dim=512, dropout=0.2, batch_size=128, epochs=60, lr=1e-3,
                     seed=seed, use_codecarbon=False, device="auto", train_samples_per_class=spc,
                     skip_feature_finite_check=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ens = {e["ensemble_name"]: e["backbone_names"] for e in json.load(open(ENSEMBLE_JSON, encoding="utf-8"))}
    e9 = ens["ensemble_9_backbones"]
    extract(e9 + INDIVIDUALS, device)

    params = {}
    for n in e9 + INDIVIDUALS:
        params[n] = sum(p.numel() for p in get_backbone(n).parameters())
    e9_params = sum(params[n] for n in e9)

    done = set()
    if OUT.exists():
        done = {(r["model"], r["head"], r["regime"], r["train_seed"]) for r in csv.DictReader(open(OUT, encoding="utf-8"))}
    new = not OUT.exists()
    with open(OUT, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()

        def emit(model, head, regime, seed, acc, p):
            w.writerow({"model": model, "head": head, "regime": regime, "train_seed": seed, "test_acc": acc,
                        "backbone_params": p})
            fh.flush()
            print(f"{model:28s} {head:10s} {regime:8s} seed={seed} acc={acc:.4f}", flush=True)

        for seed in SEEDS:
            for rname, spc in REGIMES:
                if ("REBEL_E9", "mlp512", rname, str(seed)) not in done:
                    r = run_for_dataset(train_args(seed, spc), DS, e9, "task12_e9_direct")
                    emit("REBEL_E9", "mlp512", rname, seed, r["test_acc"], e9_params)
                for n in INDIVIDUALS:
                    if (n, "mlp512", rname, str(seed)) not in done:
                        r = run_for_dataset(train_args(seed, spc), DS, [n], f"task12_single_{n}")
                        emit(n, "mlp512", rname, seed, r["test_acc"], params[n])
                    if (n, "linear", rname, str(seed)) not in done:
                        emit(n, "linear", rname, seed, linear_probe(n, seed, spc, device), params[n])


if __name__ == "__main__":
    main()
