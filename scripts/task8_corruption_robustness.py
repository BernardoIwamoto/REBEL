"""
Tarefa 8 (revisao WACV): robustez a corrupcoes -- REBEL (E9 original) contra
backbones individuais parameter-matched.

Protocolo
---------
* Corrupcoes: as 15 do benchmark ImageNet-C/CIFAR-10-C (pacote `imagecorruptions`,
  com a camada de compatibilidade scripts/corruption_compat.py), severidades
  configuraveis (padrao 3 e 5).
* Dados: subconjunto FIXO e aleatorio (seed 0) de `--n-images` imagens do split
  de teste de cada dataset. As corrupcoes sao aplicadas no dominio uint8 a
  224x224 (imagem original -> resize 224 -> corrupcao -> float -> resize para a
  resolucao nativa de cada backbone). EuroSAT: reflectancia bruta/10000, limitada
  a [0, 0.4] e quantizada em uint8 para corromper; volta a [0, 0.4] depois
  (mesma escala que o pipeline usa: DN/10000).
* Controle honesto: a condicao `clean_pipeline` passa pelo MESMO caminho
  (resize duplo + quantizacao uint8) sem corrupcao. A queda de acuracia deve ser
  medida contra ela (e nao contra as features limpas em cache, `clean_cached`,
  reportadas so como referencia).
* Modelos: REBEL_E9 (concat direta + MLP 512, protocolo do paper), e os
  backbones individuais resnet152.a1_in1k (58,14M params, parameter-matched ao
  E9) e convnext_tiny.fb_in22k (27,8M, comparacao forte), cada um com linear
  probe (protocolo da Secao 5.1) e com a mesma MLP 512.
* Cabecas: treinadas UMA vez em features LIMPAS extraidas pelo MESMO caminho
  das imagens corrompidas (treino e val completos, `clean_pipeline`), regime
  full, Adam 1e-3, 60 epocas, batch 128, melhor val acc, 3 seeds (42, 123, 7).
  Motivo: verificamos que o caminho (resize duplo + uint8) desloca as features
  de alguns backbones (xcit_nano_384, convnext_tiny) em relacao ao cache
  original; treinar no cache tornaria o controle enviesado. Os backbones sao
  congelados; so as imagens de teste sao corrompidas.
* Extracao: cada imagem e decodificada e corrompida uma vez e passa por todos
  os backbones no mesmo lote (workers de CPU fazem decodificacao + corrupcao).
* Retomavel: resultados sao gravados por (dataset, severidade, condicao); as
  cabecas ficam em Paths/corruption/heads/.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.corruption_compat import CORRUPTION_NAMES, corrupt  # noqa: E402  (aplica os patches)
from scripts.train_projected_global_probe_offline import load_features_for_split, remap_labels, set_seed  # noqa: E402
from src.dataset.registry import load_dataset_split  # noqa: E402
from src.utils.factory import get_backbone  # noqa: E402

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
INDIVIDUALS = ["resnet152.a1_in1k", "convnext_tiny.fb_in22k"]
ALL_DATASETS = ("cifar10", "gtsrb", "flowers102", "eurosat_rgb")
SEEDS = (42, 123, 7)
EURO_MAX = 0.4  # limite superior (reflectancia/10000) usado para quantizar EuroSAT em uint8
FIELDS = ["dataset", "severity", "condition", "model", "head", "seed", "n", "acc"]


# ----------------------------------------------------------------- dados ---
def raw_uint8_224(ds_name, ds, i):
    if ds_name == "eurosat_rgb":
        sample = ds.dataset[i]
        x = sample["image"][[3, 2, 1]].float() / 10000.0
        x = TF.resize(x, (224, 224), antialias=True).clamp(0.0, EURO_MAX)
        u8 = (x / EURO_MAX * 255.0).round().byte()
        label = int(sample["label"])
    else:
        img, label = ds.dataset[i]
        x = TF.resize(TF.to_tensor(img), (224, 224), antialias=True).clamp(0.0, 1.0)
        u8 = (x * 255.0).round().byte()
        label = int(label)
    return u8.permute(1, 2, 0).numpy(), label


class CorruptedSubset(Dataset):
    def __init__(self, ds_name, indices, condition, severity, sizes, split="test"):
        self.ds_name, self.indices, self.split = ds_name, [int(i) for i in indices], split
        self.condition, self.severity, self.sizes = condition, severity, sizes
        self._ds = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        if self._ds is None:
            self._ds = load_dataset_split(self.ds_name, self.split)
        i = self.indices[k]
        img, label = raw_uint8_224(self.ds_name, self._ds, i)
        if self.condition != "clean_pipeline":
            np.random.seed(100000 * self.severity + i)
            img = np.clip(np.asarray(corrupt(img, corruption_name=self.condition, severity=self.severity)), 0, 255)
            img = img.astype(np.uint8)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        if self.ds_name == "eurosat_rgb":
            t = t * EURO_MAX
        out = {}
        for (h, w) in self.sizes:
            out[f"{h}x{w}"] = t if (h, w) == (224, 224) else TF.resize(t, (h, w), antialias=True)
        return out, label


def _worker_init(_):
    torch.set_num_threads(1)


def extract_condition(ds_name, indices, condition, severity, bbs, device, workers, split="test"):
    sizes = sorted({tuple(b.input_size) for b in bbs.values()})
    loader = DataLoader(CorruptedSubset(ds_name, indices, condition, severity, sizes, split), batch_size=64,
                        shuffle=False, num_workers=workers, worker_init_fn=_worker_init)
    feats = {n: [] for n in bbs}
    labels = []
    with torch.no_grad():
        for imgs, y in loader:
            for n, b in bbs.items():
                h, w = b.input_size
                feats[n].append(b.forward_features(imgs[f"{h}x{w}"].to(device)).float().cpu())
            labels.append(y)
    return {n: torch.cat(v) for n, v in feats.items()}, torch.cat(labels)


# --------------------------------------------------------------- cabecas ---
class Head(nn.Module):
    def __init__(self, in_dim, n_classes, hidden):
        super().__init__()
        self.net = nn.Linear(in_dim, n_classes) if hidden is None else nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def batched_acc(model, X, y, device):
    model.eval()
    ok = 0
    with torch.no_grad():
        for s in range(0, len(X), 4096):
            ok += (model(X[s:s + 4096].to(device)).argmax(1).cpu() == y[s:s + 4096]).sum().item()
    return ok / len(X)


def train_head(Xtr, ytr, Xva, yva, n_classes, hidden, seed, epochs, device):
    set_seed(seed)
    model = Head(Xtr.shape[1], n_classes, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    Xg, yg = Xtr.to(device), ytr.to(device)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xg), device=device)
        for s in range(0, len(Xg), 128):
            idx = perm[s:s + 128]
            loss = crit(model(Xg[idx]), yg[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = batched_acc(model, Xva, yva, device)
        if v > best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    return model


def head_specs(e9):
    specs = [("REBEL_E9", "mlp512", 512, e9)]
    for n in INDIVIDUALS:
        specs += [(n, "linear", None, [n]), (n, "mlp512", 512, [n])]
    return specs


def pipeline_features(ds_name, split, e9, bbs, device, workers, cache_dir, limit):
    """Features LIMPAS de um split inteiro extraidas pelo mesmo caminho das imagens corrompidas
    (clean_pipeline). Cacheadas em disco; os rotulos sao conferidos contra o cache original."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{ds_name}__{split}__lim{limit}"
    paths = {n: cache_dir / f"{tag}__{n}.pt" for n in bbs}
    _, y_cached = load_features_for_split(ds_name, [e9[0]], split, check_finite=False)
    n_total = len(y_cached) if limit <= 0 else min(limit, len(y_cached))
    if all(p.exists() for p in paths.values()):
        return {n: torch.load(p, map_location="cpu") for n, p in paths.items()}, y_cached[:n_total]
    t0 = time.time()
    print(f"  [pipeline] extraindo {ds_name}/{split} ({n_total} imagens) ...", flush=True)
    feats, labels = extract_condition(ds_name, list(range(n_total)), "clean_pipeline", 1, bbs, device, workers, split)
    if not torch.equal(labels, y_cached[:n_total]):
        raise RuntimeError(f"Rotulos de {ds_name}/{split} nao batem com o cache original: verifique a ordem do split.")
    for n, p in paths.items():
        torch.save(feats[n], p)
    print(f"  [pipeline] {ds_name}/{split} pronto em {(time.time() - t0) / 60:.1f} min", flush=True)
    return feats, labels


def get_heads(ds_name, e9, bbs, seeds, epochs, heads_dir, cache_dir, device, workers, limit):
    """Treina (ou recarrega) todas as cabecas em features limpas do caminho do pipeline."""
    heads_dir.mkdir(parents=True, exist_ok=True)
    _, ytr0 = load_features_for_split(ds_name, [e9[0]], "train", check_finite=False)
    _, yva0 = load_features_for_split(ds_name, [e9[0]], "val", check_finite=False)
    _, yte0 = load_features_for_split(ds_name, [e9[0]], "test", check_finite=False)
    (ytr, yva, _), mapping = remap_labels(ytr0, yva0, yte0)
    n_classes = len(mapping)
    specs = head_specs(e9)
    need = [(m, h, sd) for (m, h, _, _) in specs for sd in seeds
            if not (heads_dir / f"{ds_name}__{m}__{h}__s{sd}.pt").exists()]
    Ftr = Fva = None
    if need:
        Ftr, _ = pipeline_features(ds_name, "train", e9, bbs, device, workers, cache_dir, limit)
        Fva, _ = pipeline_features(ds_name, "val", e9, bbs, device, workers, cache_dir, limit)
        ytr, yva = ytr[:len(Ftr[e9[0]])], yva[:len(Fva[e9[0]])]
    heads = {}
    for model_name, head_name, hidden, names in specs:
        for seed in seeds:
            path = heads_dir / f"{ds_name}__{model_name}__{head_name}__s{seed}.pt"
            if path.exists():
                blob = torch.load(path, map_location="cpu")
                m = Head(blob["in_dim"], n_classes, hidden)
                m.load_state_dict(blob["state"])
            else:
                Xtr = torch.cat([Ftr[n] for n in names], dim=1)
                Xva = torch.cat([Fva[n] for n in names], dim=1)
                t0 = time.time()
                m = train_head(Xtr, ytr, Xva, yva, n_classes, hidden, seed, epochs, device)
                torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "in_dim": Xtr.shape[1]}, path)
                print(f"  [cabeca] {ds_name} {model_name} {head_name} seed={seed}: treinada em {time.time() - t0:.0f}s", flush=True)
            heads[(model_name, head_name, seed)] = (m.to(device), names)
    return heads, mapping


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS), choices=ALL_DATASETS)
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--severities", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--corruptions", nargs="+", default=CORRUPTION_NAMES)
    ap.add_argument("--train-limit", type=int, default=0, help="so para teste de fumaca: limita imagens de treino/val")
    ap.add_argument("--out", type=Path, default=Path("task8_corruption_results.csv"))
    ap.add_argument("--heads-dir", type=Path, default=Path("Paths/corruption/heads"))
    ap.add_argument("--cache-dir", type=Path, default=Path("Paths/corruption/pipeline_feats"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e9 = {e["ensemble_name"]: e["backbone_names"] for e in json.load(open(ENSEMBLE_JSON, encoding="utf-8"))}["ensemble_9_backbones"]
    names_all = e9 + INDIVIDUALS
    print(f"Backbones ({len(names_all)}): {', '.join(names_all)}", flush=True)
    bbs = {n: get_backbone(n).to(device).eval() for n in names_all}
    for b in bbs.values():
        for p in b.parameters():
            p.requires_grad = False

    done = set()
    if args.out.exists():
        done = {(r["dataset"], r["severity"], r["condition"]) for r in csv.DictReader(open(args.out, encoding="utf-8"))}
    new = not args.out.exists()
    fh = open(args.out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        writer.writeheader()
        fh.flush()

    t_start = time.time()
    for ds_name in args.datasets:
        print(f"\n===== {ds_name} =====", flush=True)
        heads, mapping = get_heads(ds_name, e9, bbs, args.seeds, args.epochs, args.heads_dir, args.cache_dir,
                                   device, args.workers, args.train_limit)
        _, yte_all = load_features_for_split(ds_name, [e9[0]], "test", check_finite=False)
        n_test = len(yte_all)
        idx = np.sort(np.random.RandomState(0).choice(n_test, size=min(args.n_images, n_test), replace=False))
        y_orig = yte_all[idx]
        y_map = torch.tensor([mapping[int(v)] for v in y_orig.tolist()])

        def eval_rows(feats_by_name, severity, condition):
            rows = []
            for (model_name, head_name, seed), (m, names) in heads.items():
                X = torch.cat([feats_by_name[n] for n in names], dim=1)
                rows.append({"dataset": ds_name, "severity": severity, "condition": condition, "model": model_name,
                             "head": head_name, "seed": seed, "n": len(y_map), "acc": batched_acc(m, X, y_map, device)})
            return rows

        # referencia: features limpas do cache ORIGINAL (pipeline original) no mesmo subconjunto
        if (ds_name, "0", "clean_cached") not in done:
            cached_test = {}
            for n in names_all:
                f, _ = load_features_for_split(ds_name, [n], "test", check_finite=False)
                cached_test[n] = f[0].float()[torch.from_numpy(idx)]
            writer.writerows(eval_rows(cached_test, 0, "clean_cached"))
            fh.flush()

        conditions = [(0, "clean_pipeline")] + [(s, c) for s in args.severities for c in args.corruptions]
        for severity, cond in conditions:
            if (ds_name, str(severity), cond) in done:
                continue
            t0 = time.time()
            feats, labels = extract_condition(ds_name, idx, cond, max(severity, 1), bbs, device, args.workers)
            if not torch.equal(labels, y_orig):
                raise RuntimeError(f"Rotulos do subconjunto nao batem com o cache em {ds_name}/{cond}: verifique a ordem do split.")
            rows = eval_rows(feats, severity, cond)
            writer.writerows(rows)
            fh.flush()
            reb = np.mean([r["acc"] for r in rows if r["model"] == "REBEL_E9"]) * 100
            print(f"[{ds_name}] sev={severity} {cond:18s} REBEL={reb:5.1f}%  ({time.time() - t0:.0f}s, total {(time.time() - t_start) / 60:.1f} min)", flush=True)
    fh.close()
    print(f"\nConcluido em {(time.time() - t_start) / 60:.1f} min. Resultados: {args.out}")


if __name__ == "__main__":
    main()
