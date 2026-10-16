"""
run_new_datasets_suite.py -- orquestrador unico para avaliar o REBEL em
datasets novos, alem dos 4 originais (CIFAR-10, GTSRB, Flowers-102, EuroSAT).

Mesmo papel que scripts/run_ablation_*.py e scripts/run_all_axes_direct_e4_to_e10.py
tem para os experimentos originais: um comando so, retomavel (pula o que ja
esta pronto no CSV de saida), e pensado para rodar em uma maquina sem
supervisao por varias horas.

TOLERANCIA A FALHAS (importante para rodar sem supervisao via SSH): cada
unidade de trabalho (extracao de 1 backbone, treino de 1 config/seed) e
isolada em try/except. Uma falha (OOM, incompatibilidade de versao de lib,
download bloqueado, etc.) e registrada em <out>.errors.csv com o traceback
completo, a GPU e limpa (torch.cuda.empty_cache) e o script CONTINUA para a
proxima unidade -- nunca aborta por causa de uma falha isolada. Ao final,
imprime um resumo com quantas unidades deram certo/falharam e lista as
falhas, para correcao manual depois.

Datasets cobertos por padrao: oxford_pet (37 classes, racas de gato/cao) e
dtd (47 classes, texturas) -- registrados em src/dataset/registry.py. Reaproveita
fgvc_aircraft se passado em --datasets (ja tratado pela Tarefa 12, roda de novo
so se o CSV de saida for diferente ou ainda nao tiver essas linhas).

Para cada dataset roda:
  1) Extracao de features (E9 original + individuais), decodificando cada
     imagem uma vez e passando por todos os backbones no mesmo lote.
  2) Baseline REBEL E9 (concat direta + MLP 512, protocolo do paper), 3 seeds,
     full + 10-shot.
  3) Comparacao com backbones individuais parameter-matched (linear probe e
     MLP 512), 3 seeds, full + 10-shot.
  4) Ablacao de fusao no mesmo E9: direct_concat vs projected d_p=256,
     3 seeds, regime full (mesmo formato da Table 4 do paper).

Uso (tudo de uma vez, retomavel, pensado para rodar via nohup/tmux na maquina
remota):
    python scripts/run_new_datasets_suite.py

Saida:
    task_new_datasets_summary.csv   (resultados; mesmas colunas pros 3 tipos
                                      de corrida, com "ablation" vazio quando
                                      nao aplicavel)
    task_new_datasets_summary.errors.csv  (falhas, com traceback resumido)
"""
import argparse
import csv
import json
import sys
import time
import traceback
from argparse import Namespace
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_projected_global_probe_offline import (  # noqa: E402
    load_features_for_split, make_loader, remap_labels, run_for_dataset, set_seed)
from src.dataset.registry import load_dataset_split  # noqa: E402
from src.utils.factory import get_backbone  # noqa: E402
from src.utils.feature_paths import build_single_feature_stem  # noqa: E402
from src.utils.low_data import select_samples_per_class_indices  # noqa: E402

ENSEMBLE_JSON = Path("Paths/vibes_backbone_selection/diverse_ensembles/diverse_ensembles.json")
ENSEMBLE_NAME = "ensemble_9_backbones"
INDIVIDUALS = ["resnet152.a1_in1k", "convnext_tiny.fb_in22k"]
DEFAULT_DATASETS = ["oxford_pet", "dtd"]
SEEDS = (42, 123, 7)
REGIMES = (("full", 0), ("10-shot", 10))
SPLITS = ("train", "val", "test")
FIELDS = ["dataset", "stage", "model", "head", "regime", "train_seed", "test_acc", "f1_macro", "f1_weighted", "backbone_params"]


# --------------------------------------------------------------- erros ----
class ErrorLog:
    """Acumula falhas sem interromper o resto da corrida; grava a cada falha
    (nao so no final) para nao perder nada se o processo cair."""

    def __init__(self, path: Path):
        self.path = path
        self.fields = ["timestamp", "stage", "context", "error_type", "error_message", "traceback"]
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.fields).writeheader()

    def record(self, stage: str, context: str, exc: Exception):
        tb = traceback.format_exc()
        print(f"\n!!! FALHA em [{stage}] {context}: {type(exc).__name__}: {exc}\n{tb}\n(registrado em {self.path}, continuando)\n", flush=True)
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "stage": stage,
                "context": context,
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "traceback": tb[-4000:],
            })
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ------------------------------------------------------------- extracao ----
def feat_paths(ds_name, name, split):
    stem = build_single_feature_stem(ds_name, name)
    return Path(f"features/features_{stem}_{split}.pt"), Path(f"features/labels_{stem}_{split}.pt")


class MultiResDataset(Dataset):
    """Decodifica cada imagem uma vez e devolve uma copia redimensionada por
    resolucao nativa distinta entre os backbones do lote."""

    def __init__(self, ds_name, split, sizes):
        self.base = load_dataset_split(ds_name, split)
        self.sizes = sizes

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        sample = self.base[i]
        raw, label = sample["image"], sample["label"]
        return {f"{h}x{w}": TF.resize(raw, (h, w), antialias=True) for (h, w) in self.sizes}, label


def extract_backbone_group(ds_name, names, errors: ErrorLog):
    """Extrai features para os backbones de `names` que ainda nao estao em
    cache, UM DATASET DE CADA VEZ. Backbones que falham ao carregar (ex:
    incompatibilidade de versao do timm na maquina remota) sao pulados
    individualmente -- os outros continuam normalmente."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    todo_by_split = {s: [n for n in names if not all(p.exists() for p in feat_paths(ds_name, n, s))] for s in SPLITS}
    all_todo = sorted({n for v in todo_by_split.values() for n in v})
    if not all_todo:
        print(f"[{ds_name}] extracao: nada a fazer (tudo em cache).", flush=True)
        return

    bbs = {}
    for n in all_todo:
        try:
            bbs[n] = get_backbone(n).to(device).eval()
        except Exception as e:
            errors.record("extract/load_backbone", f"{ds_name}/{n}", e)

    for split in SPLITS:
        ns = [n for n in todo_by_split[split] if n in bbs]
        if not ns:
            continue
        try:
            sizes = sorted({tuple(bbs[n].input_size) for n in ns})
            loader = DataLoader(MultiResDataset(ds_name, split, sizes), batch_size=32, shuffle=False, num_workers=4)
            feats = {n: [] for n in ns}
            labels = []
            failed_this_split = set()
            with torch.no_grad():
                for bi, (imgs, y) in enumerate(loader, 1):
                    for n in list(ns):
                        if n in failed_this_split:
                            continue
                        try:
                            h, w = bbs[n].input_size
                            feats[n].append(bbs[n].forward_features(imgs[f"{h}x{w}"].float().to(device)).cpu())
                        except Exception as e:
                            errors.record("extract/forward", f"{ds_name}/{split}/{n}", e)
                            failed_this_split.add(n)
                    labels.append(y)
                    if bi % 25 == 0:
                        print(f"[{ds_name}][{split}] batch {bi}/{len(loader)}", flush=True)
            y_all = torch.cat(labels).long()
            Path("features").mkdir(exist_ok=True)
            for n in ns:
                if n in failed_this_split or not feats[n]:
                    continue
                fp, lp = feat_paths(ds_name, n, split)
                torch.save(torch.cat(feats[n]), fp)
                torch.save(y_all, lp)
            print(f"[{ds_name}][{split}] salvo: {len(y_all)} amostras, {len(ns) - len(failed_this_split)}/{len(ns)} backbones ok", flush=True)
        except Exception as e:
            errors.record("extract/split", f"{ds_name}/{split}", e)
    del bbs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def available(ds_name, names):
    """So os backbones de `names` com features completas (3 splits) -- os que
    falharam na extracao ficam de fora, sem travar o resto do pipeline."""
    def complete(n):
        return all(fp.exists() and lp.exists() for s in SPLITS for fp, lp in [feat_paths(ds_name, n, s)])
    return [n for n in names if complete(n)]


# -------------------------------------------------------- linear probe ----
def linear_probe(ds_name, name, seed, spc, device):
    set_seed(seed)
    tr, trl = load_features_for_split(ds_name, [name], "train")
    va, val = load_features_for_split(ds_name, [name], "val")
    te, tel = load_features_for_split(ds_name, [name], "test")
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


def train_args(seed, spc, fusion_type="direct", proj_dim=0):
    return Namespace(ensemble_json=None, ensemble_name=None, backbones=None, fusion_type=fusion_type,
                     proj_dim=proj_dim, hidden_dim=512, final_hidden_dim=512, dropout=0.2, batch_size=128,
                     epochs=60, lr=1e-3, seed=seed, use_codecarbon=False, device="auto",
                     train_samples_per_class=spc, skip_feature_finite_check=False)


# ---------------------------------------------------------------- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out", type=Path, default=Path("task_new_datasets_summary.csv"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    errors = ErrorLog(args.out.with_suffix(".errors.csv"))

    try:
        e9 = {e["ensemble_name"]: e["backbone_names"] for e in json.load(open(ENSEMBLE_JSON, encoding="utf-8"))}[ENSEMBLE_NAME]
    except Exception as e:
        errors.record("setup", "load ensemble json", e)
        print("Nao consegui carregar o ensemble oficial; abortando (isso nao e uma falha isolada).")
        return

    done = set()
    if args.out.exists():
        with open(args.out, newline="", encoding="utf-8") as f:
            done = {(r["dataset"], r["stage"], r["model"], r["head"], r["regime"], r["train_seed"]) for r in csv.DictReader(f)}
    new_file = not args.out.exists()
    fh = open(args.out, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
        fh.flush()

    n_ok, n_fail = 0, 0

    def emit(ds, stage, model, head, regime, seed, acc, params=""):
        writer.writerow({"dataset": ds, "stage": stage, "model": model, "head": head, "regime": regime,
                         "train_seed": seed, "test_acc": acc, "f1_macro": "", "f1_weighted": "", "backbone_params": params})
        fh.flush()
        print(f"  {ds:12s} {stage:10s} {model:28s} {head:10s} {regime:8s} seed={seed} acc={acc:.4f}", flush=True)

    for ds_name in args.datasets:
        print(f"\n===== {ds_name} =====", flush=True)
        try:
            extract_backbone_group(ds_name, e9 + INDIVIDUALS, errors)
        except Exception as e:
            errors.record("extract", ds_name, e)
            print(f"[{ds_name}] extracao falhou por completo; pulando o dataset inteiro.", flush=True)
            continue

        e9_ok = available(ds_name, e9)
        if len(e9_ok) < len(e9):
            errors.record("setup", f"{ds_name}: E9 incompleto ({len(e9_ok)}/{len(e9)} backbones com features)",
                          RuntimeError(f"faltando: {sorted(set(e9) - set(e9_ok))}"))

        # --- 1) baseline REBEL E9 ---
        if len(e9_ok) == len(e9):
            for seed in SEEDS:
                for rname, spc in REGIMES:
                    key = (ds_name, "baseline", "REBEL_E9", "mlp512", rname, str(seed))
                    if key in done:
                        continue
                    try:
                        r = run_for_dataset(train_args(seed, spc), ds_name, e9, "new_ds_rebel_e9")
                        emit(ds_name, "baseline", "REBEL_E9", "mlp512", rname, seed, r["test_acc"])
                        n_ok += 1
                    except Exception as e:
                        errors.record("train/baseline", f"{ds_name} REBEL_E9 {rname} seed={seed}", e)
                        n_fail += 1
        else:
            print(f"[{ds_name}] pulando baseline REBEL_E9: faltam backbones do E9 (ver errors.csv).", flush=True)

        # --- 2) ablacao de fusao: projected d_p=256 (o "direct" ja e o baseline acima) ---
        if len(e9_ok) == len(e9):
            for seed in SEEDS:
                key = (ds_name, "ablation_fusion", "REBEL_E9", "proj256", "full", str(seed))
                if key in done:
                    continue
                try:
                    r = run_for_dataset(train_args(seed, 0, "projected", 256), ds_name, e9, "new_ds_ablation_proj256")
                    emit(ds_name, "ablation_fusion", "REBEL_E9", "proj256", "full", seed, r["test_acc"])
                    n_ok += 1
                except Exception as e:
                    errors.record("train/ablation_fusion", f"{ds_name} proj256 seed={seed}", e)
                    n_fail += 1

        # --- 3) individuais parameter-matched (linear + mlp512) ---
        for name in INDIVIDUALS:
            if name not in available(ds_name, [name]):
                errors.record("setup", f"{ds_name}: individual {name} sem features", RuntimeError("extracao falhou"))
                continue
            try:
                params = sum(p.numel() for p in get_backbone(name).parameters())
            except Exception as e:
                errors.record("setup", f"{ds_name}: contagem de parametros de {name}", e)
                params = ""
            for seed in SEEDS:
                for rname, spc in REGIMES:
                    key_mlp = (ds_name, "individual", name, "mlp512", rname, str(seed))
                    if key_mlp not in done:
                        try:
                            r = run_for_dataset(train_args(seed, spc), ds_name, [name], f"new_ds_individual_{name}")
                            emit(ds_name, "individual", name, "mlp512", rname, seed, r["test_acc"], params)
                            n_ok += 1
                        except Exception as e:
                            errors.record("train/individual_mlp", f"{ds_name} {name} {rname} seed={seed}", e)
                            n_fail += 1
                    key_lin = (ds_name, "individual", name, "linear", rname, str(seed))
                    if key_lin not in done:
                        try:
                            acc = linear_probe(ds_name, name, seed, spc, device)
                            emit(ds_name, "individual", name, "linear", rname, seed, acc, params)
                            n_ok += 1
                        except Exception as e:
                            errors.record("train/individual_linear", f"{ds_name} {name} {rname} seed={seed}", e)
                            n_fail += 1

    fh.close()
    print(f"\n===== RESUMO =====\nUnidades concluidas com sucesso: {n_ok}\nUnidades que falharam: {n_fail}", flush=True)
    if n_fail:
        print(f"Detalhes das falhas em: {errors.path} (revisar e corrigir manualmente)", flush=True)
    print(f"Resultados em: {args.out}", flush=True)


if __name__ == "__main__":
    main()
