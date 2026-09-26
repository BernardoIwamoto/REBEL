"""Compila task8_corruption_results.csv: queda de acuracia por modelo/cabeca, contra o controle clean_pipeline."""
import csv
import statistics as st
import sys
from collections import defaultdict

PATH = sys.argv[1] if len(sys.argv) > 1 else "task8_corruption_results.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))
DS = ["cifar10", "gtsrb", "flowers102", "eurosat_rgb"]
MODELS = [("REBEL_E9", "mlp512"), ("resnet152.a1_in1k", "mlp512"), ("resnet152.a1_in1k", "linear"),
          ("convnext_tiny.fb_in22k", "mlp512"), ("convnext_tiny.fb_in22k", "linear")]

# acc[(ds, sev, cond, model, head)] = media sobre seeds (em %)
tmp = defaultdict(list)
for r in rows:
    tmp[(r["dataset"], int(r["severity"]), r["condition"], r["model"], r["head"])].append(float(r["acc"]) * 100)
acc = {k: sum(v) / len(v) for k, v in tmp.items()}
corruptions = sorted({k[2] for k in acc if k[1] > 0 and k[2] not in ("clean_pipeline", "clean_cached")})


def label(m, h):
    return f"{m.split('.')[0]}-{h}"


print("n por condicao:", sorted({int(r['n']) for r in rows}), "| corrupcoes:", len(corruptions), "| seeds:", sorted({r['seed'] for r in rows}))
print()
print("=== Controle: acuracia limpa (%), cache original vs caminho do pipeline (mesmo subconjunto) ===")
print(f"{'dataset':12s}" + "".join(f"{label(m, h):>22s}" for m, h in MODELS))
for d in DS:
    print(f"{d:12s}" + "".join(f"{acc[(d, 0, 'clean_pipeline', m, h)]:>22.1f}" for m, h in MODELS) + "   <- clean_pipeline")
    print(f"{'':12s}" + "".join(f"{acc[(d, 0, 'clean_cached', m, h)]:>22.1f}" for m, h in MODELS) + "   <- clean_cached")

for sev in (3, 5):
    print(f"\n=== Severidade {sev}: acuracia media sobre as 15 corrupcoes (%) e queda vs clean_pipeline (pp) ===")
    print(f"{'dataset':12s}" + "".join(f"{label(m, h):>22s}" for m, h in MODELS))
    drops = defaultdict(list)
    for d in DS:
        line1, line2 = f"{d:12s}", f"{'':12s}"
        for m, h in MODELS:
            ctrl = acc[(d, 0, "clean_pipeline", m, h)]
            mean_c = st.mean(acc[(d, sev, c, m, h)] for c in corruptions)
            line1 += f"{mean_c:>22.1f}"
            line2 += f"{'queda ' + format(ctrl - mean_c, '.1f') + ' (ret ' + format(mean_c / ctrl * 100, '.0f') + '%)':>22s}"
            drops[(m, h)].append(ctrl - mean_c)
        print(line1)
        print(line2)
    print(f"{'MEDIA 4 ds':12s}" + "".join(f"{'queda ' + format(st.mean(drops[k]), '.1f'):>22s}" for k in MODELS))

    print(f"\n--- Severidade {sev}: em quantas das 15 corrupcoes a queda do REBEL e MENOR que a do comparador (por dataset) ---")
    for (m, h) in MODELS[1:]:
        cells = []
        for d in DS:
            wins = 0
            for c in corruptions:
                dr = acc[(d, 0, "clean_pipeline", "REBEL_E9", "mlp512")] - acc[(d, sev, c, "REBEL_E9", "mlp512")]
                do = acc[(d, 0, "clean_pipeline", m, h)] - acc[(d, sev, c, m, h)]
                wins += dr < do
            cells.append(f"{d}={wins}/15")
        print(f"  REBEL vs {label(m, h):26s} " + "  ".join(cells))

print("\n=== CIFAR-10, severidade 3: acuracia por corrupcao (%) ===")
print(f"{'corrupcao':20s}" + "".join(f"{label(m, h):>22s}" for m, h in MODELS))
for c in corruptions:
    print(f"{c:20s}" + "".join(f"{acc[('cifar10', 3, c, m, h)]:>22.1f}" for m, h in MODELS))
