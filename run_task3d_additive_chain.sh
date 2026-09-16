#!/bin/bash
set -e
PY="./.venv/Scripts/python.exe"
echo "=== [1/3] all_axes E4-E10 (criterio aditivo) ==="
"$PY" scripts/run_all_axes_direct_e4_to_e10.py --skip-feature-extraction --output-csv all_axes_direct_e4_to_e10_ADDITIVE_summary.csv
echo "=== [2/3] Table 4 projected variants (E9 aditivo) ==="
"$PY" scripts/task3c_table4_projected_variants.py
echo "=== [3/3] CKA E9/E10 aditivo ==="
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset cifar10 --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset gtsrb --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset flowers102 --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset eurosat_rgb --split test
echo "=== TAREFA 3D (criterio aditivo): TUDO CONCLUIDO ==="
