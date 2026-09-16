#!/bin/bash
set -e
PY="./.venv/Scripts/python.exe"
echo "=== [1/4] all_axes E4-E10 ==="
"$PY" scripts/run_all_axes_direct_e4_to_e10.py --skip-feature-extraction --output-csv all_axes_direct_e4_to_e10_FIXED_summary.csv
echo "=== [2/4] Table 4 projected variants (E9 fixed) ==="
"$PY" scripts/task3c_table4_projected_variants.py
echo "=== [3/4] pretrain_only E9 fixed ==="
"$PY" scripts/task3c_pretrain_only_e9.py
echo "=== [4/4] CKA E9/E10 fixed ==="
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset cifar10 --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset gtsrb --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset flowers102 --split test
"$PY" scripts/compute_cka_ensemble.py --ensemble-name ensemble_10_backbones --dataset eurosat_rgb --split test
echo "=== TAREFA 3C: TUDO CONCLUIDO ==="
