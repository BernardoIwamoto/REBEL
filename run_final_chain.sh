#!/bin/bash
set -e
PY="./.venv/Scripts/python.exe"
echo "=== [1/4] Tarefa 2: fechar Table 4 (ensemble original, 3 seeds) ==="
"$PY" scripts/task2_finish_original_ensemble.py
echo "=== [2/4] Tarefa 4: latencia wall-clock E4/E6/E8/E10 ==="
"$PY" scripts/benchmark_ensemble_latency.py
echo "=== [3/4] Tarefa 5: ablacao de capacidade da MLP (E9) ==="
"$PY" scripts/task5_mlp_capacity_ablation.py
echo "=== [4/4] Tarefa 7: random ensemble, 5 sorteios extras ==="
"$PY" scripts/task7_random_ensemble_extra_seeds.py
echo "=== TAREFAS 2, 4, 5, 7: TUDO CONCLUIDO ==="
