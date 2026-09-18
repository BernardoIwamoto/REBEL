#!/bin/bash
PY="./.venv/Scripts/python.exe"
echo "=== [1/2] Tarefa 5: MLP, 3 seeds ==="
"$PY" scripts/task5_mlp_capacity_ablation.py
echo "=== [2/2] Tarefa 7: sorteios 5-9 com seeds 123 e 7 ==="
"$PY" scripts/task7_random_ensemble_extra_seeds.py
echo "=== TAREFAS 5 e 7 (3 seeds): CONCLUIDO ==="
