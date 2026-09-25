#!/bin/bash
# Tarefa 8 (robustez a corrupcoes). Retomavel: pode ser interrompido e rodado de novo.
PY="./.venv/Scripts/python.exe"
echo "=== [1/2] severidade 3 (4 datasets, 15 corrupcoes, 1000 imagens/dataset) ==="
"$PY" scripts/task8_corruption_robustness.py --severities 3
echo "=== [2/2] severidade 5 ==="
"$PY" scripts/task8_corruption_robustness.py --severities 5
echo "=== TAREFA 8 (corrupcoes): CONCLUIDO ==="
