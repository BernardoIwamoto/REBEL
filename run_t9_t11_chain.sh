#!/bin/bash
PY="./.venv/Scripts/python.exe"
echo "=== [1/2] Tarefa 9: LogME baseline ==="
"$PY" scripts/task9_logme_baseline.py
echo "=== [2/2] Tarefa 11: fusao por atencao ==="
"$PY" scripts/task11_attention_fusion.py
echo "=== TAREFAS 9 e 11: CONCLUIDO ==="
