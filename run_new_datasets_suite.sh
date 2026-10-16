#!/bin/bash
# Ponto de entrada unico para a Tarefa "novos datasets" (oxford_pet, dtd por
# padrao). Pensado para rodar sem supervisao via SSH, por varias horas.
#
# Uso (na maquina remota, depois de "git pull"):
#   nohup ./run_new_datasets_suite.sh > run_new_datasets_suite.log 2>&1 &
#   disown
#
# Para rodar so um dataset, ou acrescentar outro (ja registrado em
# src/dataset/registry.py):
#   nohup ./run_new_datasets_suite.sh --datasets oxford_pet > run_new_datasets_suite.log 2>&1 &
#
# Variavel de ambiente PYTHON_BIN: caminho do python do ambiente (venv/conda).
# Default: "python3".
#
# E' seguro rodar de novo (inclusive depois de interrompido): o script pula
# tudo que ja esta em task_new_datasets_summary.csv.

set -uo pipefail  # sem -e: uma falha isolada NAO deve abortar o script
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "./.venv/Scripts/python.exe" ]; then
    PYTHON_BIN="./.venv/Scripts/python.exe"   # venv local (Windows)
  elif [ -x "./.venv/bin/python" ]; then
    PYTHON_BIN="./.venv/bin/python"           # venv local (Linux/Mac)
  else
    PYTHON_BIN="python3"                      # fallback: python do PATH (ex: maquina remota via SSH)
  fi
fi

echo "=== run_new_datasets_suite.sh iniciado em $(date) ==="
echo "python: $(command -v "$PYTHON_BIN") ($($PYTHON_BIN --version 2>&1))"
"$PYTHON_BIN" -c "import torch; print('cuda disponivel:', torch.cuda.is_available())" || true

"$PYTHON_BIN" scripts/run_new_datasets_suite.py "$@"
status=$?

echo "=== run_new_datasets_suite.sh terminou em $(date) (exit code $status) ==="
if [ -f task_new_datasets_summary.errors.csv ]; then
  n_errors=$(($(wc -l < task_new_datasets_summary.errors.csv) - 1))
  echo "Falhas registradas: $n_errors (ver task_new_datasets_summary.errors.csv)"
fi
exit $status
