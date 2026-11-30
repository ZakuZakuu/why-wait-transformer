#!/bin/bash
#SBATCH --job-name=ww-e1-500m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=3:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_500m}"
E1_OUT="${E1_OUT:-${PROJECT_DIR}/results/e1_500m_a100_seed42}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Formal E1 Long-Horizon Run (500M tokens, seed=42) on A100 ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_500m_a100.json \
    --parallel-cfg configs/e1_parallel_500m_a100.json \
    --out-dir "${E1_OUT}" \
    --init-weights results/e1_a100_seed42/shared_init.pt

echo "=== Pack 500M Lightweight Results ==="
tar --exclude='*.pt' -czf "${HOME}/e1_500m_seed42_results.tar.gz" \
    results/e1_500m_a100_seed42
ls -lh "${HOME}/e1_500m_seed42_results.tar.gz"

echo "=== 500M E1 Summary ==="
cat "${E1_OUT}/e1_summary.json"
date
