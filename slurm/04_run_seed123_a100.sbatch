#!/bin/bash
#SBATCH --job-name=ww-e1-e2-s123
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=2:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
E1_OUT="${E1_OUT:-${PROJECT_DIR}/results/e1_a100_seed123}"
E2_OUT="${E2_OUT:-${PROJECT_DIR}/results/e2_a100_seed123}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Formal E1 + E2 Replication Run (seed=123) on A100 ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== [1/2] Formal E1 (seed=123): Serial vs Parallel (100M tokens) ==="
python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_a100_seed123.json \
    --parallel-cfg configs/e1_parallel_a100_seed123.json \
    --out-dir "${E1_OUT}"

echo "=== [2/2] Formal E2 (seed=123): Checkpoint x Layer alpha Intervention ==="
python scripts/run_e2.py \
    --serial-run-dir "${E1_OUT}/serial" \
    --data-dir "${DATA_DIR}" \
    --out-dir "${E2_OUT}" \
    --alphas 0.0 0.5 \
    --batch-size 16 \
    --max-batches 32

echo "=== Pack Lightweight Results (seed=123) ==="
tar --exclude='*.pt' -czf "${HOME}/e1_e2_seed123_results.tar.gz" \
    results/e1_a100_seed123 \
    results/e2_a100_seed123
ls -lh "${HOME}/e1_e2_seed123_results.tar.gz"

echo "=== Formal E1 (seed=123) Summary ==="
cat "${E1_OUT}/e1_summary.json"
echo "=== Seed 123 Replication Completed ==="
date
