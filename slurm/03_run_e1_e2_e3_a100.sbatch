#!/bin/bash
#SBATCH --job-name=ww-e1-e2-e3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=3:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
E1_OUT="${E1_OUT:-${PROJECT_DIR}/results/e1_a100_seed42}"
E2_OUT="${E2_OUT:-${PROJECT_DIR}/results/e2_a100_seed42}"
E3_OUT="${E3_OUT:-${PROJECT_DIR}/results/e3_a100_seed42}"

cd "${PROJECT_DIR}"
git pull --ff-only || true
source "${VENV_DIR}/bin/activate"

echo "=== Formal E1-E3 Run on A100 ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== [1/3] Formal E1: Serial vs Parallel (100M tokens) ==="
python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_a100.json \
    --parallel-cfg configs/e1_parallel_a100.json \
    --out-dir "${E1_OUT}"

echo "=== [2/3] Formal E2: Checkpoint x Layer alpha Intervention ==="
python scripts/run_e2.py \
    --serial-run-dir "${E1_OUT}/serial" \
    --data-dir "${DATA_DIR}" \
    --out-dir "${E2_OUT}" \
    --alphas 0.0 0.5 \
    --batch-size 16 \
    --max-batches 32

echo "=== [3/3] Formal E3: B2 System Control & Profiler ==="
python scripts/run_e3.py \
    --model-cfg configs/e1_serial_a100.json \
    --e3-cfg configs/e3_sys_bench.json \
    --data-dir "${DATA_DIR}" \
    --out-dir "${E3_OUT}" \
    --init-weights "${E1_OUT}/shared_init.pt"

echo "=== Formal E1 Summary ==="
cat "${E1_OUT}/e1_summary.json"
echo "=== Formal E3 Summary ==="
cat "${E3_OUT}/e3_system_bench.json"
echo "=== All Formal E1-E3 Experiments Completed ==="
date
