#!/bin/bash
#SBATCH --job-name=ww-pilot-a100
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:20:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/home/u220320627/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/results/a100_pilot}"

cd "${PROJECT_DIR}"
git pull --ff-only || true
source "${VENV_DIR}/bin/activate"

echo "=== GPU & PyTorch Check ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| BF16:', torch.cuda.is_bf16_supported())"

echo "=== A100 Pilot: 50 steps Serial vs Parallel ==="
python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_a100.json \
    --parallel-cfg configs/e1_parallel_a100.json \
    --out-dir "${OUT_DIR}" \
    --max-steps 50

echo "=== A100 Pilot: Short E3 System Control ==="
python scripts/run_e3.py \
    --model-cfg configs/e1_serial_a100.json \
    --e3-cfg configs/e3_sys_bench.json \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}/e3_bench" \
    --init-weights "${OUT_DIR}/shared_init.pt" \
    --warmup-steps 3 \
    --measure-steps 15

echo "=== Pilot Summary ==="
cat "${OUT_DIR}/e1_summary.json"
cat "${OUT_DIR}/e3_bench/e3_system_bench.json"
date
