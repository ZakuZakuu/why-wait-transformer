#!/bin/bash
#SBATCH --job-name=ww-ext-short
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:45:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Short Extensions Job (Hybrid-L0-Serial + Fine Alpha Sweep + E3 SDPA) ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== [1/3] Task 1: Hybrid-L0-Serial (100M tokens, shared_init from seed=42) ==="
python scripts/run_single.py \
    --cfg configs/e1_hybrid_l0_a100.json \
    --data-dir "${DATA_DIR}" \
    --out-dir results/e1_hybrid_l0_a100_seed42 \
    --init-weights results/e1_a100_seed42/shared_init.pt

echo "=== [2/3] Task 2: Fine-grained Alpha Sweep on Final Checkpoints (seed=42 & seed=123) ==="
python scripts/run_e2.py \
    --checkpoints results/e1_a100_seed42/serial/checkpoints/step_003052.pt \
    --data-dir "${DATA_DIR}" \
    --out-dir results/e2_alpha_sweep_seed42 \
    --alphas 0.0 0.05 0.1 0.2 0.3 0.5 0.75 1.0 \
    --batch-size 16 \
    --max-batches 32 \
    --skip-heatmaps

python scripts/run_e2.py \
    --checkpoints results/e1_a100_seed123/serial/checkpoints/step_003052.pt \
    --data-dir "${DATA_DIR}" \
    --out-dir results/e2_alpha_sweep_seed123 \
    --alphas 0.0 0.05 0.1 0.2 0.3 0.5 0.75 1.0 \
    --batch-size 16 \
    --max-batches 32 \
    --skip-heatmaps

echo "=== [3/3] Task 4: E3 use_sdpa=True Control at mb16_ga2 ==="
python scripts/run_e3.py \
    --model-cfg configs/e1_serial_a100.json \
    --e3-cfg configs/e3_sys_bench.json \
    --data-dir "${DATA_DIR}" \
    --out-dir results/e3_a100_sdpa_seed42 \
    --init-weights results/e1_a100_seed42/shared_init.pt \
    --use-sdpa \
    --variants mb16_ga2

echo "=== Pack Short Extension Results ==="
tar --exclude='*.pt' -czf "${HOME}/ext_short_results.tar.gz" \
    results/e1_hybrid_l0_a100_seed42 \
    results/e2_alpha_sweep_seed42 \
    results/e2_alpha_sweep_seed123 \
    results/e3_a100_sdpa_seed42
ls -lh "${HOME}/ext_short_results.tar.gz"

echo "=== Hybrid-L0-Serial Manifest ==="
cat results/e1_hybrid_l0_a100_seed42/run_manifest.json
echo "=== E3 SDPA Summary ==="
cat results/e3_a100_sdpa_seed42/e3_system_bench.json
date
