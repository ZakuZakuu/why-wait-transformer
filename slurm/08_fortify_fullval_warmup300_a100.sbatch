#!/bin/bash
#SBATCH --job-name=ww-fortify-1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Fortify Job 1: Full-Val Audit (2.72M tokens) + 100M Warmup=300 Ablation ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

echo "=== [1/2] Full-Val Audit across all existing final checkpoints ==="
python scripts/eval_full_val.py \
    --data-dir "${DATA_DIR}" \
    --out-json results/full_val_audit/full_val_summary.json \
    --batch-size 32 \
    --prefix-tokens 262144 \
    --alpha-check-ckpt results/e1_a100_seed42/serial/checkpoints/step_003052.pt \
    --checkpoints \
        100m_s42_serial=results/e1_a100_seed42/serial/checkpoints/step_003052.pt \
        100m_s42_parallel=results/e1_a100_seed42/parallel/checkpoints/step_003052.pt \
        100m_s42_hybrid_l0=results/e1_hybrid_l0_a100_seed42/checkpoints/step_003052.pt \
        100m_s123_serial=results/e1_a100_seed123/serial/checkpoints/step_003052.pt \
        100m_s123_parallel=results/e1_a100_seed123/parallel/checkpoints/step_003052.pt \
        500m_s42_serial=results/e1_500m_a100_seed42/serial/checkpoints/step_015259.pt \
        500m_s42_parallel=results/e1_500m_a100_seed42/parallel/checkpoints/step_015259.pt

echo "=== [2/2] 100M Warmup=300 Ablation (seed=42, shared_init from seed=42) ==="
python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_w300_a100.json \
    --parallel-cfg configs/e1_parallel_w300_a100.json \
    --out-dir results/e1_w300_a100_seed42 \
    --init-weights results/e1_a100_seed42/shared_init.pt

echo "=== Pack Fortify Job 1 Lightweight Results ==="
tar --exclude='*.pt' -czf "${HOME}/fortify_job1_results.tar.gz" \
    results/full_val_audit \
    results/e1_w300_a100_seed42
ls -lh "${HOME}/fortify_job1_results.tar.gz"

echo "=== Full-Val Audit JSON ==="
cat results/full_val_audit/full_val_summary.json
echo "=== Warmup=300 E1 Summary ==="
cat results/e1_w300_a100_seed42/e1_summary.json
date
