#!/bin/bash
#SBATCH --job-name=ww-tuning-grid
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
GRID_OUT="${GRID_OUT:-${PROJECT_DIR}/results/phase2_tuning_grid}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Phase 2 Tuning Grid and Dense Serial Checkpoints ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

seed42_init=results/e1_a100_seed42/shared_init.pt
seed123_init=results/e1_a100_seed123/shared_init.pt
final=checkpoints/step_003052.pt
audit_checkpoints=()

for warmup in 150 300; do
    for lr in 3e-4 6e-4 1.2e-3; do
        cell="lr${lr}_w${warmup}"
        if [[ "${lr}" != 6e-4 ]]; then
            run_dir="${GRID_OUT}/${cell}_seed42"
            python scripts/run_e1.py \
                --data-dir "${DATA_DIR}" \
                --serial-cfg "configs/e1_serial_${cell}_a100.json" \
                --parallel-cfg "configs/e1_parallel_${cell}_a100.json" \
                --out-dir "${run_dir}" \
                --init-weights "${seed42_init}"
        elif [[ "${warmup}" == 150 ]]; then
            run_dir=results/e1_a100_seed42
        else
            run_dir=results/e1_w300_a100_seed42
        fi
        audit_checkpoints+=("${cell}_serial=${run_dir}/serial/${final}" "${cell}_parallel=${run_dir}/parallel/${final}")
    done
done

echo "=== Warmup 300 Replication (seed 123) ==="
run_dir="${GRID_OUT}/lr6e-4_w300_seed123"
python scripts/run_e1.py \
    --data-dir "${DATA_DIR}" \
    --serial-cfg configs/e1_serial_w300_a100_seed123.json \
    --parallel-cfg configs/e1_parallel_w300_a100_seed123.json \
    --out-dir "${run_dir}" \
    --init-weights "${seed123_init}"
audit_checkpoints+=("w300_seed123_serial=${run_dir}/serial/${final}" "w300_seed123_parallel=${run_dir}/parallel/${final}")

echo "=== Dense Serial Checkpoints (seeds 42 and 123) ==="
for seed in 42 123; do
    cfg=configs/e1_serial_w300_dense_a100.json
    init="${seed42_init}"
    if [[ "${seed}" == 123 ]]; then
        cfg=configs/e1_serial_w300_dense_a100_seed123.json
        init="${seed123_init}"
    fi
    run_dir="${GRID_OUT}/lr6e-4_w300_serial_dense_seed${seed}"
    python scripts/run_single.py \
        --cfg "${cfg}" --data-dir "${DATA_DIR}" --out-dir "${run_dir}" --init-weights "${init}"
    audit_checkpoints+=("w300_seed${seed}_serial_dense=${run_dir}/${final}")
done

echo "=== Full Validation Audit and Grid Selection ==="
python scripts/eval_full_val.py \
    --data-dir "${DATA_DIR}" --out-json "${GRID_OUT}/full_val_summary.json" \
    --batch-size 32 --prefix-tokens 262144 --checkpoints "${audit_checkpoints[@]}"
python scripts/summarize_tuning_grid.py \
    --audit-json "${GRID_OUT}/full_val_summary.json" --out-csv "${GRID_OUT}/tuning_grid.csv"

echo "=== Pack Lightweight Tuning Results ==="
tar --exclude='*.pt' -czf "${HOME}/phase2_tuning_grid_results.tar.gz" \
    -C "$(dirname "${GRID_OUT}")" "$(basename "${GRID_OUT}")"
ls -lh "${HOME}/phase2_tuning_grid_results.tar.gz"
date
