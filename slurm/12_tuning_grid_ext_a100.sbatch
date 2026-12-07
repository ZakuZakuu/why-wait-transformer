#!/bin/bash
#SBATCH --job-name=ww-tuning-grid-ext
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=6:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
GRID_OUT="${GRID_OUT:-${PROJECT_DIR}/results/phase2_tuning_grid}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Phase 2 Tuning Grid Extension ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

final=checkpoints/step_003052.pt
audit_checkpoints=()

add_audit_pair() {
    local label=$1 run_dir=$2
    audit_checkpoints+=("${label}_serial=${run_dir}/serial/${final}"
                        "${label}_parallel=${run_dir}/parallel/${final}")
}

# Reevaluate the original grid and the existing 6e-4 replications together.
for warmup in 150 300; do
    for lr in 3e-4 1.2e-3; do
        cell="lr${lr}_w${warmup}"
        add_audit_pair "${cell}" "${GRID_OUT}/${cell}_seed42"
    done
done
add_audit_pair lr6e-4_w150 results/e1_a100_seed42
add_audit_pair lr6e-4_w300 results/e1_w300_a100_seed42
add_audit_pair w150_seed123 results/e1_a100_seed123
add_audit_pair w300_seed123 "${GRID_OUT}/lr6e-4_w300_seed123"

for seed in 42 123; do
    init="results/e1_a100_seed${seed}/shared_init.pt"
    rates=(2.4e-3 4.8e-3)
    suffix=
    if [[ "${seed}" == 123 ]]; then
        rates=(1.2e-3 2.4e-3)
        suffix=_seed123
    fi
    for warmup in 150 300; do
        for lr in "${rates[@]}"; do
            cell="lr${lr}_w${warmup}"
            run_dir="${GRID_OUT}/${cell}_seed${seed}"
            python scripts/run_e1.py \
                --data-dir "${DATA_DIR}" \
                --serial-cfg "configs/e1_serial_${cell}_a100${suffix}.json" \
                --parallel-cfg "configs/e1_parallel_${cell}_a100${suffix}.json" \
                --out-dir "${run_dir}" \
                --init-weights "${init}"
            add_audit_pair "${cell}_seed${seed}" "${run_dir}"
        done
    done
done

echo "=== Full Validation Audit and Two-Seed Grid Selection ==="
python scripts/eval_full_val.py \
    --data-dir "${DATA_DIR}" --out-json "${GRID_OUT}/full_val_summary_ext.json" \
    --batch-size 32 --prefix-tokens 262144 --checkpoints "${audit_checkpoints[@]}"
python scripts/summarize_tuning_grid.py \
    --audit-json "${GRID_OUT}/full_val_summary_ext.json" --out-csv "${GRID_OUT}/tuning_grid_ext.csv" \
    --out-aggregated-csv "${GRID_OUT}/tuning_grid_ext_aggregated.csv"

echo "=== Pack Lightweight Tuning Results ==="
tar --exclude='*.pt' -czf "${HOME}/phase2_tuning_grid_ext_results.tar.gz" \
    -C "$(dirname "${GRID_OUT}")" "$(basename "${GRID_OUT}")"
ls -lh "${HOME}/phase2_tuning_grid_ext_results.tar.gz"
date
