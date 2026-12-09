#!/bin/bash
#SBATCH --job-name=ww-e1-500m-tuned
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=7:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/prepared_fineweb_500m}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Tuned E1 Long-Horizon Runs (500M tokens, seeds 42 and 123) on A100 ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

final=checkpoints/step_015259.pt
audit_checkpoints=()
archive_paths=()
for seed in 42 123; do
    init="results/e1_a100_seed${seed}/shared_init.pt"
    run_dir="results/e1_500m_tuned_seed${seed}"
    suffix=
    if [[ "${seed}" == 123 ]]; then
        suffix=_seed123
    fi
    python scripts/run_single.py \
        --cfg "configs/e1_serial_500m_lr1.2e-3_w300_a100${suffix}.json" \
        --data-dir "${DATA_DIR}" --out-dir "${run_dir}/serial" --init-weights "${init}"
    python scripts/run_single.py \
        --cfg "configs/e1_parallel_500m_lr2.4e-3_w300_a100${suffix}.json" \
        --data-dir "${DATA_DIR}" --out-dir "${run_dir}/parallel" --init-weights "${init}"
    audit_checkpoints+=("500m_tuned_s${seed}_serial=${run_dir}/serial/${final}"
                        "500m_tuned_s${seed}_parallel=${run_dir}/parallel/${final}")
    archive_paths+=("${run_dir}")
done

echo "=== Full Validation Audit on the Four Tuned Final Checkpoints ==="
audit_json=results/e1_500m_tuned_full_val.json
python scripts/eval_full_val.py \
    --data-dir "${DATA_DIR}" --out-json "${audit_json}" \
    --batch-size 32 --prefix-tokens 262144 --checkpoints "${audit_checkpoints[@]}"
archive_paths+=("${audit_json}")

echo "=== E2 Controls on Tuned 500M Final Checkpoints ==="
# The 500M data extension copies the original validation split byte for byte.
e2_args=(--data-dir "${DATA_DIR}" --batch-size 16 --max-batches 32 --skip-heatmaps)
for seed in 42 123; do
    run_dir="results/e1_500m_tuned_seed${seed}"
    e2_out="results/phase2_e2_fusion/500m_tuned_seed${seed}"
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${e2_out}" \
        --checkpoints "${run_dir}/serial/${final}" --alphas 0 0.05 0.1 0.5 1
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${e2_out}" \
        --checkpoints "${run_dir}/serial/${final}" --resample
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${e2_out}" \
        --checkpoints "${run_dir}/parallel/${final}" --reverse-injection
    archive_paths+=("${e2_out}")
done

echo "=== Pack Lightweight Tuned 500M Results ==="
archive="${HOME}/phase2_500m_tuned_results.tar.gz"
tar --exclude='*.pt' -czf "${archive}" "${archive_paths[@]}"
ls -lh "${archive}"
date
