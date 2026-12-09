#!/bin/bash
#SBATCH --job-name=ww-e2-fusion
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
E2_OUT="${E2_OUT:-${PROJECT_DIR}/results/phase2_e2_fusion}"
# Point these at the matched 500M reruns when the preregistered rule requires them.
LONG_OUT_42="${LONG_OUT_42:-${PROJECT_DIR}/results/e1_500m_a100_seed42}"
LONG_OUT_123="${LONG_OUT_123:-${PROJECT_DIR}/results/e1_500m_a100_seed123}"
RUN_HYBRID="${RUN_HYBRID:-0}"
# Defaults = cells selected by Amendment 1 (Slurm 12). The 500M E2 already ran in Slurm 13,
# so the long part is skipped by default. Env vars still override (web submission passes none).
SKIP_LONG="${SKIP_LONG:-1}"
LR="${LR:-1.2e-3}"
WARMUP="${WARMUP:-300}"
PARALLEL_LR="${PARALLEL_LR:-2.4e-3}"
PARALLEL_WARMUP="${PARALLEL_WARMUP:-300}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Phase 2 E2 Controls and Fusion Benchmark ==="
hostname
date
nvidia-smi --query-gpu=name,memory.total --format=csv

recipe_cell() {
    python - "$1" "$2" <<'PY'
from decimal import Decimal
import sys

lr, warmup = Decimal(sys.argv[1]), int(sys.argv[2])
if not lr.is_finite() or lr <= 0 or not 0 <= warmup < 3052:
    raise SystemExit("Expected a positive LR and a warmup in [0, 3052).")
print(f"lr{lr.normalize():e}_w{warmup}")
PY
}

write_recipe_config() {
    python - "$@" <<'PY'
from decimal import Decimal
import json
from pathlib import Path
import sys

template, output = map(Path, sys.argv[1:3])
lr, warmup, seed = Decimal(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
config = json.loads(template.read_text())
config.update(run_name=output.stem, seed=seed)
config["train"].update(lr=float(lr), min_lr=float(lr / 10), warmup_steps=warmup)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(config, indent=2) + "\n")
PY
}

serial_cell=$(recipe_cell "${LR}" "${WARMUP}")
parallel_cell=$(recipe_cell "${PARALLEL_LR}" "${PARALLEL_WARMUP}")
short_final=checkpoints/step_003052.pt
long_final=checkpoints/step_015259.pt
e2_args=(--data-dir "${DATA_DIR}" --batch-size 16 --max-batches 32 --skip-heatmaps)

run_serial_controls() {
    local out_dir=$1
    shift
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${out_dir}" "$@" \
        --alphas 0 0.05 0.1 0.5 1
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${out_dir}" "$@" --resample
}

for seed in 42 123; do
    init="results/e1_a100_seed${seed}/shared_init.pt"
    serial_dir="${GRID_OUT}/${serial_cell}_serial_dense_seed${seed}"
    long_dir="${LONG_OUT_42}"
    if [[ "${seed}" == 123 ]]; then
        long_dir="${LONG_OUT_123}"
    fi

    if [[ "${serial_cell}" != lr6e-4_w300 ]]; then
        serial_dir="${E2_OUT}/${serial_cell}_serial_dense_seed${seed}"
        if [[ ! -f "${serial_dir}/run_manifest.json" ]]; then
            cfg="${E2_OUT}/configs/e1_serial_${serial_cell}_dense_seed${seed}.json"
            write_recipe_config configs/e1_serial_w300_dense_a100.json "${cfg}" "${LR}" "${WARMUP}" "${seed}"
            python scripts/run_single.py \
                --cfg "${cfg}" --data-dir "${DATA_DIR}" --out-dir "${serial_dir}" --init-weights "${init}"
        fi
    fi

    parallel_dir="${GRID_OUT}/${parallel_cell}_seed${seed}/parallel"
    if [[ "${parallel_cell}" == lr6e-4_w150 ]]; then
        parallel_dir="results/e1_a100_seed${seed}/parallel"
    elif [[ "${parallel_cell}" == lr6e-4_w300 && "${seed}" == 42 ]]; then
        parallel_dir=results/e1_w300_a100_seed42/parallel
    fi
    if [[ ! -f "${parallel_dir}/${short_final}" && "${parallel_cell}" != lr6e-4_w300 ]]; then
        # A changed Parallel recipe may have no seed-123 replication in the grid.
        parallel_dir="${E2_OUT}/${parallel_cell}_parallel_seed${seed}"
        if [[ ! -f "${parallel_dir}/${short_final}" ]]; then
            cfg="${E2_OUT}/configs/e1_parallel_${parallel_cell}_seed${seed}.json"
            write_recipe_config configs/e1_parallel_w300_a100.json "${cfg}" \
                "${PARALLEL_LR}" "${PARALLEL_WARMUP}" "${seed}"
            python scripts/run_single.py \
                --cfg "${cfg}" --data-dir "${DATA_DIR}" --out-dir "${parallel_dir}" --init-weights "${init}"
        fi
    fi

    echo "=== E2 Controls (seed ${seed}) ==="
    run_serial_controls "${E2_OUT}/100m_seed${seed}" --serial-run-dir "${serial_dir}"
    if [[ "${SKIP_LONG}" != 1 ]]; then
        run_serial_controls "${E2_OUT}/500m_seed${seed}" --checkpoints "${long_dir}/serial/${long_final}"
    fi
    python scripts/run_e2.py "${e2_args[@]}" --out-dir "${E2_OUT}/100m_seed${seed}" \
        --checkpoints "${parallel_dir}/${short_final}" --reverse-injection
    if [[ "${SKIP_LONG}" != 1 ]]; then
        python scripts/run_e2.py "${e2_args[@]}" --out-dir "${E2_OUT}/500m_seed${seed}" \
            --checkpoints "${long_dir}/parallel/${long_final}" --reverse-injection
    fi
done

echo "=== Fusion Benchmark at mb16_ga2 and Batch 1 ==="
bench_args=(--data-dir "${DATA_DIR}" --init-weights results/e1_a100_seed42/shared_init.pt --fusion-benchmark)
python scripts/run_e3.py "${bench_args[@]}" --out-dir "${E2_OUT}/fusion_eager"
python scripts/run_e3.py "${bench_args[@]}" --out-dir "${E2_OUT}/fusion_sdpa" --use-sdpa

if [[ "${RUN_HYBRID}" == 1 ]]; then
    echo "=== Matched Hybrid-L0-Serial (seed 42) ==="
    cfg="${E2_OUT}/configs/e1_hybrid_l0_${serial_cell}_seed42.json"
    write_recipe_config configs/e1_hybrid_l0_a100.json "${cfg}" "${LR}" "${WARMUP}" 42
    python scripts/run_single.py --cfg "${cfg}" --data-dir "${DATA_DIR}" \
        --out-dir "${E2_OUT}/hybrid_l0_seed42" --init-weights results/e1_a100_seed42/shared_init.pt
fi

echo "=== Pack Lightweight E2 and Fusion Results ==="
tar --exclude='*.pt' -czf "${HOME}/phase2_e2_fusion_results.tar.gz" \
    -C "$(dirname "${E2_OUT}")" "$(basename "${E2_OUT}")"
ls -lh "${HOME}/phase2_e2_fusion_results.tar.gz"
date
