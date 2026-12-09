#!/bin/bash
#SBATCH --job-name=ww-comm-a30
#SBATCH --partition=gpu-a30
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00

# Amendment 2, section 0b: 2-GPU all-reduce communication-only microbenchmark.
# The A100 `gpu` partition allows 1 GPU per job, so this runs on an A30 pair instead.
# The single-GPU forward latency used for comparison is measured on the same A30 node.
#
# No git checkout here: Slurm 14 may be running from the same working tree.
# Update the tree first: git fetch origin main && git checkout -f -B main origin/main
# (this commit only adds this file, so a running Slurm 14 is unaffected).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_100M="${DATA_100M:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
OUT=results/phase3_a30
ARCHIVE="${ARCHIVE:-${HOME}/phase3_a30_comm_results.tar.gz}"
IFS=, read -r -a visible_gpus <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
GPU0="${visible_gpus[0]}"
GPU1="${visible_gpus[1]:?Expected two visible GPUs}"

cd "${PROJECT_DIR}"
source "${VENV_DIR}/bin/activate"
mkdir -p "${OUT}"

echo "=== A30 communication benchmark ==="
hostname
date
git rev-parse --short HEAD | tee "${OUT}/git_commit.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "${OUT}/gpus.txt"
nvidia-smi topo -m | tee "${OUT}/nvidia_smi_topo.txt" || true

echo "=== Single-GPU Serial/Parallel forward latency on this A30 (eager, SDPA) ==="
bench_args=(--data-dir "${DATA_100M}" --model-cfg configs/e1_serial_a100.json
    --init-weights results/e1_a100_seed42/shared_init.pt --fusion-benchmark
    --fusion-variants serial parallel)
fusion_json=()
for attention in eager sdpa; do
    extra=()
    if [[ "${attention}" == sdpa ]]; then
        extra+=(--use-sdpa)
    fi
    CUDA_VISIBLE_DEVICES="${GPU0}" python scripts/run_e3.py "${bench_args[@]}" \
        --out-dir "${OUT}/latency_${attention}" "${extra[@]}"
    fusion_json+=("${OUT}/latency_${attention}/e3_fusion_bench.json")
done

echo "=== NCCL all-reduce, 2 x A30 (two repeats) ==="
for repeat in 1 2; do
    CUDA_VISIBLE_DEVICES="${GPU0},${GPU1}" torchrun --standalone --nproc_per_node 2 scripts/comm_bench.py \
        --out-json "${OUT}/comm_bench_repeat${repeat}.json" --fusion-json "${fusion_json[@]}"
done

tar --exclude='*.pt' -czf "${ARCHIVE}" "${OUT}"
ls -lh "${ARCHIVE}"
date
