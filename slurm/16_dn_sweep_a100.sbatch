#!/bin/bash
#SBATCH --job-name=ww-dn-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=23:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_100M="${DATA_100M:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
DATA_500M="${DATA_500M:-${PROJECT_DIR}/data/prepared_fineweb_500m}"
E1_INIT_ROOT="${E1_INIT_ROOT:-results}"
OUT=results/phase4
ARCHIVE="${ARCHIVE:-${HOME}/phase4_dn_results.tar.gz}"
GPU0="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

mkdir -p "${OUT}/logs" "${OUT}/configs"
status_file="${OUT}/run_status.txt"
selections_file="${OUT}/selections.tsv"
: > "${status_file}"
printf 'cell\tarm\tlr\n' > "${selections_file}"
training_failed=0
audit_failed=0

cells=(256:25 256:50 256:200 256:500 512:50 512:200 768:300)
declare -A base_lrs=(
    [256_serial]=4.8e-3 [256_parallel]=4.8e-3
    [512_serial]=1.2e-3 [512_parallel]=2.4e-3
    [768_serial]=1.2e-3 [768_parallel]=1.2e-3
)
# A100 training seconds per 100M tokens.
declare -A seconds_per_100m=([256]=360 [512]=702 [768]=1056)
declare -A shared_inits=()

phase() {
    printf '\n=== %s ===\n' "$1"
    date
}

final_step() {
    printf '%d\n' "$(( ($1 + 32767) / 32768 ))"
}

record_run() {
    local state=$1 label=$2
    printf '%s\t%s\n' "${state}" "${label#"${OUT}/"}" | tee -a "${status_file}"
    if [[ "${state}" == failed ]]; then
        training_failed=1
    fi
}

run_cell() {
    local run_dir=$1 init=$2 base=$3 lr=$4 seed=$5 data_dir=$6
    shift 6
    local label=${run_dir#"${OUT}/"}
    local cfg="${OUT}/configs/${label//\//_}.json" incomplete_metrics
    if [[ -f "${run_dir}/run_manifest.json" ]]; then
        record_run skipped "${run_dir}"
        return
    fi
    if [[ -z "${init}" ]]; then
        echo "Shared initialization unavailable for ${label}." >&2
        record_run failed "${run_dir}"
        return
    fi
    if [[ -f "${run_dir}/metrics.jsonl" ]]; then
        if ! incomplete_metrics=$(mktemp "${OUT}/logs/${label//\//_}.incomplete.XXXXXX.jsonl") || \
            ! mv "${run_dir}/metrics.jsonl" "${incomplete_metrics}"; then
            record_run failed "${run_dir}"
            return
        fi
    fi
    if python scripts/make_config.py --base "${base}" --out "${cfg}" --run-name "${label//\//_}" \
        --lr "${lr}" --seed "${seed}" --final-only-checkpoint "$@" && \
        python scripts/run_single.py --cfg "${cfg}" --data-dir "${data_dir}" \
            --out-dir "${run_dir}" --init-weights "${init}" && [[ -f "${run_dir}/run_manifest.json" ]]; then
        record_run ok "${run_dir}"
    else
        record_run failed "${run_dir}"
    fi
}

prepare_init() {
    local width=$1 seed=$2
    shift 2
    local key=${width}_${seed} label=width_d${width}_seed${seed}
    local cfg="${OUT}/configs/${label}_init.json"
    local init="results/phase3/inits/${label}/shared_init.pt"
    if [[ -n "${shared_inits[${key}]:-}" ]]; then
        return
    fi
    if ((width == 512)); then
        shared_inits[${key}]="${E1_INIT_ROOT}/e1_a100_seed${seed}/shared_init.pt"
    elif python scripts/make_config.py --base configs/e1_serial_a100.json --out "${cfg}" --seed "${seed}" "$@" && \
        python scripts/make_shared_init.py --cfg "${cfg}" --seed "${seed}" --out "${init}"; then
        shared_inits[${key}]=${init}
    fi
}

run_sweep_cell() {
    local width=$1 budget=$2
    local cell=d${width}_${budget}m tokens=$((budget * 1000000))
    local cell_dir="${OUT}/${cell}" data_dir=${DATA_100M}
    local steps warmup factor=2 arm base_cfg base_lr shifted_lr lr selection best extension
    local -a model_args=(--d-model "${width}" --n-heads "$((width / 64))" --d-ff "$((width * 11 / 4))")
    local -a config_args grid manifests

    steps=$(final_step "${tokens}")
    # None of the preregistered step counts rounds from an exact half.
    warmup=$(( (steps + 5) / 10 ))
    if ((warmup > 300)); then
        warmup=300
    fi
    if ((budget > 100)); then
        data_dir=${DATA_500M}
        factor=0.5
    fi
    config_args=(--warmup "${warmup}" --target-tokens "${tokens}" "${model_args[@]}")

    prepare_init "${width}" 42 "${model_args[@]}"
    for arm in serial parallel; do
        base_cfg="configs/e1_${arm}_a100.json"
        base_lr=${base_lrs[${width}_${arm}]}
        shifted_lr=$(python -c '
import sys
from decimal import Decimal

lr, factor = map(Decimal, sys.argv[1:])
print(f"{(lr * factor).normalize():e}")
' "${base_lr}" "${factor}")
        grid=("${base_lr}" "${shifted_lr}")
        manifests=()
        for lr in "${grid[@]}"; do
            run_cell "${cell_dir}/lr${lr}_seed42/${arm}" "${shared_inits[${width}_42]:-}" \
                "${base_cfg}" "${lr}" 42 "${data_dir}" "${config_args[@]}"
            manifests+=("${cell_dir}/lr${lr}_seed42/${arm}/run_manifest.json")
        done

        if ! selection=$(python scripts/select_cell.py --lrs "${grid[@]}" --seeds 42 --manifests "${manifests[@]}"); then
            echo "${cell} ${arm} selection failed. Skipping seed 123 for this arm." >&2
            record_run skipped "${cell}/${arm}_seed123 (selection failed)"
            training_failed=1
            continue
        fi
        read -r best _ extension <<< "${selection}"
        # On the two-point grid, the shifted winner's outward LR follows the preregistered direction.
        if [[ "${best}" == "${shifted_lr}" ]]; then
            run_cell "${cell_dir}/lr${extension}_seed42/${arm}" "${shared_inits[${width}_42]:-}" \
                "${base_cfg}" "${extension}" 42 "${data_dir}" "${config_args[@]}"
            grid+=("${extension}")
            manifests+=("${cell_dir}/lr${extension}_seed42/${arm}/run_manifest.json")
            if selection=$(python scripts/select_cell.py --lrs "${grid[@]}" --seeds 42 --manifests "${manifests[@]}"); then
                read -r best _ <<< "${selection}"
            else
                echo "${cell} ${arm} extension selection failed. Keeping ${best}." >&2
            fi
        fi
        printf '%s\t%s\t%s\n' "${cell}" "${arm}" "${best}" | tee -a "${selections_file}"
        prepare_init "${width}" 123 "${model_args[@]}"
        run_cell "${cell_dir}/lr${best}_seed123/${arm}" "${shared_inits[${width}_123]:-}" \
            "${base_cfg}" "${best}" 123 "${data_dir}" "${config_args[@]}"
    done
}

audit() {
    local group=$1 audit_width=$2 data_dir=$3
    shift 3
    local budget run_dir final label
    local checkpoints=()
    for budget in "$@"; do
        printf -v final 'checkpoints/step_%06d.pt' "$(final_step "$((budget * 1000000))")"
        for run_dir in "${OUT}/d${audit_width}_${budget}m"/lr*_seed*/{serial,parallel}; do
            if [[ ! -f "${run_dir}/run_manifest.json" ]]; then
                continue
            fi
            if [[ ! -f "${run_dir}/${final}" ]]; then
                echo "Missing final checkpoint for ${run_dir}." >&2
                audit_failed=1
                continue
            fi
            label=${run_dir#"${OUT}/"}
            checkpoints+=("${label//\//_}=${run_dir}/${final}")
        done
    done
    if ((${#checkpoints[@]})); then
        CUDA_VISIBLE_DEVICES="${GPU0}" python scripts/eval_full_val.py --data-dir "${data_dir}" \
            --out-json "${OUT}/full_val_${group}.json" --batch-size 32 --prefix-tokens 262144 \
            --checkpoints "${checkpoints[@]}" || audit_failed=1
    fi
}

hostname
nvidia-smi --query-gpu=name,memory.total --format=csv || true
remaining_seconds=0
for cell in "${cells[@]}"; do
    IFS=: read -r width budget <<< "${cell}"
    remaining_seconds=$((remaining_seconds + budget * seconds_per_100m[${width}] / 100))
done
for cell in "${cells[@]}"; do
    IFS=: read -r width budget <<< "${cell}"
    phase "d${width} / ${budget}M tokens"
    printf 'Estimated remaining training time: %d-%d min (3-4 runs per arm, before manifest skips)\n' \
        "$(( (remaining_seconds * 6 + 59) / 60 ))" "$(( (remaining_seconds * 8 + 59) / 60 ))"
    CUDA_VISIBLE_DEVICES="${GPU0}" run_sweep_cell "${width}" "${budget}"
    remaining_seconds=$((remaining_seconds - budget * seconds_per_100m[${width}] / 100))
done

phase 'Full validation and archive'
# Include completed runs from prior submissions so a resume rebuilds the full audit.
audit d256_short 256 "${DATA_100M}" 25 50
audit d256_long 256 "${DATA_500M}" 200 500
audit d512_short 512 "${DATA_100M}" 50
audit d512_long 512 "${DATA_500M}" 200
audit d768 768 "${DATA_500M}" 300

tar --exclude='*.pt' -czf "${ARCHIVE}" "${OUT}"
ls -lh "${ARCHIVE}"
phase 'D/N sweep finished'
if ((training_failed || audit_failed)); then
    exit 1
fi
