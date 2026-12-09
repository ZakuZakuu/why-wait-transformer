#!/bin/bash
#SBATCH --job-name=ww-phase3-final
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
DATA_100M="${DATA_100M:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
DATA_500M="${DATA_500M:-${PROJECT_DIR}/data/prepared_fineweb_500m}"
E1_INIT_ROOT="${E1_INIT_ROOT:-results}"
OUT=results/phase3
ARCHIVE="${ARCHIVE:-${HOME}/phase3_final_results.tar.gz}"
IFS=, read -r GPU0 GPU1 <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

mkdir -p "${OUT}/logs" "${OUT}/configs"
serial_cfg=configs/e1_serial_a100.json
parallel_cfg=configs/e1_parallel_a100.json
parallel_long_cfg=configs/e1_parallel_500m_a100.json
short_tokens=100000000
long_tokens=500000000
short_final=checkpoints/step_003052.pt
long_final=checkpoints/step_015259.pt
warmup=300
serial_lr=1.2e-3
parallel_lr=2.4e-3

phase() {
    printf '\n=== %s ===\n' "$1"
    date
}

phase 'Phase 0: fusion and communication benchmarks'
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv || true
bench_failed=0
bench_args=(--data-dir "${DATA_100M}" --model-cfg "${serial_cfg}"
    --init-weights "${E1_INIT_ROOT}/e1_a100_seed42/shared_init.pt" --fusion-benchmark
    --fusion-variants serial parallel parallel_fused_in parallel_fused_inout
    serial_fused parallel_grouped hybrid017 hybrid017_fused)
fusion_json=()
for attention in eager sdpa; do
    extra=()
    if [[ "${attention}" == sdpa ]]; then
        extra+=(--use-sdpa)
    fi
    bench_out="${OUT}/fusion_v2_${attention}"
    if CUDA_VISIBLE_DEVICES="${GPU0}" python scripts/run_e3.py "${bench_args[@]}" \
        --out-dir "${bench_out}" "${extra[@]}"; then
        fusion_json+=("${bench_out}/e3_fusion_bench.json")
    else
        echo "Fusion benchmark failed (${attention})." >&2
        bench_failed=1
    fi
done
comm_args=()
if ((${#fusion_json[@]})); then
    comm_args=(--fusion-json "${fusion_json[@]}")
fi
CUDA_VISIBLE_DEVICES="${GPU0},${GPU1}" torchrun --standalone --nproc_per_node 2 scripts/comm_bench.py \
    --out-json "${OUT}/comm_bench.json" "${comm_args[@]}" || bench_failed=1

record_run() {
    local state=$1 label=$2
    printf '%s\t%s\n' "${state}" "${label#"${OUT}/"}" | tee -a "${status_file}"
    if [[ "${state}" == failed ]]; then
        stream_failed=1
    fi
}

run_cell() {
    local run_dir=$1 init=$2 base=$3 lr=$4 seed=$5 tokens=$6
    shift 6
    local label=${run_dir#"${OUT}/"}
    local cfg="${OUT}/configs/${label//\//_}.json"
    local data_dir=${DATA_100M} incomplete_metrics
    if [[ -f "${run_dir}/run_manifest.json" ]]; then
        record_run skipped "${run_dir}"
        return
    fi
    if [[ -z "${init}" ]]; then
        echo "Shared initialization unavailable for ${label}." >&2
        record_run failed "${run_dir}"
        return
    fi
    if [[ "${tokens}" == "${long_tokens}" ]]; then
        data_dir=${DATA_500M}
    fi
    if [[ -f "${run_dir}/metrics.jsonl" ]]; then
        # Keep partial-attempt metrics separate from the fresh run's metrics.
        if ! incomplete_metrics=$(mktemp "${OUT}/logs/${label//\//_}.incomplete.XXXXXX.jsonl") || \
            ! mv "${run_dir}/metrics.jsonl" "${incomplete_metrics}"; then
            record_run failed "${run_dir}"
            return
        fi
    fi
    if python scripts/make_config.py --base "${base}" --out "${cfg}" --run-name "${label//\//_}" \
        --lr "${lr}" --warmup "${warmup}" --seed "${seed}" --target-tokens "${tokens}" \
        --final-only-checkpoint "$@" && \
        python scripts/run_single.py --cfg "${cfg}" --data-dir "${data_dir}" \
            --out-dir "${run_dir}" --init-weights "${init}" && [[ -f "${run_dir}/run_manifest.json" ]]; then
        record_run ok "${run_dir}"
    else
        record_run failed "${run_dir}"
    fi
}

prepare_init() {
    local label=$1 seed=$2
    shift 2
    local cfg="${OUT}/configs/${label}_init.json"
    python scripts/make_config.py --base "${serial_cfg}" --out "${cfg}" --seed "${seed}" "$@" >&2 &&
        python scripts/make_shared_init.py --cfg "${cfg}" --seed "${seed}" \
            --out "${OUT}/inits/${label}/shared_init.pt" >&2 &&
        printf '%s\n' "${OUT}/inits/${label}/shared_init.pt"
}

e1_init() {
    printf '%s/e1_a100_seed%s/shared_init.pt\n' "${E1_INIT_ROOT}" "$1"
}

run_width_cell() {
    local width=$1 arm=$2 lr=$3 seed=$4 init=$5
    local base=${serial_cfg}
    if [[ "${arm}" == parallel ]]; then
        base=${parallel_cfg}
    fi
    run_cell "${OUT}/width_d${width}/lr${lr}_seed${seed}/${arm}" "${init}" "${base}" \
        "${lr}" "${seed}" "${short_tokens}" \
        --d-model "${width}" --n-heads "$((width / 64))" --d-ff "$((width * 11 / 4))"
}

select_width() {
    local width=$1 arm=$2 init=$3
    shift 3
    local grid=("$@") manifests=()
    local lr selection best edge extension
    for lr in "${grid[@]}"; do
        manifests+=("${OUT}/width_d${width}/lr${lr}_seed42/${arm}/run_manifest.json")
    done
    if ! selection=$(python scripts/select_cell.py --lrs "${grid[@]}" --seeds 42 --manifests "${manifests[@]}"); then
        return 1
    fi
    read -r best edge extension <<< "${selection}"
    if [[ "${edge}" == low || "${edge}" == high ]]; then
        run_width_cell "${width}" "${arm}" "${extension}" 42 "${init}"
        grid+=("${extension}")
        manifests+=("${OUT}/width_d${width}/lr${extension}_seed42/${arm}/run_manifest.json")
        if selection=$(python scripts/select_cell.py --lrs "${grid[@]}" --seeds 42 --manifests "${manifests[@]}"); then
            read -r best edge extension <<< "${selection}"
        else
            echo "Extension lr for d${width} ${arm} unavailable; keeping in-grid best ${best}." >&2
        fi
    fi
    width_winners[${width}_${arm}]=${best}
}

width_stream() {
    local status_file="${OUT}/logs/stream0_status.tsv" stream_failed=0
    local width lr arm init
    local -a grid
    local -A width_winners=()
    for width in 256 768; do
        if [[ "${width}" == 256 ]]; then
            grid=(1.2e-3 2.4e-3 4.8e-3)
        else
            grid=(6e-4 1.2e-3 2.4e-3)
        fi
        init=$(prepare_init "width_d${width}_seed42" 42 --d-model "${width}" \
            --n-heads "$((width / 64))" --d-ff "$((width * 11 / 4))") || init=
        for lr in "${grid[@]}"; do
            for arm in serial parallel; do
                run_width_cell "${width}" "${arm}" "${lr}" 42 "${init}"
            done
        done
        for arm in serial parallel; do
            if ! select_width "${width}" "${arm}" "${init}" "${grid[@]}"; then
                echo "Width d${width} ${arm} selection failed. Skipping seed 123 for this arm." >&2
                record_run skipped "width_d${width}/${arm}_seed123 (selection failed)"
                stream_failed=1
            fi
        done
    done
    for width in 256 768; do
        if [[ -z "${width_winners[${width}_serial]:-}${width_winners[${width}_parallel]:-}" ]]; then
            continue
        fi
        init=$(prepare_init "width_d${width}_seed123" 123 --d-model "${width}" \
            --n-heads "$((width / 64))" --d-ff "$((width * 11 / 4))") || init=
        for arm in serial parallel; do
            lr=${width_winners[${width}_${arm}]:-}
            if [[ -n "${lr}" ]]; then
                run_width_cell "${width}" "${arm}" "${lr}" 123 "${init}"
            fi
        done
    done

    # Seed 7 runs here (not in stream 1) to balance the two streams' wall time.
    init=$(prepare_init seed7 7) || init=
    run_cell "${OUT}/seed7/serial" "${init}" "${serial_cfg}" "${serial_lr}" 7 "${short_tokens}"
    run_cell "${OUT}/seed7/parallel" "${init}" "${parallel_cfg}" "${parallel_lr}" 7 "${short_tokens}"
    return "${stream_failed}"
}

main_stream() {
    local status_file="${OUT}/logs/stream1_status.tsv" stream_failed=0
    local seed lr init out selection best edge extension
    local hybrid_grid=(1.2e-3 2.4e-3) hybrid_seeds=(42 123) manifests=()
    for seed in 42 123; do
        run_cell "${OUT}/e1_500m_parallel_lr${serial_lr}_seed${seed}" "$(e1_init "${seed}")" \
            "${parallel_long_cfg}" "${serial_lr}" "${seed}" "${long_tokens}"
    done

    for lr in "${hybrid_grid[@]}"; do
        for seed in "${hybrid_seeds[@]}"; do
            out="${OUT}/hybrid017/lr${lr}_seed${seed}"
            run_cell "${out}" "$(e1_init "${seed}")" "${parallel_cfg}" "${lr}" "${seed}" \
                "${short_tokens}" --serial-layers 0 1 7
            manifests+=("${out}/run_manifest.json")
        done
    done
    if selection=$(python scripts/select_cell.py --lrs "${hybrid_grid[@]}" --seeds "${hybrid_seeds[@]}" \
        --manifests "${manifests[@]}"); then
        read -r best edge extension <<< "${selection}"
        for seed in "${hybrid_seeds[@]}"; do
            run_cell "${OUT}/hybrid017_500m_lr${best}_seed${seed}" "$(e1_init "${seed}")" \
                "${parallel_long_cfg}" "${best}" "${seed}" "${long_tokens}" --serial-layers 0 1 7
        done
    else
        echo 'Hybrid selection failed. Skipping the two dependent 500M runs.' >&2
        stream_failed=1
        for seed in "${hybrid_seeds[@]}"; do
            record_run skipped "hybrid017_500m_seed${seed} (selection failed)"
        done
    fi

    for seed in 42 123; do
        init=$(prepare_init "resinit_seed${seed}" "${seed}" --init-scheme residual_scaled) || init=
        run_cell "${OUT}/resinit_seed${seed}/serial" "${init}" "${serial_cfg}" \
            "${serial_lr}" "${seed}" "${short_tokens}" --init-scheme residual_scaled
        run_cell "${OUT}/resinit_seed${seed}/parallel" "${init}" "${parallel_cfg}" \
            "${parallel_lr}" "${seed}" "${short_tokens}" --init-scheme residual_scaled
    done
    return "${stream_failed}"
}

phase 'Phase 1: two training streams'
: > "${OUT}/logs/stream0_status.tsv"
: > "${OUT}/logs/stream1_status.tsv"
CUDA_VISIBLE_DEVICES="${GPU0}" width_stream > "${OUT}/logs/stream0.log" 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES="${GPU1}" main_stream > "${OUT}/logs/stream1.log" 2>&1 &
pid1=$!
rc0=0 rc1=0
wait "${pid0}" || rc0=$?
wait "${pid1}" || rc1=$?

phase 'Phase 2: full validation and archive'
{
    printf 'stream0 exit=%s\nstream1 exit=%s\n' "${rc0}" "${rc1}"
    cat "${OUT}/logs/stream0_status.tsv" "${OUT}/logs/stream1_status.tsv"
} | tee "${OUT}/run_status.txt"

audit_failed=0
audit() {
    local gpu=$1 group=$2 data_dir=$3 default_final=$4
    shift 4
    local run_dir final label
    local checkpoints=()
    for run_dir in "$@"; do
        if [[ ! -f "${run_dir}/run_manifest.json" ]]; then
            continue
        fi
        final=${default_final}
        if [[ "${group}" == hybrid && "${run_dir}" == "${OUT}/hybrid017_500m_"* ]]; then
            final=${long_final}
        fi
        if [[ ! -f "${run_dir}/${final}" ]]; then
            echo "Missing final checkpoint for ${run_dir}." >&2
            audit_failed=1
            continue
        fi
        label=${run_dir#"${OUT}/"}
        checkpoints+=("${label//\//_}=${run_dir}/${final}")
    done
    if ((${#checkpoints[@]})); then
        CUDA_VISIBLE_DEVICES="${gpu}" python scripts/eval_full_val.py --data-dir "${data_dir}" \
            --out-json "${OUT}/full_val_${group}.json" --batch-size 32 --prefix-tokens 262144 \
            --checkpoints "${checkpoints[@]}" || audit_failed=1
    fi
}

# Two audit chains run concurrently, one per GPU; each subshell reports failure via its exit code.
(
    audit "${GPU0}" width "${DATA_100M}" "${short_final}" "${OUT}"/width_d*/lr*_seed*/*
    audit "${GPU0}" seed7 "${DATA_100M}" "${short_final}" "${OUT}"/seed7/{serial,parallel}
    exit "${audit_failed}"
) &
audit_pid0=$!
(
    audit "${GPU1}" 500m "${DATA_500M}" "${long_final}" "${OUT}"/e1_500m_parallel_lr*_seed*
    # The 500M dataset extension copies the original val.bin byte for byte.
    audit "${GPU1}" hybrid "${DATA_100M}" "${short_final}" "${OUT}"/hybrid017/lr*_seed* "${OUT}"/hybrid017_500m_lr*_seed*
    audit "${GPU1}" resinit "${DATA_100M}" "${short_final}" "${OUT}"/resinit_seed*/{serial,parallel}
    exit "${audit_failed}"
) &
audit_pid1=$!
wait "${audit_pid0}" || audit_failed=1
wait "${audit_pid1}" || audit_failed=1

tar --exclude='*.pt' -czf "${ARCHIVE}" "${OUT}"
ls -lh "${ARCHIVE}"
phase 'Final batch finished'
if ((bench_failed || rc0 || rc1 || audit_failed)); then
    exit 1
fi
