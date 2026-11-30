#!/bin/bash
#SBATCH --job-name=ww-ext-data500m
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:45:00

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
BASE_DATA="${BASE_DATA:-${PROJECT_DIR}/data/prepared_fineweb_100m}"
OUT_DATA="${OUT_DATA:-${PROJECT_DIR}/data/prepared_fineweb_500m}"

cd "${PROJECT_DIR}"
git fetch origin main
git checkout -f -B main origin/main
source "${VENV_DIR}/bin/activate"

echo "=== Extend FineWeb-Edu Train Stream to >=520M Tokens (Zero Leakage) ==="
hostname
date

python scripts/extend_train_data.py \
    --base-dir "${BASE_DATA}" \
    --out-dir "${OUT_DATA}" \
    --target-train-tokens 520000000

echo "=== Extended 500M Data Manifest ==="
cat "${OUT_DATA}/data_manifest.json"
date
