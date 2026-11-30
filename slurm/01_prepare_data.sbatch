#!/bin/bash
#SBATCH --job-name=ww-prep-data
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:30:00

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

REPO_URL="${REPO_URL:-https://gitee.com/ZakuZakuu/why-wait-transformer.git}"
PROJECT_DIR="${PROJECT_DIR:-${HOME}/why-wait-transformer}"
DATA_OUT="${DATA_OUT:-${PROJECT_DIR}/data/prepared_fineweb_100m}"

echo "=== Host & Environment ==="
hostname
date
which python3 git uv conda || true

# Clone or update the repository inside the persistent home directory (never inside web-jobs)
if [ ! -d "${PROJECT_DIR}/.git" ]; then
    git clone "${REPO_URL}" "${PROJECT_DIR}"
else
    git -C "${PROJECT_DIR}" pull --ff-only
fi
cd "${PROJECT_DIR}"

# Reuse an existing venv if VENV_DIR is provided; otherwise create a dedicated .venv
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" -e ".[dev,data]"
    else
        python3 -m venv "${VENV_DIR}"
        "${VENV_DIR}/bin/pip" install --upgrade pip
        "${VENV_DIR}/bin/pip" install -e ".[dev,data]"
    fi
else
    "${VENV_DIR}/bin/pip" install -q -e ".[dev,data]"
fi

source "${VENV_DIR}/bin/activate"
echo "Python: $(which python) ($(python --version))"

echo "=== Quick Unit Test Check ==="
pytest -v

echo "=== Prepare FineWeb-Edu (~100M+ train tokens, 8192 self-implemented BPE) ==="
# ~500M chars yields ~115M-125M tokens (~4 chars/token), safely covering E1's 100M train budget + 2% val.
python scripts/prepare_data.py \
    --dataset HuggingFaceFW/fineweb-edu \
    --subset sample-10BT \
    --split train \
    --max-chars 500000000 \
    --val-ratio 0.02 \
    --seed 42 \
    --vocab-size 8192 \
    --bpe-max-chars 2000000 \
    --out-dir "${DATA_OUT}"

echo "=== Data Manifest ==="
cat "${DATA_OUT}/data_manifest.json"
date
