#!/usr/bin/env bash
# scripts/setup_runtime.sh
#
# Sets up the Python environment for KV latent cache testing.
# Installs PyTorch (CUDA-aware) + project dependencies only.
#
# Usage (run once from anywhere):
#   bash scripts/setup_runtime.sh
#
# Environment overrides:
#   VENV          — path to venv        (default: <repo_root>/.venv)
#   CUDA_VERSION  — override CUDA ver   (e.g. "12.8")
#   TORCH_VERSION — PyTorch version     (default: "2.7.0")

set -euo pipefail

# ── Resolve project root ─────────────────────────────────────────────────────
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-${ROOT}/.venv}"
REQ="${ROOT}/requirements.txt"

echo "======================================"
echo " KV latent cache / vLLM environment setup"
echo " Root : $ROOT"
echo " Venv : $VENV"
echo "======================================"

# ── [1/6] NVIDIA environment check ───────────────────────────────────────────
echo ""
echo "[1/6] Checking NVIDIA environment..."

if ! nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi failed — driver not installed or unresponsive."
    exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Detect CUDA toolkit version (needed to pick the right PyTorch wheel)
if [[ -n "${CUDA_VERSION:-}" ]]; then
    CUDA_VER="$CUDA_VERSION"
elif command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' | head -1)
else
    echo "WARNING: nvcc not found; defaulting to CUDA 12.8"
    CUDA_VER="12.8"
fi
echo "Detected CUDA version: $CUDA_VER"

# Map CUDA version → PyTorch wheel index
TORCH_VERSION="${TORCH_VERSION:-2.7.0}"
case "$CUDA_VER" in
    12.8|12.9|13.*) TORCH_IDX="https://download.pytorch.org/whl/cu128" ;;
    12.6|12.7)      TORCH_IDX="https://download.pytorch.org/whl/cu126" ;;
    12.4|12.5)      TORCH_IDX="https://download.pytorch.org/whl/cu124" ;;
    *)
        echo "WARNING: unknown CUDA version '$CUDA_VER'; defaulting to cu128"
        TORCH_IDX="https://download.pytorch.org/whl/cu128" ;;
esac
echo "PyTorch wheel index : $TORCH_IDX"
echo "✔ GPU environment OK"

# ── [2/6] System dependencies ─────────────────────────────────────────────────
echo ""
echo "[2/6] Installing system dependencies..."

SUDO=""
if [[ "$EUID" -ne 0 ]]; then
    SUDO="sudo"
fi

# Detect active Python minor version for the matching -dev package
PY_MINOR=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")

$SUDO apt-get update -qq && $SUDO apt-get install -y \
    git \
    git-lfs \
    cmake \
    build-essential \
    ninja-build \
    python3 \
    python3-dev \
    "python${PY_MINOR}-dev"

git lfs install --skip-repo
echo "✔ System dependencies installed"

# ── [3/6] Validate requirements file ─────────────────────────────────────────
echo ""
echo "[3/6] Checking requirements file..."
if [[ ! -f "$REQ" ]]; then
    echo "ERROR: requirements.txt not found at $REQ"
    exit 1
fi
echo "✔ Found $REQ"

# ── [4/6] Create / reuse virtual environment ──────────────────────────────────
echo ""
echo "[4/6] Virtual environment..."
if [[ -d "$VENV" ]]; then
    echo "Reusing existing venv at $VENV"
else
    python3 -m venv "$VENV"
    echo "Created venv at $VENV"
fi

# shellcheck source=/dev/null
source "$VENV/bin/activate"
echo "Active Python: $(which python) — $(python --version)"
pip install --quiet --upgrade pip

# ── [5/6] PyTorch ─────────────────────────────────────────────────────────────
echo ""
echo "[5/6] Installing PyTorch ${TORCH_VERSION} for CUDA ${CUDA_VER}..."
pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_IDX"
echo "✔ PyTorch installed"

# ── [6/7] Project requirements ────────────────────────────────────────────────
echo ""
echo "[6/7] Installing project requirements..."
pip install -r "$REQ"
echo "✔ Project requirements installed"

# ── [7/7] vLLM + remove flashinfer ────────────────────────────────────────────
#
# vLLM is installed separately (not in requirements.txt) because it pulls in a
# large set of pinned transitive deps that conflict with the research env.
#
# flashinfer is removed after install because:
#   • It ships incompatible bundled CUDA headers that clash with the system nvcc.
#   • vLLM with TRITON_MLA backend does not need flashinfer at runtime.
echo ""
echo "[7/7] Installing vLLM and removing flashinfer..."
VLLM_VERSION="${VLLM_VERSION:-0.22.1}"
pip install "vllm==${VLLM_VERSION}"

# vLLM may pull in a newer transformers that breaks local-path loading
# (HFValidationError: "Repo id must be in the form 'repo_name/namespace'").
# Pin to <5.0 which handles local absolute paths correctly.
pip install "transformers<5.0"

# Remove flashinfer — installed as a vLLM dep but JIT-fails on most clusters
# because its bundled CUDA headers conflict with the system nvcc.
# TRITON_MLA does not need flashinfer at runtime.
# flashinfer is NOT registered with pip (installed via wheel), so we rm directly.
FLASHINFER_DIR="$(python -c "import site; print(site.getsitepackages()[0])")/flashinfer"
if [[ -d "$FLASHINFER_DIR" ]]; then
    rm -rf "$FLASHINFER_DIR"
    echo "  Removed flashinfer from site-packages"
else
    echo "  flashinfer not present — nothing to remove"
fi

# Verify vllm is callable from the venv
if ! "$VENV/bin/python" -c "import vllm" 2>/dev/null; then
    echo "ERROR: vllm import failed after install — check logs above"
    exit 1
fi
echo "✔ vLLM $(pip show vllm | grep ^Version | awk '{print $2}') installed"

ACTIVATE="$VENV/bin/activate"

add_env_var() {
    local var="$1"
    if ! grep -q "export ${var}" "$ACTIVATE"; then
        echo "export ${var}" >> "$ACTIVATE"
        echo "  Added: $var"
    else
        echo "  Already set: $var"
    fi
}

# Fast HuggingFace downloads (requires hf_transfer, listed in requirements.txt)
add_env_var "HF_HUB_ENABLE_HF_TRANSFER=1"

echo "✔ Environment variables set"

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "======================================"
echo " Setup complete ✅"
echo ""
echo " Activate the environment:"
echo "   source $VENV/bin/activate"
echo ""
echo " Next steps:"
echo "   bash scripts/download_model.sh     # download model weights"
echo "   bash scripts/deploy_vllm_test.sh baseline   # start vLLM server"
echo "   python tests/verify_kv_relation.py --model-path models/Kimi-K2.6-NVFP4 --skip-test1 --mode baseline --url http://localhost:8000"
echo "======================================"
