#!/usr/bin/env bash
# scripts/deploy_vllm_test.sh
#
# Start a vLLM test server for KV latent cache verification.
#
# Stripped of production flags that interfere with numerical comparison:
#   • No prefix caching (would return cached results, not fresh logits)
#   • No fp8 KV cache (adds rounding noise to the comparison)
#   • No async scheduling (non-deterministic ordering)
#   • No chunked prefill (simpler, single-pass behaviour)
#   • No tool / reasoning parsers (not needed for text verification)
#
# Two modes — each occupies all 8 GPUs, so run one at a time:
#
#   baseline   TRITON_MLA    latent (c_kv, k_pe) cache   port 8000
#   mla        TRITON_MLA    latent (c_kv, k_pe) cache   port 8001
#
# Usage:
#   bash scripts/deploy_vllm_test.sh baseline   # start baseline server (background)
#   bash scripts/deploy_vllm_test.sh mla        # start MLA server (background)
#   bash scripts/deploy_vllm_test.sh stop       # kill both test servers
#
# Sequential workflow (1 node / 8 GPUs):
#   bash scripts/deploy_vllm_test.sh baseline
#   python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4 \
#       --mode baseline --url http://localhost:8000 \
#       --save-results results/baseline.json
#   bash scripts/deploy_vllm_test.sh stop
#
#   bash scripts/deploy_vllm_test.sh mla
#   python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4 \
#       --mode mla --url http://localhost:8001 \
#       --load-baseline results/baseline.json
#   bash scripts/deploy_vllm_test.sh stop
#
# Parallel workflow (16 GPUs / 2 nodes):
#   bash scripts/deploy_vllm_test.sh baseline   # node 1
#   bash scripts/deploy_vllm_test.sh mla        # node 2
#   python tests/verify_kv_relation.py --model-path ./models/Kimi-K2.6-NVFP4
#
# Hardware notes:
#   • sm120 (RTX PRO 6000 Blackwell): TRITON_MLA needs the shared-memory patch
#     applied automatically below. FLASH_ATTN may not be available; try XFORMERS.
#   • sm100 (B200): Both backends work natively; patch is not applied.
#   • Adjust GPU_UTIL if the model doesn't fit at 0.88 (try 0.85).

set -euo pipefail

# ── Resolve repo root from script location ────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="${1:-}"

# ── Auto-detect VENV_DIR ──────────────────────────────────────────────────────
# Priority: env var > <repo>/.venv > ~/kimi-venv
if [[ -z "${VENV_DIR:-}" ]]; then
    if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
        VENV_DIR="${REPO_ROOT}/.venv"
    else
        VENV_DIR="${HOME}/kimi-venv"
    fi
fi

# ── Auto-detect MODEL_DIR ─────────────────────────────────────────────────────
# Priority: env var > <repo>/models/Kimi-K2.6-NVFP4 > ~/models/Kimi-K2.6-NVFP4
if [[ -z "${MODEL_DIR:-}" ]]; then
    if [[ -d "${REPO_ROOT}/models/Kimi-K2.6-NVFP4" ]]; then
        MODEL_DIR="${REPO_ROOT}/models/Kimi-K2.6-NVFP4"
    else
        MODEL_DIR="${HOME}/models/Kimi-K2.6-NVFP4"
    fi
fi

PID_DIR="${PID_DIR:-"/tmp/kimi-test-pids"}"
LOG_DIR="${LOG_DIR:-"${REPO_ROOT}/logs"}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_UTIL="${GPU_UTIL:-0.88}"

mkdir -p "$PID_DIR" "$LOG_DIR"

echo "==> Resolved paths:"
echo "    REPO_ROOT : $REPO_ROOT"
echo "    MODEL_DIR : $MODEL_DIR"
echo "    VENV_DIR  : $VENV_DIR"
echo ""

# ── Validate MODEL_DIR ────────────────────────────────────────────────────────
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: Model directory not found: $MODEL_DIR"
    echo ""
    echo "Set MODEL_DIR to the correct path, e.g.:"
    echo "  MODEL_DIR=/path/to/models/Kimi-K2.6-NVFP4 bash scripts/deploy_vllm_test.sh $MODE"
    echo ""
    echo "Or download the model first:"
    echo "  MODEL=kimi bash scripts/download_model.sh"
    exit 1
fi

# ── Stop ──────────────────────────────────────────────────────────────────────
stop_servers() {
    echo "==> Stopping test servers..."
    for mode in baseline mla; do
        pidfile="$PID_DIR/vllm-test-${mode}.pid"
        if [[ -f "$pidfile" ]]; then
            pid=$(cat "$pidfile")
            if kill -0 "$pid" 2>/dev/null; then
                echo "    Stopping $mode server (PID $pid)..."
                kill "$pid" 2>/dev/null || true
                sleep 3
                kill -9 "$pid" 2>/dev/null || true
            fi
            rm -f "$pidfile"
        fi
    done
    # Clean up any stale vLLM workers on test ports
    pkill -9 -f "vllm.*port.*800[01]" 2>/dev/null || true
    sleep 1
    echo "    Done."
}

if [[ "$MODE" == "stop" ]]; then
    stop_servers
    exit 0
fi

if [[ "$MODE" != "baseline" && "$MODE" != "mla" ]]; then
    echo "Usage: $0  baseline | mla | stop"
    echo ""
    echo "  baseline  TRITON_MLA   latent KV cache     port 8000"
    echo "  mla       TRITON_MLA   latent KV cache     port 8001"
    exit 1
fi

# ── Per-mode config ───────────────────────────────────────────────────────────
case "$MODE" in
    baseline)
        PORT=8000
        ATTENTION_BACKEND="${BASELINE_BACKEND:-FLASH_ATTN}"
        SERVER_LABEL="baseline (standard KV cache, ${ATTENTION_BACKEND})"
        ;;
    mla)
        PORT=8001
        ATTENTION_BACKEND="TRITON_MLA"
        SERVER_LABEL="MLA (latent KV cache, TRITON_MLA)"
        ;;
esac

LOG_FILE="$LOG_DIR/vllm-test-${MODE}.log"
PID_FILE="$PID_DIR/vllm-test-${MODE}.pid"

# ── Fail if port already in use ───────────────────────────────────────────────
if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already in use."
    echo "       Run: bash scripts/deploy_vllm_test.sh stop"
    exit 1
fi

# ── Activate venv ─────────────────────────────────────────────────────────────
if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
    echo "ERROR: venv not found at $VENV_DIR — set VENV_DIR or run setup_runtime.sh first."
    exit 1
fi
source "$VENV_DIR/bin/activate"

# ── Library paths (nvidia pip wheels) ────────────────────────────────────────
_nvidia_lib=$(find "$VENV_DIR/lib" -path '*/site-packages/nvidia/*/lib' -type d 2>/dev/null | tr '\n' ':')
[[ -n "$_nvidia_lib" ]] && export LD_LIBRARY_PATH="${_nvidia_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

_nvidia_inc=$(find "$VENV_DIR/lib" -path '*/site-packages/nvidia/*/include' -type d 2>/dev/null | tr '\n' ':')
[[ -n "$_nvidia_inc" ]] && export CPATH="${_nvidia_inc}${CPATH:+:${CPATH}}"

# ── Environment ───────────────────────────────────────────────────────────────
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
# Avoid Marlin FP8 path on Blackwell with compressed-tensors NVFP4
export VLLM_DISABLED_KERNELS="${VLLM_DISABLED_KERNELS:-MarlinFP8ScaledMMLinearKernel}"
unset VLLM_USE_FLASHINFER_MOE_FP4

# ── sm120 TRITON_MLA shared-memory patch (RTX PRO 6000 / sm120 only) ─────────
# Not needed on B200 (sm100); the grep guard prevents double-application.
if [[ "$ATTENTION_BACKEND" == "TRITON_MLA" ]]; then
    _TRITON_DECODE="$VENV_DIR/lib/python3.12/site-packages/vllm/v1/attention/ops/triton_decode_attention.py"
    if [[ -f "$_TRITON_DECODE" ]] \
       && ! grep -q 'BLOCK_DMODEL >= 1024 or is_mla' "$_TRITON_DECODE" 2>/dev/null; then
        sed -i \
          's/elif not is_hip_ and BLOCK_DMODEL >= 1024:/elif not is_hip_ and (BLOCK_DMODEL >= 1024 or is_mla):/' \
          "$_TRITON_DECODE"
        echo "==> Applied sm120 TRITON_MLA shared-memory patch"
    fi
fi

# ── GPU check ─────────────────────────────────────────────────────────────────
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
if [[ "$GPU_COUNT" -lt 8 ]]; then
    echo "ERROR: Need at least 8 GPUs, found $GPU_COUNT."
    exit 1
fi
echo "==> GPUs: $GPU_COUNT available"
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader | head -8

# ── Start server ──────────────────────────────────────────────────────────────
echo ""
echo "==> Starting $SERVER_LABEL"
echo "    Model dir : $MODEL_DIR"
echo "    Port      : $PORT"
echo "    GPU util  : $GPU_UTIL"
echo "    Max len   : $MAX_MODEL_LEN"
echo "    Log       : $LOG_FILE"
echo ""

vllm serve "$MODEL_DIR" \
    --host "0.0.0.0" \
    --port "$PORT" \
    --served-model-name "kimi-k2.6" \
    --trust-remote-code \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 1 \
    --attention-backend "$ATTENTION_BACKEND" \
    --load-format fastsafetensors \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs 4 \
    --max-num-batched-tokens 4096 \
    --seed 42 \
    --enforce-eager \
    --language-model-only \
    --disable-custom-all-reduce \
    > "$LOG_FILE" 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"
echo "==> Server PID $SERVER_PID — polling for readiness (up to 10 min)..."

# Poll /health every 10 s for up to 10 minutes
READY=0
for i in $(seq 1 60); do
    sleep 10
    if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    # Check the process is still alive
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Server process died. Check $LOG_FILE"
        exit 1
    fi
    echo "    Waiting... (${i}/60)"
done

if [[ "$READY" -eq 0 ]]; then
    echo "ERROR: Server did not become ready in 10 minutes. Check $LOG_FILE"
    exit 1
fi

echo ""
echo "==> Server ready  http://localhost:${PORT}"
echo ""
echo "Run verification:"
if [[ "$MODE" == "baseline" ]]; then
    echo "  python tests/verify_kv_relation.py \\"
    echo "      --model-path $MODEL_DIR \\"
    echo "      --mode baseline \\"
    echo "      --url http://localhost:${PORT} \\"
    echo "      --save-results results/baseline.json"
else
    echo "  python tests/verify_kv_relation.py \\"
    echo "      --model-path $MODEL_DIR \\"
    echo "      --mode mla \\"
    echo "      --url http://localhost:${PORT} \\"
    echo "      --load-baseline results/baseline.json"
fi
