#!/usr/bin/env bash
# Generic SGLang-Ascend mix serve template.
# Render @@PLACEHOLDER@@ values for the target model/scenario, or provide a
# scenario env file and model profile args file. Keep model/backend-specific
# flags out of this template: put them in MODEL_ENV_FILE / MODEL_ARGS_FILE.
#
# Renderer contract:
#   - REQUIRED placeholders: REPO, MODEL_PATH, SERVED_MODEL_NAME, PORT,
#     ATTENTION_BACKEND, TP_SIZE, DP_SIZE, EP_SIZE, PP_SIZE, ATTN_DP_SIZE,
#     CONTEXT_LENGTH, PAGE_SIZE, MEM_FRACTION_STATIC, MAX_TOTAL_TOKENS,
#     MAX_RUNNING_REQUESTS, CHUNKED_PREFILL_SIZE, MAX_PREFILL_TOKENS,
#     CUDA_GRAPH_BACKEND_DECODE, CUDA_GRAPH_BS_DECODE, LOAD_BALANCE_METHOD
#   - Optional phase/model values can be supplied via env or MODEL_ENV_FILE.
set -euo pipefail

# ---- model / scenario configuration (rendered defaults) ----
REPO="${REPO:-@@REPO@@}"
MODEL="${MODEL:-@@MODEL_PATH@@}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-@@SERVED_MODEL_NAME@@}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-@@PORT@@}"
DEVICE="${DEVICE:-npu}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-@@ATTENTION_BACKEND@@}"

TP_SIZE="${TP_SIZE:-@@TP_SIZE@@}"
DP_SIZE="${DP_SIZE:-@@DP_SIZE@@}"
EP_SIZE="${EP_SIZE:-@@EP_SIZE@@}"
PP_SIZE="${PP_SIZE:-@@PP_SIZE@@}"
ATTN_DP_SIZE="${ATTN_DP_SIZE:-@@ATTN_DP_SIZE@@}"

CONTEXT_LENGTH="${CONTEXT_LENGTH:-@@CONTEXT_LENGTH@@}"
PAGE_SIZE="${PAGE_SIZE:-@@PAGE_SIZE@@}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-@@MEM_FRACTION_STATIC@@}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-@@MAX_TOTAL_TOKENS@@}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-@@MAX_RUNNING_REQUESTS@@}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-@@CHUNKED_PREFILL_SIZE@@}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-@@MAX_PREFILL_TOKENS@@}"
CUDA_GRAPH_BACKEND_DECODE="${CUDA_GRAPH_BACKEND_DECODE:-@@CUDA_GRAPH_BACKEND_DECODE@@}"
CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-@@CUDA_GRAPH_BS_DECODE@@}"
LOAD_BALANCE_METHOD="${LOAD_BALANCE_METHOD:-@@LOAD_BALANCE_METHOD@@}"

# Feature switches (generic; actual support/model-specific values belong to profiles)
ENABLE_DSPARK="${ENABLE_DSPARK:-0}"
ENABLE_OVERLAP_SCHEDULE="${ENABLE_OVERLAP_SCHEDULE:-1}"
ENABLE_RADIX_CACHE="${ENABLE_RADIX_CACHE:-0}"
ENABLE_EPLB="${ENABLE_EPLB:-0}"
ENABLE_MEGAMOE="${ENABLE_MEGAMOE:-0}"

# Optional model/feature hook files: sourced/read before building argv.
MODEL_ENV_FILE="${MODEL_ENV_FILE:-}"
MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-}"

if [[ -n "${MODEL_ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${MODEL_ENV_FILE}"
fi

cd "$REPO"

# Ascend environment: source only if present; do not fail on minimal test images.
if [[ -f /usr/local/Ascend/ascend-toolkit/latest/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh
fi

export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

# Persistent cache layout (override via env/profile if the platform requires).
# XDG_CACHE_HOME/TRITON_CACHE_DIR/TORCH_EXTENSIONS_DIR/CANNBOTDSL_CACHE_DIR
: "${XDG_CACHE_HOME:=$HOME/.cache}"
export XDG_CACHE_HOME
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XDG_CACHE_HOME/torch}"
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$XDG_CACHE_HOME/cannbotdsl}"

# Generic Ascend runtime defaults (override in MODEL_ENV_FILE for model/platform specifics).
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-300}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export INF_NAN_MODE_FORCE_DISABLE="${INF_NAN_MODE_FORCE_DISABLE:-1}"

base_args=(
    --model-path "$MODEL"
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --device "$DEVICE"
    --attention-backend "$ATTENTION_BACKEND"
    --tp-size "$TP_SIZE"
    --dp-size "$DP_SIZE"
    --ep-size "$EP_SIZE"
    --pp-size "$PP_SIZE"
    --attn-dp-size "$ATTN_DP_SIZE"
    --context-length "$CONTEXT_LENGTH"
    --page-size "$PAGE_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --max-total-tokens "$MAX_TOTAL_TOKENS"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --cuda-graph-backend-decode "$CUDA_GRAPH_BACKEND_DECODE"
    --cuda-graph-bs-decode $CUDA_GRAPH_BS_DECODE
    --load-balance-method "$LOAD_BALANCE_METHOD"
    --trust-remote-code
    --enable-metrics
    --enable-cache-report
)

if [[ "$ENABLE_RADIX_CACHE" == "1" ]]; then
    : # prefix cache enabled by default
else
    base_args+=(--disable-radix-cache)
fi

if [[ "$ENABLE_OVERLAP_SCHEDULE" == "1" ]]; then
    : # overlap schedule enabled by default; profile may add model-specific overlap args
else
    base_args+=(--disable-overlap-schedule)
fi

dspark_args=()
if [[ "$ENABLE_DSPARK" == "1" ]]; then
    : "${DSPARK_DRAFT_MODEL_PATH:?DSPARK_DRAFT_MODEL_PATH is required when ENABLE_DSPARK=1}"
    dspark_args+=(
        --speculative-algorithm DSPARK
        --speculative-draft-model-path "$DSPARK_DRAFT_MODEL_PATH"
        --speculative-draft-attention-backend "${DSPARK_DRAFT_ATTENTION_BACKEND:-ascend}"
    )
    [[ -n "${DSPARK_DRAFT_QUANTIZATION:-}" ]] && dspark_args+=(--speculative-draft-model-quantization "$DSPARK_DRAFT_QUANTIZATION")
    [[ -n "${DSPARK_DRAFT_KV_CACHE_DTYPE:-}" ]] && dspark_args+=(--speculative-draft-kv-cache-dtype "$DSPARK_DRAFT_KV_CACHE_DTYPE")
    [[ -n "${DSPARK_BLOCK_SIZE:-}" ]] && dspark_args+=(--speculative-dspark-block-size "$DSPARK_BLOCK_SIZE")
    [[ -n "${DSPARK_NUM_STEPS:-}" ]] && dspark_args+=(--speculative-num-steps "$DSPARK_NUM_STEPS")
    [[ -n "${DSPARK_EAGLE_TOPK:-}" ]] && dspark_args+=(--speculative-eagle-topk "$DSPARK_EAGLE_TOPK")
    [[ -n "${DSPARK_NUM_DRAFT_TOKENS:-}" ]] && dspark_args+=(--speculative-num-draft-tokens "$DSPARK_NUM_DRAFT_TOKENS")
    [[ -n "${DSPARK_MOE_ASCEND_OPS_CONFIG:-}" ]] && dspark_args+=(--speculative-moe-ascend-ops-config "$DSPARK_MOE_ASCEND_OPS_CONFIG")
fi

eplb_args=()
if [[ "$ENABLE_EPLB" == "1" ]]; then
    eplb_args+=(--enable-eplb)
    [[ -n "${EPLB_DISPATCH_ALGORITHM:-}" ]] && eplb_args+=(--ep-dispatch-algorithm "$EPLB_DISPATCH_ALGORITHM")
    [[ -n "${EPLB_NUM_REDUNDANT_EXPERTS:-}" ]] && eplb_args+=(--ep-num-redundant-experts "$EPLB_NUM_REDUNDANT_EXPERTS")
    [[ -n "${EPLB_REBALANCE_NUM_ITERATIONS:-}" ]] && eplb_args+=(--eplb-rebalance-num-iterations "$EPLB_REBALANCE_NUM_ITERATIONS")
    [[ -n "${EPLB_RECORDER_BUFFER_SIZE:-}" ]] && eplb_args+=(--expert-distribution-recorder-buffer-size "$EPLB_RECORDER_BUFFER_SIZE")
fi

megamoe_args=()
if [[ "$ENABLE_MEGAMOE" == "1" ]]; then
    if [[ -n "${MEGAMOE_ARGS_FILE:-}" ]]; then
        mapfile -t megamoe_args < "$MEGAMOE_ARGS_FILE"
    elif [[ -n "${MEGAMOE_ARGS_STRING:-}" ]]; then
        read -r -a megamoe_args <<< "$MEGAMOE_ARGS_STRING"
    fi
fi

model_extra_args=()
if [[ -n "${MODEL_ARGS_FILE}" ]]; then
    mapfile -t model_extra_args < "$MODEL_ARGS_FILE"
fi

if [[ "${SERVE_DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY-RUN: python3 -m sglang.launch_server'
    printf ' %q' "${base_args[@]}" "${dspark_args[@]}" "${eplb_args[@]}" "${megamoe_args[@]}" "${model_extra_args[@]}" "$@"
    printf '\n'
    exit 0
fi

exec python3 -m sglang.launch_server \
    "${base_args[@]}" \
    "${dspark_args[@]}" \
    "${eplb_args[@]}" \
    "${megamoe_args[@]}" \
    "${model_extra_args[@]}" \
    "$@"
