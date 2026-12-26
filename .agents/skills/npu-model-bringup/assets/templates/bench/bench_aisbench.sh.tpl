#!/usr/bin/env bash
# Generic AISBench benchmark wrapper template (P-only and D-only).
# Built on aisbench_auto_tools_prefix (aisbench_test.py) + AISBench benchmark.
# Render @@PLACEHOLDER@@ values, or override via environment / scenario file.
#
# Modes (fixed workflow definitions):
#   MODE=P_ONLY : output 1 token, normal dataset, no prefix cache -> prefill/TTFT
#   MODE=D_ONLY : 100% prefix cache reuse (prefix_cache, repeat_rate 100%,
#                 prefix_test) -> decode/TPOT; service must enable radix cache.
set -euo pipefail
umask 077

script=$(realpath "$0")
MODE="${MODE:-@@MODE@@}"

# ---- paths / service (rendered defaults) ----
AISBENCH_TOOL_DIR="${AISBENCH_TOOL_DIR:-@@AISBENCH_TOOL_DIR@@}"
AISBENCH_OUTPUT_ROOT="${AISBENCH_OUTPUT_ROOT:-@@AISBENCH_OUTPUT_ROOT@@}"
SERVICE_HOST="${SERVICE_HOST:-@@SERVICE_HOST@@}"
SERVICE_PORT="${SERVICE_PORT:-@@SERVICE_PORT@@}"
METRICS_URL="${METRICS_URL:-http://${SERVICE_HOST}:${SERVICE_PORT}/metrics}"
METRICS_COLLECTOR="${METRICS_COLLECTOR:-@@METRICS_COLLECTOR@@}"
LOG_DIR="${LOG_DIR:-@@LOG_DIR@@}"
LOCK_FILE="${LOCK_FILE:-@@LOCK_FILE@@}"
BENCH_NAME="${BENCH_NAME:-@@BENCH_NAME@@}"

# ---- workload (rendered defaults; P/D fixed definitions below) ----
INPUT_LEN="${INPUT_LEN:-@@INPUT_LEN@@}"
OUTPUT_LEN="${OUTPUT_LEN:-@@OUTPUT_LEN@@}"
DATA_NUM="${DATA_NUM:-@@DATA_NUM@@}"
CONCURRENCY="${CONCURRENCY:-@@CONCURRENCY@@}"
REQUEST_RATE="${REQUEST_RATE:-@@REQUEST_RATE@@}"
DATASET_TYPE="${DATASET_TYPE:-@@DATASET_TYPE@@}"
REPEAT_RATE="${REPEAT_RATE:-@@REPEAT_RATE@@}"
PREFIX_NUM="${PREFIX_NUM:-@@PREFIX_NUM@@}"
PREFIX_TEST="${PREFIX_TEST:-@@PREFIX_TEST@@}"
PREFIX_SEED="${PREFIX_SEED:-@@PREFIX_SEED@@}"
SEED="${SEED:-@@SEED@@}"
DP="${DP:-@@DP@@}"
NPU_NUM="${NPU_NUM:-@@NPU_NUM@@}"
TEST_TYPE="${TEST_TYPE:-@@TEST_TYPE@@}"
AISBENCH_MODEL="${AISBENCH_MODEL:-vllm_api_chat_temp}"
AISBENCH_DATASET="${AISBENCH_DATASET:-gsm8k_gen_0_shot_cot_str_perf}"
PERF_FOLDER="${PERF_FOLDER:-performances/vllm-api-stream-chat}"
EXPECTED_REPORTS="${EXPECTED_REPORTS:-}"

case "$MODE" in
    P_ONLY)
        OUTPUT_LEN=1
        DATASET_TYPE=normal
        REPEAT_RATE=0
        PREFIX_TEST=0
        PREFIX_NUM=1
        [[ -z "$EXPECTED_REPORTS" ]] && EXPECTED_REPORTS=1
        ;;
    D_ONLY)
        [[ "$OUTPUT_LEN" == "1" ]] && OUTPUT_LEN=1024
        DATASET_TYPE=prefix_cache
        REPEAT_RATE=100%
        PREFIX_NUM=1
        PREFIX_TEST=1
        [[ -z "$EXPECTED_REPORTS" ]] && EXPECTED_REPORTS=2
        ;;
    *)
        printf 'MODE must be P_ONLY or D_ONLY, got %s\n' "$MODE" >&2
        exit 2
        ;;
esac

mkdir -p "$LOG_DIR"
exec 9>"$LOCK_FILE"
flock -n 9 || { printf 'AISBench is busy on this host (%s).\n' "$LOCK_FILE" >&2; exit 1; }

cd "$AISBENCH_TOOL_DIR"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# D-only requires prefix cache; catch an accidentally disabled radix cache if the
# service exposes /server_info (the script fails closed in that case).
if [[ "$MODE" == "D_ONLY" && "${CHECK_SERVER_RADIX_CACHE:-1}" == "1" && "${BENCH_DRY_RUN:-0}" != "1" ]]; then
    if ! python3 - "$SERVICE_HOST" "$SERVICE_PORT" <<'PY'
import json, sys, urllib.request
host, port = sys.argv[1], sys.argv[2]
try:
    with urllib.request.urlopen(f"http://{host}:{port}/server_info", timeout=5) as r:
        info = json.loads(r.read().decode())
except Exception:
    raise SystemExit(0)  # server_info optional; caller still records metrics
args = info.get("server_args") or info
text = json.dumps(args, ensure_ascii=False)
if "disable-radix-cache" in text or "disable_radix_cache" in text:
    if "\"--disable-radix-cache\"" in text or '"disable_radix_cache": true' in text or '"disable_radix_cache":true' in text:
        print("D_ONLY requires radix cache enabled, but server reports --disable-radix-cache", file=sys.stderr)
        raise SystemExit(1)
PY
    then
        exit 1
    fi
fi

log=$(mktemp "$LOG_DIR/${BENCH_NAME}-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
printf 'Benchmark log: %s\n' "$log"
printf 'Mode: %s input_len=%s output_len=%s data_num=%s concurrency=%s dataset_type=%s repeat_rate=%s prefix_test=%s dp=%s\n' \
    "$MODE" "$INPUT_LEN" "$OUTPUT_LEN" "$DATA_NUM" "$CONCURRENCY" "$DATASET_TYPE" "$REPEAT_RATE" "$PREFIX_TEST" "$DP" | tee -a "$log"
sha256sum "$script" > "$log.sha256"

if [[ -n "$METRICS_COLLECTOR" && -f "$METRICS_COLLECTOR" ]]; then
    capture=(python3 -I "$METRICS_COLLECTOR" "$log" "$METRICS_URL")
else
    printf 'Metrics collector not available (%s), skipping cache counter snapshots.\n' "$METRICS_COLLECTOR" >&2
    capture=(cat)
fi

args=(
    --input_len "$INPUT_LEN"
    --output_len "$OUTPUT_LEN"
    --data_num "$DATA_NUM"
    --concurrency "$CONCURRENCY"
    --request_rate "$REQUEST_RATE"
    --dataset_type "$DATASET_TYPE"
    --prefix_num "$PREFIX_NUM"
    --repeat_rate "$REPEAT_RATE"
    --seed "$SEED"
    --dp "$DP"
    --npu_num "$NPU_NUM"
    --test_type "$TEST_TYPE"
)
if [[ "$MODE" == "D_ONLY" ]]; then
    args+=(--prefix_test)
    [[ -n "$PREFIX_SEED" ]] && args+=(--prefix_seed "$PREFIX_SEED")
elif [[ "$PREFIX_TEST" == "1" ]]; then
    args+=(--prefix_test)
fi

if [[ "${BENCH_DRY_RUN:-0}" == "1" ]]; then
    printf 'DRY-RUN: cd %q && python3 aisbench_test.py' "$AISBENCH_TOOL_DIR"
    printf ' %q' "${args[@]}"
    printf '\n'
    exit 0
fi

PYTHONUNBUFFERED=1 python3 aisbench_test.py "${args[@]}" 2>&1 | "${capture[@]}" 2>&1 | tee -a "$log"

mapfile -t outputs < <(awk '/aisbench.log copied to: / {print $NF}' "$log")
if [[ "$MODE" == "D_ONLY" ]]; then
    if [[ ${#outputs[@]} -ne 2 ]]; then
        printf 'Expected 2 AISBench outputs (warmup + formal) for D_ONLY, got %s. Check %s\n' "${#outputs[@]}" "$log" >&2
        exit 1
    fi
    out=${outputs[1]}
else
    if [[ ${#outputs[@]} -lt 1 ]]; then
        printf 'Missing formal AISBench output. Check %s\n' "$log" >&2
        exit 1
    fi
    out=${outputs[-1]}
fi

# Optional strict D-only 100% cache check using collector's Formal cached tokens line.
if [[ "$MODE" == "D_ONLY" && "${STRICT_FULL_CACHE:-1}" == "1" ]]; then
    expected=$((INPUT_LEN * DATA_NUM))
    line=$(grep -a 'Formal cached tokens:' "$log" | tail -1 || true)
    if [[ -z "$line" ]]; then
        printf 'D_ONLY missing "Formal cached tokens" cache proof in %s\n' "$log" >&2
        exit 1
    fi
    actual=$(python3 - "$line" <<'PY'
import re, sys
vals = [int(v) for v in re.findall(r'=(\d+)', sys.argv[1])]
print(sum(vals))
PY
)
    if (( actual < expected * ${CACHE_RATIO_PCT:-99} / 100 )); then
        printf 'D_ONLY cache hit too low: formal cached tokens=%s expected~=%s (line: %s)\n' "$actual" "$expected" "$line" >&2
        exit 1
    fi
fi

mkdir -p "$out/stable/$PERF_FOLDER"
cp -r --reflink=auto "$out/$PERF_FOLDER/"{gsm8k_details.jsonl,db_data} "$out/stable/$PERF_FOLDER/"
ais_bench \
    --models "$AISBENCH_MODEL" \
    --datasets "$AISBENCH_DATASET" \
    --mode perf_viz \
    --summarizer stable_stage \
    --work-dir "$out" \
    --reuse stable 2>&1 | tee "$out/stable/summary.log" | tee -a "$log"
