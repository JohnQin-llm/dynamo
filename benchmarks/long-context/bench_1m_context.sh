#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# 1M Context Window Benchmark Runner
#
# Drives aiperf against a running Dynamo server to measure TTFT, ITL, and
# throughput at various context lengths (128K -> 1M) and KVBM tiers.
#
# Prerequisites:
#   1. Server running via launch_1m_sglang_rocm.sh
#   2. aiperf installed: pip install aiperf
#   3. (Optional) gen_long_context_data.py for custom datasets
#
# Benchmark modes:
#   latency_sweep  - Fixed concurrency=1, sweep ISL from 128K to 1M
#   throughput     - Fixed ISL=128K, sweep concurrency 1..16
#   kvbm_compare   - Compare GPU-only vs GPU+CPU at fixed ISL
#   full           - Run all of the above
#
# Usage:
#   # Quick latency sweep (default)
#   bash bench_1m_context.sh
#
#   # Full benchmark suite
#   bash bench_1m_context.sh --mode full
#
#   # Custom target
#   bash bench_1m_context.sh --mode latency_sweep --url http://remote:8000 --model Qwen/Qwen3-32B

set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

# ─── Defaults ────────────────────────────────────────────────────────
MODEL="${MODEL:-Qwen/Qwen3-32B}"
URL="${URL:-http://localhost:8000}"
MODE="${MODE:-latency_sweep}"
OSL="${OSL:-128}"                       # Short output for TTFT focus
ARTIFACTS_DIR="${ARTIFACTS_DIR:-./artifacts_1m_bench}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-1}"
REQUESTS_PER_POINT="${REQUESTS_PER_POINT:-4}"

# Context lengths for sweep (tokens)
SWEEP_ISLS="${SWEEP_ISLS:-131072,262144,524288,1048576}"
# Concurrency levels for throughput test
CONC_LEVELS="${CONC_LEVELS:-1,2,4,8}"

# ─── Parse CLI args ──────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)              MODEL="$2"; shift 2 ;;
        --url)                URL="$2"; shift 2 ;;
        --mode)               MODE="$2"; shift 2 ;;
        --osl)                OSL="$2"; shift 2 ;;
        --sweep-isls)         SWEEP_ISLS="$2"; shift 2 ;;
        --conc-levels)        CONC_LEVELS="$2"; shift 2 ;;
        --artifacts-dir)      ARTIFACTS_DIR="$2"; shift 2 ;;
        --warmup-requests)    WARMUP_REQUESTS="$2"; shift 2 ;;
        --requests-per-point) REQUESTS_PER_POINT="$2"; shift 2 ;;
        -h|--help)
            cat <<'EOF'
Usage: bench_1m_context.sh [OPTIONS]

Benchmark modes (--mode):
  latency_sweep   Sweep ISL 128K->1M at concurrency=1 (default)
  throughput      Sweep concurrency 1->16 at ISL=128K
  kvbm_compare    Compare results across KVBM tiers (manual: restart server)
  needle          Needle-in-haystack correctness at each ISL
  full            Run latency_sweep + throughput

Server options:
  --model <name>              Model name (default: Qwen/Qwen3-32B)
  --url <url>                 Server URL (default: http://localhost:8000)

Benchmark options:
  --osl <int>                 Output sequence length (default: 128)
  --sweep-isls <csv>          ISLs for latency sweep (default: 131072,262144,524288,1048576)
  --conc-levels <csv>         Concurrency levels for throughput (default: 1,2,4,8)
  --requests-per-point <int>  Requests per data point (default: 4)
  --warmup-requests <int>     Warmup requests (default: 1)
  --artifacts-dir <path>      Output directory (default: ./artifacts_1m_bench)
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ─── Utilities ────────────────────────────────────────────────────────
wait_for_server() {
    echo "Waiting for server at $URL/v1/models ..."
    local max_wait=600
    local start=$SECONDS
    until curl -sf "$URL/v1/models" | python3 -c "
import sys, json
data = json.load(sys.stdin)
models = [m['id'] for m in data.get('data', [])]
if not models:
    sys.exit(1)
print(f'Server ready. Models: {models}')
" 2>/dev/null; do
        if (( SECONDS - start > max_wait )); then
            echo "ERROR: Server not ready after ${max_wait}s" >&2
            exit 1
        fi
        sleep 5
    done
}

human_tokens() {
    local tokens=$1
    if (( tokens >= 1048576 )); then
        python3 -c "print(f'{$tokens/1048576:.1f}M')"
    elif (( tokens >= 1024 )); then
        python3 -c "print(f'{$tokens/1024:.0f}K')"
    else
        echo "$tokens"
    fi
}

run_aiperf() {
    local isl=$1
    local osl=$2
    local conc=$3
    local tag=$4
    local artifact_subdir="${ARTIFACTS_DIR}/${tag}"

    mkdir -p "$artifact_subdir"

    local num_requests=$((conc * REQUESTS_PER_POINT))
    local warmup=$((conc * WARMUP_REQUESTS))
    local dataset_entries=$((num_requests + warmup + 2))

    local isl_human
    isl_human=$(human_tokens "$isl")

    echo ""
    echo "──────────────────────────────────────────"
    echo " ISL=${isl_human} (${isl})  OSL=${osl}  Concurrency=${conc}"
    echo " Tag: ${tag}"
    echo "──────────────────────────────────────────"

    aiperf profile \
        --model "$MODEL" \
        --tokenizer "$MODEL" \
        --endpoint-type chat \
        --endpoint /v1/chat/completions \
        --streaming \
        --url "$URL" \
        --synthetic-input-tokens-mean "$isl" \
        --synthetic-input-tokens-stddev 0 \
        --output-tokens-mean "$osl" \
        --output-tokens-stddev 0 \
        --extra-inputs max_tokens:"$osl" \
        --extra-inputs min_tokens:"$osl" \
        --extra-inputs ignore_eos:true \
        --concurrency "$conc" \
        --request-count "$num_requests" \
        --warmup-request-count "$warmup" \
        --num-dataset-entries "$dataset_entries" \
        --random-seed 100 \
        --artifact-dir "$artifact_subdir" \
        --ui simple \
        -H 'Authorization: Bearer NOT_USED' \
        -H 'Accept: text/event-stream'

    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "WARNING: aiperf exited with code $rc for tag=$tag" >&2
    fi

    return $rc
}

# ─── Benchmark Modes ─────────────────────────────────────────────────
run_latency_sweep() {
    echo ""
    echo "============================================"
    echo " LATENCY SWEEP: ISL 128K -> 1M, Concurrency=1"
    echo "============================================"

    IFS=',' read -ra isls <<< "$SWEEP_ISLS"
    for isl in "${isls[@]}"; do
        local isl_human
        isl_human=$(human_tokens "$isl")
        run_aiperf "$isl" "$OSL" 1 "latency_sweep/isl_${isl_human}" || true
    done

    echo ""
    echo "Latency sweep complete. Results in: ${ARTIFACTS_DIR}/latency_sweep/"
}

run_throughput() {
    echo ""
    echo "============================================"
    echo " THROUGHPUT SWEEP: ISL=128K, Concurrency sweep"
    echo "============================================"

    local isl=131072
    IFS=',' read -ra concs <<< "$CONC_LEVELS"
    for conc in "${concs[@]}"; do
        run_aiperf "$isl" "$OSL" "$conc" "throughput/conc_${conc}" || true
    done

    echo ""
    echo "Throughput sweep complete. Results in: ${ARTIFACTS_DIR}/throughput/"
}

run_kvbm_compare() {
    echo ""
    echo "============================================"
    echo " KVBM TIER COMPARISON"
    echo "============================================"
    echo ""
    echo "This mode requires manual server restarts with different --kvbm-tier settings."
    echo ""
    echo "Steps:"
    echo "  1. Start server:  bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_only"
    echo "     Run benchmark: bash bench_1m_context.sh --mode latency_sweep --artifacts-dir ./artifacts_gpu_only"
    echo ""
    echo "  2. Start server:  bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu --cpu-cache-gb 200"
    echo "     Run benchmark: bash bench_1m_context.sh --mode latency_sweep --artifacts-dir ./artifacts_gpu_cpu"
    echo ""
    echo "  3. Start server:  bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu_disk --cpu-cache-gb 200"
    echo "     Run benchmark: bash bench_1m_context.sh --mode latency_sweep --artifacts-dir ./artifacts_gpu_cpu_disk"
    echo ""
    echo "  4. Compare results:"
    echo "     python3 compare_kvbm_tiers.py artifacts_gpu_only artifacts_gpu_cpu artifacts_gpu_cpu_disk"
    echo ""
}

run_needle() {
    echo ""
    echo "============================================"
    echo " NEEDLE-IN-HAYSTACK: Correctness at each ISL"
    echo "============================================"
    echo ""
    echo "Generating needle-in-haystack dataset..."

    IFS=',' read -ra isls <<< "$SWEEP_ISLS"
    for isl in "${isls[@]}"; do
        local isl_human
        isl_human=$(human_tokens "$isl")
        local dataset_file="${ARTIFACTS_DIR}/needle/dataset_${isl_human}.jsonl"
        mkdir -p "$(dirname "$dataset_file")"

        python3 "$SCRIPT_DIR/gen_long_context_data.py" \
            --scenario needle_haystack \
            --target-isl "$isl" \
            --target-osl 256 \
            --num-requests 2 \
            --model "$MODEL" \
            --output "$dataset_file"

        echo ""
        echo "Running needle test at ISL=${isl_human}..."
        echo "  Dataset: $dataset_file"
        echo "  (Manual step: send requests via curl and check for 'Zephyr-Obsidian-7742' in response)"
        echo ""

        # Use aiperf with the generated dataset
        local artifact_subdir="${ARTIFACTS_DIR}/needle/isl_${isl_human}"
        mkdir -p "$artifact_subdir"

        aiperf profile \
            --model "$MODEL" \
            --tokenizer "$MODEL" \
            --endpoint-type chat \
            --endpoint /v1/chat/completions \
            --streaming \
            --url "$URL" \
            --input-file "$dataset_file" \
            --concurrency 1 \
            --request-count 2 \
            --artifact-dir "$artifact_subdir" \
            --ui simple \
            -H 'Authorization: Bearer NOT_USED' || true
    done

    echo ""
    echo "Needle tests complete. Results in: ${ARTIFACTS_DIR}/needle/"
}

# ─── Main ─────────────────────────────────────────────────────────────
mkdir -p "$ARTIFACTS_DIR"

# Save benchmark config
cat > "${ARTIFACTS_DIR}/bench_config.json" <<EOF
{
    "model": "$MODEL",
    "url": "$URL",
    "mode": "$MODE",
    "osl": $OSL,
    "sweep_isls": "$SWEEP_ISLS",
    "conc_levels": "$CONC_LEVELS",
    "requests_per_point": $REQUESTS_PER_POINT,
    "timestamp": "$(date -Iseconds)"
}
EOF

echo ""
echo "============================================"
echo " 1M Context Benchmark — $MODE"
echo " Model: $MODEL"
echo " Server: $URL"
echo " Artifacts: $ARTIFACTS_DIR"
echo "============================================"

wait_for_server

case "$MODE" in
    latency_sweep)
        run_latency_sweep
        ;;
    throughput)
        run_throughput
        ;;
    kvbm_compare)
        run_kvbm_compare
        ;;
    needle)
        run_needle
        ;;
    full)
        run_latency_sweep
        run_throughput
        ;;
    *)
        echo "ERROR: Unknown mode '$MODE'. Use: latency_sweep, throughput, kvbm_compare, needle, full" >&2
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo " Benchmark complete!"
echo " Results: $ARTIFACTS_DIR"
echo "============================================"
echo ""
echo "Next steps:"
echo "  - View raw results: ls $ARTIFACTS_DIR/*/"
echo "  - Plot Pareto:      aiperf plot $ARTIFACTS_DIR/throughput"
echo "  - Compare KVBM:     See --mode kvbm_compare"
