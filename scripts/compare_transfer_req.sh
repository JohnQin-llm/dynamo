#!/usr/bin/env bash
# A/B comparison: SGLang native vs Dynamo — decode-side #transfer-req analysis
#
# Runs the SAME DeepSeek-R1-0528 disaggregated setup under:
#   (A) sglang_router  → python3 -m sglang.launch_server
#   (B) dynamo.frontend → python3 -m dynamo.sglang
# Then pulls decode logs and compares #transfer-req queue depth.
#
# Usage:
#   bash compare_transfer_req.sh -n chi2863,chi2870,chi2868 [-c "32 64"] [--isl 1024] [--osl 1024]
#
# The first node is prefill; remaining nodes are decode.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/benchmark_lib.sh"

# ── Defaults ──
NODES=""
CONCURRENCIES="32 64"
ISL=1024
OSL=1024
MODEL_NAME="DeepSeek-R1-0528"
RESULT_DIR="/tmp/transfer_req_compare"
ENABLE_EP=false
ENABLE_DP=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nodes|-n)  NODES="$2";         shift 2 ;;
        -c)          CONCURRENCIES="$2";  shift 2 ;;
        --isl)       ISL="$2";            shift 2 ;;
        --osl)       OSL="$2";            shift 2 ;;
        --model)     MODEL_NAME="$2";     shift 2 ;;
        --ep)        ENABLE_EP=true;      shift ;;
        --dp)        ENABLE_DP=true;      shift ;;
        -h|--help)   sed -n '2,13p' "$0"; exit 0 ;;
        *)           echo "Unknown: $1";  exit 1 ;;
    esac
done

[[ -z "$NODES" ]] && { echo "ERROR: --nodes required"; exit 1; }

IFS=',' read -ra NODE_LIST <<< "$NODES"
[[ ${#NODE_LIST[@]} -lt 2 ]] && { echo "ERROR: need ≥2 nodes"; exit 1; }

PREFILL_NODE="${NODE_LIST[0]}"
DECODE_NODES=("${NODE_LIST[@]:1}")
ALL_NODES=("${NODE_LIST[@]}")
PRIMARY="$PREFILL_NODE"
PRIMARY_IP=$(bl_get_ip "$PRIMARY")

# Load config
EP_ARGS=""
$ENABLE_EP && EP_ARGS="$EP_ARGS --ep"
$ENABLE_DP && EP_ARGS="$EP_ARGS --dp"
bl_load_config --model "$MODEL_NAME" --prefill-tp 8 --decode-tp 8 $EP_ARGS

mkdir -p "$RESULT_DIR"

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  SGLang vs Dynamo: decode-side #transfer-req comparison   ║"
echo "╠════════════════════════════════════════════════════════════╣"
echo "║  Model:     $MODEL_NAME"
echo "║  ISL/OSL:   ${ISL}/${OSL}"
echo "║  Conc:      $CONCURRENCIES"
echo "║  Prefill:   $PREFILL_NODE ($PRIMARY_IP)"
echo "║  Decode:    ${DECODE_NODES[*]}"
echo "╚════════════════════════════════════════════════════════════╝"

# ── Collect decode logs after a run ──
_collect_decode_logs() {
    local fw=$1 tag=$2
    local idx=0
    for dn in "${DECODE_NODES[@]}"; do
        local logfile="$RESULT_DIR/${fw}_${tag}_decode${idx}.log"
        $BL_SSH "$dn" "docker exec $BL_CONTAINER cat /tmp/decode.log 2>/dev/null" > "$logfile" 2>/dev/null || true
        echo "  Saved $dn decode log → $logfile ($(wc -l < "$logfile") lines)"
        idx=$((idx + 1))
    done
}

# ── Run one framework and benchmark ──
_run_fw() {
    local fw=$1

    echo ""
    echo "══════════════════════════════════════════════════"
    echo "  Setting up $fw"
    echo "══════════════════════════════════════════════════"

    for node in "${ALL_NODES[@]}"; do
        bl_start_container "$node"
    done

    if [[ "$fw" == "sglang" ]]; then
        bl_launch_sglang_prefill "$PREFILL_NODE"
        for dn in "${DECODE_NODES[@]}"; do
            bl_launch_sglang_decode "$dn"
        done

        echo "Waiting for servers..."
        for node in "${ALL_NODES[@]}"; do
            bl_wait_server "$node" 8000 || exit 1
        done

        local prefill_ips=() decode_ips=()
        prefill_ips+=("$(bl_get_ip "$PREFILL_NODE")")
        for dn in "${DECODE_NODES[@]}"; do
            decode_ips+=("$(bl_get_ip "$dn")")
        done
        bl_launch_sglang_router "$PRIMARY" "${prefill_ips[@]}" "--decode" "${decode_ips[@]}" || exit 1
        local bench_port=30000

    elif [[ "$fw" == "dynamo" ]]; then
        bl_launch_dynamo_prefill "$PREFILL_NODE" "$PRIMARY_IP" "true"
        for dn in "${DECODE_NODES[@]}"; do
            bl_launch_dynamo_decode "$dn" "$PRIMARY_IP"
        done

        echo "Waiting for Dynamo frontend on port 9000..."
        bl_wait_server "$PRIMARY" 9000 900 "/health" "healthy" || exit 1
        echo "  Waiting 60s for decode workers to register..."
        sleep 60
        local bench_port=9000
    fi

    bl_sanity_test "$PRIMARY" "$bench_port" || { bl_cleanup "$BL_CONTAINER" "${ALL_NODES[@]}"; return 1; }

    # Ensure results dir exists inside container
    $BL_SSH "$PRIMARY" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null || true

    for conc in $CONCURRENCIES; do
        local tag="${fw}_isl${ISL}_osl${OSL}_c${conc}"
        bl_run_bench "$PRIMARY" "$tag" "$conc" "$bench_port" "$ISL" "$OSL" || true
        _collect_decode_logs "$fw" "c${conc}"
    done

    bl_cleanup "$BL_CONTAINER" "${ALL_NODES[@]}"
}

# ── Override log level so decode batch lines with #transfer-req are visible ──
# models.yaml sets --log-level warning and --decode-log-interval 1000,
# but we need info-level decode batch lines for transfer-req analysis.
# SGLang uses the last value when a flag appears multiple times.
BL_DECODE_FLAGS="${BL_DECODE_FLAGS} --log-level info --decode-log-interval 10"

# ── Execute both ──
_run_fw "sglang"
_run_fw "dynamo"

# ── Parse and compare ──
echo ""
echo "══════════════════════════════════════════════════"
echo "  Parsing #transfer-req from decode logs"
echo "══════════════════════════════════════════════════"

python3 "$SCRIPT_DIR/parse_transfer_req.py" "$RESULT_DIR"

echo ""
echo "Done. Raw logs in $RESULT_DIR"
