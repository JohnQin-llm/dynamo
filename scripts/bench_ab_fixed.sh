#!/usr/bin/env bash
# A/B benchmark: Dynamo (with bootstrap port fix) vs SGLang native
# Uses 2 nodes: 1 prefill + 1 decode, EP8+DPA, MoRI
#
# Usage: bash bench_ab_fixed.sh chi2882 chi2899

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/benchmark_lib.sh"

P_NODE="${1:?Usage: $0 <prefill_node> <decode_node>}"
D_NODE="${2:?Usage: $0 <prefill_node> <decode_node>}"
PRIMARY_IP=$(bl_get_ip "$P_NODE")

bl_load_config --model DeepSeek-R1-0528 --prefill-tp 8 --decode-tp 8 --ep --dp

CONC=64
ISL=1024
OSL=256
NUM=640
WARMUPS=64

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  A/B: Dynamo (fixed) vs SGLang native — EP8+DPA MoRI   ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  P=$P_NODE  D=$D_NODE  c=$CONC ISL=$ISL OSL=$OSL       "
echo "╚══════════════════════════════════════════════════════════╝"

_bench() {
    local tag=$1 port=$2
    echo ">>> [$tag] c=$CONC ISL=$ISL OSL=$OSL ($NUM prompts, $WARMUPS warmup)"
    $BL_SSH "$P_NODE" "docker exec $BL_CONTAINER python3 $BL_BENCH_SCRIPT \
        --backend vllm --base-url http://0.0.0.0:${port} --model $BL_MODEL \
        --dataset-name random --random-input-len $ISL --random-output-len $OSL \
        --random-range-ratio $BL_RANDOM_RANGE_RATIO \
        --num-prompts $NUM --max-concurrency $CONC --request-rate inf \
        --ignore-eos --num-warmups $WARMUPS \
        --percentile-metrics ttft,tpot,itl,e2el \
        --result-dir $BL_RESULTS_DIR --result-filename $tag --save-result" 2>/dev/null
}

_parse_decode_log() {
    local tag=$1
    local logfile="/tmp/bench_${tag}_decode.log"
    $BL_SSH "$D_NODE" "docker exec $BL_CONTAINER cat /tmp/decode.log 2>/dev/null" > "$logfile" 2>/dev/null || true
    python3 -c "
import re, statistics
lines = open('$logfile').readlines()
r_vals = [int(m.group(1)) for line in lines if 'Decode batch' in line for m in [re.search(r'#running-req:\s*(\d+)', line)] if m]
x_vals = [int(m.group(1)) for line in lines if 'Decode batch' in line for m in [re.search(r'#transfer-req:\s*(\d+)', line)] if m]
t_vals = [float(m.group(1)) for line in lines if 'Decode batch' in line for m in [re.search(r'gen throughput \(token/s\):\s*([\d.]+)', line)] if m]
n = len(r_vals)
if n < 10:
    print(f'  [{\"$tag\"}] Only {n} decode batch lines')
else:
    skip = n // 5
    r, x, t = r_vals[skip:], x_vals[skip:] if x_vals else [], t_vals[skip:] if t_vals else []
    print(f'  [{\"$tag\"}] {n} samples (steady: {len(r)})')
    print(f'    running-req:  mean={statistics.mean(r):.1f}  p50={sorted(r)[len(r)//2]}')
    if x: print(f'    transfer-req: mean={statistics.mean(x):.1f}  p50={sorted(x)[len(x)//2]}')
    if t: print(f'    throughput:   mean={statistics.mean(t):.1f} tok/s/rank')
" 2>/dev/null || echo "  (parse failed)"
}

# ── Check bootstrap reachability first ──
_check_bootstrap() {
    local fw=$1
    echo "--- Checking bootstrap reachability ($fw) ---"
    local bsport=$($BL_SSH "$P_NODE" "docker exec $BL_CONTAINER grep -o 'disaggregation_bootstrap_port=[0-9]*' /tmp/prefill.log 2>/dev/null | tail -1 | cut -d= -f2" 2>/dev/null || echo "unknown")
    echo "  Bootstrap port: $bsport"
    if [[ "$bsport" != "unknown" ]]; then
        $BL_SSH "$D_NODE" "docker exec $BL_CONTAINER python3 -c \"
import socket
s = socket.socket()
s.settimeout(3)
try:
    s.connect(('$PRIMARY_IP', $bsport))
    print('  Bootstrap port $bsport: REACHABLE')
    s.close()
except Exception as e:
    print(f'  Bootstrap port $bsport: UNREACHABLE — {e}')
\"" 2>/dev/null || echo "  (check failed)"
    fi
}

# ═══ Run A: Dynamo (with port fix) ═══
echo ""
echo "══════════════════════════════════════════════════"
echo "  Run A: Dynamo (with bootstrap port fix)"
echo "══════════════════════════════════════════════════"

for node in "$P_NODE" "$D_NODE"; do bl_start_container "$node"; done

# Patch the bootstrap port fix into the container's installed package
for node in "$P_NODE" "$D_NODE"; do
    $BL_SSH "$node" "docker exec $BL_CONTAINER bash -c '
        cp /workspace/dynamo/components/src/dynamo/sglang/args.py /opt/dynamo/components/src/dynamo/sglang/args.py
        cp /workspace/dynamo/components/src/dynamo/sglang/init_llm.py /opt/dynamo/components/src/dynamo/sglang/init_llm.py
    '" 2>/dev/null && echo "  Patched $node with bootstrap port fix"
done

BL_DECODE_FLAGS_SAVED="$BL_DECODE_FLAGS"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS --log-level info --decode-log-interval 10"

bl_launch_dynamo_prefill "$P_NODE" "$PRIMARY_IP" "true"
bl_launch_dynamo_decode "$D_NODE" "$PRIMARY_IP"

BL_DECODE_FLAGS="$BL_DECODE_FLAGS_SAVED"

echo "Waiting for Dynamo frontend..."
bl_wait_server "$P_NODE" 9000 600 "/health" "healthy" || exit 1
echo "Waiting 120s for workers..."
sleep 120
bl_sanity_test "$P_NODE" 9000 30 || exit 1

_check_bootstrap "dynamo"

$BL_SSH "$P_NODE" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null || true
_bench "dynamo_fixed_c${CONC}" 9000
_parse_decode_log "dynamo_fixed"

bl_cleanup "$BL_CONTAINER" "$P_NODE" "$D_NODE"
sleep 10

# ═══ Run B: SGLang native ═══
echo ""
echo "══════════════════════════════════════════════════"
echo "  Run B: SGLang native (sglang_router)"
echo "══════════════════════════════════════════════════"

for node in "$P_NODE" "$D_NODE"; do bl_start_container "$node"; done

BL_DECODE_FLAGS_SAVED="$BL_DECODE_FLAGS"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS --log-level info --decode-log-interval 10"

bl_launch_sglang_prefill "$P_NODE"
bl_launch_sglang_decode "$D_NODE"

BL_DECODE_FLAGS="$BL_DECODE_FLAGS_SAVED"

echo "Waiting for SGLang servers..."
bl_wait_server "$P_NODE" 8000 600 || exit 1
bl_wait_server "$D_NODE" 8000 600 || exit 1

PIP=$(bl_get_ip "$P_NODE")
DIP=$(bl_get_ip "$D_NODE")
bl_launch_sglang_router "$P_NODE" "$PIP" "--decode" "$DIP" || exit 1

bl_sanity_test "$P_NODE" 30000 30 || exit 1

$BL_SSH "$P_NODE" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null || true
_bench "sglang_native_c${CONC}" 30000
_parse_decode_log "sglang_native"

bl_cleanup "$BL_CONTAINER" "$P_NODE" "$D_NODE"

# ═══ Summary ═══
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  RESULTS                                                 ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "  See benchmark output above for throughput comparison."
echo "  Key metrics: Output token throughput, Mean TPOT, running-req"
echo ""
echo "  If Dynamo running-req >> 4 (was 4 before fix): bootstrap fix works"
echo "  If Dynamo throughput >= SGLang native: goal achieved"
