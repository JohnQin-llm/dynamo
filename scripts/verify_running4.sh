#!/usr/bin/env bash
# Quick verification: what actually causes running=4 on EP8+DPA?
#
# Uses 2 nodes: 1 prefill + 1 decode (1P1D). Runs 3 experiments:
#   EXP1: Check actual load_balance_method on running prefill worker
#   EXP2: Short Dynamo benchmark with pending_reqs logging
#   EXP3: A/B test: follow_bootstrap_room vs round_robin
#
# Usage:
#   bash verify_running4.sh chi2882 chi2895
#
# Requires: nodes in deepep-a66 partition, /models/DeepSeek-R1-0528 available

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/benchmark_lib.sh"

PREFILL_NODE="${1:?Usage: $0 <prefill_node> <decode_node>}"
DECODE_NODE="${2:?Usage: $0 <prefill_node> <decode_node>}"
PRIMARY_IP=$(bl_get_ip "$PREFILL_NODE")

bl_load_config --model DeepSeek-R1-0528 --prefill-tp 8 --decode-tp 8 --ep --dp

CONC=64
ISL=1024
OSL=256
NUM_PROMPTS=256
WARMUPS=32

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  verify_running4: 3 experiments to isolate running=4 cause  ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  Prefill: $PREFILL_NODE ($PRIMARY_IP)"
echo "║  Decode:  $DECODE_NODE"
echo "║  Config:  EP8+DPA, c=$CONC, ISL=$ISL, OSL=$OSL"
echo "╚══════════════════════════════════════════════════════════════╝"

_cleanup() {
    bl_cleanup "$BL_CONTAINER" "$PREFILL_NODE" "$DECODE_NODE"
}
trap _cleanup EXIT

_launch_dynamo() {
    local extra_prefill_flags="${1:-}"
    local extra_decode_flags="${2:-}"

    for node in "$PREFILL_NODE" "$DECODE_NODE"; do
        bl_start_container "$node"
    done

    local saved_pf="$BL_PREFILL_FLAGS"
    local saved_df="$BL_DECODE_FLAGS"
    BL_PREFILL_FLAGS="$BL_PREFILL_FLAGS $extra_prefill_flags"
    BL_DECODE_FLAGS="$BL_DECODE_FLAGS $extra_decode_flags --log-level info --decode-log-interval 10"

    bl_launch_dynamo_prefill "$PREFILL_NODE" "$PRIMARY_IP" "true"
    bl_launch_dynamo_decode "$DECODE_NODE" "$PRIMARY_IP"

    BL_PREFILL_FLAGS="$saved_pf"
    BL_DECODE_FLAGS="$saved_df"

    echo "Waiting for Dynamo frontend on port 9000..."
    bl_wait_server "$PREFILL_NODE" 9000 600 "/health" "healthy" || return 1
    echo "  Waiting 90s for decode workers to register..."
    sleep 90
    bl_sanity_test "$PREFILL_NODE" 9000 || return 1
}

_run_short_bench() {
    local tag=$1 port=${2:-9000}
    $BL_SSH "$PREFILL_NODE" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null || true
    echo ">>> [$tag] c=$CONC ISL=$ISL OSL=$OSL ($NUM_PROMPTS prompts, $WARMUPS warmup)"
    $BL_SSH "$PREFILL_NODE" "docker exec $BL_CONTAINER python3 $BL_BENCH_SCRIPT \
        --backend vllm \
        --base-url http://0.0.0.0:${port} \
        --model $BL_MODEL \
        --dataset-name random \
        --random-input-len $ISL --random-output-len $OSL \
        --random-range-ratio $BL_RANDOM_RANGE_RATIO \
        --num-prompts $NUM_PROMPTS \
        --max-concurrency $CONC \
        --request-rate inf \
        --ignore-eos --save-result \
        --num-warmups $WARMUPS \
        --percentile-metrics ttft,tpot,itl,e2el \
        --result-dir $BL_RESULTS_DIR \
        --result-filename $tag" 2>/dev/null
}

_collect_and_parse() {
    local tag=$1
    local logfile="/tmp/verify_${tag}_decode.log"
    $BL_SSH "$DECODE_NODE" "docker exec $BL_CONTAINER cat /tmp/decode.log 2>/dev/null" > "$logfile" 2>/dev/null || true
    local lines=$(wc -l < "$logfile")
    echo "  Decode log: $logfile ($lines lines)"

    python3 -c "
import re, sys
lines = open('$logfile').readlines()
running_vals, transfer_vals, pending_vals = [], [], []
for line in lines:
    if 'Decode batch' not in line:
        continue
    m_run = re.search(r'#running-req:\s*(\d+)', line)
    m_xfer = re.search(r'#transfer-req:\s*(\d+)', line)
    m_pending = re.search(r'#pending-req:\s*(\d+)', line)
    if m_run: running_vals.append(int(m_run.group(1)))
    if m_xfer: transfer_vals.append(int(m_xfer.group(1)))
    if m_pending: pending_vals.append(int(m_pending.group(1)))

n = len(running_vals)
if n == 0:
    print('  No decode batch lines found')
    sys.exit(0)

# Skip first 10% warmup
skip = n // 10
r = running_vals[skip:]
x = transfer_vals[skip:] if transfer_vals else [0]*len(r)
p = pending_vals[skip:] if pending_vals else None

print(f'  Decode batch samples: {n} (using {len(r)} after warmup)')
print(f'  #running-req:  mean={sum(r)/len(r):.1f}  max={max(r)}  p50={sorted(r)[len(r)//2]}')
if x:
    print(f'  #transfer-req: mean={sum(x)/len(x):.1f}  max={max(x)}  p50={sorted(x)[len(x)//2]}')
if p:
    print(f'  #pending-req:  mean={sum(p)/len(p):.1f}  max={max(p)}  p50={sorted(p)[len(p)//2]}')
else:
    print(f'  #pending-req:  (not logged — see EXP2 for patch)')
" 2>/dev/null || echo "  (parse failed)"
}


# ═══════════════════════════════════════════════════════════════════
# EXP 1: Check actual load_balance_method on running workers
# ═══════════════════════════════════════════════════════════════════

echo ""
echo "══════════════════════════════════════════════════"
echo "  EXP 1: Check actual load_balance_method"
echo "══════════════════════════════════════════════════"

_launch_dynamo "" "" || { echo "FAILED to launch"; exit 1; }

echo ""
echo "--- Prefill worker cmdline ---"
$BL_SSH "$PREFILL_NODE" "docker exec $BL_CONTAINER bash -c '
ps aux | grep \"dynamo.sglang\" | grep -v grep | head -1 | sed \"s/.*python3/python3/\"
'" 2>/dev/null

echo ""
echo "--- Checking load_balance_method in prefill cmdline ---"
LBM=$($BL_SSH "$PREFILL_NODE" "docker exec $BL_CONTAINER bash -c '
ps aux | grep \"dynamo.sglang\" | grep -v grep | head -1
'" 2>/dev/null)

if echo "$LBM" | grep -q "load-balance-method"; then
    METHOD=$(echo "$LBM" | grep -oP '(?<=load-balance-method\s)\S+')
    echo "  load-balance-method found in cmdline: $METHOD"
else
    echo "  load-balance-method NOT in cmdline (defaults to 'auto')"
    echo "  SGLang auto → prefill mode → follow_bootstrap_room"
    echo "  THIS CONFIRMS: round_robin from models.yaml is NOT reaching the worker"
fi

echo ""
echo "--- Decode worker cmdline ---"
$BL_SSH "$DECODE_NODE" "docker exec $BL_CONTAINER bash -c '
ps aux | grep \"dynamo.sglang\" | grep -v grep | head -1 | sed \"s/.*python3/python3/\"
'" 2>/dev/null

echo ""
echo "--- Checking follow_bootstrap_room via bootstrap server ---"
BOOTSTRAP_PORT=$($BL_SSH "$DECODE_NODE" "docker exec $BL_CONTAINER bash -c '
ps aux | grep \"dynamo.sglang\" | grep -v grep | head -1
'" 2>/dev/null | grep -oP '(?<=disaggregation-bootstrap-port\s)\d+' || echo "8998")

PREFILL_BOOTSTRAP="${PRIMARY_IP}:${BOOTSTRAP_PORT}"
echo "  Bootstrap server: $PREFILL_BOOTSTRAP"
echo "  Querying PrefillServerInfo..."

$BL_SSH "$DECODE_NODE" "docker exec $BL_CONTAINER python3 -c \"
import requests, json
try:
    r = requests.get('http://${PREFILL_BOOTSTRAP}/route', params={'attn_dp_rank': -1, 'dp_size': -1}, timeout=10)
    if r.status_code == 200:
        info = r.json()
        print(f'  follow_bootstrap_room = {info.get(\"follow_bootstrap_room\", \"N/A\")}')
        print(f'  dp_size = {info.get(\"dp_size\", \"N/A\")}')
    else:
        print(f'  Bootstrap query failed: {r.status_code} {r.text[:200]}')
except Exception as e:
    print(f'  Bootstrap query error: {e}')
\"" 2>/dev/null || echo "  (query failed — bootstrap may not be ready)"

echo ""
echo "═══ EXP 1 RESULT ═══"
echo "  If follow_bootstrap_room=True: confirms bootstrap_room%dp_size mismatch theory"
echo "  If follow_bootstrap_room=False: round_robin is active, issue is elsewhere"

# Run a quick benchmark with this config to get baseline running-req
echo ""
echo "--- Baseline benchmark (unmodified Dynamo) ---"
_run_short_bench "exp1_baseline" 9000
_collect_and_parse "exp1_baseline"

_cleanup


# ═══════════════════════════════════════════════════════════════════
# EXP 2: A/B test — force round_robin on prefill
# ═══════════════════════════════════════════════════════════════════

echo ""
echo "══════════════════════════════════════════════════"
echo "  EXP 2: Force --load-balance-method round_robin"
echo "══════════════════════════════════════════════════"

_launch_dynamo "--load-balance-method round_robin" "" || { echo "FAILED to launch"; exit 1; }

echo ""
echo "--- Verifying round_robin in cmdline ---"
$BL_SSH "$PREFILL_NODE" "docker exec $BL_CONTAINER bash -c '
ps aux | grep \"dynamo.sglang\" | grep -v grep | head -1
'" 2>/dev/null | grep -oP 'load-balance-method\s\S+' || echo "  (not found)"

echo ""
echo "--- Querying bootstrap follow_bootstrap_room ---"
$BL_SSH "$DECODE_NODE" "docker exec $BL_CONTAINER python3 -c \"
import requests
try:
    r = requests.get('http://${PREFILL_BOOTSTRAP}/route', params={'attn_dp_rank': -1, 'dp_size': -1}, timeout=10)
    if r.status_code == 200:
        info = r.json()
        print(f'  follow_bootstrap_room = {info.get(\"follow_bootstrap_room\", \"N/A\")}')
    else:
        print(f'  Failed: {r.status_code}')
except Exception as e:
    print(f'  Error: {e}')
\"" 2>/dev/null || echo "  (query failed)"

echo ""
echo "--- Benchmark with round_robin ---"
_run_short_bench "exp2_round_robin" 9000
_collect_and_parse "exp2_round_robin"

_cleanup


# ═══════════════════════════════════════════════════════════════════
# EXP 3: Force follow_bootstrap_room (confirm it reproduces running=4)
# ═══════════════════════════════════════════════════════════════════

echo ""
echo "══════════════════════════════════════════════════"
echo "  EXP 3: Force --load-balance-method follow_bootstrap_room"
echo "══════════════════════════════════════════════════"

_launch_dynamo "--load-balance-method follow_bootstrap_room" "" || { echo "FAILED to launch"; exit 1; }

echo ""
echo "--- Benchmark with follow_bootstrap_room ---"
_run_short_bench "exp3_follow_room" 9000
_collect_and_parse "exp3_follow_room"

_cleanup


# ═══════════════════════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════════════════════

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  RESULTS SUMMARY                                            ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "  EXP1 (baseline):            see above for running-req mean"
echo "  EXP2 (force round_robin):   see above for running-req mean"
echo "  EXP3 (force follow_room):   see above for running-req mean"
echo ""
echo "  Interpretation:"
echo "    EXP1≈4, EXP2>>4, EXP3≈4 → follow_bootstrap_room is default, round_robin fixes it"
echo "    EXP1≈4, EXP2≈4, EXP3≈4  → load_balance_method is NOT the cause"
echo "    EXP1>>4                  → baseline already fixed (disagg_hint working)"
echo ""
echo "  Raw logs in /tmp/verify_exp*_decode.log"
