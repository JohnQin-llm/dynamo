#!/usr/bin/env bash
# Concurrency sweep: Dynamo (with Rust fix) vs SGLang native
# c=4,16,32,64,128 — same ISL/OSL/model for all
#
# Usage: bash bench_sweep.sh chi2863 chi2870

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/benchmark_lib.sh"

P="${1:?Usage: $0 <prefill> <decode>}"
D="${2:?Usage: $0 <prefill> <decode>}"
PRIMARY_IP=$(bl_get_ip "$P")

bl_load_config --model DeepSeek-R1-0528 --prefill-tp 8 --decode-tp 8 --ep --dp

ISL=1024
OSL=256
CONCS="4 16 32 64 128"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  Concurrency Sweep: Dynamo (Rust fix) vs SGLang native       ║"
echo "║  P=$P D=$D  ISL=$ISL OSL=$OSL  c=$CONCS           "
echo "╚═══════════════════════════════════════════════════════════════╝"

_bench() {
    local tag=$1 port=$2 conc=$3
    local num=$((conc * 10))
    local warmups=$((conc * 2))
    [[ $warmups -gt 256 ]] && warmups=256
    [[ $num -lt 64 ]] && num=64
    echo ">>> [$tag] c=$conc ISL=$ISL OSL=$OSL ($num prompts, $warmups warmup)"
    $BL_SSH "$P" "docker exec $BL_CONTAINER python3 $BL_BENCH_SCRIPT \
        --backend vllm --base-url http://0.0.0.0:${port} --model $BL_MODEL \
        --dataset-name random --random-input-len $ISL --random-output-len $OSL \
        --random-range-ratio $BL_RANDOM_RANGE_RATIO \
        --num-prompts $num --max-concurrency $conc --request-rate inf \
        --ignore-eos --num-warmups $warmups \
        --percentile-metrics ttft,tpot,itl,e2el \
        --result-dir $BL_RESULTS_DIR --result-filename $tag --save-result" 2>/dev/null
}

_collect_stats() {
    local tag=$1
    $BL_SSH "$D" "docker exec $BL_CONTAINER cat /tmp/decode.log 2>/dev/null" > /tmp/sweep_${tag}.log 2>/dev/null || true
    python3 -c "
import re, statistics
lines = open('/tmp/sweep_${tag}.log').readlines()
r=[int(m.group(1)) for l in lines if 'Decode batch' in l for m in [re.search(r'#running-req:\s*(\d+)',l)] if m]
x=[int(m.group(1)) for l in lines if 'Decode batch' in l for m in [re.search(r'#transfer-req:\s*(\d+)',l)] if m]
t=[float(m.group(1)) for l in lines if 'Decode batch' in l for m in [re.search(r'gen throughput.*?:\s*([\d.]+)',l)] if m]
n=len(r)
if n<5: print('  (insufficient data)')
else:
    skip=n//5; r2=r[skip:]; x2=x[skip:] if x else []; t2=t[skip:] if t else []
    print(f'  running={statistics.mean(r2):.1f} transfer={statistics.mean(x2):.1f} tput/rank={statistics.mean(t2):.1f}')
" 2>/dev/null || echo "  (parse error)"
}

_rebuild_rust() {
    local node=$1
    echo "  Rebuilding Rust binary on $node (~3min)..."
    $BL_SSH "$node" "docker exec $BL_CONTAINER bash -c '
cd /opt/dynamo
cp -r /workspace/dynamo/lib/llm /opt/dynamo/lib/llm
cp -r /workspace/dynamo/lib/bindings /opt/dynamo/lib/bindings
cp -r /workspace/dynamo/lib/runtime /opt/dynamo/lib/runtime
cp -r /workspace/dynamo/lib/memory /opt/dynamo/lib/memory
cp /workspace/dynamo/components/src/dynamo/sglang/args.py /opt/dynamo/components/src/dynamo/sglang/args.py
cp /workspace/dynamo/components/src/dynamo/sglang/init_llm.py /opt/dynamo/components/src/dynamo/sglang/init_llm.py
cp /workspace/dynamo/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py /opt/dynamo/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py
export LIBCLANG_PATH=/opt/rocm/lib/llvm/lib
export BINDGEN_EXTRA_CLANG_ARGS=\"-I\$(find /usr/lib/gcc -name stdbool.h | head -1 | xargs dirname)\"
export VIRTUAL_ENV=/opt/venv
cd lib/bindings/python
NIXL_PREFIX=/opt/rocm/rixl maturin build --release --features \"kv-indexer,kv-indexer-runtime\" --out /tmp/dist 2>&1 | tail -5
pip install --force-reinstall /tmp/dist/ai_dynamo_runtime*.whl 2>&1 | tail -3
rm -rf /tmp/dist
echo \"Rust rebuild done\"
'" 2>/dev/null
}

# ═══ Phase 1: Build containers with Rust fix ═══
echo ""
echo "══ Phase 1: Build containers ══"

for node in "$P" "$D"; do bl_start_container "$node"; done

for node in "$P" "$D"; do
    _rebuild_rust "$node"
done

# ═══ Phase 2: Dynamo sweep ═══
echo ""
echo "══ Phase 2: Dynamo concurrency sweep ══"

BL_DECODE_FLAGS_SAVED="$BL_DECODE_FLAGS"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS --log-level info --decode-log-interval 10"
bl_launch_dynamo_prefill "$P" "$PRIMARY_IP" "true"
bl_launch_dynamo_decode "$D" "$PRIMARY_IP"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS_SAVED"

echo "Waiting for frontend..."
bl_wait_server "$P" 9000 600 "/health" "healthy" || exit 1
echo "Waiting 120s for workers..."
sleep 120
bl_sanity_test "$P" 9000 30 || exit 1

$BL_SSH "$P" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null

echo ""
echo "--- Dynamo results ---"
for c in $CONCS; do
    # Clear decode log between runs
    $BL_SSH "$D" "docker exec $BL_CONTAINER bash -c 'echo > /tmp/decode.log'" 2>/dev/null
    sleep 5
    _bench "dynamo_c${c}" 9000 "$c"
    _collect_stats "dynamo_c${c}"
    echo ""
done

bl_cleanup "$BL_CONTAINER" "$P" "$D"
sleep 10

# ═══ Phase 3: SGLang native sweep ═══
echo ""
echo "══ Phase 3: SGLang native concurrency sweep ══"

for node in "$P" "$D"; do bl_start_container "$node"; done

BL_DECODE_FLAGS_SAVED="$BL_DECODE_FLAGS"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS --log-level info --decode-log-interval 10"
bl_launch_sglang_prefill "$P"
bl_launch_sglang_decode "$D"
BL_DECODE_FLAGS="$BL_DECODE_FLAGS_SAVED"

echo "Waiting for servers..."
bl_wait_server "$P" 8000 600 || exit 1
bl_wait_server "$D" 8000 600 || exit 1

PIP=$(bl_get_ip "$P")
DIP=$(bl_get_ip "$D")
bl_launch_sglang_router "$P" "$PIP" "--decode" "$DIP" || exit 1
bl_sanity_test "$P" 30000 30 || exit 1

$BL_SSH "$P" "docker exec $BL_CONTAINER mkdir -p $BL_RESULTS_DIR" 2>/dev/null

echo ""
echo "--- SGLang results ---"
for c in $CONCS; do
    $BL_SSH "$D" "docker exec $BL_CONTAINER bash -c 'echo > /tmp/decode.log'" 2>/dev/null
    sleep 5
    _bench "sglang_c${c}" 30000 "$c"
    _collect_stats "sglang_c${c}"
    echo ""
done

bl_cleanup "$BL_CONTAINER" "$P" "$D"

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  SWEEP COMPLETE                                              ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
