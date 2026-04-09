#!/usr/bin/env bash
# Benchmark Kimi-K2.5-MXFP4 on MI355X with Dynamo (SGLang backend) vs vLLM baseline.
#
# Usage:
#   bash bench_kimik25_fp4.sh [--framework dynamo|vllm|both] [--node chi2863]
#
# Default: dynamo on chi2863, TP=4, ISL=1024, OSL=1024, c=4,16,64

set -euo pipefail

FRAMEWORK="${1:---framework}"
[[ "$FRAMEWORK" == "--framework" ]] && { FRAMEWORK="${2:-dynamo}"; } || true
NODE="${3:-chi2863}"
SSH="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10"
CONTAINER="kimi-bench"
MODEL_HOST="/mnt/vast/john/huggingface"
MODEL_NAME="Kimi-K2.5-MXFP4"
MODEL="/models/${MODEL_NAME}"
WORKSPACE="/mnt/vast/john/rocm-dynamo"
RESULTS_DIR="${WORKSPACE}/dynamo/docs/kimik25_bench_results"
TP=4
ISL=1024
OSL=1024
CONCURRENCIES="4 16 64"
DYNAMO_IMG="amdprimus/dynamo-rocm-sglang:latest"
VLLM_IMG="vllm/vllm-openai-rocm:v0.18.0"

mkdir -p "$RESULTS_DIR"

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║  Kimi-K2.5-MXFP4 Benchmark on MI355X                    ║"
echo "╠═══════════════════════════════════════════════════════════╣"
echo "║  Framework:    $FRAMEWORK"
echo "║  Node:         $NODE"
echo "║  TP:           $TP"
echo "║  ISL/OSL:      ${ISL}/${OSL}"
echo "║  Concurrency:  $CONCURRENCIES"
echo "╚═══════════════════════════════════════════════════════════╝"

cleanup() {
    echo "Cleaning up container $CONTAINER on $NODE..."
    $SSH "$NODE" "docker rm -f $CONTAINER 2>/dev/null" 2>/dev/null || true
}

wait_for_server() {
    local port=$1 timeout=${2:-600} pattern=${3:-"model"}
    echo "  Waiting for server on port $port (timeout=${timeout}s)..."
    for i in $(seq 1 "$timeout"); do
        if $SSH "$NODE" "docker exec $CONTAINER curl -s -m 5 http://localhost:${port}/v1/models 2>/dev/null | grep -qi '$pattern'" 2>/dev/null; then
            echo "  Server READY on port $port (${i}s)"
            return 0
        fi
        [[ $((i % 30)) -eq 0 ]] && echo "    ... ${i}s elapsed"
        sleep 1
    done
    echo "  ERROR: Server not ready after ${timeout}s"
    echo "  Last 50 lines of server log:"
    $SSH "$NODE" "docker exec $CONTAINER tail -50 /tmp/server.log 2>/dev/null" 2>/dev/null || true
    return 1
}

run_bench() {
    local tag=$1 port=$2 backend=$3
    for conc in $CONCURRENCIES; do
        local num_prompts=$((conc * 10))
        local warmups=$((conc * 2))
        local fname="${tag}_isl${ISL}_osl${OSL}_tp${TP}_c${conc}"
        echo ">>> [$fname] c=$conc n=$num_prompts warmup=$warmups"
        $SSH "$NODE" "docker exec $CONTAINER python3 \
            /workspace/dynamo/InferenceX/utils/bench_serving/benchmark_serving.py \
            --backend $backend \
            --base-url http://0.0.0.0:${port} \
            --model $MODEL \
            --dataset-name random \
            --random-input-len $ISL --random-output-len $OSL \
            --random-range-ratio 0.8 \
            --num-prompts $num_prompts \
            --max-concurrency $conc \
            --request-rate inf \
            --ignore-eos --save-result \
            --num-warmups $warmups \
            --percentile-metrics ttft,tpot,itl,e2el \
            --result-dir /workspace/dynamo/docs/kimik25_bench_results \
            --result-filename $fname" 2>/dev/null
        echo ""
    done
}

# ── Run Dynamo (SGLang backend) ──
run_dynamo() {
    echo ""
    echo "══════════════════════════════════════════════════"
    echo "  Starting Dynamo (SGLang backend) with TP=$TP"
    echo "══════════════════════════════════════════════════"

    cleanup

    # Start container
    $SSH "$NODE" "docker run -d --name $CONTAINER \
        --network=host --privileged \
        --device=/dev/kfd --device=/dev/dri \
        --group-add video --shm-size 256G --ipc=host \
        -v ${WORKSPACE}:/workspace -v ${MODEL_HOST}:/models \
        -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
        -e SGLANG_USE_AITER=1 \
        -e ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
        -e SGLANG_AITER_MLA_PERSIST=False \
        -e RCCL_MSCCL_ENABLE=0 \
        $DYNAMO_IMG tail -f /dev/null" 2>/dev/null
    echo "  Container started"

    # Start etcd + NATS + frontend
    $SSH "$NODE" "docker exec -d $CONTAINER bash -c '
MY_IP=\$(ip route get 1.1.1.1 | awk \"/src/ {print \\\$7}\")
rm -rf /tmp/default.etcd
etcd --listen-client-urls http://0.0.0.0:2379 --advertise-client-urls http://\${MY_IP}:2379 > /tmp/etcd.log 2>&1 &
nats-server -p 4222 -js --client_advertise \${MY_IP}:4222 > /tmp/nats.log 2>&1 &
sleep 3
export ETCD_ENDPOINTS=http://\${MY_IP}:2379
export NATS_SERVER=nats://\${MY_IP}:4222
python3 -m dynamo.frontend --http-port 8000 --router-mode round-robin > /tmp/frontend.log 2>&1 &
sleep 2
echo \"Infrastructure started\"
'" 2>/dev/null
    echo "  Infrastructure (etcd + NATS + frontend) started"

    # Start Dynamo SGLang worker with TP=4
    $SSH "$NODE" "docker exec -d $CONTAINER bash -c '
MY_IP=\$(ip route get 1.1.1.1 | awk \"/src/ {print \\\$7}\")
export ETCD_ENDPOINTS=http://\${MY_IP}:2379
export NATS_SERVER=nats://\${MY_IP}:4222
export GLOO_SOCKET_IFNAME=\$(ip route | grep \"^default\" | awk \"{print \\\$5}\" | head -1)
export NCCL_SOCKET_IFNAME=\$GLOO_SOCKET_IFNAME
python3 -m dynamo.sglang \
    --model-path $MODEL \
    --tp-size $TP \
    --trust-remote-code \
    --quantization quark \
    --chunked-prefill-size 196608 \
    --mem-fraction-static 0.8 \
    --disable-radix-cache \
    --num-continuous-decode-steps 4 \
    --max-prefill-tokens 196608 \
    --cuda-graph-max-bs 128 \
    --attention-backend aiter \
    --kv-cache-dtype fp8_e4m3 \
    --enable-aiter-allreduce-fusion \
    > /tmp/server.log 2>&1
'" 2>/dev/null
    echo "  Dynamo SGLang worker (TP=$TP) launching..."

    wait_for_server 8000 900 || { echo "Dynamo failed to start"; cleanup; return 1; }

    run_bench "dynamo_kimik25_fp4" 8000 "openai"
    cleanup
}

# ── Run vLLM baseline ──
run_vllm() {
    echo ""
    echo "══════════════════════════════════════════════════"
    echo "  Starting vLLM baseline with TP=$TP"
    echo "══════════════════════════════════════════════════"

    cleanup

    # Check if vLLM image exists, pull if needed
    $SSH "$NODE" "docker image inspect $VLLM_IMG > /dev/null 2>&1" 2>/dev/null || {
        echo "  Pulling vLLM image (this may take a while)..."
        $SSH "$NODE" "docker pull $VLLM_IMG" 2>/dev/null
    }

    $SSH "$NODE" "docker run -d --name $CONTAINER \
        --network=host --privileged \
        --device=/dev/kfd --device=/dev/dri \
        --group-add video --shm-size 256G --ipc=host \
        -v ${WORKSPACE}:/workspace -v ${MODEL_HOST}:/models \
        -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
        -e VLLM_ROCM_USE_AITER=1 \
        -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
        $VLLM_IMG tail -f /dev/null" 2>/dev/null
    echo "  Container started"

    # Install amd-quark (required for MXFP4)
    echo "  Installing amd-quark for MXFP4 support..."
    $SSH "$NODE" "docker exec $CONTAINER pip install amd-quark 2>/dev/null" 2>/dev/null

    # Disable AITER RMSNorm for TP < 8
    local rmsnorm_env=""
    [[ $TP -lt 8 ]] && rmsnorm_env="export VLLM_ROCM_USE_AITER_RMSNORM=0"

    # Start vLLM server
    $SSH "$NODE" "docker exec -d $CONTAINER bash -c '
$rmsnorm_env
vllm serve $MODEL --port 8000 \
    --tensor-parallel-size=$TP \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --block-size=1 \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --mm-encoder-tp-mode data \
    > /tmp/server.log 2>&1
'" 2>/dev/null
    echo "  vLLM server (TP=$TP) launching..."

    wait_for_server 8000 900 || { echo "vLLM failed to start"; cleanup; return 1; }

    run_bench "vllm_kimik25_fp4" 8000 "vllm"
    cleanup
}

# ── Execute ──
case "${FRAMEWORK}" in
    dynamo) run_dynamo ;;
    vllm)   run_vllm ;;
    both)   run_vllm; run_dynamo ;;
    *)      echo "Unknown framework: $FRAMEWORK"; exit 1 ;;
esac

echo ""
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║  RESULTS                                                  ║"
echo "╚═══════════════════════════════════════════════════════════╝"
ls -la "$RESULTS_DIR"/ 2>/dev/null || echo "(no results yet)"
