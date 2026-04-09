#!/usr/bin/env bash
# GLM-5-FP8 Dynamo Disaggregated Serving (1P1D)
#
# Uses dynamo.sglang + dynamo.frontend (not sglang_router).
# Dynamo handles KV transfer routing via etcd service discovery — no manual IP config.
#
# Usage:
#   bash run_glm5_dynamo.sh <prefill_node> <decode_node> [conc_list]
#
# Example:
#   bash run_glm5_dynamo.sh chi2868 chi2870 "4 8 16 32 64"
#
# Prerequisites:
#   - Both nodes allocated via salloc (deepep-a66 partition, 8x MI355X each)
#   - VAST mounted at /mnt/vast/john on both nodes
#   - GLM-5-FP8 model at /mnt/vast/john/huggingface/GLM-5-FP8
#   - Dynamo wheel at /mnt/vast/john/rocm-dynamo/dynamo/ai_dynamo_runtime-*.whl
#
# Validated on:
#   - chi2868 (prefill) + chi2870 (decode), 2026-04-07
#   - rocm/sgl-dev:v0.5.10rc0-rocm720-mi35x-20260407

set -euo pipefail

P_NODE="${1:?Usage: $0 <prefill_node> <decode_node> [conc_list]}"
D_NODE="${2:?Usage: $0 <prefill_node> <decode_node> [conc_list]}"
CONC_LIST="${3:-4 8 16 32 64}"

IMAGE="${IMAGE:-rocm/sgl-dev:v0.5.10rc0-rocm720-mi35x-20260407}"
# Pre-built image with all patches: john132/tas:sglang-0.5.10rc0-dynamo-glm5-rocm720-mi35x-20260407
MODEL="/models/GLM-5-FP8"
TP=4
FRONTEND_PORT=9000
IBDEVS="ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7"
SSH="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10"
WORKSPACE="/mnt/vast/john/rocm-dynamo"
MODEL_HOST="/mnt/vast/john/huggingface"

ETCD_VER="v3.5.21"
NATS_VER="v2.10.28"
DYNAMO_WHEEL="/workspace/dynamo/ai_dynamo_runtime-1.0.0-cp310-abi3-manylinux_2_35_x86_64.whl"

# ── Auto-detect management IPs ──
get_mgmt_ip() {
    $SSH "$1" "ip route get 1.1.1.1 | awk '/src/ {print \$7}'" 2>/dev/null
}

P_IP=$(get_mgmt_ip "$P_NODE")
D_IP=$(get_mgmt_ip "$D_NODE")

[ -z "$P_IP" ] && { echo "ERROR: Cannot get IP for $P_NODE"; exit 1; }
[ -z "$D_IP" ] && { echo "ERROR: Cannot get IP for $D_NODE"; exit 1; }

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║  GLM-5-FP8 Dynamo Disaggregated Serving (1P1D)           ║"
echo "╠═══════════════════════════════════════════════════════════╣"
echo "║  Prefill: $P_NODE ($P_IP) — TP=$TP GPU 0-3"
echo "║  Decode:  $D_NODE ($D_IP) — TP=$TP GPU 0-3"
echo "║  Transfer: MoRI RDMA ($IBDEVS)"
echo "║  Framework: Dynamo (etcd + nats + dynamo.frontend)"
echo "║  Image: $IMAGE"
echo "║  Concurrency: $CONC_LIST"
echo "╚═══════════════════════════════════════════════════════════╝"

# ── MoRI env vars (aligned with InferenceX env.sh) ──
# NOTE: PYTHONPATH must include /sgl-workspace/sglang/python FIRST so that
# sglang's __init__.py is found (exports sgl.Engine). Without this, Python
# resolves sglang as a namespace package from /sgl-workspace/sglang/ which
# has no __init__.py, breaking `import sglang as sgl; sgl.Engine`.
MORI_ENV="\
-e PYTHONPATH=/sgl-workspace/sglang/python:/sgl-workspace/aiter \
-e SGLANG_USE_AITER=1 \
-e RCCL_MSCCL_ENABLE=0 \
-e SGLANG_ROCM_FUSED_DECODE_MLA=0 \
-e ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
-e SAFETENSORS_FAST_GPU=1 \
-e SGLANG_AITER_MLA_PERSIST=False \
-e MORI_SHMEM_MODE=ISOLATION \
-e MORI_EP_LAUNCH_CONFIG_MODE=AUTO \
-e MORI_IO_QP_MAX_SEND_WR=16384 \
-e MORI_IO_QP_MAX_CQE=32768 \
-e MORI_IO_QP_MAX_SGE=4 \
-e MORI_MAX_DISPATCH_TOKENS_PREFILL=16384 \
-e MORI_MAX_DISPATCH_TOKENS_DECODE=160 \
-e SGLANG_MORI_FP8_DISP=True \
-e SGLANG_MORI_FP4_DISP=False \
-e SGLANG_MORI_FP8_COMB=False \
-e SGLANG_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD=320 \
-e MORI_APP_LOG_LEVEL=INFO \
-e MORI_RDMA_TC=96 \
-e SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200 \
-e SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200 \
-e NCCL_IB_HCA=$IBDEVS \
-e HIP_VISIBLE_DEVICES=0,1,2,3"

# ── Step 1: Clean + Start containers ──
echo ""
echo ">>> Step 1: Starting containers on both nodes..."
for NODE in "$P_NODE" "$D_NODE"; do
    CONT=$([ "$NODE" = "$P_NODE" ] && echo "glm5-prefill" || echo "glm5-decode")
    $SSH "$NODE" "docker rm -f $CONT 2>/dev/null; \
    docker run -d --name $CONT \
        --network=host --privileged \
        --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband \
        --group-add video --shm-size 256G --ipc=host \
        -v ${MODEL_HOST}:/models \
        -v ${WORKSPACE}:/workspace \
        -v /usr/lib/x86_64-linux-gnu:/host_libs:ro \
        $MORI_ENV \
        $IMAGE tail -f /dev/null" 2>/dev/null
    echo "  $NODE ($CONT): container started"
done

# ── Step 2: Install Dynamo components (etcd, nats, dynamo wheel+package) ──
echo ""
echo ">>> Step 2: Installing Dynamo components (etcd, nats, dynamo wheel)..."
INSTALL_SCRIPT='
set -e
# etcd
if ! command -v etcd &>/dev/null; then
    wget -q https://github.com/etcd-io/etcd/releases/download/'"$ETCD_VER"'/etcd-'"$ETCD_VER"'-linux-amd64.tar.gz -O /tmp/etcd.tar.gz
    mkdir -p /usr/local/bin/etcd-dir
    tar -xf /tmp/etcd.tar.gz -C /usr/local/bin/etcd-dir --strip-components=1
    ln -sf /usr/local/bin/etcd-dir/etcd /usr/local/bin/etcd
    ln -sf /usr/local/bin/etcd-dir/etcdctl /usr/local/bin/etcdctl
    rm /tmp/etcd.tar.gz
    echo "  etcd installed"
else
    echo "  etcd already present"
fi
# nats-server
if ! command -v nats-server &>/dev/null; then
    wget -q https://github.com/nats-io/nats-server/releases/download/'"$NATS_VER"'/nats-server-'"$NATS_VER"'-amd64.deb -O /tmp/nats.deb
    dpkg -i /tmp/nats.deb
    rm /tmp/nats.deb
    echo "  nats-server installed"
else
    echo "  nats-server already present"
fi
# Dynamo runtime wheel + package
pip install --quiet '"$DYNAMO_WHEEL"' 2>&1 | tail -1
pip install --quiet --no-deps /workspace/dynamo/ 2>&1 | tail -1
python3 -c "from dynamo.llm import ModelType; print(\"  dynamo package OK\")"
'

for NODE in "$P_NODE" "$D_NODE"; do
    CONT=$([ "$NODE" = "$P_NODE" ] && echo "glm5-prefill" || echo "glm5-decode")
    echo "  Installing on $NODE ($CONT)..."
    $SSH "$NODE" "docker exec $CONT bash -c '$INSTALL_SCRIPT'" 2>/dev/null
    echo "  $NODE: Dynamo components installed"
done

# ── Step 3: Fix libionic + apply GLM-5 patches + Dynamo compat patches ──
echo ""
echo ">>> Step 3: Applying patches (libionic, GLM-5, MoRI, Dynamo compat)..."
for NODE in "$P_NODE" "$D_NODE"; do
    CONT=$([ "$NODE" = "$P_NODE" ] && echo "glm5-prefill" || echo "glm5-decode")

    # Fix libionic ABI mismatch (container vs host kernel module)
    HOST_LIB=$($SSH "$NODE" 'ls /usr/lib/x86_64-linux-gnu/libionic.so.1.1.* 2>/dev/null | head -1' 2>/dev/null)
    [ -n "$HOST_LIB" ] && $SSH "$NODE" "docker cp $HOST_LIB $CONT:/usr/lib/x86_64-linux-gnu/libionic.so.1" 2>/dev/null

    # Assign IPv4 to ionic ports (CRITICAL for RoCE v2 GID resolution).
    # Without this, ibv_modify_qp fails or QP enters error state after a few
    # transfers, causing "transport retry counter exceeded" → all WRs flushed.
    # Logic from InferenceX env.sh Step 2.
    $SSH "$NODE" "docker exec $CONT bash -c '
        _node_id=\$(hostname | grep -oE \"[0-9]+\$\" | tail -1)
        _node_id=\$((10#\${_node_id: -2}))
        [ \$_node_id -eq 0 ] && _node_id=100
        for _i in 0 1 2 3 4 5 6 7; do
            _iface=\$(ls /sys/class/infiniband/ionic_\$_i/device/net/ 2>/dev/null | head -1)
            [ -z \"\$_iface\" ] && continue
            _gid_hex=\$(cat /sys/class/infiniband/ionic_\$_i/ports/1/gids/1 2>/dev/null | cut -d: -f4)
            [ -z \"\$_gid_hex\" ] && continue
            _subnet=\$((16#\${_gid_hex: -2} + 100))
            [ \$_subnet -gt 254 ] && _subnet=\$((_subnet - 100))
            _existing=\$(ip -4 addr show \"\$_iface\" 2>/dev/null | grep \"192.168.\${_subnet}\.\" || true)
            if [ -z \"\$_existing\" ]; then
                ip addr add \"192.168.\${_subnet}.\${_node_id}/24\" dev \"\$_iface\" 2>/dev/null || true
                ip link set \"\$_iface\" up 2>/dev/null || true
            fi
        done
        echo \"  ionic IPv4 configured (node_id=\$_node_id)\"
    '" 2>/dev/null

    # MoE Router GEMM tuning (ksplit=24, +21% throughput)
    $SSH "$NODE" "docker exec $CONT bash -c '
        cp /workspace/Agentic-InferenceX/glm5-optimized/configs/gfx950-GEMM-A16W16-ATOMIC-N=256-K=6144.json \
           /sgl-workspace/aiter/aiter/ops/triton/configs/gemm/ 2>/dev/null || true
    '" 2>/dev/null

    # GLM-5 patches (aiter MQA fix, FP8 kernel optimization)
    $SSH "$NODE" "docker exec $CONT bash -c '
        cd /workspace/Agentic-InferenceX/glm5-optimized && bash scripts/apply_patches.sh 2>&1 | tail -6
    '" 2>/dev/null

    # nope_dim=192 Triton patch (GLM-5 has non-power-of-2 nope_dim)
    $SSH "$NODE" "docker exec $CONT python3 /workspace/dynamo/scripts/glm5_nope_patch.py 2>/dev/null || true" 2>/dev/null

    # MoRI patches (CQE opcode fix for ionic, cross-subnet fix, session pre-warming)
    $SSH "$NODE" "docker exec $CONT python3 /workspace/dynamo/scripts/mori_patches.py 2>/dev/null || true" 2>/dev/null

    # Dynamo disagg compat: when Dynamo provides disagg_prefill_dp_rank, SGLang's
    # decode scheduler skips _ensure_prefill_info() and goes straight to receiver
    # creation, which fails because prefill_info_table is empty. Fix: call
    # try_ensure_parallel_info() in _resolve_prefill_dp_rank() fast-path.
    $SSH "$NODE" "docker exec $CONT python3 -c '
path = \"/sgl-workspace/sglang/python/sglang/srt/disaggregation/decode.py\"
code = open(path).read()
old = \"    def _resolve_prefill_dp_rank(self, req: Req) -> Optional[int]:\n        if req.disagg_prefill_dp_rank is not None:\n            return req.disagg_prefill_dp_rank\"
new = \"    def _resolve_prefill_dp_rank(self, req: Req) -> Optional[int]:\n        if req.disagg_prefill_dp_rank is not None:\n            self.kv_manager.try_ensure_parallel_info(_bootstrap_addr(req))\n            return req.disagg_prefill_dp_rank\"
if old in code:
    open(path, \"w\").write(code.replace(old, new, 1))
    print(\"  dynamo disagg compat patch: applied\")
elif \"try_ensure_parallel_info(_bootstrap_addr\" in code:
    print(\"  dynamo disagg compat patch: already applied\")
else:
    print(\"  dynamo disagg compat patch: pattern not found (may need manual fix)\")
'" 2>/dev/null

    DEVS=$($SSH "$NODE" "docker exec $CONT ibv_devinfo 2>&1 | grep hca_id | wc -l" 2>/dev/null)
    echo "  $NODE: $DEVS ionic devices, all patches applied"
done

# ── Step 4: Write launch scripts into containers ──
# Uses write-to-file approach to avoid SSH→docker→bash -c quoting nightmares
echo ""
echo ">>> Step 4: Writing launch scripts into containers..."

# Infrastructure script (etcd + nats + frontend) — runs on prefill node
$SSH "$P_NODE" "docker exec glm5-prefill bash -c 'cat > /tmp/launch_infra.sh << \"ENDSCRIPT\"
#!/bin/bash
set -e
export GLOO_SOCKET_IFNAME=\$(ip route | grep \"^default\" | awk \"{print \\\$5}\" | head -1)
export NCCL_SOCKET_IFNAME=\$GLOO_SOCKET_IFNAME
MY_IP=\$(ip route get 1.1.1.1 | awk \"/src/ {print \\\$7}\")
export ETCD_ENDPOINTS=http://\${MY_IP}:2379 NATS_SERVER=nats://\${MY_IP}:4222

rm -rf /tmp/default.etcd
etcd --listen-client-urls http://0.0.0.0:2379 --advertise-client-urls http://\${MY_IP}:2379 > /tmp/etcd.log 2>&1 &
nats-server -p 4222 -js --client_advertise \${MY_IP}:4222 > /tmp/nats.log 2>&1 &
sleep 3

python3 -m dynamo.frontend \
    --http-port ${FRONTEND_PORT} --router-mode round-robin --request-plane tcp \
    > /tmp/frontend.log 2>&1 &
sleep 2
echo \"Infrastructure started (etcd + nats + frontend on port ${FRONTEND_PORT})\"
ENDSCRIPT
chmod +x /tmp/launch_infra.sh'" 2>/dev/null
echo "  Infra script written on $P_NODE"

# Prefill launch script
$SSH "$P_NODE" "docker exec glm5-prefill bash -c 'cat > /tmp/launch_prefill.sh << \"ENDSCRIPT\"
#!/bin/bash
export SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16384
export GLOO_SOCKET_IFNAME=\$(ip route | grep \"^default\" | awk \"{print \\\$5}\" | head -1)
export NCCL_SOCKET_IFNAME=\$GLOO_SOCKET_IFNAME
export PYTHONHASHSEED=0
MY_IP=\$(ip route get 1.1.1.1 | awk \"/src/ {print \\\$7}\")
export ETCD_ENDPOINTS=http://\${MY_IP}:2379 NATS_SERVER=nats://\${MY_IP}:4222
export AITER_CACHE_DIR=/workspace/.cache/aiter_jit
mkdir -p \$AITER_CACHE_DIR 2>/dev/null

python3 -m dynamo.sglang \
    --model-path ${MODEL} --trust-remote-code \
    --tensor-parallel-size ${TP} \
    --nsa-prefill-backend tilelang \
    --nsa-decode-backend aiter \
    --enable-mixed-chunk \
    --cuda-graph-max-bs 64 \
    --disable-radix-cache \
    --enable-aiter-allreduce-fusion \
    --disaggregation-transfer-backend mori \
    --disaggregation-ib-device ${IBDEVS} \
    --host 0.0.0.0 \
    --log-level-http warning \
    --disaggregation-mode prefill \
    --mem-fraction-static 0.80 \
    --model-loader-extra-config \"{\\\"enable_multithread_load\\\": true, \\\"num_threads\\\": 8}\"
ENDSCRIPT
chmod +x /tmp/launch_prefill.sh'" 2>/dev/null
echo "  Prefill script written on $P_NODE"

# Decode launch script (ETCD/NATS point to prefill node's IP)
$SSH "$D_NODE" "docker exec glm5-decode bash -c 'cat > /tmp/launch_decode.sh << \"ENDSCRIPT\"
#!/bin/bash
export SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK=160
export GLOO_SOCKET_IFNAME=\$(ip route | grep \"^default\" | awk \"{print \\\$5}\" | head -1)
export NCCL_SOCKET_IFNAME=\$GLOO_SOCKET_IFNAME
export PYTHONHASHSEED=0
export ETCD_ENDPOINTS=http://${P_IP}:2379 NATS_SERVER=nats://${P_IP}:4222
export AITER_CACHE_DIR=/workspace/.cache/aiter_jit
mkdir -p \$AITER_CACHE_DIR 2>/dev/null

python3 -m dynamo.sglang \
    --model-path ${MODEL} --trust-remote-code \
    --tensor-parallel-size ${TP} \
    --nsa-prefill-backend tilelang \
    --nsa-decode-backend aiter \
    --enable-mixed-chunk \
    --cuda-graph-max-bs 64 \
    --disable-radix-cache \
    --enable-aiter-allreduce-fusion \
    --disaggregation-transfer-backend mori \
    --disaggregation-ib-device ${IBDEVS} \
    --host 0.0.0.0 \
    --log-level-http warning \
    --disaggregation-mode decode \
    --mem-fraction-static 0.85 \
    --model-loader-extra-config \"{\\\"enable_multithread_load\\\": true, \\\"num_threads\\\": 8}\"
ENDSCRIPT
chmod +x /tmp/launch_decode.sh'" 2>/dev/null
echo "  Decode script written on $D_NODE"

# ── Step 5: Launch Dynamo infrastructure ──
echo ""
echo ">>> Step 5: Launching Dynamo infrastructure on $P_NODE..."
$SSH "$P_NODE" "docker exec -d glm5-prefill bash /tmp/launch_infra.sh" 2>/dev/null
sleep 5

ETCD_OK=$($SSH "$P_NODE" "docker exec glm5-prefill etcdctl --endpoints=http://localhost:2379 endpoint health 2>&1" 2>/dev/null)
echo "  etcd: $ETCD_OK"
echo "  nats: started on $P_IP:4222"
echo "  frontend: starting on port $FRONTEND_PORT"

# ── Step 6: Launch prefill + decode servers ──
echo ""
echo ">>> Step 6: Launching dynamo.sglang servers..."
$SSH "$P_NODE" "docker exec -d glm5-prefill bash -c 'bash /tmp/launch_prefill.sh > /tmp/prefill.log 2>&1'" 2>/dev/null
echo "  Prefill server launching on $P_NODE..."
$SSH "$D_NODE" "docker exec -d glm5-decode bash -c 'bash /tmp/launch_decode.sh > /tmp/decode.log 2>&1'" 2>/dev/null
echo "  Decode server launching on $D_NODE..."

# ── Step 7: Wait for servers ──
echo ""
echo ">>> Step 7: Waiting for servers (model load ~2min + CUDA graph ~10min)..."

# Wait for frontend to report prefill router active (means prefill worker registered)
for i in $(seq 1 900); do
    HEALTH=$($SSH "$P_NODE" "docker exec glm5-prefill curl -s -m 5 http://localhost:$FRONTEND_PORT/health 2>/dev/null" 2>/dev/null)
    if echo "$HEALTH" | grep -q "prefill"; then
        echo "  Prefill router active after ${i}s"
        break
    fi
    if [ $((i % 60)) -eq 0 ]; then
        echo "  ${i}s — waiting..."
        $SSH "$P_NODE" "docker exec glm5-prefill tail -1 /tmp/prefill.log 2>/dev/null" 2>/dev/null | head -1 || true
        $SSH "$D_NODE" "docker exec glm5-decode tail -1 /tmp/decode.log 2>/dev/null" 2>/dev/null | head -1 || true
    fi
    sleep 1
done

# Wait for decode worker to also register
echo "  Waiting for decode worker to register..."
for i in $(seq 1 600); do
    HEALTH=$($SSH "$P_NODE" "docker exec glm5-prefill curl -s -m 5 http://localhost:$FRONTEND_PORT/health 2>/dev/null" 2>/dev/null)
    if echo "$HEALTH" | grep -q "backend"; then
        echo "  Decode (backend) registered after ${i}s"
        break
    fi
    [ $((i % 60)) -eq 0 ] && echo "  ${i}s — decode still loading..."
    sleep 1
done

# ── Step 8: Sanity test ──
echo ""
echo ">>> Step 8: Sanity test via Dynamo frontend..."
for attempt in $(seq 1 15); do
    RESP=$($SSH "$P_NODE" "docker exec glm5-prefill curl -s -m 120 -X POST \
        http://localhost:$FRONTEND_PORT/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":5}'" 2>/dev/null)
    if echo "$RESP" | grep -q '"choices"'; then
        echo "  Dynamo disagg inference OK! (attempt $attempt)"
        echo "  $RESP" | python3 -c "
import sys,json
try:
    r=json.load(sys.stdin)
    print('  Response:', r['choices'][0]['message']['content'][:100])
except: pass" 2>/dev/null || true
        break
    fi
    echo "  Attempt $attempt: $(echo "$RESP" | head -c 120)... retrying in 20s"
    sleep 20
done

if ! echo "$RESP" | grep -q '"choices"'; then
    echo "  ERROR: Sanity test failed after $attempt attempts!"
    echo ""
    echo "  Debug logs:"
    echo "  --- Frontend ---"
    $SSH "$P_NODE" "docker exec glm5-prefill tail -10 /tmp/frontend.log" 2>/dev/null || true
    echo "  --- Prefill ---"
    $SSH "$P_NODE" "docker exec glm5-prefill tail -10 /tmp/prefill.log" 2>/dev/null || true
    echo "  --- Decode ---"
    $SSH "$D_NODE" "docker exec glm5-decode tail -10 /tmp/decode.log" 2>/dev/null || true
    exit 1
fi

# ── Step 9: Run benchmarks ──
# Uses --backend openai-chat (targets /v1/chat/completions) with --tokenizer
# for accurate token counting. Dynamo frontend returns usage:null in streaming
# responses, so the benchmark must tokenize generated_text itself.
echo ""
echo ">>> Step 9: Running benchmarks..."
BENCH_SCRIPT="/workspace/InferenceX/utils/bench_serving/benchmark_serving.py"
RESULTS_DIR="/workspace/dynamo/results"
ISL="${ISL:-1024}"
OSL="${OSL:-1024}"

for CONC in $CONC_LIST; do
    NP=$((CONC * 10)); WU=$((CONC * 2)); [ $WU -gt 512 ] && WU=512
    TAG="glm5_dynamo_mori_tp${TP}_isl${ISL}_osl${OSL}_c${CONC}"
    echo "  CONC=$CONC ISL=$ISL OSL=$OSL ($NP prompts, $WU warmup)"
    $SSH "$P_NODE" "docker exec glm5-prefill python3 $BENCH_SCRIPT \
        --backend openai-chat \
        --base-url http://0.0.0.0:${FRONTEND_PORT} \
        --endpoint /v1/chat/completions \
        --model $MODEL \
        --tokenizer $MODEL \
        --dataset-name random \
        --random-input-len $ISL --random-output-len $OSL \
        --random-range-ratio 0.8 \
        --num-prompts $NP --max-concurrency $CONC \
        --request-rate inf --ignore-eos \
        --num-warmups $WU \
        --percentile-metrics ttft,tpot,itl,e2el \
        --result-dir $RESULTS_DIR \
        --result-filename ${TAG}.json" 2>/dev/null
    echo "  Done: $TAG"
done

echo ""
echo "╔═══════════════════════════════════════════════════════════╗"
echo "║  RESULTS                                                  ║"
echo "╚═══════════════════════════════════════════════════════════╝"

python3 -c "
import json, os, glob

results_dir = '${WORKSPACE}/dynamo/results'
total_gpu = $TP * 2

print(f'{\"Config\":<50} {\"tput\":>8} {\"tok/gpu\":>8} {\"TPOT\":>8} {\"TTFT\":>8}')
print('-' * 82)

for f in sorted(glob.glob(os.path.join(results_dir, 'glm5_dynamo_*.json'))):
    try:
        d = json.load(open(f))
        tag = os.path.basename(f).replace('.json','')
        tput = d.get('total_token_throughput', d.get('output_throughput', 0))
        tpot = d.get('median_tpot_ms', 0)
        ttft = d.get('median_ttft_ms', 0)
        print(f'{tag:<50} {tput:>8.0f} {tput/total_gpu:>8.1f} {tpot:>8.2f} {ttft:>8.0f}')
    except Exception:
        pass
" 2>/dev/null || true

echo ""
echo ">>> Complete! Containers still running for debugging."
echo "    Prefill logs: ssh $P_NODE 'docker exec glm5-prefill tail -50 /tmp/prefill.log'"
echo "    Decode  logs: ssh $D_NODE 'docker exec glm5-decode tail -50 /tmp/decode.log'"
echo "    Frontend:     ssh $P_NODE 'docker exec glm5-prefill tail -50 /tmp/frontend.log'"
echo "    Cleanup:      ssh $P_NODE 'docker rm -f glm5-prefill'; ssh $D_NODE 'docker rm -f glm5-decode'"
