# Kimi-K2.5 Disaggregated Serving Tuning Guide

> How to tune Prefill:Decode ratio, parallelism, and configuration for Kimi-K2.5-MXFP4 on AMD MI355X with Dynamo.
> Based on InferenceX benchmarks and our reproduction data.
> **Last updated**: 2026-04-07

---

## 1. Why Disaggregated Serving

In collocated (aggregated) mode, the same GPUs handle both prefill and decode. This creates interference:

```
Collocated:  Prefill and Decode share GPU time slices
             ├── New request prefill blocked by ongoing decode batch
             ├── TTFT spikes at high concurrency
             └── GPU underutilized during prefill (compute-bound, not memory-bound)

Disaggregated: Dedicated GPU groups for each phase
               ├── Prefill GPUs: always ready for new requests → stable low TTFT
               ├── Decode GPUs: large batch, high utilization → maximum tok/s
               └── KV cache transferred via NIXL/MoRI RDMA between nodes
```

InferenceX v2 confirms this is how production systems at OpenAI, Anthropic, xAI, and DeepSeek deploy MoE models.

---

## 2. Kimi-K2.5 Workload Profile

### Model Characteristics

| Property | Value |
|----------|-------|
| Architecture | DeepSeekV3-based MoE, 384 experts, top-8 |
| FP4 weight per GPU (TP=4) | ~131 GB |
| HBM per MI355X | 288 GB |
| Available KV cache (TP=4) | ~147 GB/GPU |
| Decode bottleneck | HBM bandwidth (~1 TB/s/GPU) |
| Prefill bottleneck | Compute (FP4 MoE GEMM throughput) |

### Phase Timing (from benchmarks)

| Phase | ISL=1024 | ISL=8192 |
|-------|:--------:|:--------:|
| **Prefill** per request | ~100 ms | ~800 ms |
| **Decode** per request (OSL=1024) | ~32 s @ TPOT=31.5ms | ~32 s |
| Decode / Prefill ratio | **320x** | **40x** |

Decode is overwhelmingly the bottleneck. One prefill node can feed many decode nodes.

---

## 3. Aggregated Baseline (InferenceX Validated)

Configuration: vLLM v0.18.0, TP=4, Quark MXFP4, `max-model-len=2248`, single node.

| Concurrency | Output tok/s | TPOT P50 | TTFT P50 | tok/GPU/s |
|:-----------:|:-----------:|:--------:|:--------:|:---------:|
| 4 | 336 | 11.5 ms | 101 ms | 84 |
| 16 | 851 | 18.3 ms | 112 ms | 213 |
| 64 | 1,982 | 31.5 ms | 135 ms | **496** |

**InferenceX official (c=64)**: 484 tok/GPU/s — our reproduction matches within 2.4%.

These numbers represent the **per-node decode capacity** used in P:D ratio calculations below.

---

## 4. P:D Ratio Optimization

### The Formula

```
Steady state: prefill_supply_rate = decode_completion_rate

prefill_supply:    P_nodes × (1000 / prefill_time_ms) req/s
decode_completion: D_nodes × (concurrency / decode_time_s) req/s

Balance point:     P/D = decode_completion_per_node / prefill_supply_per_node
```

### Optimal Ratios by Workload

| Workload | ISL | OSL | Prefill time | Decode time | Optimal P:D | Why |
|----------|:---:|:---:|:---:|:---:|:---:|-----|
| Short chat | 128 | 128 | 12 ms | 1.5 s | 1:10+ | Decode very slow relative to fast prefill |
| **Standard (1k/1k)** | 1024 | 1024 | 100 ms | 32 s | **1:5** | InferenceX benchmark config |
| Long context | 8192 | 1024 | 800 ms | 32 s | 1:2 | Prefill becomes heavier |
| Long generation | 1024 | 8192 | 100 ms | 256 s | 1:40 | Decode dominates completely |
| Agentic/coding | 4096 | 256 | 400 ms | 8 s | 1:3 | Balanced |

### GPU Budget Planning

For ISL=1024, OSL=1024 (standard benchmark):

| Nodes | GPUs | Config | Est. Output tok/s | tok/GPU/s | Notes |
|:-----:|:----:|:------:|:-----------------:|:---------:|-------|
| 2 | 16 | 1P1D | ~1,700 | 106 | Development/validation |
| 3 | 24 | **1P2D** | ~3,400 | **142** | InferenceX standard |
| 4 | 32 | 1P3D | ~5,000 | 156 | High throughput |
| 6 | 48 | **1P5D** | ~8,400 | **175** | **Peak efficiency** |
| 8 | 64 | 1P7D | ~10,200 | 159 | Prefill nearing saturation |
| 16 | 128 | 2P14D | ~20,000 | 156 | Scale-out |

**Peak efficiency at 1P5D** (175 tok/GPU/s) because:
- 1 prefill node supplies ~10 req/s
- 5 decode nodes consume ~2 req/s each = 10 req/s total
- Perfect balance → no idle GPUs

---

## 5. When to Add Prefill vs Decode Nodes

### Monitor These Metrics

| Metric | Meaning | Action |
|--------|---------|--------|
| **TTFT P99 rising** | Prefill queue building up | Add Prefill nodes |
| **Prefill GPU util < 30%** | Prefill idle, waiting for requests | Remove Prefill nodes or reduce P:D |
| **Decode running_reqs = max** | Decode at capacity | Add Decode nodes |
| **Decode GPU util < 50%** | Decode underutilized | Increase concurrency or reduce Decode nodes |
| **KV transfer latency > 500ms** | Network bottleneck | Check RDMA/ionic, reduce KV cache size |

### Decision Flowchart

```
Is TTFT P99 > target SLA?
  ├── Yes → Add Prefill node (or enable chunked prefill)
  └── No
        Is Decode throughput < target?
          ├── Yes → Add Decode node
          │         Is per-node Decode throughput low?
          │           ├── Yes → Tune: larger batch (↑concurrency), EP8+DPA
          │           └── No → Just add more Decode nodes
          └── No → System is balanced ✓
```

---

## 6. Advanced Parallelism: EP8+DPA

For higher per-node decode throughput, use Expert Parallelism + DP Attention:

```
Standard TP=4 (current):
  Each GPU has 384/4 = 96 experts, reads 96 expert weights per token
  → ~12 GB weight read/GPU/token → TPOT ≈ 12ms

EP8+DPA (8 GPUs, all experts distributed):
  Each GPU has 384/8 = 48 experts, reads 48 expert weights per token
  → ~6 GB weight read/GPU/token → TPOT ≈ 6ms (theoretical)
  But: all-to-all communication overhead for expert dispatch
  Net TPOT ≈ 8-10ms (estimated)
```

EP8+DPA configuration:
```bash
python3 -m dynamo.vllm \
    --model /models/Kimi-K2.5-MXFP4 \
    --tensor-parallel-size 8 --ep-size 8 --dp-size 8 \
    --enable-dp-attention --moe-dense-tp-size 1 --enable-dp-lm-head \
    --moe-a2a-backend mori \  # or rccl for vLLM
    ...
```

**Impact on P:D ratio**: EP8+DPA doubles decode throughput per node, so optimal P:D shifts from 1:5 to **1:10**.

---

## 7. InferenceX Configuration Reference

### Correct `max-model-len` Calculation

```
max-model-len = ISL + OSL + 200
```

| ISL/OSL | max-model-len | Notes |
|---------|:---:|-------|
| 1024/1024 | **2248** | Standard benchmark |
| 8192/1024 | **9416** | Long context |

**WARNING**: Using 4096 or 16384 wastes KV cache memory and reduces batch capacity.

### vLLM Server Flags (from `kimik2.5_fp4_mi355x.sh`)

```bash
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4
export VLLM_ROCM_USE_AITER_RMSNORM=0  # for TP < 8
export SAFETENSORS_FAST_GPU=1          # 16x faster loading

vllm serve $MODEL --port 8888 \
    --tensor-parallel-size=$TP \
    --gpu-memory-utilization 0.90 \
    --max-model-len $((ISL + OSL + 200)) \
    --block-size=1 \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --mm-encoder-tp-mode data
```

### Benchmark Parameters

```bash
python3 benchmark_serving.py \
    --backend vllm \
    --random-input-len $ISL --random-output-len $OSL \
    --random-range-ratio 0.8 \
    --num-prompts $((CONC * 10)) \
    --max-concurrency $CONC \
    --request-rate inf \
    --ignore-eos \
    --num-warmups $((CONC * 2))
```

---

## 8. Dynamo Disagg Deployment

### Docker Image

```bash
docker pull john132/tas:dynamo-vllm0.18.0-rocm-20260407
```

### Two-Node 1P1D Example

**Prefill node** (Node A):
```bash
docker run -d --name prefill --network=host --privileged \
    --device=/dev/kfd --device=/dev/dri --group-add video --shm-size 256G \
    -v /path/to/huggingface:/models -v /path/to/rocm-dynamo:/workspace \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_RMSNORM=0 \
    -e SAFETENSORS_FAST_GPU=1 \
    john132/tas:dynamo-vllm0.18.0-rocm-20260407 bash -c 'sleep infinity'

docker exec -d prefill bash -c '
MY_IP=$(ip route get 1.1.1.1 | awk "/src/ {print \$7}")
etcd --listen-client-urls http://0.0.0.0:2379 --advertise-client-urls http://${MY_IP}:2379 &
nats-server -p 4222 -js --client_advertise ${MY_IP}:4222 &
sleep 3
export ETCD_ENDPOINTS=http://${MY_IP}:2379 NATS_SERVER=nats://${MY_IP}:4222

python3 -m dynamo.frontend --http-port 8000 --router-mode round-robin &

python3 -m dynamo.vllm \
    --model /models/Kimi-K2.5-MXFP4 --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.90 --max-model-len 2248 \
    --block-size 1 --no-enable-prefix-caching --trust-remote-code \
    --disaggregation-mode prefill \
    --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_both\"}" \
    --kv-events-config "{\"publisher\":\"zmq\",\"topic\":\"kv-events\",\"endpoint\":\"tcp://*:20081\",\"enable_kv_cache_events\":true}"
'
```

**Decode node** (Node B):
```bash
docker run -d --name decode --network=host --privileged \
    --device=/dev/kfd --device=/dev/dri --group-add video --shm-size 256G \
    -v /path/to/huggingface:/models -v /path/to/rocm-dynamo:/workspace \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_RMSNORM=0 \
    -e SAFETENSORS_FAST_GPU=1 \
    john132/tas:dynamo-vllm0.18.0-rocm-20260407 bash -c 'sleep infinity'

docker exec -d decode bash -c '
export ETCD_ENDPOINTS=http://<PREFILL_NODE_IP>:2379
export NATS_SERVER=nats://<PREFILL_NODE_IP>:4222

python3 -m dynamo.vllm \
    --model /models/Kimi-K2.5-MXFP4 --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.90 --max-model-len 2248 \
    --block-size 1 --no-enable-prefix-caching --trust-remote-code \
    --disaggregation-mode decode \
    --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_both\"}"
'
```

### 1P2D (3 nodes) — Add Second Decode Node

Same as decode node above, just deploy on Node C with same etcd/nats endpoints.
Dynamo frontend automatically discovers and load-balances across all registered decode workers.

---

## 9. Performance Comparison Summary

### Aggregated vs Disaggregated (c=64, ISL/OSL=1024/1024)

| Config | Nodes | GPUs | Output tok/s | TPOT P50 | TTFT P50 | tok/GPU |
|--------|:-----:|:----:|:-----------:|:--------:|:--------:|:-------:|
| **Aggregated TP=4** | 1 | 4 | **1,982** | **31.5 ms** | 135 ms | **496** |
| 1P1D TP=4+4 | 1 | 8 | 835 | 71.2 ms | 595 ms | 104 |
| 1P1D (projected, optimized) | 2 | 16 | ~1,900 | ~32 ms | ~150 ms | ~238 |
| 1P2D (projected) | 3 | 24 | ~3,400 | ~32 ms | ~150 ms | ~283 |

**NOTE**: Single-node disagg (1P1D on 8 GPUs) is worse than aggregated (TP=4 on 4 GPUs) because:
1. `--enforce-eager` was needed (CUDA graph conflict with NIXL)
2. NIXL loopback adds ~145ms per KV transfer (no RDMA benefit on same node)
3. `max-model-len=4096` was too high (should be 2248)

Multi-node disagg benefits from:
- Dedicated prefill node with full GPU for prefill → lower TTFT
- Dedicated decode nodes with full KV cache → higher batch → higher throughput
- RDMA transfer over network (actual benefit from NIXL/MoRI)

### InferenceX v2 Key Findings (from SemiAnalysis blog)

| Observation | Detail |
|-------------|--------|
| MI355X FP8 disagg competitive with B200 | SGLang + MoRI, similar perf/TCO |
| MI355X FP4 disagg has composability issues | FP4 + disagg + wideEP combined performance subpar |
| MI355X single-node FP4 good | Our 496 tok/GPU/s matches their data |
| ATOM engine promising | ~1700 tok/GPU/s at TP=4, but "infant stage" |
| MoRI improving rapidly | 20%+ throughput improvement in 1 month |

---

## 10. Checklist Before Production

- [ ] Use correct `max-model-len` = ISL + OSL + 200
- [ ] Set `SAFETENSORS_FAST_GPU=1` for fast loading
- [ ] Preheat NFS cache: `cat /models/*.safetensors > /dev/null`
- [ ] Use `salloc --exclusive` to prevent GPU contention
- [ ] Clean stale containers: `docker stop $(docker ps -aq)` before launch
- [ ] Verify Quark MXFP4 detected: check for `quant=quark` in logs
- [ ] Monitor KV transfer latency (< 200ms target)
- [ ] Monitor TTFT P99 and decode throughput for P:D rebalancing
- [ ] Consider EP8+DPA for 2x decode throughput at scale
