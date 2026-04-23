# Dynamo + Atom — Quickstart

> Get the `dynamo.atom` backend running on AMD Instinct MI355X in minutes.
> Single-node aggregated serving → two-node disaggregated serving over
> MoRI IOEngine RDMA on Pensando AINIC.

## What is `dynamo.atom`?

`dynamo.atom` is a first-class Dynamo backend that wraps AMD's ATOM inference
engine (the lightweight, AITER-kernel LLM engine) behind Dynamo's distributed
runtime. It supports both **aggregated** serving (one worker handles prefill
+ decode) and **disaggregated** serving (separate prefill/decode workers, KV
transferred GPU-to-GPU over RDMA).

| | Aggregated | Disaggregated |
|---|---|---|
| Min GPUs | 1 | 2 (same node) / 16 (two 8-GPU nodes) |
| Request path | client → frontend → `dynamo.atom` worker | client → frontend → PrefillRouter → prefill worker → **RDMA KV** → decode worker → stream |
| KV transfer | in-memory | MoRI IOEngine RDMA (RoCEv2 via ionic/AINIC) |
| Entry point | `python -m dynamo.atom --disagg-mode null` (default) | `--disagg-mode {prefill,decode}` |

## Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | AMD Instinct MI355X (gfx950); MI300X/MI325X supported for agg |
| Host driver | ROCm 7.1+ (`/opt/rocm` present) |
| Docker | 24.0+ with `--device=/dev/kfd`, `--device=/dev/infiniband` |
| Networking (disagg) | Pensando AINIC (ionic) NICs, RoCEv2 reachable between nodes |

## 1. Get the container

```bash
# Pre-built image (recommended):
docker pull amdprimus/dynamo-rocm-atom-disagg:latest

# Or build from source (~20 min, ~30 GB image):
cd dynamo
docker build -f container/Dockerfile.rocm-atom-disagg \
    -t amdprimus/dynamo-rocm-atom-disagg:latest .
```

The container bundles: aiter, FlyDSL, ATOM (branch `feat/disagg-kv-transfer`),
MoRI (EP + IO), Dynamo runtime (`amd-dynamo` branch with the PrefillRouter
`watch::Sender` fix), RIXL, UCX-ROCm, etcd, NATS, and the ionic ABI-fix
script.

## 2. Run the container

```bash
docker run --rm --name atom-disagg \
    --network=host --privileged --ipc=host --shm-size=256G \
    --device=/dev/kfd --device=/dev/dri --device=/dev/infiniband \
    --group-add video \
    -e MORI_SHMEM_HEAP_SIZE=32G \
    -e AITER_LOG_LEVEL=WARNING \
    -v /path/to/huggingface:/hf \
    amdprimus/dynamo-rocm-atom-disagg:latest \
    bash
```

> **Why `--network=host`:** MoRI's RDMA path binds directly to the host
> ibverbs device and publishes the host IP as the bootstrap endpoint.
> Bridged networking breaks cross-node RDMA.

Inside the container, sync the libionic ABI to the host driver (one-time):

```bash
/usr/local/bin/fix-ionic-abi.sh
ibv_devices   # should list ionic_0..ionic_N
```

## 3. Single-node aggregated serving

Smallest sanity check: one worker, one model, one request.

```bash
# Terminal 1: etcd + NATS + frontend
etcd > /tmp/etcd.log 2>&1 &
nats-server -p 4222 -js > /tmp/nats.log 2>&1 &
python3 -m dynamo.frontend --http-port 8000 > /tmp/frontend.log 2>&1 &
sleep 3

# Terminal 2: aggregated atom worker (GPU 0)
HIP_VISIBLE_DEVICES=0 python3 -m dynamo.atom \
    --namespace dynamo \
    --model /hf/Qwen3-0.6B \
    -tp 1 \
    --block-size 16 \
    --kv_cache_dtype bf16 \
    --max-model-len 2048
```

Test:

```bash
curl -X POST http://localhost:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"/hf/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":10,"temperature":0.0}'
```

Expected response (truncated):
```json
{"choices":[{"text":" Paris. The capital of Italy is Rome. The","finish_reason":"length"}], ...}
```

## 4. Two-node disaggregated serving

One prefill worker on Node A, one decode worker on Node B, KV transferred
via RDMA. Frontend + etcd + NATS live on Node A.

**Node A (prefill + control plane), IP = `${NODE_A_IP}`:**

```bash
etcd --listen-client-urls=http://0.0.0.0:2379 \
     --advertise-client-urls=http://${NODE_A_IP}:2379 > /tmp/etcd.log 2>&1 &
nats-server -a 0.0.0.0 -p 4222 -js > /tmp/nats.log 2>&1 &
python3 -m dynamo.frontend --http-port 8000 > /tmp/frontend.log 2>&1 &
sleep 3

ETCD_ENDPOINTS=http://${NODE_A_IP}:2379 \
NATS_SERVER=nats://${NODE_A_IP}:4222 \
python3 -m dynamo.atom \
    --namespace dynamo \
    --model /hf/Qwen3-0.6B \
    -tp 1 \
    --block-size 16 \
    --kv_cache_dtype bf16 \
    --max-model-len 2048 \
    --disagg-mode prefill \
    --disagg-bootstrap-port 19876
```

**Node B (decode only):**

```bash
ETCD_ENDPOINTS=http://${NODE_A_IP}:2379 \
NATS_SERVER=nats://${NODE_A_IP}:4222 \
python3 -m dynamo.atom \
    --namespace dynamo \
    --model /hf/Qwen3-0.6B \
    -tp 1 \
    --block-size 16 \
    --kv_cache_dtype bf16 \
    --max-model-len 2048 \
    --disagg-mode decode \
    --disagg-bootstrap-port 19877
```

**Issue a request** (to Node A's frontend):

```bash
curl -X POST http://${NODE_A_IP}:8000/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"/hf/Qwen3-0.6B","prompt":"The capital of France is","max_tokens":10,"temperature":0.0}'
```

Verify the disagg flow in the logs:

```bash
# On Node A (prefill):
grep -E "KV bootstrap puller listening|Prefill completed|KV transfer: sent" /tmp/prefill.log

# On Node B (decode):
grep -E "KV bootstrap: sent request|KV transfer received" /tmp/decode.log
```

Reference wall-clock on MI355X with Qwen3-0.6B (measured 2026-04-23 on chi2811):
- **Cold prefill on a FRESH container** (aiter JIT compile from scratch, no disk cache): **~20 s** — dominated by `mha_batch_prefill_bf16_*` JIT build
- **Cold prefill with populated `~/.cache/aiter`** (typical after one warmup run): ~600-900 ms
- **Warm prefill + decode**: **~47 ms** E2E for a 5-token prompt + 10 output tokens (range 44–53 ms, mean across 4 follow-up requests)

## 5. Multi-node DeepSeek-R1 (TP=8 per role)

Two MI355X nodes × 8 GPUs each, FP8 KV cache, full tensor parallelism on
each role:

```bash
# Node A — prefill worker (TP=8 across GPUs 0-7) + control plane
ETCD_ENDPOINTS=http://${NODE_A_IP}:2379 NATS_SERVER=nats://${NODE_A_IP}:4222 \
python3 -m dynamo.atom \
    --namespace dynamo \
    --model /hf/DeepSeek-R1-0528 \
    -tp 8 \
    --kv_cache_dtype fp8 \
    --block-size 16 \
    --disagg-mode prefill \
    --disagg-bootstrap-port 19876

# Node B — decode worker (TP=8)
ETCD_ENDPOINTS=http://${NODE_A_IP}:2379 NATS_SERVER=nats://${NODE_A_IP}:4222 \
python3 -m dynamo.atom \
    --namespace dynamo \
    --model /hf/DeepSeek-R1-0528 \
    -tp 8 \
    --kv_cache_dtype fp8 \
    --block-size 16 \
    --disagg-mode decode \
    --disagg-bootstrap-port 19877
```

Each TP rank binds its own ZMQ puller on `base_port + rank` (19876, 19877,
…). Only rank 0's port is advertised via Dynamo; the remaining ports are
derived by the peer worker.

For DP > 1 multi-node deployments (DeepSeek TP=8 × DP=2), see
§5 "Multi-node with Pensando AINIC" in ATOM's
`docs/disaggregated_serving_guide.md`.

## Troubleshooting

### "bootstrap_info required for disaggregated decode"
The decode worker received a request that didn't go through the
PrefillRouter. Caused by either:
- No prefill worker is registered for the same model name. Check
  `curl http://localhost:8000/health | python3 -m json.tool` — both a
  `backend` and a `prefill` endpoint must be present for the same model.
- The frontend's PrefillRouter activator wasn't linked for this decode
  WorkerSet. **Fixed in `amd-dynamo` commit `0c0a87bc4`** (replaced
  one-shot `oneshot::channel` with persistent
  `tokio::sync::watch::Sender`). If you're running an older Dynamo
  wheel, rebuild from `amd-dynamo` or later.

### `libserdes-<hash>.so: cannot open shared object file`
The maturin-built `ai_dynamo_runtime` wheel bundles libnixl/libserdes
with hashed filenames into `ai_dynamo_runtime.libs/`, but libnixl's
RUNPATH points at the build-time RIXL prefix. Run this inside the
container:

```bash
BUNDLED=$(python3 -c "import site, os; print(os.path.join(site.getsitepackages()[0], 'ai_dynamo_runtime.libs'))")
echo "$BUNDLED" > /etc/ld.so.conf.d/ai-dynamo-runtime.conf
ldconfig
```

The provided `Dockerfile.rocm-atom-disagg` (v2.1+) applies this fix at
build time.

### NCCL `unhandled cuda error / Failed to CUDA calloc`
Previous worker processes left a zombie GPU context. Check
`rocm-smi --showpids`; kill any orphaned python3 entries (may require
`sudo` if the processes are in a different user namespace).

### Prefill completed but decode hangs with "KV bootstrap exchange timed out"
Before ATOM commit `9ce2eff` (`feat(disagg): …`), the ZMQ bootstrap used
ROUTER/DEALER with ephemeral identities; timed-out retries orphaned
in-flight handshakes. The fix (PUSH/PULL keyed by `bootstrap_room`) is
in that commit. Rebuild the atom container from the tip of
`feat/disagg-kv-transfer`.

### Decode crashes with `AssertionError: not seq.block_table` or
### `AssertionError: total_tokens_num > 0`
Same ATOM commit. The scheduler now has a decode-only fast path that
skips the prefill batch for sequences with a pre-allocated block table.

### RDMA verification steps
```bash
ibv_devices                                   # lists ionic_0..N
ibstat ionic_0                                # State: Active, Rate: 200+ Gb/sec
grep "KV bootstrap puller listening" /tmp/prefill.log   # prefill is ready
grep "KV transfer: sent" /tmp/prefill.log               # per-request success
```

## What's new

| Commit | Branch | What |
|---|---|---|
| ATOM `9ce2eff` | `feat/disagg-kv-transfer` | End-to-end disagg path on MI355X + AINIC. ZMQ PUSH/PULL bootstrap, decode-only scheduler fast path, `prev_batch is None` fix, `reserve_blocks_with_headroom`, FP8 scale-tensor RDMA. |
| Dynamo `0c0a87bc4` | `amd-dynamo` | `PrefillRouter` activator uses persistent `tokio::sync::watch::Sender<Option<Endpoint>>` so restarted decode workers re-link to live prefill without a frontend restart. |
| Dynamo `5eb2d1028` | `amd-dynamo` | `dynamo.atom` cleanup: real `total_blocks` metric, unit tests, component CLAUDE.md. |

## See also

- **ATOM disagg design**: `ATOM-amd/docs/disaggregated_serving_guide.md`
  (in the container at `/opt/ATOM-amd/docs/`).
- **Component guide**: `dynamo/components/src/dynamo/atom/CLAUDE.md`.
- **SGLang disagg comparison**:
  `dynamo/docs/backends/sglang/sglang-disaggregation.md`.
- **AMD general quickstart**: `docs/amd-quickstart.md`.
