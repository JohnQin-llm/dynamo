---
name: disagg-perf-debug
description: Debug disaggregated serving (EP/DP-Attn) performance issues in Dynamo+SGLang. Use when running-req is low, transfer-req is high, throughput gap vs SGLang native, or KV transfer is slow.
user-invocable: true
---

# Debug Disaggregated Serving Performance

## When to Use
- Dynamo EP8+DPA throughput lower than SGLang native
- Decode `running-req` unexpectedly low
- Decode `transfer-req` unexpectedly high
- KV transfer latency higher than expected

## Known Bugs (upstream NVIDIA, fixed in amd-dynamo branch)

### Bug 1: Bootstrap Port Race Condition
- **File:** `components/src/dynamo/sglang/args.py` `_reserve_disaggregation_bootstrap_port()`
- **Symptom:** Decode log shows `query_prefill_dp_ranks: Connection refused`
- **Root cause:** Socket released before bootstrap server binds; port stolen by other process
- **Fix:** Sentinel socket with SO_REUSEADDR + `--disaggregation-bootstrap-port 30001` in models.yaml
- **Commit:** `b9f6e5852`

### Bug 2: SimpleRouter dp_rank Hardcoded to 0
- **File:** `lib/llm/src/kv_router/prefill_router/execution.rs` line ~281
- **Symptom:** `wait_receiver` ~10s (should be ~2s); all prefill on single DP rank
- **Root cause:** `Ok((worker_id, 0))` sends ALL requests to DP rank 0 via `maybe_external_dp_rank_routing`
- **Fix:** `Ok((worker_id, u32::MAX))` — lets SGLang DP controller round-robin
- **Commit:** `87a2ccf4c`
- **Impact:** ALL 101 srt-slurm recipes without `router-mode: kv`

### Bug 3: PrefillRouter Phase Barrier
- **File:** `lib/llm/src/kv_router/prefill_router/mod.rs`
- **Symptom:** ~10% throughput loss
- **Fix:** Phase-independent `record_prefill_worker`/`record_decode_worker`
- **Commit:** `d35481f20`

## Debug Steps

### Step 1: Check Config Alignment
```bash
# What load_balance_method is used?
docker exec bd grep -o 'load_balance_method=.*,' /tmp/prefill.log | head -1

# Is bootstrap port fixed?
docker exec bd grep -o 'disaggregation_bootstrap_port=[0-9]*' /tmp/decode.log | head -1

# Compare with NVIDIA srt-slurm recipes
grep "router-mode\|bootstrap-port\|load-balance" $RECIPE.yaml
```

### Step 2: Check Bootstrap Reachability
```bash
# From decode node, check if prefill bootstrap is reachable
BSPORT=$(docker exec bd grep -o 'disaggregation_bootstrap_port=[0-9]*' /tmp/prefill.log | head -1 | cut -d= -f2)
python3 -c "import socket; s=socket.socket(); s.settimeout(3); s.connect(('$PREFILL_IP', $BSPORT)); print('OK'); s.close()"

# Check decode log for connection errors
docker exec bd grep -c 'query_prefill_dp_ranks.*Error' /tmp/decode.log
```

### Step 3: Add Timing Probes (shared SGLang code)
Use `_patch_decode.py` and `_patch_prefill.py` from `scripts/` to instrument:
- `kv_ready`: receiver bootstrap time (prealloc queue → WaitingForInput)
- `kv_transferred`: KV transfer time (preallocate → Success)
- `sender_ready`: prefill wait for decode receiver (sender create → receiver bootstrap)

```bash
# Patch both sides
DECODE_PY=$(find /sgl-workspace -name decode.py -path '*/disaggregation/*' | head -1)
python3 /workspace/dynamo/scripts/_patch_decode.py $DECODE_PY

PREFILL_PY=$(find /sgl-workspace -name prefill.py -path '*/disaggregation/*' | head -1)
python3 /workspace/dynamo/scripts/_patch_prefill.py $PREFILL_PY
```

### Step 4: Analyze Results
```python
# Parse timing from decode log
import re
lines = open("/tmp/decode.log").readlines()
xfer = [float(m.group(1)) for l in lines if "kv_transferred" in l
        for m in [re.search(r"xfer_ms=([\d.]+)", l)] if m]
print(f"kv_transferred: p50={sorted(xfer)[len(xfer)//2]:.0f}ms mean={sum(xfer)/len(xfer):.0f}ms")

# Parse timing from prefill log
lines = open("/tmp/prefill.log").readlines()
wait = [float(m.group(1)) for l in lines if "sender_ready" in l
        for m in [re.search(r"wait_receiver_ms=([\d.]+)", l)] if m]
print(f"wait_receiver: p50={sorted(wait)[len(wait)//2]:.0f}ms mean={sum(wait)/len(wait):.0f}ms")
```

### Step 5: Diagnosis Table

| wait_receiver | kv_transferred | Likely cause |
|:---:|:---:|---|
| ~2s | ~6s | Normal (prefill compute dominates) |
| ~10s | ~10s | dp_rank=0 bug (all prefill on rank 0) |
| N/A | N/A | Bootstrap unreachable (port race) |
| ~2s | ~2s | Transfer fast but running still low → scheduler issue |

## Reference Performance (DeepSeek-R1-0528, EP8+DPA, MI300X, 1P1D)

| c | Dynamo tok/s | SGLang tok/s | Dynamo vs SGLang |
|:---:|:---:|:---:|:---:|
| 4 | 178 | 175 | +1.9% |
| 16 | 672 | 672 | 0% |
| 32 | 1182 | 1148 | +2.9% |
| 64 | 2080 | 2098 | -0.9% |
| 128 | 2196 | 2064 | +6.4% |

## Container Patching Notes

- `cp -r src dest` creates nested dir if dest exists → use `rm -rf dest && cp -r src dest`
- After cp, `find -name '*.rs' -exec touch {} +` to invalidate cargo cache
- Container SGLang version may differ from workspace `sglang-amd/` → patch in-place, don't replace entire files
- `import time` must go AFTER `from __future__ import annotations`
- Rust `tracing::warn!` is filtered by Dynamo's custom subscriber → use Python `logging.warning` instead
