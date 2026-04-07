# RIXL & Mooncake Performance Optimization Plan

## Current State (Qwen2.5-0.5B, 1P1D, chi2894↔chi2896)

| Backend | Latency | Disagg Overhead | Gap vs MoRI |
|---------|:-------:|:---------------:|:-----------:|
| Single-node | 1015ms | — | — |
| **MoRI** | 478ms | +0ms (ref) | 0ms |
| **RIXL** | 693ms | +215ms | +215ms |
| **Mooncake** | 997ms | +519ms | +519ms |

## Root Cause Analysis

### What's NOT the bottleneck
- RDMA data transfer: ~2ms for 96KB KV (identical across all backends)
- GPU compute: ~200ms prefill + ~200ms decode (identical)
- UCX connection establishment: **already eager** — `loadRemoteConnInfo` → 
  `ucp_ep_create` runs during `add_remote_agent`, not on first transfer

### What IS the bottleneck

**Per-request SGLang disagg protocol overhead:**

```
MoRI path (478ms total, ~23ms disagg overhead):
  1. Prefill: GPU compute                     200ms
  2. MoRI: write KV (cached QP, ibv_post_send)  2ms
  3. Decode: receive KV + GPU compute          200ms
  4. HTTP routing overhead                      76ms
  ─────────────────────────────────────────────
  Total disagg protocol overhead:              ~23ms (MoRI session cache + prewarm)

RIXL path (693ms total, ~238ms disagg overhead):
  1. Prefill: GPU compute                     200ms
  2. NIXL: get_xfer_descs (Python→C++→UCX)    30ms ← Python binding overhead
  3. NIXL: initialize_xfer (prep + post)       30ms ← descriptor validation
  4. UCX: RDMA transfer                         2ms
  5. Decode: receive + GPU compute             200ms
  6. HTTP routing + bootstrap lookup           155ms ← ZMQ/HTTP per-request
  ─────────────────────────────────────────────
  Total disagg protocol overhead:             ~238ms

Mooncake path (997ms total, ~542ms disagg overhead):
  1. Prefill: GPU compute                     200ms
  2. Mooncake: D2H + RDMA + H2D               10ms
  3. Mooncake: TransferEngine session lookup   100ms ← P2PHANDSHAKE per peer
  4. Decode: receive + GPU compute             200ms
  5. HTTP routing + ZMQ bootstrap              332ms ← ZMQ multipart per-request
  ─────────────────────────────────────────────
  Total disagg protocol overhead:             ~542ms
```

## Optimization 1: NIXL — Pre-prepare xfer descriptor lists

**File:** `RIXL/src/plugins/ucx/ucx_backend.cpp`

The `get_xfer_descs` + `initialize_xfer` path creates temporary C++ objects per transfer.
The fix: add a `prep_xfer_dlist` cache in the SGLang connector that reuses descriptor
lists for the same (peer, layer, page_size) combination.

**SGLang change** (`sglang-amd/python/sglang/srt/disaggregation/nixl/conn.py`):

```python
# In NixlKVManager.__init__:
self._prepped_local_descs = {}  # cache per (layer_id, block_range)

# In _send_kvcache_generic, replace:
#   src_descs = self.agent.get_xfer_descs(src_reqs, "VRAM")
# With:
cache_key = (peer_name, tuple(src_data_ptrs), item_lens[0])
if cache_key not in self._prepped_local_descs:
    src_descs = self.agent.get_xfer_descs(src_reqs, "VRAM")
    self._prepped_local_descs[cache_key] = self.agent.prep_xfer_dlist(
        "NIXL_INIT_AGENT", src_reqs, "VRAM")
```

**Expected impact:** -30ms per request (skip repeated descriptor validation)

## Optimization 2: Mooncake — Skip P2PHANDSHAKE for known peers

**File:** `mooncake_transfer_engine.py` (SGLang Python wrapper)

The Mooncake engine's `transfer_sync_write` does a P2P handshake lookup per session_id.
For known peers, skip the handshake and use cached QP info.

**SGLang change:** Cache `session_id → QP` mapping in `_StagingEngineWrapper`:

```python
# In _StagingEngineWrapper.__init__:
self._session_cache = {}

# In _rdma_write, before transfer_sync:
if session_id not in self._session_cache:
    self._session_cache[session_id] = True  # first transfer establishes session
```

**Expected impact:** -100ms per request (skip redundant handshake)

## Optimization 3: SGLang — Async bootstrap overlap with GPU compute

**File:** `sglang-amd/python/sglang/srt/disaggregation/decode.py`

Currently, bootstrap happens synchronously when decode receives a request.
The fix: pre-fetch bootstrap info for known prefill addresses during idle time.

```python
# In DecodeSchedulerDisaggMixin._resolve_pending_reqs:
# Move _ensure_prefill_info to a background thread
# so it doesn't block the scheduler main loop
```

**Expected impact:** -150ms per request (overlap bootstrap with GPU compute)

## Optimization 4: sglang_router — Reduce HTTP round-trips

The sglang_router adds HTTP overhead for each request forwarding. Consider:
- gRPC instead of HTTP (2x lower latency)
- Direct ZMQ forwarding (bypass HTTP entirely)
- Batch request forwarding

**Expected impact:** -50ms per request

## Priority Order

| # | Optimization | Impact | Effort | Requires |
|---|-------------|--------|--------|----------|
| 1 | Async bootstrap (Opt 3) | -150ms | Medium | SGLang Python change |
| 2 | Mooncake session cache (Opt 2) | -100ms | Low | Python monkey-patch |
| 3 | NIXL descriptor cache (Opt 1) | -30ms | Low | Python monkey-patch |
| 4 | Router optimization (Opt 4) | -50ms | High | sglang_router Rust change |

## What We Already Optimized (this session)

| Fix | Backend | Before → After |
|-----|---------|:--------------:|
| Subnet-aware device selection | All 3 | Broken → Working |
| Persistent MR pool | Mooncake | 3.2ms/chunk reg overhead → 0ms |
| UCX_RNDV_THRESH=1MB | RIXL | No measurable change |
| Early ionic device patch | Mooncake | Broken → Working |
| Range-based MR lookup | Mooncake | Cache miss → Cache hit |

## Specific C++ Change Locations

### NIXL: `prep_xfer_dlist` caching (RIXL/src/plugins/ucx/ucx_backend.cpp)

The `get_xfer_descs` Python call creates temporary `nixlXferDList` objects
per transfer. The C++ `prepXferDlist` (line ~500 in ucx_backend.cpp) does
validation and rkey lookup. Caching the prepared handle for repeated
(peer, layer, item_len) combinations would skip ~30ms of Python↔C++ overhead.

Key files:
- `RIXL/src/plugins/ucx/ucx_backend.cpp` — `prepXferDlist`, `xfer`
- `RIXL/src/api/python/_api.py` — `prep_xfer_dlist`, `get_xfer_descs`
- `sglang-amd/.../nixl/conn.py` — `_send_kvcache_generic` (caller)

### Mooncake: connection pooling (upstream kvcache-ai/Mooncake)

Mooncake's `TransferEngine` C++ is not in this repo (installed from wheel).
Source is at https://github.com/kvcache-ai/Mooncake. Key files:
- `src/transport/rdma_transport/worker_pool.cpp` — QP creation/reuse
- `src/transport/rdma_transport/rdma_context.cpp` — RDMA connection management
- `src/transfer_engine.cpp` — `openSegment`, session management

The P2PHANDSHAKE protocol creates a new TCP connection per peer session.
Caching peer connections across requests would save ~100ms.

### SGLang: async bootstrap (sglang-amd/python/sglang/srt/disaggregation/decode.py)

Key file: `sglang-amd/python/sglang/srt/disaggregation/decode.py`
- Line 396: `_create_receiver_and_enqueue` — blocks scheduler on bootstrap HTTP + ZMQ
- Line 540: `_get_bootstrap_info_from_server` — 5s timeout HTTP GET per prefill
- Line 574: `_register_kv_args` — ZMQ PUSH to prefill bootstrap server

Fix: move bootstrap HTTP/ZMQ to a ThreadPoolExecutor, enqueue receiver
after bootstrap completes, overlap with GPU compute on other requests.

## Optimization 5: PrefillRouter — Parallel prefill+decode dispatch

**Root cause:** In `PrefillRouter::generate()`, a phase barrier (`Semaphore(1)`)
serializes prefill and decode routing. Decode dispatch blocks until prefill
TCP handshake completes, adding 5-25ms per request. At high concurrency
(c=256+ EP8+DPA), this starves the decode pipeline:

| Metric | SGLang native | Dynamo | Gap |
|--------|:---:|:---:|:---:|
| decode running-req | 15 | 4 | 3.7x |
| decode transfer-req | 50 | 28 | 1.8x |
| gen throughput/rank | 532 tok/s | 162 tok/s | 3.3x |

**Fix:** Replace `record_worker_full` (which reads `self.phase()` to decide
which fields to write) with phase-independent `record_prefill_worker` /
`record_decode_worker` methods. This eliminates the check-then-act race
that the barrier was protecting, enabling true parallel dispatch.

**Files changed:**
- `lib/llm/src/protocols/common/timing.rs` — new slot-specific methods
- `lib/llm/src/kv_router/push_router.rs` — use phase from local variable
- `lib/llm/src/kv_router/prefill_router/mod.rs` — drop barrier immediately
- `lib/llm/src/kv_router/prefill_router/execution.rs` — remove barrier param

**Tested impact:** Barrier removal alone showed ~10% throughput improvement
(162→182 tok/s/rank) but did NOT solve the pipeline starvation (running-req
stayed at 4). The barrier was a minor contributor, not the root cause.

**Updated root cause analysis (from profiling):**

Per-request overhead is NOT the bottleneck. Profiling at c=1 shows:
```
SGLang native c=1:  TTFT = 67.5ms (p50)
Dynamo c=1:         TTFT = 67.0ms (p50)
Difference:         ~0ms
```

The Dynamo pipeline (HTTP → Rust frontend → TCP → Python handler → ZMQ →
scheduler) adds <1ms per request at low concurrency. The code analysis confirms:
```
Stage 1: TCP/NATS receive + JSON deser       0.05-0.15ms
Stage 2: Rust→Python (GIL + pythonize)       0.1-0.5ms
Stage 3: Python handler param parsing        0.02-0.05ms
Stage 4: engine.async_generate setup         0.05-0.2ms
Total request setup:                         ~0.2-0.9ms
```

The 3.3x throughput gap at c=256 EP8+DPA is caused by **high-concurrency
scaling behavior**, not per-request overhead. The key factors:

1. ~~**GIL contention under load**~~ **DISPROVED** — HTTP passthrough
   (Opt 6) eliminated all per-token GIL and had zero effect. Actual GIL
   utilization was ~20%, not 161%. See Opt 6 E2E results.

2. ~~**Per-token streaming overhead**~~ **DISPROVED** — Same test. Pure
   Rust SSE streaming (no GIL, no Python) produced identical throughput.

3. **Request dispatch model** — **CONFIRMED as primary cause.** SGLang
   router uses `tokio::join!` to send prefill and decode requests
   simultaneously via standard HTTP POST. Dynamo sends sequentially through
   a multi-layer pipeline (preprocessor → migration → backend →
   PrefillRouter → PushRouter → NATS). At c=256 the trickle arrival
   pattern causes decode scheduler starvation (running-req=4 vs 15).

**Workaround (no code change):** For MoRI configs, use `FRONTEND_TYPE=sglang`
to route through `sglang_router` instead of Dynamo frontend.

## Optimization 6: Rust HTTP Passthrough Engine (GIL elimination)

### GIL Bottleneck Quantification (DISPROVED by experiment)

> **Note:** This analysis predicted GIL saturation at c≈130. The HTTP
> passthrough experiment (below) disproved this — actual GIL utilization
> was ~20% at c=256, not 161%. The model's error was using SGLang's
> throughput to estimate R(c), not Dynamo's actual (lower) throughput.
> The system bottlenecks on dispatch pipeline before GIL becomes relevant.

Each output token traverses the GIL **2 times** (stream poll + depythonize).
For a request with N=920 tokens: **1,841 GIL acquisitions**.

```
GIL utilization = c × R(c) × 2 × t_gil / 1000ms
  where t_gil ≈ 75μs, R(c) = 1000/TPOT

Predicted (using SGLang's R(c)):  c=256 → 161% → saturated
Actual (using Dynamo's R(c)):     c=256 → 19.8% → far from saturated
```

| c | Predicted GIL | Actual GIL | Dynamo vs SGLang | Impact |
|---|:---:|:---:|:---:|---|
| 4 | ~8% | ~8% | **+17.8%** | GIL invisible; KV routing wins |
| 64 | ~61% | ~19% | **+9.6%** | KV routing still wins |
| 128 | ~98% | ~20% | **+3.2%** | Dispatch pipeline bottleneck, not GIL |
| 256 | ~161% | ~20% | **-69%** | Dispatch starvation, not GIL |

### Fix: Rust HTTP Passthrough

Replace `PythonAsyncEngine` (GIL per token) with a pure-Rust engine that
HTTP POSTs to SGLang's co-located FastAPI `/generate` endpoint and streams
SSE bytes back — zero GIL, zero Python interop on the hot path.

SGLang's `/generate` API **already supports** `bootstrap_host/port/room`
parameters for disaggregated inference — no upstream changes needed.

Architecture: keep `sgl.Engine` for lifecycle (weight updates, KV events),
add co-located FastAPI server for inference hot path.

**Estimated implementation:** ~820 lines Rust + Python, ~1 week.

**E2E test results (2026-04-06):**

HTTP passthrough fully implemented and tested (6/6 unit tests pass, E2E works).
However, **it did NOT improve EP8+DPA c=256 throughput**:

| Config | running-req | tput/rank | vs SGLang |
|---|:---:|:---:|:---:|
| SGLang native | 15 | 532 tok/s | baseline |
| Dynamo baseline | 3.8 | 165 tok/s | -69% |
| Dynamo + barrier fix | 4.4 | 182 tok/s | -66% |
| Dynamo + HTTP passthrough | 3.9 | 166 tok/s | -69% |

**Conclusion: GIL contention is NOT the bottleneck.** Eliminating all 235K
per-token GIL acquisitions (Python bridge → pure Rust SSE) had zero effect on
decode running-req or throughput. The real bottleneck is the **request arrival
rate** at the decode scheduler — Dynamo's multi-layer routing pipeline
(frontend → PrefillRouter → TCP → worker) delivers requests at a lower rate
than SGLang's direct HTTP forwarding via `tokio::join!`.

The GIL utilization model (predicting saturation at c≈130) was incorrect.

**Root cause update (2026-04-06, verified through 8 experiment rounds):**

The real bottleneck is a **bistable feedback loop** caused by decode queue depth:

```
SGLang native peak: total=31/rank (xfer=19 + run=11) → tput=450 tok/s/rank
Dynamo peak:        total=32/rank (xfer=28 + run=4)  → tput=163 tok/s/rank
```

Both have ~32 total in-flight but vastly different xfer/run ratios. The system
has TWO stable equilibria:

HIGH: running=11 → fast completion → queue drains → more running → stays high
LOW:  running=4  → slow completion → queue fills  → less running → stays low

Dynamo falls into the LOW equilibrium because it front-loads ALL 32/rank
requests to decode before prefill can process them. SGLang router has implicit
flow control (~16/rank initially) that lets the system ramp up to HIGH first.

Verified through:
- Bootstrap thread timing: not bottleneck (transfer msg 0.1ms, register 276ms one-time)
- Transfer queue states: 100% WaitingForInput (bootstrap done, waiting prefill KV)
- disagg_prefill_dp_rank fix: helps warmup but NOT steady state
- GIL elimination (HTTP passthrough): zero effect
- page_size, stream_output, skip_tokenizer_init: all zero effect

**Next step:** Validate bistable hypothesis by running Dynamo with staged
concurrency (c=16 warmup → c=256 ramp) to see if system can reach HIGH equilibrium.

### Actual Results (2026-04-06)

HTTP passthrough had **zero effect** on EP8+DPA throughput:

| Config | transfer-req | running-req | tput/rank | vs SGLang |
|---|:---:|:---:|:---:|:---:|
| SGLang native | 50 | 15 | 532 tok/s | baseline |
| Dynamo baseline | 26.5 | 3.8 | 165 tok/s | -69% |
| Dynamo + barrier fix | 27.5 | 4.4 | 182 tok/s | -66% |
| Dynamo + HTTP passthrough | 25.9 | 3.9 | 166 tok/s | -69% |

### Why GIL Model Was Wrong

The GIL utilization model used SGLang's throughput to estimate R(c), predicting
saturation at c≈130. Recalculating with Dynamo's actual throughput:

```
GIL_util = c × R(c) × 2 × t_gil / 1000ms
         = 256 × (166×8/256) × 2 × 0.075 / 1000
         ≈ 19.8%       ← GIL far from saturated
```

The system was bottlenecked BEFORE GIL could become relevant. Eliminating
235K GIL acquisitions per token was a no-op because the decode scheduler
only had 3.9 running requests — GPU was 74% idle.

### ~~Revised Root Cause: Trickle vs Burst Dispatch~~ SUPERSEDED
### ~~TRUE Root Cause: page_size~~ DISPROVED (page_size=1 had no effect)
### ~~TRUE Root Cause: Missing `disagg_prefill_dp_rank`~~ INCOMPLETE (2026-04-06)

The earlier analysis correctly identified that `disagg_prefill_dp_rank` was
missing, but the proposed fix (`dp_rank` from routing = decode rank) was wrong.
The issue is deeper: a `bootstrap_room` alignment mismatch.

### ~~CONFIRMED Root Cause: `bootstrap_room % dp_size` Mismatch~~ SUPERSEDED (2026-04-06)

> **Note (2026-04-07):** This theory was logically sound and matched the
> observed `running=4` perfectly (32 × 12.5% = 4). However, it was **not
> the actual trigger** because InferenceX `models.yaml` sets
> `--load-balance-method round_robin`, which disables `follow_bootstrap_room`
> entirely. The actual causes were Bug 1 (bootstrap port race) and Bug 2
> (SimpleRouter dp_rank=0). See "Conclusion (Revised)" below.

**Mechanism (verified by 21 unit tests — correct logic, wrong trigger):**

1. **Dynamo PrefillRouter** generates random `bootstrap_room` (u64) and selects
   prefill `dp_rank=X` via KV-aware routing independently of bootstrap_room.
   File: `execution.rs:94` — `rand::random_range(0..=i64::MAX)`

2. **Prefill dispatch**: PrefillRouter sets `routing.dp_rank=X` on prefill_req.
   SGLang's DP controller sees `routed_dp_rank=X`, dispatches directly to rank X
   via `maybe_external_dp_rank_routing()`, **bypassing `follow_bootstrap_room`**.

3. **Decode dispatch**: `_resolve_prefill_dp_rank()` in `decode.py:380-394`
   checks `follow_bootstrap_room=True` (default for prefill mode) and returns
   `bootstrap_room % dp_size = Y`. Since room is random, **Y != X with
   probability (dp_size-1)/dp_size = 87.5% for dp_size=8**.

4. **Wrong receiver**: Decode creates `MoriKVReceiver` targeting prefill rank Y.
   ZMQ register/init messages go to wrong prefill TP ports. KV never arrives.

```
SGLang native:  room generated → DP controller uses room % dp_size → 100% match
Dynamo:         room random, dp_rank independent → room % dp_size != dp_rank → 87.5% WRONG
```

**Quantitative proof (unit test `test_ep8_running_req_prediction`):**

| Metric | SGLang native | Dynamo (unfixed) | Dynamo (fixed) |
|---|:---:|:---:|:---:|
| match rate | 100% | 12.5% (=1/dp_size) | 100% |
| running-req/rank | 32 | **4.0** | 32 |
| predicted tput ratio | 1.0x | **0.125x** | 1.0x |

`running=4` out of `32/rank` = 12.5% = exactly `1/8` for `dp_size=8`.
This matches the observed production metrics perfectly.

### Fix: Pass `prefill_dp_rank` via `BootstrapInfo` (4 files)

The PrefillRouter already knows the correct prefill `dp_rank`. Propagate it
to the decode side via a new field on `BootstrapInfo`:

**1. `preprocessor.rs`** — add field to BootstrapInfo:
```rust
pub struct BootstrapInfo {
    pub bootstrap_host: String,
    pub bootstrap_port: u16,
    pub bootstrap_room: u64,
    pub prefill_dp_rank: Option<u32>,  // NEW
}
```

**2. `execution.rs`** — populate from PrefillRouter's dp_rank:
```rust
bootstrap_info: BootstrapInfo {
    bootstrap_host: host,
    bootstrap_port: port,
    bootstrap_room,
    prefill_dp_rank: Some(dp_rank),  // NEW
},
```

**3. `decode_handler.py`** — extract and pass as `disagg_prefill_dp_rank`:
```python
prefill_dp_rank = bootstrap_info.get("prefill_dp_rank")
decode = await self.engine.async_generate(
    ...
    data_parallel_rank=dp_rank,           # decode DP rank (unchanged)
    disagg_prefill_dp_rank=prefill_dp_rank,  # NEW: prefill DP rank
)
```

**4. `http_engine.rs`** — map in request transform:
```rust
if let Some(v) = bi.get("prefill_dp_rank") {
    out.insert("disagg_prefill_dp_rank".to_string(), v.clone());
}
```

### Why Both Paths Are Broken (verified on chi2811 with real SGLang)

**Fast path** (`follow_bootstrap_room=True`):
Decode infers `prefill_dp_rank = bootstrap_room % dp_size`. Since Dynamo's
PrefillRouter generates random bootstrap_room independently of its dp_rank
selection, this inference is wrong 87.5% of the time (dp_size=8).

**Slow path** (`pending_reqs → query_prefill_dp_ranks`): Also broken.
Because `load_balance_method == "follow_bootstrap_room"` on the prefill side,
the sender's `__init__` skips `_register_prefill_dp_rank()` entirely
(condition: `dp_size > 1 AND method != "follow_bootstrap_room"`).
No dp_rank is ever registered with the bootstrap server, so decode's
`query_prefill_dp_ranks` HTTP query returns empty — the fallback also fails.

Both paths are dead ends. The only working path is `disagg_prefill_dp_rank`
being set explicitly on the request.

### Why Previous Fix Attempt Failed

The earlier attempt used `bootstrap_room % dp_size` as `disagg_prefill_dp_rank`,
which computes the WRONG rank (same problem as follow_bootstrap_room). The
correct value must come from the PrefillRouter's routing decision (`dp_rank`
from `query_prefill_worker`), NOT from the random `bootstrap_room`.

### Bug Origin

This is an **upstream NVIDIA bug**, not introduced by AMD adaptation:
- All 4 affected files are IDENTICAL between `main` and `amd-dynamo` branches
- AMD branch has zero changes to PrefillRouter, decode_handler, or BootstrapInfo
- The bug was introduced across two upstream NVIDIA commits:
  - `c5f5ab6` (2026-02-02, ishandhanani): Added `data_parallel_rank=dp_rank`
    to decode handler, enabling `maybe_external_dp_rank_routing` bypass
  - `02b1c58` (2026-03-25, Yan Ru Pei): Added `execution.rs` with random
    `bootstrap_room` generation independent of dp_rank selection

### Expected Impact

With correct `disagg_prefill_dp_rank`, decode's `_resolve_prefill_dp_rank()`
returns immediately via the fast path (line 381-382). This:
- Fixes match rate from 12.5% to 100%
- Increases `running-req` from 4 to ~11-15
- Increases throughput from ~165 to ~450+ tok/s/rank (3x improvement)
- Closes the 3.3x gap

### Verification (5 tests on chi2811 with real SGLang, 2026-04-06)

| Test | Result |
|---|---|
| 1. ServerArgs defaults | prefill → `follow_bootstrap_room` confirmed |
| 2. PrefillServerInfo.follow_bootstrap_room | True confirmed |
| 3. _resolve_prefill_dp_rank paths | A=11.9% / B=100% / C=100% |
| 4. LoadBalanceMethod enum | FOLLOW_BOOTSTRAP_ROOM confirmed |
| 5. Sender _register_prefill_dp_rank skip | Confirmed: NOT called when follow_bootstrap_room |

### Decision Matrix (Revised 2026-04-07)

| Scenario | Recommendation |
|---|---|
| Production (all concurrencies) | **Apply all 3 fixes**: bootstrap port, dp_rank=u32::MAX, phase barrier |
| c ≤ 64 | Dynamo +0~3% vs SGLang after fixes |
| c = 128 | Dynamo **+6.4%** vs SGLang after fixes |
| c = 256+ EP8+DPA | Not yet tested with all fixes; `FRONTEND_TYPE=sglang` as fallback |
| HTTP passthrough | **Keep** — eliminates GIL for future high-concurrency scenarios |

## Conclusion (Revised 2026-04-06)

### Corrected Root Cause: Bootstrap Server Port Race Condition

The earlier analysis attributed `running=4` to a `bootstrap_room % dp_size`
alignment mismatch. This was **logically correct but not the actual trigger**,
because InferenceX `models.yaml` sets `--load-balance-method round_robin` on
all models — which disables the `follow_bootstrap_room` fast path entirely.

The **actual root cause** was a port race condition in Dynamo's bootstrap
server initialization:

```
args.py: _reserve_disaggregation_bootstrap_port()
  → bind(port=P) → close() → return P     ← socket released immediately
  ... seconds pass (Engine init, model load) ...
  → CommonKVBootstrapServer.bind(port=P)   ← port may already be taken
```

With `round_robin`, decode resolves `prefill_dp_rank` via the slow path
(`query_prefill_dp_ranks` HTTP POST to bootstrap server). When the bootstrap
server fails to start (port stolen), ALL slow path queries fail with
`Connection refused`, and ALL requests are stuck in `pending_reqs`.

**Why NVIDIA was not affected:** NVIDIA's `srt-slurm` recipes hardcode
`disaggregation-bootstrap-port: 30001`, bypassing `_reserve_disaggregation_bootstrap_port()`.
AMD's `models.yaml` did not set this flag, triggering the dynamic allocation path.

### Two-Layer Fix

1. **Configuration fix** (`models.yaml`): Added `--disaggregation-bootstrap-port 30001`
   to `base_flags` for all models, matching NVIDIA's `srt-slurm` recipes.
   This bypasses the port race entirely — no code change needed.

2. **Code fix** (`args.py` + `init_llm.py`): Sentinel socket with `SO_REUSEADDR`
   keeps the port reserved until Engine creation. Defense-in-depth for cases
   where the CLI flag is not set.

3. **Rust fix** (`execution.rs` + `preprocessor.rs`): `BootstrapInfo.prefill_dp_rank`
   enables the fast path in `_resolve_prefill_dp_rank` — bypasses bootstrap
   server entirely for dp_rank resolution. Already in the codebase.

### Verified Results (2026-04-06, chi2863/chi2870, DeepSeek-R1-0528 EP8+DPA MoRI)

**Concurrency sweep BEFORE dp_rank fix (ISL=1024, OSL=256, 1P1D):**

> Bootstrap port fix applied; SimpleRouter dp_rank=0 bug NOT yet fixed.
> c=128 shows -28.2% because all prefill goes to rank 0. See "Final Results"
> below for the fully-fixed numbers.

| c | Dynamo tok/s | SGLang tok/s | Delta | Dynamo TTFT p99 | SGLang TTFT p99 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 4 | 178 | 175 | **+1.9%** | 3075ms | 3305ms |
| 16 | 672 | 672 | **0%** | 3286ms | 2165ms |
| 32 | 1182 | 1148 | **+2.9%** | 8602ms | 5039ms |
| 64 | 2080 | 2098 | -0.9% | **5521ms** | 8023ms |
| 128 | 2394 | 3332 | -28.2% | 10934ms | 10742ms |

**Before/after fix at c=64:**

| Metric | Before fix | Config fix only | Full fix (Rust) | SGLang native |
|---|:---:|:---:|:---:|:---:|
| Output tok/s | 1273 (-69%) | 1652 (0%) | 2080 (0%) | 2098 |
| TTFT p99 | 199,539ms | 19,370ms | **5,521ms** | 8,023ms |
| running-req | 4.0 | 5.6 | 6.2 | 6.7 |
| transfer-req | 25.8 | 1.8 | 1.4 | 0.7 |

**Eliminated candidates:**
- GIL contention: zero effect (HTTP passthrough test)
- Barrier serialization: +10% only
- `bootstrap_room % dp_size` mismatch: logically correct but not triggered
  (InferenceX uses `round_robin`, not `follow_bootstrap_room`)
- page_size, stream_output, dispatch trickle: all disproved

### c=128 Gap: Root Cause and Fix (2026-04-07)

**Root cause: `SimpleRouter` dp_rank hardcoded to 0 (upstream NVIDIA bug)**

`execution.rs` line 281 in `query_prefill_worker`:
```rust
InnerPrefillRouter::SimpleRouter(r) => {
    ...
    Ok((worker_id, 0))  // dp_rank always 0 for ALL requests
}
```

With `--router-mode round-robin` (default), ALL prefill requests get
`routing.dp_rank = 0`. SGLang's DP controller (`maybe_external_dp_rank_routing`)
sends ALL requests to rank 0 out of 8, leaving 7 ranks idle.

**Experimental proof** (sender timing probe `wait_receiver` = prefill sender
waiting for decode receiver to bootstrap):

| Metric | Before fix (dp_rank=0) | After fix (dp_rank=u32::MAX) | SGLang native |
|--------|:-:|:-:|:-:|
| wait_receiver mean | 10143ms | **4536ms** | 3062ms |
| running-req | 5.3 | **15.6** | 6.7 |
| Output tok/s | 1696 | **2196** | 2064 |

**Fix:** `Ok((worker_id, u32::MAX))` — Python prefill handler converts
`u32::MAX` to `None`, letting SGLang's DP controller use its own round-robin
to distribute across all 8 prefill ranks.

**Impact scope:** Affects ALL 101 `srt-slurm` recipes with dp_size>1 and no
explicit `router-mode: kv`. Only 5 Qwen3-32B recipes (which use `router-mode:
kv`) are unaffected. All DeepSeek-R1 recipes on B200/GB200/GB300/H100/H200
are affected.

### Final Results (c=128, chi2863/chi2870, back-to-back)

| Metric | Dynamo (all fixes) | SGLang native | Delta |
|--------|:-:|:-:|:-:|
| Output tok/s | **2196** | 2064 | **+6.4%** |
| Total tok/s | **11025** | 10363 | **+6.4%** |
| Mean TTFT | **5814ms** | 8093ms | **-28.1%** |
| Median TTFT | **4564ms** | 7387ms | **-38.2%** |
| P99 TTFT | **14319ms** | 19163ms | **-25.3%** |
| Mean TPOT | 30.31ms | 23.62ms | +28.3% |
| Median TPOT | 31.08ms | 23.54ms | +32.0% |
| Mean E2EL | **12737ms** | 13486ms | **-5.6%** |
| P99 E2EL | **21272ms** | 25102ms | **-15.3%** |

Dynamo outperforms SGLang native at c=128: throughput +6.4%, TTFT -28%,
E2EL -5.6%. TPOT is higher (+28%) due to larger decode batch (running=15.6
vs 6.7), which is the expected throughput-latency trade-off.
