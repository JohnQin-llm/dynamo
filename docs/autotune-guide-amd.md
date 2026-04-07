# Dynamo Autotune Guide for AMD MI355X

## What: The Tuning Problem

Dynamo disaggregated serving has **12+ interacting parameters** that determine throughput and latency. Getting them wrong causes 2-8x performance loss. Getting them right requires understanding how they interact across the prefill/decode pipeline.

**Core metrics** (Pareto axes for optimization):
- **X axis**: `total_tflops_est` — derived from `total_token_throughput × flops_per_token / 1e12`
- **Y axis**: `interactivity` — `1000 / median_tpot_ms` (tokens/second per user)

**Constraint metrics** (must stay within bounds):
- `p99_ttft_ms` — first token latency
- `p99_tpot_ms` — per-token latency tail
- `rho_est` — decode load factor (>0.9 = congestion zone)

## Why: Lessons from NVIDIA srt-slurm

NVIDIA's `srt-slurm` repository contains 483 recipe YAML files, each tuned for a specific (hardware × model × concurrency × objective) combination. Key patterns:

### Pattern 1: Per-Concurrency Recipe Switching

NVIDIA never uses one config for all concurrencies. From `nvidia-master.yaml`:

```yaml
# Low concurrency: many decode workers, small batch
- conc-list: [1, 4, 8, 16, 32, 64, 128, 256]
  prefill: { num-worker: 1 }
  decode: { num-worker: 9 }
  additional-settings:
  - "CONFIG_FILE=recipes/h200/1k1k/low-latency-1p9d.yaml"

# High concurrency: fewer decode workers, large batch, DP-attention
- conc-list: [128, 256, 512, 1024, 2048]
  prefill: { num-worker: 1, dp-attn: true }
  decode: { num-worker: 6, dp-attn: true }
  additional-settings:
  - "CONFIG_FILE=recipes/h200/1k1k/bs256-1p6d-dep.yaml"
```

### Pattern 2: Coupled Parameter Constraints

In every NVIDIA recipe, these parameters are always set together:

| Parameter | Rule | Violation Cost |
|-----------|------|----------------|
| `max-running-requests` | Must ≤ `cuda-graph-max-bs` × dp_size | CUDA graph miss → 2-5x slowdown |
| `cuda-graph-max-bs` | Must cover actual per-rank batch size | Eager fallback on miss |
| `mem-fraction-static` | Lower for prefill (0.6-0.82), higher for decode (0.82-0.90) | OOM or underutilized VRAM |
| `chunked-prefill-size` | Scales with ISL and prefill capacity | Too small = more batches; too large = latency spike |

**Verified coupling** from H200 recipes:

| Recipe | Prefill mrr | Decode mrr | Decode graph-bs | Decode mem |
|--------|:-----------:|:----------:|:---------------:|:----------:|
| low-latency-1p9d | 256 | 256 | 256 | 0.82 |
| bs256-1p6d-tp | 512 | 512 | 512 | 0.82 |
| bs256-1p6d-dep | 512 | 512 | 512 | 0.82 |
| bs128-1p1d-dep (8k1k) | 16 | 256 | 256 | 0.88 |

Note: `max-running-requests == cuda-graph-max-bs` in every recipe. No exceptions.

### Pattern 3: Prefill dp_size = 1 (on NVIDIA)

NVIDIA recipes set prefill `dp-size: 1` even when decode uses DP-attention with `dp-size: 8/16`. This avoids the dp_rank routing complexity on the prefill side. AMD's configuration uses `dp-size: 8` for both prefill and decode, which triggered the dp_rank=0 hardcode bug (PR #7617, fixed in `b9f6e585`).

### Pattern 4: stream-interval Tuning

| Role | NVIDIA Value | Purpose |
|------|:------------:|---------|
| Prefill | commented out (default) | Prefill doesn't stream tokens |
| Decode | 10 | Batch SSE flush every 10 tokens — balances latency vs overhead |

AMD's `models.yaml` doesn't set `stream-interval`, using the default (1). This means every token triggers an SSE flush — higher overhead under high concurrency.

## How: AMD Autotune Methodology

### Tier 0: Fix Known Bugs First

Before any tuning, verify these are in place:

| Fix | Check | Impact if Missing |
|-----|-------|-------------------|
| `--disaggregation-bootstrap-port 30001` | In `base_flags` | Bootstrap port race → running=4 |
| dp_rank = u32::MAX sentinel | `execution.rs` L293 | DP prefill pinned to rank 0 → 7/8 waste |
| `_rebuild.sh` after workspace changes | Containers rebuilt | Old Rust binary used |

### Tier 1: Capacity Parameters (Biggest Impact)

These 4 parameters explain ~80% of throughput variance:

#### 1. `prefill.max_running_requests`

**What it controls**: How many prefill requests can run concurrently per worker.

**Constraint**: `max_running ≤ cuda_graph_bs_max × dp_size`

For AMD DP8: `cuda_graph_bs: "1 2 3"` → max per-rank bs = 3 → `max_running ≤ 3 × 8 = 24`.

To increase beyond 24, **must also expand** `cuda_graph_bs`:
```yaml
# Example: max_running=48 requires graph coverage to bs=6
dp:
  max_running_requests: 48
  cuda_graph_bs: "1 2 3 4 5 6"
```

**Search space**: `[16, 24, 32, 48]` (with matching graph expansion)

#### 2. `decode.cuda_graph_bs_range` end

**What it controls**: Maximum decode batch size that uses CUDA graphs.

**Constraint**: `decode_max_running = cuda_graph_bs_end × decode_tp`

Current: `1-160` → `decode_max_running = 160 × 8 = 1280`.

**Search space**: `[128, 160, 192, 256]`

#### 3. `decode.mem_fraction_static`

**What it controls**: Fraction of GPU VRAM pre-allocated for KV cache.

Higher = more KV cache slots = more concurrent decode. Lower = more room for graph capture.

**Search space**: `[0.82, 0.85, 0.88, 0.90]`

#### 4. Worker split (topology)

**What it controls**: Prefill:Decode node ratio.

| Split | Best For |
|-------|---------|
| 1P:9D | Low latency (c ≤ 64) |
| 1P:6D | Mid throughput (c 128-512) |
| 1P:1D DEP | Max throughput (c 512+) |
| 2P:3D | Long context (8k1k, c 32-128) |

### Tier 2: Pipeline Parameters (Secondary Impact)

#### 5. `stream-interval`

**What it controls**: How often decode sends SSE token chunks.

- `1` (current AMD default): every token → high overhead at c=128+
- `10` (NVIDIA standard): every 10 tokens → lower overhead
- `20-30`: even lower overhead but higher perceived latency

**Search space**: `[1, 5, 10, 20]`

#### 6. `chunked-prefill-size`

**What it controls**: Maximum tokens processed in one prefill step.

- Larger: fewer prefill steps, higher throughput, but longer per-step latency
- Smaller: more prefill steps, lower per-step latency, lower throughput

NVIDIA uses `32768` for 8k1k, `163840` for 1k1k. AMD uses formula-based (`MORI_MAX_DISPATCH_TOKENS × TP_SIZE = 131072`).

**Search space**: `[0.5×, 1.0×, 2.0×]` of current value

### Tier 3: Diagnostic Metrics (Explains Why)

For each candidate, compute:

| Metric | Formula | Healthy | Warning |
|--------|---------|:-------:|:-------:|
| `rho_est` | `output_tput × median_tpot_s / C_step` | < 0.7 | > 0.9 |
| `capacity_margin` | `C_step - running_req_mean` | > 100 | < 10 |
| `arrival_cv2_est` | `Var(service) / (mean_service² × concurrency)` | < 0.1 | > 0.5 |

Where `C_step = min(decode_max_running, cuda_graph_cap)`.

## How: Running the Autotune

### Two-Stage Search

**Stage 1** (global): Grid search over Tier 1 parameters
```bash
python3 scripts/autotune/autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner both \
  --prefill-max-running-list 16,24,32 \
  --decode-cg-end-list 128,160,192,256 \
  --decode-mem-list 0.82,0.85,0.88
```

**Stage 2** (local): Around Stage 1 Pareto seeds, search Tier 2 parameters
```bash
# Enabled by default (disable with --disable-stage2)
# Searches stream-interval, chunked-prefill-size multipliers, worker splits
--stage2-stream-interval-list 1,10,20 \
--stage2-chunked-prefill-mult-list 0.5,1.0,2.0 \
--stage2-worker-split-list 1:1,1:2,2:1
```

### Output

`scripts/autotune/best.yaml` contains per-runner:
- **Pareto front**: all non-dominated points
- **Recommended profiles**: `balanced`, `max_tflops`, `max_interactivity`
- **Diagnostics**: `rho_est`, `capacity_margin`, `arrival_cv2_est` for each point

### Quick Start (Minimal Cost)

```bash
# 3 candidates only — verify the pipeline works
python3 scripts/autotune/autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner dynamo \
  --max-candidates 3 \
  --disable-stage2 \
  --warmup-sleep 30
```

## Key Differences: AMD vs NVIDIA Configuration

| Aspect | NVIDIA srt-slurm | AMD models.yaml | Impact |
|--------|:-:|:-:|--------|
| Prefill dp_size | **1** | **8** | NVIDIA avoids dp_rank routing complexity |
| Per-concurrency recipe | **Yes** (per conc-list) | **No** (one config) | NVIDIA optimizes each operating point |
| `stream-interval` | **10** | **default (1)** | AMD has higher SSE overhead |
| `cuda-graph-max-bs` | **= max-running-requests** | **Separate** | AMD can have graph misses |
| `chunked-prefill-size` | **Per-recipe** (32K-262K) | **Formula-based** (131K) | NVIDIA tunes per ISL/concurrency |
| Bootstrap port | **Fixed 30001** | **Fixed 30001** (after fix) | Was dynamic before fix |
| Transfer backend | **NIXL** | **MoRI** | Different RDMA stack |
| Nodes per job | **2-12** | **2** | NVIDIA has more prefill headroom |

## Appendix: Parameter Reference Card

### Prefill Side

| Parameter | AMD Default (DP8) | NVIDIA Range | Notes |
|-----------|:-:|:-:|-------|
| `max_running_requests` | 24 | 2-512 | Must match cuda_graph_bs |
| `cuda_graph_bs` | "1 2 3" | varies | Per-rank; 24/8=3 per rank |
| `mem_fraction_static` | 0.80 | 0.60-0.85 | Prefill needs less (no long KV) |
| `chunked_prefill_size` | 131072 | 2048-262144 | Higher for 1k1k, lower for 8k1k |
| `disable_radix_cache` | true | true | Standard for disagg prefill |

### Decode Side

| Parameter | AMD Default (DP8) | NVIDIA Range | Notes |
|-----------|:-:|:-:|-------|
| `max_running_requests` | 1280 (=160×8) | 2-512 | Controls max batch |
| `cuda_graph_bs_range` | 1-160 | 2-512 | Must cover actual batch sizes |
| `mem_fraction_static` | 0.85 | 0.75-0.90 | Higher = more KV cache |
| `stream-interval` | default (1) | 10 | SSE flush frequency |

### Derived Constraints

```
prefill_per_rank_bs_max = prefill_max_running / prefill_dp_size
→ Must be covered by prefill cuda_graph_bs

decode_per_rank_bs_max = decode_cuda_graph_bs_end
→ decode_max_running = decode_per_rank_bs_max × decode_tp

rho_est = (output_throughput × median_tpot_s) / decode_max_running
→ Must be < 1.0 for stability; < 0.7 for burst tolerance
```
