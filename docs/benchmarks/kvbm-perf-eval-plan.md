---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KVBM Performance Evaluation Plan
status: executed 2026-04-23
---

Plan for evaluating the KV Block Manager's performance impact on Dynamo
inference — both as a standalone feature comparison (KVBM on vs off) and
as a ROCm-vs-CUDA parity check for the HIP-backed build landed in
[docs/design-docs/kvbm-rocm-build.md](../design-docs/kvbm-rocm-build.md).

> **Execution:** 2026-04-23 on chi2811 (MI355X × 8, ROCm 7.2.0).
> 44 runs total across Phases 0–3. Results + scripts at
> [bench-results/20260423/kvbm-sweep/REPORT.md](../../../bench-results/20260423/kvbm-sweep/REPORT.md).
> Headline: Qwen3-0.6B multi-turn c=128 → **4.1× TTFT P99
> improvement** (825→201 ms, +9.4 % req/s) with `cpu20-ssd100`.
> DSV3 TP=8 single-turn c=32 → **3.1× TTFT P99 improvement**
> (4522→1471 ms, +13.5 % req/s). MLA geometry, world_size=8 ZMQ
> handshake, and HIP backend all validated end-to-end.
>
> **Follow-ups landed 2026-04-23 (post-sweep):**
> - `/metrics` endpoint on sglang `KvbmLeader` — `58eec96abe`
> - Counter bridge from sglang HiCache into `kvbm_*` Prometheus
>   counters — `48f8efb6c7`
> - `hicache_size` override gated on estimated device KV to avoid
>   the ~2 TB host-pool allocation on DSV3 TP=8 and the new
>   `host > device` assertion failure on Qwen3 — `1ae2bab0dc` +
>   `307f98e585`
> - `DYN_KVBM_HICACHE_WRITE_POLICY` knob + disk-only CPU auto-buffer
>   to mitigate the long-in-short-out −58 % and ssd-only 135 s P99
>   regressions — `45ea46ca44`

## Goals

1. **Correctness gate first** — confirm KVBM offload/onboard actually
   fires (not just "registers"). If `kvbm_host_cache_hit_rate ≈ 0`
   across every run we're measuring overhead, not benefit.
2. **Quantify TTFT reduction** per workload class and tier
   configuration.
3. **Identify the break-even point** — concurrency / prompt-length
   threshold below which KVBM costs more than it saves.
4. **Validate ROCm parity with CUDA** — does the HIP-backed
   `_core.abi3.so` deliver the same speedup envelope as the CUDA
   binary would on identical hardware?

## Non-goals (this pass)

- CPU-side pool-allocator micro-benchmarks. The KVBM allocator is not
  the bottleneck at Qwen3-0.6B or DSV3 scale; measure end-to-end first.
- Multi-node KVBM. Single-node sharded suffices. Replicated-mode needs
  NCCL/RCCL which is not wired for ROCm yet.
- Writing a new harness. Use sglang's `bench_serving` +
  [LMCache/LMBenchmark](https://github.com/LMCache/LMBenchmark).

## Matrix

4 configs × 4 workloads × 3 concurrency levels × 2 models = 96 runs
total. Phased below; do not run the full grid until Phase 1 confirms
the smoke path.

| Axis | Values |
|---|---|
| **Config** | `baseline` (no HiCache) · `cpu-only` (`DYN_KVBM_CPU_CACHE_GB=32`) · `ssd-only` (`DYN_KVBM_DISK_CACHE_GB=200`, `DYN_KVBM_DISK_CACHE_DIR=/kvbm-disk`) · `cpu+ssd` (tiered, cpu=20 GB + disk=100 GB) |
| **Workload** | single-turn shared-prefix (`--gsp-num-groups 8 --gsp-prompts-per-group 16`, system=2048, q=128, out=256) · multi-turn 3-turn (same + `--gsp-num-turns 3`) · long-prompt short-output (random 8192 in / 128 out, mimics LMBenchmark `long_input_short_output`) · ShareGPT variable-length (real distribution) |
| **Concurrency** | 4 · 32 · 128 |
| **Model** | Qwen3-0.6B TP=1 (fast iteration, MHA geometry) · DSV3 TP=8 (MLA geometry, production scale) |

## Metrics

### Non-negotiable per run

- `request_throughput`, `output_throughput`, `total_throughput`
- TTFT: mean / P50 / P90 / P99
- TPOT: mean / P50 / P99
- E2E latency: mean / P50 / P99
- Successful requests count (detect silently-dropped failures)

### KVBM-specific (Prometheus, scrape pre-run and post-run)

Enable with `DYN_KVBM_METRICS=true DYN_KVBM_METRICS_PORT=6880`; scrape
`http://localhost:6880/metrics`:

| Metric | Role in analysis |
|---|---|
| `kvbm_offload_blocks_d2h_total` | GPU → CPU moves; should grow with eviction pressure. |
| `kvbm_onboard_blocks_h2d_total` | **Key signal** — CPU → GPU reloads (the reuse path). |
| `kvbm_onboard_blocks_d2d_total` | Disk → GPU direct (skips host). |
| `kvbm_host_cache_hit_rate` | End-of-run snapshot, 0.0–1.0. |
| `kvbm_disk_cache_hit_rate` | End-of-run snapshot. |

**Acceptance gate for a "KVBM is working" run**:
`delta(onboard_blocks_h2d_total) > 0` AND `host_cache_hit_rate > 0.1`.
Otherwise the config is functionally equivalent to baseline and the
comparison is meaningless.

## Execution phases

### Phase 0 — correctness smoke (~30 min)

Pick ONE non-baseline config (cpu-only, 32 GB), ONE workload
(multi-turn 3-turn), Qwen3-0.6B, c=32. Run and **verify
`onboard_blocks_h2d_total > 0`** in the post-run Prometheus scrape. If
yes, proceed. If no, KVBM isn't actually in the data path — debug
before running more.

This gate matters because sglang's HiCache
(`--enable-hierarchical-cache --hicache-ratio 2 --hicache-write-policy write_through`)
may short-circuit into its own native host pool and never exercise the
KVBM-backed one. Connector registration succeeds either way; only
Prometheus counters confirm bytes flow through KVBM.

### Phase 1 — small-model sweep (~2 hrs)

Qwen3-0.6B × 4 configs × 4 workloads × c=32 = 16 runs.

Per run:
1. Kill any existing worker (`pkill -9 -f dynamo.sglang; sleep 5`).
2. Start worker with config env vars.
3. `curl http://localhost:6880/metrics > $METRICS_PRE`.
4. `bench_serving` 128–500 prompts with `--warmup-requests 4`.
5. `curl http://localhost:6880/metrics > $METRICS_POST`.
6. Store `bench.jsonl` + both metric scrapes.

Output: one summary table, one row per (config, workload). Columns:
`req/s`, `TTFT P50`, `TTFT P99`, `onboard_h2d_count`, `host_hit_rate`.

### Phase 2 — concurrency and workload stress (~3 hrs)

Pick the **two best-performing configs from Phase 1** (typically
`baseline` and `cpu+ssd`). Sweep `c ∈ {4, 32, 128}` across all four
workloads plus LMBenchmark's `long_input_short_output`.

Drop `--mem-fraction-static` to 0.30 or 0.20 so the GPU KV cache
actually evicts under load (at 0.60 Qwen3-0.6B has 143 GB of KV cache
which is larger than any realistic working set; no eviction = no KVBM
benefit visible).

Output: concurrency-scaling plots. `req/s` vs `c`, and `TTFT P50`
vs `c`, one line per config. Mark the crossover point (if any) where
baseline beats KVBM.

### Phase 3 — DSV3 validation (~2 hrs)

DSV3 TP=8, c=32, `baseline` vs `cpu+ssd`, single-turn + multi-turn.
Key unknowns flushed out here:

- Does the `outer_dim=1, inner_dim=head_num*head_dim` path survive
  DSV3's MLA geometry? The connector handles MLA via
  `max(head_num, 1)`, so `inner_dim = head_dim` (not `head_num*head_dim`),
  which differs from MHA.
- Does `KvbmLeader` with `world_size=8` work correctly? We plumbed
  `SGLANG_TP_SIZE` / observed `server_args.tp_size` but TP=1 only
  tested a single ZMQ endpoint.

### Phase 4 — write-up (~1 hr)

Tables and plots. One chart per question, not a data dump:

- Config × workload → `TTFT P50` reduction vs baseline (%).
- Concurrency scaling: `req/s` vs `c`, line per config.
- Cache-hit-rate achieved vs pool-size configured.
- Cost of KVBM: overhead at c=4 on a low-reuse workload (baseline
  should win here).

## Expected envelope

From the [20260423 retest summary](../../bench-results/20260423/summary.md)
(sglang-native HiCache only, no KVBM-backed CPU pool):

| workload | baseline TTFT | HiCache+NIXL TTFT | Δ |
|---|---|---|---|
| single-turn shared-prefix | 709 ms | 72 ms | **9.9× faster** |
| multi-turn 3-turn | 69 ms | 84 ms | neutral |

KVBM-backed pool should match or beat HiCache+NIXL (KVBM has tighter
block management + optional NIXL-accelerated disk). If Phase 1 shows
KVBM ≥ HiCache+NIXL, the HIP rebuild delivered. If it's slower, the
onboard path has HIP-specific overhead and we dig in.

## Scripting

Put the sweep in `bench-results/$DATE/run_kvbm_sweep.sh` with inline
config at the top:

```bash
#!/bin/bash
CONFIGS=(baseline cpu-32 ssd-200 cpu20-ssd100)
WORKLOADS=(shared-prefix-st shared-prefix-mt long-in-short-out sharegpt)
CONCURRENCY=(32)  # Phase 1; {4,32,128} for Phase 2
MODELS=(Qwen3-0.6B)
OUTDIR=bench-results/$(date +%Y%m%d)/kvbm-sweep
```

Each run emits:
- `$OUTDIR/${MODEL}_${CONFIG}_${WORKLOAD}_c${C}.jsonl` — bench_serving output
- `$OUTDIR/${MODEL}_${CONFIG}_${WORKLOAD}_c${C}.metrics-pre.txt`
- `$OUTDIR/${MODEL}_${CONFIG}_${WORKLOAD}_c${C}.metrics-post.txt`

Follow-up `analyze.py` walks `$OUTDIR`, joins jsonl rows with
metric-deltas, and emits a markdown table for the write-up.

## Risks / pitfalls

1. **KVBM-registered ≠ KVBM-active.** The Phase 0 gate exists because
   sglang's HiCache may handle all offload through its own native host
   pool without hitting the KVBM pool. Zero KVBM onboard activity
   across a long-prompt multi-turn workload → real wiring bug, not a
   measurement issue.
2. **Cache warm-up artifacts.** First 1–2 requests are dominated by
   sglang's radix cache warmup + aiter JIT compile. Exclude via
   `bench_serving --warmup-requests 4`.
3. **GPU KV fraction.** At `--mem-fraction-static 0.60` GPU KV on
   Qwen3-0.6B is 143 GB — way larger than any realistic working set,
   so no eviction → KVBM never activates. Drop to 0.30 or 0.20 for
   Phase 2 stress runs.
4. **etcd/nats port contention** between sequential runs. After
   `pkill -9 -f dynamo.sglang; sleep 5`, verify ports 2379 / 4222
   aren't stuck (observed in the 20260423 session; required killing
   the host etcd process and cleaning `/mnt/.../default.etcd`).
5. **TP>1 with KVBM** is unvalidated today. Phase 3 is the first time
   it runs. Budget time for debugging the `KvbmLeader` world_size /
   `KvbmWorker` per-rank ZMQ handshake.
6. **ROCm-specific cudarc leaks.** The build now compiles without
   cudarc, but if any code path imports a CUDA symbol at runtime
   (transitively through trtllm or vllm connectors that we gated)
   `libcuda.so` dlopen will panic. Catch with `except BaseException`
   at the connector layer (already in place) and confirm by
   cross-checking `ldd _core.abi3.so | grep -i cuda` = no matches.

## Further reading

- [docs/components/kvbm/kvbm-guide.md](../components/kvbm/kvbm-guide.md) —
  benchmarking section (recommends LMBenchmark for multi-round chat).
- [docs/design-docs/kvbm-design.md](../design-docs/kvbm-design.md) —
  architecture + data flows for offload/onboard paths.
- [docs/design-docs/kvbm-rocm-build.md](../design-docs/kvbm-rocm-build.md) —
  HIP rebuild plan; Phase 3 validates the integration end-to-end.
- [bench-results/20260423/summary.md](../../bench-results/20260423/summary.md) —
  prior retest results (baseline for regression checks).
