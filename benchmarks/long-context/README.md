# 1M Context Window Benchmark Suite

Benchmark Dynamo's serving performance at extreme context lengths (128K - 1M tokens) on AMD MI355X GPUs with multi-tier KV cache offloading.

## Why 1M Context?

Long-context serving (128K+) stresses every layer of the inference stack:

| Challenge | Impact | Dynamo Solution |
|-----------|--------|-----------------|
| KV cache exceeds GPU HBM | OOM or low batch size | KVBM multi-tier offloading (GPU→CPU→Disk) |
| Prefill compute dominates | High TTFT (seconds) | Chunked prefill (128K chunks) |
| Prefill blocks decode | ITL spikes | Disaggregated serving (P/D separation) |
| Redundant prefix computation | Wasted FLOPs | KV-aware router + radix tree caching |

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8x MI300X (192GB HBM) | 8x MI355X (288GB HBM) |
| CPU RAM | 256 GB | 512+ GB (for KVBM CPU tier) |
| NVMe | - | 1+ TB (for KVBM disk tier) |
| Network | - | 8x ionic (for disagg RDMA) |

### KV Cache Memory Estimates (Qwen3-32B, FP8 KV)

| Context Length | Per-GPU (TP8) | Total (8 GPU) |
|---------------|---------------|---------------|
| 128K | 2 GB | 16 GB |
| 256K | 4 GB | 32 GB |
| 512K | 8 GB | 64 GB |
| 1M | 16 GB | 128 GB |

*Formula: 2 (K+V) x 1 (kv_heads/gpu for TP8) x 128 (head_dim) x 64 (layers) x 1 byte (FP8) x seq_len*

## Quick Start

### 1. Launch Server

```bash
# GPU-only (no KV offloading) — simplest
bash launch_1m_sglang_rocm.sh

# With CPU offloading — extends effective KV cache
bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu --cpu-cache-gb 200

# With CPU + Disk offloading — maximum capacity
bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu_disk \
    --cpu-cache-gb 200 --disk-cache-dir /mnt/nvme/kvbm
```

### 2. Run Benchmark

```bash
# Latency sweep: measure TTFT at 128K, 256K, 512K, 1M context
bash bench_1m_context.sh --mode latency_sweep

# Throughput sweep: find max throughput at 128K context
bash bench_1m_context.sh --mode throughput

# Full suite (latency + throughput)
bash bench_1m_context.sh --mode full

# Needle-in-haystack correctness test
bash bench_1m_context.sh --mode needle
```

### 3. View Results

```bash
# Raw results
ls artifacts_1m_bench/latency_sweep/

# Pareto plot (throughput mode)
aiperf plot artifacts_1m_bench/throughput/
```

## Benchmark Modes

### `latency_sweep` (default)

Measures TTFT and request latency as context length increases from 128K to 1M tokens at concurrency=1.

**Key metrics**: TTFT (time to first token), total request latency.

**What to expect**: TTFT scales roughly linearly with context length due to prefill compute. Chunked prefill keeps ITL stable.

### `throughput`

Sweeps concurrency (1, 2, 4, 8) at a fixed ISL=128K to find the throughput ceiling.

**Key metrics**: Output tokens/sec, request throughput.

**What to expect**: Throughput increases with concurrency until KV cache capacity or compute saturates.

### `kvbm_compare`

Manual A/B comparison across KVBM tiers. Requires restarting the server with each tier:

```bash
# Tier 1: GPU-only
bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_only
bash bench_1m_context.sh --artifacts-dir ./artifacts_gpu_only

# Tier 2: GPU + CPU
bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu --cpu-cache-gb 200
bash bench_1m_context.sh --artifacts-dir ./artifacts_gpu_cpu

# Tier 3: GPU + CPU + Disk
bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu_disk --cpu-cache-gb 200
bash bench_1m_context.sh --artifacts-dir ./artifacts_gpu_cpu_disk

# Compare
python3 compare_kvbm_tiers.py artifacts_gpu_only artifacts_gpu_cpu artifacts_gpu_cpu_disk
```

### `needle`

Needle-in-haystack test: hides a fact at a random position in a long context, then asks the model to retrieve it. Validates that the model can actually attend to the full context.

## File Reference

| File | Description |
|------|-------------|
| `launch_1m_sglang_rocm.sh` | Launch Dynamo+SGLang server with 1M context on MI355X |
| `bench_1m_context.sh` | Drive aiperf benchmarks in various modes |
| `gen_long_context_data.py` | Generate synthetic JSONL datasets for long-context tests |
| `compare_kvbm_tiers.py` | Parse and compare results across KVBM configurations |

## Configuration Reference

### Server Launch Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | Qwen/Qwen3-32B | HuggingFace model ID |
| `--tp` | 8 | Tensor parallelism |
| `--max-ctx` | 1048576 | Max context length (tokens) |
| `--chunked-prefill-size` | 131072 | Prefill chunk size |
| `--mem-fraction` | 0.90 | GPU memory fraction for KV cache |
| `--max-running` | 4 | Max concurrent requests |
| `--kvbm-tier` | gpu_only | KV offloading: gpu_only / gpu_cpu / gpu_cpu_disk |
| `--cpu-cache-gb` | 200 | CPU DRAM for KVBM (GB) |
| `--router-mode` | round-robin | Router: round-robin or kv |

### YARN Rope Scaling

The launch script auto-computes the YARN scaling factor:

```
factor = max_ctx / original_max_position_embeddings
```

For Qwen3-32B (original 32K):
- 128K context: factor = 4.0
- 256K context: factor = 8.0
- 512K context: factor = 16.0
- 1M context: factor = 32.0

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HIP_VISIBLE_DEVICES` | 0..TP-1 | GPU device indices |
| `VLLM_ROCM_USE_AITER` | 1 | Enable aiter attention backend |
| `SGLANG_AITER_MLA_PERSIST` | False | Disable MLA persistence (11x TTFT improvement) |
| `DYN_KVBM_CPU_CACHE_GB` | - | CPU offload pool size |
| `DYN_KVBM_DISK_CACHE_DIR` | - | Disk offload directory |
| `DYN_KVBM_DISK_CACHE_GB` | - | Disk offload pool size |

## Synthetic Data Generation

Generate custom datasets for specific scenarios:

```bash
# Context length sweep (128K, 256K, 512K, 1M — 2 requests each)
python3 gen_long_context_data.py --scenario sweep --output sweep.jsonl

# Single 1M-token request
python3 gen_long_context_data.py --scenario single_long --target-isl 1048576 --output 1m.jsonl

# Multi-turn conversation accumulating to 1M total
python3 gen_long_context_data.py --scenario multi_turn --target-isl 1048576 --num-turns 20 --output mt.jsonl

# Needle-in-haystack at 512K
python3 gen_long_context_data.py --scenario needle_haystack --target-isl 524288 --output needle_512k.jsonl
```

## Expected Baseline Results (MI355X TP8, Qwen3-32B)

These are rough estimates — actual results depend on model, GPU SKU, and configuration:

| ISL | TTFT (gpu_only) | TTFT (gpu_cpu) | Notes |
|-----|-----------------|----------------|-------|
| 128K | ~2-5s | ~2-5s | Fits in HBM easily |
| 256K | ~5-10s | ~5-10s | HBM pressure starts |
| 512K | ~10-20s | ~10-20s | KVBM helps at higher concurrency |
| 1M | ~20-40s | ~15-30s | KVBM enables higher batch sizes |

**KVBM impact**: Most visible at higher concurrency where GPU-only runs out of KV cache slots. CPU offloading allows more concurrent requests without OOM.

## Extending This Benchmark

### Adding a new model

1. Update `--model` and verify `ORIGINAL_MAX_POS` in `launch_1m_sglang_rocm.sh`
2. Check model's `config.json` for `max_position_embeddings` and `rope_scaling`
3. Adjust `--tp` based on model size

### Adding disaggregated mode

For prefill/decode separation on multi-node:

```bash
# Node A (prefill)
bash launch_1m_sglang_rocm.sh --max-ctx 1048576 \
    # Add: --disaggregation-mode prefill --disaggregation-transfer-backend mori

# Node B (decode)
bash launch_1m_sglang_rocm.sh --max-ctx 1048576 \
    # Add: --disaggregation-mode decode --disaggregation-transfer-backend mori
```

See `docs/amd-rocm-guide.md` for full disaggregated setup with ionic RDMA.
