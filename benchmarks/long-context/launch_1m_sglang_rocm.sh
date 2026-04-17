#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Launch Dynamo + SGLang for 1M context window benchmarking on AMD MI355X.
#
# Configures Qwen3-32B with YARN rope scaling (32K -> 1M) and multi-tier
# KVBM offloading.  Supports three KVBM tiers:
#   gpu_only   - No offloading (requires full KV cache in HBM)
#   gpu_cpu    - Offload evicted blocks to pinned CPU DRAM
#   gpu_cpu_disk - Tiered: GPU -> CPU -> NVMe
#
# Usage:
#   # GPU-only (default), TP8
#   bash launch_1m_sglang_rocm.sh
#
#   # With CPU offloading
#   bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu --cpu-cache-gb 200
#
#   # With CPU+Disk offloading
#   bash launch_1m_sglang_rocm.sh --kvbm-tier gpu_cpu_disk --cpu-cache-gb 200 --disk-cache-dir /mnt/nvme/kvbm
#
#   # Custom model and context length
#   bash launch_1m_sglang_rocm.sh --model Qwen/Qwen3-32B --max-ctx 524288 --tp 8

set -e
trap 'echo "Cleaning up..."; kill 0' EXIT

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"

# ─── Defaults ────────────────────────────────────────────────────────
MODEL="${MODEL:-Qwen/Qwen3-32B}"
TP="${TP:-8}"
MAX_CTX="${MAX_CTX:-1048576}"           # 1M tokens
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-131072}"  # 128K chunks
PAGE_SIZE="${PAGE_SIZE:-16}"
MEM_FRACTION="${MEM_FRACTION:-0.90}"
MAX_RUNNING="${MAX_RUNNING:-4}"         # Low concurrency for 1M context
KVBM_TIER="${KVBM_TIER:-gpu_only}"
CPU_CACHE_GB="${CPU_CACHE_GB:-200}"
DISK_CACHE_DIR="${DISK_CACHE_DIR:-/mnt/nvme/kvbm_cache}"
DISK_CACHE_GB="${DISK_CACHE_GB:-500}"
HTTP_PORT="${DYN_HTTP_PORT:-8000}"
ROUTER_MODE="${ROUTER_MODE:-round-robin}"
ENABLE_OTEL="${ENABLE_OTEL:-false}"

# YARN rope scaling: factor = MAX_CTX / original_max_pos_embeddings
# Qwen3-32B has original_max_position_embeddings = 32768
ORIGINAL_MAX_POS=32768

# ─── Parse CLI args ──────────────────────────────────────────────────
EXTRA_SGLANG_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)             MODEL="$2"; shift 2 ;;
        --tp)                TP="$2"; shift 2 ;;
        --max-ctx)           MAX_CTX="$2"; shift 2 ;;
        --chunked-prefill-size) CHUNKED_PREFILL_SIZE="$2"; shift 2 ;;
        --mem-fraction)      MEM_FRACTION="$2"; shift 2 ;;
        --max-running)       MAX_RUNNING="$2"; shift 2 ;;
        --kvbm-tier)         KVBM_TIER="$2"; shift 2 ;;
        --cpu-cache-gb)      CPU_CACHE_GB="$2"; shift 2 ;;
        --disk-cache-dir)    DISK_CACHE_DIR="$2"; shift 2 ;;
        --disk-cache-gb)     DISK_CACHE_GB="$2"; shift 2 ;;
        --router-mode)       ROUTER_MODE="$2"; shift 2 ;;
        --enable-otel)       ENABLE_OTEL=true; shift ;;
        -h|--help)
            cat <<'EOF'
Usage: launch_1m_sglang_rocm.sh [OPTIONS]

Server options:
  --model <name>              HuggingFace model (default: Qwen/Qwen3-32B)
  --tp <int>                  Tensor parallelism (default: 8)
  --max-ctx <int>             Max context length in tokens (default: 1048576)
  --chunked-prefill-size <n>  Chunked prefill chunk size (default: 131072)
  --mem-fraction <float>      GPU memory fraction for KV cache (default: 0.90)
  --max-running <int>         Max concurrent running requests (default: 4)
  --router-mode <mode>        Router mode: round-robin or kv (default: round-robin)

KVBM offloading:
  --kvbm-tier <tier>          gpu_only | gpu_cpu | gpu_cpu_disk (default: gpu_only)
  --cpu-cache-gb <int>        CPU DRAM pool size in GB (default: 200)
  --disk-cache-dir <path>     NVMe directory for disk tier (default: /mnt/nvme/kvbm_cache)
  --disk-cache-gb <int>       Disk cache size in GB (default: 500)

Other:
  --enable-otel               Enable OpenTelemetry tracing

Environment variables:
  HIP_VISIBLE_DEVICES         GPU device indices (default: auto-detect all)
  DYN_HTTP_PORT               Frontend HTTP port (default: 8000)

Extra args are forwarded to dynamo.sglang.
EOF
            exit 0
            ;;
        *)
            EXTRA_SGLANG_ARGS+=("$1"); shift ;;
    esac
done

# ─── Compute YARN scaling factor ─────────────────────────────────────
YARN_FACTOR=$(python3 -c "print($MAX_CTX / $ORIGINAL_MAX_POS)")
HF_OVERRIDES="{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":${YARN_FACTOR},\"original_max_position_embeddings\":${ORIGINAL_MAX_POS}},\"max_position_embeddings\":${MAX_CTX}}"

# ─── ROCm environment ────────────────────────────────────────────────
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$(seq -s, 0 $((TP - 1)))}"
export VLLM_ROCM_USE_AITER=1
export RCCL_MSCCL_ENABLE=0
# Critical for TTFT on aiter MLA — 11x improvement
export SGLANG_AITER_MLA_PERSIST="${SGLANG_AITER_MLA_PERSIST:-False}"

# ─── KVBM environment ────────────────────────────────────────────────
case "$KVBM_TIER" in
    gpu_only)
        unset DYN_KVBM_CPU_CACHE_GB
        unset DYN_KVBM_DISK_CACHE_DIR
        unset DYN_KVBM_DISK_CACHE_GB
        KVBM_LABEL="GPU-only (no offloading)"
        KVBM_SGLANG_ARGS=()
        ;;
    gpu_cpu)
        export DYN_KVBM_CPU_CACHE_GB="$CPU_CACHE_GB"
        unset DYN_KVBM_DISK_CACHE_DIR
        unset DYN_KVBM_DISK_CACHE_GB
        KVBM_LABEL="GPU + CPU ($CPU_CACHE_GB GB DRAM)"
        KVBM_SGLANG_ARGS=(
            --enable-hierarchical-cache
            --hicache-ratio 2
            --hicache-write-policy write_through
        )
        ;;
    gpu_cpu_disk)
        export DYN_KVBM_CPU_CACHE_GB="$CPU_CACHE_GB"
        export DYN_KVBM_DISK_CACHE_DIR="$DISK_CACHE_DIR"
        export DYN_KVBM_DISK_CACHE_GB="$DISK_CACHE_GB"
        mkdir -p "$DISK_CACHE_DIR"
        KVBM_LABEL="GPU + CPU ($CPU_CACHE_GB GB) + Disk ($DISK_CACHE_GB GB @ $DISK_CACHE_DIR)"
        KVBM_SGLANG_ARGS=(
            --enable-hierarchical-cache
            --hicache-ratio 2
            --hicache-write-policy write_through
        )
        ;;
    *)
        echo "ERROR: Unknown KVBM tier '$KVBM_TIER'. Use: gpu_only, gpu_cpu, gpu_cpu_disk" >&2
        exit 1
        ;;
esac

# ─── OpenTelemetry ────────────────────────────────────────────────────
TRACE_ARGS=()
if [ "$ENABLE_OTEL" = true ]; then
    export DYN_LOGGING_JSONL=true
    export OTEL_EXPORT_ENABLED=1
    export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=${OTEL_EXPORTER_OTLP_TRACES_ENDPOINT:-http://localhost:4317}
    TRACE_ARGS+=(--enable-trace --otlp-traces-endpoint localhost:4317)
fi

# ─── KV cache memory estimate ────────────────────────────────────────
# Qwen3-32B: 64 layers, 8 KV heads, head_dim=128
# FP8: 2 * kv_heads_per_gpu * head_dim * 1 byte * num_layers = bytes/token/gpu
KV_HEADS_PER_GPU=$((8 / TP))
if [ "$KV_HEADS_PER_GPU" -lt 1 ]; then KV_HEADS_PER_GPU=1; fi
BYTES_PER_TOKEN_PER_GPU=$((2 * KV_HEADS_PER_GPU * 128 * 1 * 64))
KV_CACHE_GB_PER_GPU=$(python3 -c "print(f'{$BYTES_PER_TOKEN_PER_GPU * $MAX_CTX / 1024**3:.1f}')")

# ─── Banner ───────────────────────────────────────────────────────────
echo "=========================================="
echo " 1M Context Window Benchmark — MI355X"
echo "=========================================="
echo "Model:            $MODEL"
echo "Frontend:         http://localhost:$HTTP_PORT"
echo "Max context:      $MAX_CTX tokens ($(python3 -c "print(f'{$MAX_CTX/1048576:.1f}')") M)"
echo "YARN factor:      $YARN_FACTOR (${ORIGINAL_MAX_POS} -> ${MAX_CTX})"
echo "Tensor parallel:  $TP"
echo "Chunked prefill:  $CHUNKED_PREFILL_SIZE tokens"
echo "GPU mem fraction: $MEM_FRACTION"
echo "Max running reqs: $MAX_RUNNING"
echo "KVBM tier:        $KVBM_LABEL"
echo "KV cache/GPU:     ~${KV_CACHE_GB_PER_GPU} GB per GPU for full ${MAX_CTX} tokens"
echo "Router:           $ROUTER_MODE"
echo "HIP devices:      $HIP_VISIBLE_DEVICES"
echo "KV dtype:         fp8_e4m3"
echo "=========================================="
echo ""

# ─── Launch frontend ─────────────────────────────────────────────────
ROUTER_ARGS=()
if [ "$ROUTER_MODE" = "kv" ]; then
    ROUTER_ARGS=(--router-mode kv --kv-cache-block-size "$PAGE_SIZE")
fi

OTEL_SERVICE_NAME=dynamo-frontend \
python3 -m dynamo.frontend \
    "${ROUTER_ARGS[@]}" \
    "${TRACE_ARGS[@]}" &

# ─── Launch worker ────────────────────────────────────────────────────
OTEL_SERVICE_NAME=dynamo-worker \
DYN_SYSTEM_PORT="${DYN_SYSTEM_PORT:-8081}" \
python3 -m dynamo.sglang \
    --model-path "$MODEL" \
    --served-model-name "$MODEL" \
    --tp "$TP" \
    --context-length "$MAX_CTX" \
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
    --page-size "$PAGE_SIZE" \
    --mem-fraction-static "$MEM_FRACTION" \
    --max-running-requests "$MAX_RUNNING" \
    --kv-cache-dtype fp8_e4m3 \
    --attention-backend aiter \
    --trust-remote-code \
    --skip-tokenizer-init \
    --enable-metrics \
    --hf-overrides "$HF_OVERRIDES" \
    "${KVBM_SGLANG_ARGS[@]}" \
    "${TRACE_ARGS[@]}" \
    "${EXTRA_SGLANG_ARGS[@]}" &

echo ""
echo "Waiting for server to start..."
echo "Test with:"
echo "  curl http://localhost:${HTTP_PORT}/v1/models"
echo ""

# Wait for first process to exit
trap 'exit 0' TERM INT
wait -n
rc=$?
echo "A background process exited with code $rc"
exit "$rc"
