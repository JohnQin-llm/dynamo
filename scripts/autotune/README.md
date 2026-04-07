# Dynamo Autotune

Two-stage Pareto-optimal parameter search for disaggregated serving on AMD MI355X.

All runners use `dynamo.frontend` for orchestration (except `sglang-native`):

| Runner | Frontend | Backend Engine | KV Transfer |
|--------|----------|----------------|-------------|
| `dynamo-sglang` | `dynamo.frontend` | `dynamo.sglang` | MoRI RDMA |
| `dynamo-vllm` | `dynamo.frontend` | `dynamo.vllm` | NIXL/RIXL |
| `sglang-native` | `sglang_router` | `sglang.launch_server` | MoRI RDMA |
| `both` | dynamo-sglang + dynamo-vllm | — | — |
| `all` | dynamo-sglang + dynamo-vllm + sglang-native | — | — |

## Quick Start

```bash
# Minimal test (3 candidates, Dynamo+SGLang only)
python3 autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner dynamo-sglang --max-candidates 3 --disable-stage2

# Dynamo+SGLang vs Dynamo+vLLM (default)
python3 autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner both

# All three runners (includes sglang-native baseline)
python3 autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner all

# Dynamo+vLLM only
python3 autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --runner dynamo-vllm

# Custom search space
python3 autotune.py \
  --prefill-node chi2863 --decode-node chi2870 \
  --concurrency 128 \
  --prefill-max-running-list 16,24,32,48 \
  --decode-cg-end-list 128,160,192,256 \
  --decode-mem-list 0.82,0.85,0.88,0.90
```

## Output

- `best.yaml` — Pareto fronts and recommended profiles per runner
- `autotune_results.json` — full results with diagnostics

## Documentation

See [Autotune Guide for AMD](../../docs/autotune-guide-amd.md) for the complete what/how/why.
