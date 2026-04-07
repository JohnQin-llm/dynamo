#!/bin/bash
set -e
cd /opt/dynamo
rm -rf /opt/dynamo/lib/llm /opt/dynamo/lib/bindings /opt/dynamo/lib/runtime /opt/dynamo/lib/memory
cp -r /workspace/dynamo/lib/llm /opt/dynamo/lib/llm
cp -r /workspace/dynamo/lib/bindings /opt/dynamo/lib/bindings
cp -r /workspace/dynamo/lib/runtime /opt/dynamo/lib/runtime
cp -r /workspace/dynamo/lib/memory /opt/dynamo/lib/memory
# Force cargo to recompile by updating timestamps (NFS mtime may not trigger rebuild)
find /opt/dynamo/lib -name "*.rs" -exec touch {} +
cp /workspace/dynamo/components/src/dynamo/sglang/args.py /opt/dynamo/components/src/dynamo/sglang/args.py
cp /workspace/dynamo/components/src/dynamo/sglang/init_llm.py /opt/dynamo/components/src/dynamo/sglang/init_llm.py
cp /workspace/dynamo/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py /opt/dynamo/components/src/dynamo/sglang/request_handlers/llm/decode_handler.py
export LIBCLANG_PATH=/opt/rocm/lib/llvm/lib
export VIRTUAL_ENV=/opt/venv
CLANG_INC=$(find /usr/lib/gcc -name stdbool.h | head -1 | xargs dirname)
export BINDGEN_EXTRA_CLANG_ARGS="-I${CLANG_INC}"
cd lib/bindings/python
NIXL_PREFIX=/opt/rocm/rixl maturin build --release --features "kv-indexer,kv-indexer-runtime" --out /tmp/dist 2>&1 | tail -3
pip install --force-reinstall /tmp/dist/ai_dynamo_runtime*.whl 2>&1 | tail -2
rm -rf /tmp/dist

# Patch SGLang decode.py using Python patcher (safe, version-independent)
SGLANG_DECODE=$(find /sgl-workspace -name decode.py -path '*/disaggregation/*' 2>/dev/null | head -1)
if [ -n "$SGLANG_DECODE" ] && [ -f /workspace/dynamo/scripts/_patch_decode.py ]; then
    python3 /workspace/dynamo/scripts/_patch_decode.py "$SGLANG_DECODE"
    python3 -c "from sglang.srt.disaggregation.decode import DecodePreallocQueue; print('Import verify: OK')" || echo "WARNING: import verify failed"
fi

# Patch prefill.py with sender timing probes
SGLANG_PREFILL=$(find /sgl-workspace -name prefill.py -path '*/disaggregation/*' 2>/dev/null | head -1)
if [ -n "$SGLANG_PREFILL" ] && [ -f /workspace/dynamo/scripts/_patch_prefill.py ]; then
    python3 /workspace/dynamo/scripts/_patch_prefill.py "$SGLANG_PREFILL"
fi

# Verify dp_rank fix is in the source
if grep -q "u32::MAX" /opt/dynamo/lib/llm/src/kv_router/prefill_router/execution.rs; then
    echo "dp_rank fix: PRESENT in source"
else
    echo "dp_rank fix: NOT FOUND in source"
fi
echo "REBUILD OK"
