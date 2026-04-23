---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: KVBM ROCm/HIP Build
status: in-progress (PR #1 of 6 landed)
---

> **Implementation status, 2026-04-23.** PR #1 from the migration path is
> landed in this tree (feature-split scaffolding; default CUDA build
> unchanged; mutual-exclusion `compile_error!` guards). PRs #2–#6 (type
> aliases, `TransferContext` split, `HipDeviceStorage::new_from_torch` +
> `HipDeviceAllocator::ctx`, `storage/nixl.rs` `CudaContextProivder` shim,
> `worker.rs` wiring) are described below but not yet landed — they are a
> single reviewable PR each, and partial versions are worse than no version.
> `cargo check --no-default-features --features rocm` from the repo root
> enumerates the remaining error sites. See
> [bench-results/20260423/summary.md §6a](../../bench-results/20260423/summary.md)
> for the landed-vs-remaining diff.

## Problem

On ROCm hosts, constructing `KvbmWorker` panics inside the Rust binding:

```
panicked at cudarc-0.19.3/src/lib.rs:182:
Unable to dynamically load the "cuda" shared library — searched for library
names: ["libcuda.so", "libcuda.so.1", "libnvcuda.so", …]. Ensure that
`LD_LIBRARY_PATH` has the correct path to the installed library.
```

The shipped `lib/bindings/kvbm/python/kvbm/_core.abi3.so` is compiled against
NVIDIA CUDA only. Its `cudarc` dependency lazy-dlopens `libcuda.so` on first
access inside `KvbmWorker::new`, which unconditionally hits a CUDA allocator
path via `DeviceAllocator::new(device_id)` even when the caller has no
intention of running CUDA transfers.

The result is that on AMD MI350 / MI355X hosts, `DYN_KVBM_CPU_CACHE_GB=N`
cannot allocate a KVBM-owned CPU pool. Current workaround: the sglang
integration catches the panic and falls through to sglang-native HiCache. The
worker still serves correctly, but KVBM's dedicated pool never materialises
on ROCm.

## Goal

Produce a `kvbm-py3` build where `KvbmWorker::new` runs end-to-end on ROCm
without touching `libcuda.so`. Cross-compile compatibility: one source tree,
two feature-gated binaries (`kvbm-cuda`, `kvbm-rocm`).

## Non-goals

- Porting the vectorised custom-kernel copy path (`copy_blocks_with_customized_kernel`)
  to HIP. `lib/llm/src/block_manager/block/transfer/hip.rs:22-28` already
  documents this as unavailable on HIP and falls back to per-layer memcpy.
- Wiring the KVBM connector to intercept sglang HiCache eviction/reload
  events. That is tracked separately (`SglangKvbmConnector` delegation layer
  needs a `save_kv_layer` / `start_load_kv` bridge analogous to
  `PyTrtllmKvConnectorWorker`).
- Binary packaging / wheel publishing. Delivered as a local `maturin develop`
  build.

## Current state (2026-04-23)

### What already exists in-tree

- `lib/llm/src/block_manager/storage/hip.rs` — `HipDeviceStorage`,
  `HipDeviceAllocator`, `HipPinnedStorage` implementations against
  `dynamo-memory/gpu/hip::HipBackend`.
- `lib/llm/src/block_manager/block/transfer/hip.rs` — HIP memcpy async helpers
  (`copy_block`, `copy_block_partial`) gated on `feature = "rocm"`.
- `lib/llm/src/block_manager/v2/physical/transfer/executor/mod.rs`,
  `notifications/mod.rs` — HIP branches for v2 executor / notifications.
- `lib/llm/Cargo.toml` feature `rocm = ["dynamo-memory/rocm"]`.

### What blocks a pure-ROCm build

`cudarc` is currently pulled in unconditionally by `dynamo-llm/block-manager`:

```toml
# lib/llm/Cargo.toml
block-manager = ["dep:nixl-sys", "dep:cudarc", "dep:nix", "dep:aligned-vec"]
```

and again by `kvbm-py3/block-manager`:

```toml
# lib/bindings/kvbm/Cargo.toml
block-manager = ["dynamo-llm/block-manager", "dep:dlpark", "dep:cudarc"]
```

The `rocm` feature is **additive** — it adds HIP on top of CUDA, it does not
turn CUDA off. The 37 files reachable via `grep -rln 'cudarc|CudaStream|CudaEvent|CudaContext|CudaDevice' lib/llm/src/block_manager` each assume cudarc is available.

Specific unconditional sites that fire on the `KvbmWorker::new` path:

- `lib/llm/src/block_manager/distributed/worker.rs:54` —
  `load_and_validate_tensors` calls `DeviceAllocator::new(device_id)` which
  is `cuda::DeviceAllocator` (re-exported via `pub use cuda::*` in
  `storage.rs:77`).
- `lib/llm/src/block_manager/block/transfer/context.rs:6` —
  `use cudarc::driver::{CudaEvent, CudaStream}` at module top; `TransferContext`
  stores `Arc<CudaStream>` fields unconditionally.
- `lib/llm/src/block_manager/block/transfer.rs:5` — `mod cuda;` compiled
  unconditionally; `hip` is gated but `cuda` isn't.

## Design

### Feature matrix

Introduce three feature flags in `dynamo-llm`:

| Feature | Pulls | Enables | Exclusive with |
|---|---|---|---|
| `block-manager` | `nixl-sys`, `nix`, `aligned-vec` | Core block pool / layout / scheduler (HAL-neutral) | — |
| `block-manager-cuda` | `block-manager`, `cudarc` | `cuda.rs`, `transfer::cuda`, `cudarc::driver::*` re-exports | `rocm` |
| `rocm` | `block-manager`, `dynamo-memory/rocm` | `hip.rs`, `transfer::hip`, HIP re-exports | `block-manager-cuda` |

Build-time check in `build.rs` (or `compile_error!` in `lib.rs`) asserting
mutual exclusion and at least one device backend is selected.

Default stays `block-manager = ["block-manager-cuda"]` so existing consumers
(vllm, trtllm, CI) see no behaviour change.

### Type aliasing

Rename concrete types in `cuda.rs` / `hip.rs` and re-export a common alias
under each backend:

```rust
// lib/llm/src/block_manager/storage.rs

#[cfg(feature = "block-manager-cuda")]
pub use cuda::{
    CudaDeviceAllocator as DeviceAllocator,
    CudaDeviceStorage  as DeviceStorage,
    CudaPinnedStorage  as PinnedStorage,
};

#[cfg(all(feature = "rocm", not(feature = "block-manager-cuda")))]
pub use hip::{
    HipDeviceAllocator as DeviceAllocator,
    HipDeviceStorage  as DeviceStorage,
    HipPinnedStorage  as PinnedStorage,
};
```

Downstream code that currently references `DeviceStorage` keeps compiling
unchanged; the alias resolves to the appropriate backend.

### Transfer-context parameterisation

`lib/llm/src/block_manager/block/transfer/context.rs` currently stores a
`cudarc::driver::CudaStream`. Introduce a minimal `DeviceStream` /
`DeviceEvent` trait in `dynamo-memory/gpu` (or re-export HIP/CUDA types under
a common alias in `storage.rs`) and have `TransferContext` hold
`Arc<dyn DeviceStream>`. This is the largest single change — ~200 lines — but
it is mechanical once the trait shape is pinned.

Minimum viable trait:

```rust
pub trait DeviceStream: Send + Sync + 'static {
    fn synchronize(&self) -> Result<(), StreamError>;
    fn record_event(&self) -> Result<Arc<dyn DeviceEvent>, StreamError>;
}
pub trait DeviceEvent: Send + Sync + 'static {
    fn synchronize(&self) -> Result<(), StreamError>;
    fn query(&self) -> Result<bool, StreamError>;
}
```

Both `cudarc::driver::CudaStream` and `dynamo_memory::gpu::hip::HipStream`
already provide these operations; wrapping is a one-file impl.

### Wiring worker.rs

```rust
// lib/llm/src/block_manager/distributed/worker.rs:54

pub fn load_and_validate_tensors(
    tensors: &[Arc<dyn TorchTensor>],
    device_id: usize,
) -> anyhow::Result<(Vec<DeviceStorage>, Vec<usize>)> {
    let allocator = DeviceAllocator::new(device_id)?;   // now CUDA OR HIP
    // … rest unchanged
    let device_tensor = DeviceStorage::new_from_torch(allocator.ctx(), tensor.clone())?;
    // …
}
```

Only works if both `CudaDeviceAllocator` and `HipDeviceAllocator` expose the
same `new(device_id) -> Result<Self, StorageError>` + `.ctx()` surface. They
do today (verified: `hip.rs:342`, `cuda.rs:460`), but the `ctx()` return
types differ (`Arc<CudaContext>` vs `Arc<HipContext>`). Either:

- Make `ctx()` return `Arc<dyn DeviceContext>`, or
- Move `DeviceStorage::new_from_torch` behind a feature cfg so it takes the
  concrete context type per backend.

Second option is simpler — `new_from_torch` already has separate
impls under `cuda::DeviceStorage` vs `hip::HipDeviceStorage`.

### kvbm-py3 Cargo.toml

```toml
# lib/bindings/kvbm/Cargo.toml

[features]
default = ["block-manager-cuda"]

block-manager       = ["dynamo-llm/block-manager", "dep:dlpark"]
block-manager-cuda  = ["block-manager", "dynamo-llm/block-manager-cuda", "dep:cudarc"]
rocm                = ["block-manager", "dynamo-llm/rocm"]

nccl = ["block-manager-cuda", "dynamo-llm/nccl", "cudarc/nccl"]
```

Build for ROCm:

```bash
cd lib/bindings/kvbm
maturin develop --release --no-default-features --features rocm
```

`cudarc` is not on the dep graph → `_core.abi3.so` never links or dlopens
`libcuda.so`.

### Connector-side changes

None required. The Python `SglangKvbmConnector` in
`lib/bindings/kvbm/python/kvbm/sglang_integration/connector.py` already
detects v1/v2 BlockManager at runtime and degrades on `KvbmWorker`
construction failure (landed 2026-04-23). With a ROCm build it will succeed
instead of degrading.

## Migration path

Stage the refactor across small reviewable PRs to avoid a single megadiff:

1. **PR #1 — feature split, no type changes.**
   Add `block-manager-cuda` feature to `dynamo-llm` and `kvbm-py3`; make
   current `block-manager` imply `block-manager-cuda` so existing builds are
   unchanged. Turn `mod cuda;` into
   `#[cfg(feature = "block-manager-cuda")] mod cuda;` everywhere it appears.
   Verify all existing CI passes (it will, since every consumer still picks
   the cuda feature). Adds a `compile_error!` if `rocm` and
   `block-manager-cuda` are both set.

2. **PR #2 — type renames under `block-manager-cuda`.**
   Rename `cuda::{DeviceStorage, DeviceAllocator, PinnedStorage}` →
   `cuda::{CudaDeviceStorage, CudaDeviceAllocator, CudaPinnedStorage}`.
   Re-export under old names in `storage.rs` via `pub use cuda::* as …`. No
   behaviour change for consumers.

3. **PR #3 — HIP type aliasing.**
   Add the `cfg(rocm, not(block-manager-cuda))` block in `storage.rs`
   re-exporting the hip types under `DeviceStorage` / `DeviceAllocator` /
   `PinnedStorage`. At this point a `--features rocm` build *compiles*
   but `transfer/context.rs` still panics at cudarc imports.

4. **PR #4 — DeviceStream / DeviceEvent trait.**
   Introduce the trait in `dynamo-memory/gpu`; wrap `CudaStream` / `HipStream`.
   Refactor `TransferContext` to hold `Arc<dyn DeviceStream>`. Ship behind
   a `feature = "v2-transfer-context"` if risk budget is tight; otherwise
   replace in-place. Unit tests: round-trip a single-layer memcpy on both
   backends using the same `TransferContext`.

5. **PR #5 — `load_and_validate_tensors` cfg branch.**
   Already correct with the aliased `DeviceAllocator`; only the
   `DeviceStorage::new_from_torch` call site may need a conditional if the
   impls diverge on how they consume a `TorchTensor`. Verify on Qwen3-0.6B.

6. **PR #6 — tests + CI.**
   Add a `kvbm-rocm` job to the build matrix. Run the existing block-manager
   unit tests with `--features rocm --no-default-features` on an MI355X CI
   runner. Snapshot the Qwen3-0.6B e2e shared-prefix bench at
   `DYN_KVBM_CPU_CACHE_GB=8` as a regression gate.

Each PR is landable independently and keeps existing builds green. PRs #1
and #2 have no runtime risk. PR #4 is the one that needs careful review.

## Testing

### Unit

- `lib/llm/src/block_manager/block/transfer/*_test.rs` — parameterise over
  backend via a macro so the same test body runs against CUDA and HIP.
- `dynamo-memory/gpu/hip/*_test.rs` — already exists; extend if the new trait
  needs coverage.

### Integration (on the ROCm host)

The test harness is the existing sglang retest path used in
[bench-results/20260423/summary.md](../../bench-results/20260423/summary.md):

1. `export DYN_KVBM_CPU_CACHE_GB=8`
2. `python3 -m dynamo.sglang --model-path /models/Qwen3-0.6B --tp-size 1 \
     --page-size 64 --attention-backend aiter --mem-fraction-static 0.60`
3. Expect in the log:
   `KVBM v2 connector: registered worker 0 with device_pool …, cpu_pool=8.0 GB`
   (not the current "KvbmWorker construction failed … falling through to
   sglang native HiCache").
4. `python3 -m sglang.bench_serving --backend sglang-oai-chat \
     --base-url http://localhost:8000 --dataset-name generated-shared-prefix \
     --gsp-num-groups 8 --gsp-prompts-per-group 16 \
     --gsp-system-prompt-len 2048 --gsp-question-len 128 --gsp-output-len 256 \
     --max-concurrency 32 …`.

Acceptance gate: KvbmWorker registers without panic; end-to-end bench
matches or improves on the 2026-04-23 numbers
(35.84 req/s, TTFT P50 = 66 ms) for Qwen3-0.6B.

### Negative tests

- Build with `--features rocm,block-manager-cuda` → expect compile error
  from the mutual-exclusion `compile_error!`.
- Build with `--features rocm --no-default-features` on a CUDA host → expect
  link success; at runtime, `HipDeviceAllocator::new` should fail cleanly
  if no HIP runtime is installed.

## Open questions

1. **Does the v2 `KvConnectorLeader` / `KvConnectorWorker` path (TRT-LLM,
   vLLM) still compile without `block-manager-cuda`?** Those integrations
   assume CUDA today (`lib/bindings/kvbm/src/block_manager/vllm/connector/worker.rs:562`
   imports `cudarc::driver::sys`). They should be feature-gated on
   `block-manager-cuda` so a ROCm build drops the vllm/trtllm modules and
   exposes only sglang + raw BlockManager. Acceptable for a first pass —
   vllm-on-ROCm is tracked separately.

2. **Should `NullDeviceAllocator` be the fallback when neither
   `block-manager-cuda` nor `rocm` is selected?** It already exists at
   `storage.rs:496`. Using it would let the `block-manager` feature compile
   standalone for testing layout logic on CPU-only hosts. Probably worth it.

3. **Does the v2 physical transfer executor's `HipBackend` branch at
   `v2/physical/transfer/executor/mod.rs:102` cover every op the block-pool
   lifecycle needs?** Need an audit pass before PR #6; fallback is per-layer
   memcpy which is correct if slow.

4. **NCCL on ROCm uses RCCL.** The `nccl` feature pulls `cudarc/nccl` today.
   Either feature-gate the replicated-mode path on `block-manager-cuda`
   (no NCCL replicated mode on ROCm, sharded only) or port to RCCL bindings.
   First-pass: gate it; ROCm users run sharded mode.

## References

- [KVBM design](./kvbm-design.md) — overall architecture.
- [KVBM bindings README](../../lib/bindings/kvbm/README.md) — env vars, build
  from source, framework integrations.
- [`lib/llm/src/block_manager/storage/hip.rs`](../../lib/llm/src/block_manager/storage/hip.rs)
  — existing HIP storage backend.
- [`lib/llm/src/block_manager/block/transfer/hip.rs`](../../lib/llm/src/block_manager/block/transfer/hip.rs)
  — existing HIP transfer backend.
- [Retest summary (2026-04-23)](../../bench-results/20260423/summary.md) —
  integration landing + where this blocker shows up.
