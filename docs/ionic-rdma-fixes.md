# Ionic RDMA on MI355X: Experience Summary and Cross-Backend Fix Guide

> Comprehensive catalog of every Pensando ionic RDMA issue encountered on
> AMD Instinct MI355X and the fixes applied across MoRI, Mooncake, and
> RIXL/nixl disaggregated serving backends.

## Problem Landscape

Pensando ionic (Pollara 400) NICs on MI355X differ from Mellanox/NVIDIA
ConnectX in five areas that break standard RDMA workflows. Fixes are
organized by the layer they affect, from container setup through
application protocol.

```mermaid
graph TD
    subgraph layer0 [Layer 0 -- Container]
        ABI["libionic ABI mismatch"]
    end
    subgraph layer1 [Layer 1 -- Network]
        IPv4["No IPv4 on ionic ports"]
        Subnet["Subnet mismatch across nodes"]
        MgmtIP["Management IP confusion"]
    end
    subgraph layer2 [Layer 2 -- ibverbs]
        MRLimit["250 MB MR limit"]
        HipHost["hipHostMalloc rejected"]
        NoGDR["No GPUDirect RDMA"]
    end
    subgraph layer3 [Layer 3 -- Transport UCX]
        UDFail["UD ibv_reg_mr fails"]
        GIDIdx["Wrong GID index"]
        DevList["All-device metadata"]
    end
    subgraph layer4 [Layer 4 -- Protocol]
        Chunked["Chunked MR"]
        Slab["Receive slab"]
        Staging["DRAM staging"]
    end
    subgraph layer45 [Layer 4+ -- MoRI EP8+DPA]
        CQE["CQE opcode misreport"]
        StaleGID["Stale GID entries"]
        PreWarm["Session pre-warming"]
    end
    ABI --> IPv4 --> MRLimit --> UDFail --> Chunked
    UDFail --> CQE --> StaleGID --> PreWarm
```

---

## Fix Catalog

### Layer 0 -- Container: libionic ABI Mismatch

**Problem.** The Docker image ships `libionic.so.1.0.54.0-149` but the host
kernel module expects `1.1.54.0-185`. Result: `ibv_devinfo` shows 0 ionic
devices, MoRI asserts `availDevices.size() > 0`.

**Why bind-mount fails.** Docker `-v host.so:/container/libionic.so.1:ro`
follows the container's symlink and mounts at the *target* path
(`libionic.so.1.0.54.0-149`), leaving the symlink unchanged. The old
library is still loaded.

**Fix.** Use `docker cp` after container creation:

```bash
HOST_LIB=$(ls /usr/lib/x86_64-linux-gnu/libionic.so.1.1.* | head -1)
docker cp "$HOST_LIB" CONTAINER:/usr/lib/x86_64-linux-gnu/libionic.so.1
# Verify: must show 8
docker exec CONTAINER ibv_devinfo 2>&1 | grep hca_id | wc -l
```

Or use the helper: `bash setup_network.sh --fix-abi CONTAINER`

**Applies to:** All backends (MoRI, Mooncake, RIXL). Any process calling
ibverbs on ionic inside a container hits this.

**Files:**
- `scripts/benchmark/setup_network.sh` -- `fix_abi()` function
- `scripts/run_infx_benchmarks.sh` -- `fix_libionic()` after `start_container()`
- `InferenceX/.../amd_utils/env.sh` -- auto-fix from `/host_libs`
- `InferenceX/.../amd_utils/job.slurm` -- `-v /usr/lib/x86_64-linux-gnu:/host_libs:ro`

---

### Layer 1a -- Network: IPv4 on Ionic Ports

**Problem.** ionic ports ship with no IPv4 address. Without IPv4, the RDMA
GID table lacks IPv4-mapped entries (`::ffff:a.b.c.d`). RoCE v2 QP
transitions (INIT to RTR) call `ibv_modify_qp` which requires a valid GID.
Result: `EINVAL` and silent process death.

**Fix.** Assign IPv4 addresses based on GID fabric subnet prefixes:

```bash
bash scripts/benchmark/setup_network.sh          # auto-detect node ID
bash scripts/benchmark/setup_network.sh --verify  # check
```

The script reads each device's GID[1] (ULA prefix) to derive a unique
subnet number, then assigns `192.168.{subnet}.{node_id}/24`.

**Applies to:** All RDMA backends.

**Files:**
- `scripts/setup_ionic_network.sh` -- full version with `--in-container`
- `scripts/benchmark/setup_network.sh` -- lightweight version
- `InferenceX/.../amd_utils/env.sh` -- inline loop for CI

---

### Layer 1b -- Network: Subnet Mismatch Across Nodes

**Problem.** ionic device indices (`ionic_0` through `ionic_7`) do NOT map
to the same physical port on every node. On chi2899 `ionic_0` is
`enp233s0` (subnet 192.168.1/26), but on chi2900 `ionic_0` is `enp9s0`
(subnet 192.168.1/20). If a backend pairs devices by index, QPs on
mismatched subnets time out.

**Diagnosis:**

```bash
# Compare subnet sets between nodes (must be identical)
for node in nodeA nodeB; do
    echo "=== $node ==="; ssh $node '
    for i in 0 1 2 3 4 5 6 7; do
        printf "ionic_%s subnet=%s\n" $i \
            $(cat /sys/class/infiniband/ionic_$i/ports/1/gids/1 | cut -d: -f4)
    done'
done
# Subnets will appear in DIFFERENT ORDER per node — this is expected.
# What matters: both nodes have the SAME SET of 8 subnets.
```

**Fix.**

| Backend | How subnet matching works | User action needed |
|---------|--------------------------|-------------------|
| **MoRI** | **Automatic.** `SearchBySubnet` in `RegEndpoint` handler scans all local GID entries to find a NIC matching the initiator's subnet. | Just pass all 8 devices: `--disaggregation-ib-device ionic_0,...,ionic_7` |
| **Mooncake** | **Automatic.** `get_mooncake_ionic_device()` in `mooncake_rocm_staging.py` reads GID tables and selects a device per GPU. | No `--mooncake-ib-device` needed; auto-detects from sysfs |
| **RIXL** | Semi-auto. UCX device_list filtering + GID auto-detect. | Pass all devices; monkey-patch filters |

**Prerequisite for all backends:** IPv4 must be assigned on every ionic
port (`setup_ionic_network.sh`) — without IPv4, no IPv4-mapped GIDs
exist in the GID table, and subnet matching has no data to work with.

**Applies to:** All backends. MoRI is fully self-healing; Mooncake/RIXL
need explicit device selection or auto-detect filtering.

---

### Layer 1c -- Network: Management IP Confusion

**Problem.** After adding IPv4 to ionic ports, `hostname -I` may return an
ionic address first. Using this for etcd/nats/bootstrap breaks control
plane connectivity.

**Fix.** Always use `ip route get 1.1.1.1 | awk '/src/ {print $7}'` for
management IP.

**Applies to:** All backends and orchestration scripts.

---

### Layer 2a -- ibverbs: 250 MB Memory Registration Limit

**Problem.** ionic `ibv_reg_mr` enforces two hard limits:
- Single MR: max ~199 MB
- Total per device: ~250 MB

DeepSeek-R1 KV cache is ~1.7 GB per TP worker, far exceeding both limits.

**Fix.** Chunked register-transfer-deregister:
1. Split data into 190 MB chunks
2. For each chunk: `ibv_reg_mr` -> RDMA write -> `ibv_dereg_mr`
3. Total registered memory stays under 250 MB at all times

Mooncake: `_chunked_rdma_write()` in `mooncake_rocm_staging.py`
RIXL: `_chunked_rixl_write()` in `nixl_rocm_staging.py`

**Applies to:** Mooncake and RIXL (MoRI has its own native path that
handles this in C++).

**Configurable:** `MOONCAKE_IONIC_MR_CHUNK_MB` / `NIXL_IONIC_MR_CHUNK_MB`
(default 190).

---

### Layer 2b -- ibverbs: hipHostMalloc Rejected

**Problem.** `ibv_reg_mr` returns `EINVAL` on memory allocated via
`hipHostMalloc` (which `torch.pin_memory()` uses internally). ionic does
not recognize HIP's pinned memory format.

**Fix.** Use POSIX `mmap(-1, size)` + `mlock()` for all host staging
buffers. Never use `torch.empty(...).pin_memory()` or `hipHostMalloc`
for ionic-registered memory.

**Applies to:** Mooncake and RIXL staging.

**Files:** `rocm_dram_staging_common.py` -- `RocmDramStaging.create()`

---

### Layer 2c -- ibverbs: No GPUDirect RDMA

**Problem.** ionic does not support GPUDirect RDMA (`ibv_reg_mr` on GPU
VRAM pointers fails with `ENOMEM`). KV data lives on GPU but cannot be
directly RDMA'd.

**Fix.** DRAM staging: mirror every GPU KV buffer in host DRAM, D2H copy
before send, H2D copy after receive.

```
GPU VRAM --hipMemcpy D2H--> DRAM (mmap) --RDMA--> Remote DRAM --hipMemcpy H2D--> GPU VRAM
```

**Applies to:** Mooncake and RIXL (MoRI handles GPU memory natively via
its own staging in C++).

**Files:** `rocm_dram_staging_common.py` -- shared `RocmDramStaging` class

---

### Layer 3a -- UCX Transport: UD ibv_reg_mr Fails

**Problem.** UCX's Unreliable Datagram (UD) transport creates internal
memory pools (`ud_tx_skb`) using `ibv_reg_mr` with `access=0xf`
(including `IBV_ACCESS_ON_DEMAND`). ionic does not support on-demand
paging, so UD pool allocation fails.

**Fix.** Restrict UCX to RC verbs only:

```bash
export UCX_TLS=rc_v,tcp
export UCX_IB_REG_METHODS=direct
```

Set via `os.environ.setdefault()` in `nixl_rocm_staging.py` before UCX
backend initialization.

**Applies to:** RIXL/nixl only (MoRI and Mooncake use direct ibverbs, not
UCX).

---

### Layer 3b -- UCX Transport: Wrong GID Index

**Problem.** UCX defaults to GID index 2 (first IPv4-mapped GID), which is
typically the pre-configured management IP (e.g., 192.168.1.x). This
management subnet may not have RDMA L2 connectivity between nodes.

**Fix.** Auto-detect the correct GID index by scanning the GID table and
skipping management subnets:

```python
_MGMT_SUBNETS = frozenset(["192.168.1", "192.168.48"])

for idx in range(16):
    gid = read_sysfs(f"/sys/class/infiniband/{dev}/ports/1/gids/{idx}")
    ipv4 = parse_ipv4_mapped(gid)
    subnet = ".".join(ipv4.split(".")[:3])
    if subnet not in _MGMT_SUBNETS:
        return idx  # this is the RDMA-capable GID
```

**Applies to:** RIXL/nixl only.

**Configurable:** `NIXL_IONIC_MGMT_SUBNETS` env var (default
`192.168.1,192.168.48`).

**Files:** `nixl_rocm_staging.py` -- `_get_ionic_rdma_config()`

---

### Layer 3c -- UCX Transport: All-Device Metadata

**Problem.** UCX worker addresses (embedded in RIXL agent metadata) contain
connection info for ALL RDMA devices visible at `ucp_init()` time. When
the remote peer loads this metadata via `loadRemoteMD`, UCX tries to
create QPs to every advertised device. Devices on mismatched subnets
cause connection timeouts, and a single timeout fails the entire
`loadRemoteMD` call.

**Fix.** Pass `device_list` to `create_backend("UCX", {"device_list": "..."})`.
This calls `config.modifyAlways("NET_DEVICES", ...)` which restricts the
UCX context at `ucp_init()` time. Worker addresses then only advertise
the listed devices.

Both prefill and decode must use the same restriction so that metadata on
both sides is consistent.

**Applies to:** RIXL/nixl only.

**Files:** `nixl_rocm_staging.py` -- monkey-patched `create_backend`

---

### Layer 4a -- Protocol: Receive Slab

**Problem.** The decode side needs a pre-registered RDMA receive target for
KV data. Registering the full KV buffer (1.7 GB) exceeds ionic limits.

**Fix.** Register a single 200 MB `mmap+mlock` "receive slab". Prefill
RDMA-writes into the slab in chunks. Decode copies
slab -> DRAM staging -> GPU after each transfer.

**Applies to:** Mooncake and RIXL.

**Configurable:** `NIXL_RECV_SLAB_MB` / `MOONCAKE_RECV_SLAB_MB` (default
200).

---

### Layer 4b -- Protocol: Slab-to-GPU Direct Copy Optimization

**Problem.** The original receive path was slab -> `ctypes.memmove` -> DRAM
staging -> `hipMemcpy H2D` -> GPU. The `memmove` between two host buffers
runs at only 7.6 GB/s, consuming 66% of total pipeline time.

**Fix.** Skip the DRAM staging buffer entirely. Copy directly from slab to
GPU using `hipMemcpyAsync`:

```
Before: slab --memmove(7.6 GB/s)--> staging --hipMemcpy(56 GB/s)--> GPU  (~30 ms)
After:  slab --hipMemcpyAsync(56 GB/s)-------------------------------> GPU  (~3.5 ms)
```

Additionally, register the slab with HIP (`hipHostRegister`) and bind it
to the NUMA node closest to the ionic NIC (`mbind(MPOL_BIND)`) for
optimal DMA performance.

**Applies to:** Mooncake and RIXL (both staging modules updated).

**Files:**
- `rocm_dram_staging_common.py` -- new `hip_host_register()`, `numa_bind_buffer()`
- `nixl_rocm_staging.py` -- `_patched_recv_poll` uses `copy_h2d_direct`
- `mooncake_rocm_staging.py` -- `_patched_recv_poll` uses `copy_h2d_direct`

---

### Layer 4c -- Protocol: max_sge=2 for Pensando

**Problem.** ionic hardware limits scatter-gather elements per operation.

**Fix.** Detect Pensando vendor ID (`0x1dd8`) and cap `max_sge` to 2.

MoRI: `mori-amd/src/io/rdma/backend_impl.cpp` -- `maxMsgSge = min(maxSge, 2)`
Mooncake: `patches/mooncake_rocm_rdma.patch` -- `config.cpp` vendor check

**Applies to:** MoRI and Mooncake (RIXL delegates to UCX which handles
this internally).

---

### Layer 5 -- UCX/UCT: IBV_ACCESS_REMOTE_ATOMIC (FIXED — vendor-aware UCX 1.12 source build)

**Problem.** UCX's UCT IB memory domain (`uct_ib_md_mem_reg`) hardcodes
`IBV_ACCESS_REMOTE_ATOMIC (0x8)` in MR access flags, making every
`ibv_reg_mr` call use `access=0xf`. ionic rejects this with `EINVAL`.
This is independent of UCP feature flags -- even removing
`UCP_FEATURE_AMO32|AMO64` from the UCP context does NOT prevent UCT from
requesting atomic access.

**Root cause.** `UCT_IB_MEM_ACCESS_FLAGS` macro in
`ucx/src/uct/ib/base/ib_md.h` hardcodes all four access bits including
`IBV_ACCESS_REMOTE_ATOMIC`. This macro is used in:
- `dev->mr_access_flags` initialization (both verbs and mlx5 MD open)
- `uct_ib_memh_access_flags()` (all MR registrations)
- `ibv_reg_dmabuf_mr` probe in `uct_ib_md_open_common`
- QP access flags in `uct_rc_iface_qp_init`

**Fix applied.** Removed `IBV_ACCESS_REMOTE_ATOMIC` from the
`UCT_IB_MEM_ACCESS_FLAGS` macro, reducing access flags from `0xf` to
`0x7`. All MR registrations now use
`IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ`.

Two fix paths were applied:

1. **Source rebuild** (custom UCX at `/opt/cluster-test/`):
   Patched `ucx/src/uct/ib/base/ib_md.h`, rebuilt `libuct_ib.so` and
   `libuct_ib_mlx5.so` from `build_rocm/`, installed to
   `/opt/cluster-test/lib/ucx/`.

2. **Binary patch** (system UCX at `/usr/lib/x86_64-linux-gnu/ucx/`):
   Patched 5 locations in `libuct_ib.so.0.0.0`:
   - `uct_ib_memh_access_flags`: `add $0x4f` → `add $0x47`
   - dmabuf probe: `mov $0xf,%r9d` → `mov $0x7,%r9d`
   - devx reg_mr: `mov $0xf,%r8d` → `mov $0x7,%r8d`
   - devx mem_attach: `mov $0xf,%r8d` → `mov $0x7,%r8d`
   - QP init: `movl $0xf` → `movl $0x7`

**Critical caveat.** The `UCT_IB_MEM_ACCESS_FLAGS` macro change and the
`UCX_IB_DISABLE_ATOMIC` env var patch affect ALL users of `libuct_ib.so`
in the process, including **RCCL** (ROCm's NCCL). RCCL uses UCX for
inter-GPU allreduce and **requires** `IBV_ACCESS_REMOTE_ATOMIC` for some
collective algorithms. Setting `UCX_IB_DISABLE_ATOMIC=y` globally or
patching the macro causes RCCL to hang at initialization.

**Proper fix needed.** The stripping must be **vendor-aware**: detect
Pensando vendor ID (`0x1dd8`) from `md->dev.ibv_attr.vendor_id` inside
`uct_ib_reg_mr()` and strip REMOTE_ATOMIC only for ionic devices. RCCL
uses XGMI (not ionic) for inter-GPU communication, so ionic-specific
stripping would not affect it. This requires a 10-15 line UCX patch
with vendor detection logic.

**Current status:** Vendor-aware fix built from UCX 1.12 source (matching
container ABI). The fix adds a vendor check in `uct_ib_md_access_flags()`:

```c
if (IBV_DEV_ATTR(&md->dev, vendor_id) == 0x1dd8) {
    access_flags &= ~IBV_ACCESS_REMOTE_ATOMIC;
}
```

This strips `IBV_ACCESS_REMOTE_ATOMIC` only for ionic (Pensando `0x1dd8`).
RCCL uses XGMI (not ionic) and is unaffected — allreduce confirmed working.

**Important:** The container ships UCX 1.12; the `ucx/build_rocm/` tree is
UCX 1.21 (ABI-incompatible — causes segfault if deployed to UCX 1.12
container). Use the ABI-compatible build at `ucx-1.12/build_ionic/`.

**Deploy:**
```bash
# ABI-compatible UCX 1.12 build (535 KB, matches container's libucx0)
docker cp ucx-1.12/build_ionic/src/uct/ib/.libs/libuct_ib.so.0.0.0 \
    <container>:/usr/lib/x86_64-linux-gnu/ucx/libuct_ib.so.0.0.0
```

**Tested:** RIXL disagg serving 3/3 requests PASS (Qwen2.5-0.5B, chi2811↔chi2812).
RCCL allreduce passes. No segfaults (ABI-compatible build).

**Source:** `ucx-1.12/src/uct/ib/base/ib_md.c` — patched `uct_ib_md_access_flags()`.

**Deployment script:** `ucx/fix_ionic_atomic_flags.sh`
```bash
# Source rebuild + install
./fix_ionic_atomic_flags.sh rebuild /opt/cluster-test/lib/ucx

# Binary patch any libuct_ib.so
./fix_ionic_atomic_flags.sh binpatch /path/to/libuct_ib.so.0.0.0
```

**Applies to:** RIXL/nixl only (Mooncake uses `ibv_reg_mr(access=0x7)` directly).

---

## Layer 4 — CQE Opcode Misreport (ionic driver bug)

### Problem

When an RDMA WRITE operation fails on ionic (e.g., `transport retry counter
exceeded`, status=12), the ionic driver reports the CQE with `opcode=0`
(`IBV_WC_SEND`) instead of the correct `opcode=1` (`IBV_WC_RDMA_WRITE`).

In MoRI's `NotifManager::ProcessOneCqe`, the opcode determines the error
handler: `IBV_WC_SEND` logs the error but does NOT update `TransferStatus`,
while the WRITE handler (else branch) correctly calls
`status->Update(StatusCode::ERR_RDMA_OP, ...)`. When a failed WRITE is
misclassified as SEND, the transfer status is never updated, and the decode
worker waits indefinitely for KV transfer completion.

**Evidence:**
- `wr_id` values in SEND CQEs are large heap pointers (e.g., `111139853241008`),
  matching `CqCallbackMessage*` from WRITE operations. Notification SEND uses
  small `TransferUniqueId` values.
- With `enable_notification=False` (SGLang disagg default), no `IBV_WR_SEND`
  operations are posted, so any `IBV_WC_SEND` CQE must be a misreported WRITE.
- MoRI stress test (`tests/python/io/stress_test.py`) passes because all
  completions succeed — the opcode is only wrong for FAILED completions.
- RCCL allreduce (3 Tbps, 24 GPUs, 0 errors) uses different QP configuration
  and is unaffected.

**Impact:** EP8+DPA disaggregated serving hangs on the second request.
The first request succeeds, but subsequent requests trigger RDMA WRITE
failures (possibly due to concurrent QP load), and the misreported CQE
prevents proper error handling and retry.

### Fix (MoRI C++ patch)

In `src/io/rdma/backend_impl.cpp`, `ProcessOneCqe` method, add a `wr_id`
check to distinguish true SEND completions from misreported WRITE completions:

```cpp
} else if (wc[i].opcode == IBV_WC_SEND) {
    uint64_t id = wc[i].wr_id;
    if (wc[i].status != IBV_WC_SUCCESS && id > 0x100000) {
        // ionic CQE bug: RDMA_WRITE error reported as SEND. Route to WRITE error handler.
        CqCallbackMessage* msg = reinterpret_cast<CqCallbackMessage*>(id);
        uint32_t lastBatchSize = msg->meta->finishedBatchSize.fetch_add(msg->batchSize);
        msg->meta->status->Update(StatusCode::ERR_RDMA_OP, ibv_wc_status_str(wc[i].status));
        MORI_IO_ERROR("CQE WRITE-as-SEND fix wr_id {} status {}: {}",
                      id, wc[i].status, ibv_wc_status_str(wc[i].status));
        if ((lastBatchSize + msg->batchSize) == msg->meta->totalBatchSize) {
            delete msg->meta;
        }
        delete msg;
    } else if (wc[i].status != IBV_WC_SUCCESS) {
        MORI_IO_ERROR("NotifManager receive send cqe failed for wr_id {} status {}: {}",
                      id, wc[i].status, ibv_wc_status_str(wc[i].status));
    }
```

**Rebuild:** `cd build && cmake --build . --target mori_io -j8`, then copy
`build/src/io/libmori_io.so` to `python/mori/libmori_io.so`.

**Result:** EP8+DPA benchmark completes (160/160 requests, 0 hangs). RDMA
WRITE failures still occur (ionic hardware issue), but they are now properly
reported to the transfer status, allowing the framework to handle retries.

**Files:**
- `src/io/rdma/backend_impl.cpp` — `ProcessOneCqe` method (~line 332)
- Related: `FIXME` comment at line 306 about notification index wrap-around

**Applies to:** MoRI only (Mooncake and RIXL use different CQ handling).

---

## Layer 5 — Stale GID Table Entries

### Problem

When `setup_ionic_network.sh` adds new IPv4 addresses to ionic interfaces,
old addresses from previous configurations remain. Each IPv4 creates a GID
entry in the RDMA GID table. MoRI selects the GID index based on table
order, and may pick a stale GID that points to a subnet the remote node
doesn't have, causing `ibv_modify_qp` INIT→RTR to fail with
`Connection timed out`.

**Evidence:**
- chi2900 had 3 IPs per ionic interface (2 stale + 1 correct)
- GID[2] pointed to stale `192.168.1.100` (old subnet)
- Remote node chi2870 only had `192.168.165-172.70` (new subnet)
- QP setup for the first pair succeeded (lucky GID pick), second pair failed

### Fix

`setup_ionic_network.sh` now automatically removes stale IPs before adding
the correct one:

```bash
# Remove stale IPs on non-matching subnets (prevents GID table pollution)
stale_ips=$(ip -4 addr show "$iface" | grep "inet 192.168\." | \
            grep -v "192.168.${subnet}\." | awk '{print $2}' || true)
for stale in $stale_ips; do
    ip addr del "$stale" dev "$iface" 2>/dev/null || true
    echo "  DEL: ionic_$i ($iface) removed stale $stale"
done
```

**Files:**
- `scripts/setup_ionic_network.sh` — IP assignment loop (~line 203)
- `scripts/preflight_check.sh` — auto-runs setup when ionic IPv4 < 8/8

**Applies to:** All backends (MoRI, Mooncake, RIXL).

---

## Layer 6 — Session Pre-Warming for EP8+DPA (performance optimization)

### Problem

In EP8+DPA disaggregated serving, the first KV transfer after a decode peer
registers triggers **lazy session creation**: each prefill DP rank creates 61
sessions (one per KV cache layer) to each decode worker. With 8 DP ranks ×
61 layers × 2 decode workers = **976 sessions**, each requiring a TCP
round-trip (`AskRemoteMemoryRegion`) and `ibv_reg_mr` on the decode side.

Without pre-warming, session creation happens **during** the first
`batch_write`, mixing `ibv_reg_mr` and `ibv_post_send` on the same QPs.
This creates a burst of ~488 `ibv_reg_mr` calls on each decode node at the
exact moment data is being transferred, widening the window for any ionic
driver race conditions.

### Fix

In `conn.py`, add session pre-warming in `_add_remote_peer`, immediately
after `register_remote_engine`:

```python
# Pre-warm: create all sessions upfront to complete MR registration
# before real data transfer starts.
try:
    n_warm = min(len(self.kv_mem_descs), len(register_info.dst_kv_mem_descs))
    for i in range(n_warm):
        self.engine.create_session(self.kv_mem_descs[i],
                                   register_info.dst_kv_mem_descs[i])
    logger.info("Pre-warmed %d sessions for peer %s", n_warm, engine_key)
except Exception as e:
    logger.warning("Session pre-warm failed for %s: %s", engine_key, e)
```

### Unit Test Results (1P2D, 8 devices × 61 buffers × 2 targets)

| Metric | Without Pre-warming | With Pre-warming |
|--------|:-------------------:|:----------------:|
| Errors | 0 | 0 |
| Avg transfer time | 0.569s | 0.136s |
| Speedup | — | **4.2x** |
| Pre-warm overhead | — | 0.137s (one-time) |

Pre-warming separates `ibv_reg_mr` (startup) from `ibv_post_send`
(inference), reducing first-transfer latency by 4.2x. This is a
**performance optimization**, not a correctness fix — the CQE opcode
fix (Layer 4) handles correctness.

**Files:**
- `sglang/python/sglang/srt/disaggregation/mori/conn.py` — `_add_remote_peer`

**Applies to:** MoRI EP8+DPA only.

---

## Layer 7 — QP Error Recovery: Session Invalidation (REDUCED — cross-subnet fix eliminates root cause)

### Problem

When an ionic RDMA WRITE fails (status 10 `remote_access_error` or status 12
`transport_retry_exceeded`), the QP enters `IBV_QPS_ERR` state. MoRI's
`GetOrCreateSessionCached` returns the cached session that holds the dead QP.
All subsequent `ibv_post_send` calls on that QP return `Work Request Flushed
Error` (status 5) — a permanent failure cascade.

Key code issues:
- `RdmaBackendSession::Alive()` always returns `true` (no health check)
- `sessionCache` has no eviction for dead sessions
- `CreateSession` reuses existing QP endpoints from `rTable` (doesn't create new QPs)

### Partial Fix Implemented

**Session MarkDead + lazy eviction** (in `backend_impl.cpp`):
1. Added `std::shared_ptr<std::atomic<bool>> dead_` to `RdmaBackendSession`
2. `NotifManager::ProcessOneCqe` calls `QpErrorCallback` on primary CQE errors
3. `InvalidateSessionsByRemoteEngine()` marks matching sessions as dead
4. `GetOrCreateSessionCached()` evicts dead sessions and creates new ones

**Result**: Sessions are correctly marked dead and evicted. But new sessions
still use the old ERROR-state QP because `CreateSession` → `CountEndpoint` → 
`GetAllEndpoint` returns the stale QP from `rTable`.

### What's Needed but Not Yet Implemented

**QP endpoint removal from `rTable` + `epsMap`** — This requires a
`RemoveEndpointsByRemoteEngine()` method on `RdmaManager`. However, calling it
from the CQE error path causes a **deadlock**:

```
NotifManager thread:
  EnumerateEndpoints() [holds rdma->mu shared_lock]
    → ProcessOneCqe()
      → callback → InvalidateSessionsByRemoteEngine()
        → rdma->RemoveEndpoints() [needs rdma->mu unique_lock]
        → DEADLOCK (shared_lock + unique_lock on same thread)
```

Moving `RemoveEndpoints` to the eviction path in `GetOrCreateSessionCached`
(worker thread) also risks deadlock:
```
Worker: sessionCacheMu → RemoveEndpoints (rdma->mu unique_lock)
Notif:  rdma->mu shared_lock → callback → sessionCacheMu
→ lock order inversion
```

### Recommended Architecture Change

To properly fix, MoRI needs one of:
1. **Deferred cleanup queue**: callback pushes `(remoteKey)` to a lock-free queue;
   a separate thread processes removals asynchronously
2. **QP state check in `CreateSession`**: query `ibv_query_qp()` before reusing
   an endpoint; if QP is in ERR state, destroy it and create a new one
3. **Endpoint versioning**: add a generation counter; `CreateSession` skips
   endpoints whose generation doesn't match the current value

Option 2 is simplest and doesn't require lock changes.

### Current Workaround

The CQE opcode fix (Layer 4) prevents hangs — failed transfers report errors
to SGLang. With session `MarkDead`, subsequent requests on different sessions
work. The cross-subnet fix (Layer 8) eliminates the primary source of
`transport_retry_exceeded` errors, which were the main trigger for QP error
states. Remaining QP errors should be rare (ionic hardware transients only).

**Files:**
- `src/io/rdma/backend_impl.cpp` — `ProcessOneCqe`, `GetOrCreateSessionCached`,
  `InvalidateSessionsByRemoteEngine`
- `src/io/rdma/backend_impl.hpp` — `RdmaBackendSession::dead_`, `QpErrorCallback`

---

## Layer 8 — Cross-Subnet RDMA Failure (ionic hardware limitation)

### Problem

Ionic NICs **only support RDMA between NICs on the same subnet**. Cross-subnet
RDMA WRITE fails silently with `transport retry counter exceeded` (~1048ms).
IP-level ping works across subnets, but RoCE data path does not.

**Proof** (unit test with forced device selection):
- `ionic_0(subnet 178) ↔ ionic_2(subnet 178)` = **0 errors** ✅
- `ionic_0(subnet 178) ↔ ionic_0(subnet 177)` = **HUNG** ❌
- `ionic_0(subnet 178) ↔ ionic_1(subnet 179)` = **HUNG** ❌

### Root Cause

Each node's `ionic_N` label maps to **different physical PCI addresses** and
**different subnets** across nodes (PCI bus enumeration order varies):

```
chi2811: ionic_0=PCI:79:00(subnet 178), ionic_2=PCI:69:00(subnet 177)
chi2812: ionic_0=PCI:69:00(subnet 177), ionic_2=PCI:79:00(subnet 178)
```

MoRI's `BuildRdmaConn` (initiator/prefill) calls `Search(topo.local)` which
uses `MatchGpuAndNic()` to select a NIC by PCI topology — this is correct.
But the responder (decode) in `HandleControlPlaneProtocol` `RegEndpoint`
also uses `Search(msg.topo.remote)` for the **remote** GPU ID against
**local** PCI topology, which can select a different-subnet NIC.

**Why stress_test passes but disagg fails:** stress_test connects each GPU
process to only 1 peer GPU, and identical PCI layouts create diagonal
(same-index, same-subnet) paths. Disagg requires each prefill DP rank to
connect to ALL 8 decode DP ranks — 7 of 8 are cross-index, hitting
different subnets.

### Fix Implemented

**`SearchBySubnet(remoteGid)`** — new method on `RdmaManager` that extracts
the `/24` subnet from the initiator's IPv4-mapped GID and scans all local
devices' GID tables to find a matching one.

IPv4-mapped GID layout (`::ffff:A.B.C.D`):
```
bytes  0–9:  0x00 (all zeros)
bytes 10–11: 0xff, 0xff
byte  12:    A (192)
byte  13:    B (168)
byte  14:    C (subnet — THIS is compared)
byte  15:    D (node ID)
```

In `HandleControlPlaneProtocol` `RegEndpoint` handler, after the topology-based
`Search()`, `SearchBySubnet(msg.eph.eth.gid)` overrides the device selection
if the topology-based pick is on a different subnet:

```cpp
auto candidates = rdma->Search(msg.topo.remote);
auto [devId, weight] = candidates[0];

auto subnetDev = rdma->SearchBySubnet(msg.eph.eth.gid);
if (subnetDev.has_value() && *subnetDev != devId) {
    MORI_IO_INFO("RegEndpoint: subnet-match override dev {} -> {}",
                 devId, *subnetDev);
    devId = *subnetDev;
}

application::RdmaEndpoint lep = rdma->CreateEndpoint(devId);
```

The method iterates all `availDevices` and for each, queries every GID table
entry via `ibv_query_gid`. A match requires: IPv4-mapped format (first 10
bytes zero, bytes 10–11 = `0xff`) AND byte 14 (subnet octet) equal to the
initiator's.

**Auto-apply:** `mori_patches.py` includes this patch (patch 3). Run inside
container: `python3 /tmp/mori_patches.py` — patches both `.hpp` and `.cpp`,
then rebuilds `libmori_io.so`.

**AskMemoryRegion consistency:** `AskMemoryRegion` receives `msg.devId` from
the initiator and uses it directly (`rdma->RegisterLocalMemory(msg.devId, ...)`).
The `devId` sent back in `WriteMessageRegEndpoint` is the subnet-matched one,
so the initiator's subsequent `AskRemoteMemoryRegion(ekey, ep.rdevId, ...)` will
use the correct device.

**Files:**
- `mori-amd/src/io/rdma/backend_impl.hpp` — `SearchBySubnet` declaration
- `mori-amd/src/io/rdma/backend_impl.cpp` — `SearchBySubnet` impl + `RegEndpoint` handler
- `dynamo/scripts/mori_patches.py` — auto-apply patch (patch 3)
- `mori-amd/src/application/topology/system.cpp` — `MatchGpuAndNic` (unchanged, fallback)

**Applies to:** MoRI on multi-node ionic clusters with heterogeneous PCI topology.

---

## Cross-Backend Applicability Matrix

| Fix | MoRI | Mooncake | RIXL/nixl | Scope |
|-----|:----:|:--------:|:---------:|-------|
| libionic ABI (docker cp) | X | X | X | Generic ionic |
| IPv4 on ionic ports | X | X | X | Generic ionic |
| Subnet matching | X | X | X | Generic ionic |
| Stale GID cleanup | X | X | X | Generic ionic |
| Management IP (ip route get) | X | X | X | Generic ionic |
| Cross-subnet NIC selection (SearchBySubnet) | X | | | MoRI EP8+DPA (ionic same-subnet) |
| CQE opcode misreport (WRITE→SEND) | X | | | MoRI EP8+DPA |
| Session pre-warming (perf) | X | | | MoRI EP8+DPA |
| QP error recovery / session invalidation | X (partial) | | | MoRI EP8+DPA |
| mmap+mlock (not hipHostMalloc) | | X | X | Mooncake+RIXL |
| DRAM staging (no GPUDirect) | | X | X | Mooncake+RIXL |
| Chunked MR (190 MB) | | X | X | Mooncake+RIXL |
| Receive slab (200 MB) | | X | X | Mooncake+RIXL |
| max_sge=2 for Pensando | X | X | | MoRI+Mooncake |
| UCX device_list filtering | | | X | RIXL only |
| UCX_TLS=rc_v (no UD) | | | X | RIXL only |
| UCX_IB_GID_INDEX auto-detect | | | X | RIXL only |
| Slab-to-GPU direct copy | | X | X | Mooncake+RIXL |
| hipHostRegister + NUMA bind | | X | X | Mooncake+RIXL |
| UCT IBV_ACCESS_REMOTE_ATOMIC | | | Fixed | RIXL only (vendor-aware: strips atomic for ionic only, RCCL unaffected) |

### Why Each Backend Needs Different Fixes

**Generic fixes (all backends):** The first 4 rows are ionic hardware-level
issues unrelated to which transfer backend is used. Any process calling
ibverbs on ionic in a container hits the ABI mismatch. Any RoCE v2 QP
needs IPv4-mapped GIDs. Any multi-node RDMA must deal with inconsistent
ionic device indices. Any orchestration script must avoid `hostname -I`.

**Mooncake + RIXL shared fixes (MoRI does not need):** MoRI has its own
C++ ionic provider (`mori-amd/src/.../ionic/ionic.cpp`) that handles GPU
memory staging, MR management, and device selection internally. Mooncake
and RIXL operate through Python monkey-patches and call ibverbs via their
respective engines, so they must implement DRAM staging, mmap+mlock
allocation, and chunked MR in user-space Python code. The shared base
class `RocmDramStaging` in `rocm_dram_staging_common.py` provides the
mmap+mlock + hipMemcpy D2H/H2D primitives used by both.

**RIXL-only fixes (MoRI and Mooncake do not need):** RIXL uses UCX as its
RDMA transport layer, while MoRI and Mooncake use ibverbs directly. UCX
introduces three additional ionic-specific issues:
1. UCX's UD transport creates internal memory pools with
   `ibv_reg_mr(access=0xf)` including on-demand paging flags that ionic
   rejects -- fixed by restricting to `UCX_TLS=rc_v,tcp`.
2. UCX worker addresses embed connection info for ALL devices discovered
   at `ucp_init()` time; mismatched-subnet devices cause
   `ucp_ep_create` timeouts -- fixed by injecting `device_list` into
   `create_backend()`.
3. UCX defaults to GID index 2 (first IPv4-mapped GID = management IP
   without RDMA L2 connectivity) -- fixed by auto-detecting the correct
   GID index from sysfs and setting `UCX_IB_GID_INDEX`.

**max_sge=2 (MoRI + Mooncake, not RIXL):** ionic hardware limits
scatter-gather elements to 2. MoRI caps this in `backend_impl.cpp` and
Mooncake in `mooncake_rocm_rdma.patch`. RIXL delegates to UCX which
manages SGE limits internally via its transport negotiation.

### Adding a New RDMA Backend on Ionic

If you add a 4th disaggregation backend (e.g., a future NCCL-based or
custom ibverbs backend), apply fixes in this order:

1. **Layer 0-1 (mandatory):** Run `setup_network.sh --fix-abi` and
   `setup_network.sh` for IPv4. These are backend-agnostic.
2. **Layer 2 (if your backend uses ibverbs from Python):** Use
   `RocmDramStaging` from `rocm_dram_staging_common.py` for host buffers.
   Never use `torch.pin_memory()` or `hipHostMalloc`. Implement chunked
   MR (190 MB max per registration).
3. **Layer 2 (if your backend has a C++ engine):** Cap `max_sge` to 2
   for Pensando vendor ID `0x1dd8`. Handle GPU memory staging in C++.
4. **Layer 3 (if your backend uses UCX):** Set `UCX_TLS=rc_v,tcp`,
   `UCX_IB_REG_METHODS=direct`, and auto-detect `UCX_IB_GID_INDEX`
   using `_get_ionic_rdma_config()` from `nixl_rocm_staging.py`.
5. **Layer 4 (if your backend needs pre-registered receive buffers):**
   Implement a receive slab (200 MB mmap+mlock) and post-receive copy
   chain (slab -> DRAM staging -> GPU).

---

## Architecture

```mermaid
flowchart LR
    subgraph prefill [Prefill Node]
        GPU_P["GPU VRAM\n KV cache"]
        DRAM_P["DRAM staging\n mmap+mlock"]
        GPU_P -->|"hipMemcpy D2H"| DRAM_P
    end

    subgraph rdma [RDMA Transfer]
        ChunkMR["Chunked MR\n 190 MB register\n transfer\n deregister"]
    end

    subgraph decode [Decode Node]
        Slab["Receive slab\n 200 MB\n pre-registered"]
        DRAM_D["DRAM staging\n mmap+mlock"]
        GPU_D["GPU VRAM\n KV cache"]
        Slab -->|memcpy| DRAM_D
        DRAM_D -->|"hipMemcpy H2D"| GPU_D
    end

    DRAM_P --> ChunkMR --> Slab
```

### Shared vs Backend-Specific Code

```mermaid
graph TD
    Common["rocm_dram_staging_common.py\n RocmDramStaging\n mmap+mlock, D2H, H2D, translate"]

    Mooncake["mooncake_rocm_staging.py\n _chunked_rdma_write\n _patched_register\n TCP/RDMA toggle"]

    RIXL["nixl_rocm_staging.py\n _chunked_rixl_write\n _get_ionic_rdma_config\n UCX device_list\n receive slab"]

    Scripts["setup_network.sh\n IPv4, ABI fix\n subnet matching"]

    Common --> Mooncake
    Common --> RIXL
    Scripts --> Mooncake
    Scripts --> RIXL
    Scripts --> MoRI_native["MoRI C++\n native ionic provider"]
```

---

## File Reference

| Problem | File | Key Function |
|---------|------|-------------|
| ABI fix (docker cp) | `scripts/benchmark/setup_network.sh` | `fix_abi()` |
| ABI fix (InferenceX) | `InferenceX/.../amd_utils/env.sh` | inline `cp /host_libs/...` |
| ABI fix (orchestrator) | `scripts/run_infx_benchmarks.sh` | `fix_libionic()` |
| IPv4 assignment | `scripts/benchmark/setup_network.sh` | `assign_ips()` |
| IPv4 assignment (InferenceX) | `InferenceX/.../amd_utils/env.sh` | inline loop |
| Subnet matching | `scripts/benchmark/setup_network.sh` | `match_subnets()` |
| Management IP | `scripts/benchmark/env.sh` | `MGMT_IP=$(ip route get ...)` |
| Host libs mount | `InferenceX/.../amd_utils/job.slurm` | `-v ...:/host_libs:ro` |
| DRAM staging | `components/.../rocm_dram_staging_common.py` | `RocmDramStaging` |
| Mooncake chunked MR | `components/.../mooncake_rocm_staging.py` | `_chunked_rdma_write()` |
| Mooncake slab | `components/.../mooncake_rocm_staging.py` | `_patched_register()` |
| RIXL chunked MR | `components/.../nixl_rocm_staging.py` | `_chunked_rixl_write()` |
| RIXL slab | `components/.../nixl_rocm_staging.py` | `_patched_register()` |
| RIXL GID auto-detect | `components/.../nixl_rocm_staging.py` | `_get_ionic_rdma_config()` |
| RIXL UCX device filter | `components/.../nixl_rocm_staging.py` | `_filtered_create_backend()` |
| MoRI SGE cap | `mori-amd/src/io/rdma/backend_impl.cpp` | `maxMsgSge` check |
| MoRI QP error msg | `mori-amd/.../ibverbs/ibverbs.cpp` | `ibv_modify_qp` handler |
| Mooncake SGE + HIP | `patches/mooncake_rocm_rdma.patch` | vendor_id check |
| VRAM preflight | `scripts/benchmark/env.sh` | `amd-smi monitor` check |

---

## Lessons Learned

### 1. Never use Docker bind-mount for libionic

Docker `-v` follows the container's symlink and mounts at the target path,
not at the symlink itself. The old library remains loaded via the symlink.
Always `docker cp` after container creation.

### 2. Always allocate host memory with mmap+mlock

ionic `ibv_reg_mr` rejects `hipHostMalloc`-backed memory (`EINVAL`).
`torch.pin_memory()` uses `hipHostMalloc` internally. Use POSIX
`mmap(-1, size)` + `libc.mlock()` for any buffer that will be registered
as an RDMA MR.

### 3. Chunk all MR operations to 190 MB

ionic enforces ~199 MB per single MR and ~250 MB total per device. The
safe chunk size is 190 MB. Register, transfer, deregister each chunk
sequentially. A threading lock prevents concurrent registrations from
exceeding the total limit.

### 4. ionic device indices are NOT consistent across nodes

`ionic_0` on node A may be a different physical port than `ionic_0` on
node B. They connect to different leaf switches and have different GID
subnets. **MoRI auto-handles this** via `SearchBySubnet` — just pass all
8 devices in `--disaggregation-ib-device` and the responder automatically
picks the same-subnet NIC for each connection. For Mooncake/RIXL, either
use `setup_network.sh --match` to find matching devices, or pass all
devices and let the auto-detect filter work.

### 5. Cross-subnet RDMA failure: how it was found and fixed

**How it manifested:** MoRI `stress_test` (1:1 diagonal GPU pairs) passed
with 0 errors, but EP8+DPA disagg (8×8 full mesh) failed with
`transport retry counter exceeded` on ~87% of connections.

**Why the test gap existed:** `stress_test` maps each GPU process to one
peer GPU at the same index. With identical hardware, `MatchGpuAndNic`
returns the same PCI bus on both sides → same subnet → always works.
EP8+DPA creates 64 connections (each prefill GPU to ALL decode GPUs) —
non-diagonal pairs hit different subnets.

**Root cause:** In `HandleControlPlaneProtocol`, the `RegEndpoint` handler
called `Search(msg.topo.remote)` using the **remote** GPU's topology in
the **local** PCI tree. For non-diagonal pairs (prefill GPU 3 → decode
GPU 0), this selected a NIC on a different subnet than the initiator's.

**Fix:** `SearchBySubnet(remoteGid)` extracts byte[14] from the
initiator's IPv4-mapped GID and scans all local GID table entries to find
a matching subnet. Applied automatically via `mori_patches.py` patch 3.

**Validation:** EP8+DPA simulation (64 QPs, 8 layers/peer) — old partial
fix: 7.8% success; `SearchBySubnet`: 100% success. See Layer 8.

**Lesson:** When a test passes for simple topology (1:1) but fails for
complex topology (N:M), check whether the NIC/device selection path
differs between initiator and responder — the responder often uses
remote topology to select a local resource.

### 6. Management IPs lack RDMA L2 connectivity

Pre-configured IPs (192.168.1.x, 192.168.48.x) are management addresses
on the host's default interface. They may not have RDMA fabric
connectivity even though ICMP ping works (L3 routing vs L2 RoCE). Always
use the IPs assigned by `setup_network.sh` (192.168.{20-27,147,165-172}.x)
for RDMA GIDs.

### 7. UCX needs rc_v only on ionic

UCX's Unreliable Datagram (UD) transport tries to create memory pools with
`ibv_reg_mr(access=0xf)` which includes `IBV_ACCESS_ON_DEMAND`. ionic
does not support on-demand paging, so UD pool creation fails. Set
`UCX_TLS=rc_v,tcp` and `UCX_IB_REG_METHODS=direct`.

### 8. VRAM is not freed when containers stop

Docker containers that loaded a model hold GPU VRAM even after the
inference process exits (until `docker rm`). Always `docker rm -f` before
starting new tests, and check with `amd-smi monitor` that VRAM is clean.
Stale VRAM causes OOM during CUDA graph capture.

### 9. For a new RDMA backend on ionic, implement these in order

1. Fix libionic ABI (Layer 0) -- prerequisite for everything
2. Assign IPv4 and verify subnet matching (Layer 1) -- prerequisite for QP
3. Allocate host buffers with mmap+mlock (Layer 2) -- prerequisite for MR
4. Implement chunked MR (Layer 2) -- prerequisite for large models
5. Add receive slab if the backend needs pre-registered receive buffers (Layer 4)
6. If using UCX: filter devices, set GID index, restrict to RC (Layer 3)

---

## Preflight Check Script

Before running any MoRI disaggregated benchmark, use `preflight_check.sh` to
validate all nodes. This catches the issues documented above (missing IPv4,
stale VRAM, wrong management IP, missing libionic) before servers launch.

**Standalone usage:**

```bash
DOCKER_IMG=amdprimus/dynamo-rocm-sglang:latest \
MODEL_HOST=/mnt/vast/john/huggingface \
bash dynamo/scripts/preflight_check.sh chi2863 chi2870 chi2900
```

**In benchmark scripts:**

```bash
source "$(dirname "$0")/preflight_check.sh"
run_preflight "$NODE_P" "$NODE_D1" "$NODE_D2" || exit 1
```

**What it checks (all ERROR unless noted):**

| Check | Severity | Auto-fix |
|-------|----------|----------|
| SSH reachable | ERROR | No |
| Docker daemon + image | ERROR | Auto-pull with login |
| GPU count >= 8 | ERROR | No |
| GPU VRAM < 8GB | ERROR | Kills all containers + GPU processes |
| Ionic IB devices = 8, PORT_ACTIVE | ERROR | No |
| Ionic IPv4 = 8/8 (192.168.x.x) | ERROR | Runs `setup_ionic_network.sh` |
| libionic.so on host | ERROR | No |
| NFS/vast model accessible | ERROR | No |
| Management IP not 192.168.x.x | ERROR | No |
| Cross-node ping | WARN | No |
| Cross-node ionic GID subnet match | ERROR | No (nodes must be on same switch) |

**Caveat:** `setup_ionic_network.sh` can exit successfully without assigning
all 8 IPv4 addresses (e.g. if the GID-to-subnet map misses an interface).
Always verify 8/8 after running it. The preflight script re-counts and
ERRORs if < 8 after the auto-fix attempt.

The script is sourced by `run_infx_benchmarks.sh` and `run_mori_disagg_aligned.sh`.

---

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `NIXL_IONIC_MR_CHUNK_MB` | 190 | Max chunk size for RIXL MR registration |
| `MOONCAKE_IONIC_MR_CHUNK_MB` | 190 | Max chunk size for Mooncake MR registration |
| `NIXL_RECV_SLAB_MB` | 200 | RIXL decode receive slab size |
| `NIXL_IONIC_MGMT_SUBNETS` | `192.168.1,192.168.48` | Subnets to skip for RDMA GID selection |
| `UCX_TLS` | (set to `rc_v,tcp`) | UCX transport layers (auto-set by patch) |
| `UCX_IB_GID_INDEX` | (auto-detected) | GID index for RDMA-capable IPv4 |
| `UCX_IB_REG_METHODS` | (set to `direct`) | Disable on-demand MR (auto-set by patch) |
| `MORI_RDMA_TC` | auto-detect | RDMA traffic class for QoS |
| `MORI_SHMEM_MODE` | `ISOLATION` | MoRI shared memory isolation |

---

## Microbenchmark: Staging Pipeline Latency

Measured on MI355X (chi2899), ionic_1, mmap+mlock buffers:

### Host Memory Operations

| Operation | 1 MB | 10 MB | 50 MB | 100 MB | 190 MB |
|-----------|------|-------|-------|--------|--------|
| mmap+mlock alloc | 0.18 ms | 1.8 ms | 9.5 ms | 19.4 ms | 35.9 ms |
| Host memcpy (memmove) | 0.11 ms | 1.1 ms | 6.3 ms | 13.3 ms | 26.4 ms |
| memcpy bandwidth | 9.8 GB/s | 9.2 GB/s | 8.3 GB/s | 7.9 GB/s | 7.6 GB/s |

### GPU-Host Transfers (hipMemcpy)

| Operation | 1 MB | 10 MB | 50 MB | 100 MB | 190 MB |
|-----------|------|-------|-------|--------|--------|
| D2H (GPU->Host) | 6.5 ms | 0.21 ms | 1.0 ms | 1.9 ms | 3.6 ms |
| D2H bandwidth | 0.2 GB/s | 49.0 GB/s | 52.2 GB/s | 54.6 GB/s | 55.4 GB/s |
| H2D (Host->GPU) | 0.05 ms | 0.19 ms | 0.93 ms | 1.87 ms | 3.53 ms |
| H2D bandwidth | 19.1 GB/s | 54.1 GB/s | 56.2 GB/s | 56.2 GB/s | 56.5 GB/s |

Note: 1 MB D2H is slow (6.5 ms) due to HIP initialization overhead on
first call. Subsequent calls achieve full bandwidth.

### End-to-End Pipeline (190 MB KV chunk)

| Stage | Before Optimization | After Optimization |
|-------|--------------------|--------------------|
| D2H copy (GPU->DRAM) | 3.6 ms | 3.6 ms |
| MR register | ~1 ms | ~1 ms |
| RDMA write | ~5 ms | ~5 ms |
| MR deregister | ~0.5 ms | ~0.5 ms |
| slab->staging memmove | 26.4 ms | **eliminated** |
| staging->GPU hipMemcpy | 3.5 ms | — |
| slab->GPU hipMemcpy (direct) | — | 3.5 ms |
| **Total** | **~40 ms** | **~14 ms** |

The slab-to-GPU direct copy optimization provides **2.9x speedup** on
the receive path.

---

## Three-Backend Performance Comparison

### DeepSeek-R1 FP8, 1P1D, ISL/OSL=1024/1024

| Backend | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 | Status |
|---------|-----|-----|-----|-----|------|------|------|--------|
| **MoRI** (sglang_router) | 133 | 245 | 433 | 760 | 1,229 | 1,829 | 3,074 | Production |
| **Mooncake** (Dynamo, slab RDMA) | 135 | 246 | 436 | 776 | 1,171 | 1,850 | 3,088 | Production |
| **RIXL/nixl** (chunked MR) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Working (3/3 pass, needs perf test) |

Throughput in output tokens/sec. MoRI and Mooncake are within 2% of each
other. RIXL disagg serving is now functional (3/3 requests pass with
Qwen2.5-0.5B on chi2811↔chi2812). Performance benchmarking pending.

### RIXL Status Detail

| Component | Status |
|-----------|--------|
| DRAM staging (mmap+mlock) | Working |
| Chunked MR (190 MB) | Working (unit tests 20/20) |
| Receive slab (200 MB) | Working (decode registers OK) |
| UCX device_list filtering | Working (subnet-aware single-device selection) |
| UCX GID index auto-detect | Working (skips mgmt IPs) |
| UCX connection (loadRemoteMD) | Working (vendor-aware UCX 1.12) |
| Subnet-aware device selection | Working (`_get_ionic_device_subnet_map` in nixl_rocm_staging.py) |
| **Disagg serving (end-to-end)** | **Working** (3/3 requests pass, Qwen2.5-0.5B, chi2811↔chi2812) |

**Fixes applied (all required for RIXL on ionic):**
1. **UCT atomic flag** — vendor-aware UCX 1.12 source build strips
   `IBV_ACCESS_REMOTE_ATOMIC` for ionic only (RCCL unaffected)
2. **Subnet matching** — `nixl_rocm_staging.py` selects single device per
   GPU by sorted subnet, ensuring both nodes pick the same-subnet NIC
3. **Bootstrap IP** — `sglang_router --prefill` must use real IP (not
   `127.0.0.1`) so decode can reach prefill's bootstrap server at port 8998

### Backend Selection Guide for ionic

| Scenario | Recommended Backend | Why |
|----------|-------------------|-----|
| Production disagg (EP/DP) | **MoRI** | Native C++, fastest, cross-subnet fix, no workarounds needed |
| Mooncake compatibility | **Mooncake** | DRAM staging + chunked MR, auto subnet detect |
| RIXL/nixl disagg | **RIXL** | Vendor-aware UCX deployed; RCCL-safe, EP/DP compatible |
