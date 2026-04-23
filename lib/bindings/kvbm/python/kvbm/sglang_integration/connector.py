# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
KVBM connector for SGLang.

Integrates Dynamo's KV Block Manager (KVBM) with SGLang's HiRadixCache
to provide GPU→CPU KV cache offloading. KVBM manages a CPU DRAM pool that
stores evicted KV blocks, allowing them to be reloaded on cache hits in
subsequent turns without recomputation.

The connector replaces SGLang's default HostKVCache with a KVBM-managed
host pool, reusing the existing HiRadixCache write-through / write-back
eviction machinery.

Environment variables:
    DYN_KVBM_CPU_CACHE_GB : float
        Size of the CPU DRAM pool in GB (default: 0, meaning disabled).
"""

from __future__ import annotations

import inspect
import logging
import os
import threading
from typing import TYPE_CHECKING, Optional

import torch

from kvbm import BlockManager, KvbmLeader, KvbmWorker

try:
    from kvbm._core import PyLayoutType  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover — older kvbm builds don't export this
    PyLayoutType = None  # type: ignore[assignment]
from kvbm.utils import is_dyn_runtime_enabled, nvtx_annotate

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import KVCache

logger = logging.getLogger(__name__)

DistributedRuntime = None
if is_dyn_runtime_enabled():
    from dynamo.runtime import DistributedRuntime

_ENV_CPU_CACHE_GB = "DYN_KVBM_CPU_CACHE_GB"


def _block_manager_accepts_kwargs() -> bool:
    """Return True if the Rust `BlockManager` still accepts the v1 kwarg
    surface (`num_layer`, `page_size`, `inner_dim`, ...). v2 builds only
    accept positional `worker_id` and require an out-of-band `KvbmLeader` /
    `KvbmWorker` pair for any actual pool work."""
    try:
        BlockManager(worker_id=0, num_layer=1)  # type: ignore[call-arg]
    except TypeError:
        return False
    except Exception:
        # Any other error (panic, runtime init failure) also means the v1
        # signature no longer works end-to-end.
        return False
    return True


# Module-scope singletons so the leader/worker handles outlive this connector
# instance (KVBM drops them when they go out of scope).
_leader_lock = threading.Lock()
_leader: Optional["KvbmLeader"] = None
_worker_handles: list = []


def _get_cpu_cache_gb() -> float:
    val = os.environ.get(_ENV_CPU_CACHE_GB, "0")
    try:
        gb = float(val)
    except ValueError:
        logger.warning(
            "%s='%s' is not a valid float, defaulting to 0", _ENV_CPU_CACHE_GB, val
        )
        gb = 0.0
    return gb


class SglangKvbmConnector:
    """
    Bridge between KVBM's BlockManager and SGLang's hierarchical cache.

    This connector allocates a pinned CPU memory pool via KVBM's BlockManager
    and exposes the ``backup_from_device`` / ``load_to_device`` primitives that
    SGLang's HiRadixCache cache controller calls during eviction and reload.

    Lifecycle:
        1. Instantiated once per SGLang worker process.
        2. ``register_kv_caches`` is called after the GPU KV pool is created,
           which initialises the KVBM BlockManager with the correct geometry.
        3. The connector is then used by the cache controller for all
           GPU↔CPU transfers.

    Thread-safety: all mutable state is protected by ``self._lock``.
    """

    def __init__(
        self,
        worker_id: int = 0,
        device_id: int = 0,
        world_size: int = 1,
    ):
        self._worker_id = worker_id
        self._device_id = device_id
        self._world_size = world_size
        self._block_manager: Optional[BlockManager] = None
        # v2 handles: kept at module scope so they outlive worker subprocess
        # churn; see _leader / _worker_handles above.
        self._kvbm_worker: Optional[KvbmWorker] = None
        self._registered = False
        self._lock = threading.Lock()
        self._v1_block_manager_available = _block_manager_accepts_kwargs()

        drt: Optional[object] = None
        if is_dyn_runtime_enabled():
            try:
                drt = DistributedRuntime.detached()
            except Exception:
                # When instantiated inside an sglang scheduler subprocess the
                # distributed runtime is not attachable (no event loop); that's
                # fine, the worker just operates without a runtime handle.
                drt = None
        self._drt = drt

        self._cpu_cache_gb = _get_cpu_cache_gb()
        if self._cpu_cache_gb > 0:
            logger.info(
                "KVBM SGLang connector: CPU cache pool = %.1f GB (worker %d, device %d)",
                self._cpu_cache_gb,
                worker_id,
                device_id,
            )
        else:
            logger.info(
                "KVBM SGLang connector: CPU cache disabled (%s not set or 0)",
                _ENV_CPU_CACHE_GB,
            )

    @property
    def enabled(self) -> bool:
        return self._cpu_cache_gb > 0

    @property
    def registered(self) -> bool:
        return self._registered

    @nvtx_annotate(category="sglang")
    def register_kv_caches(
        self,
        device_pool: "KVCache",
        page_size: int,
        num_layers: int,
        head_num: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> None:
        """
        Register the GPU KV cache geometry with KVBM and allocate the CPU pool.

        Must be called exactly once, after the SGLang device pool is initialised.

        Args:
            device_pool: SGLang's GPU-side KVCache instance.
            page_size:   Number of tokens per KV page.
            num_layers:  Number of transformer layers.
            head_num:    Number of KV attention heads per layer.
            head_dim:    Dimension of each attention head.
            dtype:       Element dtype of the KV cache (e.g. ``torch.float16``).
        """
        if not self.enabled:
            logger.warning("register_kv_caches called but KVBM CPU cache is disabled")
            return

        with self._lock:
            if self._registered:
                raise RuntimeError("KVBM SGLang connector: already registered")

            inner_dim = 2 * head_num * head_dim  # K + V per token per layer

            bytes_per_block = page_size * inner_dim * dtype.itemsize * num_layers
            host_num_blocks = int(self._cpu_cache_gb * 1e9 / bytes_per_block)

            if host_num_blocks <= 0:
                logger.error(
                    "KVBM: computed 0 host blocks for %.1f GB "
                    "(block size = %d bytes). Disabling CPU offload.",
                    self._cpu_cache_gb,
                    bytes_per_block,
                )
                return

            dtype_str = {
                torch.float16: "fp16",
                torch.bfloat16: "bf16",
                torch.float32: "fp32",
                torch.float8_e4m3fn: "fp8_e4m3",
            }.get(dtype, "fp16")

            if not self._v1_block_manager_available:
                # v2 path: allocate the CPU pool through KvbmLeader + KvbmWorker.
                # The leader is a module-level singleton because the Rust binding
                # drops its ZMQ server when the handle goes out of scope; keeping
                # the leader per-connector would tear it down between host-pool
                # recreations on reload.
                global _leader
                if _leader is None:
                    with _leader_lock:
                        if _leader is None:
                            _leader = KvbmLeader(self._world_size, drt=self._drt)
                            logger.info(
                                "KVBM v2: leader initialised (world_size=%d, drt=%s)",
                                self._world_size,
                                "set" if self._drt is not None else "none",
                            )

                k_buffer = getattr(device_pool, "k_buffer", None)
                v_buffer = getattr(device_pool, "v_buffer", None)
                if k_buffer is None or v_buffer is None:
                    logger.warning(
                        "KVBM v2: device_pool has no k_buffer/v_buffer — "
                        "cannot derive KvbmWorker tensors; leaving worker unregistered"
                    )
                    self._registered = True
                    return
                tensors = list(k_buffer) + list(v_buffer)

                # num_device_blocks = number of KV pages on the GPU.
                # sglang's device pool typically exposes `page_num` or `size // page_size`.
                num_device_blocks = int(
                    getattr(device_pool, "page_num", None)
                    or (getattr(device_pool, "size", 0) // page_size)
                )
                if num_device_blocks <= 0:
                    logger.warning(
                        "KVBM v2: could not derive num_device_blocks from device_pool; "
                        "skipping KvbmWorker registration"
                    )
                    self._registered = True
                    return

                # Plumb outer_dim / inner_dim explicitly instead of letting
                # the Rust side infer from tensor shapes. Two concerns:
                #
                # 1. Shape inference (default FullyContiguous) computes
                #    `inner_dim = 0` for sglang's rank-3 per-layer tensors
                #    `[n_tokens, head_num, head_dim]` because the formula
                #    `shape[3..].product() / page_size` sees an empty slice.
                #
                # 2. sglang stores K and V in separate top-level tensors
                #    (`kv_buffer[0]` vs `[1]`), and we flatten them as
                #    `list(k_buffer) + list(v_buffer)` — giving
                #    `2 * layer_num` per-layer tensors, each containing
                #    ONLY K or ONLY V. That means each tensor's storage is
                #    sized for outer_dim = 1, NOT outer_dim = 2. Telling
                #    KvbmWorker outer_dim = 2 with these tensors fails with
                #    `Storage size X is less than required size 2X`.
                #
                # Therefore always use outer_dim = 1 and
                # inner_dim = head_num * head_dim (or head_dim on MLA,
                # where head_num is already 1). The K/V split is implicit
                # in the tensor count (2 * layer_num tensors).
                kvbm_outer_dim = 1
                kvbm_inner_dim = max(int(head_num), 1) * int(head_dim)

                # sglang hands us one GPU tensor per layer (via
                # `list(k_buffer) + list(v_buffer)`), so use `LayerSeparate`
                # layout. FullyContiguous requires a single fused tensor
                # which sglang's HiCache-compatible pools don't produce.
                kvbm_layout = (
                    PyLayoutType.LayerSeparate if PyLayoutType is not None else None
                )

                try:
                    kvbm_worker_kwargs = dict(
                        num_device_blocks=num_device_blocks,
                        page_size=page_size,
                        tensors=tensors,
                        device_id=self._device_id,
                        dtype_width_bytes=dtype.itemsize,
                        drt=self._drt,
                        outer_dim=kvbm_outer_dim,
                        inner_dim=kvbm_inner_dim,
                    )
                    if kvbm_layout is not None:
                        kvbm_worker_kwargs["device_layout_type"] = kvbm_layout
                        kvbm_worker_kwargs["host_layout_type"] = kvbm_layout
                        kvbm_worker_kwargs["disk_layout_type"] = kvbm_layout
                    self._kvbm_worker = KvbmWorker(**kvbm_worker_kwargs)
                    _worker_handles.append(self._kvbm_worker)
                    self._registered = True
                    logger.info(
                        "KVBM v2 connector: registered worker %d with device_pool "
                        "(num_device_blocks=%d, page_size=%d, tensors=%d, dtype=%s, "
                        "outer_dim=%d, inner_dim=%d, cpu_pool=%.1f GB)",
                        self._worker_id,
                        num_device_blocks,
                        page_size,
                        len(tensors),
                        dtype_str,
                        kvbm_outer_dim,
                        kvbm_inner_dim,
                        self._cpu_cache_gb,
                    )
                    return
                except BaseException as e:
                    # Catch BaseException so Rust `pyo3_runtime.PanicException`
                    # (which in older pyo3 does not inherit from Exception in
                    # pyo3 < 0.22) also degrades gracefully rather than
                    # killing the scheduler subprocess.
                    #
                    # Common failure modes observed in-tree:
                    # - `PanicException: Unable to dynamically load "cuda"` →
                    #   kvbm built as CUDA-only; rebuild with
                    #   `maturin develop --no-default-features --features rocm`
                    #   (see docs/design-docs/kvbm-rocm-build.md).
                    # - `Validation failed: outer_dim: range [{min:1,max:2}]` →
                    #   tensor shape infers outer_dim > 2 (e.g. Qwen3 MHA
                    #   heads); KvbmWorker expects K/V split (2) or MLA
                    #   fused (1). Pass explicit outer/inner dims from
                    #   caller, or rely on sglang-native HiCache instead.
                    logger.warning(
                        "KVBM v2: KvbmWorker construction failed (%s: %s); "
                        "falling through to sglang native HiCache.",
                        type(e).__name__,
                        str(e).splitlines()[0] if str(e) else "",
                    )
                    self._kvbm_worker = None
                    self._registered = True
                    return

            # v1 path (legacy single-process BlockManager).
            self._block_manager = BlockManager(
                worker_id=self._worker_id,
                num_layer=num_layers,
                page_size=page_size,
                inner_dim=inner_dim,
                dtype=dtype_str,
                host_num_blocks=host_num_blocks,
                device_num_blocks=None,
                device_id=self._device_id,
            )
            self._registered = True

            logger.info(
                "KVBM SGLang connector: registered %d host blocks "
                "(%.1f GB, page_size=%d, layers=%d, inner_dim=%d, dtype=%s)",
                host_num_blocks,
                self._cpu_cache_gb,
                page_size,
                num_layers,
                inner_dim,
                dtype_str,
            )

    @nvtx_annotate(category="sglang")
    def allocate_host_blocks(self, count: int):
        """
        Allocate ``count`` blocks in the KVBM CPU pool.

        Returns:
            A ``BlockList`` from KVBM, or ``None`` if allocation fails.
        """
        if not self._registered or self._block_manager is None:
            return None
        with self._lock:
            try:
                return self._block_manager.allocate_host_blocks_blocking(count)
            except Exception:
                logger.exception("KVBM: host block allocation failed (count=%d)", count)
                return None

    @nvtx_annotate(category="sglang")
    def backup_from_device(
        self,
        device_k_buffers: list[torch.Tensor],
        device_v_buffers: list[torch.Tensor],
        device_indices: torch.Tensor,
        host_blocks,
        num_layers: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """
        Copy KV data from GPU paged buffers into KVBM host blocks.

        This is the GPU→CPU path invoked during HiRadixCache eviction.

        Args:
            device_k_buffers: Per-layer K tensors on GPU (list of length num_layers).
            device_v_buffers: Per-layer V tensors on GPU (list of length num_layers).
            device_indices:   Token indices into the GPU pool to copy.
            host_blocks:      KVBM BlockList previously allocated via ``allocate_host_blocks``.
            num_layers:       Number of layers to transfer.
            stream:           CUDA stream for the copy (default: current stream).
        """
        if host_blocks is None:
            return

        use_stream = stream or torch.cuda.current_stream(self._device_id)

        with torch.cuda.stream(use_stream):
            for layer_idx in range(num_layers):
                host_block = host_blocks[layer_idx] if layer_idx < len(host_blocks) else None
                if host_block is None:
                    continue
                host_tensor = torch.from_dlpack(host_block)

                k_src = device_k_buffers[layer_idx]
                v_src = device_v_buffers[layer_idx]

                src_data = torch.cat(
                    [
                        k_src[device_indices].contiguous(),
                        v_src[device_indices].contiguous(),
                    ],
                    dim=-1,
                )
                host_tensor.copy_(src_data.view(host_tensor.shape), non_blocking=True)

    @nvtx_annotate(category="sglang")
    def load_to_device(
        self,
        device_k_buffers: list[torch.Tensor],
        device_v_buffers: list[torch.Tensor],
        device_indices: torch.Tensor,
        host_blocks,
        num_layers: int,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """
        Copy KV data from KVBM host blocks back into GPU paged buffers.

        This is the CPU→GPU path invoked during HiRadixCache cache-hit reload.

        Args:
            device_k_buffers: Per-layer K tensors on GPU (list of length num_layers).
            device_v_buffers: Per-layer V tensors on GPU (list of length num_layers).
            device_indices:   Token indices into the GPU pool to write.
            host_blocks:      KVBM BlockList containing the cached KV data.
            num_layers:       Number of layers to transfer.
            stream:           CUDA stream for the copy (default: current stream).
        """
        if host_blocks is None:
            return

        use_stream = stream or torch.cuda.current_stream(self._device_id)
        head_dim_k = device_k_buffers[0].shape[-1] if len(device_k_buffers) > 0 else 0

        with torch.cuda.stream(use_stream):
            for layer_idx in range(num_layers):
                host_block = host_blocks[layer_idx] if layer_idx < len(host_blocks) else None
                if host_block is None:
                    continue
                host_tensor = torch.from_dlpack(host_block)

                flat = host_tensor.flatten()
                midpoint = flat.numel() // 2
                k_data = flat[:midpoint].view_as(device_k_buffers[layer_idx][device_indices])
                v_data = flat[midpoint:].view_as(device_v_buffers[layer_idx][device_indices])

                device_k_buffers[layer_idx][device_indices] = k_data
                device_v_buffers[layer_idx][device_indices] = v_data

    def shutdown(self) -> None:
        """Release all KVBM resources."""
        with self._lock:
            self._block_manager = None
            self._registered = False
            logger.info("KVBM SGLang connector: shut down")
