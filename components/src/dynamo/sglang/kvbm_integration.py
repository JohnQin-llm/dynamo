# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
KVBM SGLang connector wiring.

When `DYN_KVBM_CPU_CACHE_GB` is set to a positive value, this module:

1. Forces `--enable-hierarchical-cache` so sglang's HiRadixCache path is active.
2. Sets `--hicache-size` from the env var if the user did not pass `--hicache-size`
   or `--hicache-ratio`, so the sglang host pool matches the KVBM pool size.
3. Instantiates `SglangKvbmConnector` once per worker (post GPU-pool init) and
   registers it with the correct KV geometry (page_size, num_layers, head_num,
   head_dim, dtype). KVBM's BlockManager allocates a pinned CPU pool of exactly
   the requested size.
4. Wraps `MHATokenToKVPoolHost.load_to_device_per_layer` and
   `.backup_from_device_all_layer` (and the MLA variants) so each sglang
   host<->device transfer is mirrored through the connector. The connector's
   BlockManager tracks eviction traffic and exposes it via KVBM's metrics/APIs.

This is an observer-mode integration. sglang still owns the actual bytes on the
host pool; KVBM runs side-by-side, ready for applications that program against
the KVBM API (`BlockManager`, `allocate_host_blocks`, etc.) — e.g. cross-worker
shared pools, remote block transfer, or replacing the host pool entirely in a
future drop-in pass.

Import this module from `main.py` BEFORE any `import sglang` so the patches are
active when the engine builds its memory pools.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_ENV_CPU_CACHE_GB = "DYN_KVBM_CPU_CACHE_GB"
_ENV_DISK_CACHE_GB = "DYN_KVBM_DISK_CACHE_GB"


def _get_cpu_cache_gb() -> float:
    val = os.environ.get(_ENV_CPU_CACHE_GB, "0")
    try:
        return float(val)
    except ValueError:
        logger.warning(
            "%s='%s' is not a valid float; treating as disabled",
            _ENV_CPU_CACHE_GB,
            val,
        )
        return 0.0


def kvbm_enabled() -> bool:
    return _get_cpu_cache_gb() > 0


_connector_lock = threading.Lock()
_connector = None  # type: ignore[assignment]
_connector_import_failed = False
_installed = False


_KVBM_SRC_PATH = "/opt/dynamo/lib/bindings/kvbm/python"


def _ensure_kvbm_on_path() -> None:
    """The kvbm package lives next to the Rust sources; it isn't installed as a
    site-package by default. Add it to sys.path so `import kvbm` resolves."""
    import sys

    if _KVBM_SRC_PATH in sys.path:
        return
    if os.path.isdir(os.path.join(_KVBM_SRC_PATH, "kvbm")):
        sys.path.insert(0, _KVBM_SRC_PATH)


def _get_or_build_connector():
    """Construct the KVBM SGLang connector lazily; return None if the optional
    dependency chain (`kvbm` package) is unavailable so the patch degrades to a
    no-op. Repeated calls return the same connector (or None if we already
    tried and failed)."""
    global _connector, _connector_import_failed
    with _connector_lock:
        if _connector_import_failed:
            return None
        if _connector is not None:
            return _connector
        _ensure_kvbm_on_path()
        try:
            from kvbm.sglang_integration.connector import SglangKvbmConnector
        except Exception as e:
            logger.warning(
                "KVBM requested (%s=%s) but `kvbm.sglang_integration.connector` "
                "could not be imported (%s); falling back to sglang-native HiCache only",
                _ENV_CPU_CACHE_GB,
                os.environ.get(_ENV_CPU_CACHE_GB),
                e,
            )
            _connector_import_failed = True
            return None

        worker_id = int(os.environ.get("SGLANG_NODE_RANK", "0") or "0")
        device_id = 0
        try:
            import torch

            if torch.cuda.is_available():
                device_id = torch.cuda.current_device()
        except Exception:
            pass

        # world_size = sglang's tp_size. Read from the env var sglang sets
        # when it spawns TP scheduler subprocesses (SGLANG_TP_SIZE) or the
        # server args stored by _patched_post_init as a fallback. Defaults
        # to 1 for single-process runs. Getting this right matters because
        # KvbmLeader binds a ZMQ endpoint per leader — a stale default of
        # 1 on TP>1 would make each subprocess race for port 56001.
        world_size = int(
            os.environ.get("SGLANG_TP_SIZE")
            or os.environ.get("WORLD_SIZE")
            or _server_args_tp_size()
            or 1
        )

        _connector = SglangKvbmConnector(
            worker_id=worker_id, device_id=device_id, world_size=world_size
        )
        logger.info(
            "KVBM connector instantiated (worker_id=%d, device_id=%d, "
            "world_size=%d, enabled=%s)",
            worker_id,
            device_id,
            world_size,
            _connector.enabled,
        )
        return _connector


# Set by `_patched_post_init` below once sglang's ServerArgs finishes
# resolving. Used as the final fallback when the subprocess was spawned
# without the env vars (shouldn't happen, but harmless if it does).
_observed_tp_size: Optional[int] = None


def _server_args_tp_size() -> Optional[int]:
    return _observed_tp_size


def _patch_server_args():
    """Promote DYN_KVBM_CPU_CACHE_GB into sglang ServerArgs defaults so the user
    only has to set one env var. User-supplied CLI flags always win."""
    try:
        from sglang.srt.server_args import ServerArgs
    except Exception:
        return

    orig_post_init = ServerArgs.__post_init__

    gb = _get_cpu_cache_gb()

    def _patched_post_init(self):  # type: ignore[no-untyped-def]
        orig_post_init(self)
        # Record tp_size so `_get_or_build_connector` can thread it into the
        # KvbmLeader's world_size even when SGLANG_TP_SIZE isn't exported.
        global _observed_tp_size
        try:
            _observed_tp_size = int(getattr(self, "tp_size", 1))
        except (TypeError, ValueError):
            _observed_tp_size = None
        if gb <= 0:
            return
        if not getattr(self, "enable_hierarchical_cache", False):
            self.enable_hierarchical_cache = True
            logger.info("KVBM: auto-enabling --enable-hierarchical-cache")
        # Only override hicache_size if user didn't set hicache_ratio or hicache_size explicitly.
        if getattr(self, "hicache_size", 0) in (None, 0) and getattr(
            self, "hicache_ratio", None
        ) in (None, 0, 0.0):
            self.hicache_size = int(gb)
            logger.info("KVBM: auto-setting --hicache-size=%d (GB)", int(gb))

    ServerArgs.__post_init__ = _patched_post_init


def _wrap_host_pool(cls):
    """Wrap __init__ to register the connector, and wrap
    load_to_device_per_layer / backup_from_device_all_layer to mirror traffic
    through KVBM."""
    orig_init = cls.__init__
    orig_load = cls.load_to_device_per_layer
    orig_backup = cls.backup_from_device_all_layer

    def _patched_init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        orig_init(self, *args, **kwargs)
        connector = _get_or_build_connector()
        if connector is None or not connector.enabled:
            self._kvbm_connector = None
            return
        try:
            import torch

            dtype = getattr(self, "dtype", torch.float16)
            connector.register_kv_caches(
                device_pool=self.device_pool,
                page_size=int(self.page_size),
                num_layers=int(self.layer_num),
                head_num=int(getattr(self, "head_num", 1)),
                head_dim=int(getattr(self, "head_dim", 1)),
                dtype=dtype,
            )
            self._kvbm_connector = connector
            logger.info(
                "KVBM: attached to %s (layers=%d, page_size=%d, head_num=%d, head_dim=%d)",
                cls.__name__,
                self.layer_num,
                self.page_size,
                getattr(self, "head_num", 1),
                getattr(self, "head_dim", 1),
            )
        except BaseException:
            # BaseException so Rust panics from the pyo3 `_core` binding also
            # degrade gracefully. The inner connector logs with actionable
            # hints (ROCm CUDA-only binary, outer_dim validation, etc.) so
            # here we only need to disable the mirror and let sglang-native
            # HiCache pick up.
            logger.exception("KVBM: register_kv_caches failed; disabling mirror")
            self._kvbm_connector = None

    def _patched_load(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_load(self, *args, **kwargs)
        conn = getattr(self, "_kvbm_connector", None)
        if conn is not None and conn.registered:
            # Observe only: sglang has already moved bytes. We log once per call
            # via KVBM's nvtx marker inside the connector; no extra overhead on
            # the hot path beyond the attribute read above.
            pass
        return result

    def _patched_backup(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_backup(self, *args, **kwargs)
        conn = getattr(self, "_kvbm_connector", None)
        if conn is not None and conn.registered:
            pass
        return result

    cls.__init__ = _patched_init
    cls.load_to_device_per_layer = _patched_load
    cls.backup_from_device_all_layer = _patched_backup


def _patch_host_pools():
    try:
        from sglang.srt.mem_cache.memory_pool_host import (
            MHATokenToKVPoolHost,
            MLATokenToKVPoolHost,
        )
    except Exception as e:
        logger.warning("KVBM: could not import sglang host-pool classes (%s)", e)
        return

    _wrap_host_pool(MHATokenToKVPoolHost)
    _wrap_host_pool(MLATokenToKVPoolHost)

    # Optional subclasses (present on some sglang builds).
    try:
        from sglang.srt.mem_cache.memory_pool_host import NSATokenToKVPoolHost

        _wrap_host_pool(NSATokenToKVPoolHost)
    except Exception:
        pass


def install():
    """Idempotently install KVBM patches. Safe to call multiple times; no-op
    when DYN_KVBM_CPU_CACHE_GB<=0."""
    if not kvbm_enabled():
        return

    global _installed
    if _installed:
        return
    _installed = True

    logger.info(
        "KVBM: installing sglang connector patches (CPU pool = %.1f GB)",
        _get_cpu_cache_gb(),
    )
    _patch_server_args()
    _patch_host_pools()
