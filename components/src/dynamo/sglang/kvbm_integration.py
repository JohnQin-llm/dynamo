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
_ENV_HICACHE_WRITE_POLICY = "DYN_KVBM_HICACHE_WRITE_POLICY"


def _positional_or_kw(name: str, args: tuple, kwargs: dict, pos: int):
    """Fetch a sglang HiCache arg from either kwargs or positional slot."""
    if name in kwargs:
        return kwargs[name]
    if pos < len(args):
        return args[pos]
    return None


def _token_count(args: tuple, kwargs: dict) -> int:
    """sglang passes `device_indices` as positional arg 2 (after
    `device_pool`, `host_indices`) for both load/backup. Its length is the
    number of KV tokens being transferred. Guard against unexpected shapes
    so the observer never crashes the hot path."""
    idx = _positional_or_kw("device_indices", args, kwargs, pos=2)
    if idx is None:
        return 0
    try:
        return int(idx.numel() if hasattr(idx, "numel") else len(idx))
    except Exception:
        return 0


# Module-level cache for the `_core` pyfunctions so we resolve them once
# per process. Set to `False` sentinel (not `None`) on import failure so
# subsequent calls skip cleanly without re-importing.
_record_funcs = None  # type: ignore[assignment]


def _load_record_funcs():
    """Locate `kvbm_record_*` pyfunctions on `dynamo._core` the first time
    we need them. Degrades to no-ops if the Rust binding is missing (older
    kvbm wheel) so upgrading is non-breaking."""
    global _record_funcs
    if _record_funcs is not None:
        return _record_funcs
    _ensure_kvbm_on_path()
    try:
        from kvbm import _core  # type: ignore

        _record_funcs = {
            "offload_d2h": getattr(_core, "kvbm_record_offload_d2h", None),
            "onboard_h2d": getattr(_core, "kvbm_record_onboard_h2d", None),
            "onboard_d2d": getattr(_core, "kvbm_record_onboard_d2d", None),
            "host_hit_rate": getattr(_core, "kvbm_record_host_hit_rate", None),
            "disk_hit_rate": getattr(_core, "kvbm_record_disk_hit_rate", None),
        }
    except Exception:
        _record_funcs = {}
    return _record_funcs


def _record_offload_d2h(n: int) -> None:
    fn = _load_record_funcs().get("offload_d2h")
    if fn is not None:
        try:
            fn(int(n))
        except Exception:
            pass


def _record_onboard_h2d(n: int) -> None:
    fn = _load_record_funcs().get("onboard_h2d")
    if fn is not None:
        try:
            fn(int(n))
        except Exception:
            pass

# Minimum CPU buffer auto-provisioned when the user configures disk-only
# KVBM under write_through. Without a CPU buffer the NIXL POSIX backend
# gets the prefill block synchronously on every eviction; at c=32 the
# disk write queue saturates and TTFT P99 explodes (135 s observed in
# the 2026-04-23 eval, ssd-200 multi-turn workload).
_DISK_ONLY_CPU_BUFFER_GB = 8.0


def _get_disk_cache_gb() -> float:
    val = os.environ.get(_ENV_DISK_CACHE_GB, "0")
    try:
        return float(val)
    except ValueError:
        return 0.0


def _get_hicache_write_policy_override() -> Optional[str]:
    """Opt-in workload-level gate. Set `DYN_KVBM_HICACHE_WRITE_POLICY=write_back`
    (or `write_through`) to override sglang's default per deployment.

    The motivation is the long-in-short-out regression observed in the
    2026-04-23 evaluation: under sglang's default `write_through`, every
    prefill block is mirrored into the host pool even when the workload
    has no prefix reuse, causing a 58% throughput regression at c=128.
    `write_back` delays the mirror until the second hit per block, which
    skips unique random inputs entirely.

    Returns None if the env var is unset or not a recognised value (lets
    sglang keep the user's CLI-provided policy intact).
    """
    val = os.environ.get(_ENV_HICACHE_WRITE_POLICY, "").strip().lower()
    if val in ("write_through", "write_back"):
        return val
    if val:
        logger.warning(
            "%s='%s' is not a recognised write policy; ignoring",
            _ENV_HICACHE_WRITE_POLICY,
            val,
        )
    return None


def _get_cpu_cache_gb() -> float:
    val = os.environ.get(_ENV_CPU_CACHE_GB, "0")
    try:
        cpu_gb = float(val)
    except ValueError:
        logger.warning(
            "%s='%s' is not a valid float; treating as disabled",
            _ENV_CPU_CACHE_GB,
            val,
        )
        return 0.0
    # Disk-only + write_through is a known stall trigger (no host buffer to
    # absorb the synchronous eviction writes the NIXL POSIX backend issues
    # on every prefill block). Auto-provision a small CPU buffer and warn
    # so the user can decide whether to keep it or raise it.
    disk_gb = _get_disk_cache_gb()
    if cpu_gb <= 0 and disk_gb > 0:
        policy = (
            _get_hicache_write_policy_override()
            or os.environ.get("DYN_KVBM_DEFAULT_WRITE_POLICY", "write_through")
        )
        if policy == "write_through":
            logger.warning(
                "KVBM: disk-only config (%s=0, %s=%s) with write_through will "
                "synchronously block prefill on every eviction. "
                "Auto-provisioning %.1f GB of CPU cache buffer; set %s>0 to "
                "customise or %s=write_back to defer the disk write.",
                _ENV_CPU_CACHE_GB,
                _ENV_DISK_CACHE_GB,
                disk_gb,
                _DISK_ONLY_CPU_BUFFER_GB,
                _ENV_CPU_CACHE_GB,
                _ENV_HICACHE_WRITE_POLICY,
            )
            os.environ[_ENV_CPU_CACHE_GB] = str(_DISK_ONLY_CPU_BUFFER_GB)
            return _DISK_ONLY_CPU_BUFFER_GB
    return cpu_gb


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
        policy_override = _get_hicache_write_policy_override()
        if policy_override is not None:
            current = getattr(self, "hicache_write_policy", None)
            if current != policy_override:
                self.hicache_write_policy = policy_override
                logger.info(
                    "KVBM: forcing --hicache-write-policy=%s (was %r) via %s",
                    policy_override,
                    current,
                    _ENV_HICACHE_WRITE_POLICY,
                )
        # Pin sglang's host-tier to DYN_KVBM_CPU_CACHE_GB whenever that value
        # is large enough to clear sglang's `host_size > device_size`
        # assertion. Otherwise sglang's default `hicache_ratio=2.0` keeps
        # the host pool sized at 2 × GPU_KV / rank, which on big models
        # (DSV3 TP=8 at mf=0.85 → ~2 TB) blocks allocation for minutes but
        # at least satisfies the invariant. We only override when we can
        # safely guarantee the assertion holds.
        if getattr(self, "hicache_size", 0) in (None, 0):
            tp = max(int(getattr(self, "tp_size", 1) or 1), 1)
            mf = float(getattr(self, "mem_fraction_static", 0.0) or 0.0)
            # Rough: each MI300-class GPU has ~192 GB usable; device KV
            # per rank ≈ mem_fraction_static × 192 (sglang already
            # partitions by TP inside the scheduler when computing the
            # per-rank device pool).
            approx_device_gb = mf * 192 if mf > 0 else 0.0
            if mf > 0 and gb > approx_device_gb:
                self.hicache_size = int(gb)
                # Forcing ratio=0 stops sglang from recomputing
                # size = ratio × GPU_KV.
                self.hicache_ratio = 0
                logger.info(
                    "KVBM: setting --hicache-size=%d (GB), --hicache-ratio=0 "
                    "(device KV ~%.0f GB/rank at mem_fraction_static=%.2f, TP=%d)",
                    int(gb),
                    approx_device_gb,
                    mf,
                    tp,
                )
            else:
                logger.warning(
                    "KVBM: not pinning --hicache-size=%d GB because it is "
                    "smaller than the estimated device KV "
                    "(~%.0f GB/rank at mem_fraction_static=%.2f, TP=%d). "
                    "sglang will keep its default ratio=%s, which allocates "
                    "%.0f GB per rank. To force the KVBM size instead, lower "
                    "--mem-fraction-static or raise DYN_KVBM_CPU_CACHE_GB.",
                    int(gb),
                    approx_device_gb,
                    mf,
                    tp,
                    getattr(self, "hicache_ratio", "?"),
                    approx_device_gb
                    * float(getattr(self, "hicache_ratio", 0) or 0.0),
                )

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
            # Bridge sglang's host→device transfer into the KVBM Prometheus
            # counter. sglang calls this per-layer; only bump on layer 0 so
            # the counter reflects block counts, not layer-blocks.
            layer_id = _positional_or_kw("layer_id", args, kwargs, pos=3)
            if layer_id is not None and int(layer_id) == 0:
                n = _token_count(args, kwargs)
                if n:
                    _record_onboard_h2d(n)
        return result

    def _patched_backup(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        result = orig_backup(self, *args, **kwargs)
        conn = getattr(self, "_kvbm_connector", None)
        if conn is not None and conn.registered:
            # Bridge sglang's device→host transfer into the KVBM Prometheus
            # counter. Called once per block (all layers together), so count
            # tokens unconditionally.
            n = _token_count(args, kwargs)
            if n:
                _record_offload_d2h(n)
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
