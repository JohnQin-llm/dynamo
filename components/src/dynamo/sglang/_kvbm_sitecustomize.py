# Auto-installed KVBM SGLang connector bootstrap.
# Runs on every Python interpreter startup (including sglang scheduler subprocesses
# spawned via multiprocessing) so the connector patches apply everywhere before any
# sglang module initialises its memory pools.
import os

if os.environ.get("DYN_KVBM_CPU_CACHE_GB", "0") not in ("", "0", "0.0"):
    try:
        # Ensure dynamo.sglang is importable. It lives at /opt/dynamo/components/src,
        # but only when run from the dynamo workspace. If dynamo isn't on the path,
        # skip silently.
        from dynamo.sglang import kvbm_integration

        kvbm_integration.install()
    except Exception as _exc:
        import logging as _logging

        _logging.getLogger("kvbm_sitecustomize").warning(
            "KVBM bootstrap failed in this interpreter (%s); falling back to sglang "
            "native HiCache only",
            _exc,
        )
