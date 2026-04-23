# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# flake8: noqa
import logging

logger = logging.getLogger(__name__)

# nixl needs to be loaded before any other imports to ensure that the nixl shared object is available for the KVBM core.
import nixl

# Older nixl bindings exposed `nixl._api`; newer ones don't. We only care that
# the module loaded (so the shared object is resolved in the process); the
# attribute is informational.
_nixl_api = getattr(nixl, "_api", None)
if _nixl_api is not None:
    logger.info(f"Loaded nixl API module: {_nixl_api}")
else:
    logger.info("Loaded nixl module (no _api attribute on this binding version)")

from kvbm._core import BlockManager as BlockManager
from kvbm._core import KvbmLeader as KvbmLeader
from kvbm._core import KvbmWorker as KvbmWorker
