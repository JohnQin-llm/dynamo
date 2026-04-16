# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import sys

import uvloop

from dynamo.atom.args import parse_args
from dynamo.atom.init_llm import init_decode, init_prefill
from dynamo.common.constants import DisaggregationMode
from dynamo.atom.shutdown import install_graceful_shutdown
from dynamo.common.config_dump import dump_config
from dynamo.common.utils.runtime import create_runtime
from dynamo.runtime.logging import configure_dynamo_logging

configure_dynamo_logging()
logger = logging.getLogger(__name__)


async def worker():
    config = await parse_args(sys.argv[1:])
    dump_config(config.dynamo_args.dump_config_to, config)

    dynamo_args = config.dynamo_args

    shutdown_event = asyncio.Event()
    shutdown_endpoints: list = []
    runtime, loop = create_runtime(
        discovery_backend=dynamo_args.discovery_backend,
        request_plane=dynamo_args.request_plane,
        event_plane=dynamo_args.event_plane,
        use_kv_events=dynamo_args.use_kv_events,
    )

    run_deferred_handlers = install_graceful_shutdown(
        loop, runtime, shutdown_endpoints, shutdown_event
    )
    logger.info(
        "Signal handlers set up for graceful shutdown "
        "(discovery unregister + grace period, with chaining)"
    )

    if config.serving_mode == DisaggregationMode.PREFILL:
        await init_prefill(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
        )
    else:
        await init_decode(
            runtime,
            config,
            shutdown_event,
            shutdown_endpoints,
            run_deferred_handlers,
        )


def main():
    uvloop.run(worker())


if __name__ == "__main__":
    main()
