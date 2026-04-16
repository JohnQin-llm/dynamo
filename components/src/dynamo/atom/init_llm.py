# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Initialisation for the Dynamo Atom backend — aggregated and disaggregated.

init_decode(): aggregated or disaggregated decode worker.
init_prefill(): disaggregated prefill-only worker.
"""

import asyncio
import logging
import time
from typing import Awaitable, Callable, Optional

from dynamo.atom._compat import LLMEngine
from dynamo.atom.args import Config
from dynamo.atom.publisher import setup_atom_metrics
from dynamo.atom.register import register_model_with_readiness_gate
from dynamo.atom.request_handlers import DecodeWorkerHandler, PrefillWorkerHandler
from dynamo.common.utils.endpoint_types import parse_endpoint_types
from dynamo.llm import ModelInput, ModelType
from dynamo.runtime import DistributedRuntime


async def init_decode(
    runtime: DistributedRuntime,
    config: Config,
    shutdown_event: asyncio.Event,
    shutdown_endpoints: list,
    run_deferred_handlers: Callable[[], Awaitable[None]] | None = None,
    snapshot_engine: Optional[LLMEngine] = None,
) -> None:
    engine_args, dynamo_args = config.engine_args, config.dynamo_args

    # Build the atom engine. EngineArgs.create_engine() handles config, tokenizer
    # load, CoreManager spawn, and GPU warmup in one call.
    if snapshot_engine is not None:
        engine: LLMEngine = snapshot_engine
        load_time = 0.0
    else:
        start_time = time.time()
        engine = engine_args.create_engine()
        load_time = time.time() - start_time

    generate_endpoint = runtime.endpoint(
        f"{dynamo_args.namespace}.{dynamo_args.component}.{dynamo_args.endpoint}"
    )
    shutdown_endpoints[:] = [generate_endpoint]

    publisher, metrics_task, metrics_labels = await setup_atom_metrics(
        engine, config, generate_endpoint
    )
    publisher.component_gauges.set_model_load_time(load_time)
    logging.debug(f"Atom model load time: {load_time:.2f}s")

    ready_event = asyncio.Event()

    handler = DecodeWorkerHandler(
        engine, config, publisher, generate_endpoint, shutdown_event
    )
    handler.register_engine_routes(runtime)

    logging.info(
        f"Registering model with endpoint types: {dynamo_args.endpoint_types}"
    )
    if dynamo_args.custom_jinja_template and "chat" not in dynamo_args.endpoint_types:
        logging.warning(
            "Custom Jinja template provided (--custom-jinja-template) but 'chat' "
            "not in --dyn-endpoint-types. The template will be loaded but "
            "/v1/chat/completions will not be available."
        )

    try:
        await asyncio.gather(
            generate_endpoint.serve_endpoint(
                handler.generate,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
            ),
            register_model_with_readiness_gate(
                engine,
                generate_endpoint,
                engine_args,
                dynamo_args,
                output_type=parse_endpoint_types(dynamo_args.endpoint_types),
                readiness_gate=ready_event,
            ),
        )
    except Exception as e:
        logging.error(f"Failed to serve endpoints: {e}")
        raise
    finally:
        metrics_task.cancel()
        try:
            await metrics_task
        except asyncio.CancelledError:
            logging.info("Metrics task successfully cancelled")
        handler.cleanup()
        if run_deferred_handlers is not None:
            logging.info("Running deferred handlers")
            await run_deferred_handlers()


async def init_prefill(
    runtime: DistributedRuntime,
    config: Config,
    shutdown_event: asyncio.Event,
    shutdown_endpoints: list,
    run_deferred_handlers: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Initialise a prefill-only atom worker for disaggregated serving."""
    engine_args, dynamo_args = config.engine_args, config.dynamo_args

    start_time = time.time()
    engine = engine_args.create_engine()
    load_time = time.time() - start_time

    generate_endpoint = runtime.endpoint(
        f"{dynamo_args.namespace}.{dynamo_args.component}.{dynamo_args.endpoint}"
    )
    shutdown_endpoints[:] = [generate_endpoint]

    publisher, metrics_task, metrics_labels = await setup_atom_metrics(
        engine, config, generate_endpoint
    )
    publisher.component_gauges.set_model_load_time(load_time)

    ready_event = asyncio.Event()

    handler = PrefillWorkerHandler(
        engine, config, publisher, generate_endpoint, shutdown_event
    )
    handler.register_engine_routes(runtime)

    try:
        await asyncio.gather(
            generate_endpoint.serve_endpoint(
                handler.generate,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
            ),
            register_model_with_readiness_gate(
                engine,
                generate_endpoint,
                engine_args,
                dynamo_args,
                input_type=ModelInput.Tokens,
                output_type=ModelType.Prefill,
                readiness_gate=ready_event,
            ),
        )
    except Exception as e:
        logging.error(f"Failed to serve prefill endpoints: {e}")
        raise
    finally:
        metrics_task.cancel()
        try:
            await metrics_task
        except asyncio.CancelledError:
            pass
        handler.cleanup()
        if run_deferred_handlers is not None:
            await run_deferred_handlers()
