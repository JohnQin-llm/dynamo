# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Metrics + KV event publisher for the Dynamo Atom backend.

Day-1 surface:
  * Prometheus LLMBackendMetrics gauges (total_blocks, gpu_cache_usage,
    model_load_time) — published to the Dynamo metrics registry so the
    KV-aware router can still see *something* per worker.
  * `kv_publisher` held as None because atom has no ZMQ KV event emitter
    yet. The hook is in place so that once atom grows a KV event source,
    we can light up init_kv_event_publish() without touching the handler.
  * Non-leader multinode handling is omitted — day 1 is single-process.

Mirrors dynamo.sglang.publisher.DynamoSglangPublisher shape so callers in
init_llm / handler_base can be lifted with minimal edits.
"""

import asyncio
import logging
from typing import List, Optional, Tuple

from dynamo.atom._compat import LLMEngine
from dynamo.atom.args import Config
from dynamo.common.utils.prometheus import (
    LLMBackendMetrics,
    register_engine_metrics_callback,
)
from dynamo.llm import KvEventPublisher, WorkerMetricsPublisher
from dynamo.runtime import Endpoint


class DynamoAtomPublisher:
    """Atom equivalent of DynamoSglangPublisher — Prometheus-only for now."""

    def __init__(
        self,
        engine: LLMEngine,
        config: Config,
        generate_endpoint: Endpoint,
        component_gauges: LLMBackendMetrics,
        metrics_labels: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        self.engine = engine
        self.engine_args = config.engine_args
        self.dynamo_args = config.dynamo_args
        self.generate_endpoint = generate_endpoint
        self.metrics_publisher = WorkerMetricsPublisher()
        self.component_gauges = component_gauges

        self.dp_rank = 0
        self._running = True

        # Atom does not emit KV events yet; kv_publisher stays dormant.
        # Leaving the attribute in place so handler_base.py can reference it
        # uniformly across backends.
        self.kv_publishers: List[KvEventPublisher] = []
        self.kv_publisher: Optional[KvEventPublisher] = None

    async def run(self) -> None:
        """Background metrics loop.

        Atom's CoreManager doesn't push KvMetrics to the driver process
        today, so we have nothing to receive. We keep a quiet heartbeat so
        the router sees a live worker; once atom gains an event channel,
        replace the sleep with a real ZMQ pull.
        """
        while self._running:
            await asyncio.sleep(1)

    def cleanup(self) -> None:
        self._running = False
        for publisher in self.kv_publishers:
            try:
                publisher.shutdown()
            except Exception as e:
                logging.warning(f"Failed to shutdown kv publisher: {e}")
        logging.info("DynamoAtomPublisher cleanup complete")

    def init_engine_metrics_publish(self) -> None:
        """Publish initial dummy metrics to bootstrap the metrics endpoint."""
        logging.info("Sending dummy atom metrics to initialize")
        self.metrics_publisher.publish(self.dp_rank, 0)
        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, 0)
        self.component_gauges.set_gpu_cache_usage(dp_rank_str, 0.0)

    def init_kv_event_publish(self) -> List[KvEventPublisher]:
        """Placeholder — atom has no KV event source yet.

        Returns an empty list so setup_atom_metrics can call this uniformly
        with the sglang path. When atom grows a ZMQ KV event publisher,
        this method should mirror dynamo.sglang.publisher.init_kv_event_publish
        and subscribe to the local DP ranks.
        """
        self.kv_publisher = None
        return self.kv_publishers


async def setup_atom_metrics(
    engine: LLMEngine,
    config: Config,
    generate_endpoint: Endpoint,
) -> tuple[DynamoAtomPublisher, asyncio.Task, list[tuple[str, str]]]:
    """Create publisher, initialise metrics, and start the background loop.

    Mirrors setup_sgl_metrics so init_decode looks identical across backends.
    """
    from prometheus_client import CollectorRegistry

    dynamo_component_registry = CollectorRegistry()
    register_engine_metrics_callback(
        endpoint=generate_endpoint,
        registry=dynamo_component_registry,
    )

    served_model_name = (
        config.dynamo_args.served_model_name or config.engine_args.model
    )
    component_gauges = LLMBackendMetrics(
        registry=dynamo_component_registry,
        model_name=served_model_name,
        component_name=config.dynamo_args.component,
    )

    metrics_labels = [("model", served_model_name)]
    publisher = DynamoAtomPublisher(
        engine,
        config,
        generate_endpoint,
        component_gauges=component_gauges,
        metrics_labels=metrics_labels,
    )
    await publisher.metrics_publisher.create_endpoint(generate_endpoint)
    logging.debug("Atom metrics publisher endpoint created")

    publisher.init_engine_metrics_publish()
    publisher.init_kv_event_publish()

    task = asyncio.create_task(publisher.run())
    logging.info("Atom metrics loop started")
    return publisher, task, metrics_labels
