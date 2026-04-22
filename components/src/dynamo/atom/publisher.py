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
        config: Config,
        generate_endpoint: Endpoint,
        component_gauges: LLMBackendMetrics,
        metrics_labels: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        self.metrics_publisher = WorkerMetricsPublisher()
        self.component_gauges = component_gauges

        self.dp_rank = 0
        self._running = True

        # Atom has no KV event source yet; kept as None so handler_base.py
        # can reference it uniformly across backends.
        self.kv_publisher: Optional[KvEventPublisher] = None

    async def run(self) -> None:
        """Background loop placeholder — replace with a real ZMQ pull when atom gains a KV event channel."""
        while self._running:
            await asyncio.sleep(60)

    def cleanup(self) -> None:
        self._running = False
        if self.kv_publisher is not None:
            try:
                self.kv_publisher.shutdown()
            except Exception as e:
                logging.warning(f"Failed to shutdown kv publisher: {e}")
        logging.info("DynamoAtomPublisher cleanup complete")

    def init_engine_metrics_publish(self, total_blocks: int = 0) -> None:
        self.metrics_publisher.publish(self.dp_rank, 0)
        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, total_blocks)
        self.component_gauges.set_gpu_cache_usage(dp_rank_str, 0.0)

    def init_kv_event_publish(self) -> List[KvEventPublisher]:
        """Placeholder — wire up when atom gains a ZMQ KV event publisher."""
        return []


async def setup_atom_metrics(
    engine,  # LLMEngine — avoid importing at module level; resolved at call time
    config: Config,
    generate_endpoint: Endpoint,
) -> tuple[DynamoAtomPublisher, asyncio.Task, list[tuple[str, str]]]:
    """Create publisher, initialise metrics, and start the background loop."""
    from prometheus_client import CollectorRegistry

    dynamo_component_registry = CollectorRegistry()
    register_engine_metrics_callback(
        endpoint=generate_endpoint,
        registry=dynamo_component_registry,
    )

    served_model_name = config.dynamo_args.served_model_name or config.engine_args.model
    component_gauges = LLMBackendMetrics(
        registry=dynamo_component_registry,
        model_name=served_model_name,
        component_name=config.dynamo_args.component,
    )

    metrics_labels = [("model", served_model_name)]
    publisher = DynamoAtomPublisher(
        config,
        generate_endpoint,
        component_gauges=component_gauges,
        metrics_labels=metrics_labels,
    )
    await publisher.metrics_publisher.create_endpoint(generate_endpoint)
    logging.debug("Atom metrics publisher endpoint created")

    kv_info = engine.get_kv_cache_info() or {}
    total_blocks = kv_info.get("num_blocks", 0)
    if total_blocks:
        logging.info(f"Atom metrics: total_blocks={total_blocks}")
    publisher.init_engine_metrics_publish(total_blocks=total_blocks)
    publisher.init_kv_event_publish()

    task = asyncio.create_task(publisher.run())
    logging.info("Atom metrics loop started")
    return publisher, task, metrics_labels
