# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Base classes for atom worker handlers.

Parallel to dynamo.sglang.request_handlers.handler_base but stripped down:
no disagg bootstrap helpers, no quiesce/memory-occupation controller (atom
has no equivalent tokenizer_manager APIs), no update-weights endpoints. The
inheritance chain mirrors sglang so future atom-side features slot in at
the same seams.
"""

import asyncio
import logging
import random
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    Generic,
    Optional,
    TypeVar,
)

from dynamo._core import Context
from dynamo.atom._compat import LLMEngine
from dynamo.atom.args import Config
from dynamo.atom.publisher import DynamoAtomPublisher
from dynamo.common.utils.input_params import InputParamManager
from dynamo.llm import KvEventPublisher, WorkerMetricsPublisher
from dynamo.runtime import DistributedRuntime


RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")


class BaseGenerativeHandler(ABC, Generic[RequestT, ResponseT]):
    """Minimal base class for all Atom generative handlers."""

    def __init__(
        self,
        config: Config,
        publisher: Optional[DynamoAtomPublisher] = None,
    ) -> None:
        self.config = config

        self.metrics_publisher: Optional[WorkerMetricsPublisher] = None
        self.kv_publisher: Optional[KvEventPublisher] = None
        if publisher is not None:
            self.metrics_publisher = publisher.metrics_publisher
            self.kv_publisher = publisher.kv_publisher

    @abstractmethod
    def generate(
        self, request: RequestT, context: Context
    ) -> AsyncIterator[ResponseT]:
        ...

    def cleanup(self) -> None:
        pass

    def _get_trace_header(self, context: Context) -> Optional[Dict[str, str]]:
        trace_id = context.trace_id
        span_id = context.span_id
        if not trace_id or not span_id:
            return None
        return {"traceparent": f"00-{trace_id}-{span_id}-01"}


class BaseWorkerHandler(BaseGenerativeHandler[RequestT, ResponseT]):
    """Abstract base for Atom LLM worker handlers.

    Adds an atom.LLMEngine, tokenizer-aware InputParamManager, and a
    cancellation monitor, and disaggregation bootstrap helpers.
    """

    def __init__(
        self,
        engine: LLMEngine,
        config: Config,
        publisher: Optional[DynamoAtomPublisher] = None,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        super().__init__(config, publisher)

        self.engine = engine
        self.config = config
        self.generate_endpoint = generate_endpoint
        self.publisher = publisher
        self.shutdown_event = shutdown_event

        self.serving_mode = config.serving_mode
        # Dynamo always tokenises on the frontend for the atom backend.
        # If that ever changes, expose a --use-atom-tokenizer flag and
        # thread it through here instead of hard-coding True.
        self.skip_tokenizer_init = True
        self.enable_trace = False

        # The InputParamManager converts the Dynamo preprocessed request
        # (token_ids + sampling_options + stop_conditions) into the shape
        # the engine expects.
        tokenizer = engine.tokenizer if engine is not None else None
        self.input_param_manager = InputParamManager(
            tokenizer if not self.skip_tokenizer_init else None
        )

    async def start_profile(self, body: dict) -> dict:
        """Start atom profiling (torch profiler dump dir set at engine init)."""
        try:
            self.engine.start_profile()
            return {"status": "ok", "message": "Profiling started"}
        except Exception as e:
            logging.error(f"Failed to start atom profiling: {e}")
            return {"status": "error", "message": str(e)}

    async def stop_profile(self, body: dict) -> dict:
        try:
            self.engine.stop_profile()
            return {"status": "ok", "message": "Profiling stopped"}
        except Exception as e:
            logging.error(f"Failed to stop atom profiling: {e}")
            return {"status": "error", "message": str(e)}

    def register_engine_routes(self, runtime: DistributedRuntime) -> None:
        """Register engine control routes.

        Day-1 atom exposes only profiling. release/resume memory occupation,
        pin_prefix and the update_weights_* family have no atom counterpart
        today — leave those unregistered rather than stubbing error responses
        so the frontend correctly reports "not supported on this worker".
        """
        runtime.register_engine_route("start_profile", self.start_profile)
        runtime.register_engine_route("stop_profile", self.stop_profile)

    @abstractmethod
    def generate(
        self, request: RequestT, context: Context
    ) -> AsyncIterator[ResponseT]:
        ...

    def cleanup(self) -> None:
        if self.publisher is not None:
            self.publisher.cleanup()

    def _get_input_param(self, request: Dict[str, Any]) -> Dict[str, Any]:
        request_input = self.input_param_manager.get_input_param(
            request, use_tokenizer=not self.skip_tokenizer_init
        )
        return {
            "prompt" if isinstance(request_input, str) else "input_ids": request_input
        }

    @staticmethod
    def _generate_bootstrap_room() -> int:
        """Generate a unique bootstrap room ID for disaggregated serving."""
        return random.randint(0, 2**63 - 1)

    def _get_bootstrap_info(self) -> tuple[str, int]:
        """Extract bootstrap host and port from atom engine's KV transfer manager."""
        info = self.engine.get_kv_transfer_bootstrap()
        if info is None:
            raise RuntimeError(
                "KV transfer bootstrap not available — engine not in disagg mode"
            )
        return info["host"], info["port"]

    async def _handle_cancellation(
        self, request_id_future: asyncio.Future, context: Context
    ):
        """Background task monitoring for cancellation and shutdown signals.

        Atom's CoreManager doesn't expose an abort-by-request API today, so
        we can't proactively kill an in-flight request the way sglang does.
        Instead we signal cancellation to the generator loop via
        context.is_stopped() — the decode handler checks this between
        token chunks and exits early. When atom grows an abort API, wire it
        in here mirroring the sglang path.
        """
        try:
            await request_id_future  # block until the first token arrives

            cancellation_future = context.async_killed_or_stopped()
            wait_for: list[asyncio.Future[Any]] = [cancellation_future]
            shutdown_task = None
            if self.shutdown_event:
                shutdown_task = asyncio.create_task(self.shutdown_event.wait())
                wait_for.append(shutdown_task)

            done, pending = await asyncio.wait(
                wait_for, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            logging.info(
                "Cancellation or shutdown signal received for atom Context: %s",
                context.id(),
            )

            if shutdown_task and shutdown_task in done:
                raise GeneratorExit("Engine was shut down during token generation")
        except asyncio.CancelledError:
            raise

    @asynccontextmanager
    async def _cancellation_monitor(
        self, request_id_future: asyncio.Future, context: Context
    ) -> AsyncGenerator[asyncio.Task, None]:
        cancellation_task = asyncio.create_task(
            self._handle_cancellation(request_id_future, context)
        )
        try:
            yield cancellation_task
        finally:
            if not cancellation_task.done():
                cancellation_task.cancel()
                try:
                    await cancellation_task
                except asyncio.CancelledError:
                    pass
            else:
                try:
                    cancellation_task.result()
                except Exception:
                    pass
