# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Prefill handler for disaggregated atom serving.

Yields bootstrap_info as the first response (same protocol as sglang).
The atom engine handles KV transfer internally via MoRI IOEngine RDMA
after the prefill completes — the handler doesn't orchestrate the transfer.
"""

import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, Optional

from dynamo._core import Context
from dynamo.atom._compat import LLMEngine, SamplingParams
from dynamo.atom.args import Config
from dynamo.atom.publisher import DynamoAtomPublisher
from dynamo.atom.request_handlers.handler_base import BaseWorkerHandler


class PrefillWorkerHandler(BaseWorkerHandler):
    """Prefill-only handler for disaggregated atom serving.

    Protocol:
    1. Yield {disaggregated_params: {bootstrap_host, bootstrap_port, bootstrap_room}}
    2. Engine runs prefill via add_prefill_only_request()
    3. Engine internally sends KV to decode worker via MoRI RDMA
    4. Stream callback fires with leave_reason="prefill_done"
    5. Done — no decoded tokens yielded
    """

    def __init__(
        self,
        engine: LLMEngine,
        config: Config,
        publisher: Optional[DynamoAtomPublisher] = None,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        super().__init__(engine, config, publisher, generate_endpoint, shutdown_event)
        self.bootstrap_host, self.bootstrap_port = self._get_bootstrap_info()
        logging.info(
            f"Atom prefill handler initialized "
            f"(bootstrap={self.bootstrap_host}:{self.bootstrap_port})"
        )

    def cleanup(self) -> None:
        super().cleanup()
        try:
            self.engine.close()
        except Exception:
            pass

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Yield bootstrap_info, run prefill, engine sends KV internally."""
        bootstrap_room = self._generate_bootstrap_room()

        yield {
            "token_ids": [],
            "text": None,
            "finish_reason": None,
            "disaggregated_params": {
                "bootstrap_host": self.bootstrap_host,
                "bootstrap_port": self.bootstrap_port,
                "bootstrap_room": bootstrap_room,
            },
        }

        input_param = self._get_input_param(request)
        prompt_or_tokens = input_param.get("input_ids") or input_param.get("prompt")

        sampling_opts = request.get("sampling_options") or {}
        stop_conditions = request.get("stop_conditions") or {}
        sampling_params = SamplingParams(
            temperature=float(sampling_opts.get("temperature", 1.0)),
            max_tokens=int(stop_conditions.get("max_tokens", 1)),
        )

        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()

        def on_prefill_done(request_output):
            loop.call_soon_threadsafe(done_event.set)

        req_bootstrap = request.get("bootstrap_info")
        if req_bootstrap is None and "request" in request:
            req_bootstrap = request["request"].get("bootstrap_info")
        if isinstance(req_bootstrap, dict):
            decode_host = req_bootstrap.get("bootstrap_host", "")
            decode_port = req_bootstrap.get("bootstrap_port", 0)
            # Use the router-provided room if available
            bootstrap_room = req_bootstrap.get("bootstrap_room", bootstrap_room)
        else:
            decode_host = ""
            decode_port = 0
            logging.warning(
                f"No bootstrap_info in request (keys={list(request.keys())}). "
                f"PrefillRouter may not have resolved decode endpoint."
            )

        bootstrap_info = {
            "decode_host": decode_host,
            "decode_port": decode_port,
            "bootstrap_room": bootstrap_room,
        }
        logging.debug(
            f"Prefill will send KV to decode at {decode_host}:{decode_port}, "
            f"room={bootstrap_room}"
        )

        async def _run_prefill():
            try:
                def do_add():
                    self.engine.add_prefill_only_request(
                        prompt_or_tokens,
                        sampling_params,
                        bootstrap_info=bootstrap_info,
                        stream_callback=on_prefill_done,
                    )
                await loop.run_in_executor(None, do_add)
                await asyncio.wait_for(done_event.wait(), timeout=300)
                logging.info(
                    f"Prefill completed for context {context.id()}, room={bootstrap_room}"
                )
            except asyncio.TimeoutError:
                logging.error(
                    f"Prefill timed out for context {context.id()}, room={bootstrap_room}"
                )
            except Exception as e:
                logging.error(f"Prefill failed for context {context.id()}: {e}")

        await _run_prefill()
