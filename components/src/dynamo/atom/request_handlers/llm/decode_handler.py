# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Aggregated decode handler for the Dynamo Atom backend.

Atom does not expose an async generator API. `engine.core_mgr.add_request`
enqueues a Sequence to a background engine process; tokens come back on a
daemon thread inside the driver process, which invokes a `stream_callback`
per chunk. This handler bridges that thread-based callback into Dynamo's
`AsyncGenerator` contract via an asyncio.Queue:

    stream_callback (bg thread)
        -> loop.call_soon_threadsafe(queue.put_nowait, chunk)
    generate() (asyncio)
        -> async for item in queue: yield transformed chunk

Per-request queue + per-request callback means concurrent requests land in
independent queues and the engine's batching scheduler still has full
freedom on the engine-core side.

Cancellation: atom 0.1.x has no per-request abort API. On cancellation we
stop yielding to the frontend but the engine core continues running the
request to completion; the callback fires into a discarded queue. Future
work: wire in an atom abort call when atom grows one.
"""

import asyncio
import logging
import time
from typing import Any, AsyncGenerator, Dict, Optional

from dynamo._core import Context
from dynamo.atom._compat import LLMEngine, SamplingParams
from dynamo.atom.args import Config
from dynamo.atom.publisher import DynamoAtomPublisher
from dynamo.atom.request_handlers.handler_base import BaseWorkerHandler
from dynamo.common.constants import DisaggregationMode
from dynamo.common.utils.engine_response import normalize_finish_reason


def _translate_finish_reason(atom_reason: Optional[str]) -> Optional[str]:
    """Map atom's native finish reasons onto Dynamo's canonical vocabulary.

    Atom emits:
      "eos"            - EOS token generated
      "stop_sequence"  - a user-supplied stop string matched
      "stop_<tok>"     - one of config.stop_token_ids matched
      "max_tokens"     - reached the sampling cap

    Dynamo canonical: "stop" | "length" | "cancelled".
    """
    if atom_reason is None:
        return None
    if atom_reason == "max_tokens":
        return "length"
    if atom_reason == "eos" or atom_reason.startswith("stop"):
        return "stop"
    return normalize_finish_reason(atom_reason)


def _build_sampling_params(
    request: Dict[str, Any], skip_tokenizer_init: bool
) -> SamplingParams:
    """Translate Dynamo request format into atom.SamplingParams."""
    if skip_tokenizer_init:
        sampling_opts = request.get("sampling_options") or {}
        stop_conditions = request.get("stop_conditions") or {}

        kwargs: Dict[str, Any] = {}
        if sampling_opts.get("temperature") is not None:
            kwargs["temperature"] = float(sampling_opts["temperature"])
        if sampling_opts.get("top_p") is not None:
            kwargs["top_p"] = float(sampling_opts["top_p"])
        if sampling_opts.get("top_k") is not None:
            top_k = int(sampling_opts["top_k"])
            # Dynamo uses 0 or negative to mean "disabled"; atom uses -1.
            kwargs["top_k"] = top_k if top_k > 0 else -1
        if stop_conditions.get("max_tokens") is not None:
            kwargs["max_tokens"] = int(stop_conditions["max_tokens"])
        if stop_conditions.get("ignore_eos") is not None:
            kwargs["ignore_eos"] = bool(stop_conditions["ignore_eos"])
        if stop_conditions.get("stop"):
            kwargs["stop_strings"] = list(stop_conditions["stop"])
    else:
        # OpenAI request format path (atom tokeniser). Not the default
        # for the Dynamo integration but kept symmetric with sglang.
        kwargs = {}
        if request.get("temperature") is not None:
            kwargs["temperature"] = float(request["temperature"])
        if request.get("top_p") is not None:
            kwargs["top_p"] = float(request["top_p"])
        if request.get("top_k") is not None:
            top_k = int(request["top_k"])
            kwargs["top_k"] = top_k if top_k > 0 else -1
        if request.get("max_tokens") is not None:
            kwargs["max_tokens"] = int(request["max_tokens"])

    return SamplingParams(**kwargs)


class DecodeWorkerHandler(BaseWorkerHandler):
    """Decode handler for the atom LLMEngine (aggregated + disaggregated)."""

    def __init__(
        self,
        engine: LLMEngine,
        config: Config,
        publisher: Optional[DynamoAtomPublisher] = None,
        generate_endpoint=None,
        shutdown_event: Optional[asyncio.Event] = None,
    ) -> None:
        super().__init__(
            engine,
            config,
            publisher,
            generate_endpoint,
            shutdown_event,
        )
        mode = "disaggregated decode" if self.serving_mode == DisaggregationMode.DECODE else "aggregated"
        logging.info(f"Atom decode worker handler initialized ({mode} mode)")

    def cleanup(self) -> None:
        super().cleanup()
        try:
            self.engine.close()
        except Exception as e:
            logging.warning(f"Atom engine close failed: {e}")
        logging.info("Atom engine closed")

    async def generate(
        self, request: Dict[str, Any], context: Context
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Bridge atom's thread-based streaming into a Dynamo async generator.

        Supports both aggregated and disaggregated decode modes. In disagg
        mode, bootstrap_info from the request tells the engine where to
        receive KV blocks from the prefill worker.
        """
        loop = asyncio.get_running_loop()
        logging.debug(f"New atom request, Context: {context.id()}")

        sampling_params = _build_sampling_params(request, self.skip_tokenizer_init)
        input_param = self._get_input_param(request)
        prompt_or_tokens = input_param.get("input_ids") or input_param.get("prompt")

        # Disaggregated decode: extract bootstrap_info and use decode-only path
        bootstrap_info = None
        if self.serving_mode == DisaggregationMode.DECODE:
            bootstrap_info = request.get("bootstrap_info")
            if not bootstrap_info:
                raise RuntimeError(
                    "bootstrap_info required for disaggregated decode"
                )

        token_queue: asyncio.Queue = asyncio.Queue()

        def stream_callback(request_output) -> None:
            # This fires on atom's EngineCoreOutputThread. Bounce onto the
            # asyncio loop; keep the dict small to avoid per-token allocations.
            loop.call_soon_threadsafe(
                token_queue.put_nowait,
                {
                    "token_ids": list(request_output.output_tokens or ()),
                    "finished": bool(request_output.finished),
                    "finish_reason": request_output.finish_reason,
                },
            )

        if bootstrap_info is not None:
            # Disaggregated decode: engine receives KV from prefill worker
            def do_add_decode_only():
                return self.engine.add_decode_only_request(
                    prompt_or_tokens,
                    sampling_params,
                    bootstrap_info=bootstrap_info,
                    stream_callback=stream_callback,
                )
            try:
                seq = await loop.run_in_executor(None, do_add_decode_only)
            except Exception as e:
                logging.error(f"Atom decode-only request failed: {e}")
                raise RuntimeError(f"atom decode-only request failed: {e}")
        else:
            # Aggregated: normal preprocess + add_request
            def do_preprocess():
                return self.engine.io_processor.preprocess(
                    prompt_or_tokens, sampling_params, stream_callback=stream_callback
                )
            try:
                seq = await loop.run_in_executor(None, do_preprocess)
            except Exception as e:
                logging.error(f"Atom preprocess failed: {e}")
                raise RuntimeError(f"atom preprocess failed: {e}")
            self.engine.core_mgr.add_request([seq])

        prompt_tokens = seq.num_prompt_tokens

        request_id_future: asyncio.Future[str] = asyncio.Future()
        request_id_future.set_result(str(seq.id))

        completion_tokens = 0
        async with self._cancellation_monitor(request_id_future, context):
            while True:
                if context.is_stopped():
                    break
                try:
                    chunk = await asyncio.wait_for(token_queue.get(), timeout=300.0)
                except asyncio.TimeoutError:
                    # No tokens in 300s — the engine is likely stuck or the
                    # request was silently dropped. First request may take
                    # >60s due to aiter JIT kernel compilation.
                    logging.warning(
                        "Atom request %s timed out waiting for tokens (300s)", seq.id
                    )
                    yield {
                        "token_ids": [],
                        "finish_reason": "cancelled",
                    }
                    break

                token_ids = chunk.get("token_ids") or []
                finished = chunk.get("finished", False)
                finish_reason = (
                    _translate_finish_reason(chunk.get("finish_reason"))
                    if finished
                    else None
                )

                # Empty, non-final chunks can happen if the engine ticks
                # without generating — skip them.
                if not token_ids and not finished:
                    continue

                completion_tokens += len(token_ids)
                out: Dict[str, Any] = {"token_ids": token_ids}
                if finish_reason:
                    out["finish_reason"] = finish_reason
                    out["completion_usage"] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": None,
                    }

                if not context.is_stopped():
                    yield out

                if finished:
                    break

        # Dangling request in atom's io_processor map — prevent leak.
        try:
            self.engine.io_processor.requests.pop(seq.id, None)
        except Exception:
            pass
