# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import time
from typing import Awaitable, Callable, Optional

import sglang as sgl

from dynamo.common.constants import DisaggregationMode
from dynamo.common.utils.endpoint_types import parse_endpoint_types
from dynamo.llm import ModelInput, ModelType
from dynamo.runtime import DistributedRuntime
from dynamo.sglang.args import Config, release_bootstrap_port
from dynamo.sglang.health_check import (
    SglangDisaggHealthCheckPayload,
    SglangHealthCheckPayload,
    SglangPrefillHealthCheckPayload,
)
from dynamo.sglang.publisher import handle_non_leader_node, setup_sgl_metrics
from dynamo.sglang.register import register_model_with_readiness_gate
from dynamo.sglang.request_handlers import DecodeWorkerHandler, PrefillWorkerHandler


async def _warmup_prefill_engine(engine: sgl.Engine, server_args) -> None:
    """Perform warmup request for prefill engine to reduce initial TTFT."""
    logging.info("Start of prefill disaggregation warmup ...")
    try:
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
        from sglang.srt.sampling.sampling_params import SamplingParams

        sampling_params = SamplingParams(
            temperature=0.0,
            max_new_tokens=8,
            ignore_eos=True,
        )

        async def _do_warmup():
            results = await engine.async_generate(
                input_ids=[0, 1, 2, 3],
                sampling_params=sampling_params,
                stream=True,
                bootstrap_host=FAKE_BOOTSTRAP_HOST,
                bootstrap_port=server_args.disaggregation_bootstrap_port,
                bootstrap_room=999999,
            )
            async for _ in results:
                pass

        await asyncio.wait_for(_do_warmup(), timeout=1800)
        logging.info("Prefill warmup completed")
    except asyncio.TimeoutError:
        logging.warning("Prefill warmup timed out after 1800s")
    except Exception as e:
        logging.warning(f"Prefill warmup failed: {e}")


async def init_decode(
    runtime: DistributedRuntime,
    config: Config,
    shutdown_event: asyncio.Event,
    shutdown_endpoints: list,
    run_deferred_handlers: Callable[[], Awaitable[None]] | None = None,
    snapshot_engine: Optional[sgl.Engine] = None,
) -> None:
    server_args, dynamo_args = config.server_args, config.dynamo_args

    if server_args.node_rank >= 1:
        os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"

    # Use pre-created engine if provided (snapshot mode)
    if snapshot_engine is not None:
        engine = snapshot_engine
        load_time = 0.0
    else:
        release_bootstrap_port()
        start_time = time.time()
        engine = sgl.Engine(server_args=server_args)
        load_time = time.time() - start_time

    generate_endpoint = runtime.endpoint(
        f"{dynamo_args.namespace}.{dynamo_args.component}.{dynamo_args.endpoint}"
    )

    shutdown_endpoints[:] = [generate_endpoint]

    publisher, metrics_task, metrics_labels = await setup_sgl_metrics(
        engine, config, generate_endpoint
    )

    publisher.component_gauges.set_model_load_time(load_time)
    logging.debug(f"SGLang model load time: {load_time:.2f}s")

    if server_args.node_rank >= 1:
        await handle_non_leader_node(engine, publisher, metrics_task)
        return

    ready_event = asyncio.Event()

    handler = DecodeWorkerHandler(
        engine, config, publisher, generate_endpoint, shutdown_event
    )
    handler.register_engine_routes(runtime)

    if config.serving_mode == DisaggregationMode.DECODE:
        health_check_payload = SglangDisaggHealthCheckPayload(
            engine, use_text_input=dynamo_args.use_sglang_tokenizer
        ).to_dict()
    else:
        health_check_payload = SglangHealthCheckPayload(
            engine, use_text_input=dynamo_args.use_sglang_tokenizer
        ).to_dict()

    logging.info(f"Registering model with endpoint types: {dynamo_args.endpoint_types}")
    if dynamo_args.custom_jinja_template and "chat" not in dynamo_args.endpoint_types:
        logging.warning(
            "Custom Jinja template provided (--custom-jinja-template) but 'chat' not in --dyn-endpoint-types. "
            "The chat template will be loaded but the /v1/chat/completions endpoint will not be available."
        )

    http_passthrough = os.environ.get("DYN_HTTP_PASSTHROUGH", "").lower() in ("1", "true")

    if http_passthrough:
        sglang_http_port = int(os.environ.get("DYN_HTTP_PASSTHROUGH_PORT", "30080"))
        sglang_url = os.environ.get(
            "DYN_HTTP_PASSTHROUGH_URL", f"http://127.0.0.1:{sglang_http_port}"
        )
        logging.info(
            f"HTTP passthrough mode enabled: starting co-located SGLang server on port {sglang_http_port}"
        )
        http_server_task = asyncio.create_task(
            _start_colocated_sglang_server(engine, server_args, sglang_http_port)
        )
        # BUG-4 fix: wait for co-located server to be ready before accepting requests
        import aiohttp
        for _attempt in range(60):
            try:
                async with aiohttp.ClientSession() as sess:
                    async with sess.get(f"http://127.0.0.1:{sglang_http_port}/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                        if r.status == 200:
                            logging.info(f"Co-located server ready on port {sglang_http_port}")
                            break
            except Exception:
                pass
            await asyncio.sleep(0.5)

    try:
        if http_passthrough:
            serve_coro = generate_endpoint.serve_endpoint_http_passthrough(
                sglang_url,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
                health_check_payload=health_check_payload,
            )
        else:
            serve_coro = generate_endpoint.serve_endpoint(
                handler.generate,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
                health_check_payload=health_check_payload,
            )

        await asyncio.gather(
            serve_coro,
            register_model_with_readiness_gate(
                engine,
                generate_endpoint,
                server_args,
                dynamo_args,
                output_type=parse_endpoint_types(dynamo_args.endpoint_types),
                readiness_gate=ready_event,
            ),
        )
    except Exception as e:
        logging.error(f"Failed to serve endpoints: {e}")
        raise
    finally:
        if http_passthrough:
            http_server_task.cancel()
            try:
                await http_server_task
            except asyncio.CancelledError:
                pass
        metrics_task.cancel()
        try:
            await metrics_task
        except asyncio.CancelledError:
            logging.info("Metrics task successfully cancelled")
            pass
        handler.cleanup()
        if run_deferred_handlers is not None:
            logging.info("Running deferred handlers")
            await run_deferred_handlers()


def _transform_sglang_to_dynamo(res: dict) -> dict | None:
    """Transform SGLang engine output to Dynamo LLMEngineOutput format.

    SGLang returns: {"output_ids": [...], "meta_info": {"finish_reason": ..., ...}}
    Dynamo expects: {"token_ids": [...], "finish_reason": "stop"|"length"|null, ...}
    """
    meta = res.get("meta_info", {})
    output_ids = res.get("output_ids", [])
    finish_reason_info = meta.get("finish_reason")

    if not output_ids and not finish_reason_info:
        return None

    out: dict = {"token_ids": output_ids}

    # BUG-2 fix: pass through routed_experts for EP/DPA mode
    routed_experts = meta.get("routed_experts")
    if routed_experts is not None:
        try:
            import pybase64
            routed_experts_b64 = pybase64.b64encode(
                routed_experts.numpy().tobytes()
            ).decode("utf-8")
            out["disaggregated_params"] = {"routed_experts": routed_experts_b64}
        except Exception:
            pass

    if finish_reason_info:
        fr_type = (
            finish_reason_info.get("type")
            if isinstance(finish_reason_info, dict)
            else str(finish_reason_info)
        )
        # BUG-1 fix: "abort" → "cancelled" to match normalize_finish_reason()
        reason_map = {"stop": "stop", "length": "length", "abort": "cancelled"}
        out["finish_reason"] = reason_map.get(fr_type, fr_type)

        prompt_tokens = meta.get("prompt_tokens", 0)
        completion_tokens = meta.get("completion_tokens", 0)
        cached_tokens = meta.get("cached_tokens")
        prompt_details = None
        if cached_tokens and cached_tokens > 0:
            prompt_details = {"cached_tokens": cached_tokens}
        out["completion_usage"] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": prompt_details,
        }

    return out


async def _start_colocated_sglang_server(
    engine: sgl.Engine, server_args, port: int
) -> None:
    """Start a minimal FastAPI server that wraps engine.async_generate().

    This avoids needing SGLang's internal _GlobalState/tokenizer_manager setup.
    The endpoint accepts /generate requests in SGLang format and streams SSE.
    GIL overhead is O(c) for request entry, not O(c*tokens) for streaming.
    """
    import orjson
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse

    passthrough_app = FastAPI()

    @passthrough_app.post("/generate")
    async def generate(request: Request):
        body = await request.json()

        input_ids = body.get("input_ids")
        text = body.get("text")
        sampling_params = body.get("sampling_params", {})
        stream = body.get("stream", True)

        kwargs = {}
        if input_ids is not None:
            kwargs["input_ids"] = input_ids
        if text is not None:
            kwargs["prompt"] = text
        kwargs["sampling_params"] = sampling_params
        kwargs["stream"] = stream

        for key in [
            "bootstrap_host", "bootstrap_port", "bootstrap_room",
            "data_parallel_rank", "disagg_prefill_dp_rank",
            "rid", "return_routed_experts",
            "priority", "routed_dp_rank", "image_data",
        ]:
            if key in body:
                kwargs[key] = body[key]

        if stream:
            async def stream_results():
                try:
                    gen = await engine.async_generate(**kwargs)
                    async for res in gen:
                        dynamo_out = _transform_sglang_to_dynamo(res)
                        if dynamo_out is not None:
                            yield b"data: " + orjson.dumps(dynamo_out) + b"\n\n"
                except Exception as e:
                    yield b"data: " + orjson.dumps(
                        {"token_ids": [], "finish_reason": "cancelled",
                         "error": str(e)}
                    ) + b"\n\n"
                yield b"data: [DONE]\n\n"

            return StreamingResponse(
                stream_results(), media_type="text/event-stream"
            )
        else:
            result = await engine.async_generate(**kwargs)
            last = None
            async for res in result:
                last = _transform_sglang_to_dynamo(res)
            return last if last else {}

    @passthrough_app.get("/health")
    async def health():
        return {"status": "ok"}

    config = uvicorn.Config(
        passthrough_app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    logging.info(f"Co-located passthrough server starting on 127.0.0.1:{port}")
    await server.serve()


async def init_prefill(
    runtime: DistributedRuntime,
    config: Config,
    shutdown_event: asyncio.Event,
    shutdown_endpoints: list,
    run_deferred_handlers: Callable[[], Awaitable[None]] | None = None,
    snapshot_engine: Optional[sgl.Engine] = None,
) -> None:
    server_args, dynamo_args = config.server_args, config.dynamo_args

    if server_args.node_rank >= 1:
        os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"

    # Use pre-created engine if provided (snapshot mode)
    if snapshot_engine is not None:
        engine = snapshot_engine
    else:
        release_bootstrap_port()
        engine = sgl.Engine(server_args=server_args)

    generate_endpoint = runtime.endpoint(
        f"{dynamo_args.namespace}.{dynamo_args.component}.{dynamo_args.endpoint}"
    )

    shutdown_endpoints[:] = [generate_endpoint]

    publisher, metrics_task, metrics_labels = await setup_sgl_metrics(
        engine, config, generate_endpoint
    )

    if server_args.node_rank >= 1:
        await handle_non_leader_node(engine, publisher, metrics_task)
        return

    await _warmup_prefill_engine(engine, server_args)

    handler = PrefillWorkerHandler(
        engine, config, publisher, generate_endpoint, shutdown_event
    )
    handler.register_engine_routes(runtime)

    health_check_payload = SglangPrefillHealthCheckPayload(engine).to_dict()

    ready_event = asyncio.Event()

    try:
        await asyncio.gather(
            generate_endpoint.serve_endpoint(
                handler.generate,
                graceful_shutdown=True,
                metrics_labels=metrics_labels,
                health_check_payload=health_check_payload,
            ),
            register_model_with_readiness_gate(
                engine,
                generate_endpoint,
                server_args,
                dynamo_args,
                input_type=ModelInput.Tokens,
                output_type=ModelType.Prefill,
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
            pass
        handler.cleanup()
        if run_deferred_handlers is not None:
            logging.info("Running deferred handlers")
            await run_deferred_handlers()
