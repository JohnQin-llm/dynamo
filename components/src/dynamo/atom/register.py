# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Model registration for the Dynamo Atom backend.

Advertises a single LLM endpoint to the Dynamo discovery service with
ModelInput.Tokens (the Dynamo frontend tokenises) and ModelType.Chat |
ModelType.Completions (unless overridden by --dyn-endpoint-types).
Prefill workers additionally publish their KV bootstrap endpoint via
set_disaggregated_endpoint().
"""

import asyncio
import logging
from typing import Optional

from atom.model_engine.arg_utils import EngineArgs

from dynamo.atom._compat import LLMEngine
from dynamo.atom.args import DynamoConfig
from dynamo._core import Endpoint
from dynamo.llm import ModelInput, ModelRuntimeConfig, ModelType, register_model


async def _get_runtime_config(
    engine: LLMEngine,
    engine_args: EngineArgs,
    dynamo_args: DynamoConfig,
) -> ModelRuntimeConfig:
    """Build ModelRuntimeConfig from atom engine state + CLI args."""
    runtime_config = ModelRuntimeConfig()

    runtime_config.reasoning_parser = dynamo_args.dyn_reasoning_parser
    runtime_config.tool_call_parser = dynamo_args.dyn_tool_call_parser
    runtime_config.exclude_tools_when_tool_choice_none = (
        dynamo_args.exclude_tools_when_tool_choice_none
    )
    runtime_config.enable_local_indexer = dynamo_args.enable_local_indexer

    # Data parallel size (atom supports DP via CoreManager).
    dp_size = getattr(engine_args, "data_parallel_size", 1) or 1
    runtime_config.data_parallel_size = dp_size
    if dp_size > 1:
        logging.info(f"Registering with data_parallel_size={dp_size}")

    # Scheduler capacity caps — atom's own flag names, not sglang's.
    max_num_seqs = getattr(engine_args, "max_num_seqs", None)
    if max_num_seqs:
        runtime_config.max_num_seqs = max_num_seqs

    max_num_batched_tokens = getattr(engine_args, "max_num_batched_tokens", None)
    if max_num_batched_tokens:
        runtime_config.max_num_batched_tokens = max_num_batched_tokens

    # Speculative decoding (MTP). Atom's EngineArgs.method == "mtp" sets up
    # the speculative config via SpeculativeConfig. We signal eagle-like
    # behaviour to the router so concurrency budgets reflect draft tokens.
    if getattr(engine_args, "method", None) == "mtp":
        runtime_config.enable_eagle = True

    # total_kv_blocks is informational for the KV router.
    kv_info = engine.get_kv_cache_info()
    if kv_info.get("num_blocks"):
        block_size = kv_info.get("block_size", 16)
        runtime_config.total_kv_blocks = kv_info["num_blocks"]
        logging.info(
            f"Got total KV blocks from engine: {runtime_config.total_kv_blocks} "
            f"(block_size={block_size})"
        )

    # Disaggregated serving: the PREFILL worker publishes its KV bootstrap
    # server endpoint via set_disaggregated_endpoint(). The Rust PrefillRouter
    # reads this from the prefill worker (resolve_prefill_worker →
    # get_disaggregated_endpoint) and includes it in bootstrap_info that
    # is forwarded to the decode worker. The decode worker then connects
    # to the prefill's bootstrap server to receive KV via RDMA.
    # (Same pattern as SGLang: prefill publishes NIXL agent address.)
    bootstrap = engine.get_kv_transfer_bootstrap()
    if bootstrap is not None:
        is_prefill = getattr(engine_args, "disagg_mode", "null") == "prefill"
        if is_prefill:
            runtime_config.set_disaggregated_endpoint(
                bootstrap["host"], bootstrap["port"]
            )
            logging.info(
                f"Publishing disaggregated endpoint (prefill KV bootstrap): "
                f"{bootstrap['host']}:{bootstrap['port']}"
            )

    return runtime_config


async def _register_model_with_runtime_config(
    engine: LLMEngine,
    endpoint: Endpoint,
    engine_args: EngineArgs,
    dynamo_args: DynamoConfig,
    input_type: ModelInput = ModelInput.Tokens,
    output_type: ModelType = ModelType.Chat | ModelType.Completions,
) -> bool:
    """Register the atom LLM with Dynamo's discovery layer."""
    runtime_config = await _get_runtime_config(engine, engine_args, dynamo_args)

    model_path = engine_args.model
    served_model_name = dynamo_args.served_model_name or model_path

    # Atom tokenises internally for the sync generate() path, but for Dynamo
    # we always drive the tokenized (ModelInput.Tokens) fast path — Dynamo's
    # preprocessor converts chat messages to token_ids before the RPC.

    try:
        await register_model(
            input_type,
            output_type,
            endpoint,
            model_path,
            served_model_name,
            context_length=getattr(engine_args, "max_model_len", None),
            kv_cache_block_size=getattr(engine_args, "block_size", 16),
            runtime_config=runtime_config,
            custom_template_path=dynamo_args.custom_jinja_template,
        )
        logging.info("Successfully registered Atom LLM with runtime config")
        return True
    except Exception as e:
        logging.error(f"Failed to register Atom LLM with runtime config: {e}")
        return False


async def register_model_with_readiness_gate(
    engine: LLMEngine,
    generate_endpoint: Endpoint,
    engine_args: EngineArgs,
    dynamo_args: DynamoConfig,
    input_type: ModelInput = ModelInput.Tokens,
    output_type: ModelType = ModelType.Chat | ModelType.Completions,
    readiness_gate: Optional[asyncio.Event] = None,
) -> None:
    """Register the LLM with Dynamo and signal readiness via an asyncio.Event.

    Mirrors the dynamo.sglang helper so the init-time pattern stays identical
    across backends.
    """
    registration_success = await _register_model_with_runtime_config(
        engine,
        generate_endpoint,
        engine_args,
        dynamo_args,
        input_type,
        output_type,
    )
    if not registration_success:
        logging.error("Atom model registration failed; shutting down")
        try:
            engine.close()
        except Exception:
            pass
        raise RuntimeError("Atom model registration failed")

    if readiness_gate:
        readiness_gate.set()

    logging.info("Atom model registration succeeded; processing queued requests")
