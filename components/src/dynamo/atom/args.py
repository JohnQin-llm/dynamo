# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Argument parsing for the Dynamo Atom backend.

Mirrors dynamo.sglang.args: Dynamo runtime + Atom engine flags are layered
into a single argparse.ArgumentParser via `parse_known_args` + a second
Atom-native parser. Unlike sglang, Atom has no YAML config merger and no
disaggregation bootstrap port to reserve, so the parsing pipeline is much
shorter.

The result is a `Config` wrapping:
    - engine_args: atom.model_engine.arg_utils.EngineArgs
    - dynamo_args: DynamoConfig (runtime + Atom wrapper config)
    - serving_mode: AGGREGATED, PREFILL, or DECODE (from --disagg-mode)

Atom-native flag names (`--model`, `-tp`, `--kv_cache_dtype`, `--block-size`)
are preserved to stay compatible with existing InferenceX atom benchmark
scripts — no renaming.
"""

import argparse
import logging
import os
import sys
from typing import Any, Dict

from atom.model_engine.arg_utils import EngineArgs

from dynamo.atom.backend_args import DynamoAtomArgGroup, DynamoAtomConfig
from dynamo.common.config_dump import register_encoder
from dynamo.common.configuration.groups import DynamoRuntimeConfig
from dynamo.common.configuration.groups.runtime_args import DynamoRuntimeArgGroup
from dynamo.common.constants import DisaggregationMode
from dynamo.common.utils.runtime import parse_endpoint
from dynamo.llm import fetch_model
from dynamo.runtime.logging import configure_dynamo_logging

configure_dynamo_logging()


class DynamoConfig(DynamoRuntimeConfig, DynamoAtomConfig):
    """Combined configuration container for Atom engine and Dynamo args."""

    component: str
    use_kv_events: bool = False

    def validate(self) -> None:
        DynamoRuntimeConfig.validate(self)
        DynamoAtomConfig.validate(self)


class Config:
    """Combined configuration container for Atom engine and Dynamo args.

    The `engine_args` field holds a fully-populated atom EngineArgs dataclass
    (from `EngineArgs.from_cli_args`). Call `engine_args.create_engine()` to
    materialise the LLMEngine. The `dynamo_args` field holds the Dynamo-side
    config. `serving_mode` reflects `engine_args.disagg_mode`: AGGREGATED
    ("null"), PREFILL ("prefill"), or DECODE ("decode").
    """

    def __init__(
        self, engine_args: EngineArgs, dynamo_args: DynamoConfig
    ) -> None:
        self.engine_args = engine_args
        self.dynamo_args = dynamo_args
        disagg = getattr(engine_args, "disagg_mode", "null")
        if disagg == "prefill":
            self.serving_mode = DisaggregationMode.PREFILL
        elif disagg == "decode":
            self.serving_mode = DisaggregationMode.DECODE
        else:
            self.serving_mode = DisaggregationMode.AGGREGATED


@register_encoder(Config)
def _preprocess_for_encode_config(
    config: Config,
) -> Dict[str, Any]:  # pyright: ignore[reportUnusedFunction]
    """Convert Config object to dictionary for encoding."""
    engine_dict = {
        f.name: getattr(config.engine_args, f.name)
        for f in type(config.engine_args).__dataclass_fields__.values()
    }
    return {
        "engine_args": engine_dict,
        "dynamo_args": config.dynamo_args,
        "serving_mode": config.serving_mode.value
        if config.serving_mode is not None
        else "None",
    }


async def parse_args(args: list[str]) -> Config:
    """Parse CLI arguments and return combined configuration.

    Downloads the model if not already present on disk.

    Args:
        args: Command-line argument strings.

    Returns:
        Config object with engine_args and dynamo_args.

    Raises:
        SystemExit: If arguments are invalid.
    """
    runtime_argspec = DynamoRuntimeArgGroup()
    dynamo_atom_argspec = DynamoAtomArgGroup()

    parser = argparse.ArgumentParser(
        description="Dynamo Atom worker configuration",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    runtime_argspec.add_arguments(parser)
    dynamo_atom_argspec.add_arguments(parser)

    # Atom owns its own argparse (EngineArgs.add_cli_args). Build a second
    # parser, then splice its actions into our group so --help shows them
    # grouped alongside the Dynamo flags without breaking the Dynamo groups.
    atom_only_parser = argparse.ArgumentParser(add_help=False)
    EngineArgs.add_cli_args(atom_only_parser)

    ag = parser.add_argument_group(
        "Atom Engine Options. Refer to atom documentation for details."
    )
    for action in atom_only_parser._actions:
        if not action.option_strings:
            continue
        ag._group_actions.append(action)

    dynamo_args, unknown = parser.parse_known_args(args)
    dynamo_config = DynamoConfig.from_cli_args(dynamo_args)
    dynamo_config.validate()

    parsed_args = atom_only_parser.parse_args(unknown)
    engine_args = EngineArgs.from_cli_args(parsed_args)

    namespace = dynamo_config.namespace
    endpoint = dynamo_config.endpoint
    if endpoint is None:
        # Prefill workers use a separate component ("prefill") so the
        # PrefillRouter's PushRouter only routes to prefill instances,
        # not decode. Same pattern as dynamo.sglang.
        if getattr(engine_args, "disagg_mode", "null") == "prefill":
            endpoint = f"dyn://{namespace}.prefill.generate"
        else:
            endpoint = f"dyn://{namespace}.backend.generate"

    parsed_namespace, parsed_component_name, parsed_endpoint_name = parse_endpoint(
        endpoint
    )

    # Resolve served model name: explicit --served-model-name wins, else
    # fall back to the model identifier atom will load.
    if not dynamo_config.served_model_name:
        dynamo_config.served_model_name = engine_args.model

    # Custom Jinja template validation (same as sglang path).
    expanded_template_path = None
    if dynamo_config.custom_jinja_template:
        expanded_template_path = os.path.expandvars(
            os.path.expanduser(dynamo_config.custom_jinja_template)
        )
        if not os.path.isfile(expanded_template_path):
            raise FileNotFoundError(
                f"Custom Jinja template file not found: {expanded_template_path}"
            )

    # Download the model if it's a HuggingFace ID and not already cached.
    # Atom's LLMEngine will rediscover it via the normal HF cache lookup.
    if not os.path.exists(engine_args.model):
        try:
            await fetch_model(engine_args.model)
        except Exception as e:
            logging.warning(
                "fetch_model(%s) failed: %s — letting atom resolve it at engine init",
                engine_args.model,
                e,
            )

    dynamo_config.namespace = parsed_namespace
    dynamo_config.component = parsed_component_name
    dynamo_config.endpoint = parsed_endpoint_name
    dynamo_config.custom_jinja_template = expanded_template_path
    # KV events are not emitted by Atom today; keep the flag dormant so the
    # router degrades gracefully to non-KV-aware routing.
    dynamo_config.use_kv_events = False

    logging.debug(f"Dynamo configs: {dynamo_config}")

    return Config(engine_args, dynamo_config)
