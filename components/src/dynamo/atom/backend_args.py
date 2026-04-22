# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo Atom wrapper configuration ArgGroup."""

import argparse
from typing import Optional

from dynamo.common.configuration.arg_group import ArgGroup
from dynamo.common.configuration.config_base import ConfigBase
from dynamo.common.configuration.utils import add_argument

from . import __version__


class DynamoAtomArgGroup(ArgGroup):
    """Atom-specific Dynamo wrapper configuration (not native Atom engine args).

    Disaggregated mode is controlled by atom-native --disagg-mode (passed to
    EngineArgs directly). Multimodal, embedding, and diffusion flags are
    intentionally omitted — add them here when corresponding handlers land.
    """

    name = "dynamo-atom"

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add Dynamo Atom arguments to parser."""

        parser.add_argument(
            "--version",
            action="version",
            version=f"Dynamo Backend Atom {__version__}",
        )

        g = parser.add_argument_group("Dynamo Atom Options")

        add_argument(
            g,
            flag_name="--served-model-name",
            env_var="DYN_ATOM_SERVED_MODEL_NAME",
            default=None,
            help="Model name to advertise to the Dynamo frontend. Falls back "
            "to the value of --model when not set.",
        )


class DynamoAtomConfig(ConfigBase):
    """Configuration for Dynamo Atom wrapper (Atom-specific only)."""

    served_model_name: Optional[str] = None

    def validate(self) -> None:
        # No cross-flag validation yet; disagg flags will go here when added.
        pass
