# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Atom API compatibility shim.

Atom is pre-1.0 and its internal layout can move between releases. All atom
imports that are likely to move between versions should go through this
module so drift is contained here rather than scattered across the backend.

Pattern: new path first, old path fallback. Each fallback branch must carry
a comment recording which atom version it supports and when it can be removed.
"""

from atom import LLMEngine, SamplingParams  # noqa: F401

try:
    from atom.model_engine.sequence import Sequence  # noqa: F401
except ImportError:  # pragma: no cover - defensive
    Sequence = None  # type: ignore[assignment]

try:
    from atom.model_engine.request_output import RequestOutput  # noqa: F401
except ImportError:
    # Fallback: atom 0.1.x ships RequestOutput inside engine_core.
    # Remove when atom's public surface is stabilised.
    try:
        from atom.model_engine.engine_core import RequestOutput  # type: ignore # noqa: F401
    except ImportError:
        RequestOutput = None  # type: ignore[assignment]
