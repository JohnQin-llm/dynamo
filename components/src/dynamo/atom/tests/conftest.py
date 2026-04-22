# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conftest for dynamo.atom unit tests.

Mirrors dynamo.sglang.tests.conftest: skip atom-dependent tests when the
atom package is not installed so CI in non-atom environments stays green.
"""

import importlib.util


def pytest_ignore_collect(collection_path, config):
    filename = collection_path.name
    if filename.startswith("test_atom_"):
        if importlib.util.find_spec("atom") is None:
            return True
    return None
