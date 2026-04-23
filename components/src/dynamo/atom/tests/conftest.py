# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conftest for dynamo.atom unit tests.

Mirrors dynamo.sglang.tests.conftest: skip atom-dependent tests when the
atom package is not installed so CI in non-atom environments stays green.
"""

import importlib
import importlib.util
import sys


def _pin_real_atom_package():
    """Import the real `atom` package (from ATOM-amd) before pytest rewrites
    sys.path for test collection. pytest inserts the test file's rootdir
    (here `components/src/dynamo/`) ahead of site-packages, which makes
    `import atom` resolve to the sibling `dynamo.atom` package instead of
    the installed ATOM-amd one. Importing it here caches the correct
    module in `sys.modules` so later `from atom import LLMEngine` wins.
    """
    # If atom is already in sys.modules with LLMEngine, we're done.
    existing = sys.modules.get("atom")
    if existing is not None and hasattr(existing, "LLMEngine"):
        return

    spec = importlib.util.find_spec("atom")
    if spec is None or spec.origin is None:
        return
    # Prefer an atom package that lives outside the dynamo tree.
    if "dynamo" in spec.origin.replace("\\", "/").split("/"):
        # Walk other finders explicitly.
        for finder in sys.meta_path:
            try:
                alt = finder.find_spec("atom", None)
            except (AttributeError, TypeError):
                continue
            if alt and alt.origin and "dynamo" not in alt.origin.replace("\\", "/").split("/"):
                spec = alt
                break
    module = importlib.util.module_from_spec(spec)
    sys.modules["atom"] = module
    spec.loader.exec_module(module)


_pin_real_atom_package()


def pytest_ignore_collect(collection_path, config):
    filename = collection_path.name
    if filename.startswith("test_atom_"):
        atom_mod = sys.modules.get("atom")
        if atom_mod is None or not hasattr(atom_mod, "LLMEngine"):
            return True
    return None
