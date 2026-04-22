# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Atom backend components (requires atom package)."""

import re
import sys

import pytest

from dynamo.atom.request_handlers.llm.decode_handler import (
    _build_sampling_params,
    _translate_finish_reason,
)
from dynamo.atom.request_handlers.handler_base import BaseWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.atom,
    pytest.mark.gpu_1,
    pytest.mark.max_vram_gib(0),
    pytest.mark.pre_merge,
]


class TestTranslateFinishReason:
    def test_none_passthrough(self):
        assert _translate_finish_reason(None) is None

    def test_max_tokens_maps_to_length(self):
        assert _translate_finish_reason("max_tokens") == "length"

    def test_eos_maps_to_stop(self):
        assert _translate_finish_reason("eos") == "stop"

    def test_stop_prefix_maps_to_stop(self):
        assert _translate_finish_reason("stop_sequence") == "stop"
        assert _translate_finish_reason("stop_2") == "stop"

    def test_unknown_reason_passthrough(self):
        assert _translate_finish_reason("something_custom") == "something_custom"


class TestBuildSamplingParams:
    def test_skip_tokenizer_init_defaults(self):
        params = _build_sampling_params({}, skip_tokenizer_init=True)
        assert params is not None

    def test_skip_tokenizer_init_temperature(self):
        req = {"sampling_options": {"temperature": 0.5}}
        params = _build_sampling_params(req, skip_tokenizer_init=True)
        assert abs(params.temperature - 0.5) < 1e-6

    def test_skip_tokenizer_init_max_tokens(self):
        req = {"stop_conditions": {"max_tokens": 128}}
        params = _build_sampling_params(req, skip_tokenizer_init=True)
        assert params.max_tokens == 128

    def test_skip_tokenizer_init_top_k_disabled(self):
        req = {"sampling_options": {"top_k": 0}}
        params = _build_sampling_params(req, skip_tokenizer_init=True)
        assert params.top_k == -1

    def test_skip_tokenizer_init_top_k_enabled(self):
        req = {"sampling_options": {"top_k": 50}}
        params = _build_sampling_params(req, skip_tokenizer_init=True)
        assert params.top_k == 50

    def test_skip_tokenizer_init_stop_strings(self):
        req = {"stop_conditions": {"stop": ["<|eot_id|>", "\n\n"]}}
        params = _build_sampling_params(req, skip_tokenizer_init=True)
        assert params.stop_strings == ["<|eot_id|>", "\n\n"]


class TestGenerateBootstrapRoom:
    def test_returns_nonnegative_int(self):
        room = BaseWorkerHandler._generate_bootstrap_room()
        assert isinstance(room, int)
        assert 0 <= room < 2**63

    def test_randomness(self):
        rooms = {BaseWorkerHandler._generate_bootstrap_room() for _ in range(20)}
        assert len(rooms) > 1


class TestConfigServingMode:
    """Test Config.serving_mode dispatch from engine_args.disagg_mode."""

    def _make_config(self, disagg_mode):
        from unittest.mock import MagicMock
        from dynamo.atom.args import Config
        engine_args = MagicMock()
        engine_args.disagg_mode = disagg_mode
        dynamo_args = MagicMock()
        return Config(engine_args, dynamo_args)

    def test_null_gives_aggregated(self):
        from dynamo.common.constants import DisaggregationMode
        assert self._make_config("null").serving_mode == DisaggregationMode.AGGREGATED

    def test_prefill_mode(self):
        from dynamo.common.constants import DisaggregationMode
        assert self._make_config("prefill").serving_mode == DisaggregationMode.PREFILL

    def test_decode_mode(self):
        from dynamo.common.constants import DisaggregationMode
        assert self._make_config("decode").serving_mode == DisaggregationMode.DECODE

    def test_unknown_falls_back_to_aggregated(self):
        from dynamo.common.constants import DisaggregationMode
        assert self._make_config("something_else").serving_mode == DisaggregationMode.AGGREGATED


class TestParseArgs:
    @pytest.fixture
    def mock_atom_cli(self, monkeypatch):
        def set_args(*args):
            monkeypatch.setattr(sys, "argv", ["dynamo.atom", *args])
        return set_args

    @pytest.mark.asyncio
    async def test_invalid_jinja_path_raises(self, mock_atom_cli):
        mock_atom_cli("--model", "Qwen/Qwen3-0.6B", "--custom-jinja-template", "/no/such/file.jinja")
        from dynamo.atom.args import parse_args
        with pytest.raises(FileNotFoundError, match=re.escape("Custom Jinja template file not found")):
            await parse_args(sys.argv[1:])
