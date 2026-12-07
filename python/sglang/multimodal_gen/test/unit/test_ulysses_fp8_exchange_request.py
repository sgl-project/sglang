# SPDX-License-Identifier: Apache-2.0
"""ulysses_comm_quantization: validation and the per-request switch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers.attention import layer as attention_layer
from sglang.multimodal_gen.runtime.layers.attention.ulysses_fp8_exchange import (
    request_wants_fp8_exchange,
    set_high_precision_comm,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)


class TestUlyssesCommQuantization(unittest.TestCase):
    def test_values(self):
        SamplingParams(prompt="p")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8")
        SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="high")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="int8")
        with self.assertRaises(ValueError):
            SamplingParams(prompt="p", ulysses_comm_quantization="fp8", quality="exact")

    def test_request_switch(self):
        self.addCleanup(set_high_precision_comm, False)
        self.assertFalse(request_wants_fp8_exchange())
        for value, wanted in ((None, False), ("fp8", True)):
            batch = SimpleNamespace(
                sampling_params=SimpleNamespace(ulysses_comm_quantization=value)
            )
            with set_forward_context(0, None, forward_batch=batch):
                self.assertEqual(request_wants_fp8_exchange(), wanted)
                set_high_precision_comm(True)
                self.assertFalse(request_wants_fp8_exchange())
                set_high_precision_comm(False)
                self.assertEqual(request_wants_fp8_exchange(), wanted)
        with set_forward_context(0, None):
            self.assertFalse(request_wants_fp8_exchange())

    def test_forward_qk_filled_yields_to_fp8_exchange(self):
        attn = attention_layer.USPAttention.__new__(attention_layer.USPAttention)
        attn.skip_sequence_parallel = False
        attn.enable_packed_qkv_input_a2a = False
        attn._pipelined_ulysses = lambda *args, **kwargs: "pipelined"
        with patch.multiple(
            attention_layer,
            get_sequence_parallel_world_size=lambda: 2,
            get_ring_parallel_world_size=lambda: 1,
        ):
            for value, want in (("fp8", None), (None, "pipelined")):
                batch = SimpleNamespace(
                    sampling_params=SimpleNamespace(ulysses_comm_quantization=value),
                    extra={},
                )
                with set_forward_context(0, None, forward_batch=batch):
                    self.assertEqual(
                        attn.forward_qk_filled(None, None, None, None), want
                    )


if __name__ == "__main__":
    unittest.main()
