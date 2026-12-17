# SPDX-License-Identifier: Apache-2.0
"""ulysses_comm_quantization: validation and the per-request switch."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.layers.attention import layer as attention_layer
from sglang.multimodal_gen.runtime.layers.attention import ulysses_fp8_exchange
from sglang.multimodal_gen.runtime.layers.attention.ulysses_fp8_exchange import (
    Fp8ExchangeFormat,
    request_wants_fp8_exchange,
    set_high_precision_comm,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    set_forward_context,
)


def _cuda_shard():
    strides = (8192, 512, 128, 1)
    return SimpleNamespace(
        is_cuda=True,
        dtype=torch.bfloat16,
        shape=(1, 16, 4, 128),
        stride=lambda dim=None: strides if dim is None else strides[dim],
        device=torch.device("cuda:0"),
    )


@contextmanager
def _cuda_vote_env(
    capability=(8, 9),
    group_ok=True,
    *,
    hip=None,
    compiling=False,
    capturing=False,
):
    votes = []

    def vote(key, local_ok, device):
        votes.append((key, local_ok, device))
        return local_ok and group_ok

    with (
        patch.object(torch.version, "hip", hip),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
        patch.object(torch.compiler, "is_compiling", return_value=compiling),
        patch.object(ulysses_fp8_exchange, "ulysses_group_agrees", side_effect=vote),
    ):
        yield votes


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

    def test_supports_preconditions(self):
        """Rank-consistent preconditions reject before any collective vote."""
        q = _cuda_shard()
        for world, kwargs in (
            (1, {}),
            (2, {"hip": "6.0"}),
            (2, {"compiling": True}),
            (2, {"capturing": True}),
        ):
            with self.subTest(world=world, **kwargs), _cuda_vote_env(**kwargs) as votes:
                self.assertFalse(Fp8ExchangeFormat.supports(q, q, q, world))
                self.assertEqual(votes, [])

    def test_forward_qk_filled_yields_only_when_fp8_supported(self):
        """forward_qk_filled yields only for Ulysses calls whose group supports SM89+ FP8."""
        self.addCleanup(set_high_precision_comm, False)
        q = _cuda_shard()
        attn = SimpleNamespace(
            skip_sequence_parallel=False,
            enable_packed_qkv_input_a2a=False,
            _pipelined_ulysses=lambda *args, **kwargs: "pipelined",
        )
        cases = (
            ("ulysses", "fp8", (8, 9), True, False, None, True),
            ("ulysses", "fp8", (8, 6), True, False, "pipelined", False),
            ("ulysses", "fp8", (9, 0), False, False, "pipelined", True),
            ("ulysses", "fp8", (8, 9), True, True, "pipelined", None),
            ("ulysses", None, (8, 9), True, False, "pipelined", None),
            ("kv_gather", "fp8", (8, 9), True, False, "pipelined", None),
        )
        with patch.multiple(
            attention_layer,
            get_sequence_parallel_world_size=lambda: 2,
            get_ulysses_parallel_world_size=lambda: 2,
            get_ring_parallel_world_size=lambda: 1,
        ):
            for mode, value, cap, group_ok, high_comm, want, expected_vote in cases:
                attn.sp_attention_mode = mode
                set_high_precision_comm(high_comm)
                batch = SimpleNamespace(
                    sampling_params=SimpleNamespace(ulysses_comm_quantization=value),
                    extra={},
                )
                with (
                    self.subTest(
                        mode=mode,
                        value=value,
                        cap=cap,
                        group_ok=group_ok,
                        high_comm=high_comm,
                    ),
                    _cuda_vote_env(cap, group_ok) as votes,
                    set_forward_context(0, None, forward_batch=batch),
                ):
                    self.assertEqual(
                        attention_layer.USPAttention.forward_qk_filled(
                            attn, q, q, q, None
                        ),
                        want,
                    )
                    self.assertEqual(
                        votes,
                        []
                        if expected_vote is None
                        else [("ulysses_fp8_exchange", expected_vote, q.device)],
                    )


if __name__ == "__main__":
    unittest.main()
