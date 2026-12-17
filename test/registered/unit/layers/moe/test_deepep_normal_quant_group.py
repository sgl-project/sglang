"""CPU regressions for the DeepEP normal-dispatch activation quant granularity.

The normal-mode (prefill) DeepEP dispatcher quantized FP8 activations at a
hardcoded 128-value group regardless of the checkpoint's weight-scale
granularity. On an MXFP8 (1,32)-blocked checkpoint the grouped GEMM then ran
g128 activation scales against g32 weights, silently halving activation
fidelity. These cases pin that the dispatcher quantizes at the granularity
stated by the quant config (mirroring DeepEPv2Dispatcher's
``activation_scale_block_size``) and that a config without a granularity keeps
the 128 default.
"""

import unittest
from typing import ClassVar
from unittest.mock import patch

import torch
from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HIDDEN = 512


class _FakeBuffer:
    """Stands in for ``deep_ep.Buffer``; only construction-time introspection."""

    class _Nested:
        pass

    dispatch = None
    get_dispatch_layout = None


class _QuantRecorder:
    """Records the group size ``sglang_per_token_group_quant_fp8`` was called with."""

    calls: ClassVar[list] = []

    @classmethod
    def fake_quant(cls, x, group_size, **kwargs):
        cls.calls.append(group_size)
        return x

    @classmethod
    def last_group(cls):
        return cls.calls[-1]


def _patches():
    return [
        patch.object(deepep, "use_deepep", True),
        patch.object(deepep, "Buffer", _FakeBuffer, create=True),
        patch.object(deepep, "_is_npu", False),
        patch.object(
            deepep.deep_gemm_wrapper,
            "ENABLE_JIT_DEEPGEMM",
            True,
        ),
        patch.object(
            deepep,
            "sglang_per_token_group_quant_fp8",
            _QuantRecorder.fake_quant,
        ),
        patch.object(
            deepep,
            "get_deepep_output_dtype",
            lambda self: deepep.DispatcherOutputDtype.FP8,
        ),
    ]


def _quantized_group(quant_config):
    hidden_states = torch.randn((8, HIDDEN), dtype=torch.bfloat16)
    patches = _patches()
    for item in patches:
        item.start()
    try:
        impl = deepep._DeepEPDispatcherImplNormal(
            async_finish=False,
            group=None,
            router_topk=4,
            permute_fusion=False,
            num_experts=32,
            num_local_experts=4,
            hidden_size=HIDDEN,
            params_dtype=torch.bfloat16,
            deepep_mode=deepep.DeepEPMode.NORMAL,
        )
        impl.set_quant_config(quant_config)
        _QuantRecorder.calls.clear()
        impl._quantize_dispatch_input(hidden_states)
    finally:
        for item in reversed(patches):
            item.stop()
    assert _QuantRecorder.calls, "quant kernel was not called"
    return _QuantRecorder.last_group()


class TestDeepEPNormalDispatchQuantGroup(CustomTestCase):
    def test_mxfp8_checkpoint_quantizes_at_checkpoint_group(self):
        """A (1,32)-blocked checkpoint must quantize activations per 32 values,
        not the hardcoded 128 — the grouped GEMM recipes are derived from this
        scale width and silently disagree with g32 weights otherwise."""
        self.assertEqual(
            _quantized_group({"use_mxfp8": True, "weight_block_size": [1, 32]}), 32
        )

    def test_block_fp8_checkpoint_keeps_128(self):
        self.assertEqual(_quantized_group({"weight_block_size": [128, 128]}), 128)

    def test_config_without_granularity_defaults_to_128(self):
        """Per-tensor FP8 checkpoints state no block size; the wire stays g128."""
        self.assertEqual(_quantized_group({}), 128)
        self.assertEqual(_quantized_group({"weight_block_size": None}), 128)


if __name__ == "__main__":
    unittest.main()
