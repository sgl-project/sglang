"""Non-CUDA decoder parameter names when linking layers, and which platforms get the
hyper-connection stats stream."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHcStatsStream(CustomTestCase):
    def test_hc_stats_stream_on_sm80_sm90_and_blackwell(self):
        pre_from_prev = SimpleNamespace(hc_pre_from_prev_sublayer=True)
        archs = {
            "sm80": dict(is_sm80=True, is_sm90=False, is_blackwell=False),
            "sm90": dict(is_sm80=False, is_sm90=True, is_blackwell=False),
            "blackwell": dict(is_sm80=False, is_sm90=False, is_blackwell=True),
            "other": dict(is_sm80=False, is_sm90=False, is_blackwell=False),
        }
        for name, facts in archs.items():
            with (
                self.subTest(arch=name),
                override_platform(**facts),
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertEqual(
                    deepseek_v4._use_hc_stats_stream(pre_from_prev), name != "other"
                )

    def test_hc_stats_stream_needs_cuda_overlap_and_pre_from_prev(self):
        sm80 = dict(is_sm80=True, is_sm90=False, is_blackwell=False)
        with override_platform(**sm80):
            with (
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertFalse(
                    deepseek_v4._use_hc_stats_stream(
                        SimpleNamespace(hc_pre_from_prev_sublayer=False)
                    )
                )
                self.assertFalse(deepseek_v4._use_hc_stats_stream(SimpleNamespace()))
            pre_from_prev = SimpleNamespace(hc_pre_from_prev_sublayer=True)
            with (
                patch.object(deepseek_v4, "_is_cuda", True),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(False),
            ):
                self.assertFalse(deepseek_v4._use_hc_stats_stream(pre_from_prev))
            with (
                patch.object(deepseek_v4, "_is_cuda", False),
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
            ):
                self.assertFalse(deepseek_v4._use_hc_stats_stream(pre_from_prev))


class _LinkedLayer(NonCudaDecoderMixin, torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hc_pre_from_prev_sublayer = True
        self.engram = None
        self.weight = torch.nn.Parameter(torch.zeros(1))


class TestBindNext(CustomTestCase):
    def test_weight_update_keeps_parameter_names_after_linking_layers(self):
        """Weight updates need each linked layer's original parameter names."""
        layers = torch.nn.ModuleList(_LinkedLayer() for _ in range(3))
        expected_names = ["0.weight", "1.weight", "2.weight"]

        for _ in range(2):
            for index, layer in enumerate(layers):
                successor = layers[index + 1] if index + 1 < len(layers) else None
                layer.bind_next(successor)

            params = dict(layers.named_parameters())
            self.assertEqual(list(params), expected_names)
            for index, name in enumerate(expected_names):
                self.assertIs(params[name], layers[index].weight)

        self.assertIs(layers[0]._next_layer, layers[1])
        self.assertIs(layers[1]._next_layer, layers[2])
        self.assertIsNone(layers[2]._next_layer)
        layers[0].bind_next(None)
        self.assertIsNone(layers[0]._next_layer)


if __name__ == "__main__":
    unittest.main()
