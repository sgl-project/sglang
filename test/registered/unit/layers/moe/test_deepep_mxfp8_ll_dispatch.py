"""CPU regressions for the GPU DeepEP low-latency MXFP8 dispatch wiring.

``deepep_dispatcher_output_dtype=mxfp8`` on GPUs used to be silently dropped:
the dispatcher set ``use_mxfp8=True`` but the low-latency call passed no
quantization kwargs, so BF16 went on the wire and the runner read the received
tensor with FP8-g128 scale assumptions. These cases pin the loud-fail guards
(each on a distinct failure mode) and that the flag actually reaches the
low-latency dispatch kwargs on a build that supports it.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PR823Buffer:
    """Stands in for ``deep_ep.Buffer`` on a PR823-capable build."""

    def low_latency_dispatch(
        self, x, topk_idx, num_max_tokens, num_experts, use_mxfp8=False, **kwargs
    ):
        self.last_kwargs = dict(kwargs, use_mxfp8=use_mxfp8)


class _Pre823Buffer(_PR823Buffer):
    """A DeepEP build without the MXFP8 low-latency kernel."""

    def low_latency_dispatch(self, x, topk_idx, num_max_tokens, num_experts, **kwargs):
        assert "use_mxfp8" not in kwargs


def _ll_kwargs(**overrides):
    kwargs = dict(
        group=None,
        router_topk=8,
        permute_fusion=False,
        num_experts=64,
        num_local_experts=8,
        hidden_size=4096,
        params_dtype=torch.bfloat16,
        deepep_mode=deepep.DeepEPMode.LOW_LATENCY,
    )
    kwargs.update(overrides)
    return kwargs


def _normal_kwargs():
    return dict(
        group=None,
        router_topk=8,
        permute_fusion=False,
        num_experts=64,
        num_local_experts=8,
        hidden_size=4096,
        params_dtype=torch.bfloat16,
        deepep_mode=deepep.DeepEPMode.NORMAL,
    )


def _mxfp8_patches(buffer_cls, sbo_enabled=False, blackwell=True, topk=8):
    return [
        patch.object(deepep, "use_deepep", True),
        patch.object(deepep, "Buffer", buffer_cls, create=True),
        patch.object(deepep, "_is_npu", False),
        patch.object(deepep, "is_blackwell", lambda: blackwell, create=True),
        patch.object(deepep, "is_sbo_enabled", lambda: sbo_enabled, create=True),
        patch.object(
            deepep,
            "get_deepep_output_dtype",
            lambda self: deepep.DispatcherOutputDtype.MXFP8,
        ),
    ]


class TestGpuMxfp8LowLatencyDispatch(CustomTestCase):
    def test_rejects_build_without_mxfp8_kernel(self):
        with (
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "Buffer", _Pre823Buffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_blackwell", lambda: True, create=True),
            patch.object(deepep, "is_sbo_enabled", lambda: False, create=True),
            patch.object(
                deepep,
                "get_deepep_output_dtype",
                lambda self: deepep.DispatcherOutputDtype.MXFP8,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "use_mxfp8"):
                deepep._DeepEPDispatcherImplLowLatency(
                    return_recv_hook=False, **_ll_kwargs()
                )

    def test_rejects_non_blackwell(self):
        with (
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "Buffer", _PR823Buffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_blackwell", lambda: False, create=True),
            patch.object(deepep, "is_sbo_enabled", lambda: False, create=True),
            patch.object(
                deepep,
                "get_deepep_output_dtype",
                lambda self: deepep.DispatcherOutputDtype.MXFP8,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "SM100"):
                deepep._DeepEPDispatcherImplLowLatency(
                    return_recv_hook=False, **_ll_kwargs()
                )

    def test_rejects_sbo_above_combine_overlap_topk_cap(self):
        with (
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "Buffer", _PR823Buffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_blackwell", lambda: True, create=True),
            patch.object(deepep, "is_sbo_enabled", lambda: True, create=True),
            patch.object(
                deepep,
                "get_deepep_output_dtype",
                lambda self: deepep.DispatcherOutputDtype.MXFP8,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "top-k"):
                deepep._DeepEPDispatcherImplLowLatency(
                    return_recv_hook=False, **_ll_kwargs(router_topk=16)
                )

    def test_normal_mode_rejects_mxfp8(self):
        with (
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "Buffer", _PR823Buffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_blackwell", lambda: True, create=True),
            patch.object(deepep, "is_sbo_enabled", lambda: False, create=True),
            patch.object(
                deepep,
                "get_deepep_output_dtype",
                lambda self: deepep.DispatcherOutputDtype.MXFP8,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "low_latency"):
                deepep._DeepEPDispatcherImplNormal(async_finish=False, **_normal_kwargs())

    def test_flag_reaches_low_latency_dispatch_kwargs(self):
        with (
            patch.object(deepep, "use_deepep", True),
            patch.object(deepep, "Buffer", _PR823Buffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "is_blackwell", lambda: True, create=True),
            patch.object(deepep, "is_sbo_enabled", lambda: False, create=True),
            patch.object(
                deepep,
                "get_deepep_output_dtype",
                lambda self: deepep.DispatcherOutputDtype.MXFP8,
            ),
        ):
            dispatcher = deepep._DeepEPDispatcherImplLowLatency(
                return_recv_hook=False, **_ll_kwargs()
            )
            self.assertTrue(dispatcher.use_mxfp8)
            hidden = torch.zeros((4, 4096), dtype=torch.bfloat16)
            self.assertEqual(
                dispatcher._dispatch_quant_kwargs(hidden), {"use_mxfp8": True}
            )


if __name__ == "__main__":
    unittest.main()
