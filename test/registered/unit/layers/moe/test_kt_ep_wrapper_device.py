"""The KTransformers CPU-expert wrapper drives kt-kernel without CUDA-only calls.

On XPU the stream handed to kt-kernel is the stream's sycl::queue, and inside a breakable graph
the hybrid MoE step runs as an eager break, because XPU graphs cannot record its host callbacks.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.moe import kt_ep_wrapper
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fake_device_module(**stream_fields):
    stream = SimpleNamespace(**stream_fields)
    return SimpleNamespace(current_stream=lambda device=None: stream)


def _method(host_callbacks_capturable: bool):
    # Bypasses __init__, which needs kt_kernel and a parallel context; apply() reads only these.
    method = kt_ep_wrapper.KTEPWrapperMethod.__new__(kt_ep_wrapper.KTEPWrapperMethod)
    method.host_callbacks_capturable = host_callbacks_capturable
    method.tp_rank = 0
    method.moe_runner_config = SimpleNamespace(activation="silu")
    return method


def _dispatch_output(tokens: int = 3, hidden: int = 8, top_k: int = 2):
    return StandardDispatchOutput(
        hidden_states=torch.randn(tokens, hidden),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=torch.rand(tokens, top_k),
            topk_ids=torch.randint(0, 4, (tokens, top_k)),
            router_logits=torch.randn(tokens, 4),
        ),
    )


def _cuda_runtime_forbidden(*args, **kwargs):
    raise AssertionError("torch.cuda called on the KT path")


class TestKTStreamHandle(CustomTestCase):
    def test_xpu_hands_kt_kernel_the_sycl_queue(self):
        fake = _fake_device_module(sycl_queue=0x5EED, cuda_stream=0xBAD)
        with patch.object(torch, "get_device_module", return_value=fake):
            handle = kt_ep_wrapper._current_stream_handle(torch.device("xpu", 0))
        self.assertEqual(handle, 0x5EED)

    def test_cuda_hands_kt_kernel_the_cuda_stream(self):
        fake = _fake_device_module(cuda_stream=0xC0DA)
        with patch.object(torch, "get_device_module", return_value=fake):
            handle = kt_ep_wrapper._current_stream_handle(torch.device("cuda", 0))
        self.assertEqual(handle, 0xC0DA)

    def test_submit_and_sync_do_not_touch_torch_cuda_on_xpu(self):
        method = _method(host_callbacks_capturable=False)
        method.wrapper = MagicMock()
        x = SimpleNamespace(device=torch.device("xpu", 0))
        dispatch = SimpleNamespace(
            hidden_states=x, topk_output=(torch.rand(1, 2), torch.zeros(1, 2), None)
        )
        fake = _fake_device_module(sycl_queue=0x5EED)
        with (
            patch.object(torch, "get_device_module", return_value=fake),
            patch.object(torch.cuda, "current_stream", _cuda_runtime_forbidden),
        ):
            method.submit(layer=None, dispatch_output=dispatch)
            method.sync(x)
        self.assertEqual(method.wrapper.submit_forward.call_args.args[3], 0x5EED)
        self.assertEqual(method.wrapper.sync_forward.call_args.args[1], 0x5EED)


class TestKTBreakableGraph(CustomTestCase):
    def _apply(self, method, in_breakable_graph):
        dispatch = _dispatch_output()
        method._run_eager_into = MagicMock()
        method._forward_hybrid = MagicMock(
            side_effect=lambda layer, d: torch.zeros_like(d.hidden_states)
        )
        with patch.object(
            kt_ep_wrapper,
            "is_in_breakable_cuda_graph",
            return_value=in_breakable_graph,
        ):
            combine = method.apply(layer=None, dispatch_output=dispatch)
        return dispatch, combine

    def test_eager_break_where_host_callbacks_cannot_be_captured(self):
        method = _method(host_callbacks_capturable=False)
        dispatch, combine = self._apply(method, in_breakable_graph=True)
        method._forward_hybrid.assert_not_called()
        method._run_eager_into.assert_called_once()
        args = method._run_eager_into.call_args.args
        self.assertIs(args[1], dispatch.hidden_states)
        self.assertIs(args[2], dispatch.topk_output.topk_weights)
        self.assertIs(args[3], dispatch.topk_output.topk_ids)
        out = args[5]
        self.assertEqual(out.shape, dispatch.hidden_states.shape)
        self.assertIs(combine.hidden_states, out)

    def test_cuda_alike_keeps_the_step_inside_the_graph(self):
        method = _method(host_callbacks_capturable=True)
        self._apply(method, in_breakable_graph=True)
        method._run_eager_into.assert_not_called()
        method._forward_hybrid.assert_called_once()

    def test_no_break_outside_a_breakable_graph(self):
        method = _method(host_callbacks_capturable=False)
        self._apply(method, in_breakable_graph=False)
        method._run_eager_into.assert_not_called()
        method._forward_hybrid.assert_called_once()


if __name__ == "__main__":
    unittest.main()
