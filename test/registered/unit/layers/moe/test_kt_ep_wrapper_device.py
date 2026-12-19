"""The KTransformers CPU-expert wrapper drives kt-kernel without CUDA-only calls.

On XPU the stream handed to kt-kernel is the stream's sycl::queue, and inside a breakable graph
the hybrid MoE step runs as an eager break, because XPU graphs cannot record its host callbacks.
With SGLANG_KT_GPU_INITIATED_MAX_TOKENS set, small XPU steps hand the CPU experts over through
kt-kernel's mailbox instead, which records into any graph. With adaptive placement kt-kernel
holds every expert and both sides take their ids from the placement engine.
"""

import sys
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
    method.gi_max_tokens = 0
    method.gi_max_polls = 1000
    method.gi_mailbox = None
    method.placement_enabled = False
    method.placement = None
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

    def test_adaptive_placement_breaks_even_where_host_callbacks_are_captured(self):
        """A captured step would replay the slot tables of capture time; the engine's routing
        must run eagerly at every replay on every platform."""
        method = _method(host_callbacks_capturable=True)
        method.placement = MagicMock()
        self._apply(method, in_breakable_graph=True)
        method._forward_hybrid.assert_not_called()
        method._run_eager_into.assert_called_once()

    def test_no_break_outside_a_breakable_graph(self):
        method = _method(host_callbacks_capturable=False)
        self._apply(method, in_breakable_graph=False)
        method._run_eager_into.assert_not_called()
        method._forward_hybrid.assert_called_once()


class TestKTAdaptivePlacementHooks(CustomTestCase):
    def test_each_side_gets_its_ids_from_the_engine(self):
        """The CPU must get the engine's CPU ids, not the routed ids (it would compute the GPU's
        pairs again), and the GPU its slot ids; the routed ids stay as they are."""
        method = _method(host_callbacks_capturable=False)
        method.kt_config = SimpleNamespace(layer_idx=5)
        routed = torch.tensor([[0, 3], [1, 2], [3, 0]])
        dispatch = _dispatch_output(tokens=3, hidden=8, top_k=2)
        dispatch = dispatch._replace(
            topk_output=dispatch.topk_output._replace(topk_ids=routed)
        )
        gpu_ids = torch.tensor([[1, -1], [-1, 0], [-1, 1]])
        cpu_ids = torch.tensor([[-1, 3], [1, -1], [3, -1]])
        method.placement = MagicMock()
        method.placement.route.return_value = (gpu_ids, cpu_ids)
        method.wrapper = MagicMock()
        method.wrapper.sync_forward.side_effect = lambda x, stream: torch.zeros_like(x)
        gpu_seen = []

        def gpu_apply(layer, d):
            gpu_seen.append(d.topk_output.topk_ids)
            return SimpleNamespace(hidden_states=torch.zeros_like(d.hidden_states))

        method.gpu_method = SimpleNamespace(apply=gpu_apply)
        with patch.object(kt_ep_wrapper, "_current_stream_handle", return_value=0):
            method._forward_hybrid(None, dispatch)
        self.assertEqual(method.placement.route.call_args.args[0], 5)
        self.assertIs(method.placement.route.call_args.args[1], routed)
        self.assertIs(method.wrapper.submit_forward.call_args.args[1], cpu_ids)
        self.assertEqual(gpu_seen, [gpu_ids])
        self.assertEqual(routed.tolist(), [[0, 3], [1, 2], [3, 0]])

    def test_kt_kernel_holds_every_expert_with_adaptive_placement(self):
        """kt-kernel skips the experts its mask marks as the GPU's; the engine routes any expert
        to the CPU, so with it the mask must be all false."""
        cases = ((False, [True, True, False, False]), (True, [False] * 4))
        for placement_enabled, expected in cases:
            with self.subTest(placement_enabled=placement_enabled):
                method = _method(host_callbacks_capturable=False)
                method.placement_enabled = placement_enabled
                method.num_gpu_experts = 2
                method.gpu_method = MagicMock()
                method.kt_config = SimpleNamespace(
                    layer_idx=0,
                    max_deferred_experts_per_token=None,
                    num_layers=None,
                    cpuinfer_threads=1,
                    threadpool_count=1,
                    weight_path="ckpt",
                    chunked_prefill_size=8,
                    method="BF16",
                )
                layer = SimpleNamespace(
                    top_k=2, intermediate_size_per_partition=4, moe_tp_size=1
                )
                with patch.object(kt_ep_wrapper, "KTMoEWrapper", create=True) as kt:
                    method.create_weights(
                        layer,
                        num_experts=4,
                        hidden_size=8,
                        intermediate_size_per_partition=4,
                        params_dtype=torch.bfloat16,
                    )
                mask = kt.call_args.kwargs["gpu_experts_mask"]
                self.assertEqual(mask.tolist(), expected)


def _fake_tensor(device: str, dtype: torch.dtype, tokens: int, hidden: int = 8):
    # Stands in for an XPU tensor on CPU-only runners: _use_gpu_initiated reads only these.
    return SimpleNamespace(
        device=torch.device(device),
        dtype=dtype,
        shape=(tokens, hidden),
        numel=lambda: tokens * hidden,
    )


def _mask_cpu_expert_ids(topk_ids, num_gpu_experts):
    # mask_cpu_expert_ids without torch.compile, so the test does not compile on CPU runners.
    topk_ids[topk_ids >= num_gpu_experts] = -1
    return topk_ids


class _FakeMailbox:
    """Records kt_xpu_mailbox calls; dispatch snapshots the ids it was handed."""

    def __init__(self):
        self.calls = []
        self.dispatched_ids = None

    def create(self, queue, max_tokens, hidden, top_k):
        self.calls.append(("create", queue, max_tokens, hidden, top_k))
        return 7

    def register_layer(self, box, layer_id, fn, obj):
        self.calls.append(("register_layer", box, layer_id, fn, obj))

    def dispatch(self, queue, box, layer_id, x, ids, ids_bits, weights, n):
        self.calls.append(("dispatch", queue, box, layer_id, ids_bits, n))
        self.dispatched_ids = self._ids.clone()

    def combine(self, queue, box, y, n, max_polls):
        self.calls.append(("combine", queue, box, y, n, max_polls))


class TestKTGpuInitiated(CustomTestCase):
    def _gi_method(self, max_tokens=4, tp_rank=0):
        method = _method(host_callbacks_capturable=False)
        method.gi_max_tokens = max_tokens
        method.tp_rank = tp_rank
        method.wrapper = MagicMock()
        return method

    def _dispatch(self, x):
        return SimpleNamespace(
            hidden_states=x, hidden_states_scale=None, hidden_states_pre_quant=None
        )

    def test_taken_only_for_small_bf16_xpu_steps_on_rank_0(self):
        method = self._gi_method(max_tokens=4)
        use = lambda m, x: m._use_gpu_initiated(self._dispatch(x))  # noqa: E731
        self.assertTrue(use(method, _fake_tensor("xpu", torch.bfloat16, 4)))
        self.assertFalse(use(method, _fake_tensor("xpu", torch.bfloat16, 5)))
        self.assertFalse(use(method, _fake_tensor("xpu", torch.float16, 1)))
        self.assertFalse(use(method, _fake_tensor("cuda", torch.bfloat16, 1)))
        self.assertFalse(
            use(self._gi_method(max_tokens=0), _fake_tensor("xpu", torch.bfloat16, 1))
        )
        self.assertFalse(
            use(self._gi_method(tp_rank=1), _fake_tensor("xpu", torch.bfloat16, 1))
        )
        method.wrapper = None
        self.assertFalse(use(method, _fake_tensor("xpu", torch.bfloat16, 1)))

    def test_apply_keeps_the_mailbox_step_inside_a_breakable_graph(self):
        method = _method(host_callbacks_capturable=False)
        method._use_gpu_initiated = lambda d: True
        method._forward_gpu_initiated = MagicMock(
            side_effect=lambda layer, d: torch.zeros_like(d.hidden_states)
        )
        method._run_eager_into = MagicMock()
        method._forward_hybrid = MagicMock()
        with patch.object(
            kt_ep_wrapper, "is_in_breakable_cuda_graph", return_value=True
        ):
            method.apply(layer=None, dispatch_output=_dispatch_output())
        method._forward_gpu_initiated.assert_called_once()
        method._run_eager_into.assert_not_called()
        method._forward_hybrid.assert_not_called()

    def test_forward_hands_the_cpu_experts_unmasked_ids(self):
        method = self._gi_method(max_tokens=4)
        method.num_gpu_experts = 2
        method.kt_config = SimpleNamespace(layer_idx=3)
        method.wrapper.moe.forward_entry.return_value = (0xF00, 0xB0B)
        gpu_ids = []

        def gpu_apply(layer, d):
            gpu_ids.append(d.topk_output.topk_ids.clone())
            return SimpleNamespace(hidden_states=torch.ones_like(d.hidden_states))

        method.gpu_method = SimpleNamespace(apply=gpu_apply)
        box = _FakeMailbox()
        fake_kt = SimpleNamespace(kt_xpu_mailbox=box)
        for _ in range(2):
            dispatch = _dispatch_output(tokens=3, hidden=8, top_k=2)
            dispatch = dispatch._replace(
                hidden_states=dispatch.hidden_states.bfloat16()
            )
            ids = torch.tensor([[0, 3], [1, 2], [3, 0]])
            dispatch = dispatch._replace(
                topk_output=dispatch.topk_output._replace(topk_ids=ids)
            )
            box._ids = ids
            with (
                patch.dict(sys.modules, {"kt_kernel": fake_kt}),
                patch.object(
                    kt_ep_wrapper, "_current_stream_handle", return_value=0x5EED
                ),
                patch.object(
                    kt_ep_wrapper, "mask_cpu_expert_ids", _mask_cpu_expert_ids
                ),
            ):
                out = method._forward_gpu_initiated(None, dispatch)
            self.assertTrue(
                torch.equal(box.dispatched_ids, torch.tensor([[0, 3], [1, 2], [3, 0]]))
            )
            self.assertTrue(
                torch.equal(gpu_ids[-1], torch.tensor([[0, -1], [1, -1], [-1, 0]]))
            )
            self.assertEqual(out.dtype, torch.bfloat16)
        names = [c[0] for c in box.calls]
        self.assertEqual(
            names,
            ["create", "register_layer", "dispatch", "combine", "dispatch", "combine"],
        )
        self.assertEqual(box.calls[0], ("create", 0x5EED, 4, 8, 2))
        self.assertEqual(box.calls[1], ("register_layer", 7, 3, 0xF00, 0xB0B))
        self.assertEqual(box.calls[2], ("dispatch", 0x5EED, 7, 3, 64, 3))
        self.assertEqual(box.calls[5][4:], (3, 1000))
        self.assertEqual(box.calls[5][3], out.data_ptr())


if __name__ == "__main__":
    unittest.main()
