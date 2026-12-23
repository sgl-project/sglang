"""CPU unit tests for the NPU CUDA-graph backend's Python orchestration."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.npu.graph_runner import npu_cudagraph_backend as mod
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    EAGLEDraftCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def _device_module_stub():
    return SimpleNamespace(
        current_device=mock.Mock(return_value=3),
        synchronize=mock.Mock(),
        set_device=mock.Mock(),
        Event=mock.Mock(),
    )


def _make_backend(runner=None, *, attn_dp_enabled=False):
    # The backend holds its runner from construction (no bind hook): pass
    # a white-box runner to exercise a specific replay() branch.
    if runner is None:
        runner = SimpleNamespace(
            device_module=_device_module_stub(), enable_torch_compile=False
        )
    with (
        get_parallel().override(
            tp_group=SimpleNamespace(world_size=1, barrier=mock.Mock()),
            attn_dp_enabled=attn_dp_enabled,
        ),
        mock.patch.object(mod.TorchMemorySaverAdapter, "create", return_value=None),
    ):
        return mod.NPUCudaGraphBackend(runner), runner


def _make_eagle_draft_runner(
    architectures, speculative_num_steps=3, raw_bs=2, bs=4, index_topk=None
):
    # White-box instance: __new__ bypasses the heavy __init__; replay() and
    # _build_eagle_draft_update_payload read only the fields set below.
    # index_topk: is_deepseek_dsa requires arch match AND index_topk present
    # in the HF config, so a DSA mock must carry both.
    runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
    runner.device_module = _device_module_stub()
    runner.speculative_num_steps = speculative_num_steps
    runner.raw_bs = raw_bs
    runner.bs = bs
    runner.model_runner = SimpleNamespace(
        kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=architectures, index_topk=index_topk
            )
        ),
    )
    return runner


def _make_decode_runner(raw_bs=2, bs=2):
    # get_update_attr_name() dispatches on isinstance, so the decode branch
    # needs a real DecodeCudaGraphRunner (white-box, same __new__ trick).
    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.device_module = _device_module_stub()
    runner.raw_bs = raw_bs
    runner.bs = bs
    runner.captured_req_width = 1
    runner.model_runner = SimpleNamespace(
        kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        ),
        spec_algorithm=SimpleNamespace(
            is_dspark=mock.Mock(return_value=False),
            is_dflash=mock.Mock(return_value=False),
        ),
    )
    runner.capture_forward_mode = SimpleNamespace(
        is_target_verify=mock.Mock(return_value=False)
    )
    return runner


class TestNPUCudaGraphBackend(CustomTestCase):
    def test_only_first_replay_of_each_graph_waits_for_update(self):
        backend, _ = _make_backend()
        self.addCleanup(backend.cleanup)
        order = mock.Mock()
        first, second = ShapeKey(size=1), ShapeKey(size=2)
        for key in (first, second):
            backend._graphs[key] = mock.Mock(replay=order.replay)
            backend._outputs[key] = None

        with mock.patch.object(backend._update_executor, "submit", return_value=order):
            for key in (first, first, second):
                backend.replay_with_input_update(key, [1] * key.size, "seq_lens")

        self.assertEqual(
            order.mock_calls,
            [
                mock.call.result(),
                mock.call.replay(),  # first graph
                mock.call.replay(),
                mock.call.result(),  # same graph
                mock.call.result(),
                mock.call.replay(),  # new graph
            ],
        )

    def test_rebind_waits_on_the_next_graphs_update_stream(self):
        for dp_attention in (False, True):
            with self.subTest(dp_attention=dp_attention):
                backend, runner = _make_backend(attn_dp_enabled=dp_attention)
                self.addCleanup(backend.cleanup)
                first, second = ShapeKey(size=1), ShapeKey(size=2)
                first_graph, second_graph = mock.Mock(), mock.Mock()
                backend._graphs.update({first: first_graph, second: second_graph})
                backend._outputs.update({first: "first", second: "second"})
                first_done, second_done = mock.Mock(), mock.Mock()
                runner.device_module.Event.side_effect = [first_done, second_done]

                backend.replay_with_input_update(first, [256], "actual_seq_lengths_kv")
                first_done.record.assert_called_once_with()
                first_graph.graph_dispatch_mode.update_stream.wait_event.assert_not_called()

                order = mock.Mock()
                order.attach_mock(
                    second_graph.graph_dispatch_mode.update_stream.wait_event, "wait"
                )
                order.attach_mock(second_graph.update, "update")
                payload = [{"actual_seq_lengths_kv": [257, 1]}]
                output = backend.replay_with_input_update(
                    second, None, cpu_update_input=payload
                )

                self.assertEqual(
                    order.mock_calls,
                    [
                        mock.call.wait(first_done),
                        mock.call.update(cpu_update_input=payload),
                    ],
                )
                first_done.synchronize.assert_not_called()
                second_graph.replay.assert_called_once_with()
                second_done.record.assert_called_once_with()
                self.assertIs(backend._rebind_fence, second_done)
                self.assertEqual(output, "second")

    def test_rebind_keeps_host_fence_without_an_update_stream(self):
        backend, _ = _make_backend()
        graph = mock.Mock(spec=["update", "replay"])
        self.addCleanup(backend.cleanup)
        shape = ShapeKey(size=1)
        backend._graphs[shape] = graph
        backend._outputs[shape] = "output"
        previous = mock.Mock()
        backend._rebind_fence = previous

        def check_fence(*args, **kwargs):
            previous.synchronize.assert_called_once_with()

        graph.replay.side_effect = check_fence
        graph.update.side_effect = check_fence
        backend.replay_with_input_update(shape, [257], "actual_seq_lengths_kv")
        graph.update.assert_called_once_with(
            cpu_update_input=[{"actual_seq_lengths_kv": [257]}]
        )
        graph.replay.assert_called_once_with()

    def test_first_replay_and_stream_fence_across_graph_buckets(self):
        backend, runner = _make_backend()
        self.addCleanup(backend.cleanup)
        first, second = ShapeKey(size=1), ShapeKey(size=2)
        order = mock.Mock()
        first_graph, second_graph = mock.Mock(), mock.Mock()
        backend._graphs.update({first: first_graph, second: second_graph})
        backend._outputs.update({first: "first", second: "second"})
        first_done, second_done, third_done = mock.Mock(), mock.Mock(), mock.Mock()
        runner.device_module.Event.side_effect = [first_done, second_done, third_done]
        order.attach_mock(
            first_graph.graph_dispatch_mode.update_stream.wait_event, "wait_first"
        )
        order.attach_mock(
            second_graph.graph_dispatch_mode.update_stream.wait_event, "wait_second"
        )
        order.attach_mock(first_graph.update, "update_first")
        order.attach_mock(second_graph.update, "update_second")
        order.attach_mock(first_graph.replay, "replay_first")
        order.attach_mock(second_graph.replay, "replay_second")

        # Run the worker function synchronously to make the ordering of
        # graph submission and joining the host update deterministic.
        def submit(fn):
            fn()
            return SimpleNamespace(result=order.join)

        with mock.patch.object(backend._update_executor, "submit", side_effect=submit):
            backend.replay_with_input_update(first, [1], "seq_lens")
            backend.replay_with_input_update(second, [1, 2], "seq_lens")
            backend.replay_with_input_update(first, [3], "seq_lens")

        self.assertEqual(
            order.mock_calls,
            [
                mock.call.update_first(cpu_update_input=[{"seq_lens": [1]}]),
                mock.call.join(),
                mock.call.replay_first(),
                mock.call.wait_second(first_done),
                mock.call.update_second(cpu_update_input=[{"seq_lens": [1, 2]}]),
                mock.call.join(),
                mock.call.replay_second(),
                mock.call.wait_first(second_done),
                mock.call.update_first(cpu_update_input=[{"seq_lens": [3]}]),
                mock.call.replay_first(),
                mock.call.join(),
            ],
        )
        first_done.synchronize.assert_not_called()
        second_done.synchronize.assert_not_called()
        self.assertIs(backend._rebind_fence, third_done)

    def test_replay_update_converts_legacy_sequence_lengths_to_int32_tensor(self):
        backend, runner = _make_backend()
        graph = mock.Mock()
        shape_key = ShapeKey(size=2)
        backend._graphs[shape_key] = graph
        backend._outputs[shape_key] = "output"

        output = backend.replay_with_input_update(
            shape_key,
            seq_lens=[7, 9],
            attr_name="seq_lens",
            attr_type=torch.empty(0),
        )

        runner.device_module.set_device.assert_called_once_with(3)
        graph.replay.assert_called_once_with()
        update_input = graph.update.call_args.kwargs["cpu_update_input"]
        self.assertEqual(len(update_input), 1)
        self.assertEqual(set(update_input[0]), {"seq_lens"})
        self.assertEqual(update_input[0]["seq_lens"].dtype, torch.int32)
        self.assertTrue(torch.equal(update_input[0]["seq_lens"], torch.tensor([7, 9])))
        self.assertEqual(output, "output")

    def test_replay_eagle_draft_runner_builds_per_step_update_lists(self):
        # Derived property: one {attr: lens} dict per in-graph draft forward.
        # The kth forward reads KV lengths seq_len + k + 1 (its query's path
        # depth in the draft tree); padding rows carry 0 so attention skips
        # them. num_steps=3 means 2 in-graph forwards (the last loop round
        # only selects tokens), hence num_steps - 1 dicts.
        backend, _ = _make_backend(
            _make_eagle_draft_runner(
                architectures=["Qwen3MoeForCausalLM"],
                speculative_num_steps=3,
                raw_bs=2,
                bs=4,
            )
        )
        graph = mock.Mock()
        shape_key = ShapeKey(size=4)
        backend._graphs[shape_key] = graph
        backend._outputs[shape_key] = "output"

        output = backend.replay(
            shape_key, SimpleNamespace(seq_lens_cpu=torch.tensor([5, 3]))
        )

        self.assertEqual(output, "output")
        update_input = graph.update.call_args.kwargs["cpu_update_input"]
        self.assertEqual(
            update_input,
            [
                {"actual_seq_lengths_kv": [6, 4, 0, 0]},
                {"actual_seq_lengths_kv": [7, 5, 0, 0]},
            ],
        )
        graph.replay.assert_called_once_with()

    def test_replay_deepseek_dsa_bypasses_input_update(self):
        # DSA/DSV4 run a sync-free path: replay() must not rebind host
        # inputs (graph.update) and go straight to graph.replay().
        backend, _ = _make_backend(
            _make_eagle_draft_runner(
                architectures=["DeepseekV3ForCausalLM"], index_topk=8
            )
        )
        graph = mock.Mock()
        shape_key = ShapeKey(size=4)
        backend._graphs[shape_key] = graph
        backend._outputs[shape_key] = "output"

        output = backend.replay(shape_key, SimpleNamespace())

        self.assertEqual(output, "output")
        graph.update.assert_not_called()
        graph.replay.assert_called_once_with()

    def test_replay_decode_runner_uses_single_legacy_payload(self):
        # The merged call site must build the same payload the legacy
        # seq_lens/attr_name/attr_type=[] convention produced: one dict with
        # attr actual_seq_lengths_kv and the live seq_lens list.
        backend, _ = _make_backend(_make_decode_runner(raw_bs=2, bs=2))
        graph = mock.Mock()
        shape_key = ShapeKey(size=2)
        backend._graphs[shape_key] = graph
        backend._outputs[shape_key] = "output"

        output = backend.replay(
            shape_key,
            SimpleNamespace(
                forward_mode=SimpleNamespace(
                    is_target_verify=mock.Mock(return_value=False),
                    is_idle=mock.Mock(return_value=False),
                ),
                seq_lens_cpu=torch.tensor([5, 3]),
            ),
        )

        self.assertEqual(output, "output")
        update_input = graph.update.call_args.kwargs["cpu_update_input"]
        self.assertEqual(update_input, [{"actual_seq_lengths_kv": [5, 3]}])
        graph.replay.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
