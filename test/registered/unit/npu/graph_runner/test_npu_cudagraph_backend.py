"""CPU unit tests for the NPU CUDA-graph backend's Python orchestration."""

import sys
import unittest
from concurrent.futures import Future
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


def _make_backend(runner=None, *, pingpong=False, async_update=False):
    # The backend holds its runner from construction (no bind hook): pass
    # a white-box runner to exercise a specific replay() branch.
    if runner is None:
        runner = SimpleNamespace(
            device_module=_device_module_stub(), enable_torch_compile=False
        )
    with (
        get_parallel().override(
            tp_group=SimpleNamespace(world_size=1, barrier=mock.Mock())
        ),
        mock.patch.object(mod.TorchMemorySaverAdapter, "create", return_value=None),
        mock.patch.object(
            mod.envs.SGLANG_NPU_GRAPH_PINGPONG, "get", return_value=pingpong
        ),
        mock.patch.object(
            mod.envs.SGLANG_NPU_GRAPH_ASYNC_UPDATE, "get", return_value=async_update
        ),
    ):
        return mod.NPUCudaGraphBackend(runner), runner


def _register_entry(backend, shape_key, *slots):
    entry = mod._GraphEntry([mod._GraphSlot(*slot) for slot in slots])
    backend._entries[shape_key] = entry
    return entry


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
    def test_replay_update_converts_legacy_sequence_lengths_to_int32_tensor(self):
        backend, runner = _make_backend()
        graph = mock.Mock()
        shape_key = ShapeKey(size=2)
        _register_entry(backend, shape_key, (graph, "output"))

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
        _register_entry(backend, shape_key, (graph, "output"))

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
        _register_entry(backend, shape_key, (graph, "output"))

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
        _register_entry(backend, shape_key, (graph, "output"))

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

    def test_async_update_requires_pingpong(self):
        for pingpong in (False, True):
            for async_update in (False, True):
                with self.subTest(pingpong=pingpong, async_update=async_update):
                    backend, _ = _make_backend(
                        pingpong=pingpong, async_update=async_update
                    )
                    self.assertEqual(
                        backend._async_update_enabled, pingpong and async_update
                    )
                    backend.cleanup()

    def test_capture_shares_pool_and_retains_each_output(self):
        for count in (1, 2):
            graphs = [mock.Mock() for _ in range(count)]
            outputs = [object() for _ in range(count)]
            fake_npu = SimpleNamespace(
                NPUGraph=mock.Mock(side_effect=graphs),
                graph=mock.Mock(side_effect=lambda *a, **kw: mod.empty_context()),
            )
            with (
                self.subTest(slots=count),
                mock.patch.dict(sys.modules, {"torch_npu": SimpleNamespace()}),
                mock.patch.object(torch, "npu", fake_npu, create=True),
            ):
                backend, _ = _make_backend(_make_decode_runner(), pingpong=count == 2)
                backend._pool = ("shared-pool", 0)
                key = ShapeKey(size=4)
                forward = mock.Mock(side_effect=[None, None, *outputs])
                post_warmup = mock.Mock()
                backend._capture_one(key, forward, post_warmup_hook=post_warmup)
                slots = backend._entries[key].slots
                self.assertEqual([s.graph for s in slots], graphs)
                self.assertEqual([s.output for s in slots], outputs)
                self.assertEqual(
                    [c.kwargs["pool"] for c in fake_npu.graph.call_args_list],
                    [backend._pool] * count,
                )
                # Two warmups and one reset between successive captures.
                self.assertEqual(post_warmup.call_count, count + 1)
                backend.cleanup()

    def test_interleaved_shapes_wait_only_on_slot_reuse(self):
        a, b = ShapeKey(size=4), ShapeKey(size=8)
        # Each step lists the shape, expected slot, and prior step to wait on.
        for count, steps in (
            (1, [(a, 0, None), (b, 0, 0), (a, 0, 1)]),  # legacy global fence
            (
                2,
                [
                    (a, 0, None),
                    (b, 0, None),
                    (a, 1, None),
                    (a, 0, 0),
                    (b, 1, None),
                    (b, 0, 1),
                    (a, 1, 2),
                ],
            ),
        ):
            with self.subTest(slots=count):
                backend, runner = _make_backend(pingpong=count == 2)
                for key in (a, b):
                    _register_entry(
                        backend, key, *((mock.Mock(), (key, i)) for i in range(count))
                    )
                events = [mock.Mock() for _ in steps]
                runner.device_module.Event.side_effect = events
                waited = []
                for i, event in enumerate(events):
                    event.synchronize.side_effect = lambda i=i: waited.append(i)
                for i, (key, index, prior) in enumerate(steps):
                    waited.clear()
                    output = backend.replay_with_input_update(key, [i], attr_name="k")
                    self.assertEqual(output, (key, index))
                    self.assertEqual(waited, [] if prior is None else [prior])
                    events[i].record.assert_called_once_with()
                    backend._entries[key].slots[index].graph.replay.assert_called()
                backend.cleanup()

    def test_pingpong_async_update_defers_future_until_slot_reuse_and_cleanup(self):
        import threading

        backend, _ = _make_backend(pingpong=True, async_update=True)

        gate = threading.Event()
        completed = []

        def slow_update(cpu_update_input):
            gate.wait(timeout=2.0)
            completed.append(cpu_update_input)

        g0 = SimpleNamespace(update=slow_update, replay=mock.Mock())
        g1 = SimpleNamespace(update=mock.Mock(), replay=mock.Mock())
        shape_key = ShapeKey(size=2)
        entry = _register_entry(backend, shape_key, (g0, "out0"), (g1, "out1"))

        # Step 0 must return immediately without waiting for gate to be set.
        out0 = backend.replay_with_input_update(
            shape_key, [1], attr_name="k", attr_type=[]
        )
        self.assertEqual(out0, "out0")
        self.assertIn(entry.slots[0], backend._pending_updates)
        self.assertEqual(completed, [])

        # Release gate; cleanup must drain pending futures cleanly.
        gate.set()
        backend.cleanup()
        self.assertEqual(completed, [[{"k": [1]}]])
        self.assertEqual(backend._pending_updates, {})

    def test_async_update_waits_for_unfinished_future_on_slot_reuse(self):
        executor = mock.Mock()
        with mock.patch.object(mod, "ThreadPoolExecutor", return_value=executor):
            backend, runner = _make_backend(pingpong=True, async_update=True)

        key = ShapeKey(size=4)
        entry = _register_entry(
            backend, key, (mock.Mock(), "out0"), (mock.Mock(), "out1")
        )
        futures = [mock.Mock(spec=Future) for _ in range(3)]
        for future in futures:
            future.done.return_value = False
        executor.submit.side_effect = futures
        events = [mock.Mock() for _ in range(3)]
        runner.device_module.Event.side_effect = events
        order = mock.Mock()
        order.attach_mock(futures[0].result, "wait")
        order.attach_mock(events[0].synchronize, "sync")
        order.attach_mock(entry.slots[0].graph.replay, "replay")
        for i in range(2):
            backend.replay_with_input_update(key, [i], attr_name="k")
        futures[0].result.assert_not_called()
        order.reset_mock()
        backend.replay_with_input_update(key, [2], attr_name="k")
        self.assertEqual(
            order.mock_calls, [mock.call.wait(), mock.call.sync(), mock.call.replay()]
        )
        futures[1].result.assert_not_called()
        backend.cleanup()
        for future in futures:
            future.result.assert_called_once_with()

    def test_cleanup_drains_all_futures_clears_resources_and_raises_first_error(self):
        executor = mock.Mock()
        with mock.patch.object(mod, "ThreadPoolExecutor", return_value=executor):
            backend, _ = _make_backend()

        first_err = RuntimeError("first update failure")
        second_err = ValueError("second update failure")
        fut1 = mock.Mock(result=mock.Mock(side_effect=first_err))
        fut2 = mock.Mock(result=mock.Mock(side_effect=second_err))
        rebind_fence = mock.Mock()
        slot_fence = mock.Mock()
        entry = _register_entry(
            backend,
            ShapeKey(size=2),
            (mock.Mock(), "out-a", slot_fence),
            (mock.Mock(), "out-b"),
        )
        slot_a, slot_b = entry.slots
        backend._pending_updates[slot_a] = fut1
        backend._pending_updates[slot_b] = fut2
        backend._rebind_fence = rebind_fence
        backend._pool = ("pool", 0)

        with self.assertRaises(RuntimeError) as ctx:
            backend.cleanup()

        self.assertIs(ctx.exception, first_err)
        fut1.result.assert_called_once_with()
        fut2.result.assert_called_once_with()
        executor.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        rebind_fence.synchronize.assert_called_once_with()
        slot_fence.synchronize.assert_called_once_with()
        self.assertEqual(backend._pending_updates, {})
        self.assertIsNone(backend._rebind_fence)
        self.assertEqual(backend._entries, {})
        self.assertIsNone(backend._pool)
        self.assertIsNone(backend._decode_runner)
        backend.cleanup()  # No failed future should be observed twice.

    def test_async_update_failure_surfaces_after_batch_shrinks(self):
        target = ShapeKey(size=1)
        for direct in (False, True):
            runner = _make_decode_runner()
            runner.attn_backend = SimpleNamespace(needs_cpu_seq_lens=not direct)
            with (
                self.subTest(direct=direct),
                mock.patch.object(mod, "ThreadPoolExecutor") as executor,
            ):
                backend, _ = _make_backend(runner, pingpong=True, async_update=True)
                unfinished, failed = Future(), Future()
                failed.set_exception(RuntimeError("prior async update failed"))
                unfinished_slot = mod._GraphSlot(mock.Mock(), "u")
                failed_slot = mod._GraphSlot(mock.Mock(), "f")
                backend._pending_updates[unfinished_slot] = unfinished
                backend._pending_updates[failed_slot] = failed
                graph = mock.Mock()
                if direct:
                    _register_entry(backend, target, (graph, "out"))
                else:
                    _register_entry(
                        backend, target, (graph, "out"), (mock.Mock(), "other")
                    )

                # Fail deterministically rather than hanging if replay waits.
                with (
                    mock.patch.object(
                        unfinished,
                        "result",
                        side_effect=AssertionError("unexpected wait"),
                    ),
                    self.assertRaisesRegex(RuntimeError, "prior async update failed"),
                ):
                    if direct:
                        backend.replay(target, SimpleNamespace())
                    else:
                        backend.replay_with_input_update(target, [1], attr_name="k")
                executor.return_value.submit.assert_not_called()
                graph.replay.assert_not_called()
                self.assertEqual(
                    backend._pending_updates, {unfinished_slot: unfinished}
                )
                unfinished.set_result(None)
                backend.cleanup()

    def test_multi_layer_draft_extend_still_requires_host_lengths(self):
        from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
            MultiLayerEagleDraftExtendCudaGraphRunner,
        )

        runner = mock.Mock(spec=MultiLayerEagleDraftExtendCudaGraphRunner)
        runner.device_module = _device_module_stub()
        runner.attn_backend = SimpleNamespace(needs_cpu_seq_lens=False)
        backend, _ = _make_backend(runner, pingpong=True)
        self.assertTrue(backend._needs_host_update())
        with self.assertRaisesRegex(ValueError, "CPU sequence lengths"):
            backend.replay(ShapeKey(size=1), SimpleNamespace(seq_lens_cpu=None))
        backend.cleanup()

    def test_pingpong_skips_second_capture_without_host_update(self):
        dsa_runner = _make_eagle_draft_runner(
            architectures=["DeepseekV3ForCausalLM"], index_topk=8
        )

        qfa_runner = _make_decode_runner()
        qfa_runner.attn_backend = SimpleNamespace(
            needs_cpu_seq_lens=True,
            full_attn_backend=SimpleNamespace(use_quant_flash_attn=True),
        )

        no_cpu_seq_lens_runner = _make_decode_runner()
        no_cpu_seq_lens_runner.attn_backend = SimpleNamespace(needs_cpu_seq_lens=False)

        for label, runner in (
            ("dsa", dsa_runner),
            ("v4", _make_eagle_draft_runner(["DeepseekV4ForCausalLM"])),
            ("qfa", qfa_runner),
            ("needs_cpu_seq_lens_false", no_cpu_seq_lens_runner),
        ):
            graph = mock.Mock()
            fake_npu = SimpleNamespace(
                NPUGraph=mock.Mock(return_value=graph),
                graph=lambda graph, **kwargs: mod.empty_context(),
            )
            with (
                self.subTest(case=label),
                mock.patch.dict(sys.modules, {"torch_npu": SimpleNamespace()}),
                mock.patch.object(torch, "npu", fake_npu, create=True),
            ):
                backend, _ = _make_backend(runner, pingpong=True)
                key = ShapeKey(size=4)
                forward = mock.Mock(side_effect=[None, None, "out"])
                backend._capture_one(key, forward)
                fake_npu.NPUGraph.assert_called_once_with()
                entry = backend._entries[key]
                self.assertEqual(len(entry.slots), 1)
                self.assertIs(entry.slots[0].graph, graph)
                self.assertEqual(entry.slots[0].output, "out")
                self.assertEqual(entry.cursor, 0)
                self.assertEqual(backend.replay(key, SimpleNamespace()), "out")
                graph.update.assert_not_called()
                graph.replay.assert_called_once_with()
                backend.cleanup()


if __name__ == "__main__":
    unittest.main()
