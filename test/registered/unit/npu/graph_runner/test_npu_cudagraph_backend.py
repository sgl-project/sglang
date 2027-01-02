"""CPU unit tests for the NPU CUDA-graph backend's Python orchestration."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.graph_runner import npu_cudagraph_backend as mod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    _target_graph_pool_scope,
)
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
        graph_pool_handle=object,
        Event=mock.Mock(),
    )


def _make_backend(runner=None):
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
        modelslim_cache_layout=None,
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
        modelslim_cache_layout=None,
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


class TestDSparkGraphPool(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.stream = object()
        self.target = self._backend(False)
        self.draft = self._backend(True)
        draft_runner = self.draft._decode_runner
        draft_runner.stream = self.stream
        draft_runner.backend = self.draft
        draft_runner.model_runner.decode_cuda_graph_runner = draft_runner
        with self.draft.capture_session(self.stream):
            pass

    def _pool_scope(self, target, verify_mode="static"):
        return (
            _target_graph_pool_scope(
                device="npu",
                capture_decode_cuda_graph=True,
                verify_mode=verify_mode,
                draft_model_runner=self.draft._decode_runner.model_runner,
                target_model_runner=target._decode_runner.model_runner,
            )
            or nullcontext()
        )

    def _backend(self, is_draft):
        runner = SimpleNamespace(
            device_module=_device_module_stub(),
            model_runner=SimpleNamespace(is_draft_worker=is_draft),
            capture_forward_mode=ForwardMode.TARGET_VERIFY,
        )
        backend, _ = _make_backend(runner)
        backend._memory_saver_adapter = mod.TorchMemorySaverAdapter.create(enable=False)
        self.addCleanup(backend.cleanup)
        return backend

    def test_scoped_pair_and_replay_order(self):
        other = self._backend(False)
        with (
            envs.SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL.override(True),
            self._pool_scope(self.target),
            self.target.capture_session(self.stream),
            other.capture_session(self.stream),
        ):
            self.assertIs(self.draft._pool, self.target._pool)
            self.assertIsNot(other._pool, self.target._pool)
        self.assertIsNone(get_forward().npu_dspark_graph_pair)
        self.assertIsNotNone(self.target._replay_order)
        self.assertIs(self.draft._replay_order, self.target._replay_order)

        # A stream switch must order both directions, including the next step.
        waits = []
        draft_stream = SimpleNamespace(wait_stream=lambda s: waits.append(("D", s)))
        target_stream = SimpleNamespace(wait_stream=lambda s: waits.append(("T", s)))
        self.draft._device_module.current_stream = lambda: draft_stream
        self.target._device_module.current_stream = lambda: target_stream
        for backend in (self.draft, self.target, self.target, self.draft):
            with backend.replay_session():
                pass
        self.assertEqual(waits, [("T", draft_stream), ("D", target_stream)])

    def test_disabled_or_incompatible_capture_keeps_private_pool(self):
        for case in (
            "disabled",
            "compact",
            "mid_fold",
            "device",
            "stream",
            "memory_saver",
        ):
            target = self._backend(False)
            verify_mode = "compact" if case == "compact" else "static"
            if case == "device":
                target._device_id += 1
            if case == "memory_saver":
                target._memory_saver_adapter = SimpleNamespace(enabled=True)
            with (
                self.subTest(case=case),
                envs.SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL.override(case != "disabled"),
                envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.override(case == "mid_fold"),
                self._pool_scope(target, verify_mode),
                target.capture_session(object() if case == "stream" else self.stream),
            ):
                self.assertIsNot(target._pool, self.draft._pool)

    def test_failed_capture_does_not_publish_pool_to_retry(self):
        """A retry on another stream must not reuse a failed capture's shared pool."""
        key = ShapeKey(size=2)
        with (
            mock.patch.dict("sys.modules", torch_npu=mock.Mock()),
            mock.patch.object(torch, "npu", create=True),
            envs.SGLANG_NPU_SHARE_DSPARK_GRAPH_POOL.override(True),
            self.assertRaisesRegex(RuntimeError, "capture failed"),
            self._pool_scope(self.target),
            self.target.capture_session(self.stream),
        ):
            self.assertIs(self.draft._pool, self.target._pool)
            self.target.capture_one(key, lambda: "partial")
            self.assertTrue(self.target.can_run(None, key))
            raise RuntimeError("capture failed")
        self.assertIsNone(get_forward().npu_dspark_graph_pair)
        self.assertIsNone(self.target._capture_stream)
        self.assertIsNone(self.target._pool)
        self.assertIsNone(self.target._replay_order)
        self.assertIsNone(self.draft._replay_order)
        self.assertFalse(self.target.can_run(None, key))
        self.assertNotIn(key, self.target._outputs)

        with self.target.capture_session(object()):
            self.assertIsNotNone(self.target._pool)
            self.assertIsNot(self.draft._pool, self.target._pool)
        self.assertIsNone(self.target._replay_order)
        self.assertIsNone(self.draft._replay_order)


class TestNPUCudaGraphBackend(CustomTestCase):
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

    def _capture_backend(self):
        runner = SimpleNamespace(
            device_module=_device_module_stub(),
            enable_torch_compile=False,
            model_runner=SimpleNamespace(is_draft_worker=False),
        )
        return _make_backend(runner)

    def test_subsequent_capture_shapes_run_single_warmup(self):
        backend, _ = self._capture_backend()
        forward_fn = mock.Mock(return_value="out")
        post_warmup_hook = mock.Mock()
        first_key = ShapeKey(size=4)
        second_key = ShapeKey(size=2)

        with (
            mock.patch.dict("sys.modules", torch_npu=mock.Mock()),
            mock.patch.object(torch, "npu", create=True),
        ):
            backend.capture_one(
                first_key, forward_fn, post_warmup_hook=post_warmup_hook
            )
            # First shape: 2 warmups + 1 capture.
            self.assertEqual(forward_fn.call_count, 3)
            self.assertEqual(post_warmup_hook.call_count, 2)
            self.assertTrue(backend._has_warmed_up)
            self.assertTrue(backend.can_run(None, first_key))
            self.assertEqual(backend._outputs[first_key], "out")

            forward_fn.reset_mock()
            post_warmup_hook.reset_mock()
            backend.capture_one(
                second_key, forward_fn, post_warmup_hook=post_warmup_hook
            )
            # Subsequent shape: 1 warmup + 1 capture.
            self.assertEqual(forward_fn.call_count, 2)
            self.assertEqual(post_warmup_hook.call_count, 1)
            self.assertTrue(backend.can_run(None, second_key))
            self.assertEqual(backend._outputs[second_key], "out")

    def test_compiled_capture_keeps_two_warmups_and_restores_flag(self):
        backend, _ = self._capture_backend()
        forward_fn = mock.Mock(return_value="out")
        model = SimpleNamespace(forward=forward_fn)

        with (
            mock.patch.dict("sys.modules", torch_npu=mock.Mock()),
            mock.patch.object(torch, "npu", create=True),
            mock.patch.object(mod, "get_compiler_backend", return_value="eager"),
            mock.patch.object(torch, "compile", return_value=forward_fn),
        ):
            # Warm up once with an uncompiled shape first.
            backend.capture_one(ShapeKey(size=8), forward_fn)
            self.assertTrue(backend._has_warmed_up)

            forward_fn.reset_mock()
            with backend.prepare_capture_forward(model, enable_compile=True):
                backend.capture_one(ShapeKey(size=4), forward_fn)
            # Compiled capture must still run 2 warmups + 1 capture.
            self.assertEqual(forward_fn.call_count, 3)
            self.assertFalse(backend._capturing_compiled_forward)

            forward_fn.reset_mock()
            backend.capture_one(ShapeKey(size=2), forward_fn)
            # After exiting compiled scope, subsequent eager capture uses 1 warmup + 1 capture.
            self.assertEqual(forward_fn.call_count, 2)

    def test_cleanup_resets_warmup_state(self):
        backend, _ = self._capture_backend()
        forward_fn = mock.Mock(return_value="out")

        with (
            mock.patch.dict("sys.modules", torch_npu=mock.Mock()),
            mock.patch.object(torch, "npu", create=True),
        ):
            backend.capture_one(ShapeKey(size=4), forward_fn)
            self.assertTrue(backend._has_warmed_up)

            backend.cleanup()
            self.assertFalse(backend._has_warmed_up)
            self.assertEqual(backend._num_warmups_before_capture(), 2)


if __name__ == "__main__":
    unittest.main()
