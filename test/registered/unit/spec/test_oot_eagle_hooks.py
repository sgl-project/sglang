import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.speculative import spec_tree
from sglang.srt.arg_groups.speculative_hook import _check_oot_speculative_algorithm
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.speculative import eagle_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
WORKER_MODULE = "sglang.srt.speculative.eagle_worker_v2"
DEVICE_FLAGS = ("_is_cuda", "_is_hip", "_is_musa", "_is_cpu", "_is_npu", "_is_xpu")


def _platform(
    *,
    out_of_tree: bool = True,
    supported: bool = True,
    worker_cls=None,
    graph: bool = True,
) -> Mock:
    platform = Mock(spec=SRTPlatform)
    platform.capabilities = PlatformCapabilities(graph_capture=graph)
    platform.device_name = "custom"
    platform.is_out_of_tree.return_value = out_of_tree
    platform.supports_speculative_algorithm.return_value = supported
    platform.get_speculative_worker_cls.return_value = worker_cls
    return platform


class TestOOTEagleAlgorithmGate(CustomTestCase):
    def test_unsupported_out_of_tree_platform_is_rejected(self):
        with patch(f"{HOOK_MODULE}.current_platform", _platform(supported=False)):
            with self.assertRaisesRegex(ValueError, "EAGLE speculative decoding"):
                _check_oot_speculative_algorithm(algorithm="EAGLE", device="custom")


class TestOOTSpecGraphRunnerSelection(CustomTestCase):
    def _select(self, platform: Mock, oot_runner_cls):
        def builtin():
            raise KeyError("custom")  # an OOT device is not a key of the maps

        with patch.object(eagle_worker_v2, "current_platform", platform):
            return eagle_worker_v2._select_spec_graph_runner_cls(
                builtin_runner_cls=builtin, oot_runner_cls=oot_runner_cls
            )

    def test_out_of_tree_draft_graphs_come_from_the_platform(self):
        """An OOT device name used to index the device-keyed runner maps (KeyError)."""
        platform = _platform()
        runners = {
            phase: Mock(name=phase) for phase in ("draft_decode", "draft_extend")
        }
        platform.get_speculative_graph_runner_cls.side_effect = (
            lambda algorithm, phase: runners[phase]
        )
        worker = SimpleNamespace(
            speculative_algorithm=SpeculativeAlgorithm.EAGLE,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            topk=1,
            target_worker=SimpleNamespace(device="custom"),
            draft_runner=None,
            device="custom",
            gpu_id=0,
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            _specialized_graph_memory_usage={},
            _specialized_graph_time_usage={},
        )
        decode_cfg = SimpleNamespace(backend="custom")
        exec_cfg = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode_cfg))
        )
        with contextlib.ExitStack() as stack:
            for flag in DEVICE_FLAGS:
                stack.enter_context(patch.object(eagle_worker_v2, flag, False))
            for name, value in (
                ("current_platform", platform),
                ("check_cuda_graph_backend", lambda *args: False),
                ("get_model", lambda: SimpleNamespace(model_impl="auto")),
                ("get_exec", lambda: exec_cfg),
                ("get_batch_sizes_to_capture", lambda runner: ([1], None)),
                ("get_available_gpu_memory", lambda *args: 0.0),
            ):
                stack.enter_context(patch.object(eagle_worker_v2, name, value))
            eagle_worker_v2.EagleDraftWorker._capture_cuda_graphs(worker)
        for phase, runner in runners.items():
            runner.assert_called_once_with(worker)
        self.assertIs(worker.cuda_graph_runner, runners["draft_decode"].return_value)
        self.assertIs(
            worker.cuda_graph_runner_for_draft_extend,
            runners["draft_extend"].return_value,
        )


class TestPlatformTreeOps(CustomTestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for name in (
            "_is_cpu",
            "_is_cuda",
            "_is_hip",
            "_is_musa",
            "_is_npu",
            "_is_xpu",
        ):
            self.stack.enter_context(patch.object(spec_tree, name, False))
        self.platform = Mock(spec=SRTPlatform)
        self.platform.device_name = "external"
        self.platform.is_out_of_tree.return_value = True
        self.stack.enter_context(
            patch.object(spec_tree, "current_platform", self.platform)
        )
        self.build_args = tuple(torch.tensor([i]) for i in range(8)) + (
            2,
            3,
            4,
            spec_tree.TreeMaskMode.QLEN_ONLY,
        )
        self.verify_args = dict(
            zip(
                (
                    "predicts",
                    "accept_index",
                    "accept_token_num",
                    "candidates",
                    "retrieve_index",
                    "retrieve_next_token",
                    "retrieve_next_sibling",
                    "target_predict",
                ),
                (torch.tensor([i]) for i in range(8)),
            )
        )

    def test_tree_build_uses_platform_and_rejects_missing_kernel(self):
        def build(*args):
            self.assertEqual(len(args), 12)
            for actual, expected in zip(args, self.build_args):
                self.assertIs(actual, expected)
            for output in args[3:8]:
                output.fill_(42)

        kernel = Mock(side_effect=build)
        self.platform.get_eagle_tree_build_fn.return_value = kernel
        self.assertIsNone(spec_tree.build_tree_kernel_efficient_func(*self.build_args))
        kernel.assert_called_once()
        for output in self.build_args[3:8]:
            self.assertEqual(output.item(), 42)
        self.platform.get_eagle_tree_build_fn.return_value = None
        with self.assertRaisesRegex(NotImplementedError, "EAGLE tree construction"):
            spec_tree.build_tree_kernel_efficient_func(*self.build_args)

    def test_greedy_verify_uses_platform_and_rejects_missing_kernel(self):
        result = object()

        def verify(**kwargs):
            self.assertEqual(kwargs.keys(), self.verify_args.keys())
            for name, value in kwargs.items():
                self.assertIs(value, self.verify_args[name])
            kwargs["predicts"].fill_(42)
            return result

        self.platform.get_eagle_tree_verify_greedy_fn.return_value = Mock(
            side_effect=verify
        )
        self.assertIs(spec_tree.verify_tree_greedy_func(**self.verify_args), result)
        self.platform.get_eagle_tree_verify_greedy_fn.return_value.assert_called_once()
        self.assertEqual(self.verify_args["predicts"].item(), 42)
        self.platform.get_eagle_tree_verify_greedy_fn.return_value = None
        with self.assertRaisesRegex(
            NotImplementedError, "EAGLE greedy tree verification"
        ):
            spec_tree.verify_tree_greedy_func(**self.verify_args)


if __name__ == "__main__":
    unittest.main()
