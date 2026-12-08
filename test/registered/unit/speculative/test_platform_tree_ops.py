"""CPU coverage of platform dispatch for EAGLE tree operations."""

from contextlib import ExitStack
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.speculative import spec_tree
from sglang.srt.platforms.interface import SRTPlatform

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPlatformTreeOps(CustomTestCase):
    def setUp(self):
        self.stack = ExitStack()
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

    def test_build_dispatch_preserves_arguments_and_mutation(self):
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

    def test_verify_dispatch_preserves_arguments_and_return(self):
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

    def test_missing_build_keeps_rejection(self):
        self.platform.get_eagle_tree_build_fn.return_value = None
        with self.assertRaisesRegex(
            NotImplementedError, "EAGLE tree construction"
        ) as error:
            spec_tree.build_tree_kernel_efficient_func(*self.build_args)
        self.assertIn("get_eagle_tree_build_fn", str(error.exception))
        self.assertNotIn("seam yet", str(error.exception))
        self.platform.get_eagle_tree_build_fn.assert_called_once_with()

    def test_missing_verify_keeps_rejection(self):
        self.platform.get_eagle_tree_verify_greedy_fn.return_value = None
        with self.assertRaisesRegex(
            NotImplementedError, "EAGLE greedy tree verification"
        ) as error:
            spec_tree.verify_tree_greedy_func(**self.verify_args)
        self.assertIn("get_eagle_tree_verify_greedy_fn", str(error.exception))
        self.assertNotIn("seam yet", str(error.exception))
        self.platform.get_eagle_tree_verify_greedy_fn.assert_called_once_with()

    def test_cpu_build_keeps_in_tree_kernel(self):
        kernel = Mock()
        with (
            patch.object(spec_tree, "_is_cpu", True),
            patch.object(
                spec_tree, "sgl_build_tree_kernel_efficient_cpu", kernel, create=True
            ),
        ):
            spec_tree.build_tree_kernel_efficient_func(*self.build_args)
        kernel.assert_called_once_with(*self.build_args)
        self.platform.get_eagle_tree_build_fn.assert_not_called()

    def test_cpu_verify_keeps_in_tree_kernel(self):
        kernel = Mock()
        with (
            patch.object(spec_tree, "_is_cpu", True),
            patch.object(spec_tree, "sgl_verify_tree_greedy_cpu", kernel, create=True),
        ):
            result = spec_tree.verify_tree_greedy_func(**self.verify_args)
        expected = {
            name.replace("retrieve_", "retrive_"): value
            for name, value in self.verify_args.items()
        }
        kernel.assert_called_once_with(**expected)
        for actual, name in zip(
            result, ("predicts", "accept_index", "accept_token_num")
        ):
            self.assertIs(actual, self.verify_args[name])
        self.platform.get_eagle_tree_verify_greedy_fn.assert_not_called()


if __name__ == "__main__":
    import unittest

    unittest.main()
