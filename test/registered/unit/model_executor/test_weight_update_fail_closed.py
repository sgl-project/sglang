"""A load that fails after writing some parameters leaves the model refusing forwards."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FailsAfterFirstWeight(nn.Module):
    """Writes the first weight it is given, then fails, like a load cut off mid-bucket."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(2))
        self.b = nn.Parameter(torch.zeros(2))

    def load_weights(self, weights):
        for i, (name, tensor) in enumerate(weights):
            if i == 1:
                raise RuntimeError("shape mismatch for b")
            getattr(self, name).data.copy_(tensor)


class TestWeightUpdateFailClosed(CustomTestCase):
    def setUp(self):
        for target, value in (
            ("sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled", False),
            (
                "sglang.srt.weight_cache.utils.get_model",
                SimpleNamespace(weight_cache_mode="off"),
            ),
        ):
            patcher = patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        override = get_parallel().override(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)
        self.model = _FailsAfterFirstWeight()
        self.updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: self.model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        self.weights = [("a", torch.ones(2)), ("b", torch.ones(3))]

    def test_a_failed_distributed_load_marks_the_weights_invalid(self):
        success, message = self.updater.load_weights_from_distributed(self.weights)

        self.assertFalse(success)
        self.assertIn("shape mismatch for b", message)
        self.assertEqual(self.updater.weights_invalid_reason(), message)
        # the first weight was already written: these are mixed weights
        torch.testing.assert_close(self.model.a.data, torch.ones(2))

    def test_a_failed_tensor_load_returns_the_error_and_marks_the_weights_invalid(self):
        success, message = self.updater.update_weights_from_tensor(self.weights)

        self.assertFalse(success)
        self.assertIn("update_weights_from_tensor failed", message)
        self.assertEqual(self.updater.weights_invalid_reason(), message)

    def test_an_unknown_load_format_is_rejected_before_any_write(self):
        with self.assertRaises(NotImplementedError):
            self.updater.update_weights_from_tensor(self.weights, load_format="nope")

        self.assertIsNone(self.updater.weights_invalid_reason())
        torch.testing.assert_close(self.model.a.data, torch.zeros(2))

    def test_end_keeps_a_session_with_a_failed_load_invalid_and_a_clean_one_clears_it(
        self,
    ):
        self.updater.begin_weight_update()
        _, reason = self.updater.load_weights_from_distributed(self.weights)

        self.assertEqual(
            self.updater.end_weight_update(run_post_load=False, load_error=reason),
            reason,
        )
        self.assertEqual(self.updater.weights_invalid_reason(), reason)

        self.updater.begin_weight_update()
        self.assertTrue(
            self.updater.load_weights_from_distributed([("a", torch.ones(2))])[0]
        )
        self.assertIsNone(self.updater.end_weight_update(run_post_load=False))
        self.assertIsNone(self.updater.weights_invalid_reason())


if __name__ == "__main__":
    unittest.main()
