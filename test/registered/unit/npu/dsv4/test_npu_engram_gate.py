"""Check the optional gate boundary without an NPU installation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import model_ops
from sglang.srt.layers import engram
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEngramGate(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.residual = torch.randn(3, 4, 1024, dtype=torch.bfloat16)
        self.key_value = torch.randn(3, 5 * 1024, dtype=torch.bfloat16)
        self.query_weight = torch.ones(4, 1024)
        self.key_weight = torch.ones(4, 1024, dtype=torch.bfloat16)
        self.ids = torch.tensor([2**32 + 1, 1, 0])
        self.model = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )

    def _gate(self, basis=None, images=True):
        return engram.engram_gate(
            self.residual,
            self.key_value,
            self.query_weight,
            self.key_weight,
            1e-6,
            1e-6,
            self.ids if images else None,
            1 if images else None,
            basis,
        )

    def _run(self, *, installed=True, basis=None, images=True):
        with (
            patch.object(engram, "_get_model_ops", return_value=model_ops),
            patch.object(model_ops, "get_dsv41_fused_op") as resolve,
            patch.object(model_ops, "get_context") as context,
            patch.object(
                model_ops, "process_model_config", return_value=self.model
            ) as config,
        ):
            context.return_value.is_config_namespace_published.return_value = True
            if not installed:
                resolve.return_value = None
            result = self._gate(basis, images)
            if not installed:
                config.assert_not_called()
        return result, resolve

    def test_no_projection_passes_original_storage(self):
        result, resolve = self._run(images=False)
        resolve.assert_called_once_with("cpu", "activation", "engram_gate")
        operator = resolve.return_value
        self.assertIs(result, operator.return_value)
        operator.assert_called_once_with(
            self.residual,
            self.key_value,
            self.query_weight,
            self.key_weight,
            1e-6,
            1e-6,
            query=None,
            input_ids=None,
            image_token_id=None,
        )

    def test_rotation_only_applies_to_query(self):
        basis = torch.eye(1024).roll(1, 0)
        original = self.residual.clone()
        _, resolve = self._run(basis=basis)
        args, kwargs = resolve.return_value.call_args
        self.assertIs(args[0], self.residual)
        self.assertIs(args[1], self.key_value)
        self.assertIs(kwargs["input_ids"], self.ids)
        self.assertEqual(kwargs["image_token_id"], 1)
        torch.testing.assert_close(kwargs["query"], original.float().roll(1, -1))
        torch.testing.assert_close(self.residual, original)

    def test_missing_kernel_and_other_models_keep_image_bypass(self):
        with patch.object(engram, "_get_model_ops", return_value=None):
            expected = self._gate()
        torch.testing.assert_close(self._run(installed=False)[0], expected)
        self.model.hf_config.model_type = "deepseek_v4"
        result, resolve = self._run()
        resolve.return_value.assert_not_called()
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(result[1], self.residual[1])

    def test_unsupported_strides_and_dtypes_fall_back(self):
        self.ids = torch.arange(6)[::2]
        self._run()[1].return_value.assert_not_called()
        self.ids = self.ids.contiguous()
        self.residual = self.residual.float()
        self._run()[1].return_value.assert_not_called()


if __name__ == "__main__":
    unittest.main()
