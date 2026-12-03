"""Unit tests for sglang.srt.hardware_backend.npu.moe.matmul."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.moe.matmul import (
    GroupedMatmul,
    GroupedMatmulSwigluQuant,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestGroupedMatmul(CustomTestCase):
    def setUp(self):
        self.layer: Any = SimpleNamespace(w1_weight=torch.arange(24).reshape(2, 3, 4))
        self.op = MagicMock(return_value=(torch.zeros(1, 3),))
        self._patch = patch.object(
            torch.ops,
            "npu",
            SimpleNamespace(npu_grouped_matmul=self.op),
            create=True,
        )
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def _call(self, transposed, group_list_type=1):
        return GroupedMatmul().forward(
            self.layer,
            "w1",
            torch.zeros(1, 2),
            torch.tensor([1, 1]),
            torch.float32,
            group_list_type,
            transposed,
        )

    def test_transposed_weight_is_passed_directly(self):
        out = self._call(transposed=True)
        self.assertEqual(out.shape, (1, 3))
        kwargs = self.op.call_args.kwargs
        self.assertIs(kwargs["weight"][0], self.layer.w1_weight)
        self.assertEqual(kwargs["split_item"], 2)
        self.assertEqual(kwargs["group_type"], 0)
        self.assertEqual(kwargs["group_list_type"], 1)
        self.assertEqual(kwargs["output_dtype"], torch.float32)

    def test_untransposed_weight_is_transposed(self):
        self._call(transposed=False)
        passed = self.op.call_args.kwargs["weight"][0]
        self.assertTrue(torch.equal(passed, self.layer.w1_weight.transpose(1, 2)))

    def test_missing_weight_raises(self):
        with self.assertRaisesRegex(AttributeError, "w9_weight"):
            GroupedMatmul().forward(
                self.layer,
                "w9",
                torch.zeros(1, 2),
                torch.tensor([1]),
                torch.float32,
                1,
                True,
            )


class TestGroupedMatmulSwigluQuant(CustomTestCase):
    def setUp(self):
        self.layer: Any = SimpleNamespace(w1_weight=torch.arange(24).reshape(2, 3, 4))
        self.op = MagicMock(return_value=("acts", "scale"))
        self._patch = patch.object(
            torch.ops,
            "npu",
            SimpleNamespace(npu_grouped_matmul_swiglu_quant_v2=self.op),
            create=True,
        )
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def _call(self, group_list_type=1, transposed=True):
        return GroupedMatmulSwigluQuant().forward(
            self.layer,
            "w1",
            torch.zeros(1, 2),
            torch.tensor([1, 2, 3]),
            group_list_type=group_list_type,
            transposed=transposed,
        )

    def test_count_group_list_is_converted_to_cumulative(self):
        result = self._call(group_list_type=1)
        self.assertEqual(result, ("acts", "scale"))
        passed = self.op.call_args.kwargs["group_list"]
        self.assertTrue(torch.equal(passed, torch.tensor([1, 3, 6])))
        self.assertIs(self.op.call_args.kwargs["weight"][0], self.layer.w1_weight)

    def test_cumulative_group_list_is_forwarded(self):
        self._call(group_list_type=0)
        passed = self.op.call_args.kwargs["group_list"]
        self.assertTrue(torch.equal(passed, torch.tensor([1, 2, 3])))

    def test_untransposed_weight_is_transposed(self):
        self._call(transposed=False)
        passed = self.op.call_args.kwargs["weight"][0]
        self.assertTrue(torch.equal(passed, self.layer.w1_weight.transpose(1, 2)))

    def test_missing_weight_raises(self):
        with self.assertRaisesRegex(AttributeError, "w2_weight"):
            GroupedMatmulSwigluQuant().forward(
                self.layer,
                "w2",
                torch.zeros(1, 2),
                torch.tensor([1]),
            )


if __name__ == "__main__":
    unittest.main()
