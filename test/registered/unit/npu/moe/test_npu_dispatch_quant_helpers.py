"""Unit tests for sglang.srt.hardware_backend.npu.moe dispatch and quant helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import quant as moe_quant
from sglang.srt.hardware_backend.npu.moe import standard_dispatch as sd
from sglang.srt.hardware_backend.npu.moe.routing import (
    INT8_QUANT_MODE,
    MXFP8_QUANT_MODE,
    quant_mode_dtype,
)
from sglang.srt.layers.moe.utils import DispatcherOutputDtype
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


class TestDispatchDtype(CustomTestCase):
    def test_default_bf16(self):
        self.assertEqual(
            sd.get_dispatch_dtype(SimpleNamespace()), DispatcherOutputDtype.BF16
        )

    def test_set_and_get(self):
        layer = SimpleNamespace()
        sd.set_dispatch_dtype(layer, DispatcherOutputDtype.INT8)
        self.assertEqual(sd.get_dispatch_dtype(layer), DispatcherOutputDtype.INT8)

    def test_invalid_raises(self):
        layer = SimpleNamespace(moe_dispatch_dtype=999)
        with self.assertRaises(ValueError):
            sd.get_dispatch_dtype(layer)


class TestFinalizeAllGather(CustomTestCase):
    def test_sets_flag(self):
        layer = SimpleNamespace()
        sd.set_finalize_all_gather(layer)
        self.assertTrue(layer.moe_dispatch_finalize_all_gather)

    def test_explicit_false(self):
        layer = SimpleNamespace()
        sd.set_finalize_all_gather(layer, False)
        self.assertFalse(layer.moe_dispatch_finalize_all_gather)


class TestQuantModeOf(CustomTestCase):
    def test_supported_and_unsupported_dtypes(self):
        for dtype, expected in (
            (DispatcherOutputDtype.BF16, -1),
            (DispatcherOutputDtype.INT8, INT8_QUANT_MODE),
            (DispatcherOutputDtype.MXFP8, MXFP8_QUANT_MODE),
        ):
            with self.subTest(dtype=dtype):
                self.assertEqual(sd.quant_mode_of(dtype), expected)
        with self.assertRaises(ValueError):
            sd.quant_mode_of(DispatcherOutputDtype.MXFP4)


class TestGetRouting(CustomTestCase):
    def test_default(self):
        layer = SimpleNamespace()
        quant_mode, all_gather, group_list_type = sd.get_routing(layer)
        self.assertEqual(quant_mode, -1)
        self.assertFalse(all_gather)
        self.assertEqual(group_list_type, sd.GROUP_LIST_TYPE)

    def test_int8_with_all_gather(self):
        layer = SimpleNamespace()
        sd.set_dispatch_dtype(layer, DispatcherOutputDtype.INT8)
        sd.set_finalize_all_gather(layer)
        quant_mode, all_gather, _ = sd.get_routing(layer)
        self.assertEqual(quant_mode, INT8_QUANT_MODE)
        self.assertTrue(all_gather)

    def test_caches_result(self):
        layer = SimpleNamespace()
        first = sd.get_routing(layer)
        self.assertIsNotNone(layer._ascend_routing_cache)
        second = sd.get_routing(layer)
        self.assertEqual(first, second)

    def test_cache_invalidated_on_change(self):
        layer = SimpleNamespace()
        sd.get_routing(layer)
        sd.set_dispatch_dtype(layer, DispatcherOutputDtype.MXFP8)
        quant_mode, _, _ = sd.get_routing(layer)
        self.assertEqual(quant_mode, MXFP8_QUANT_MODE)


class TestQuantModeDtype(CustomTestCase):
    def test_mode_to_dtype_and_unknown_guard(self):
        for mode, expected in (
            (INT8_QUANT_MODE, torch.int8),
            (MXFP8_QUANT_MODE, torch.float8_e4m3fn),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(quant_mode_dtype(mode), expected)
        with self.assertRaises(ValueError):
            quant_mode_dtype(999)


class TestHiddenStatesDynamicQuant(CustomTestCase):
    def test_unsupported_dtype_raises(self):
        with self.assertRaises(ValueError):
            moe_quant.HiddenStatesDynamicQuant(torch.float32)

    def test_int8_uses_dynamic_quant(self):
        quant = moe_quant.HiddenStatesDynamicQuant(torch.int8)
        x = torch.zeros(2, 4)
        op = MagicMock(
            return_value=(torch.zeros(2, 4, dtype=torch.int8), torch.ones(2))
        )
        with patch.object(
            moe_quant, "npu_quant_ops", SimpleNamespace(dynamic_quant=op), create=True
        ):
            q, _ = quant(x)
        self.assertEqual(q.dtype, torch.int8)
        op.assert_called_once_with(x, dst_type=torch.int8)

    def test_fp8_or_mx_flag_uses_mx_quant(self):
        x = torch.zeros(2, 4)
        for dtype, use_mx in (
            (torch.float8_e4m3fn, False),
            (torch.int8, True),
        ):
            with self.subTest(dtype=dtype, use_mx=use_mx):
                quant = moe_quant.HiddenStatesDynamicQuant(dtype, use_mx_quant=use_mx)
                op = MagicMock(
                    return_value=(torch.zeros(2, 4, dtype=dtype), torch.ones(2))
                )
                with patch.object(
                    moe_quant,
                    "npu_quant_ops",
                    SimpleNamespace(dynamic_mx_quant=op),
                    create=True,
                ):
                    q, _ = quant(x)
                self.assertEqual(q.dtype, dtype)
                op.assert_called_once_with(x, dst_type=dtype)


class TestHiddenStatesStaticQuant(CustomTestCase):
    def test_missing_attrs_raises(self):
        quant = moe_quant.HiddenStatesStaticQuant(torch.int8)
        with self.assertRaises(AttributeError):
            quant(torch.zeros(2, 4), SimpleNamespace())

    def test_quantizes(self):
        quant = moe_quant.HiddenStatesStaticQuant(torch.int8)
        layer = SimpleNamespace(
            aclnn_input_scale_reciprocal="isr", aclnn_input_offset="io"
        )
        op = MagicMock(return_value=torch.zeros(2, 4, dtype=torch.int8))
        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_quantize=op), create=True
        ):
            q, scale = quant(torch.zeros(2, 4), layer)
        self.assertIsNone(scale)
        op.assert_called_once()


if __name__ == "__main__":
    unittest.main()
