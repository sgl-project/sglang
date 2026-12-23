"""Unit tests for sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops."""

import importlib.util
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

_stub_modules = None
if importlib.util.find_spec("torch_npu") is None:
    _torch_npu = types.ModuleType("torch_npu")
    _npu_mod = types.ModuleType("torch_npu.npu")

    class _NpuGraphOpHandler:
        pass

    def _register_npu_graph_handler(_names):
        return lambda cls: cls

    setattr(_npu_mod, "NpuGraphOpHandler", _NpuGraphOpHandler)
    setattr(_npu_mod, "register_npu_graph_handler", _register_npu_graph_handler)
    setattr(_torch_npu, "npu", _npu_mod)
    _stub_modules = {"torch_npu": _torch_npu, "torch_npu.npu": _npu_mod}

maybe_stub_modules(
    "batch_invariant_ops", "sgl_kernel_npu", "torch_npu", modules=_stub_modules
)

from sglang.srt.hardware_backend.npu.batch_invariant_ops import (  # noqa: E402
    npu_batch_invariant_ops as bio,
)


class TestSimpleDelegates(CustomTestCase):
    def test_mm(self):
        with patch.object(
            bio, "mm_batch_invariant", side_effect=lambda a, b: ("mm", a, b)
        ):
            self.assertEqual(bio.npu_mm_batch_invariant("a", "b"), ("mm", "a", "b"))

    def test_matmul(self):
        with patch.object(
            bio, "matmul_batch_invariant", side_effect=lambda a, b: ("matmul", a, b)
        ):
            self.assertEqual(
                bio.npu_matmul_batch_invariant("a", "b"), ("matmul", "a", "b")
            )

    def test_log_softmax(self):
        with patch.object(
            bio,
            "log_softmax_batch_invariant",
            side_effect=lambda x, dim: ("log_softmax", x, dim),
        ):
            self.assertEqual(
                bio.npu_log_softmax_batch_invariant("x", 1, False),
                ("log_softmax", "x", 1),
            )

    def test_log_softmax_rejects_half_to_float(self):
        with self.assertRaisesRegex(AssertionError, "not implemented"):
            bio.npu_log_softmax_batch_invariant("x", 1, True)


class TestMean(CustomTestCase):
    def test_mhc_mean_is_independent_of_batch_layout(self):
        def last_dim_mean(rows, dim, keepdim):
            self.assertTrue(rows.is_contiguous())
            self.assertEqual(dim, rows.ndim - 1)
            return rows.mean(dim, keepdim=keepdim)

        x = torch.arange(120, dtype=torch.float32).view(3, 10, 4).transpose(1, 2)
        with patch.object(bio, "reduce_mean_batch_invariant", last_dim_mean):
            for dim in (1, -2, -1):
                for keepdim in (False, True):
                    with self.subTest(dim=dim, keepdim=keepdim):
                        result = bio.npu_mean_batch_invariant(x, [dim], keepdim)
                        torch.testing.assert_close(result, x.mean(dim, keepdim=keepdim))
                        single = bio.npu_mean_batch_invariant(x[1:2], [dim], keepdim)
                        self.assertTrue(torch.equal(result[1:2], single))
            with self.assertRaises(IndexError):
                bio.npu_mean_batch_invariant(x, [-4])

    def test_multi_dim_uses_torch_mean(self):
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        result = bio.npu_mean_batch_invariant(x, [0, 1], keepdim=False)
        self.assertTrue(torch.allclose(result, x.mean(dim=(0, 1))))

    def test_non_float_dtype_is_rejected(self):
        x = torch.arange(8, dtype=torch.int64).reshape(2, 2, 2)
        with self.assertRaisesRegex(AssertionError, "only float types"):
            bio.npu_mean_batch_invariant(x, [0, 1])

    def test_explicit_float32_dtype_is_allowed(self):
        x = torch.ones(2, 2, dtype=torch.float32)
        result = bio.npu_mean_batch_invariant(x, [0, 1], dtype=torch.float32)
        self.assertTrue(torch.equal(result, torch.tensor(1.0)))

    def test_other_dtype_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "unsupported dtype"):
            bio.npu_mean_batch_invariant("x", [1], dtype=torch.float16)


class TestAddRmsNorm(CustomTestCase):
    def test_splits_add_and_rms_norm(self):
        x = torch.tensor([1.0, 2.0])
        residual = torch.tensor([3.0, 4.0])
        weight = torch.ones(2)
        rms_norm = MagicMock(side_effect=lambda value, w, eps: (value * 2, None))
        with patch.object(bio, "npu_norm_ops", SimpleNamespace(rms_norm=rms_norm)):
            normalized, _, returned_residual = bio.npu_add_rms_norm_batch_invariant(
                x, residual, weight, 1e-6
            )
        expected_residual = x + residual
        self.assertTrue(torch.equal(returned_residual, expected_residual))
        self.assertTrue(torch.equal(normalized, expected_residual * 2))


class TestNativeFIAGraphHandler(CustomTestCase):
    def setUp(self):
        self.packet = bio.npu_fused_infer_attention_score_batch_invariant
        self.out_op = self.packet.out
        self.workspace_mock = MagicMock(return_value="workspace")
        self.infer_mock = MagicMock(return_value=("attn_out", "softmax_lse"))
        p_ws = patch.object(
            bio, "npu_fia_batch_invariant_get_max_workspace", self.workspace_mock
        )
        p_out = patch.object(
            bio,
            "fused_infer_attention_score_batch_invariant_infer_output",
            self.infer_mock,
        )
        p_ws.start()
        p_out.start()
        self.addCleanup(p_out.stop)
        self.addCleanup(p_ws.stop)

    def test_out_op_passes_through_with_default_lengths(self):
        func, args, kwargs = bio.NativeFIAGraphHandler.prepare_capture(
            self.out_op, ("q", "k", "v"), {}
        )
        self.assertIs(func, self.out_op)
        self.assertEqual(args, ("q", "k", "v"))
        self.assertIsNone(kwargs["actual_seq_lengths"])
        self.assertIsNone(kwargs["actual_seq_lengths_kv"])

    def test_default_op_is_rewritten_to_out_with_buffers(self):
        func, args, kwargs = bio.NativeFIAGraphHandler.prepare_capture(
            self.packet,
            ("q", "k", "v"),
            {"input_layout": "BSH", "block_table": "bt", "num_heads": 8},
        )
        self.assertIs(func, self.out_op)
        self.assertEqual(args, ("q", "k", "v"))
        self.assertEqual(kwargs["workspace"], "workspace")
        self.assertEqual(kwargs["out"], ["attn_out", "softmax_lse"])
        self.infer_mock.assert_called_once_with(
            "q", "v", input_layout="BSH", block_table="bt", num_heads=8
        )

    def test_optional_keys_are_dropped_before_infer_output(self):
        bio.NativeFIAGraphHandler.prepare_capture(
            self.packet,
            ("q", "k", "v"),
            {"input_layout": "BSH", "query_rope": "rope", "unrelated": 1},
        )
        self.assertEqual(
            self.infer_mock.call_args.kwargs,
            {"input_layout": "BSH", "query_rope": "rope"},
        )

    def test_workspace_receives_all_kwargs(self):
        bio.NativeFIAGraphHandler.prepare_capture(
            self.packet, ("q", "k", "v"), {"num_heads": 8}
        )
        kwargs = self.workspace_mock.call_args.kwargs
        self.assertEqual(kwargs["num_heads"], 8)
        self.assertIsNone(kwargs["actual_seq_lengths"])
        self.assertIsNone(kwargs["actual_seq_lengths_kv"])


if __name__ == "__main__":
    unittest.main()
