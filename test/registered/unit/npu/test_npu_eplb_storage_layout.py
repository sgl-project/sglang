"""Unit tests for NPU EPLB storage-layout recovery."""

import unittest
from types import SimpleNamespace

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.eplb import (
    _expert_storage_layout,
    _expert_storage_view,
)
from sglang.srt.hardware_backend.npu.moe.mega_moe import prepare_mega_moe_arch22_weights
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=9, suite="nightly-test-1-npu-a3", nightly=True)


class TestExpertStorageLayout(CustomTestCase):
    def test_nd_layout(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        layout = _expert_storage_layout(weight)
        self.assertEqual(layout.shape, (4, 8, 16))
        self.assertEqual(layout.dtype, torch.bfloat16)
        self.assertEqual(layout.total_experts, 4)
        self.assertFalse(layout.needs_storage_alias)
        self.assertEqual(layout.expert_byte_shape[0], 4)

    def test_prefix_rows(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        prefix = weight[:2]
        layout = _expert_storage_layout(prefix)
        # prefix may cover fewer experts than the backing allocation
        self.assertGreaterEqual(layout.total_experts, 2)
        self.assertEqual(layout.shape, (2, 8, 16))

    def test_transposed_singleton_writes_through(self):
        weight = torch.zeros(3, 1, 8, device="npu").transpose(1, 2)
        self.assertTrue(weight.is_contiguous())
        self.assertNotEqual(weight.stride(-1), 1)
        routed = weight[:2]
        rows = _expert_storage_view(routed, _expert_storage_layout(routed))
        rows[1].view(torch.float32).fill_(7)
        self.assertEqual(weight[:, 0, 0].cpu().tolist(), [0, 7, 0])

    def test_mega_moe_sees_eplb_writes_and_reloads(self):
        allowed = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
        self.addCleanup(setattr, torch.npu.config, "allow_internal_format", allowed)
        torch.npu.config.allow_internal_format = True
        for dtype, int4, gmm_shape in (
            (torch.bfloat16, False, (36, 31)),
            (torch.int8, False, (31, 36)),
            (torch.int8, True, (31, 9)),
        ):
            with self.subTest(dtype=dtype, int4=int4):
                self._check_mega_moe_views(dtype, int4, gmm_shape)

    def _check_mega_moe_views(self, dtype, int4, gmm_shape):
        layer = torch.nn.Module()
        layer.dispatcher = SimpleNamespace(
            moe_ascend_ops_config=SimpleNamespace(uses_fused_op=True)
        )
        # Two routed experts plus a shared suffix. Exercise physical NZ padding.
        source = torch.arange(3 * 31 * 36).reshape(3, 31, 36).remainder(119).to(dtype)

        def load(param):
            layer.w13_weight = torch.nn.Parameter(param.npu(), requires_grad=False)
            prepare_mega_moe_arch22_weights(layer, "w13", packed_int4=int4)
            return layer._mega_moe_w13_weights.experts

        def read(experts):
            return torch.stack(
                [torch_npu.npu_format_cast(w.view(dtype), 2).cpu() for w in experts]
            )

        # The host transpose becomes logically contiguous after the loader
        # transposes it back. Reload below starts from a dense checkpoint.
        experts = load(source.transpose(1, 2))
        pointers = [w.data_ptr() for w in experts]
        weights = layer.w13_weight.data[:2]
        self.assertEqual(weights.data_ptr(), pointers[0])
        self.assertEqual(weights.shape[1:], gmm_shape)
        layout = _expert_storage_layout(weights)
        self.assertGreater(layout.storage_bytes, source.nbytes)
        rows = _expert_storage_view(weights, layout)
        rows.copy_(rows.flip(0))
        self.assertTrue(torch.equal(read(experts), source[[1, 0, 2]]))

        replacement = source.flip(0)
        reloaded = load(replacement.transpose(1, 2).contiguous())
        self.assertEqual([w.data_ptr() for w in reloaded], pointers)
        self.assertTrue(torch.equal(read(experts), replacement))

    def test_storage_offset_rejected(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _expert_storage_layout(weight[1:])

    def test_inner_step_rejected(self):
        weight = torch.randn(4, 8, 16, device="npu", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            _expert_storage_layout(weight[:, ::2])


if __name__ == "__main__":
    unittest.main()
