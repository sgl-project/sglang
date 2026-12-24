"""Shape guards, vocabulary layout and Draft page boundaries for LongCat."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")
maybe_stub_npu()

from sglang.srt.hardware_backend.npu.modules import longcat_decode as lc
from sglang.srt.runtime_context import get_forward


class TestLongcatDecode(CustomTestCase):
    def test_grouped_head(self):
        for rows in (4, 16):
            x = torch.randn(rows, 32, dtype=torch.bfloat16)
            w = torch.randn(128, 32, dtype=torch.bfloat16)
            torch.testing.assert_close(lc.grouped_lm_head(x, w), x @ w.T)

    def test_sparse_route_never_flattens(self):
        experts = SimpleNamespace(
            w13_weight=torch.empty(
                10, 4096, 8192, device="meta", dtype=torch.float8_e4m3fn
            ),
            w2_weight=torch.empty(
                10, 8192, 2048, device="meta", dtype=torch.float8_e4m3fn
            ),
            w13_weight_scale_inv=torch.empty(10, 32, 64, device="meta"),
            w2_weight_scale_inv=torch.empty(10, 64, 16, device="meta"),
        )
        moe = SimpleNamespace(
            num_experts=10,
            zero_expert_num=2,
            top_k=12,
            zero_expert_type="identity",
            experts=experts,
        )
        self.assertTrue(lc.supports_all_experts(moe))
        moe.top_k = 8
        self.assertFalse(lc.supports_all_experts(moe))
        moe.top_k = 12
        moe.num_experts = 768
        self.assertFalse(lc.supports_all_experts(moe))

    def test_forward_cache_is_scoped(self):
        flags = get_forward()
        with flags.scoped(npu_longcat_inputs={"exact": True}):
            with flags.scoped(npu_longcat_inputs={}):
                self.assertEqual(flags.npu_longcat_inputs, {})
            self.assertTrue(flags.npu_longcat_inputs["exact"])
        self.assertIsNone(flags.npu_longcat_inputs)

    def test_draft_page_boundary(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnMultiStepDraftBackend,
        )

        backend = object.__new__(AscendAttnMultiStepDraftBackend)
        backend.speculative_num_steps = 3
        tokens = torch.arange(2 * 384).view(2, 384)
        backend.attn_backends = [SimpleNamespace(req_to_token=tokens, page_size=128)]
        backend.draft_page_tables = torch.full((2, 2, 3), -1, dtype=torch.int32)
        backend.draft_kv_lengths = torch.empty((2, 2), dtype=torch.int64)
        backend.draft_step_offsets = torch.tensor([[1], [2]])
        backend.draft_page_columns = torch.arange(3, dtype=torch.int32)
        backend._fill_draft_page_tables(
            torch.tensor([1, 0]), torch.tensor([127, 125]), 127
        )
        self.assertEqual(
            backend.draft_page_tables.tolist(),
            [[[3, 0, 0], [0, 0, 0]], [[3, 4, 0], [0, 1, 0]]],
        )
        self.assertEqual(backend.draft_kv_lengths.tolist(), [[128, 126], [129, 127]])


if __name__ == "__main__":
    unittest.main()
