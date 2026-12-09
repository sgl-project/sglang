import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.flash_mla_sm120 import (
    CakeSparseMLASm120Attention,
    flashinfer_sparse_mla_forward,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class TestFlashInferSparseMLAAdapter(CustomTestCase):
    def _mock_flashinfer(self, **exports):
        flashinfer = ModuleType("flashinfer")
        flashinfer.__path__ = []
        mla = ModuleType("flashinfer.mla")
        vars(mla).update(exports)
        flashinfer.mla = mla
        return patch.dict(
            sys.modules,
            {"flashinfer": flashinfer, "flashinfer.mla": mla},
        )

    def test_maps_sglang_layout_to_public_flashinfer_api(self):
        captured = {}

        def fake_op(**kwargs):
            captured.update(kwargs)
            query = kwargs["query"]
            return query.new_full((*query.shape[:-1], kwargs["kv_lora_rank"]), 2)

        with self._mock_flashinfer(trtllm_batch_decode_with_kv_cache_mla=fake_op):
            output = flashinfer_sparse_mla_forward(
                q=torch.zeros((2, 8, 576), dtype=torch.bfloat16),
                kv_cache=torch.zeros((128, 1, 656), dtype=torch.uint8),
                indices=torch.tensor(
                    [[7, 9, -1, -1], [4, 6, 8, -1]], dtype=torch.int32
                ),
                seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
                page_size=64,
                kv_cache_dim=656,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sm_scale=0.125,
                skip_softmax_threshold_scale_factor=0.25,
            )

        self.assertEqual(tuple(captured["query"].shape), (2, 1, 8, 576))
        self.assertEqual(tuple(captured["kv_cache"].shape), (2, 1, 64, 656))
        self.assertEqual(tuple(captured["block_tables"].shape), (2, 1, 4))
        self.assertEqual(
            captured["block_tables"].tolist(),
            [[[7, 9, -1, -1]], [[4, 6, 8, -1]]],
        )
        self.assertEqual(captured["seq_lens"].tolist(), [2, 3])
        self.assertEqual(captured["max_seq_len"], 4)
        self.assertEqual(captured["sparse_mla_top_k"], 4)
        self.assertEqual(captured["qk_nope_head_dim"], 192)
        self.assertEqual(captured["bmm1_scale"], 0.125)
        self.assertEqual(captured["bmm2_scale"], 1.0)
        self.assertEqual(captured["kv_scale_format"], "arbitrary_fp32")
        self.assertEqual(captured["skip_softmax_threshold_scale_factor"], 0.25)
        self.assertNotIn("backend", captured)
        self.assertEqual(tuple(output.shape), (2, 8, 512))
        self.assertTrue(torch.all(output == 2))

    def test_cake_forwards_main_and_optional_extra_cache(self):
        device = torch.device("cpu")
        q = torch.randn(2, 1, 8, 1024).to(torch.bfloat16)[..., ::2]
        kv_cache = torch.zeros((2, 64, 1, 384), dtype=torch.uint8)
        indices = torch.tensor([[8, -1], [16, 20]], dtype=torch.int32)
        lengths = torch.tensor([1, 2], dtype=torch.int32)
        sink = torch.arange(8, dtype=torch.float32)
        extra_kv = torch.zeros((2, 32, 1, 384), dtype=torch.uint8)
        extra_indices = torch.tensor([[4, 5], [6, -1]], dtype=torch.int32)
        extra_lengths = torch.tensor([2, 1], dtype=torch.int32)

        for extra in ((None, None, None), (extra_kv, extra_indices, extra_lengths)):
            with self.subTest(has_extra=extra[0] is not None):
                wrapper = Mock()
                factory = Mock(return_value=wrapper)
                with self._mock_flashinfer(SparseMLASm120Wrapper=factory):
                    attention = CakeSparseMLASm120Attention(device, head_dim_v=512)
                    output = attention.run(
                        q,
                        kv_cache,
                        indices,
                        0.125,
                        attn_sink=sink,
                        topk_length=lengths,
                        extra_k_cache=extra[0],
                        extra_indices=extra[1],
                        extra_topk_length=extra[2],
                    )

                factory.assert_called_once_with(
                    device=device, d_v=512, backend="cake", kv_cache_format="nvfp4"
                )
                wrapper.run.assert_called_once()
                args, metadata = wrapper.run.call_args
                self.assertTrue(args[0].is_contiguous())
                torch.testing.assert_close(args[0], q.squeeze(1), rtol=0, atol=0)
                self.assertIs(args[1], kv_cache)
                self.assertIs(args[2], indices)
                self.assertIs(args[3], output)
                self.assertEqual(args[4], 0.125)
                self.assertIs(metadata["attn_sink"], sink)
                self.assertIs(metadata["topk_length"], lengths)
                self.assertIs(metadata["extra_kv_cache"], extra[0])
                self.assertIs(metadata["extra_indices"], extra[1])
                self.assertIs(metadata["extra_topk_length"], extra[2])
                self.assertEqual(output.shape, (2, 8, 512))
                self.assertEqual(output.dtype, torch.bfloat16)

    def test_cake_empty_rank_skips_wrapper_run(self):
        wrapper = Mock()
        with self._mock_flashinfer(SparseMLASm120Wrapper=Mock(return_value=wrapper)):
            attention = CakeSparseMLASm120Attention(torch.device("cpu"), head_dim_v=512)
            output = attention.run(
                torch.empty((0, 8, 512), dtype=torch.bfloat16),
                torch.zeros((1, 64, 1, 384), dtype=torch.uint8),
                torch.empty((0, 2), dtype=torch.int32),
                0.125,
                attn_sink=None,
                topk_length=torch.empty(0, dtype=torch.int32),
                extra_k_cache=None,
                extra_indices=None,
                extra_topk_length=None,
            )

        wrapper.run.assert_not_called()
        self.assertEqual(output.shape, (0, 8, 512))
        self.assertEqual(output.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
