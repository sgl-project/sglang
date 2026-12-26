"""Numerical checks for the CUDA kernels exercised by Ling CSA."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.ling import resolve_ling_sparse_config
from sglang.srt.layers.attention.ling.csa_attention import _flash_sparse
from sglang.srt.layers.attention.ling.csa_scoring import dense_mqa_logits
from sglang.srt.mem_cache.ling_csa_cache import LingCSAIndexKeyCache
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10),
    "Ling CSA kernels require Hopper or Blackwell",
)
class TestLingCSACuda(CustomTestCase):
    def test_flashmla_sparse_tp4(self):
        from sglang.kernels.ops.attention.flash_mla_interface import (
            flash_mla_sparse_fwd,
        )

        torch.manual_seed(42)
        q = torch.randn(4, 24, 576, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(256, 1, 576, device="cuda", dtype=torch.bfloat16)
        indices = torch.full((4, 2176), -1, device="cuda", dtype=torch.int32)
        indices[:, :67] = torch.arange(67, device="cuda") + 64
        scale = 192**-0.5
        actual = _flash_sparse(
            q[..., :512],
            q[..., 512:],
            kv,
            indices,
            scale,
            torch.cuda.get_device_capability()[0],
            flash_mla_sparse_fwd,
        )
        visible = kv[64:131, 0].float()
        expected = torch.softmax(q.float() @ visible.T * scale, -1) @ visible[:, :512]
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)

    def test_dense_and_paged_index_scores(self):
        """Check dense scores and, when TileLang is available, paged scores."""
        from sglang.kernels.ops.attention.ling.csa_mqa import (
            HAS_TILELANG,
            ling_csa_paged_mqa_logits,
        )
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        torch.manual_seed(7)
        sparse = resolve_ling_sparse_config(
            SimpleNamespace(
                model_type="bailing_hybrid",
                index_compress_ratio=4,
                index_topk=2048,
                index_n_heads=32,
                index_head_dim=128,
                qk_rope_head_dim=64,
            )
        )
        pool = SimpleNamespace(
            page_size=64,
            size=256,
            device="cuda",
            full_attention_layer_id_mapping={3: 0},
        )
        requests = SimpleNamespace(
            register_on_alloc_rows=lambda hook: None,
            req_to_token=torch.zeros(5, 256, dtype=torch.int32, device="cuda"),
            req_generation=torch.zeros(5, dtype=torch.int64),
        )
        cache = LingCSAIndexKeyCache(sparse, pool, requests)
        q, qs = act_quant(
            torch.randn(4, 32, 128, dtype=torch.bfloat16, device="cuda"), 128, "ue8m0"
        )
        k, ks = act_quant(
            torch.randn(64, 128, dtype=torch.bfloat16, device="cuda"), 128, "ue8m0"
        )
        weights = qs.squeeze(-1) * torch.randn(4, 32, device="cuda") / (32 * 128) ** 0.5
        lengths = torch.tensor([1, 15, 17, 64], dtype=torch.int32, device="cuda")
        reference = ((q.float() @ k.float().T).relu() * weights[..., None]).sum(
            1
        ) * ks.flatten()
        mask = torch.arange(64, device="cuda") < lengths[:, None]
        dense = dense_mqa_logits(
            q, k, ks.flatten(), weights, torch.zeros_like(lengths), lengths
        )
        torch.testing.assert_close(dense[mask], reference[mask], atol=0.005, rtol=0.01)
        if HAS_TILELANG:
            cache.store_completed(
                3,
                torch.arange(16, 80, device="cuda"),
                k,
                ks,
                torch.ones(64, dtype=torch.bool, device="cuda"),
            )
            tables = torch.arange(1, 5, device="cuda", dtype=torch.int32).repeat(4, 1)
            paged = ling_csa_paged_mqa_logits(
                q,
                weights,
                cache.get_buffer(3),
                tables,
                lengths,
                compressed_page_size=16,
            )
            torch.testing.assert_close(
                paged[mask], reference[mask], atol=0.005, rtol=0.01
            )


if __name__ == "__main__":
    unittest.main()
