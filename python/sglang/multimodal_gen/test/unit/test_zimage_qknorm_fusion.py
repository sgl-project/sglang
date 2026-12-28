import unittest

import torch

from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import (
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    ZImageTransformer2DModel,
    zimage_native_qk_rmsnorm,
    zimage_native_qk_rmsnorm_rope,
)
from sglang.multimodal_gen.runtime.platforms import current_platform

HEAD_DIM = 128


@unittest.skipUnless(
    torch.cuda.is_available() and current_platform.is_cuda(),
    "requires NVIDIA CUDA",
)
class TestZImageQkNormFusion(unittest.TestCase):
    def _make_norm(self, seed):
        torch.manual_seed(seed)
        norm = ZImageRMSNorm(HEAD_DIM, eps=1e-5)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(HEAD_DIM) * 0.5 + 1.0)
        return norm.to(device="cuda", dtype=torch.bfloat16)

    def test_bit_exact_on_strided_qkv_view(self):
        norm_q, norm_k = self._make_norm(1), self._make_norm(2)
        heads, kv_heads = 4, 4
        total = (heads + 2 * kv_heads) * HEAD_DIM
        qkv = (torch.randn(1, 64, total, device="cuda")).to(torch.bfloat16)
        q = qkv[..., : heads * HEAD_DIM].view(1, 64, heads, HEAD_DIM)
        k = qkv[..., heads * HEAD_DIM : (heads + kv_heads) * HEAD_DIM].view(
            1, 64, kv_heads, HEAD_DIM
        )

        fused = zimage_native_qk_rmsnorm(q, k, norm_q, norm_k, HEAD_DIM)
        self.assertIsNotNone(fused)
        q_out, k_out = fused
        self.assertTrue(q_out.is_contiguous() and k_out.is_contiguous())
        self.assertTrue(
            torch.equal(q_out, norm_q(q.reshape(-1, HEAD_DIM)).view(q.shape))
        )
        self.assertTrue(
            torch.equal(k_out, norm_k(k.reshape(-1, HEAD_DIM)).view(k.shape))
        )

    def test_unsupported_head_dim_falls_back(self):
        norm = ZImageRMSNorm(64, eps=1e-5).to(device="cuda", dtype=torch.bfloat16)
        q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(zimage_native_qk_rmsnorm(q, k, norm, norm, 64))

    def test_qk_rmsnorm_rope_bit_exact_on_production_strided_qkv(self):
        norm_q, norm_k = self._make_norm(11), self._make_norm(12)
        seq_len, heads, kv_heads = 4128, 30, 30
        total = (heads + 2 * kv_heads) * HEAD_DIM
        torch.manual_seed(7)
        qkv = torch.randn(1, seq_len, total, device="cuda", dtype=torch.bfloat16)
        q = qkv[..., : heads * HEAD_DIM].view(1, seq_len, heads, HEAD_DIM)
        k = qkv[..., heads * HEAD_DIM : (heads + kv_heads) * HEAD_DIM].view(
            1, seq_len, kv_heads, HEAD_DIM
        )
        cos = torch.randn(seq_len, HEAD_DIM // 2, device="cuda", dtype=torch.float32)
        sin = torch.randn(seq_len, HEAD_DIM // 2, device="cuda", dtype=torch.float32)
        cos_sin = torch.cat([cos, sin], dim=-1).contiguous()
        positions = torch.arange(seq_len, device="cuda", dtype=torch.long)

        # Reference: separate native qk-norm + flashinfer interleaved RoPE
        q_ref, k_ref = zimage_native_qk_rmsnorm(q, k, norm_q, norm_k, HEAD_DIM)
        q_ref, k_ref = apply_flashinfer_rope_qk_inplace(
            q=q_ref.clone(),
            k=k_ref.clone(),
            cos_sin_cache=cos_sin,
            head_size=HEAD_DIM,
            is_neox=False,
            positions=positions,
        )

        # Implicit positions (positions=None)
        fused = zimage_native_qk_rmsnorm_rope(
            q, k, norm_q, norm_k, HEAD_DIM, cos_sin, positions=None
        )
        self.assertIsNotNone(fused)
        q_out, k_out = fused
        self.assertTrue(q_out.is_contiguous() and k_out.is_contiguous())
        self.assertTrue(torch.equal(q_out, q_ref))
        self.assertTrue(torch.equal(k_out, k_ref))

        # Explicit non-monotonic positions with batch > 1
        qkv_b2 = torch.randn(2, 64, total, device="cuda", dtype=torch.bfloat16)
        qb = qkv_b2[..., : heads * HEAD_DIM].view(2, 64, heads, HEAD_DIM)
        kb = qkv_b2[..., heads * HEAD_DIM : (heads + kv_heads) * HEAD_DIM].view(
            2, 64, kv_heads, HEAD_DIM
        )
        pos_b2 = torch.randint(0, seq_len, (128,), device="cuda", dtype=torch.long)
        qb_ref, kb_ref = zimage_native_qk_rmsnorm(qb, kb, norm_q, norm_k, HEAD_DIM)
        qb_ref, kb_ref = apply_flashinfer_rope_qk_inplace(
            q=qb_ref.clone(),
            k=kb_ref.clone(),
            cos_sin_cache=cos_sin,
            head_size=HEAD_DIM,
            is_neox=False,
            positions=pos_b2,
        )
        fused_b2 = zimage_native_qk_rmsnorm_rope(
            qb, kb, norm_q, norm_k, HEAD_DIM, cos_sin, positions=pos_b2
        )
        self.assertIsNotNone(fused_b2)
        self.assertTrue(torch.equal(fused_b2[0], qb_ref))
        self.assertTrue(torch.equal(fused_b2[1], kb_ref))

    def test_qk_rmsnorm_rope_fallback_on_unsupported_inputs(self):
        norm_q, norm_k = self._make_norm(3), self._make_norm(4)
        q = torch.randn(1, 32, 4, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 32, 4, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        # Missing cache
        self.assertIsNone(
            zimage_native_qk_rmsnorm_rope(q, k, norm_q, norm_k, HEAD_DIM, None)
        )
        # Wrong cache dtype (bf16 instead of fp32)
        bad_cs = torch.randn(32, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(
            zimage_native_qk_rmsnorm_rope(q, k, norm_q, norm_k, HEAD_DIM, bad_cs)
        )
        # Mismatched eps
        norm_k_diff = ZImageRMSNorm(HEAD_DIM, eps=1e-6).to(
            device="cuda", dtype=torch.bfloat16
        )
        good_cs = torch.randn(32, HEAD_DIM, device="cuda", dtype=torch.float32)
        self.assertIsNone(
            zimage_native_qk_rmsnorm_rope(q, k, norm_q, norm_k_diff, HEAD_DIM, good_cs)
        )

    def test_block_boundary_deferral_guard_respects_hooks(self):
        class _DummyBlock(torch.nn.Module):
            modulation = True
            enable_zimage_native_norm_fusion = True

        blocks = torch.nn.ModuleList([_DummyBlock(), _DummyBlock()])
        self.assertTrue(ZImageTransformer2DModel._can_defer_block_boundary(blocks))
        handle = blocks[0].register_forward_hook(lambda m, i, o: o)
        try:
            self.assertFalse(ZImageTransformer2DModel._can_defer_block_boundary(blocks))
        finally:
            handle.remove()
        self.assertTrue(ZImageTransformer2DModel._can_defer_block_boundary(blocks))


if __name__ == "__main__":
    unittest.main()
