import unittest

import torch

from sglang.multimodal_gen.runtime.layers.rotary_embedding import RotaryEmbedding
from sglang.multimodal_gen.runtime.models.dits.zimage import (
    ZImageRMSNorm,
    zimage_native_qk_rmsnorm,
)

HEAD_DIM = 128


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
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

    def _make_packed(self, seq, heads, seed):
        torch.manual_seed(seed)
        total = 3 * heads * HEAD_DIM
        qkv = torch.randn(1, seq, total, device="cuda").to(torch.bfloat16)
        q = qkv[:, :, : heads * HEAD_DIM].view(1, seq, heads, HEAD_DIM)
        k = qkv[:, :, heads * HEAD_DIM : 2 * heads * HEAD_DIM].view(
            1, seq, heads, HEAD_DIM
        )
        cache = torch.randn(seq, HEAD_DIM, device="cuda") * 0.3
        return q, k, cache

    def _fused_or_skip(self, q, k, cache, norm_q, norm_k, positions=None):
        from sglang.kernels.ops.diffusion import (
            can_use_zimage_strided_qknorm_rope,
            zimage_strided_qknorm_rope,
        )

        wq, wk = norm_q.weight, norm_k.weight
        if not can_use_zimage_strided_qknorm_rope(q, k, wq, wk, cache, positions):
            self.skipTest("fused kernel not available on this device")
        return zimage_strided_qknorm_rope(
            q, k, wq, wk, cache, norm_q.variance_epsilon, positions
        )

    def test_fused_qknorm_rope_matches_the_two_launch_path(self):
        norm_q, norm_k = self._make_norm(1), self._make_norm(2)
        q, k, cache = self._make_packed(96, 4, 3)
        with torch.no_grad():
            q_out, k_out = self._fused_or_skip(q, k, cache, norm_q, norm_k)
        self.assertTrue(q_out.is_contiguous() and k_out.is_contiguous())

        rotary = RotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=False,
            use_precomputed_cache=False,
        ).cuda()
        with torch.no_grad():
            normed_q, normed_k = zimage_native_qk_rmsnorm(
                q, k, norm_q, norm_k, HEAD_DIM
            )
            ref_q, ref_k = rotary(query=normed_q, key=normed_k, cos_sin_cache=cache)
        self.assertTrue(torch.equal(q_out, ref_q))
        self.assertTrue(torch.equal(k_out, ref_k))

    def test_fused_qknorm_rope_reads_positions(self):
        norm_q, norm_k = self._make_norm(4), self._make_norm(5)
        q, k, cache = self._make_packed(32, 4, 6)
        positions = torch.randint(0, 32, (32,), device="cuda", dtype=torch.int64)
        with torch.no_grad():
            q_out, k_out = self._fused_or_skip(
                q, k, cache, norm_q, norm_k, positions=positions
            )
        rotary = RotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=False,
            use_precomputed_cache=False,
        ).cuda()
        with torch.no_grad():
            normed_q, normed_k = zimage_native_qk_rmsnorm(
                q, k, norm_q, norm_k, HEAD_DIM
            )
            ref_q, ref_k = rotary(
                query=normed_q, key=normed_k, cos_sin_cache=cache, positions=positions
            )
        self.assertTrue(torch.equal(q_out, ref_q))
        self.assertTrue(torch.equal(k_out, ref_k))

    def test_fused_qknorm_rope_predicate_rejects_unsupported_operands(self):
        from sglang.kernels.ops.diffusion import can_use_zimage_strided_qknorm_rope

        norm_q, norm_k = self._make_norm(7), self._make_norm(8)
        q, k, cache = self._make_packed(16, 4, 9)
        wq, wk = norm_q.weight, norm_k.weight
        with torch.no_grad():
            self.assertTrue(can_use_zimage_strided_qknorm_rope(q, k, wq, wk, cache))
            self.assertFalse(
                can_use_zimage_strided_qknorm_rope(
                    q, k, wq, wk, cache.to(torch.float16)
                )
            )
            self.assertFalse(
                can_use_zimage_strided_qknorm_rope(q, k, wq, wk, cache[:, :64])
            )
            self.assertFalse(
                can_use_zimage_strided_qknorm_rope(
                    q.transpose(1, 2), k.transpose(1, 2), wq, wk, cache
                )
            )
            positions = torch.arange(16, device=q.device).view(1, 16)
            self.assertFalse(
                can_use_zimage_strided_qknorm_rope(q, k, wq, wk, cache, positions)
            )

    @torch.no_grad()
    def test_fused_qknorm_rope_preserves_bf16_reduction_at_midpoint(self):
        norm_q, norm_k = self._make_norm(13), self._make_norm(14)
        norm_q.weight.fill_(1)
        norm_k.weight.fill_(1)
        q, k, cache = self._make_packed(96, 4, 15)
        # The small squares disappear in the native serial accumulation, but
        # can survive a different FP32 reduction order and break a BF16 tie.
        for tensor in (q, k):
            tensor.zero_()
            tensor[..., 0] = 128
            tensor[..., 1:7] = 1 / 32
            tensor[..., 7] = 8
        cache[:, :64] = 1
        cache[:, 64:] = 0
        actual = self._fused_or_skip(q, k, cache, norm_q, norm_k)
        normed = zimage_native_qk_rmsnorm(q, k, norm_q, norm_k, HEAD_DIM)
        rotary = RotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=False,
            use_precomputed_cache=False,
        ).cuda()
        expected = rotary(query=normed[0], key=normed[1], cos_sin_cache=cache)
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))

    @torch.no_grad()
    def test_warm_fused_dispatch_does_not_run_native_norm(self):
        from unittest.mock import patch

        from sglang.kernels.ops.diffusion import BitExactFusionGate
        from sglang.multimodal_gen.runtime.models.dits import zimage

        norm_q, norm_k = self._make_norm(10), self._make_norm(11)
        q, k, cache = self._make_packed(96, 30, 12)
        cos, sin = cache.chunk(2, dim=-1)
        complex_freqs = torch.complex(cos, sin)
        rotary = RotaryEmbedding(
            head_size=HEAD_DIM,
            rotary_dim=HEAD_DIM,
            is_neox_style=False,
            use_precomputed_cache=False,
        ).cuda()
        gate = BitExactFusionGate("test Z-Image QK RoPE", per_signature=True)
        args = (q, k, norm_q, norm_k, HEAD_DIM, rotary, cache, None, complex_freqs)
        with patch.object(zimage, "_ZIMAGE_STRIDED_QK_ROPE", gate):
            cold = zimage.zimage_fused_qknorm_rope(*args)
            self.assertIsNotNone(cold)
            self.assertTrue(gate.verified_sigs)
            with patch.object(
                zimage,
                "zimage_native_qk_rmsnorm",
                side_effect=AssertionError("warm path ran native norm"),
            ):
                warm = zimage.zimage_fused_qknorm_rope(*args)
                self.assertIsNotNone(warm)
                for a, b in zip(cold, warm, strict=True):
                    self.assertTrue(
                        torch.equal(a.view(torch.int16), b.view(torch.int16))
                    )
                norm_k.variance_epsilon = 3.0
                self.assertIsNone(zimage.zimage_fused_qknorm_rope(*args))


if __name__ == "__main__":
    unittest.main()
