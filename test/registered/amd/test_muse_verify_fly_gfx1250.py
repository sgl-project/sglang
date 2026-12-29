"""gfx1250 FlyDSL Muse verify attention against a float reference.

muse_verify_fly_gfx1250 serves the TP8 Muse Spark verify shapes (2 KV heads, GQA 8, head_dim 64, 8 verify tokens,
FP8 e4m3 paged KV, page 16): sliding layers from 12 requests and, since the full-layer route, full layers up to 32
requests. The reference dequantizes K / V and keeps Q / P in float, so the tolerance covers the kernel's FP8 Q and P.
"""

import math
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")


def _is_gfx1250() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    )


QL, GQA, HD, PAGE, KVH = 8, 8, 64, 16, 2


def _make_case(num_seqs, max_len, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    lens = torch.randint(QL + 1, max_len + 1, (num_seqs,), generator=g, device="cuda")
    pages_per_seq = (max_len + PAGE - 1) // PAGE
    num_pages = num_seqs * pages_per_seq
    perm = torch.randperm(num_pages, generator=g, device="cuda").to(torch.int32)
    block_table = perm.view(num_seqs, pages_per_seq).contiguous()
    k = (torch.randn(num_pages, PAGE, KVH, HD, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    v = (torch.randn(num_pages, PAGE, KVH, HD, generator=g, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    # Peaked scores (|q.k| * scale ~ 3) so the softmax is far from uniform and a wrong scale or mask shows.
    q = (torch.randn(num_seqs * QL, KVH * GQA, HD, generator=g, device="cuda") * 3).to(
        torch.bfloat16
    )
    return q, k, v, lens.to(torch.int32), block_table


def _reference(q, k, v, lens, block_table, scale, window, k_descale, v_descale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for b, length in enumerate(lens.tolist()):
        pages = block_table[b, : (length + PAGE - 1) // PAGE].long()
        kb = k[pages].float().reshape(-1, KVH, HD)[:length] * k_descale
        vb = v[pages].float().reshape(-1, KVH, HD)[:length] * v_descale
        pos = torch.arange(length, device=q.device)
        absq = torch.arange(length - QL, length, device=q.device)
        allowed = pos[None, :] <= absq[:, None]
        if window > 0:
            allowed &= absq[:, None] - pos[None, :] < window
        qb = q[b * QL : (b + 1) * QL].float().view(QL, KVH, GQA, HD)
        s = torch.einsum("tkgd,nkd->tkgn", qb, kb) * scale
        s = s.masked_fill(~allowed[:, None, None, :], float("-inf"))
        o = torch.einsum("tkgn,nkd->tkgd", s.softmax(-1), vb)
        out[b * QL : (b + 1) * QL] = o.reshape(QL, KVH * GQA, HD)
    return out


@unittest.skipUnless(_is_gfx1250(), "gfx1250 only")
class TestMuseVerifyFlyGfx1250(CustomTestCase):
    def _check(self, num_seqs, max_len, window, splits, seed=0):
        from sglang.kernels.ops.attention import muse_verify_fly_gfx1250 as fly

        q, k, v, lens, block_table = _make_case(num_seqs, max_len, seed)
        self.assertTrue(fly.applies(q, k, v, lens, block_table, window, splits))
        scale = 1.0 / math.sqrt(HD)
        k_descale = torch.tensor([0.75], device="cuda")
        v_descale = torch.tensor([1.25], device="cuda")
        out = torch.empty_like(q)
        fly.muse_verify_fly(
            q, k, v, out, lens, block_table, scale, window, k_descale, v_descale,
            splits=splits, defer_reduce=False,
        )  # fmt: skip
        ref = _reference(
            q,
            k,
            v,
            lens,
            block_table,
            scale,
            window,
            k_descale.item(),
            v_descale.item(),
        )
        self.assertTrue(torch.isfinite(out).all())
        err = (out.float() - ref).abs()
        peak = ref.abs().amax().item()
        # FP8 Q and P bound the worst element; the mean error is what separates a wrong mask or scale.
        self.assertLess(err.amax().item(), 0.08 * peak)
        self.assertLess(err.mean().item(), 5e-3 * peak)

    def test_full_layers(self):
        # The full-layer route: up to 32 requests, 16 / 8 / 4 splits by request count.
        for num_seqs, splits in ((8, 16), (16, 8), (32, 4)):
            with self.subTest(num_seqs=num_seqs, splits=splits):
                self._check(num_seqs, 4096, 0, splits, seed=num_seqs)

    def test_sliding_layers(self):
        for num_seqs, splits in ((16, 4), (64, 2)):
            with self.subTest(num_seqs=num_seqs, splits=splits):
                self._check(num_seqs, 6000, 2047, splits, seed=100 + num_seqs)


if __name__ == "__main__":
    unittest.main()
