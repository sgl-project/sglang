"""CUDA ordinary causal extend over cached, non-contiguous BF16 KV."""

import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.splitkv_extend import try_splitkv_extend
from sglang.kernels.ops.attention.verify_splitkv import _VK_CACHE
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available()
    and not torch.version.hip
    and torch.cuda.get_device_capability()[0] >= 8,
    "SM80+",
)
class TestSplitKVExtend(CustomTestCase):
    def test_causal_extend(self):
        torch.manual_seed(37)
        n = 4097

        def ptr(x):
            return torch.tensor([0, x], device="cuda", dtype=torch.int32)

        kb, vb = torch.randn(2, n + 1, 4, 128, device="cuda", dtype=torch.bfloat16)
        idx = torch.randperm(n, device="cuda") + 1
        strided = idx.repeat_interleave(2)[::2]
        self.assertEqual(strided.shape, idx.shape)
        self.assertFalse(strided.is_contiguous())
        kb[0].fill_(torch.nan)
        vb[0].fill_(torch.nan)
        cache = dict(_VK_CACHE)
        for m in (1, 4, 8, 9, 38, 64):
            with self.subTest(m=m):
                q, k, v = torch.randn(
                    m, 36, 128, device="cuda", dtype=torch.bfloat16
                ).split([28, 4, 4], 1)
                ref = torch.empty_like(q)
                out = torch.empty_like(q)
                qo, kv = ptr(m).long(), ptr(n)
                scale = 128**-0.5
                extend_attention_fwd(
                    q,
                    k,
                    v,
                    ref,
                    kb,
                    vb,
                    qo,
                    kv,
                    idx,
                    None,
                    True,
                    None,
                    m,
                    1.0,
                    1.0,
                    sm_scale=scale,
                    extend_seq_lens_cpu=[m],
                )
                self.assertTrue(
                    try_splitkv_extend(q, k, v, out, kb, vb, qo, kv, idx, scale)
                )
                torch.testing.assert_close(out, ref, atol=0.002, rtol=0.02)
                self.assertFalse(
                    try_splitkv_extend(q, k, v, out, kb, vb, qo, kv, idx[:4095], scale)
                )
                # A future token may only change its own row here.
                if m > 1:
                    changed = torch.empty_like(q)
                    k[-1].zero_()
                    v[-1].fill_(128)
                    self.assertTrue(
                        try_splitkv_extend(q, k, v, changed, kb, vb, qo, kv, idx, scale)
                    )
                    self.assertTrue(torch.equal(changed[:-1], out[:-1]))
                    self.assertFalse(torch.equal(changed[-1], out[-1]))
                self.assertFalse(
                    try_splitkv_extend(q, k, v, out, kb, vb, qo, kv, strided, scale)
                )
        self.assertEqual(cache, _VK_CACHE)


if __name__ == "__main__":
    unittest.main()
