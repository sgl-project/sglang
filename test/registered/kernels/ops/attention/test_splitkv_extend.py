"""CUDA ordinary causal extend over cached, non-contiguous BF16 KV."""

import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.attention.splitkv_extend import try_splitkv_extend
from sglang.kernels.ops.attention.verify_splitkv import _VK_CACHE
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.cuda.is_available()
    and not torch.version.hip
    and torch.cuda.get_device_capability()[0] >= 8,
    "SM80+",
)
class TestSplitKVExtend(CustomTestCase):
    def test_causal_extend(self):
        torch.manual_seed(37)
        max_prefix = 29632

        def ptr(x):
            return torch.tensor([0, x], device="cuda", dtype=torch.int32)

        kb, vb = torch.randn(
            2, max_prefix + 1, 4, 128, device="cuda", dtype=torch.bfloat16
        )
        indices = torch.randperm(max_prefix, device="cuda") + 1
        strided = indices.repeat_interleave(2)[::2]
        self.assertFalse(strided.is_contiguous())
        kb[0].fill_(torch.nan)
        vb[0].fill_(torch.nan)
        cache = dict(_VK_CACHE)
        # Cover both merge kernels with 8 and 16 splits.
        for n, m in (
            (4096, 1),
            (4097, 8),
            (4097, 9),
            (max_prefix, 4),
            (max_prefix, 38),
            (max_prefix, 64),
            (max_prefix, 65),
        ):
            with self.subTest(prefix=n, suffix=m):
                idx = indices[:n]
                q, k, v = torch.randn(
                    m, 36, 128, device="cuda", dtype=torch.bfloat16
                ).split([28, 4, 4], 1)
                ref = torch.empty_like(q)
                out = torch.empty_like(q)
                qo, kv = ptr(m).long(), ptr(n)
                scale = 128**-0.5
                if m == 65:
                    self.assertFalse(
                        try_splitkv_extend(q, k, v, out, kb, vb, qo, kv, idx, scale)
                    )
                    continue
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
                    try_splitkv_extend(
                        q, k, v, out, kb, vb, qo, ptr(4095), idx[:4095], scale
                    )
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
                    try_splitkv_extend(q, k, v, out, kb, vb, qo, kv, strided[:n], scale)
                )
        self.assertEqual(cache, _VK_CACHE)


if __name__ == "__main__":
    unittest.main()
