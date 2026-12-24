import itertools
import math
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _cu_seqlens(lengths):
    return torch.tensor(
        [0, *itertools.accumulate(lengths)], device="cuda", dtype=torch.int32
    )


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 8,
    "Requires the SM8x CuTe forward kernel",
)
class TestFlashAttnSm8xPackGQA(CustomTestCase):
    def test_pack_gqa(self):
        # Exercise automatic packing during decode and isolate the SM86/89
        # shared memory limit with the same head dimension without packing.
        self._check([1, 1], [37, 137], 256, 8, pack_gqa=None)
        self._check([1, 1], [37, 137], 256, 8, pack_gqa=False)
        # Cross a packed row tile boundary with nonzero sequence offsets.
        self._check([3, 33], [43, 69], 128, 4)
        self._check([17, 17], [128, 128], 256, 8, fixed=True)

    def _check(self, q_lens, k_lens, dim, group, pack_gqa=True, fixed=False):
        from sglang.kernels.ops.attention.flash_attn.cute import interface as fa

        torch.manual_seed(42)
        q = torch.randn(
            sum(q_lens), 2 * group, dim, device="cuda", dtype=torch.bfloat16
        )
        k = torch.randn(sum(k_lens), 2, dim, device="cuda", dtype=q.dtype)
        v = torch.randn_like(k)
        kwargs = dict(causal=True, pack_gqa=pack_gqa, return_lse=True)
        if fixed:
            out, lse = fa.flash_attn_func(
                *(x.unflatten(0, (len(q_lens), -1)) for x in (q, k, v)), **kwargs
            )
        else:
            out, lse = fa.flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=_cu_seqlens(q_lens),
                cu_seqlens_k=_cu_seqlens(k_lens),
                max_seqlen_q=max(q_lens),
                max_seqlen_k=max(k_lens),
                **kwargs,
            )

        outputs, lses = [], []
        for qi, ki, vi in zip(q.split(q_lens), k.split(k_lens), v.split(k_lens)):
            m, n = len(qi), len(ki)
            ki, vi = [
                x.float().repeat_interleave(group, dim=1).transpose(0, 1)
                for x in (ki, vi)
            ]
            scores = qi.float().transpose(0, 1) @ ki.transpose(1, 2) / math.sqrt(dim)
            mask = torch.ones((m, n), device=q.device, dtype=torch.bool).triu(n - m + 1)
            scores.masked_fill_(mask, -torch.inf)
            outputs.append((scores.softmax(-1) @ vi).transpose(0, 1))
            lses.append(scores.logsumexp(dim=-1))

        expected_lse = torch.stack(lses) if fixed else torch.cat(lses, dim=1)
        torch.testing.assert_close(
            out.reshape_as(q).float(), torch.cat(outputs), atol=0.015, rtol=0.02
        )
        torch.testing.assert_close(lse, expected_lse, atol=0.001, rtol=0.001)


if __name__ == "__main__":
    unittest.main()
