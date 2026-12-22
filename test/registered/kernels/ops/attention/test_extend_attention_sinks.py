import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestExtendAttentionSinks(CustomTestCase):
    def test_extend_attention_sink_lse(self):
        """The sink can dominate the KV logits or be the only visible logit."""
        device = get_device()
        q = torch.zeros((3, 4, 64), dtype=torch.float16, device=device)
        q[0, 0] = -16  # exp(0 - (-128)) would overflow an FP32 denominator.
        q[0, 1] = -2.625  # exp(-21 - (-1)) underflows if cast to FP16 before P.V.
        k = torch.ones((3, 1, 64), dtype=q.dtype, device=device)
        v = torch.ones_like(k)
        v[:, 0, 0] = 32768  # The second head's output is still representable.
        sinks = torch.tensor([0.0, -1.0, -torch.inf, -1e30], device=device)
        mask = torch.tensor(
            [[1, 0, 0], [0, 0, 0], [1, 1, 1]], dtype=torch.bool, device=device
        )
        scores = torch.einsum("qhd,kd->qhk", q.float(), k[:, 0].float()) / 8
        scores.masked_fill_(~mask[:, None, :], -torch.inf)
        scores = torch.cat([scores, sinks.expand(3, -1).unsqueeze(-1)], dim=-1)
        expected_lse = torch.logsumexp(scores, dim=-1)
        weights = torch.softmax(scores, dim=-1)[..., :-1]
        weights[1] = 0  # No visible KV, including on the head with a disabled sink.
        expected = torch.einsum("qhk,kd->qhd", weights, v[:, 0].float())
        indptr = torch.tensor([0, 3], dtype=torch.int32, device=device)
        indices = torch.arange(3, device=device)
        common = dict(
            k_buffer=k,
            v_buffer=v,
            k_scale=1.0,
            v_scale=1.0,
            qo_indptr=indptr,
            max_len_extend=3,
            custom_mask=mask.flatten(),
            mask_indptr=torch.tensor([0, mask.numel()], device=device),
            is_causal=True,
            sinks=sinks,
        )
        for unified in (False, True):
            with self.subTest(unified=unified):
                o = torch.empty_like(q)
                lse = torch.empty_like(expected_lse)
                if unified:
                    extend_attention_fwd_unified(
                        q,
                        o,
                        kv_indptr=indptr,
                        kv_indices=indices,
                        prefix_lens=indptr[:1],
                        lse=lse,
                        **common,
                    )
                else:
                    extend_attention_fwd(
                        q,
                        k,
                        v,
                        o,
                        kv_indptr=torch.zeros_like(indptr),
                        kv_indices=indices[:0],
                        lse_extend=lse,
                        **common,
                    )
                torch.testing.assert_close(lse, expected_lse)
                torch.testing.assert_close(o.float(), expected, atol=1e-7, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
