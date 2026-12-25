"""Grouped decode with latent values and a separate rotary key suffix."""

import unittest

import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMLADecode(CustomTestCase):
    def test_key_value_widths(self):
        """Only the latent prefix of the MLA key participates in the value dot."""
        torch.manual_seed(42)
        lengths = (17, 129)
        heads, splits = 32, 4
        indptr = torch.tensor(
            [0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32
        )
        indices = torch.randperm(sum(lengths), device="cuda")
        counts = torch.tensor([1, splits], device="cuda", dtype=torch.int32)
        for dk, dv, mla in (
            (320, 256, True),
            (288, 256, True),
            (576, 512, True),
            (320, 256, False),
        ):
            with self.subTest(dk=dk, dv=dv, mla=mla):
                q = torch.randn(2, heads, dk, device="cuda", dtype=torch.bfloat16)
                k = q.new_empty(sum(lengths), 1, dk).normal_()
                v = k[..., :dv] if mla else q.new_empty(sum(lengths), 1, dv).normal_()
                out = q.new_empty(2, heads, dv)
                scale = dk**-0.5
                decode_attention_fwd(
                    q,
                    k,
                    v,
                    out,
                    indptr,
                    indices,
                    torch.empty(
                        2, heads, splits, dv, device="cuda", dtype=torch.float32
                    ),
                    torch.empty(2, heads, splits, device="cuda", dtype=torch.float32),
                    counts,
                    splits,
                    scale,
                    1.0,
                    1.0,
                    has_mla=mla,
                )
                for b, slots in enumerate(indices.split(lengths)):
                    scores = q[b].float() @ k[slots, 0].float().T
                    expected = (scores * scale).softmax(-1) @ v[slots, 0].float()
                    torch.testing.assert_close(
                        out[b].float(), expected, atol=1e-2, rtol=1e-2
                    )


if __name__ == "__main__":
    unittest.main()
