"""Triton attention state merge: reference values and empty-state handling."""

import unittest

import torch

from sglang.kernels.ops.attention.merge_state import merge_state_triton
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


def _reference(prefix, p_lse, suffix, s_lse):
    lse = torch.logaddexp(p_lse, s_lse)
    p_w = torch.nan_to_num((p_lse - lse).exp(), nan=0.0).unsqueeze(-1)
    s_w = torch.nan_to_num((s_lse - lse).exp(), nan=0.0).unsqueeze(-1)
    return prefix.float() * p_w + suffix.float() * s_w, lse


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMergeStateTriton(CustomTestCase):
    def _states(self, num_tokens=6, num_heads=4, head_size=80, dtype=torch.bfloat16):
        torch.manual_seed(0)
        prefix = torch.randn(
            num_tokens, num_heads, head_size, device="cuda", dtype=dtype
        )
        suffix = torch.randn_like(prefix)
        p_lse = torch.randn(num_tokens, num_heads, device="cuda", dtype=torch.float32)
        s_lse = torch.randn_like(p_lse)
        return prefix, p_lse, suffix, s_lse

    def test_matches_reference(self):
        prefix, p_lse, suffix, s_lse = self._states()
        out, out_lse = merge_state_triton(prefix, p_lse, suffix, s_lse)
        ref, ref_lse = _reference(prefix, p_lse, suffix, s_lse)
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_lse, ref_lse, atol=1e-5, rtol=1e-5)

    def test_one_empty_state_returns_the_other(self):
        prefix, p_lse, suffix, s_lse = self._states()
        prefix[0] = 0
        p_lse[0] = -torch.inf
        suffix[1] = 0
        s_lse[1] = torch.inf  # FA2 reports an empty split as +inf
        out, out_lse = merge_state_triton(prefix, p_lse, suffix, s_lse)
        torch.testing.assert_close(out[0], suffix[0])
        torch.testing.assert_close(out_lse[0], s_lse[0])
        torch.testing.assert_close(out[1], prefix[1])
        torch.testing.assert_close(out_lse[1], p_lse[1])

    def test_both_empty_states_merge_to_empty_state(self):
        # Zero-length padded slots: both splits are empty, so the merge must be
        # the empty state (output 0, lse -inf) and must not produce NaN.
        prefix, p_lse, suffix, s_lse = self._states()
        prefix[2:] = 0
        suffix[2:] = 0
        p_lse[2:4] = -torch.inf
        s_lse[2:4] = -torch.inf
        p_lse[4:] = torch.inf
        s_lse[4:] = -torch.inf
        out, out_lse = merge_state_triton(prefix, p_lse, suffix, s_lse)
        self.assertFalse(out.isnan().any())
        self.assertFalse(out_lse.isnan().any())
        self.assertTrue(torch.equal(out[2:], torch.zeros_like(out[2:])))
        self.assertTrue(
            torch.equal(out_lse[2:], torch.full_like(out_lse[2:], -torch.inf))
        )
        ref, ref_lse = _reference(prefix[:2], p_lse[:2], suffix[:2], s_lse[:2])
        torch.testing.assert_close(out[:2].float(), ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out_lse[:2], ref_lse, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
