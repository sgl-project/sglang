"""Gated delta rule decode and prefill at a batch whose sequence-heads exceed
65535.

CUDA grid axes 1 and 2 stop at 65535, so a kernel that puts batch x heads on
one of them fails to launch once the running batch reaches 4096 with 16 value
heads. Rows are independent, so a large launch must match the same rows run in
small chunks.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

B, H, HV, K, V = 4100, 4, 16, 16, 16  # B * HV = 65600 > 65535
CHUNK = 1025


def _rand(*shape, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestGdnDecodeLargeBatch(CustomTestCase):
    def test_packed_decode(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )

        mixed_qkv = _rand(B, 2 * H * K + HV * V, seed=0)
        a = _rand(B, HV, seed=1) * 0.5
        b = _rand(B, HV, seed=2)
        A_log = _rand(HV, seed=3)
        dt_bias = _rand(HV, seed=4)
        state0 = _rand(B, HV, V, K, seed=5) * 0.1
        indices = torch.arange(B, device="cuda", dtype=torch.int32)

        def run(rows):
            state = state0[rows].clone()
            out = mixed_qkv.new_empty(len(rows), 1, HV, V)
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed_qkv[rows].contiguous(),
                a=a[rows].contiguous(),
                b=b[rows].contiguous(),
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=state,
                out=out,
                ssm_state_indices=indices[: len(rows)].contiguous(),
                use_qk_l2norm_in_kernel=True,
            )
            return out, state

        out, state = run(torch.arange(B, device="cuda"))
        for start in range(0, B, CHUNK):
            rows = torch.arange(start, min(start + CHUNK, B), device="cuda")
            ref_out, ref_state = run(rows)
            torch.testing.assert_close(out[rows], ref_out, atol=0, rtol=0)
            torch.testing.assert_close(state[rows], ref_state, atol=0, rtol=0)

    def _qkvgb(self):
        q = _rand(B, 1, H, K, seed=10)
        k = _rand(B, 1, H, K, seed=11)
        v = _rand(B, 1, HV, V, seed=12)
        g = -torch.rand(B, 1, HV, device="cuda")
        beta = torch.rand(B, 1, HV, device="cuda")
        state0 = _rand(B, HV, V, K, seed=13) * 0.1
        return q, k, v, g, beta, state0

    def test_recurrent_forward(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule,
        )

        q, k, v, g, beta, state0 = self._qkvgb()

        def run(rows):
            return fused_recurrent_gated_delta_rule(
                q[rows],
                k[rows],
                v[rows],
                g[rows],
                beta[rows],
                initial_state=state0[rows].contiguous(),
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        out, state = run(torch.arange(B, device="cuda"))
        for start in range(0, B, CHUNK):
            rows = torch.arange(start, min(start + CHUNK, B), device="cuda")
            ref_out, ref_state = run(rows)
            torch.testing.assert_close(out[rows], ref_out, atol=0, rtol=0)
            torch.testing.assert_close(state[rows], ref_state, atol=0, rtol=0)

    def test_recurrent_update(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_update,
        )

        q, k, v, g, beta, state0 = self._qkvgb()

        def run(rows):
            state = state0[rows].contiguous()
            out = fused_recurrent_gated_delta_rule_update(
                q[rows],
                k[rows],
                v[rows],
                g[rows],
                beta[rows],
                initial_state_source=state,
                initial_state_indices=torch.arange(
                    len(rows), device="cuda", dtype=torch.int32
                ),
                use_qk_l2norm_in_kernel=True,
            )
            return out, state

        out, state = run(torch.arange(B, device="cuda"))
        for start in range(0, B, CHUNK):
            rows = torch.arange(start, min(start + CHUNK, B), device="cuda")
            ref_out, ref_state = run(rows)
            torch.testing.assert_close(out[rows], ref_out, atol=0, rtol=0)
            torch.testing.assert_close(state[rows], ref_state, atol=0, rtol=0)

    def test_chunked_prefill(self):
        """A ragged prefill of more sequences than 65535 / heads."""
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

        Kp = Vp = 64
        lens = torch.tensor([1 + i % 5 for i in range(B)], device="cuda")
        T = int(lens.sum())
        cu = torch.zeros(B + 1, device="cuda", dtype=torch.int32)
        cu[1:] = lens.cumsum(0)
        q = _rand(1, T, H, Kp, seed=20).bfloat16()
        k = _rand(1, T, H, Kp, seed=21).bfloat16()
        v = _rand(1, T, HV, Vp, seed=22).bfloat16()
        g = -torch.rand(1, T, HV, device="cuda")
        beta = torch.rand(1, T, HV, device="cuda").bfloat16()
        state0 = _rand(B, HV, Vp, Kp, seed=23) * 0.1

        def run(lo, hi):
            a, b = int(cu[lo]), int(cu[hi])
            state = state0[lo:hi].clone()
            o, _, _ = chunk_gated_delta_rule(
                *(t[:, a:b] for t in (q, k, v, g, beta)),
                initial_state=state,
                initial_state_indices=torch.arange(
                    hi - lo, device="cuda", dtype=torch.int32
                ),
                cu_seqlens=(cu[lo : hi + 1] - cu[lo]).contiguous(),
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            return o, state

        out, state = run(0, B)
        for lo in range(0, B, CHUNK):
            hi = min(lo + CHUNK, B)
            ref_out, ref_state = run(lo, hi)
            a, b = int(cu[lo]), int(cu[hi])
            torch.testing.assert_close(out[:, a:b], ref_out, atol=0, rtol=0)
            torch.testing.assert_close(state[lo:hi], ref_state, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
