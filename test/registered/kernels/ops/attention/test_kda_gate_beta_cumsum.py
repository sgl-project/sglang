import unittest

import torch

from sglang.kernels.ops.attention.fla.kda import chunk_kda, kda_gate_chunk_cumsum
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestKDAGateBetaCumsum(unittest.TestCase):
    @torch.inference_mode()
    def test_gate_cumsum_beta_matches_separate_sigmoid(self):
        torch.manual_seed(42)
        for cu_seqlens, chunks, batch, tokens in (
            (None, None, 2, 65),
            (
                torch.tensor([0, 0, 1, 65, 130], device="cuda", dtype=torch.int32),
                torch.tensor(
                    [[1, 0], [2, 0], [3, 0], [3, 1]], device="cuda", dtype=torch.int32
                ),
                1,
                130,
            ),
        ):
            heads, dim = 3, 128
            gate = torch.randn(
                batch, tokens, heads, dim, device="cuda", dtype=torch.bfloat16
            )
            a_log = torch.randn(heads, device="cuda")
            bias = torch.randn(heads * dim, device="cuda")
            packed = torch.randn(
                batch, tokens, 4 * heads + 7, device="cuda", dtype=torch.bfloat16
            )
            beta = packed[..., 2 : 2 + heads]
            for lower_bound in (None, -5.0):
                with self.subTest(
                    varlen=cu_seqlens is not None, lower_bound=lower_bound
                ):
                    kwargs = dict(
                        A_log=a_log,
                        chunk_size=64,
                        dt_bias=bias,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunks,
                        lower_bound=lower_bound,
                    )
                    expected_gate = kda_gate_chunk_cumsum(gate, **kwargs)
                    actual_gate, actual_beta = kda_gate_chunk_cumsum(
                        gate, beta=beta, **kwargs
                    )
                    torch.testing.assert_close(
                        actual_gate, expected_gate, atol=1e-4, rtol=1e-6
                    )
                    torch.testing.assert_close(
                        actual_beta, beta.float().sigmoid(), atol=0, rtol=0
                    )
                    self.assertEqual(actual_beta.dtype, torch.float32)

    @torch.inference_mode()
    def test_gate_cumsum_beta_is_bit_identical_to_torch_sigmoid(self):
        heads, dim = 2, 128
        bits = torch.arange(1 << 16, device="cuda").to(torch.int16)
        beta = bits.view(torch.bfloat16)
        beta = beta[beta.isfinite()].view(1, -1, heads)
        tokens = beta.shape[1]
        gate = torch.zeros(1, tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
        a_log = torch.zeros(heads, device="cuda")
        for cu_seqlens in (
            None,
            torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
        ):
            with self.subTest(varlen=cu_seqlens is not None):
                _, actual = kda_gate_chunk_cumsum(
                    gate, A_log=a_log, chunk_size=64, cu_seqlens=cu_seqlens, beta=beta
                )
                torch.testing.assert_close(
                    actual, beta.float().sigmoid(), atol=0, rtol=0
                )

    @torch.inference_mode()
    def test_chunk_raw_beta_matches_activated_beta_and_final_state(self):
        torch.manual_seed(17)
        tokens, heads, dim = 68, 2, 64
        shape = (1, tokens, heads, dim)
        q, k, v, gate = [
            torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4)
        ]
        packed = torch.randn(
            1,
            tokens,
            3 * heads * dim + heads + 2 * dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        layouts = (
            torch.randn(1, tokens, heads, device="cuda", dtype=torch.bfloat16),
            torch.randn(
                1, heads, tokens, device="cuda", dtype=torch.bfloat16
            ).transpose(1, 2),
            packed[..., 3 * heads * dim : 3 * heads * dim + heads],
        )
        a_log = torch.zeros(heads, device="cuda")
        bias = torch.randn(heads * dim, device="cuda")
        cu_seqlens = torch.tensor([0, 3, tokens], device="cuda", dtype=torch.int32)
        state = torch.randn(2, heads, dim, dim, device="cuda") * 0.01
        indices = torch.arange(2, device="cuda", dtype=torch.int32)
        for beta in layouts:
            for fused_gate in (False, True):
                with self.subTest(stride=beta.stride(), fused_gate=fused_gate):
                    kwargs = dict(
                        q=q,
                        k=k,
                        scale=dim**-0.5,
                        use_qk_l2norm_in_kernel=True,
                        initial_state_indices=indices,
                        cu_seqlens=cu_seqlens,
                        A_log=a_log if fused_gate else None,
                        dt_bias=bias if fused_gate else None,
                        lower_bound=-5.0 if fused_gate else None,
                    )
                    g = (
                        gate
                        if fused_gate
                        else -torch.nn.functional.softplus(gate.float())
                    )
                    expected_state, actual_state = state.clone(), state.clone()
                    expected = chunk_kda(
                        v=v.clone(),
                        g=g.clone(),
                        beta=beta.float().sigmoid(),
                        initial_state=expected_state,
                        **kwargs,
                    )
                    actual = chunk_kda(
                        v=v.clone(),
                        g=g.clone(),
                        beta=beta,
                        beta_is_raw=True,
                        initial_state=actual_state,
                        **kwargs,
                    )
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    torch.testing.assert_close(
                        actual_state, expected_state, atol=0, rtol=0
                    )

    @torch.inference_mode()
    def test_chunk_kda_unbounded_strong_gate_matches_reference_and_large_grid(self):
        """Unbounded strong-decay KDA prefill must match step-by-step recurrence across grid sizes."""
        torch.manual_seed(23)
        tokens, heads, dim = 64, 2, 64
        scale = dim**-0.5
        q, k, v, gate = [
            torch.randn(1, tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
            for _ in range(4)
        ]
        beta = torch.randn(1, tokens, heads, device="cuda", dtype=torch.bfloat16)
        # exp(A_log) ~ 200 matches Kimi-Linear-48B's first KDA layer (lower_bound=None).
        a_log = torch.full((heads,), 5.3, device="cuda", dtype=torch.float32)
        dt_bias = torch.randn(heads * dim, device="cuda", dtype=torch.float32)

        def recurrent_ref(cu_seqlens, init_state):
            q_f = q.float()
            k_f = k.float()
            q_f = q_f * torch.rsqrt((q_f * q_f).sum(dim=-1, keepdim=True) + 1e-6)
            k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
            v_f = v.float()
            g_f = -torch.exp(a_log)[None, None, :, None] * torch.nn.functional.softplus(
                gate.float() + dt_bias.view(1, 1, heads, dim)
            )
            beta_f = beta.float().sigmoid()
            state_out = init_state.float().clone()
            out = torch.empty_like(v_f)
            ranges = (
                [(0, tokens)]
                if cu_seqlens is None
                else [
                    (int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item()))
                    for i in range(cu_seqlens.numel() - 1)
                ]
            )
            for seq_idx, (bos, eos) in enumerate(ranges):
                s = state_out[seq_idx]
                for t in range(bos, eos):
                    s = s * torch.exp(g_f[0, t])[:, None, :]
                    v_pred = (s * k_f[0, t, :, None, :]).sum(dim=-1)
                    delta = beta_f[0, t, :, None] * (v_f[0, t] - v_pred)
                    s = s + delta[:, :, None] * k_f[0, t, :, None, :]
                    out[0, t] = scale * (s * q_f[0, t, :, None, :]).sum(dim=-1)
                state_out[seq_idx] = s
            return out, state_out

        for cu_seqlens in (
            None,
            torch.tensor([0, 19, tokens], device="cuda", dtype=torch.int32),
        ):
            num_seqs = 1 if cu_seqlens is None else cu_seqlens.numel() - 1
            init_state = torch.randn(num_seqs, heads, dim, dim, device="cuda") * 0.05
            indices = torch.arange(num_seqs, device="cuda", dtype=torch.int32)
            with self.subTest(varlen=cu_seqlens is not None):
                ref_out, ref_state = recurrent_ref(cu_seqlens, init_state)
                actual_state = init_state.clone()
                actual = chunk_kda(
                    q=q.clone(),
                    k=k.clone(),
                    v=v.clone(),
                    g=gate.clone(),
                    beta=beta.clone(),
                    beta_is_raw=True,
                    scale=scale,
                    use_qk_l2norm_in_kernel=True,
                    initial_state=actual_state,
                    initial_state_indices=indices,
                    cu_seqlens=cu_seqlens,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    lower_bound=None,
                )
                torch.testing.assert_close(
                    actual.float(), ref_out, atol=1e-2, rtol=1e-2
                )
                torch.testing.assert_close(
                    actual_state, ref_state, atol=1e-2, rtol=1e-2
                )

        # Also check batch invariance across the 256-CTA _is_small_kda_grid cutoff.
        large_b = 129  # 129 * 1 * 2 = 258 CTAs > 256 (_small_grid=False)
        small_state = torch.randn(1, heads, dim, dim, device="cuda") * 0.05
        large_state = small_state.expand(large_b, -1, -1, -1).contiguous()
        small_out = chunk_kda(
            q=q.clone(),
            k=k.clone(),
            v=v.clone(),
            g=gate.clone(),
            beta=beta.clone(),
            beta_is_raw=True,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            initial_state=small_state,
            initial_state_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=None,
        )
        large_out = chunk_kda(
            q=q.expand(large_b, -1, -1, -1).contiguous(),
            k=k.expand(large_b, -1, -1, -1).contiguous(),
            v=v.expand(large_b, -1, -1, -1).contiguous(),
            g=gate.expand(large_b, -1, -1, -1).contiguous(),
            beta=beta.expand(large_b, -1, -1).contiguous(),
            beta_is_raw=True,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            initial_state=large_state,
            initial_state_indices=torch.arange(
                large_b, device="cuda", dtype=torch.int32
            ),
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=None,
        )
        torch.testing.assert_close(
            small_out[0].float(), large_out[0].float(), atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(small_state[0], large_state[0], atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
