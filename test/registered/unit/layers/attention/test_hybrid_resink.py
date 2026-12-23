"""Unit tests for opt-in ReSink-Skip boundary reconstruction on hybrid GDN backends."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.resink import (
    apply_gdn_resink_readout,
    compute_gdn_cold_start_readout,
    prepare_gdn_resink_plan,
    resink_conv_has_initial_state,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _reference_gdn_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference step-by-step Gated Delta Rule for a single sequence `[T, H, D]`."""
    seq_len, num_v_heads, head_v_dim = v.shape
    head_k_dim = q.shape[-1]
    scale = head_k_dim**-0.5

    qf = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * scale
    kf = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    if qf.shape[1] != num_v_heads:
        qf = qf.repeat_interleave(num_v_heads // qf.shape[1], dim=1)
    if kf.shape[1] != num_v_heads:
        kf = kf.repeat_interleave(num_v_heads // kf.shape[1], dim=1)

    vf = v.float()
    gf = g.float()
    bf = beta.float()

    state = initial_state.float().clone()  # [Hv, Dk, Dv]
    outs = []
    for t in range(seq_len):
        decay = torch.exp(gf[t])[:, None, None]  # [Hv, 1, 1]
        state = state * decay
        kt = kf[t]  # [Hv, Dk]
        vt = vf[t]  # [Hv, Dv]
        bt = bf[t][:, None]  # [Hv, 1]
        proj = torch.einsum("hd,hdv->hv", kt, state)
        delta = bt * (vt - proj)
        state = state + torch.einsum("hd,hv->hdv", kt, delta)
        ot = torch.einsum("hd,hdv->hv", qf[t], state)
        outs.append(ot)

    out = (
        torch.stack(outs, dim=0).to(v.dtype)
        if outs
        else v.new_zeros((0, num_v_heads, head_v_dim))
    )
    return out, state.to(initial_state.dtype)


class TestHybridReSink(CustomTestCase):
    def test_conv_has_initial_state_flag_behavior(self):
        prefix_lens = torch.tensor([0, 64, 0, 128], dtype=torch.int32)
        retained = torch.tensor([True, False, False, True], dtype=torch.bool)

        # Disabled: exact main behavior `(prefix > 0) | retained`.
        disabled = resink_conv_has_initial_state(
            extend_prefix_lens=prefix_lens,
            retained_recurrent_state=retained,
            enable_hybrid_resink=False,
        )
        self.assertTrue(
            torch.equal(disabled, torch.tensor([True, True, False, True]))
        )

        # Enabled: zero-pad short conv only on post-eviction boundary sequences.
        enabled = resink_conv_has_initial_state(
            extend_prefix_lens=prefix_lens,
            retained_recurrent_state=retained,
            enable_hybrid_resink=True,
        )
        self.assertTrue(
            torch.equal(enabled, torch.tensor([False, True, False, False]))
        )

        # No retained_recurrent_state tensor: identical regardless of flag.
        no_ret_off = resink_conv_has_initial_state(prefix_lens, None, False)
        no_ret_on = resink_conv_has_initial_state(prefix_lens, None, True)
        self.assertTrue(torch.equal(no_ret_off, no_ret_on))

    def test_gdn_resink_skip_mixed_batch_and_zero_len_padding(self):
        torch.manual_seed(0)
        # Mixed batch:
        #   seq0: retained=True,  len=5  (multi-token post-eviction extend)
        #   seq1: retained=False, len=4  (normal extend, must stay untouched)
        #   seq2: retained=True,  len=1  (single-token boundary extend)
        #   seq3: retained=False, len=0  (padded empty trailing slot)
        lens = [5, 4, 1, 0]
        total_tokens = sum(lens)
        query_start_loc = torch.tensor([0, 5, 9, 10, 10], dtype=torch.int32)
        retained = torch.tensor([True, False, True, False], dtype=torch.bool)

        hq, hk, hv = 2, 2, 4
        dk, dv = 8, 8
        q = torch.randn(1, total_tokens, hq, dk, dtype=torch.float32)
        k = torch.randn(1, total_tokens, hk, dk, dtype=torch.float32)
        v = torch.randn(1, total_tokens, hv, dv, dtype=torch.float32)
        g = -torch.rand(1, total_tokens, hv, dtype=torch.float32)
        beta = torch.sigmoid(torch.randn(1, total_tokens, hv, dtype=torch.float32))
        init_states = [torch.randn(hv, dk, dv, dtype=torch.float32) for _ in lens]

        g_masked, beta_masked, plan = prepare_gdn_resink_plan(
            query=q,
            key=k,
            value=v,
            g=g,
            beta=beta,
            query_start_loc=query_start_loc,
            retained_recurrent_state=retained,
        )

        # Only token 0 (seq0 start) and token 9 (seq2 start) should be masked.
        expected_mask = torch.zeros(total_tokens, dtype=torch.bool)
        expected_mask[0] = True
        expected_mask[9] = True
        self.assertTrue(torch.equal(plan.boundary_token_mask, expected_mask))
        self.assertTrue(torch.all(g_masked[0, expected_mask] == 0.0))
        self.assertTrue(torch.all(beta_masked[0, expected_mask] == 0.0))
        self.assertTrue(torch.equal(g_masked[0, ~expected_mask], g[0, ~expected_mask]))
        self.assertTrue(
            torch.equal(beta_masked[0, ~expected_mask], beta[0, ~expected_mask])
        )

        # Simulate kernel_dispatcher.extend with masked (g, beta).
        out_chunks = []
        final_states = []
        for idx, seq_len in enumerate(lens):
            s = int(query_start_loc[idx])
            e = int(query_start_loc[idx + 1])
            out_i, state_i = _reference_gdn_recurrent(
                q[0, s:e],
                k[0, s:e],
                v[0, s:e],
                g_masked[0, s:e],
                beta_masked[0, s:e],
                init_states[idx],
            )
            out_chunks.append(out_i)
            final_states.append(state_i)

        core_out = torch.cat(out_chunks, dim=0).unsqueeze(0)
        apply_gdn_resink_readout(core_out, plan)

        # seq0 (retained=True, len=5):
        #   - t=0 matches exact cold-start readout (S=0)
        #   - t=1..4 and final state match running from untouched init_states[0]
        cold_seq0_t0, _ = _reference_gdn_recurrent(
            q[0, 0:1],
            k[0, 0:1],
            v[0, 0:1],
            g[0, 0:1],
            beta[0, 0:1],
            torch.zeros_like(init_states[0]),
        )
        torch.testing.assert_close(core_out[0, 0:1], cold_seq0_t0, rtol=1e-5, atol=1e-5)

        rest_seq0_out, rest_seq0_state = _reference_gdn_recurrent(
            q[0, 1:5],
            k[0, 1:5],
            v[0, 1:5],
            g[0, 1:5],
            beta[0, 1:5],
            init_states[0],
        )
        torch.testing.assert_close(core_out[0, 1:5], rest_seq0_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            final_states[0], rest_seq0_state, rtol=1e-5, atol=1e-5
        )

        # seq1 (retained=False, len=4): bit-identical to normal reference GDN.
        ref_seq1_out, ref_seq1_state = _reference_gdn_recurrent(
            q[0, 5:9],
            k[0, 5:9],
            v[0, 5:9],
            g[0, 5:9],
            beta[0, 5:9],
            init_states[1],
        )
        torch.testing.assert_close(core_out[0, 5:9], ref_seq1_out, rtol=0.0, atol=0.0)
        torch.testing.assert_close(final_states[1], ref_seq1_state, rtol=0.0, atol=0.0)

        # seq2 (retained=True, len=1): cold-start readout AND S_pre preserved verbatim.
        cold_seq2_t0, _ = _reference_gdn_recurrent(
            q[0, 9:10],
            k[0, 9:10],
            v[0, 9:10],
            g[0, 9:10],
            beta[0, 9:10],
            torch.zeros_like(init_states[2]),
        )
        torch.testing.assert_close(
            core_out[0, 9:10], cold_seq2_t0, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(final_states[2], init_states[2], rtol=1e-6, atol=1e-6)

    def test_cold_start_readout_matches_single_step_zero_state(self):
        torch.manual_seed(42)
        q = torch.randn(3, 2, 16, dtype=torch.bfloat16)
        k = torch.randn(3, 2, 16, dtype=torch.bfloat16)
        v = torch.randn(3, 6, 12, dtype=torch.bfloat16)
        beta = torch.sigmoid(torch.randn(3, 6, dtype=torch.float32))

        got = compute_gdn_cold_start_readout(q, k, v, beta)
        self.assertEqual(got.dtype, torch.bfloat16)
        for i in range(3):
            ref, _ = _reference_gdn_recurrent(
                q[i : i + 1],
                k[i : i + 1],
                v[i : i + 1],
                torch.zeros(1, 6, dtype=torch.float32),
                beta[i : i + 1],
                torch.zeros(6, 16, 12, dtype=torch.float32),
            )
            torch.testing.assert_close(got[i : i + 1], ref, rtol=1e-2, atol=1e-2)

    def test_server_args_flag_default_and_parse(self):
        default_args = ServerArgs(model_path="dummy")
        self.assertFalse(default_args.enable_hybrid_resink)
        enabled_args = ServerArgs(model_path="dummy", enable_hybrid_resink=True)
        self.assertTrue(enabled_args.enable_hybrid_resink)


if __name__ == "__main__":
    unittest.main()
