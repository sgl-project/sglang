"""Kernel-level GDN state handoff tests for the Ascend vendor bridge."""

import unittest

import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)


@unittest.skipUnless(is_npu(), "Ascend NPU required")
class TestNpuGDNStateHandoff(CustomTestCase):
    """Testcase: Verify the Ascend GDN state-layout bridges end to end.

    The generic GDN backend reaches sgl-kernel-npu through
    ``hardware_backend/npu/attention/gdn_kernel_bridge.py``, which converts
    between the Ascend mamba pool layouts (conv ``[slots, window, channels]``,
    ssm ``[N, H, V, K]``) and the vendor op layouts (conv
    ``[slots, channels, window]``, chunk ``[N, H, K, V]``). Each direction is
    checked by running prefill through the bridge and comparing the written
    state and the following decode step against an fp32 torch reference, with
    a non-symmetric initial state: a transposed writeback or readback breaks
    the handoff even though a fresh-prefill-only check still passes.

    [Test Category] Basic Function
    [Test Target] GDN vendor bridge (causal conv + chunk/decode state layout)
    """

    def _assert_relative_close(self, got, ref, ratio, msg):
        got = got.float()
        ref = ref.float()
        scale = ref.abs().amax().clamp_min(1e-6)
        diff = (got - ref).abs().amax()
        self.assertLess(
            (diff / scale).item(),
            ratio,
            f"{msg}: max diff {diff.item():.4g} vs ref scale {scale.item():.4g}",
        )

    def test_conv_state_prefill_decode_handoff(self):
        import torch_npu  # noqa: F401

        from sglang.srt.layers.attention.linear import gdn_backend

        torch.manual_seed(0)
        device = "npu"
        slots, window, channels, prefill_len, slot = 4, 3, 32, 6, 2
        width = window + 1
        dtype = torch.bfloat16

        conv_pool = torch.randn(slots, window, channels, dtype=dtype, device=device)
        weight = torch.randn(channels, width, dtype=dtype, device=device)
        bias = torch.randn(channels, dtype=dtype, device=device)
        x_prefill = torch.randn(channels, prefill_len, dtype=dtype, device=device)
        x_decode = torch.randn(1, channels, dtype=dtype, device=device)
        cache_indices = torch.tensor([slot], dtype=torch.int32, device=device)
        state0 = conv_pool[slot].float().cpu()

        out_prefill = gdn_backend.causal_conv1d_fn(
            x_prefill,
            weight,
            bias,
            query_start_loc=torch.tensor(
                [0, prefill_len], dtype=torch.int32, device=device
            ),
            cache_indices=cache_indices,
            has_initial_state=torch.tensor([True], device=device),
            conv_states=conv_pool,
            activation="silu",
        )
        state_after_prefill = conv_pool[slot].float().cpu().clone()
        out_decode = gdn_backend.causal_conv1d_update(
            x_decode,
            conv_pool,
            weight,
            bias,
            activation="silu",
            conv_state_indices=cache_indices,
        )
        state_after_decode = conv_pool[slot].float().cpu()

        # fp32 torch reference over the window-major pool.
        w = weight.float().cpu()
        b = bias.float().cpu()
        sig = torch.cat([state0, x_prefill.float().cpu().T], dim=0)
        ref_prefill = torch.stack(
            [
                torch.nn.functional.silu((sig[t : t + width] * w.T).sum(0) + b)
                for t in range(prefill_len)
            ]
        ).T
        ref_state_prefill = sig[-window:]
        sig2 = torch.cat([ref_state_prefill, x_decode.float().cpu()], dim=0)
        ref_decode = torch.nn.functional.silu((sig2 * w.T).sum(0) + b)
        ref_state_decode = sig2[-window:]

        self.assertEqual(tuple(out_prefill.shape), (channels, prefill_len))
        self._assert_relative_close(
            out_prefill.cpu(), ref_prefill, 0.1, "conv prefill output"
        )
        self._assert_relative_close(
            state_after_prefill, ref_state_prefill, 0.01, "conv prefill writeback"
        )
        self._assert_relative_close(
            out_decode.float().cpu().view(-1), ref_decode, 0.1, "conv decode output"
        )
        self._assert_relative_close(
            state_after_decode, ref_state_decode, 0.01, "conv decode writeback"
        )

        # A fresh prompt takes the vendor's other final-state branch: no
        # history, so the output is zero-padded and the saved window is
        # shifted by width - 1. Mixed batches (a fresh prompt batched with a
        # continuation) are left out until sgl-kernel-npu#1220 is fixed.
        fresh_len, fresh_slot = 2, 0
        x_fresh = torch.randn(channels, fresh_len, dtype=dtype, device=device)
        out_fresh = gdn_backend.causal_conv1d_fn(
            x_fresh,
            weight,
            bias,
            query_start_loc=torch.tensor(
                [0, fresh_len], dtype=torch.int32, device=device
            ),
            cache_indices=torch.tensor([fresh_slot], dtype=torch.int32, device=device),
            has_initial_state=torch.tensor([False], device=device),
            conv_states=conv_pool,
            activation="silu",
        )
        sig_fresh = torch.cat(
            [torch.zeros(window, channels), x_fresh.float().cpu().T], dim=0
        )
        ref_fresh = torch.stack(
            [
                torch.nn.functional.silu((sig_fresh[t : t + width] * w.T).sum(0) + b)
                for t in range(fresh_len)
            ]
        ).T
        self._assert_relative_close(
            out_fresh.cpu(), ref_fresh, 0.1, "conv fresh output"
        )
        self._assert_relative_close(
            conv_pool[fresh_slot].float().cpu(),
            sig_fresh[-window:],
            0.01,
            "conv fresh writeback",
        )

    def test_ssm_state_extend_decode_handoff(self):
        import torch_npu  # noqa: F401
        from sgl_kernel_npu.operators.attention.gdn import fused_gdn_gating

        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        torch.manual_seed(0)
        device = "npu"
        slots, slot, tokens = 3, 1, 6
        num_k_heads, num_v_heads, head_k, head_v = 2, 4, 32, 32
        dtype = torch.bfloat16
        group = num_v_heads // num_k_heads
        scale = head_k**-0.5

        q = torch.randn(1, tokens, num_k_heads, head_k, dtype=dtype, device=device)
        k = torch.randn(1, tokens, num_k_heads, head_k, dtype=dtype, device=device)
        v = torch.randn(1, tokens, num_v_heads, head_v, dtype=dtype, device=device)
        # Weak decay (a - 2) keeps the initial state visible in the written
        # state: with N(0, 1) gates it fades to ~2% of the final state after
        # six tokens, so a transposed read would pass the state check.
        a = torch.randn(tokens, num_v_heads, dtype=dtype, device=device) - 2.0
        b = torch.randn(tokens, num_v_heads, dtype=dtype, device=device)
        a_log = torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.3
        dt_bias = torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.05
        h0 = (
            torch.randn(num_v_heads, head_v, head_k, dtype=torch.float32, device=device)
            * 0.5
        )
        # The reference state must not be symmetric, or a transposed readback
        # or writeback could pass by accident.
        self.assertFalse(torch.allclose(h0, h0.transpose(-1, -2)))

        cache_indices = torch.tensor([slot], dtype=torch.int32, device=device)
        cu_prefill = torch.tensor([0, tokens], dtype=torch.int32, device=device)
        cu_decode = torch.tensor([0, 1], dtype=torch.int32, device=device)

        pool = torch.zeros(
            slots, num_v_heads, head_v, head_k, dtype=torch.float32, device=device
        )
        pool[slot] = h0

        g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
        kernel = TritonGDNKernel()
        out_extend, final_state, _ = kernel.extend(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            ssm_states=pool,
            cache_indices=cache_indices,
            query_start_loc=cu_prefill,
        )
        # Same writeback as GDNAttnBackend.forward_extend.
        pool[cache_indices] = final_state.to(pool.dtype, copy=False)

        # fp32 recurrent reference with l2-normalized q/k, mirroring the
        # kernels (use_qk_l2norm_in_kernel=True, scale=head_k**-0.5).
        def l2n(x):
            x = x.float()
            return x / (x.square().sum(-1, keepdim=True).sqrt() + 1e-6)

        qn = l2n(q[0]).repeat_interleave(group, dim=1)  # [T, Hv, K]
        kn = l2n(k[0]).repeat_interleave(group, dim=1)
        vf = v[0].float()
        gf = g.float()
        bf = beta.float()
        h_ref = h0.clone()
        outs_ref = []
        for t in range(tokens):
            h_ref = h_ref * torch.exp(gf[t])[:, None, None]
            kv_mem = (h_ref * kn[t][:, None, :]).sum(-1)
            delta = (vf[t] - kv_mem) * bf[t][:, None]
            h_ref = h_ref + delta[:, :, None] * kn[t][:, None, :]
            outs_ref.append((h_ref * (qn[t] * scale)[:, None, :]).sum(-1))
        out_ref = torch.stack(outs_ref).unsqueeze(0)

        self._assert_relative_close(out_extend, out_ref, 0.25, "chunk prefill output")
        self._assert_relative_close(
            pool[slot], h_ref, 0.15, "chunk prefill state writeback"
        )

        # One decode step must read the written-back state with the same
        # layout; compare against the reference recurrence continuing from it.
        q1 = torch.randn(1, 1, num_k_heads, head_k, dtype=dtype, device=device)
        k1 = torch.randn(1, 1, num_k_heads, head_k, dtype=dtype, device=device)
        v1 = torch.randn(1, 1, num_v_heads, head_v, dtype=dtype, device=device)
        a1 = torch.randn(1, num_v_heads, dtype=dtype, device=device)
        b1 = torch.randn(1, num_v_heads, dtype=dtype, device=device)
        out_decode = kernel.decode(
            q=q1,
            k=k1,
            v=v1,
            a=a1.unsqueeze(0),
            b=b1.unsqueeze(0),
            A_log=a_log,
            dt_bias=dt_bias,
            ssm_states=pool,
            cache_indices=cache_indices,
            query_start_loc=cu_decode,
        )

        g1, beta1 = fused_gdn_gating(a_log, a1, b1, dt_bias)
        qn1 = l2n(q1[0, 0]).repeat_interleave(group, dim=0)
        kn1 = l2n(k1[0, 0]).repeat_interleave(group, dim=0)
        h1 = h_ref * torch.exp(g1.float()[0])[:, None, None]
        kv1 = (h1 * kn1[:, None, :]).sum(-1)
        d1 = (v1[0, 0].float() - kv1) * beta1.float()[0][:, None]
        h1 = h1 + d1[:, :, None] * kn1[:, None, :]
        o1 = (h1 * (qn1 * scale)[:, None, :]).sum(-1)

        self._assert_relative_close(out_decode, o1, 0.25, "decode step output")
        self._assert_relative_close(pool[slot], h1, 0.15, "decode step state writeback")


if __name__ == "__main__":
    unittest.main()
