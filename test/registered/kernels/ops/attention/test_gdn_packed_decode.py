import unittest

import torch

from sglang.kernels.ops.attention.fla.beam_replay_layout import (
    conv_records_per_state_slot,
)
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkvzba_causal_conv1d_update_contiguous,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestGdnPackedDecode(CustomTestCase):
    def test_wide_batch_matches_split_launch(self):
        """Batch times value heads can exceed the CUDA grid y limit."""
        torch.manual_seed(0)
        width, hv, k, v = 5120, 16, 16, 48
        state = torch.randn(width, hv, v, k, device="cuda")
        qkv = torch.randn(width, 8 * k + hv * v, device="cuda", dtype=torch.bfloat16)
        a = qkv.new_zeros(width, hv).normal_()
        b = torch.randn_like(a)
        a_log, dt_bias = torch.randn(2, hv, device="cuda")
        slots = torch.randperm(width, device="cuda")

        def decode(chunk_size):
            cache = state.clone()
            out = qkv.new_empty(width, 1, hv, v)
            for start in range(0, width, chunk_size):
                s = slice(start, start + chunk_size)
                fused_recurrent_gated_delta_rule_packed_decode(
                    qkv[s],
                    a[s],
                    b[s],
                    a_log,
                    dt_bias,
                    k**-0.5,
                    cache,
                    out[s],
                    slots[s],
                    use_qk_l2norm_in_kernel=True,
                )
            return out, cache

        torch.testing.assert_close(decode(width), decode(width // 2), rtol=0, atol=0)

    def test_fused_conv_packed_beam_replay_matches_dense(self):
        """Packed 2-step Conv1D replay matches dense per-beam states bit-for-bit."""
        torch.manual_seed(1)
        device = "cuda"
        width, num_v_heads, head_v_dim, qkv_dim, kernel_w = 16, 4, 32, 256, 4
        v_dim = num_v_heads * head_v_dim
        batch = width + 1  # width beam rows + 1 normal unaliased row
        qkvz_s1 = torch.randn(batch, qkv_dim + v_dim, device=device, dtype=torch.bfloat16)
        qkvz_s2 = torch.randn(batch, qkv_dim + v_dim, device=device, dtype=torch.bfloat16)
        ba_s1 = torch.randn(batch, 2 * num_v_heads, device=device, dtype=torch.bfloat16)
        ba_s2 = torch.randn(batch, 2 * num_v_heads, device=device, dtype=torch.bfloat16)
        weight = torch.randn(qkv_dim, kernel_w, device=device, dtype=torch.bfloat16)
        bias = torch.randn(qkv_dim, device=device, dtype=torch.bfloat16)
        parents = torch.randint(0, width, (width,), device=device, dtype=torch.int64)

        # Dense reference: beam rows start from identical prompt state at slot 0.
        dense_conv = torch.randn(
            batch, qkv_dim, kernel_w - 1, device=device, dtype=torch.bfloat16
        )
        dense_conv[:width] = dense_conv[0:1]
        ref_state = dense_conv.clone()
        dense_idx = torch.arange(batch, device=device, dtype=torch.int32)
        ref_s1 = fused_qkvzba_causal_conv1d_update_contiguous(
            qkvz_s1, ba_s1, ref_state, weight, bias, dense_idx,
            qkv_dim=qkv_dim, v_dim=v_dim, num_v_heads=num_v_heads,
            head_v_dim=head_v_dim, activation="silu",
        )
        ref_state[:width] = ref_state[parents]
        ref_s2 = fused_qkvzba_causal_conv1d_update_contiguous(
            qkvz_s2, ba_s2, ref_state, weight, bias, dense_idx,
            qkv_dim=qkv_dim, v_dim=v_dim, num_v_heads=num_v_heads,
            head_v_dim=head_v_dim, activation="silu",
        )

        # Packed candidate: only 1 leader slot (0), 1 normal slot (1), and arena slots (2..).
        ssm_slots = 4
        ssm_state = torch.zeros(
            ssm_slots, num_v_heads, head_v_dim, 64, device=device, dtype=torch.bfloat16
        )
        per_slot = conv_records_per_state_slot(num_v_heads, head_v_dim, 64, 2, qkv_dim, 2)
        self.assertGreaterEqual(per_slot, 1)
        beam_conv_records = ssm_state.view(torch.bfloat16).view(ssm_slots, -1)
        cand_conv = torch.stack([dense_conv[0], dense_conv[width]]).clone()
        anchor_before = cand_conv[0].clone()
        cand_idx = torch.tensor([0] * width + [1], device=device, dtype=torch.int32)
        arena = torch.arange(2, ssm_slots, device=device, dtype=torch.int32)
        b_idx = torch.arange(width, device=device)
        conv_recs = arena[b_idx // per_slot] * per_slot + (b_idx % per_slot).to(torch.int32)

        rows_s1 = torch.full((batch, 3), -1, device=device, dtype=torch.int32)
        rows_s1[:width, 0] = 0
        rows_s1[:width, 1] = conv_recs
        cand_s1 = fused_qkvzba_causal_conv1d_update_contiguous(
            qkvz_s1, ba_s1, cand_conv, weight, bias, cand_idx,
            qkv_dim=qkv_dim, v_dim=v_dim, num_v_heads=num_v_heads,
            head_v_dim=head_v_dim, activation="silu",
            beam_conv_replay_rows=rows_s1,
            beam_conv_records=beam_conv_records,
            conv_records_per_slot=per_slot,
        )
        rows_s2 = torch.full((batch, 3), -1, device=device, dtype=torch.int32)
        rows_s2[:width, 0] = 0
        rows_s2[:width, 2] = conv_recs[parents]
        read_only = torch.tensor([True] * width + [False], device=device)
        cand_s2 = fused_qkvzba_causal_conv1d_update_contiguous(
            qkvz_s2, ba_s2, cand_conv, weight, bias, cand_idx,
            qkv_dim=qkv_dim, v_dim=v_dim, num_v_heads=num_v_heads,
            head_v_dim=head_v_dim, activation="silu",
            read_only_state_rows=read_only,
            beam_conv_replay_rows=rows_s2,
            beam_conv_records=beam_conv_records,
            conv_records_per_slot=per_slot,
        )

        for r, c in zip(ref_s1, cand_s1):
            torch.testing.assert_close(c, r, rtol=0, atol=0)
        for r, c in zip(ref_s2, cand_s2):
            torch.testing.assert_close(c, r, rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[0], anchor_before, rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[1], ref_state[width], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
