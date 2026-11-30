import unittest

import torch

from sglang.kernels.ops.attention.fla.beam_replay_layout import (
    GDN_BEAM_REPLAY_WINDOW,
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
        """Multi-step packed Conv1D replay + fold matches dense states bit-for-bit."""
        torch.manual_seed(1)
        device = "cuda"
        width, num_v_heads, head_v_dim, qkv_dim, kernel_w = 16, 4, 32, 256, 4
        v_dim = num_v_heads * head_v_dim
        batch = width + 1  # width beam rows + 1 normal unaliased row
        num_steps = 5  # steps 0..2 record, step 3 folds, step 4 reads folded state
        qkvz = [
            torch.randn(batch, qkv_dim + v_dim, device=device, dtype=torch.bfloat16)
            for _ in range(num_steps)
        ]
        ba = [
            torch.randn(batch, 2 * num_v_heads, device=device, dtype=torch.bfloat16)
            for _ in range(num_steps)
        ]
        weight = torch.randn(qkv_dim, kernel_w, device=device, dtype=torch.bfloat16)
        bias = torch.randn(qkv_dim, device=device, dtype=torch.bfloat16)
        step_parents = [
            torch.randint(0, width, (width,), device=device, dtype=torch.int64)
            for _ in range(num_steps - 1)
        ]

        # Dense reference: beam rows start from identical prompt state at slot 0.
        dense_conv = torch.randn(
            batch, qkv_dim, kernel_w - 1, device=device, dtype=torch.bfloat16
        )
        dense_conv[:width] = dense_conv[0:1]
        ref_state = dense_conv.clone()
        dense_idx = torch.arange(batch, device=device, dtype=torch.int32)
        ref_outs = []
        for s in range(num_steps):
            ref_outs.append(
                fused_qkvzba_causal_conv1d_update_contiguous(
                    qkvz[s],
                    ba[s],
                    ref_state,
                    weight,
                    bias,
                    dense_idx,
                    qkv_dim=qkv_dim,
                    v_dim=v_dim,
                    num_v_heads=num_v_heads,
                    head_v_dim=head_v_dim,
                    activation="silu",
                )
            )
            if s < num_steps - 1:
                ref_state[:width] = ref_state[step_parents[s]]

        # Packed candidate: slots 0..width-1 = checkpoints, slot width = normal,
        # slots width+1.. = packed conv arena (3 record steps).
        per_slot = conv_records_per_state_slot(
            num_v_heads, head_v_dim, 64, 2, qkv_dim, 2
        )
        arena_slots = (3 * width + per_slot - 1) // per_slot
        total_slots = width + 1 + arena_slots
        ssm_state = torch.zeros(
            total_slots, num_v_heads, head_v_dim, 64, device=device, dtype=torch.bfloat16
        )
        beam_conv_records = ssm_state.view(torch.bfloat16).view(total_slots, -1)
        cand_conv = torch.zeros(
            total_slots, qkv_dim, kernel_w - 1, device=device, dtype=torch.bfloat16
        )
        cand_conv[0] = dense_conv[0]
        cand_conv[width] = dense_conv[width]
        anchor_before = cand_conv[0].clone()
        cand_idx = torch.tensor([0] * width + [width], device=device, dtype=torch.int32)

        arena = torch.arange(width + 1, total_slots, device=device, dtype=torch.int32)
        rec_i = torch.arange(3 * width, device=device)
        conv_recs = (
            arena[rec_i // per_slot] * per_slot + (rec_i % per_slot).to(torch.int32)
        ).view(3, width)

        hist = None
        anchors = torch.zeros(width, device=device, dtype=torch.int32)
        cand_outs = []
        for s in range(num_steps):
            depth = s % (GDN_BEAM_REPLAY_WINDOW + 1)
            rows = torch.full(
                (batch, GDN_BEAM_REPLAY_WINDOW + 2), -1, device=device, dtype=torch.int32
            )
            rows[:width, 0] = anchors
            if depth < 3 and s < num_steps - 1:
                rows[:width, 1] = conv_recs[depth]
            if hist is not None:
                rows[:width, 2 : 2 + hist.shape[0]] = hist.transpose(0, 1)
            read_only = (
                torch.tensor([True] * width + [False], device=device)
                if s == num_steps - 1
                else None
            )
            cand_outs.append(
                fused_qkvzba_causal_conv1d_update_contiguous(
                    qkvz[s],
                    ba[s],
                    cand_conv,
                    weight,
                    bias,
                    cand_idx,
                    qkv_dim=qkv_dim,
                    v_dim=v_dim,
                    num_v_heads=num_v_heads,
                    head_v_dim=head_v_dim,
                    activation="silu",
                    read_only_state_rows=read_only,
                    beam_conv_replay_rows=rows,
                    beam_conv_records=beam_conv_records,
                    conv_records_per_slot=per_slot,
                )
            )
            if s == 2:
                # Before fold at step 3, anchor slot 0 must still be untouched.
                torch.testing.assert_close(cand_conv[0], anchor_before, rtol=0, atol=0)
            if s < num_steps - 1:
                p = step_parents[s]
                next_depth = (s + 1) % (GDN_BEAM_REPLAY_WINDOW + 1)
                if next_depth == 0:
                    hist = None
                    anchors = anchors[p]
                else:
                    sel = conv_recs[next_depth - 1, p][None, :]
                    hist = sel if hist is None else torch.cat((hist[:, p], sel), dim=0)
                    if next_depth == GDN_BEAM_REPLAY_WINDOW:
                        # Give each beam a private checkpoint slot for the fold.
                        cand_conv[:width] = cand_conv[anchors[p]]
                        anchors = torch.arange(width, device=device, dtype=torch.int32)
                    else:
                        anchors = anchors[p]

        for s in range(num_steps):
            for r, c in zip(ref_outs[s], cand_outs[s]):
                torch.testing.assert_close(c, r, rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[width], ref_state[width], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
