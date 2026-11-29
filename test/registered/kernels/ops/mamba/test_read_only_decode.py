import unittest

import torch

from sglang.kernels.ops.attention.fla.beam_replay_layout import (
    GDN_BEAM_REPLAY_WINDOW,
    conv_records_per_state_slot,
    records_per_state_slot,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.mamba.triton_ops.mamba_ssm import selective_state_update
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestReadOnlyMambaDecode(CustomTestCase):
    def test_aliased_rows_do_not_write_but_other_rows_advance(self):
        torch.manual_seed(0)
        device = "cuda"
        rows, dim, dstate, width = 3, 64, 16, 4
        x = torch.randn(rows, dim, device=device, dtype=torch.bfloat16)
        weight = torch.randn(dim, width, device=device, dtype=x.dtype)
        conv = torch.randn(rows, width - 1, dim, device=device, dtype=x.dtype)
        conv = conv.transpose(1, 2)
        ssm = torch.randn(rows, dim, dstate, device=device, dtype=x.dtype)
        conv[1] = conv[0]
        ssm[1] = ssm[0]
        dt = torch.rand_like(x)
        a = -torch.rand(dim, dstate, device=device)
        b = torch.randn(rows, dstate, device=device, dtype=x.dtype)
        c = torch.randn_like(b)

        def decode(indices, read_only=None):
            conv_state, ssm_state = conv.clone(), ssm.clone()
            out = torch.empty_like(x)
            convolved = causal_conv1d_update(
                x,
                conv_state,
                weight,
                activation="silu",
                conv_state_indices=indices,
                read_only_state_rows=read_only,
            )
            selective_state_update(
                ssm_state,
                convolved,
                dt,
                a,
                b,
                c,
                D=torch.ones(dim, device=device),
                dt_bias=torch.zeros(dim, device=device),
                state_batch_indices=indices,
                out=out,
                read_only_state_rows=read_only,
            )
            return out, conv_state, ssm_state

        expected, conv_written, ssm_written = decode(torch.arange(rows, device=device))
        actual, conv_aliased, ssm_aliased = decode(
            torch.tensor([0, 0, 2], device=device),
            torch.tensor([True, True, False], device=device),
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for original, aliased, written in (
            (conv, conv_aliased, conv_written),
            (ssm, ssm_aliased, ssm_written),
        ):
            torch.testing.assert_close(aliased[:2], original[:2], rtol=0, atol=0)
            torch.testing.assert_close(aliased[2], written[2], rtol=0, atol=0)
            self.assertFalse(torch.equal(aliased[2], original[2]))

    def test_packed_3tok_mamba2_and_conv_replay_matches_dense(self):
        """Packed 2-step Mamba-2 + Conv1D replay matches dense per-beam states bit-for-bit."""
        torch.manual_seed(2)
        device = "cuda"
        beam_w, nheads, headdim, dstate, ngroups, kwidth = 16, 4, 64, 128, 2, 4
        conv_dim = nheads * headdim + 2 * ngroups * dstate
        batch = beam_w + 1  # beam rows + 1 normal unaliased row
        parents = torch.randint(0, beam_w, (beam_w,), device=device, dtype=torch.int64)

        conv_w = torch.randn(conv_dim, kwidth, device=device, dtype=torch.bfloat16)
        conv_b = torch.randn(conv_dim, device=device, dtype=torch.bfloat16)
        A = (-torch.rand(nheads, device=device))[:, None, None].expand(-1, headdim, dstate)
        dt_bias = torch.randn(nheads, device=device)[:, None].expand(-1, headdim)
        D = torch.ones(nheads, device=device)[:, None].expand(-1, headdim)

        xbc_1 = torch.randn(batch, conv_dim, device=device, dtype=torch.bfloat16)
        xbc_2 = torch.randn(batch, conv_dim, device=device, dtype=torch.bfloat16)
        dt_1 = torch.randn(batch, nheads, device=device, dtype=torch.bfloat16)[
            :, :, None
        ].expand(-1, -1, headdim)
        dt_2 = torch.randn(batch, nheads, device=device, dtype=torch.bfloat16)[
            :, :, None
        ].expand(-1, -1, headdim)

        init_conv = torch.randn(
            batch, conv_dim, kwidth - 1, device=device, dtype=torch.bfloat16
        )
        init_conv[:beam_w] = init_conv[0:1]
        init_ssm = torch.randn(
            batch, nheads, headdim, dstate, device=device, dtype=torch.bfloat16
        )
        init_ssm[:beam_w] = init_ssm[0:1]

        def split_xbc(t):
            x_part, b_part, c_part = torch.split(
                t, [nheads * headdim, ngroups * dstate, ngroups * dstate], dim=-1
            )
            return (
                x_part.view(batch, nheads, headdim),
                b_part.view(batch, ngroups, dstate),
                c_part.view(batch, ngroups, dstate),
            )

        # Dense 2-step reference
        ref_conv, ref_ssm = init_conv.clone(), init_ssm.clone()
        dense_idx = torch.arange(batch, device=device, dtype=torch.int32)
        ref_out_1 = torch.empty(
            batch, nheads, headdim, device=device, dtype=torch.bfloat16
        )
        c1 = causal_conv1d_update(
            xbc_1, ref_conv, conv_w, conv_b, "silu", conv_state_indices=dense_idx
        )
        x1, b1, c1_g = split_xbc(c1)
        selective_state_update(
            ref_ssm, x1, dt_1, A, b1, c1_g, D=D, dt_bias=dt_bias,
            dt_softplus=True, state_batch_indices=dense_idx, out=ref_out_1,
        )
        ref_conv[:beam_w] = ref_conv[parents]
        ref_ssm[:beam_w] = ref_ssm[parents]
        ref_out_2 = torch.empty(
            batch, nheads, headdim, device=device, dtype=torch.bfloat16
        )
        c2 = causal_conv1d_update(
            xbc_2, ref_conv, conv_w, conv_b, "silu", conv_state_indices=dense_idx
        )
        x2, b2, c2_g = split_xbc(c2)
        selective_state_update(
            ref_ssm, x2, dt_2, A, b2, c2_g, D=D, dt_bias=dt_bias,
            dt_softplus=True, state_batch_indices=dense_idx, out=ref_out_2,
        )

        # Packed candidate: leader=0, normal=1, ssm arena=[2], conv arena=[3]
        ssm_per = records_per_state_slot(headdim, dstate, 2)
        conv_per = conv_records_per_state_slot(nheads, headdim, dstate, 2, conv_dim, 2)
        self.assertGreaterEqual(ssm_per, beam_w)
        self.assertGreaterEqual(conv_per, beam_w)
        cand_conv = torch.zeros(
            4, conv_dim, kwidth - 1, device=device, dtype=torch.bfloat16
        )
        cand_conv[0] = init_conv[0]
        cand_conv[1] = init_conv[beam_w]
        cand_ssm = torch.zeros(
            4, nheads, headdim, dstate, device=device, dtype=torch.bfloat16
        )
        cand_ssm[0] = init_ssm[0]
        cand_ssm[1] = init_ssm[beam_w]
        anchor_conv, anchor_ssm = cand_conv[0].clone(), cand_ssm[0].clone()
        cand_idx = torch.tensor([0] * beam_w + [1], device=device, dtype=torch.int32)
        beam_conv_records = cand_ssm.view(torch.bfloat16).view(4, -1)

        ssm_recs = 2 * ssm_per + torch.arange(beam_w, device=device, dtype=torch.int32)
        conv_recs = 3 * conv_per + torch.arange(
            beam_w, device=device, dtype=torch.int32
        )

        conv_rows_1 = torch.full((batch, 3), -1, device=device, dtype=torch.int32)
        conv_rows_1[:beam_w, 0] = 0
        conv_rows_1[:beam_w, 1] = conv_recs
        win_rows_1 = torch.full(
            (batch, GDN_BEAM_REPLAY_WINDOW + 2), -1, device=device, dtype=torch.int32
        )
        win_rows_1[:beam_w, 0] = 0
        win_rows_1[:beam_w, 1] = ssm_recs

        cand_out_1 = torch.empty_like(ref_out_1)
        cc1 = causal_conv1d_update(
            xbc_1, cand_conv, conv_w, conv_b, "silu", conv_state_indices=cand_idx,
            beam_conv_replay_rows=conv_rows_1, beam_conv_records=beam_conv_records,
            conv_records_per_slot=conv_per,
        )
        cx1, cb1, cc1_g = split_xbc(cc1)
        selective_state_update(
            cand_ssm, cx1, dt_1, A, cb1, cc1_g, D=D, dt_bias=dt_bias,
            dt_softplus=True, state_batch_indices=cand_idx, out=cand_out_1,
            beam_replay_window_rows=win_rows_1,
        )

        conv_rows_2 = torch.full((batch, 3), -1, device=device, dtype=torch.int32)
        conv_rows_2[:beam_w, 0] = 0
        conv_rows_2[:beam_w, 2] = conv_recs[parents]
        win_rows_2 = torch.full(
            (batch, GDN_BEAM_REPLAY_WINDOW + 2), -1, device=device, dtype=torch.int32
        )
        win_rows_2[:beam_w, 0] = 0
        win_rows_2[:beam_w, 2] = ssm_recs[parents]
        read_only = torch.tensor([True] * beam_w + [False], device=device)

        cand_out_2 = torch.empty_like(ref_out_2)
        cc2 = causal_conv1d_update(
            xbc_2, cand_conv, conv_w, conv_b, "silu", conv_state_indices=cand_idx,
            read_only_state_rows=read_only,
            beam_conv_replay_rows=conv_rows_2, beam_conv_records=beam_conv_records,
            conv_records_per_slot=conv_per,
        )
        cx2, cb2, cc2_g = split_xbc(cc2)
        selective_state_update(
            cand_ssm, cx2, dt_2, A, cb2, cc2_g, D=D, dt_bias=dt_bias,
            dt_softplus=True, state_batch_indices=cand_idx, out=cand_out_2,
            read_only_state_rows=read_only,
            beam_replay_window_rows=win_rows_2,
        )

        torch.testing.assert_close(cand_out_1, ref_out_1, rtol=0, atol=0)
        torch.testing.assert_close(cand_out_2, ref_out_2, rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[0], anchor_conv, rtol=0, atol=0)
        torch.testing.assert_close(cand_ssm[0], anchor_ssm, rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[1], ref_conv[beam_w], rtol=0, atol=0)
        torch.testing.assert_close(cand_ssm[1], ref_ssm[beam_w], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
