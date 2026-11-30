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

    def test_packed_tok_mamba2_and_conv_replay_matches_dense(self):
        """Multi-step packed Mamba-2 + Conv1D replay & fold matches dense bit-for-bit."""
        torch.manual_seed(2)
        device = "cuda"
        beam_w, nheads, headdim, dstate, ngroups, kwidth = 16, 4, 64, 128, 2, 4
        conv_dim = nheads * headdim + 2 * ngroups * dstate
        batch = beam_w + 1  # beam rows + 1 normal unaliased row
        num_steps = 5  # steps 0..2 record, step 3 folds, step 4 reads folded state
        step_parents = [
            torch.randint(0, beam_w, (beam_w,), device=device, dtype=torch.int64)
            for _ in range(num_steps - 1)
        ]

        conv_w = torch.randn(conv_dim, kwidth, device=device, dtype=torch.bfloat16)
        conv_b = torch.randn(conv_dim, device=device, dtype=torch.bfloat16)
        A = (-torch.rand(nheads, device=device))[:, None, None].expand(
            -1, headdim, dstate
        )
        dt_bias = torch.randn(nheads, device=device)[:, None].expand(-1, headdim)
        D = torch.ones(nheads, device=device)[:, None].expand(-1, headdim)

        xbc = [
            torch.randn(batch, conv_dim, device=device, dtype=torch.bfloat16)
            for _ in range(num_steps)
        ]
        dt = [
            torch.randn(batch, nheads, device=device, dtype=torch.bfloat16)[
                :, :, None
            ].expand(-1, -1, headdim)
            for _ in range(num_steps)
        ]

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

        # Dense 5-step reference
        ref_conv, ref_ssm = init_conv.clone(), init_ssm.clone()
        dense_idx = torch.arange(batch, device=device, dtype=torch.int32)
        ref_outs = []
        for s in range(num_steps):
            out = torch.empty(
                batch, nheads, headdim, device=device, dtype=torch.bfloat16
            )
            cs = causal_conv1d_update(
                xbc[s], ref_conv, conv_w, conv_b, "silu", conv_state_indices=dense_idx
            )
            xs, bs, cg = split_xbc(cs)
            selective_state_update(
                ref_ssm,
                xs,
                dt[s],
                A,
                bs,
                cg,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=True,
                state_batch_indices=dense_idx,
                out=out,
            )
            ref_outs.append(out)
            if s < num_steps - 1:
                p = step_parents[s]
                ref_conv[:beam_w] = ref_conv[p]
                ref_ssm[:beam_w] = ref_ssm[p]

        # Packed candidate: 0..beam_w-1 = checkpoints, beam_w = normal,
        # beam_w+1.. = ssm arena + conv arena (3 record steps).
        ssm_per = records_per_state_slot(headdim, dstate, 2)
        conv_per = conv_records_per_state_slot(nheads, headdim, dstate, 2, conv_dim, 2)
        ssm_slots = (3 * beam_w + ssm_per - 1) // ssm_per
        conv_slots = (3 * beam_w + conv_per - 1) // conv_per
        total_slots = beam_w + 1 + ssm_slots + conv_slots

        cand_conv = torch.zeros(
            total_slots, conv_dim, kwidth - 1, device=device, dtype=torch.bfloat16
        )
        cand_conv[0] = init_conv[0]
        cand_conv[beam_w] = init_conv[beam_w]
        cand_ssm = torch.zeros(
            total_slots, nheads, headdim, dstate, device=device, dtype=torch.bfloat16
        )
        cand_ssm[0] = init_ssm[0]
        cand_ssm[beam_w] = init_ssm[beam_w]
        anchor_conv, anchor_ssm = cand_conv[0].clone(), cand_ssm[0].clone()
        cand_idx = torch.tensor([0] * beam_w + [beam_w], device=device, dtype=torch.int32)
        beam_conv_records = cand_ssm.view(torch.bfloat16).view(total_slots, -1)

        ssm_arena = torch.arange(
            beam_w + 1, beam_w + 1 + ssm_slots, device=device, dtype=torch.int32
        )
        conv_arena = torch.arange(
            beam_w + 1 + ssm_slots, total_slots, device=device, dtype=torch.int32
        )
        rec_i = torch.arange(3 * beam_w, device=device)
        ssm_recs = (
            ssm_arena[rec_i // ssm_per] * ssm_per + (rec_i % ssm_per).to(torch.int32)
        ).view(3, beam_w)
        conv_recs = (
            conv_arena[rec_i // conv_per] * conv_per
            + (rec_i % conv_per).to(torch.int32)
        ).view(3, beam_w)

        ssm_hist = conv_hist = None
        anchors = torch.zeros(beam_w, device=device, dtype=torch.int32)
        cand_outs = []
        for s in range(num_steps):
            depth = s % (GDN_BEAM_REPLAY_WINDOW + 1)
            win_rows = torch.full(
                (batch, GDN_BEAM_REPLAY_WINDOW + 2), -1, device=device, dtype=torch.int32
            )
            conv_rows = torch.full(
                (batch, GDN_BEAM_REPLAY_WINDOW + 2), -1, device=device, dtype=torch.int32
            )
            win_rows[:beam_w, 0] = anchors
            conv_rows[:beam_w, 0] = anchors
            if depth < 3 and s < num_steps - 1:
                win_rows[:beam_w, 1] = ssm_recs[depth]
                conv_rows[:beam_w, 1] = conv_recs[depth]
            if ssm_hist is not None:
                win_rows[:beam_w, 2 : 2 + ssm_hist.shape[0]] = ssm_hist.transpose(0, 1)
                conv_rows[:beam_w, 2 : 2 + conv_hist.shape[0]] = conv_hist.transpose(
                    0, 1
                )
            read_only = (
                torch.tensor([True] * beam_w + [False], device=device)
                if s == num_steps - 1
                else None
            )
            out = torch.empty_like(ref_outs[s])
            cs = causal_conv1d_update(
                xbc[s],
                cand_conv,
                conv_w,
                conv_b,
                "silu",
                conv_state_indices=cand_idx,
                read_only_state_rows=read_only,
                beam_conv_replay_rows=conv_rows,
                beam_conv_records=beam_conv_records,
                conv_records_per_slot=conv_per,
            )
            xs, bs, cg = split_xbc(cs)
            selective_state_update(
                cand_ssm,
                xs,
                dt[s],
                A,
                bs,
                cg,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=True,
                state_batch_indices=cand_idx,
                out=out,
                read_only_state_rows=read_only,
                beam_replay_window_rows=win_rows,
            )
            cand_outs.append(out)
            if s == 2:
                torch.testing.assert_close(cand_conv[0], anchor_conv, rtol=0, atol=0)
                torch.testing.assert_close(cand_ssm[0], anchor_ssm, rtol=0, atol=0)
            if s < num_steps - 1:
                p = step_parents[s]
                next_depth = (s + 1) % (GDN_BEAM_REPLAY_WINDOW + 1)
                if next_depth == 0:
                    ssm_hist = conv_hist = None
                    anchors = anchors[p]
                else:
                    sel_s = ssm_recs[next_depth - 1, p][None, :]
                    sel_c = conv_recs[next_depth - 1, p][None, :]
                    ssm_hist = (
                        sel_s
                        if ssm_hist is None
                        else torch.cat((ssm_hist[:, p], sel_s), dim=0)
                    )
                    conv_hist = (
                        sel_c
                        if conv_hist is None
                        else torch.cat((conv_hist[:, p], sel_c), dim=0)
                    )
                    if next_depth == GDN_BEAM_REPLAY_WINDOW:
                        cand_conv[:beam_w] = cand_conv[anchors[p]]
                        cand_ssm[:beam_w] = cand_ssm[anchors[p]]
                        anchors = torch.arange(
                            beam_w, device=device, dtype=torch.int32
                        )
                    else:
                        anchors = anchors[p]

        for s in range(num_steps):
            torch.testing.assert_close(cand_outs[s], ref_outs[s], rtol=0, atol=0)
        torch.testing.assert_close(cand_conv[beam_w], ref_conv[beam_w], rtol=0, atol=0)
        torch.testing.assert_close(cand_ssm[beam_w], ref_ssm[beam_w], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
