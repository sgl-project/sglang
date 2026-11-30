import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.beam_replay_layout import (
    GDN_BEAM_REPLAY_WINDOW,
    conv_records_per_state_slot,
    records_per_state_slot,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.mamba.triton_ops.mamba_ssm import selective_state_update
from sglang.srt.beam_search.beam_group import BeamGroup
from sglang.srt.beam_search.recurrent import PackedTokBeamReplay
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestMambaBeamReplay(CustomTestCase):
    def test_fold_matches_dense_with_parent_forks_and_an_ordinary_row(self):
        torch.manual_seed(2)
        device, dtype = "cuda", torch.bfloat16
        width, heads, dim, state_dim, groups = 16, 4, 64, 128, 2
        batch, window = width + 1, GDN_BEAM_REPLAY_WINDOW
        hidden, bc = heads * dim, groups * state_dim
        conv_dim = hidden + 2 * bc
        weight = torch.randn(conv_dim, 4, device=device, dtype=dtype)
        a = (-torch.rand(heads, device=device))[:, None, None].expand(
            -1, dim, state_dim
        )
        bias = torch.randn(heads, device=device)[:, None].expand(-1, dim)
        d = torch.ones_like(bias)
        dense_conv = torch.randn(batch, conv_dim, 3, device=device, dtype=dtype)
        dense_state = torch.randn(
            batch, heads, dim, state_dim, device=device, dtype=dtype
        )
        dense_conv[:width] = dense_conv[:1]
        dense_state[:width] = dense_state[:1]
        ssm_per = records_per_state_slot(dim, state_dim, 2)
        conv_per = conv_records_per_state_slot(heads, dim, state_dim, 2, conv_dim, 2)
        sslots, cslots = ((window * width + n - 1) // n for n in (ssm_per, conv_per))
        total = batch + sslots + cslots
        conv = dense_conv.clone()
        state = dense_state.new_empty((total, heads, dim, state_dim))
        state[:batch] = dense_state
        records = state.view(total, -1)
        rows = torch.arange(batch, dtype=torch.int32, device=device)
        ssm_arena, conv_arena = torch.arange(batch, total, device=device).split(
            (sslots, cslots)
        )
        replay = PackedTokBeamReplay(
            rows[:width], ssm_arena, ssm_per, conv_arena, conv_per, width, window
        )
        group = BeamGroup(
            beam_width=width, max_new_tokens=10, read_only_terminal_state=True
        )

        def decode(conv, state, *, tape=None, taps=None, read_only=None):
            x, b, c = causal_conv1d_update(
                xbc,
                conv,
                weight,
                activation="silu",
                conv_state_indices=rows,
                read_only_state_rows=read_only,
                beam_conv_replay_rows=taps,
                beam_conv_records=records if taps is not None else None,
                conv_records_per_slot=conv_per,
            ).split((hidden, bc, bc), dim=-1)
            out = x.new_empty((batch, heads, dim))
            selective_state_update(
                state,
                x.view_as(out),
                dt,
                a,
                b.view(batch, groups, state_dim),
                c.view(batch, groups, state_dim),
                D=d,
                dt_bias=bias,
                dt_softplus=True,
                state_batch_indices=rows,
                out=out,
                read_only_state_rows=read_only,
                beam_replay_window_rows=tape,
            )
            return out

        group.num_generated = 1
        while not group.launch_complete():
            xbc = torch.randn(batch, conv_dim, device=device, dtype=dtype)
            dt = torch.randn(batch, heads, 1, device=device, dtype=dtype).expand(
                -1, -1, dim
            )
            terminal = group.terminal_state_is_read_only()
            tape, taps = (
                F.pad(table, (0, 0, 0, 1), value=-1)
                for table in (
                    replay.window_rows_for_decode(group),
                    replay.conv_rows_for_decode(group),
                )
            )
            actual = decode(
                conv,
                state,
                tape=tape,
                taps=taps,
                read_only=rows < width if terminal else None,
            )
            expected = decode(dense_conv, dense_state)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            group.num_generated += 1
            if not terminal:
                parents = torch.randint(width, (width,), device=device)
                dense_conv[:width] = dense_conv[parents]
                dense_state[:width] = dense_state[parents]
                fork = replay.advance(group, parents)
                if fork is not None:
                    src, dst = (x.long() for x in fork)
                    for cache in (conv, state):
                        cache[dst] = cache[src]
        torch.testing.assert_close(
            (conv[width], state[width]),
            (dense_conv[width], dense_state[width]),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
