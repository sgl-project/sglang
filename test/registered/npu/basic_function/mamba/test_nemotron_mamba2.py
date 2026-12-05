"""Ascend Mamba2 regressions using Nemotron Super TP=8 rank-local shapes."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestAscendNemotronMamba2(unittest.TestCase):
    def setUp(self):
        from sglang.kernels.ops.mamba.triton_ops import ssu_dispatch

        self.dispatch = ssu_dispatch
        self.addCleanup(
            setattr, ssu_dispatch, "_mamba_ssu_backend", ssu_dispatch._mamba_ssu_backend
        )
        self.generator = torch.Generator().manual_seed(32)

    def rand(self, *shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=self.generator) * 0.2).to(dtype).npu()

    def initialize_backend(self, name):
        self.dispatch.initialize_mamba_selective_state_update_backend(
            SimpleNamespace(
                mamba_backend=name,
                device="npu",
                enable_mamba_cache_stochastic_rounding=False,
                mamba_cache_philox_rounds=0,
            )
        )

    def test_packed_ssd_cold_and_warm(self):
        from sgl_kernel_npu.operators import mamba

        from sglang.kernels.ops.mamba.triton_ops import ssd_combined
        from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

        heads, dim, state = 16, 64, 128
        bounds = torch.tensor([0, 59, 151, 197], dtype=torch.int32)
        total = int(bounds[-1])
        chunk_indices, chunk_offsets = (
            Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(bounds, 128, total)
        )
        inputs = (
            self.rand(1, total, heads, dim),
            self.rand(1, total, heads, dtype=torch.float32),
            -self.rand(heads, dtype=torch.float32).abs(),
            self.rand(1, total, 1, state),
            self.rand(1, total, 1, state),
            128,
        )
        options = dict(
            seq_idx=torch.repeat_interleave(
                torch.arange(3, dtype=torch.int32), bounds.diff()
            )[None].npu(),
            chunk_indices=chunk_indices.npu(),
            chunk_offsets=chunk_offsets.npu(),
            cu_seqlens=bounds.npu(),
            dt_softplus=True,
            return_varlen_states=True,
            return_track_states=True,
            track_seq_idx=torch.arange(3).npu(),
            track_end_locs=torch.tensor([21, 133, 170]).npu(),
            state_dtype=torch.float32,
        )

        x, dt, a, b, c = (
            t.float().cpu()[0] if t.ndim > 1 else t.cpu() for t in inputs[:-1]
        )
        dt = torch.nn.functional.softplus(dt)
        starts = bounds.tolist()
        tracking_ends = options["track_end_locs"].cpu().tolist()

        def reference(initial):
            out = torch.empty_like(x)
            final = []
            tracked = []
            for row, (start, end) in enumerate(zip(starts, starts[1:])):
                current = (
                    torch.zeros(heads, dim, state) if initial is None else initial[row]
                )
                for token in range(start, end):
                    decay = (dt[token] * a).exp()
                    update = x[token] * dt[token, :, None]
                    current = (
                        current * decay[:, None, None] + update[:, :, None] * b[token]
                    )
                    out[token] = (current * c[token]).sum(-1)
                    if token + 1 == tracking_ends[row]:
                        tracked.append(current)
                final.append(current)
            return out[None].bfloat16(), torch.stack(final), torch.stack(tracked)[None]

        operators = {
            "ssd_chunk_cumsum_fwd": "_chunk_cumsum_fwd",
            "ssd_chunk_state_fwd": "_chunk_state_fwd",
            "ssd_state_passing_fwd": "_state_passing_fwd",
            "ssd_bmm_chunk_fwd": "_bmm_chunk_fwd",
            "ssd_chunk_scan_fwd": "_chunk_scan_fwd",
            "ssd_chunk_state_varlen": "chunk_state_varlen",
        }
        for npu_op, bound_op in operators.items():
            self.assertIs(getattr(ssd_combined, bound_op), getattr(mamba, npu_op))
        for warm in (False, True):
            with self.subTest(warm=warm):
                initial = (
                    self.rand(3, heads, dim, state, dtype=torch.float32)
                    if warm
                    else None
                )
                out = torch.empty_like(inputs[0])
                with ExitStack() as patches:
                    calls = {}
                    for npu_op, bound_op in operators.items():
                        calls[npu_op] = patches.enter_context(
                            patch.object(
                                ssd_combined, bound_op, wraps=getattr(mamba, npu_op)
                            )
                        )
                    _, final, tracked = ssd_combined.mamba_chunk_scan_combined(
                        *inputs, initial_states=initial, out=out, **options
                    )
                for op, mock in calls.items():
                    self.assertEqual(
                        mock.call_count, 2 if op == "ssd_chunk_state_varlen" else 1, op
                    )
                self.assertNotIn(
                    "cu_seqlens", calls["ssd_chunk_scan_fwd"].call_args.kwargs
                )
                actual = tuple(t.cpu() for t in (out, final, tracked))
                expected = reference(initial.cpu() if warm else None)
                torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-2)

    def test_linear_ssu_verify_and_commit(self):
        from sgl_kernel_npu.operators import mamba

        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend,
            AscendMamba2AttnBackend,
        )

        batch, heads, dim, state, draft, history = 3, 16, 64, 128, 4, 3
        from_context = SimpleNamespace(pad_slot_id=-1)
        channels = heads * dim + 2 * state
        slots = torch.tensor([3, 1, 2], dtype=torch.int32).npu()
        committed = (1, 2, draft)  # Mandatory target token plus 0, 1, or 3 drafts.
        steps = torch.tensor([0, 1, draft - 1], dtype=torch.int32).npu()
        before = self.rand(4, heads, dim, state, dtype=torch.float32)
        temporal = before.clone()
        snapshot_storage = torch.full(
            (batch * 2, draft + 1, heads, dim, state), float("nan"), device="npu"
        )
        snapshots = snapshot_storage[::2]
        x = self.rand(batch, draft, heads, dim)
        dt = self.rand(batch, draft, heads, 1, dtype=torch.float32).expand_as(x)
        a = -self.rand(heads, 1, 1, dtype=torch.float32).abs().expand(heads, dim, state)
        b = self.rand(batch, draft, 1, state)
        c = self.rand(batch, draft, 1, state)
        out = torch.empty_like(x)
        with patch.object(
            mamba, "selective_state_update", wraps=mamba.selective_state_update
        ) as ssu:
            self.initialize_backend("triton")
            self.assertIsInstance(
                self.dispatch._mamba_ssu_backend, self.dispatch.SGLKernelNPUSSUBackend
            )
            self.dispatch.selective_state_update(
                temporal,
                x,
                dt,
                a,
                b,
                c,
                dt_softplus=True,
                state_batch_indices=slots,
                out=out,
                disable_state_update=True,
                intermediate_states_buffer=snapshots,
                intermediate_state_indices=torch.arange(batch, dtype=torch.int32).npu(),
                cache_steps=draft,
            )
        ssu.assert_called_once()
        self.assertEqual(ssu.call_args.kwargs["cache_steps"], draft + 1)
        self.assertTrue(torch.isfinite(snapshots[:, :draft].cpu()).all().item())
        self.assertTrue(torch.isnan(snapshots[:, draft:].cpu()).all().item())
        self.assertTrue(torch.isnan(snapshot_storage[1::2].cpu()).all().item())
        torch.testing.assert_close(temporal.cpu(), before.cpu(), atol=0, rtol=0)
        self.assertTrue(torch.isfinite(out.cpu()).all().item())

        conv = self.rand(4, history + draft - 1, channels)
        initial_conv = conv.cpu().clone()
        draft_input = self.rand(batch, draft, channels)
        AscendMamba2AttnBackend.verify_causal_conv(
            from_context,
            draft_input.flatten(0, 1),
            conv,
            self.rand(channels, history + 1),
            None,
            "silu",
            SimpleNamespace(
                mamba_cache_indices=slots,
                num_decodes=batch,
                draft_token_num=draft,
                retrieve_parent_token=None,
                query_start_loc=torch.arange(
                    0, (batch + 1) * draft, draft, dtype=torch.int32
                ).npu(),
            ),
        )
        cache = SimpleNamespace(
            conv=[conv[None]],
            temporal=temporal[None],
            intermediate_ssm=snapshots[:, :draft][None],
        )
        hybrid = SimpleNamespace(
            linear_attn_backend=SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: cache
                )
            )
        )
        AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
            hybrid, steps, None, None, None, state_slots=SimpleNamespace(working=slots)
        )
        expected_state = before.cpu()
        expected_conv = initial_conv
        for row, (slot, length) in enumerate(zip(slots.cpu().tolist(), committed)):
            expected_state[slot] = snapshots[row, length - 1].cpu()
            sequence = torch.cat(
                (initial_conv[slot, -history:], draft_input[row, :length].cpu())
            )
            expected_conv[slot, -history:] = sequence[-history:]
        torch.testing.assert_close(temporal.cpu(), expected_state, atol=0, rtol=0)
        torch.testing.assert_close(
            conv.cpu()[:, -history:], expected_conv[:, -history:], atol=0, rtol=0
        )
