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
                device="npu:0",
                enable_mamba_cache_stochastic_rounding=False,
                mamba_cache_philox_rounds=0,
            )
        )

    def test_backend_uses_resolved_device(self):
        args = SimpleNamespace(
            device=None,
            mamba_backend="sgl_kernel_npu",
            enable_mamba_cache_stochastic_rounding=False,
            mamba_cache_philox_rounds=0,
            _resolved_overrides=[("platform", {"device": "npu"})],
        )
        self.dispatch.initialize_mamba_selective_state_update_backend(args)
        self.assertIsInstance(
            self.dispatch._mamba_ssu_backend, self.dispatch.SGLKernelNPUSSUBackend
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

    def test_nano_and_super_full_head_shapes(self):
        from sglang.kernels.ops.mamba.triton_ops import ssd_combined

        for heads, dim, chunk in ((96, 80, 256), (128, 64, 128)):
            with self.subTest(heads=heads, dim=dim, chunk=chunk):
                groups, state_size, length = 8, 128, 2
                x = self.rand(1, length, heads, dim)
                dt = self.rand(1, length, heads, dtype=torch.float32)
                a = -self.rand(heads, dtype=torch.float32).abs()
                b = self.rand(1, length, groups, state_size)
                c = self.rand(1, length, groups, state_size)
                out = torch.empty_like(x)
                final = ssd_combined.mamba_chunk_scan_combined(
                    x,
                    dt,
                    a,
                    b,
                    c,
                    chunk,
                    out=out,
                    dt_softplus=True,
                    return_final_states=True,
                    state_dtype=torch.float32,
                )
                x_cpu, dt_cpu = (
                    x.cpu().float()[0],
                    torch.nn.functional.softplus(dt.cpu()[0]),
                )
                a_cpu, b_cpu, c_cpu = a.cpu(), b.cpu().float()[0], c.cpu().float()[0]
                state = torch.zeros(heads, dim, state_size)
                expected = []
                for token in range(length):
                    b_head = b_cpu[token].repeat_interleave(heads // groups, dim=0)
                    c_head = c_cpu[token].repeat_interleave(heads // groups, dim=0)
                    decay = (dt_cpu[token] * a_cpu).exp()
                    state = (
                        state * decay[:, None, None]
                        + (x_cpu[token] * dt_cpu[token, :, None])[:, :, None]
                        * b_head[:, None, :]
                    )
                    expected.append((state * c_head[:, None, :]).sum(dim=-1))
                torch.testing.assert_close(
                    out.cpu().float()[0], torch.stack(expected), atol=1e-2, rtol=2e-2
                )
                torch.testing.assert_close(final.cpu()[0], state, atol=1e-2, rtol=2e-2)

    def test_conv_history_view_with_speculative_extra_window(self):
        from sgl_kernel_npu.operators.mamba import (
            causal_conv1d_fn,
            causal_conv1d_update,
        )

        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendMamba2AttnBackend,
        )

        pool, channels, history, extra = 6, 128, 3, 3
        conv = self.rand(pool, history + extra, channels)
        conv_before = conv.cpu()
        expected = conv_before.clone()
        history_view = AscendMamba2AttnBackend._mixer_conv_state(
            SimpleNamespace(conv_history_len=history), conv
        )
        self.assertFalse(history_view.is_contiguous())
        self.assertEqual(
            history_view.stride(), ((history + extra) * channels, 1, channels)
        )
        weights = self.rand(channels, history + 1)
        bias = self.rand(channels)
        prefill = self.rand(7, channels)
        weights_cpu, bias_cpu = weights.cpu().float(), bias.cpu().float()
        prefill_cpu = prefill.cpu()

        def reference(sequence):
            out = torch.nn.functional.conv1d(
                sequence.T[None].float(),
                weights_cpu[:, None, :],
                bias_cpu,
                groups=channels,
            )
            return torch.nn.functional.silu(out[0].T).bfloat16()

        # Warm and cold requests share one packed prefill batch.
        expected_prefill = []
        for slot, start, end, warm in ((4, 0, 2, True), (1, 2, 7, False)):
            initial = (
                expected[slot, -history:]
                if warm
                else torch.zeros_like(expected[slot, -history:])
            )
            sequence = torch.cat((initial, prefill_cpu[start:end]))
            expected_prefill.append(reference(sequence))
            expected[slot, -history:] = sequence[-history:]
        actual = causal_conv1d_fn(
            prefill.T,
            weights,
            bias,
            query_start_loc=torch.tensor([0, 2, 7], dtype=torch.int32).npu(),
            cache_indices=torch.tensor([4, 1], dtype=torch.int32).npu(),
            has_initial_state=torch.tensor([True, False]).npu(),
            conv_states=history_view,
            activation="silu",
        )
        torch.testing.assert_close(
            actual.T.cpu(), torch.cat(expected_prefill), atol=2e-3, rtol=1e-2
        )
        torch.testing.assert_close(conv.cpu(), expected, atol=0, rtol=0)

        decode = self.rand(3, channels)
        expected_output = []
        for row, slot in ((0, 1), (2, 4)):
            sequence = torch.cat(
                (expected[slot, -history:], decode[row : row + 1].cpu())
            )
            expected_output.append(reference(sequence))
            expected[slot, -history:] = sequence[-history:]
        actual = causal_conv1d_update(
            decode,
            history_view,
            weights,
            bias,
            "silu",
            conv_state_indices=torch.tensor([1, -1, 4], dtype=torch.int32).npu(),
        )
        torch.testing.assert_close(
            actual.cpu()[[0, 2]], torch.cat(expected_output), atol=2e-3, rtol=1e-2
        )
        torch.testing.assert_close(conv.cpu(), expected, atol=0, rtol=0)

    def test_mtp_tracking_skips_invalid_destinations(self):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as ascend,
        )

        conv = self.rand(2, 7, 6, 128)
        temporal = self.rand(2, 7, 16, 64, 128, dtype=torch.float32)
        snapshots = self.rand(2, 4, 4, 16, 64, 128, dtype=torch.float32)
        cache = SimpleNamespace(
            conv=[conv], temporal=temporal, intermediate_ssm=snapshots
        )
        hybrid = SimpleNamespace(
            linear_attn_backend=SimpleNamespace(
                conv_history_len=3,
                state_pool=SimpleNamespace(
                    verify_scratch_by_request_unit=False,
                    get_speculative_mamba2_params_all_layers=lambda: cache,
                ),
            )
        )
        working = torch.tensor([0, 1, 2, -1], dtype=torch.int32).npu()
        track = torch.tensor([4, -1, 5, 6], dtype=torch.int32).npu()
        steps = torch.tensor([1, 1, -1, 2], dtype=torch.int32).npu()
        # Reuse the working slots with new states. Slots 3, 5 and 6 are sentinels.
        for by_unit in (False, True):
            hybrid.linear_attn_backend.state_pool.verify_scratch_by_request_unit = (
                by_unit
            )
            rows = [3, 1, 2] if by_unit else [0, 1, 2]
            units = torch.tensor([3, 1, 2, -1], dtype=torch.int32).npu()
            conv[:, :3].copy_(self.rand(2, 3, 6, 128))
            snapshots.normal_()
            before = conv.cpu()
            expected = temporal.cpu()
            expected[:, :3] = snapshots.cpu()[:, rows, 3]
            expected[:, 4] = snapshots[:, rows[0], 1].cpu()
            ascend.AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
                hybrid,
                torch.full_like(steps, 3),
                track,
                steps,
                None,
                state_slots=SimpleNamespace(
                    working=working, track=track, request_units=units
                ),
            )
            torch.testing.assert_close(temporal.cpu(), expected, atol=0, rtol=0)
            actual = conv.cpu()
            torch.testing.assert_close(
                actual[:, 4, -3:], before[:, 0, 1:4], atol=0, rtol=0
            )
            for slot in (0, 1, 2, 3, 5, 6):
                torch.testing.assert_close(
                    actual[:, slot], before[:, slot], atol=0, rtol=0
                )

    def test_tree_mtp_rejected(self):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as ascend,
        )

        cls = ascend.AscendMamba2AttnBackend
        backend = object.__new__(cls)
        backend.topk = 2
        with (
            patch.object(ascend, "mamba2_config") as config,
            patch.object(cls.__bases__[0], "__init__", return_value=None),
        ):
            config.return_value.mamba2_cache_params.shape.conv_kernel = 4
            with self.assertRaisesRegex(ValueError, "linear speculative"):
                cls.__init__(backend, SimpleNamespace(model_config=None))

    def test_verify_padding_and_draft_lengths(self):
        from sgl_kernel_npu.operators.mamba import conv_state_rollback

        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendMamba2AttnBackend,
        )

        history, channels, batch = 3, 128, 4
        backend = object.__new__(AscendMamba2AttnBackend)
        backend.pad_slot_id = -1
        backend.conv_history_len = history
        layouts = [[0, -1, -1, -1], [0, 1, -1, -1], [0, 1, 2, -1], [0, 1, -1, 2]]
        for draft, layout, step in (
            (d, l, k) for d in (2, 4) for l in layouts for k in range(d)
        ):
            with self.subTest(draft=draft, layout=layout, step=step):
                slots = torch.tensor(layout, dtype=torch.int32).npu()
                conv = self.rand(4, history + draft - 1, channels)
                before = conv.cpu().clone()
                inputs = self.rand(batch, draft, channels)
                weight = self.rand(channels, history + 1)
                steps = torch.tensor(
                    [(step + slot) % draft if slot >= 0 else -1 for slot in layout],
                    dtype=torch.int32,
                ).npu()
                metadata = SimpleNamespace(
                    retrieve_parent_token=None,
                    num_prefills=0,
                    num_decodes=batch,
                    mamba_cache_indices=slots,
                    draft_token_num=draft,
                    query_start_loc=torch.arange(
                        0, (batch + 1) * draft, draft, dtype=torch.int32
                    ).npu(),
                )
                actual = backend.verify_causal_conv(
                    inputs.flatten(0, 1), conv, weight, None, "silu", metadata
                ).reshape(batch, draft, channels)
                expected_conv = before.clone()
                for row, slot in enumerate(layout):
                    if slot < 0:
                        continue
                    seq = torch.cat((before[slot, -history:], inputs[row].cpu()))
                    expected = torch.nn.functional.conv1d(
                        seq.T[None].float(),
                        weight.cpu().float()[:, None, :],
                        groups=channels,
                    )
                    expected = torch.nn.functional.silu(expected[0].T).bfloat16()
                    torch.testing.assert_close(
                        actual[row].cpu(), expected, atol=2e-3, rtol=1e-2
                    )
                    committed = int(steps[row].cpu()) + 1
                    expected_conv[slot, -history:] = seq[: history + committed][
                        -history:
                    ]
                conv_state_rollback(
                    conv[None], slots, steps, draft, active_tail=history
                )
                torch.testing.assert_close(
                    conv.cpu()[:, -history:],
                    expected_conv[:, -history:],
                    atol=0,
                    rtol=0,
                )

    def test_linear_ssu_verify_and_commit(self):
        from sgl_kernel_npu.operators import mamba

        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend,
            AscendMamba2AttnBackend,
        )

        batch, heads, dim, state, draft, history = 3, 16, 64, 128, 4, 3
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
        conv_weight = torch.nn.Parameter(
            self.rand(channels, 1, history + 1), requires_grad=False
        )

        def load_weight(param, loaded_weight):
            param.copy_(loaded_weight)

        conv_weight.weight_loader = load_weight
        mixer = SimpleNamespace(conv1d=SimpleNamespace(weight=conv_weight))
        backend = object.__new__(AscendMamba2AttnBackend)
        backend.pad_slot_id = -1
        backend.conv_history_len = history
        metadata = SimpleNamespace(
            is_target_verify=True,
            num_prefills=0,
            num_decodes=batch,
            mamba_cache_indices=slots,
            draft_token_num=draft,
            retrieve_parent_token=None,
            query_start_loc=torch.arange(
                0, (batch + 1) * draft, draft, dtype=torch.int32
            ).npu(),
        )
        backend.forward_metadata = metadata
        verify = backend._get_verify_causal_conv(mixer)
        cached = mixer.conv1d._ascend_verify_weight
        self.assertIs(
            backend._get_verify_causal_conv(mixer).keywords["weight_t"], cached
        )
        replacement = self.rand(channels, 1, history + 1)
        conv_weight.weight_loader(conv_weight, replacement)
        self.assertIs(mixer.conv1d._ascend_verify_weight, cached)
        torch.testing.assert_close(cached.cpu(), replacement.squeeze(1).T.cpu())
        args = (draft_input.flatten(0, 1), conv, conv_weight.squeeze(1), None, "silu")
        metadata.num_prefills = 1
        with self.assertRaisesRegex(NotImplementedError, "mixed prefill"):
            verify(*args, metadata)
        metadata.num_prefills = 0
        metadata.draft_token_num = 2
        with self.assertRaisesRegex(ValueError, "draft length"):
            verify(*args, metadata)
        metadata.draft_token_num = draft
        backend._verify_accepted_tokens = torch.full(
            (batch + 1,), draft, dtype=torch.int32, device="npu"
        )
        backend._verify_buffer_draft_token_num = draft
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as ascend,
        )

        with patch.object(
            ascend, "causal_conv1d", wraps=ascend.causal_conv1d
        ) as causal:
            verify(*args, metadata)
        self.assertEqual(
            causal.call_args.kwargs["num_accepted_tokens"].data_ptr(),
            backend._verify_accepted_tokens.data_ptr(),
        )
        cache = SimpleNamespace(
            conv=[conv[None]],
            temporal=temporal[None],
            intermediate_ssm=snapshots[:, :draft][None],
        )
        hybrid = SimpleNamespace(
            linear_attn_backend=SimpleNamespace(
                conv_history_len=history,
                state_pool=SimpleNamespace(
                    verify_scratch_by_request_unit=False,
                    get_speculative_mamba2_params_all_layers=lambda: cache,
                ),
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


if __name__ == "__main__":
    unittest.main()
