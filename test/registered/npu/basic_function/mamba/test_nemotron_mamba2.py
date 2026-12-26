"""Ascend Mamba2 backend selection, SSD wiring and speculative state handling."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestAscendNemotronMamba2(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.mamba.triton_ops import ssu_dispatch
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend,
        )

        self.ascend = ascend_hybrid_linear_attn_backend
        self.dispatch = ssu_dispatch
        self.addCleanup(
            setattr, ssu_dispatch, "_mamba_ssu_backend", ssu_dispatch._mamba_ssu_backend
        )
        self.generator = torch.Generator().manual_seed(32)

    def rand(self, *shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=self.generator) * 0.2).to(dtype).npu()

    def initialize_backend(self, name):
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.arg_groups.overrides import (
            collect_model_override_declarations,
            validate_declarations,
        )
        from sglang.srt.server_args import ServerArgs

        arch = "NemotronHForCausalLM"
        hf_config = SimpleNamespace(architectures=[arch])
        args = ServerArgs(model_path="nano", device="npu", mamba_backend=name)
        args._model_config = SimpleNamespace(quantization=None, hf_config=hf_config)
        declarations = collect_model_override_declarations(arch, args, hf_config)
        validate_declarations(args, declarations)
        args._resolved_overrides = declarations
        self.assertEqual(args.mamba_backend, name)
        self.assertEqual(resolved_view(args).mamba_backend, "sgl_kernel_npu")
        self.dispatch.initialize_mamba_selective_state_update_backend(args)
        self.assertIsInstance(
            self.dispatch._mamba_ssu_backend, self.dispatch.SGLKernelNPUSSUBackend
        )

    def test_backend_resolution(self):
        for name in ("triton", "sgl_kernel_npu"):
            self.initialize_backend(name)
        with self.assertRaisesRegex(ValueError, "Ascend Mamba"):
            self.initialize_backend("flashinfer")

    def test_packed_ssd_bindings(self):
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
        out = torch.empty_like(inputs[0])
        _, final, tracked = ssd_combined.mamba_chunk_scan_combined(
            *inputs,
            initial_states=self.rand(3, heads, dim, state, dtype=torch.float32),
            out=out,
            **options,
        )
        for result in (out, final, tracked):
            self.assertTrue(torch.isfinite(result).all().item())

    def test_conv_history_view(self):
        pool, channels, history, extra = 6, 128, 3, 3
        conv = self.rand(pool, history + extra, channels)
        history_view = self.ascend.AscendMamba2AttnBackend._mixer_conv_state(
            SimpleNamespace(conv_history_len=history), conv
        )
        self.assertFalse(history_view.is_contiguous())
        self.assertEqual(
            history_view.stride(), ((history + extra) * channels, 1, channels)
        )
        self.assertEqual(history_view.data_ptr(), conv[:, -history:].data_ptr())
        torch.testing.assert_close(history_view, conv[:, -history:].transpose(-1, -2))

    def test_mtp_tracking_skips_invalid_destinations(self):
        conv = self.rand(2, 7, 6, 128)
        temporal = self.rand(2, 7, 16, 64, 128, dtype=torch.float32)
        snapshots = self.rand(2, 5, 4, 16, 64, 128, dtype=torch.float32)
        cache = SimpleNamespace(
            conv=[conv], temporal=temporal, intermediate_ssm=snapshots
        )
        hybrid = SimpleNamespace(
            _update_ple_state_after_mtp_verify=Mock(),
            linear_attn_backend=SimpleNamespace(
                _request_ids=SimpleNamespace(ids=lambda rows: torch.full_like(rows, 4)),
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
            if by_unit:
                # GDN uses full-window rollback and has no Mamba2 history field.
                del hybrid.linear_attn_backend.conv_history_len
            hybrid.linear_attn_backend.state_pool.verify_scratch_by_request_unit = (
                by_unit
            )
            rows = [3, 1, 2] if by_unit else [0, 1, 2]
            units = torch.tensor([3, 1, 2, -1], dtype=torch.int32).npu()
            conv[:, :3].copy_(self.rand(2, 3, 6, 128))
            snapshots.normal_()
            before = conv.cpu()
            expected = temporal.cpu()
            expected[:, :3] = snapshots.cpu()[:, rows, 1]
            expected[:, 4] = snapshots[:, rows[0], 1].cpu()
            self.ascend.AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
                hybrid,
                torch.full_like(steps, 1),
                track,
                steps,
                None,
                state_slots=SimpleNamespace(
                    working=working, track=track, request_units=units
                ),
            )
            hybrid._update_ple_state_after_mtp_verify.assert_called_once()
            hybrid._update_ple_state_after_mtp_verify.reset_mock()
            torch.testing.assert_close(temporal.cpu(), expected, atol=0, rtol=0)
            actual = conv.cpu()
            torch.testing.assert_close(
                actual[:, 4, -3:], before[:, 0, 1:4], atol=0, rtol=0
            )
            tail = 4 if by_unit else 3
            torch.testing.assert_close(
                actual[:, :3, -tail:], before[:, :3, 4 - tail : 4], atol=0, rtol=0
            )
            for slot in (3, 5, 6):
                torch.testing.assert_close(
                    actual[:, slot], before[:, slot], atol=0, rtol=0
                )

    def test_tree_mtp_rejected(self):
        cls = self.ascend.AscendMamba2AttnBackend
        backend = object.__new__(cls)
        backend.topk = 2
        with (
            patch.object(self.ascend, "mamba2_config") as config,
            patch.object(cls.__bases__[0], "__init__", return_value=None),
        ):
            config.return_value.mamba2_cache_params.shape.conv_kernel = 4
            with self.assertRaisesRegex(ValueError, "linear speculative"):
                cls.__init__(backend, SimpleNamespace(model_config=None))

    def test_ragged_verify_rejected(self):
        backend = object.__new__(self.ascend.AscendMamba2AttnBackend)
        for init in (
            backend.init_forward_metadata,
            backend.init_forward_metadata_out_graph,
        ):
            with self.assertRaisesRegex(NotImplementedError, "ragged verify"):
                init(SimpleNamespace(ragged_verify_layout=object()))

    def test_ssu_snapshot_adapter(self):
        from sgl_kernel_npu.operators import mamba

        batch, heads, dim, state, draft = 2, 2, 64, 128, 4
        slots = torch.tensor([1, 0], dtype=torch.int32).npu()
        temporal = self.rand(batch, heads, dim, state, dtype=torch.float32)
        before = temporal.clone()
        snapshots = torch.full(
            (batch * 2, draft + 1, heads, dim, state), float("nan"), device="npu"
        )[::2]
        x = self.rand(batch, draft, heads, dim)
        with patch.object(
            mamba, "selective_state_update", wraps=mamba.selective_state_update
        ) as ssu:
            self.initialize_backend("triton")
            self.dispatch.selective_state_update(
                temporal,
                x,
                self.rand(batch, draft, heads, 1, dtype=torch.float32).expand_as(x),
                -self.rand(heads, 1, 1, dtype=torch.float32)
                .abs()
                .expand(heads, dim, state),
                self.rand(batch, draft, 1, state),
                self.rand(batch, draft, 1, state),
                dt_softplus=True,
                state_batch_indices=slots,
                out=torch.empty_like(x),
                disable_state_update=True,
                intermediate_states_buffer=snapshots,
                intermediate_state_indices=torch.arange(batch, dtype=torch.int32).npu(),
                cache_steps=draft,
            )
        self.assertEqual(ssu.call_args.kwargs["cache_steps"], draft + 1)
        self.assertTrue(torch.isfinite(snapshots[:, :draft]).all().item())
        self.assertTrue(torch.isnan(snapshots[:, draft:]).all().item())
        torch.testing.assert_close(temporal, before, atol=0, rtol=0)

    def test_verify_conv(self):
        for draft, layout in ((2, [0, -1]), (4, [1, -1, 0])):
            with self.subTest(draft=draft):
                self.check_verify_conv(draft, layout)

    def check_verify_conv(self, draft, layout):
        batch, history, channels = len(layout), 3, 128
        slots = torch.tensor(layout, dtype=torch.int32).npu()
        conv = self.rand(4, history + draft - 1, channels)
        draft_input = self.rand(batch, draft, channels)
        conv_weight = torch.nn.Parameter(
            self.rand(channels, 1, history + 1), requires_grad=False
        )

        def load_weight(param, loaded_weight):
            param.copy_(loaded_weight)

        conv_weight.weight_loader = load_weight
        mixer = SimpleNamespace(conv1d=SimpleNamespace(weight=conv_weight))
        backend = object.__new__(self.ascend.AscendMamba2AttnBackend)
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
        plain = SimpleNamespace(conv1d=SimpleNamespace(weight=conv_weight.detach()))
        self.assertIsNotNone(backend._get_verify_causal_conv(plain))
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
        metadata.draft_token_num = draft + 1
        with self.assertRaisesRegex(ValueError, "draft length"):
            verify(*args, metadata)
        metadata.draft_token_num = draft
        backend._verify_accepted_tokens = torch.full(
            (batch + 1,), draft, dtype=torch.int32, device="npu"
        )
        backend._verify_buffer_draft_token_num = draft
        with patch.object(
            self.ascend, "causal_conv1d", wraps=self.ascend.causal_conv1d
        ) as causal:
            verify(*args, metadata)
        self.assertEqual(
            causal.call_args.kwargs["num_accepted_tokens"].data_ptr(),
            backend._verify_accepted_tokens.data_ptr(),
        )
        for row, slot in enumerate(layout):
            if slot >= 0:
                torch.testing.assert_close(
                    conv[slot, -draft:], draft_input[row], atol=0, rtol=0
                )


if __name__ == "__main__":
    unittest.main()
