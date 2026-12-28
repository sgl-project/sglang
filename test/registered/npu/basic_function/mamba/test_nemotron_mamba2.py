"""Ascend Mamba2 backend selection, SSD wiring and speculative state handling."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


def _ssd_token_recurrence_ref(x, dt, A, B, C, bounds, initial_states, track_end_locs):
    """Ground-truth FP32 per-token Mamba2 recurrence for packed varlen inputs."""
    x_f = x[0].float().cpu()
    dt_f = F.softplus(dt[0].float().cpu())
    a_f = A.float().cpu()
    b_f = B[0].float().cpu()
    c_f = C[0].float().cpu()
    init_f = initial_states.float().cpu()
    bounds_list = bounds.cpu().tolist()
    track_list = track_end_locs.cpu().tolist()

    total, heads, dim = x_f.shape
    ngroups, state = b_f.shape[1], b_f.shape[2]
    heads_per_group = heads // ngroups
    num_seqs = len(bounds_list) - 1

    out = torch.empty((1, total, heads, dim), dtype=torch.float32)
    final = torch.empty((num_seqs, heads, dim, state), dtype=torch.float32)
    tracked = torch.empty((1, num_seqs, heads, dim, state), dtype=torch.float32)

    for s in range(num_seqs):
        start, end = bounds_list[s], bounds_list[s + 1]
        h = init_f[s].clone()
        for t in range(start, end):
            dt_t = dt_f[t]
            d_a = torch.exp(dt_t * a_f)[:, None, None]
            b_t = b_f[t].repeat_interleave(heads_per_group, dim=0)
            c_t = c_f[t].repeat_interleave(heads_per_group, dim=0)
            h = d_a * h + (dt_t[:, None, None] * x_f[t][:, :, None] * b_t[:, None, :])
            out[0, t] = torch.einsum("hds,hs->hd", h, c_t)
            if t + 1 == track_list[s]:
                tracked[0, s] = h
        final[s] = h

    return out.to(x.dtype), final, tracked


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU required"
)
class TestAscendNemotronMamba2(CustomTestCase):
    def setUp(self):
        from sglang.kernels.ops.mamba.triton_ops import ssd_combined, ssu_dispatch
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend,
        )
        from sglang.srt.runtime_context import get_context

        ctx = get_context().override_server_args()
        ctx.install()
        self.addCleanup(ctx.restore)
        self.ascend = ascend_hybrid_linear_attn_backend
        self.dispatch = ssu_dispatch
        self.ssd = ssd_combined
        self.addCleanup(
            setattr, ssu_dispatch, "_mamba_ssu_backend", ssu_dispatch._mamba_ssu_backend
        )
        self.generator = torch.Generator().manual_seed(32)

    def rand(self, *shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=self.generator) * 0.2).to(dtype).npu()

    def _make_state_pool(
        self,
        conv: torch.Tensor,
        *,
        spec_cache: object | None = None,
    ):
        return SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv]),
            verify_scratch_by_request_unit=False,
            enable_linear_replayssm=False,
            replayssm_request_ring=False,
            get_speculative_mamba2_params_all_layers=lambda: spec_cache,
        )

    def _make_model_runner(
        self,
        *,
        conv: torch.Tensor | None = None,
        state_pool: object | None = None,
        conv_kernel: int = 4,
    ):
        from sglang.srt.configs.nemotron_h import NemotronHConfig

        if conv is None:
            conv = self.rand(4, conv_kernel + 2, 128)
        if state_pool is None:
            state_pool = self._make_state_pool(conv)
        hf_config = NemotronHConfig(
            architectures=["NemotronHForCausalLM"],
            layers_block_type=["mamba", "attention"],
            hidden_size=256,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            mamba_chunk_size=128,
            mamba_num_heads=8,
            mamba_n_groups=1,
            n_groups=1,
            mamba_head_dim=64,
            conv_kernel=conv_kernel,
        )
        model_config = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_config,
            is_draft_model=False,
        )
        request_ids = SimpleNamespace(ids=lambda rows: torch.full_like(rows, 4))
        req_to_token_pool = SimpleNamespace(
            holds_state_slots=False,
            state_sub_pool=None,
            mamba_pool=state_pool,
        )
        layer_router = SimpleNamespace(
            part_view=lambda _part: state_pool,
            part_indices=lambda _part: [0],
        )
        return SimpleNamespace(
            server_args=SimpleNamespace(enable_mis=False),
            device="npu",
            is_draft_worker=False,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool=SimpleNamespace(layer_router=layer_router),
            runner_ids=SimpleNamespace(
                state_ids=lambda _sub: request_ids,
                request_ids=lambda: request_ids,
            ),
            model_config=model_config,
        )

    def _build_mamba2_backend(self, *, topk: int = 1, runner=None, **runner_kwargs):
        from sglang.srt.runtime_context import get_spec

        if runner is None:
            runner = self._make_model_runner(**runner_kwargs)
        with get_spec().override(speculative_eagle_topk=topk):
            return self.ascend.AscendMamba2AttnBackend(runner)

    def _build_gdn_backend(self, *, runner=None, **runner_kwargs):
        from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
            AscendGDNAttnBackend,
        )
        from sglang.srt.layers.attention.linear.utils import (
            LinearAttnBackends,
            LinearAttnKernelBackend,
        )
        from sglang.srt.runtime_context import get_model, get_spec

        if runner is None:
            runner = self._make_model_runner(**runner_kwargs)
        backends = LinearAttnBackends(
            decode=LinearAttnKernelBackend.TRITON,
            prefill=LinearAttnKernelBackend.TRITON,
            verify=LinearAttnKernelBackend.TRITON,
        )
        with (
            get_spec().override(speculative_eagle_topk=1),
            get_model().override(linear_attn_backends=backends),
        ):
            return AscendGDNAttnBackend(runner)

    def _build_hybrid_backend(self, linear_backend, runner):
        full_attn = SimpleNamespace(
            token_to_kv_pool=linear_backend.token_to_kv_pool,
            req_to_token_pool=linear_backend.req_to_token_pool,
            runner_ids=runner.runner_ids,
            needs_cpu_seq_lens=False,
            use_captured_forward_metadata_for_breakable_cuda_graph=False,
        )
        return self.ascend.AscendHybridLinearAttnBackend(
            full_attn_backend=full_attn,
            linear_attn_backend=linear_backend,
            full_attn_layers=[],
        )

    def initialize_backend(self, name):
        from sglang.srt.arg_groups.mamba_hook import handle_mamba_backend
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
        handle_mamba_backend(args)
        self.dispatch.initialize_mamba_selective_state_update_backend(args)
        self.assertIsInstance(
            self.dispatch._mamba_ssu_backend, self.dispatch.SGLKernelNPUSSUBackend
        )

    def test_backend_resolution_and_validation(self):
        from sglang.srt.arg_groups.mamba_hook import handle_mamba_backend
        from sglang.srt.runtime_context import override_platform
        from sglang.srt.server_args import ServerArgs

        with self.assertLogs(
            "sglang.srt.arg_groups.model_overrides.nemotron_h", level="INFO"
        ) as logs:
            self.initialize_backend("triton")
        self.assertTrue(any("sgl_kernel_npu" in msg for msg in logs.output))
        self.initialize_backend("sgl_kernel_npu")

        with self.assertRaisesRegex(ValueError, "Ascend Mamba"):
            self.initialize_backend("flashinfer")

        non_npu_args = ServerArgs(
            model_path="nano", device="cuda", mamba_backend="sgl_kernel_npu"
        )
        with (
            override_platform(is_npu=False),
            self.assertRaisesRegex(ValueError, "requires an Ascend NPU"),
        ):
            handle_mamba_backend(non_npu_args)

        npu_args = ServerArgs(
            model_path="nano", device="npu", mamba_backend="sgl_kernel_npu"
        )
        import builtins

        real_import = builtins.__import__

        def _missing_mamba_ops(name, *args, **kwargs):
            if name == "sgl_kernel_npu.operators.mamba":
                raise ImportError("missing mamba ops")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=_missing_mamba_ops),
            self.assertRaisesRegex(ValueError, "sgl_kernel_npu Mamba operators"),
        ):
            handle_mamba_backend(npu_args)

    def test_packed_ssd_bindings_and_accuracy(self):
        from sgl_kernel_npu.operators import mamba

        from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

        operators = {
            "ssd_chunk_cumsum_fwd": "_chunk_cumsum_fwd",
            "ssd_chunk_state_fwd": "_chunk_state_fwd",
            "ssd_state_passing_fwd": "_state_passing_fwd",
            "ssd_bmm_chunk_fwd": "_bmm_chunk_fwd",
            "ssd_chunk_scan_fwd": "_chunk_scan_fwd",
            "ssd_chunk_state_varlen": "chunk_state_varlen",
        }
        for npu_op, bound_op in operators.items():
            self.assertIs(getattr(self.ssd, bound_op), getattr(mamba, npu_op))

        # Cover Nemotron-H (chunk=128, ngroups=1), GraniteMoeHybrid (chunk=256,
        # ngroups=1), and Falcon-H1 (chunk=256, ngroups=2, bf16/fp16) shapes.
        cases = (
            ("nemotron_h_bf16", 128, 16, 1, 64, 128, torch.bfloat16),
            ("granite_hybrid_bf16", 256, 16, 1, 64, 128, torch.bfloat16),
            ("falcon_h1_bf16", 256, 16, 2, 64, 128, torch.bfloat16),
            ("falcon_h1_fp16", 256, 16, 2, 64, 128, torch.float16),
        )
        for name, chunk_size, heads, ngroups, dim, state, dtype in cases:
            with self.subTest(case=name):
                bounds = torch.tensor(
                    [0, 59, chunk_size + 23, chunk_size + 69], dtype=torch.int32
                )
                total = int(bounds[-1])
                chunk_indices, chunk_offsets = (
                    Mamba2Metadata._query_start_loc_to_chunk_indices_offsets(
                        bounds, chunk_size, total
                    )
                )
                x = self.rand(1, total, heads, dim, dtype=dtype)
                dt = self.rand(1, total, heads, dtype=torch.float32)
                a_param = -self.rand(heads, dtype=torch.float32).abs()
                b_param = self.rand(1, total, ngroups, state, dtype=dtype)
                c_param = self.rand(1, total, ngroups, state, dtype=dtype)
                initial_states = self.rand(3, heads, dim, state, dtype=torch.float32)
                track_end_locs = torch.tensor([21, chunk_size + 5, chunk_size + 42])

                out = torch.empty_like(x)
                _, final, tracked = self.ssd.mamba_chunk_scan_combined(
                    x,
                    dt,
                    a_param,
                    b_param,
                    c_param,
                    chunk_size,
                    initial_states=initial_states,
                    out=out,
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
                    track_end_locs=track_end_locs.npu(),
                    state_dtype=torch.float32,
                )
                ref_out, ref_final, ref_tracked = _ssd_token_recurrence_ref(
                    x,
                    dt,
                    a_param,
                    b_param,
                    c_param,
                    bounds,
                    initial_states,
                    track_end_locs,
                )
                torch.testing.assert_close(out.cpu(), ref_out, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(final.cpu(), ref_final, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(
                    tracked.cpu(), ref_tracked, atol=2e-2, rtol=2e-2
                )

    def test_conv_history_view(self):
        pool, channels, history, extra = 6, 128, 3, 3
        conv = self.rand(pool, history + extra, channels)
        backend = self._build_mamba2_backend(conv=conv, conv_kernel=history + 1)
        history_view = backend._mixer_conv_state(conv)
        self.assertFalse(history_view.is_contiguous())
        self.assertEqual(
            history_view.stride(), ((history + extra) * channels, 1, channels)
        )
        self.assertEqual(history_view.data_ptr(), conv[:, -history:].data_ptr())
        torch.testing.assert_close(history_view, conv[:, -history:].transpose(-1, -2))

    def test_mamba2_mtp_tracking_skips_invalid_destinations(self):
        from sglang.srt.environ import envs

        conv = self.rand(2, 7, 6, 128)
        temporal = self.rand(2, 7, 16, 64, 128, dtype=torch.float32)
        snapshots = self.rand(2, 5, 4, 16, 64, 128, dtype=torch.float32)
        cache = SimpleNamespace(
            conv=[conv], temporal=temporal, intermediate_ssm=snapshots
        )
        state_pool = self._make_state_pool(conv[0], spec_cache=cache)
        runner = self._make_model_runner(
            conv=conv[0], state_pool=state_pool, conv_kernel=4
        )
        mamba2_backend = self._build_mamba2_backend(runner=runner)
        hybrid = self._build_hybrid_backend(mamba2_backend, runner)
        hybrid._update_ple_state_after_mtp_verify = Mock()

        working = torch.tensor([0, 1, 2, -1], dtype=torch.int32).npu()
        track = torch.tensor([4, -1, 5, 6], dtype=torch.int32).npu()
        steps = torch.tensor([1, 1, -1, 2], dtype=torch.int32).npu()
        req_rows = torch.tensor([3, 1, 2, 0], dtype=torch.int32).npu()

        # Slots 3, 5 and 6 are sentinels that must remain untouched.
        for by_unit, pp_spec, rows in (
            (False, False, [0, 1, 2]),
            (False, True, [3, 1, 2]),
            (True, False, [3, 1, 2]),
        ):
            with (
                self.subTest(by_unit=by_unit, pp_spec=pp_spec),
                patch.object(envs.SGLANG_ENABLE_PP_SPEC, "get", return_value=pp_spec),
            ):
                state_pool.verify_scratch_by_request_unit = by_unit
                units = torch.tensor([3, 1, 2, -1], dtype=torch.int32).npu()
                conv[:, :3].copy_(self.rand(2, 3, 6, 128))
                snapshots.normal_()
                before = conv.cpu()
                expected = temporal.cpu()
                expected[:, :3] = snapshots.cpu()[:, rows, 1]
                expected[:, 4] = snapshots[:, rows[0], 1].cpu()
                hybrid.update_mamba_state_after_mtp_verify(
                    torch.full_like(steps, 1),
                    track,
                    steps,
                    None,
                    req_pool_indices=req_rows,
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
                torch.testing.assert_close(
                    actual[:, :3, -3:], before[:, :3, 1:4], atol=0, rtol=0
                )
                for slot in (3, 5, 6):
                    torch.testing.assert_close(
                        actual[:, slot], before[:, slot], atol=0, rtol=0
                    )

    def test_gdn_mtp_verify_uses_batch_positions_under_pp_spec(self):
        from sglang.srt.environ import envs

        conv = self.rand(2, 7, 6, 128)
        temporal = self.rand(2, 7, 16, 64, 128, dtype=torch.float32)
        snapshots = self.rand(2, 5, 4, 16, 64, 128, dtype=torch.float32)
        cache = SimpleNamespace(
            conv=[conv], temporal=temporal, intermediate_ssm=snapshots
        )
        state_pool = self._make_state_pool(conv[0], spec_cache=cache)
        runner = self._make_model_runner(conv=conv[0], state_pool=state_pool)
        gdn_backend = self._build_gdn_backend(runner=runner)
        hybrid = self._build_hybrid_backend(gdn_backend, runner)
        hybrid._update_ple_state_after_mtp_verify = Mock()

        working = torch.tensor([0, 1, 2, -1], dtype=torch.int32).npu()
        track = torch.tensor([4, -1, 5, 6], dtype=torch.int32).npu()
        steps = torch.tensor([1, 1, -1, 2], dtype=torch.int32).npu()
        # Non-identity req_pool_indices and request_units; GDN must always read [0, 1, 2].
        req_rows = torch.tensor([3, 4, 2, 0], dtype=torch.int32).npu()
        units = torch.tensor([3, 4, 2, -1], dtype=torch.int32).npu()

        for by_unit in (False, True):
            with (
                self.subTest(by_unit=by_unit),
                patch.object(envs.SGLANG_ENABLE_PP_SPEC, "get", return_value=True),
            ):
                state_pool.verify_scratch_by_request_unit = by_unit
                conv[:, :3].copy_(self.rand(2, 3, 6, 128))
                snapshots.normal_()
                before = conv.cpu()
                expected = temporal.cpu()
                expected[:, :3] = snapshots.cpu()[:, [0, 1, 2], 1]
                expected[:, 4] = snapshots[:, 0, 1].cpu()

                hybrid.update_mamba_state_after_mtp_verify(
                    torch.full_like(steps, 1),
                    track,
                    steps,
                    None,
                    req_pool_indices=req_rows,
                    state_slots=SimpleNamespace(
                        working=working, track=track, request_units=units
                    ),
                )
                hybrid._update_ple_state_after_mtp_verify.assert_called_once()
                hybrid._update_ple_state_after_mtp_verify.reset_mock()
                torch.testing.assert_close(temporal.cpu(), expected, atol=0, rtol=0)
                actual = conv.cpu()
                # GDN uses full-window rollback (active_tail=None).
                torch.testing.assert_close(
                    actual[:, :3, -4:], before[:, :3, :4], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    actual[:, 4, -4:], before[:, 0, :4], atol=0, rtol=0
                )
                for slot in (3, 5, 6):
                    torch.testing.assert_close(
                        actual[:, slot], before[:, slot], atol=0, rtol=0
                    )

    def test_tree_mtp_rejected(self):
        with self.assertRaisesRegex(ValueError, "linear speculative"):
            self._build_mamba2_backend(topk=2)

    def test_ragged_verify_rejected(self):
        backend = self._build_mamba2_backend(topk=1)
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
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )

        batch, history, channels = len(layout), 3, 128
        slots = torch.tensor(layout, dtype=torch.int32).npu()
        conv = self.rand(4, history + draft - 1, channels)
        before_conv = conv.clone()
        draft_input = self.rand(batch, draft, channels)
        conv_weight = torch.nn.Parameter(
            self.rand(channels, 1, history + 1), requires_grad=False
        )

        def load_weight(param, loaded_weight):
            param.copy_(loaded_weight)

        conv_weight.weight_loader = load_weight

        mixer = torch.nn.Module()
        mixer.conv1d = torch.nn.Module()
        mixer.conv1d.weight = conv_weight
        backend = self._build_mamba2_backend(conv=conv, conv_kernel=history + 1, topk=1)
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

        # Direct weight update bypasses weight_loader and must refresh via hook.
        direct_replacement = self.rand(channels, 1, history + 1)
        _model_load_weights_direct(mixer, [("conv1d.weight", direct_replacement)])
        self.assertIs(mixer.conv1d._ascend_verify_weight, cached)
        torch.testing.assert_close(cached.cpu(), direct_replacement.squeeze(1).T.cpu())

        args = (draft_input.flatten(0, 1), conv, conv_weight.squeeze(1), None, "silu")
        metadata.num_prefills = 1
        with self.assertRaisesRegex(NotImplementedError, "mixed prefill"):
            verify(*args, metadata)
        metadata.num_prefills = 0
        metadata.draft_token_num = draft + 1
        with self.assertRaisesRegex(ValueError, "draft length"):
            verify(*args, metadata)
        metadata.draft_token_num = draft
        backend.init_cuda_graph_state(
            max_bs=batch + 1, max_num_tokens=(batch + 1) * draft
        )
        with patch.object(
            self.ascend, "causal_conv1d", wraps=self.ascend.causal_conv1d
        ) as causal:
            verify(*args, metadata)
        self.assertEqual(
            causal.call_args.kwargs["num_accepted_tokens"].data_ptr(),
            backend._verify_accepted_tokens.data_ptr(),
        )
        written_slots = {slot for slot in layout if slot >= 0}
        for row, slot in enumerate(layout):
            if slot >= 0:
                torch.testing.assert_close(
                    conv[slot, -draft:], draft_input[row], atol=0, rtol=0
                )
        # Unaddressed slots (including the last slot that pad_slot_id=-1 would hit)
        # must remain untouched.
        for slot in range(conv.shape[0]):
            if slot not in written_slots:
                torch.testing.assert_close(
                    conv[slot], before_conv[slot], atol=0, rtol=0
                )


if __name__ == "__main__":
    unittest.main()
