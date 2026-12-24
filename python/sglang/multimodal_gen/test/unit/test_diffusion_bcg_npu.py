"""CPU/mock unit tests for Ascend NPU diffusion BreakableNPUGraph support."""

from __future__ import annotations

import contextlib
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_padding,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.cache import conditioning
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    GraphCaptureContext,
    GroupCoordinator,
)
from sglang.multimodal_gen.runtime.layers.attention import layer as attn_layer
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
    AscendFAMetadata,
)
from sglang.multimodal_gen.runtime.layers.rotary_embedding import utils as rope_utils
from sglang.multimodal_gen.runtime.models.dits import qwen_image as qwen_dit
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args.server_args import (
    LTX2_RESIDENT_AUTO_ENABLE_MEM_GB,
    ServerArgs,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as bcg,
)


class _DummyAscendImpl:
    def __init__(self, *, graph_capture: bool = True) -> None:
        self.calls = 0
        self._graph_capture = graph_capture

    def supports_graph_capture(self, attn_metadata=None) -> bool:
        return self._graph_capture

    def preprocess_qkv(self, qkv, _attn_metadata):
        return qkv

    def postprocess_output(self, output, _attn_metadata):
        return output

    def forward(self, q, k, v, attn_metadata=None):
        self.calls += 1
        return torch.full_like(q, float(self.calls))


def _make_attention(
    cls,
    *,
    graph_capture: bool = True,
    skip_sp: bool = False,
    backend: AttentionBackendEnum = AttentionBackendEnum.FA,
):
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    attention.attn_impl = _DummyAscendImpl(graph_capture=graph_capture)
    attention.backend = backend
    attention.is_cross_attention = skip_sp
    attention.skip_sequence_parallel = skip_sp
    attention.sp_attention_mode = "ulysses"
    attention.sp_attention_mode_is_auto = False
    attention.capture_dense_attention = False
    attention.causal = False
    attention.dropout_p = 0.0
    attention.softmax_scale = 1.0
    attention.enable_packed_qkv_input_a2a = False
    return attention


class WanTransformer3DModel(nn.Module):
    pass


class TestAscendFAImplGraphCapture(unittest.TestCase):
    def test_supports_graph_capture_native_vs_mindiesd(self):
        impl = AscendFAImpl(
            num_heads=4,
            head_size=64,
            causal=False,
            softmax_scale=0.125,
        )
        self.assertTrue(impl.supports_graph_capture(None))
        self.assertTrue(impl.supports_graph_capture(AscendFAMetadata(precision="bf16")))

        with patch.object(impl, "_get_sd_executor", return_value=object()):
            self.assertFalse(
                impl.supports_graph_capture(AscendFAMetadata(precision="fp8"))
            )


class TestNPUDenseAttentionCapture(unittest.TestCase):
    def _run_in_bcg(self, attention, *args, sp_size: int = 1, **kwargs):
        graph = bcg.BreakableCUDAGraph()
        capture = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            register_eager_call=graph._break_fns.append,
            retain_for_replay=lambda value: value,
        )
        with (
            patch.object(attn_layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(attn_layer.current_platform, "is_npu", return_value=True),
            patch.object(
                attn_layer,
                "get_sequence_parallel_world_size",
                return_value=sp_size,
            ),
            patch.object(
                attn_layer,
                "get_ulysses_parallel_world_size",
                return_value=sp_size,
            ),
            patch.object(attn_layer, "get_ring_parallel_world_size", return_value=1),
            patch.object(attn_layer, "get_sp_world_size", return_value=sp_size),
            patch.object(attn_layer, "get_sp_parallel_rank", return_value=0),
            patch.object(
                attn_layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(
                attn_layer, "get_request_skip_softmax_params", return_value=None
            ),
            patch.object(
                attn_layer, "_usp_input_all_to_all_qkv", lambda q, k, v: (q, k, v)
            ),
            patch.object(attn_layer, "_usp_output_all_to_all", lambda out, **_: out),
        ):
            with bcg.use_breakable_capture_recorder(capture):
                out = attention(*args, **kwargs)
        return out, len(graph._break_fns)

    def test_dense_native_fa_sp1_captures_in_graph(self):
        q = torch.ones(1, 8, 2, 16)
        for cls in (attn_layer.USPAttention, attn_layer.LocalAttention):
            with self.subTest(cls=cls.__name__):
                attention = _make_attention(cls, graph_capture=True)
                out, num_breaks = self._run_in_bcg(attention, q, q, q, sp_size=1)
                self.assertEqual(num_breaks, 0)
                self.assertTrue(torch.all(out == 1))

    def test_sp2_self_attn_breaks_but_cross_attn_captures(self):
        q = torch.ones(1, 8, 2, 16)
        self_attn = _make_attention(
            attn_layer.USPAttention, graph_capture=True, skip_sp=False
        )
        _, self_breaks = self._run_in_bcg(self_attn, q, q, q, sp_size=2)
        self.assertEqual(self_breaks, 1)

        cross_attn = _make_attention(
            attn_layer.USPAttention, graph_capture=True, skip_sp=True
        )
        out, cross_breaks = self._run_in_bcg(cross_attn, q, q, q, sp_size=2)
        self.assertEqual(cross_breaks, 0)
        self.assertTrue(torch.all(out == 1))

    def test_masked_varlen_vsa_and_external_fa_keep_break(self):
        q = torch.ones(1, 8, 2, 16)
        mask = torch.ones(1, 8, dtype=torch.bool)

        cases = [
            (
                "attn_mask_kwarg",
                _make_attention(attn_layer.USPAttention),
                {"attn_mask": mask},
            ),
            (
                "attn_mask_meta",
                _make_attention(attn_layer.USPAttention),
                {"attn_mask_meta": {}},
            ),
            ("seq_lens", _make_attention(attn_layer.USPAttention), {"seq_lens": [8]}),
            (
                "replicated_prefix",
                _make_attention(attn_layer.USPAttention),
                {"num_replicated_prefix": 2},
            ),
            (
                "external_fa",
                _make_attention(attn_layer.USPAttention, graph_capture=False),
                {},
            ),
            ("vsa", _make_attention(attn_layer.UlyssesAttention_VSA), {}),
        ]
        for name, attention, kwargs in cases:
            with self.subTest(name):
                _, num_breaks = self._run_in_bcg(
                    attention, q, q, q, sp_size=1, **kwargs
                )
                self.assertEqual(num_breaks, 1)

        # Positional attn_mask on LocalAttention must also break.
        local = _make_attention(attn_layer.LocalAttention)
        _, local_breaks = self._run_in_bcg(local, q, q, q, mask, sp_size=1)
        self.assertEqual(local_breaks, 1)

    def test_sdpa_keeps_break_on_npu_and_uninitialized_sp_is_safe(self):
        q = torch.ones(1, 8, 2, 16)
        sdpa_sp1 = _make_attention(
            attn_layer.USPAttention,
            graph_capture=True,
            backend=AttentionBackendEnum.TORCH_SDPA,
        )
        _, num_breaks = self._run_in_bcg(sdpa_sp1, q, q, q, sp_size=1)
        self.assertEqual(num_breaks, 1)

        # Standalone tests without _SP initialized (e.g. test_attention_bcg_outputs)
        # must not fail when attn_impl has no supports_graph_capture on NPU.
        mock_attn = _make_attention(attn_layer.LocalAttention)
        mock_attn.attn_impl = SimpleNamespace(
            forward=lambda q, k, v, attn_metadata=None: q + 1
        )
        graph = bcg.BreakableCUDAGraph()
        capture = SimpleNamespace(
            end_current_segment=lambda: None,
            begin_next_segment=lambda: None,
            register_eager_call=graph._break_fns.append,
            retain_for_replay=lambda value: value,
        )
        with (
            patch.object(attn_layer, "is_in_breakable_cuda_graph", return_value=True),
            patch.object(attn_layer.current_platform, "is_npu", return_value=True),
            patch.object(
                attn_layer,
                "get_sequence_parallel_world_size",
                side_effect=AssertionError(
                    "sequence parallel group is not initialized"
                ),
            ),
            patch.object(
                attn_layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            bcg.use_breakable_capture_recorder(capture),
        ):
            mock_attn(q, q, q)
        self.assertEqual(len(graph._break_fns), 1)


class TestNPUBCGGatingAndDistributed(unittest.TestCase):
    def _make_server_args(self, **overrides) -> ServerArgs:
        args = object.__new__(ServerArgs)
        defaults = dict(
            performance_mode="auto",
            warmup_mode="server",
            disagg_role=ServerArgs.__dataclass_fields__["disagg_role"].default,
            comfyui_mode=False,
            model_id="Lightricks/LTX-2",
            model_path="Lightricks/LTX-2",
            pipeline_class_name="LTX2TwoStagePipeline",
            pipeline_config=SimpleNamespace(
                get_model_deployment_config=lambda: SimpleNamespace(
                    bcg_default_pipeline_class_names=("LTX2TwoStagePipeline",)
                )
            ),
            enable_torch_compile=False,
            batching_max_size=1,
            lora_path=None,
            ltx2_two_stage_device_mode="resident",
            dit_layerwise_offload=False,
            use_fsdp_inference=False,
        )
        defaults.update(overrides)
        for key, value in defaults.items():
            setattr(args, key, value)
        args._is_ltx23_two_stage_pipeline = lambda: False
        args.residency_mode = lambda _name: "resident"
        return args

    def test_breakable_cuda_graph_default_remains_opt_in_on_npu(self):
        args = self._make_server_args()
        with (
            patch.object(current_platform, "is_cuda", return_value=False),
            patch.object(current_platform, "is_npu", return_value=True),
            patch.object(
                current_platform, "device_shares_host_memory", return_value=False
            ),
            patch.object(
                current_platform,
                "get_device_total_memory",
                return_value=(LTX2_RESIDENT_AUTO_ENABLE_MEM_GB + 1) * 1024**3,
            ),
        ):
            self.assertFalse(args._breakable_cuda_graph_default())

            args.enable_breakable_cuda_graph = None
            args._adjust_breakable_cuda_graph_support()
            self.assertFalse(args.enable_breakable_cuda_graph)

            args.enable_breakable_cuda_graph = True
            args.warmup_resolutions = [(1024, 1024)]
            args._adjust_breakable_cuda_graph_support()
            self.assertTrue(args.enable_breakable_cuda_graph)

    def test_group_coordinator_graph_capture_uses_npu_stream(self):
        events: list[str] = []
        created_stream = MagicMock()
        curr_stream = MagicMock()

        @contextlib.contextmanager
        def _npu_stream_ctx(stream):
            events.append(f"enter:npu_stream:{stream is created_stream}")
            try:
                yield
            finally:
                events.append("exit:npu_stream")

        @contextlib.contextmanager
        def _ca_capture():
            events.append("enter:ca")
            try:
                yield
            finally:
                events.append("exit:ca")

        fake_npu = SimpleNamespace(
            Stream=MagicMock(return_value=created_stream),
            current_stream=MagicMock(return_value=curr_stream),
            stream=_npu_stream_ctx,
        )
        group = SimpleNamespace(
            srt_custom_allreduce=SimpleNamespace(capture=_ca_capture)
        )

        with (
            patch.object(current_platform, "is_cuda_alike", return_value=False),
            patch.object(current_platform, "is_npu", return_value=True),
            patch.object(torch, "npu", fake_npu, create=True),
        ):
            with GroupCoordinator.graph_capture(group) as ctx:
                events.append("body")

        self.assertIsInstance(ctx, GraphCaptureContext)
        self.assertIs(ctx.stream, created_stream)
        created_stream.wait_stream.assert_called_once_with(curr_stream)
        self.assertEqual(
            events,
            ["enter:npu_stream:True", "enter:ca", "body", "exit:ca", "exit:npu_stream"],
        )


class TestRunnerDeadMempoolGuard(unittest.TestCase):
    def _make_bare_runner(self) -> BaseBreakableCudaGraphRunner:
        runner = object.__new__(BaseBreakableCudaGraphRunner)
        runner.transformer = lambda **kwargs: torch.zeros(1)
        runner.device = torch.device("cpu")
        runner.device_module = MagicMock()
        runner._pool = (0, 7)
        runner._capture_stream = MagicMock()
        runner.entries = {}
        runner._blocked = set()
        runner._disabled_reason = None
        runner.max_entries = 1
        runner.max_segments = 16
        return runner

    def test_capture_failure_resets_pool_only_when_entries_empty(self):
        runner = self._make_bare_runner()
        with patch.object(runner, "_capture", side_effect=RuntimeError("boom")):
            self.assertFalse(runner.capture(x=torch.zeros(2)))
        self.assertIsNone(runner._pool)

        runner._pool = (0, 8)
        runner.entries[("existing",)] = MagicMock()
        with patch.object(runner, "_capture", side_effect=RuntimeError("boom2")):
            self.assertFalse(runner.capture(x=torch.zeros(3)))
        self.assertEqual(runner._pool, (0, 8))

    def test_evict_resets_pool_when_entries_empty(self):
        runner = self._make_bare_runner()
        runner._evict_entries_if_needed()
        self.assertIsNone(runner._pool)


class TestWanPromptPadderAndCaptureChecks(unittest.TestCase):
    def test_wan_fixed_512_prompt_stays_unchanged_without_warnings(self):
        model = WanTransformer3DModel()
        ehs = torch.randn(1, 512, 16)
        mask = torch.ones(1, 512, dtype=torch.bool)
        kwargs = {
            "encoder_hidden_states": ehs,
            "encoder_hidden_states_mask": mask,
        }
        padder = bcg_padding.select_prompt_padder(model, kwargs)
        self.assertIsNotNone(padder)

        with self.assertNoLogs(bcg_padding.logger, level=logging.WARNING):
            for bucket in (64, 512, 1024):
                out = padder(kwargs, model, (bucket,))
                self.assertIs(out, kwargs)
                self.assertEqual(out["encoder_hidden_states"].shape[1], 512)

    def test_wan_non_512_falls_back_to_generic_padder(self):
        model = WanTransformer3DModel()
        kwargs = {
            "encoder_hidden_states": torch.randn(1, 77, 16),
            "encoder_hidden_states_mask": torch.ones(1, 77, dtype=torch.bool),
        }
        self.assertIsNone(bcg_padding.select_prompt_padder(model, kwargs))
        padded = bcg_padding.pad_masked_prompt_kwargs(kwargs, (128, 256))
        self.assertEqual(padded["encoder_hidden_states"].shape[1], 128)

    def test_rope_positions_respects_npu_capture(self):
        rope_utils._shared_rope_positions.cache_clear()
        with patch.object(
            rope_utils, "is_device_stream_capturing", return_value=True
        ) as cap_mock:
            pos1 = rope_utils.rope_positions(0, 4, 1, torch.device("cpu"))
            pos2 = rope_utils.rope_positions(0, 4, 1, torch.device("cpu"))
        cap_mock.assert_called()
        self.assertIsNot(pos1, pos2)

    def test_conditioning_cache_and_qwen_mod_cache_return_none_on_npu_capture(self):
        dummy_cache = SimpleNamespace(_group_entries=SimpleNamespace(get=lambda: None))
        token = conditioning._active_cache.set(dummy_cache)
        try:
            with (
                patch.object(
                    conditioning.current_platform, "is_npu", return_value=True
                ),
                patch.object(
                    conditioning.current_platform,
                    "get_local_torch_device",
                    return_value=torch.device("cpu"),
                ),
                patch.object(
                    conditioning, "is_device_stream_capturing", return_value=True
                ),
            ):
                self.assertIsNone(conditioning._inference_cache(nn.Linear(2, 2).eval()))
        finally:
            conditioning._active_cache.reset(token)

        timestep = torch.tensor([1])
        hidden = torch.zeros(1, 4)
        with patch.object(qwen_dit, "is_device_stream_capturing", return_value=True):
            self.assertIsNone(
                qwen_dit._qwen_modulation_cache_key(timestep, None, hidden)
            )


class _FakeMaskedAscendImpl:
    def __init__(self, softmax_scale: float) -> None:
        self.softmax_scale = softmax_scale
        self.dense_calls: list[tuple[int, object]] = []
        self.varlen_calls: list[tuple[tuple[int, ...], list[int], object]] = []

    def forward(self, q, k, v, attn_metadata=None):
        self.dense_calls.append((q.shape[1], attn_metadata))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
            scale=self.softmax_scale,
        )
        return out.transpose(1, 2)

    def forward_varlen(
        self,
        q,
        k,
        v,
        *,
        cu_seqlens,
        max_seqlen,
        attn_metadata=None,
    ):
        del max_seqlen
        bounds = cu_seqlens.tolist()
        self.varlen_calls.append((tuple(q.shape), bounds, attn_metadata))
        out = torch.empty_like(q)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            seg = F.scaled_dot_product_attention(
                q[start:stop].unsqueeze(0).transpose(1, 2),
                k[start:stop].unsqueeze(0).transpose(1, 2),
                v[start:stop].unsqueeze(0).transpose(1, 2),
                dropout_p=0.0,
                is_causal=False,
                scale=self.softmax_scale,
            )
            out[start:stop].copy_(seg.transpose(1, 2)[0])
        return out


class TestNpuMaskedVarlenAttention(unittest.TestCase):
    def _make_usp_attention(
        self,
        *,
        backend: AttentionBackendEnum = AttentionBackendEnum.FA,
        causal: bool = False,
        head_dim: int = 8,
    ):
        attention = _make_attention(attn_layer.USPAttention, backend=backend)
        attention.causal = causal
        attention.softmax_scale = head_dim**-0.5
        attention.allow_cudnn_sdp = False
        attention.attn_impl = _FakeMaskedAscendImpl(attention.softmax_scale)
        return attention

    def test_npu_masked_fa_bs1_segmented_prefix_matches_sdpa(self):
        torch.manual_seed(0)
        bs, seq_prefix, seq_img, heads, head_dim = 1, 6, 4, 2, 8
        attention = self._make_usp_attention(head_dim=head_dim)
        q_prefix = torch.randn(bs, seq_prefix, heads, head_dim, dtype=torch.bfloat16)
        k_prefix = torch.randn_like(q_prefix)
        v_prefix = torch.randn_like(q_prefix)
        q_img = torch.randn(bs, seq_img, heads, head_dim, dtype=torch.bfloat16)
        k_img = torch.randn_like(q_img)
        v_img = torch.randn_like(q_img)
        attn_mask = torch.tensor(
            [[True, True, True, False, False, False, True, True, True, True]],
            dtype=torch.bool,
        )
        meta = attn_layer.build_varlen_mask_meta(attn_mask)

        with (
            patch.object(attn_layer, "_is_npu_tensor", return_value=True),
            patch.object(
                attn_layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata="npu-meta"),
            ),
            patch.object(attn_layer, "get_ring_parallel_world_size", return_value=1),
            patch.object(
                attn_layer, "get_sequence_parallel_world_size", return_value=1
            ),
        ):
            out = attention(
                q_img,
                k_img,
                v_img,
                attn_mask=attn_mask,
                attn_mask_meta=meta,
                q_prefix=q_prefix,
                k_prefix=k_prefix,
                v_prefix=v_prefix,
            )

        self.assertEqual(attention.attn_impl.dense_calls, [(7, "npu-meta")])
        self.assertEqual(attention.attn_impl.varlen_calls, [])

        q_full = torch.cat([q_prefix, q_img], dim=1)
        k_full = torch.cat([k_prefix, k_img], dim=1)
        v_full = torch.cat([v_prefix, v_img], dim=1)
        ref = F.scaled_dot_product_attention(
            q_full.transpose(1, 2),
            k_full.transpose(1, 2),
            v_full.transpose(1, 2),
            attn_mask=attn_mask[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
            scale=attention.softmax_scale,
        ).transpose(1, 2)
        self.assertTrue(
            torch.allclose(out[attn_mask], ref[attn_mask], atol=1e-2, rtol=1e-2)
        )
        self.assertTrue(torch.all(out[~attn_mask] == 0))

    def test_npu_masked_fa_bs2_calls_forward_varlen_and_matches_sdpa(self):
        torch.manual_seed(1)
        bs, seq, heads, head_dim = 2, 5, 2, 8
        attention = self._make_usp_attention(head_dim=head_dim)
        q = torch.randn(bs, seq, heads, head_dim, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        attn_mask = torch.tensor(
            [
                [True, True, True, False, False],
                [True, True, False, False, False],
            ],
            dtype=torch.bool,
        )
        meta = attn_layer.build_varlen_mask_meta(attn_mask)

        with (
            patch.object(attn_layer, "_is_npu_tensor", return_value=True),
            patch.object(
                attn_layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata="npu-varlen"),
            ),
            patch.object(attn_layer, "get_ring_parallel_world_size", return_value=1),
            patch.object(
                attn_layer, "get_sequence_parallel_world_size", return_value=1
            ),
        ):
            out = attention(q, k, v, attn_mask=attn_mask, attn_mask_meta=meta)

        self.assertEqual(attention.attn_impl.dense_calls, [])
        self.assertEqual(
            attention.attn_impl.varlen_calls,
            [((5, heads, head_dim), [0, 3, 5], "npu-varlen")],
        )

        ref = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attn_mask[:, None, None, :],
            dropout_p=0.0,
            is_causal=False,
            scale=attention.softmax_scale,
        ).transpose(1, 2)
        self.assertTrue(
            torch.allclose(out[attn_mask], ref[attn_mask], atol=1e-2, rtol=1e-2)
        )
        self.assertTrue(torch.all(out[~attn_mask] == 0))

    def test_npu_masked_fa_bs2_missing_max_seqlen_falls_back_to_sdpa(self):
        attention = self._make_usp_attention(head_dim=8)
        q = torch.randn(2, 3, 2, 8, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        mask = torch.tensor([[True, True, False], [True, False, False]])
        meta = attn_layer.build_varlen_mask_meta(mask)
        del meta["max_seqlen"]

        with (
            patch.object(attn_layer, "_is_npu_tensor", return_value=True),
            patch.object(
                attn_layer,
                "get_forward_context",
                return_value=SimpleNamespace(attn_metadata=None),
            ),
            patch.object(attn_layer, "get_ring_parallel_world_size", return_value=1),
            patch.object(
                attn_layer, "get_sequence_parallel_world_size", return_value=1
            ),
            patch.object(
                F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
            ) as sdpa,
        ):
            out = attention(q, k, v, attn_mask=mask, attn_mask_meta=meta)
            local = attention._masked_local_attention(
                q, k, v, mask, attn_mask_meta=meta, attn_metadata=None
            )

        self.assertEqual(sdpa.call_count, 2)
        self.assertEqual(attention.attn_impl.dense_calls, [])
        self.assertEqual(attention.attn_impl.varlen_calls, [])
        torch.testing.assert_close(out, local)

    def test_npu_masked_local_attention_routes_to_ascend_fa(self):
        torch.manual_seed(2)
        bs, seq, heads, head_dim = 1, 6, 2, 8
        q = torch.randn(bs, seq, heads, head_dim, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        attn_mask = torch.tensor(
            [[True, True, True, True, False, False]], dtype=torch.bool
        )
        meta = attn_layer.build_varlen_mask_meta(attn_mask)

        fa_attn = self._make_usp_attention(
            backend=AttentionBackendEnum.FA, head_dim=head_dim
        )
        with patch.object(attn_layer, "_is_npu_tensor", return_value=True):
            out = fa_attn._masked_local_attention(
                q, k, v, attn_mask, attn_mask_meta=meta, attn_metadata="local-meta"
            )
        self.assertEqual(fa_attn.attn_impl.dense_calls, [(4, "local-meta")])
        self.assertTrue(torch.all(out[~attn_mask] == 0))

        sdpa_attn = self._make_usp_attention(
            backend=AttentionBackendEnum.TORCH_SDPA, head_dim=head_dim
        )
        with patch.object(attn_layer, "_is_npu_tensor", return_value=True):
            sdpa_attn._masked_local_attention(
                q, k, v, attn_mask, attn_mask_meta=meta, attn_metadata="local-meta"
            )
        self.assertEqual(sdpa_attn.attn_impl.dense_calls, [])

        causal_attn = self._make_usp_attention(
            backend=AttentionBackendEnum.FA, causal=True, head_dim=head_dim
        )
        with patch.object(attn_layer, "_is_npu_tensor", return_value=True):
            causal_attn._masked_local_attention(
                q, k, v, attn_mask, attn_mask_meta=meta, attn_metadata="local-meta"
            )
        self.assertEqual(causal_attn.attn_impl.dense_calls, [])


if __name__ == "__main__":
    unittest.main()
