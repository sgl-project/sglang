# SPDX-License-Identifier: Apache-2.0
"""GPU parity tests for FlashInfer POD-Attention in ForwardMode.MIXED."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.arg_groups.attention_hook import FLASHINFER_POD_SUPPORTED_SMS
from sglang.srt.layers.attention.flashinfer_backend import (
    BatchPODWithPagedKVCacheWrapper,
    FlashInferAttnBackend,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import get_device_sm, is_flashinfer_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DENSE_ATOL,
    DENSE_RTOL,
    DenseAttentionCase,
    ProjectedDenseAttention,
    ReferenceDenseAttention,
    _copy_dense_weights,
    _dense_attention_reference,
    _populate_prefix_kv,
    build_dense_attention_fixture,
    expected_dense_fixture_output,
    make_loc_fn,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(
    not torch.cuda.is_available()
    or not is_flashinfer_available()
    or BatchPODWithPagedKVCacheWrapper is None,
    "CUDA + flashinfer with BatchPODWithPagedKVCacheWrapper are required",
)
@unittest.skipUnless(
    torch.cuda.is_available() and get_device_sm() in FLASHINFER_POD_SUPPORTED_SMS,
    f"FlashInfer POD-Attention requires SM in {sorted(FLASHINFER_POD_SUPPORTED_SMS)}",
)
class TestFlashInferPodAttentionCorrectness(CustomTestCase):
    # (name, num_heads, num_kv_heads, head_dim, page_size, dtype,
    #  prefill_prefixes, prefill_extends, decode_prefixes, loc_layout)
    MIXED_SPECS = (
        (
            "mha_bf16_p1",
            8,
            8,
            128,
            1,
            torch.bfloat16,
            (0, 12),
            (16, 8),
            (20, 9, 15),
            "shuffled_pages",
        ),
        (
            "gqa_bf16_p16",
            8,
            2,
            128,
            16,
            torch.bfloat16,
            (0, 16, 15),
            (17, 6, 9),
            (14, 16, 31, 7),
            "shuffled_pages",
        ),
        (
            "gqa_fp16_1tok",
            8,
            2,
            64,
            16,
            torch.float16,
            (19, 0),
            (1, 1),
            (16, 11, 27),
            "interleaved_pages",
        ),
    )

    def _build_fixture(
        self,
        spec,
        *,
        num_layers: int = 1,
        swa: int | None = None,
        mode: ForwardMode = ForwardMode.MIXED,
        mixed_prefill_reqs: int | None = None,
        disable_cg: bool = True,
    ):
        name, nh, nkv, hd, ps, dtype, p_pref, p_ext, d_pref, layout = spec
        prefix_lens = p_pref + d_pref
        extend_lens = p_ext + (1,) * len(d_pref)
        max_ctx = max(
            64,
            ((max(p + e for p, e in zip(prefix_lens, extend_lens)) + 15) // 16) * 16
            + 16,
        )
        hidden = max(256, nh * hd)
        case = DenseAttentionCase(
            name=name,
            backend="flashinfer",
            forward_mode=mode,
            num_heads=nh,
            num_kv_heads=nkv,
            page_size=ps,
            prefix_lens=prefix_lens,
            extend_lens=extend_lens if not mode.is_decode() else (),
            sliding_window_size=swa,
        )
        fixture = build_dense_attention_fixture(
            self,
            case,
            head_dim=hd,
            hidden_size=hidden,
            max_context_len=max_ctx,
            dtype=dtype,
            disable_cuda_graph=disable_cg,
            loc_layout=layout,
        )
        self.addCleanup(fixture.runner._server_args_override.restore)
        if num_layers > 1:
            r = fixture.runner
            r.token_to_kv_pool = MHATokenToKVPool(
                size=2 * ps + case.batch_size * max_ctx,
                page_size=ps,
                dtype=dtype,
                head_num=nkv,
                head_dim=hd,
                layer_num=num_layers,
                device="cuda",
                enable_memory_saver=False,
                enable_alt_stream=False,
            )
            r.token_to_kv_pool_allocator.get_kvcache = lambda: r.token_to_kv_pool
            r.init_runner_ids()
            r.runner_ids.bind_own_plan(fixture.forward_batch)

        pod_ov = get_context().override_server_args(
            attention_backend="flashinfer",
            chunked_prefill_size=2048,
            cuda_graph_config=fixture.runner.server_args.cuda_graph_config,
            enable_mixed_chunk=True,
            enable_flashinfer_pod_attention=True,
        )
        fixture.runner.server_args = pod_ov.install()
        self.addCleanup(pod_ov.restore)
        fixture.backend = FlashInferAttnBackend(fixture.runner)
        self.assertTrue(fixture.backend.enable_pod_attention)
        if mode.is_mixed():
            fixture.forward_batch.mixed_prefill_reqs = (
                len(p_ext) if mixed_prefill_reqs is None else mixed_prefill_reqs
            )
        loc_fn = make_loc_fn(
            layout,
            batch_size=case.batch_size,
            seq_lens=case.seq_lens,
            prefix_lens=case.prefix_lens,
            page_size=ps,
            max_context_len=max_ctx,
            seed=2026 + len(name) + nkv,
        )
        return fixture, max_ctx, hidden, loc_fn

    def _populate_layers(self, spec, fixture, max_ctx, hidden, loc_fn, layer_specs):
        _, nh, nkv, hd, _, dtype, *_ = spec
        kw = dict(
            hidden_size=hidden,
            num_heads=nh,
            num_kv_heads=nkv,
            head_dim=hd,
            dtype=dtype,
            device="cuda",
        )
        pairs = []
        for layer_id, (swa, cap, sc) in enumerate(layer_specs):
            actual = ProjectedDenseAttention(
                **kw, sliding_window_size=swa if swa >= 0 else None
            )
            actual.attn.layer_id = layer_id
            actual.attn.logit_cap = cap
            ref = ReferenceDenseAttention(**kw)
            _copy_dense_weights(actual, ref)
            if sc is not None:
                actual.attn.scaling = ref.scaling = sc
            _populate_prefix_kv(
                actual,
                fixture.case,
                fixture.runner,
                fixture.prefix_hidden,
                max_context_len=max_ctx,
                loc_fn=loc_fn,
            )
            pairs.append((actual, ref))
        return pairs

    @torch.no_grad()
    def test_pod_mixed_multilayer_parity(self):
        for spec in self.MIXED_SPECS:
            with self.subTest(case=spec[0]):
                fixture, max_ctx, hidden, loc_fn = self._build_fixture(
                    spec, num_layers=2
                )
                pairs = self._populate_layers(
                    spec, fixture, max_ctx, hidden, loc_fn, [(-1, 0.0, None)] * 2
                )
                with (
                    torch.no_grad(),
                    forward_context(ForwardContext(attn_backend=fixture.backend)),
                ):
                    fixture.backend.init_forward_metadata(fixture.forward_batch)
                    self.assertIsNotNone(fixture.backend.forward_metadata_pod_attention)
                    outs = [
                        a(fixture.input_hidden, fixture.forward_batch) for a, _ in pairs
                    ]
                    self.assertIsNone(fixture.backend.forward_metadata)
                for out, (_, ref) in zip(outs, pairs):
                    exp = _dense_attention_reference(
                        ref, fixture.case, fixture.prefix_hidden, fixture.input_hidden
                    )
                    torch.testing.assert_close(
                        out, exp, atol=DENSE_ATOL, rtol=DENSE_RTOL
                    )

    @torch.no_grad()
    def test_pod_per_layer_fallbacks_swa_logit_cap_and_sm_scale(self):
        spec = self.MIXED_SPECS[1]
        fixture, max_ctx, hidden, loc_fn = self._build_fixture(
            spec, num_layers=5, swa=8
        )
        layer_specs = [
            (-1, 0.0, None),
            (8, 0.0, None),
            (-1, 30.0, None),
            (-1, 0.0, (spec[3] ** -0.5) * 0.5),
            (-1, 0.0, None),
        ]
        pairs = self._populate_layers(
            spec, fixture, max_ctx, hidden, loc_fn, layer_specs
        )
        with (
            torch.no_grad(),
            forward_context(ForwardContext(attn_backend=fixture.backend)),
        ):
            fixture.backend.init_forward_metadata(fixture.forward_batch)
            out0 = pairs[0][0](fixture.input_hidden, fixture.forward_batch)
            self.assertIsNone(fixture.backend.forward_metadata)
            rest = [
                a(fixture.input_hidden, fixture.forward_batch) for a, _ in pairs[1:]
            ]
            self.assertIsNotNone(fixture.backend.forward_metadata)
            for (swa, cap, _), out, (actual, ref) in zip(
                layer_specs, [out0, *rest], pairs
            ):
                if cap > 0:
                    q, k, v = actual.project_qkv(fixture.input_hidden)
                    exp = actual.o_proj(
                        fixture.backend.forward_extend(
                            q,
                            k,
                            v,
                            actual.attn,
                            fixture.forward_batch,
                            save_kv_cache=False,
                        )
                    )
                else:
                    ref_case = DenseAttentionCase(
                        **{
                            **fixture.case.__dict__,
                            "sliding_window_size": swa if swa >= 0 else None,
                        }
                    )
                    exp = _dense_attention_reference(
                        ref, ref_case, fixture.prefix_hidden, fixture.input_hidden
                    )
                torch.testing.assert_close(out, exp, atol=DENSE_ATOL, rtol=DENSE_RTOL)

    @torch.no_grad()
    def test_pod_per_batch_fallbacks_pure_prefill_and_decode_cuda_graph(self):
        p_spec = (
            "pure_prefill",
            8,
            2,
            128,
            16,
            torch.bfloat16,
            (0, 8),
            (12, 6),
            (),
            "shuffled_pages",
        )
        fixture, _, _, _ = self._build_fixture(p_spec, mixed_prefill_reqs=2)
        with (
            torch.no_grad(),
            forward_context(ForwardContext(attn_backend=fixture.backend)),
        ):
            fixture.backend.init_forward_metadata(fixture.forward_batch)
            self.assertIsNone(fixture.backend.forward_metadata_pod_attention)
            out = fixture.actual_module(fixture.input_hidden, fixture.forward_batch)
        torch.testing.assert_close(
            out,
            expected_dense_fixture_output(fixture),
            atol=DENSE_ATOL,
            rtol=DENSE_RTOL,
        )

        d_spec = (
            "decode_cg",
            8,
            2,
            64,
            16,
            torch.bfloat16,
            (),
            (),
            (14, 15, 16),
            "shuffled_pages",
        )
        dec, max_ctx, _, loc_fn = self._build_fixture(
            d_spec, mode=ForwardMode.DECODE, disable_cg=False
        )
        bs = dec.forward_batch.batch_size
        dec.backend.init_cuda_graph_state(max_bs=bs, max_num_tokens=bs)
        static_in = dec.input_hidden.clone()
        with torch.no_grad(), forward_context(ForwardContext(attn_backend=dec.backend)):
            dec.backend.init_forward_metadata_out_graph(
                dec.forward_batch, in_capture=True
            )
            self.assertIsNone(dec.backend.forward_metadata_pod_attention)
            for _ in range(2):
                dec.actual_module(static_in, dec.forward_batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = dec.actual_module(static_in, dec.forward_batch)
            _populate_prefix_kv(
                dec.actual_module,
                dec.case,
                dec.runner,
                dec.prefix_hidden,
                max_context_len=max_ctx,
                loc_fn=loc_fn,
            )
            dec.backend.init_forward_metadata_out_graph(
                dec.forward_batch, in_capture=False
            )
            self.assertIsNone(dec.backend.forward_metadata_pod_attention)
            static_in.copy_(dec.input_hidden)
            graph.replay()
            torch.cuda.synchronize()
        torch.testing.assert_close(
            graph_out,
            expected_dense_fixture_output(dec),
            atol=DENSE_ATOL,
            rtol=DENSE_RTOL,
        )


if __name__ == "__main__":
    unittest.main()
