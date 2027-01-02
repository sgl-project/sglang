"""DSA sparse kernels must accept GLM's zero-RoPE geometry."""

import inspect
import itertools
import math
import sys
import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
    _infer_dsa_dims,
    dequantize_k_cache,
    dequantize_k_cache_paged_dsa,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.utils import is_gfx95_supported, is_hip, is_sm90_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, empty_gpu_cache

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd-mi35x")


_GLM53_GFX950_ONLY = unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "the GLM-5.3 TileLang geometry is validated on gfx950",
)


class TestPackedRowInference(CustomTestCase):
    def test_packed_width_maps_to_one_layout(self):
        """A 64-wide RoPE tail adds 128 bytes and a NoPE tile adds 132, so no width is ambiguous."""
        for packed_width, layout in {
            264: (256, 0),
            392: (256, 64),
            528: (512, 0),
            656: (512, 64),
        }.items():
            self.assertEqual(_infer_dsa_dims(packed_width), layout)
        with self.assertRaises(ValueError):
            _infer_dsa_dims(265)

    def test_glm53_dispatch_gate_covers_sparse_attention_envelope(self):
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            can_use_glm53_triton_sparse_attention,
        )

        base = dict(
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            q_nope_dim=512,
            q_rope_dim=0,
            kv_dim=512,
            d_v=512,
            topk_width=2051,
            dsa_index_topk=2048,
            dsa_index_kpool=4,
            is_gfx95=True,
        )
        for tokens, heads in ((1, 8), (1, 16), (65536, 16), (131072, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                self.assertTrue(
                    can_use_glm53_triton_sparse_attention(
                        **base, num_tokens=tokens, num_heads=heads
                    )
                )
        self.assertTrue(
            can_use_glm53_triton_sparse_attention(**base, num_tokens=None, num_heads=16)
        )
        self.assertTrue(
            can_use_glm53_triton_sparse_attention(
                **base | dict(kv_dtype=torch.float8_e4m3fn),
                num_tokens=None,
                num_heads=16,
            )
        )

        for override in (
            dict(num_tokens=65537, num_heads=16),
            dict(num_tokens=131073, num_heads=8),
            dict(num_tokens=8192, num_heads=16, topk_width=2048),
            dict(num_tokens=8192, num_heads=16, q_dtype=torch.float32),
            dict(num_tokens=8192, num_heads=16, q_rope_dim=64),
            dict(num_tokens=8192, num_heads=16, q_dtype=torch.float8_e4m3fn),
            dict(
                num_tokens=8192,
                num_heads=16,
                q_dtype=torch.float8_e4m3fn,
                kv_dtype=torch.float8_e4m3fn,
            ),
            dict(num_tokens=8192, num_heads=16, kv_dtype=torch.float8_e4m3fnuz),
            dict(num_tokens=8192, num_heads=16, kv_dtype=torch.float32),
            dict(num_tokens=8192, num_heads=16, is_gfx95=False),
            dict(num_tokens=8192, num_heads=32),
            dict(
                num_tokens=8192,
                num_heads=16,
                topk_width=2112,
                dsa_index_kpool=65,
            ),
        ):
            args = base | override
            self.assertFalse(can_use_glm53_triton_sparse_attention(**args))

    def test_glm53_triton_kpool_init_gate(self):
        from sglang.kernels.ops.attention.dsa import triton_sparse_mla
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        def backend(**overrides):
            fields = dict(
                dsa_index_kpool=4,
                dsa_index_topk=2048,
                dsa_prefill_impl="triton",
                dsa_decode_impl="triton",
                kv_cache_dtype=torch.bfloat16,
                num_q_heads=16,
                kv_lora_rank=512,
                qk_rope_head_dim=0,
                kv_cache_dim=512,
            )
            return SimpleNamespace(**(fields | overrides))

        resolve = DeepseekSparseAttnBackend._resolve_triton_kpool_tail_supported
        fp8 = torch.float8_e4m3fn
        with patch.object(triton_sparse_mla, "_IS_GFX95", True):
            self.assertTrue(resolve(backend(), torch.bfloat16))
            self.assertTrue(resolve(backend(num_q_heads=8), torch.bfloat16))
            self.assertTrue(resolve(backend(kv_cache_dtype=fp8), torch.bfloat16))
            self.assertFalse(
                resolve(
                    backend(
                        dsa_prefill_impl="tilelang",
                        dsa_decode_impl="tilelang",
                        kv_cache_dtype=fp8,
                    ),
                    torch.bfloat16,
                )
            )
            self.assertFalse(
                resolve(backend(dsa_index_kpool=1, kv_cache_dtype=fp8), torch.bfloat16)
            )
            for name, overrides in (
                ("fp8_e4m3fnuz_kv", dict(kv_cache_dtype=torch.float8_e4m3fnuz)),
                ("32_heads", dict(num_q_heads=32)),
            ):
                with self.subTest(name), self.assertRaises(ValueError):
                    resolve(backend(**overrides), torch.bfloat16)
        with patch.object(triton_sparse_mla, "_IS_GFX95", False):
            with self.assertRaises(ValueError):
                resolve(backend(), torch.bfloat16)

    def test_glm53_fp8_prefill_tuning_covers_measured_rows(self):
        from sglang.kernels.ops.attention.dsa import triton_sparse_mla

        rows_tuned = triton_sparse_mla._glm53_fp8_rows_tuned
        for heads, rows in (
            (16, 65),
            (16, 128),
            (16, 512),
            (8, 65),
            (8, 128),
            (8, 32768),
            (8, 131072),
        ):
            with self.subTest(heads=heads, rows=rows):
                self.assertTrue(rows_tuned(heads, rows))
        for heads, rows in ((16, 64), (16, 513), (8, 64), (8, 131073), (4, 256)):
            with self.subTest(heads=heads, rows=rows):
                self.assertFalse(rows_tuned(heads, rows))

        gate = triton_sparse_mla._is_gfx950_sparse_mla_fp8
        with patch.object(triton_sparse_mla, "is_gfx95_supported", return_value=True):
            self.assertTrue(gate(torch.float8_e4m3fn, 16, 512, 64, 576))
            self.assertFalse(gate(torch.float8_e4m3fn, 16, 512, 0, 512))

    def test_glm53_2051_prune_selects_the_measured_config(self):
        from sglang.kernels.ops.attention.dsa import triton_sparse_mla

        for use_fp8_dot, kv_dtype in (
            (False, torch.bfloat16),
            (True, torch.float8_e4m3fn),
        ):
            named_args = {
                "topk": 2048 + 4 - 1,
                "q_nope_ptr": torch.empty(
                    1, 16, 512, device="meta", dtype=torch.bfloat16
                ),
                "kv_ptr": torch.empty(1, 1, 512, device="meta", dtype=kv_dtype),
            }
            with self.subTest(use_fp8_dot=use_fp8_dot):
                with patch.object(triton_sparse_mla, "_IS_GFX95", True):
                    configs = triton_sparse_mla._prune_configs(
                        triton_sparse_mla._SPLIT_DIM_CONFIGS,
                        named_args,
                        USE_FP8_DOT=use_fp8_dot,
                        H=16,
                        D_V=512,
                        D_TAIL=0,
                    )
                self.assertEqual(len(configs), 1)
                self.assertEqual(configs[0].kwargs["BLOCK_N"], 32)
                self.assertEqual(configs[0].num_warps, 2)
                self.assertEqual(configs[0].num_stages, 3)

    def test_query_strides_are_runtime_arguments(self):
        import triton.language as tl

        from sglang.kernels.ops.attention.dsa import triton_sparse_mla

        for kernel in (
            triton_sparse_mla._sparse_mla_fwd_split_dim_kernel,
            triton_sparse_mla._sparse_mla_fused_kernel,
            triton_sparse_mla._sparse_mla_split_k_kernel,
        ):
            raw_fn = kernel
            while hasattr(raw_fn, "fn"):
                raw_fn = raw_fn.fn
            params = inspect.signature(raw_fn).parameters
            for stride in ("STRIDE_QN_T", "STRIDE_QN_H", "STRIDE_QR_T", "STRIDE_QR_H"):
                self.assertIn(stride, params)
                self.assertIsNot(params[stride].annotation, tl.constexpr)
                self.assertNotEqual(params[stride].annotation, "tl.constexpr")

    def test_tilelang_remains_an_explicit_tilelang_path(self):
        from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
            DeepseekSparseAttnBackendKPoolMixin,
        )
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        captured = {}
        sentinel = torch.arange(2 * 16 * 512, dtype=torch.bfloat16).view(1, 2, 16, 512)

        def fake_tilelang_sparse_fwd(**kwargs):
            captured.update(kwargs)
            return sentinel

        q_all = torch.zeros(2, 16, 512, dtype=torch.bfloat16)
        kv_cache = torch.zeros(4, 1, 512, dtype=torch.bfloat16)
        page_table_1 = torch.zeros(2, 2051, dtype=torch.int32)
        fake_mod = SimpleNamespace(tilelang_sparse_fwd=fake_tilelang_sparse_fwd)
        with patch.dict(
            sys.modules,
            {"sglang.kernels.ops.attention.dsa.tilelang_kernel": fake_mod},
        ):
            out = DeepseekSparseAttnBackend._forward_tilelang(
                SimpleNamespace(),
                q_all=q_all,
                kv_cache=kv_cache,
                v_head_dim=512,
                page_table_1=page_table_1,
                sm_scale=0.125,
            )

        self.assertTrue(torch.equal(out, sentinel.squeeze(0)))
        self.assertEqual(captured["indices"].shape, (2, 1, 2112))
        self.assertTrue((captured["indices"][..., 2051:] == -1).all())

        topk_indices = torch.empty(1, 2051, device="meta", dtype=torch.int32)
        supported = SimpleNamespace(
            dsa_index_kpool=4, _triton_kpool_tail_supported=True
        )
        DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
            supported, topk_indices, "triton", "prefill"
        )
        unsupported = SimpleNamespace(
            dsa_index_kpool=4, _triton_kpool_tail_supported=False
        )
        with self.assertRaises(NotImplementedError):
            DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
                unsupported, topk_indices, "triton", "prefill"
            )


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestScaledCacheLayouts(CustomTestCase):
    def test_quant_dequant_round_trip_and_paged_gather(self):
        """A 264-byte row must dequantize to 256 columns and gather by page like the 656-byte row."""
        torch.manual_seed(7)
        for dim_nope, dim_rope in ((256, 0), (512, 64)):
            with self.subTest(dim_nope=dim_nope, dim_rope=dim_rope):
                source = torch.randn(
                    8, 1, 1, dim_nope + dim_rope, device="cuda", dtype=torch.bfloat16
                )
                packed = quantize_k_cache(source, dv=dim_nope)
                restored = dequantize_k_cache(packed, dv=dim_nope)
                torch.testing.assert_close(restored, source, atol=0.08, rtol=0.08)

                # Five rows: the gather's last program holds one row and three pad lanes.
                pages = torch.tensor([7, 1, 1, 4, 2], device="cuda", dtype=torch.int32)
                gathered = dequantize_k_cache_paged_dsa(packed, pages)
                expected = restored.view(8, 1, -1)[pages]
                torch.testing.assert_close(gathered, expected, atol=0, rtol=0)


def _torch_sparse_attention(q, kv, indices, scale, d_v):
    rows = indices[:, 0]
    valid = rows >= 0
    selected = kv[rows.clamp_min(0), 0].float()
    selected.masked_fill_(~valid[..., None], 0)
    scores = torch.einsum("thd,tkd->thk", q.float(), selected) * scale
    scores.masked_fill_(~valid[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(valid[:, None, :], probs, 0)
    return torch.einsum("thk,tkd->thd", probs, selected[..., :d_v]).to(torch.bfloat16)


@unittest.skipUnless(
    torch.cuda.is_available()
    and (
        (is_hip() and is_gfx95_supported())
        or (not is_hip() and torch.cuda.get_device_capability() >= (8, 9))
    ),
    "TileLang DSA requires gfx950 or SM89+ for these tests",
)
class TestTileLangDSAZeroRope(CustomTestCase):
    @staticmethod
    def _bf16_inputs(tokens, heads=16, kv_len=2112, live_topk=2051, all_masked=False):
        torch.manual_seed(7)
        q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(kv_len, 1, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.arange(2112, device="cuda", dtype=torch.int32)
        indices = indices.remainder(kv_len).view(1, 1, 2112)
        indices = indices.expand(tokens, -1, -1).clone()
        indices[..., live_topk:] = -1
        if live_topk:
            indices[..., : min(64, live_topk)] = 3
        if all_masked:
            indices.fill_(-1)
        return q, kv, indices

    def _assert_matches_torch(self, use_fp8, d_v, d_tail):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        torch.manual_seed(7)
        tokens, heads, topk = 17, 64, 2112
        if not is_hip() and not use_fp8 and d_tail:
            # The existing CUDA BF16 tail kernel processes pairs of 128 rows.
            topk = 2304
        dim = d_v + d_tail
        q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(topk, 1, dim, device="cuda", dtype=torch.bfloat16)
        indices = torch.arange(topk, device="cuda", dtype=torch.int32)
        indices = indices.view(1, 1, topk).expand(tokens, -1, -1).clone()
        indices[..., 2051:] = -1  # padded rows must be masked, not gathered from slot 0
        if use_fp8:
            kv = kv.to(FP8_DTYPE)
        reference_q = q.to(FP8_DTYPE) if use_fp8 else q

        if not is_hip() and not use_fp8:
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
                _use_cuda_bf16_split,
            )

            # These cases cover the single-pass v1/v2 kernels; the split path has its own test.
            self.assertFalse(_use_cuda_bf16_split(num_tokens=tokens, num_heads=heads))

        scale = 1.0 / math.sqrt(dim)
        expected = _torch_sparse_attention(reference_q, kv, indices, scale, d_v)
        # the partial/combine path returns [batch=1, tokens, heads, d_v]
        actual = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v).squeeze(0)
        torch.testing.assert_close(
            actual,
            expected,
            atol=0.20 if use_fp8 else 0.04,
            rtol=0.12 if use_fp8 else 0.04,
        )
        if use_fp8:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured.squeeze(0), actual, atol=0, rtol=0)

    def test_bf16_zero_rope_matches_torch(self):
        """Before the fix the BF16 partial kernel emitted zero-extent tail copies and failed to compile."""
        self._assert_matches_torch(use_fp8=False, d_v=256, d_tail=0)

    def test_fp8_zero_rope_matches_torch(self):
        """Before the fix the FP8 partial kernel asserted d_v == 512 and read four NoPE tiles."""
        self._assert_matches_torch(use_fp8=True, d_v=256, d_tail=0)

    def test_fp8_masked_rows_ignore_nonfinite_padding_slot(self):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        for d_v, d_tail in ((256, 0), (512, 64)):
            with self.subTest(d_v=d_v, d_tail=d_tail):
                dim = d_v + d_tail
                q = torch.zeros((2, 64, dim), device="cuda", dtype=torch.bfloat16)
                kv = torch.ones((33, 1, dim), device="cuda", dtype=FP8_DTYPE)
                indices = torch.full((2, 1, 2112), -1, device="cuda", dtype=torch.int32)
                indices[0, 0, :32] = torch.arange(
                    1, 33, device="cuda", dtype=torch.int32
                )
                scale = 1 / math.sqrt(dim)

                expected = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                kv[0].fill_(float("nan"))
                actual = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(torch.count_nonzero(actual[:, 1]).item(), 0)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v)
                graph.replay()
                torch.testing.assert_close(captured, expected, atol=0, rtol=0)

    def test_tail64_layout_unchanged_by_zero_tail_specialization(self):
        """The 512+64 path was rewritten into has_tail/num_main_tiles branches and must still match."""
        for use_fp8 in (False, True):
            with self.subTest(use_fp8=use_fp8):
                self._assert_matches_torch(use_fp8=use_fp8, d_v=512, d_tail=64)

    @_GLM53_GFX950_ONLY
    def test_glm53_h16_d512_zero_rope_matches_torch(self):
        """Pin the GLM-5.3 TP4 sparse-attention head geometry and padded top-k."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            tilelang_sparse_fwd,
        )

        q, kv, indices = self._bf16_inputs(tokens=17)
        scale = 1.0 / math.sqrt(256)
        expected = _torch_sparse_attention(q, kv, indices, scale, d_v=512)
        actual = tilelang_sparse_fwd(q, kv, indices, scale, d_v=512).squeeze(0)
        torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
        repeated = tilelang_sparse_fwd(q, kv, indices, scale, d_v=512).squeeze(0)
        torch.testing.assert_close(repeated, actual, atol=0, rtol=0)

    @_GLM53_GFX950_ONLY
    def test_glm53_all_masked_rows_are_finite_zeros(self):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            tilelang_sparse_fwd,
        )

        q, kv, indices = self._bf16_inputs(tokens=1, all_masked=True)
        actual = tilelang_sparse_fwd(q, kv, indices, 1.0 / math.sqrt(256), d_v=512)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))

    @_GLM53_GFX950_ONLY
    def test_glm53_zero_rope_cuda_graph_replay(self):
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            tilelang_sparse_fwd,
        )

        q, kv, indices = self._bf16_inputs(tokens=17)
        scale = 1.0 / math.sqrt(256)
        eager = tilelang_sparse_fwd(q, kv, indices, scale, d_v=512)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = tilelang_sparse_fwd(q, kv, indices, scale, d_v=512)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, atol=0, rtol=0)

    @_GLM53_GFX950_ONLY
    def test_glm53_production_grids_are_finite(self):
        """M=8192/16384 must retain the traced one-group partial dispatch."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            tilelang_sparse_fwd,
        )

        kv = torch.zeros(2112, 1, 512, device="cuda", dtype=torch.bfloat16)
        base_indices = torch.arange(2112, device="cuda", dtype=torch.int32)
        base_indices[2051:] = -1
        for tokens in (8192, 16384):
            with self.subTest(tokens=tokens):
                q = torch.zeros(tokens, 16, 512, device="cuda", dtype=torch.bfloat16)
                indices = (
                    base_indices.view(1, 1, -1).expand(tokens, -1, -1).contiguous()
                )
                actual = tilelang_sparse_fwd(
                    q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                )
                self.assertEqual(actual.shape, (1, tokens, 16, 512))
                self.assertTrue(torch.isfinite(actual).all())
                self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))
                del q, indices, actual
                empty_gpu_cache()

    @unittest.skipUnless(is_sm90_supported(), "SM90 prefill tile")
    def test_cuda_bf16_eight_head_prefill_tile_matches_stock_bits(self):
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        torch.manual_seed(7)
        tokens, heads, d_v, topk = 1024, 8, 512, 2112
        q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4096, 1, d_v, device="cuda", dtype=torch.bfloat16)
        indices = torch.randint(
            4096, (tokens, 1, topk), device="cuda", dtype=torch.int32
        )
        indices[..., 2051:] = -1
        indices[0, :, 1:] = -1
        indices[1] = -1
        indices[2, :, :2048] = -1
        scale = 256**-0.5
        factory = tilelang_kernel.sparse_attention_fwd_kernel_v1
        # With two KV tiles, TileLang can alias the reduction workspace and scores.
        for rows, width, expected_threads in (
            (1024, 128, 128),
            (1023, topk, 256),
            (1024, topk, 128),
        ):
            with self.subTest(rows=rows, topk=width):
                indices_slice = indices[:rows, :, :width].contiguous()
                stock = factory(heads, d_v, 0, width, sm_scale=scale)
                with mock.patch.object(
                    tilelang_kernel, "sparse_attention_fwd_kernel_v1", wraps=factory
                ) as dispatch:
                    result = tilelang_kernel.tilelang_sparse_fwd(
                        q[:rows], kv, indices_slice, scale
                    )
                self.assertEqual(
                    dispatch.call_args.kwargs.get("threads", 256), expected_threads
                )
                expected = stock(q[None, :rows], kv[None], indices_slice[None])
                # Compare BF16 bits, including fully masked rows and signed zeros.
                torch.testing.assert_close(
                    result.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
                )
                if rows == tokens and width == topk:
                    reference = _torch_sparse_attention(
                        q[::128], kv, indices[::128], scale, d_v
                    )
                    torch.testing.assert_close(
                        result[0, ::128], reference, atol=0.04, rtol=0.04
                    )

    @unittest.skipUnless(is_sm90_supported(), "CUDA BF16 split dispatch is SM90-only")
    def test_cuda_bf16_split_gate_scales_with_heads(self):
        """Split cost grows with tokens * padded heads, so 64/128-head ranks must stop splitting at 16/8 tokens, not 64."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            _use_cuda_bf16_split,
        )

        for heads, last_split_tokens in ((64, 16), (128, 8)):
            with self.subTest(heads=heads):
                for tokens, expected in (
                    (last_split_tokens, True),
                    (last_split_tokens + 1, False),
                ):
                    self.assertEqual(
                        _use_cuda_bf16_split(num_tokens=tokens, num_heads=heads),
                        expected,
                        f"{tokens=}",
                    )
        # The combine kernel reduces 4 heads per block.
        self.assertFalse(_use_cuda_bf16_split(num_tokens=1, num_heads=6))

    @unittest.skipUnless(is_sm90_supported(), "CUDA BF16 split dispatch is SM90-only")
    def test_cuda_bf16_small_batch_split_matches_torch_and_graph(self):
        """Both sides of the 8-head cutoff must take the expected kernel and match torch, eager and under graph replay."""
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        # GLM-5.3-Flash at TP8: 8 heads (padded to 16 in-kernel), 512+0 latent,
        # k-pool topk 2048 + tail padded to 2112 with masked columns.
        heads, d_v, topk, kv_len = 8, 512, 2112, 4096
        torch.manual_seed(7)
        kv = torch.randn(kv_len, 1, d_v, device="cuda", dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(d_v)
        for tokens, expect_split in ((64, True), (65, False)):
            with self.subTest(tokens=tokens):
                q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
                indices = torch.randint(
                    0, kv_len, (tokens, 1, topk), device="cuda", dtype=torch.int32
                )
                indices[..., 2051:] = -1
                indices[0, :, 1:] = -1  # a row with one live column
                expected = _torch_sparse_attention(q, kv, indices, scale, d_v)
                with mock.patch.object(
                    tilelang_kernel,
                    "sparse_mla_fwd_decode_partial",
                    wraps=tilelang_kernel.sparse_mla_fwd_decode_partial,
                ) as partial_factory:
                    actual = tilelang_kernel.tilelang_sparse_fwd(
                        q, kv, indices, scale, d_v=d_v
                    )
                self.assertEqual(partial_factory.called, expect_split)
                torch.testing.assert_close(
                    actual.squeeze(0), expected, atol=0.04, rtol=0.04
                )

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = tilelang_kernel.tilelang_sparse_fwd(
                        q, kv, indices, scale, d_v=d_v
                    )
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured, actual, atol=0, rtol=0)

    @unittest.skipUnless(
        is_sm90_supported(), "Exercise CUDA BF16 single-pass kernels on SM90"
    )
    def test_cuda_bf16_single_pass_ignores_nonfinite_invalid_indices(self):
        """The large target-verify path must zero invalid KV rows before both GEMMs."""
        from sglang.kernels.ops.attention.dsa import tilelang_kernel

        torch.manual_seed(7)
        # 65 tokens with eight heads exceed the split threshold. Start with
        # invalid indices to exercise the first tile of the v2 loader.
        for d_tail, topk in ((0, 2112), (64, 2304)):
            with self.subTest(d_tail=d_tail):
                tokens, heads, d_v, kv_len = 65, 8, 512, 64
                dim = d_v + d_tail
                scale = 1.0 / math.sqrt(dim)
                q = torch.randn(tokens, heads, dim, device="cuda", dtype=torch.bfloat16)
                kv = torch.randn(kv_len, 1, dim, device="cuda", dtype=torch.bfloat16)
                indices = torch.full(
                    (tokens, 1, topk), -1, device="cuda", dtype=torch.int32
                )
                # Row zero is fully masked. Its numerator and denominator
                # would both be zero without a guarded final normalization.
                indices[1:, :, 64:77] = torch.arange(1, 14, device="cuda")
                self.assertFalse(
                    tilelang_kernel._use_cuda_bf16_split(
                        num_tokens=tokens, num_heads=heads
                    )
                )

                for poison in (float("nan"), float("inf"), -float("inf")):
                    with self.subTest(poison=poison):
                        kv[0].fill_(poison)
                        kv[-1].fill_(poison)
                        expected = _torch_sparse_attention(q, kv, indices, scale, d_v)
                        actual = tilelang_kernel.tilelang_sparse_fwd(
                            q, kv, indices, scale, d_v=d_v
                        )
                        self.assertTrue(torch.isfinite(actual).all().item())
                        torch.testing.assert_close(
                            actual.squeeze(0), expected, atol=0.04, rtol=0.04
                        )

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = tilelang_kernel.tilelang_sparse_fwd(
                        q, kv, indices, scale, d_v=d_v
                    )
                for poison in (float("nan"), float("inf")):
                    # Move the all-masked row without changing the graph bucket.
                    indices.copy_(indices.roll(1, dims=0))
                    q.normal_()
                    kv[1:-1].normal_()
                    kv[0].fill_(poison)
                    kv[-1].fill_(poison)
                    expected = _torch_sparse_attention(q, kv, indices, scale, d_v)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.isfinite(captured).all().item())
                    torch.testing.assert_close(
                        captured.squeeze(0), expected, atol=0.04, rtol=0.04
                    )


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "the GLM-5.3 Triton specialization is enabled only on gfx950",
)
class TestTritonDSAZeroRope(CustomTestCase):
    @staticmethod
    def _run(q, kv, indices):
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
            triton_sparse_mla_fwd,
        )

        return triton_sparse_mla_fwd(
            q,
            q[..., 512:],
            kv,
            indices,
            1.0 / math.sqrt(256),
            d_v=512,
        )

    @staticmethod
    def _run_decode(q, kv, indices, workspace):
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
            triton_sparse_mla_decode_splitk,
        )

        return triton_sparse_mla_decode_splitk(
            q,
            q[..., 512:],
            kv,
            indices,
            1.0 / math.sqrt(256),
            d_v=512,
            workspace=workspace,
        )

    def test_glm53_matches_torch_with_duplicates_and_padding(self):
        for heads in (8, 16):
            for live_topk in (1, 512, 2048, 2051):
                with self.subTest(heads=heads, live_topk=live_topk):
                    q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                        tokens=17, heads=heads, live_topk=live_topk
                    )
                    expected = _torch_sparse_attention(
                        q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                    )
                    actual = self._run(q, kv, indices).squeeze(0)
                    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
                    repeated = self._run(q, kv, indices).squeeze(0)
                    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)

    def test_glm53_all_masked_rows_are_finite_zeros(self):
        for heads in (8, 16):
            with self.subTest(heads=heads):
                q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                    tokens=1, heads=heads, all_masked=True
                )
                actual = self._run(q, kv, indices)
                self.assertTrue(torch.isfinite(actual).all())
                self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))

    def test_glm53_decode_matches_torch_and_is_deterministic(self):
        for heads in (8, 16):
            for live_topk in (0, 1, 512, 2051):
                with self.subTest(heads=heads, live_topk=live_topk):
                    q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                        tokens=5, heads=heads, live_topk=live_topk
                    )
                    expected = _torch_sparse_attention(
                        q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                    )
                    workspace = []
                    actual = self._run_decode(q, kv, indices, workspace).squeeze(0)
                    torch.testing.assert_close(actual, expected, atol=0.04, rtol=0.04)
                    repeated = self._run_decode(q, kv, indices, workspace).squeeze(0)
                    torch.testing.assert_close(repeated, actual, atol=0, rtol=0)

    def test_glm53_unpadded_kpool_width_matches_torch(self):
        for heads in (8, 16):
            with self.subTest(heads=heads):
                q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                    tokens=17, heads=heads
                )
                indices = indices[..., :2051].contiguous()
                expected = _torch_sparse_attention(
                    q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                )
                prefill = self._run(q, kv, indices).squeeze(0)
                decode = self._run_decode(q, kv, indices, []).squeeze(0)
                torch.testing.assert_close(prefill, expected, atol=0.04, rtol=0.04)
                torch.testing.assert_close(decode, expected, atol=0.04, rtol=0.04)

    def test_glm53_decode_workspace_reuse_and_cuda_graph_replay(self):
        kv = torch.zeros(2112, 1, 512, device="cuda", dtype=torch.bfloat16)
        base_indices = torch.arange(2112, device="cuda", dtype=torch.int32)
        base_indices[2051:] = -1
        for tokens, heads in ((64, 16), (512, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
                indices = (
                    base_indices.view(1, 1, -1).expand(tokens, -1, -1).contiguous()
                )
                workspace = []
                eager = self._run_decode(q, kv, indices, workspace)
                torch.cuda.synchronize()
                pointers = [(lse.data_ptr(), acc.data_ptr()) for lse, acc in workspace]

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = self._run_decode(q, kv, indices, workspace)
                graph.replay()
                torch.cuda.synchronize()

                torch.testing.assert_close(captured, eager, atol=0, rtol=0)
                self.assertEqual(
                    [(lse.data_ptr(), acc.data_ptr()) for lse, acc in workspace],
                    pointers,
                )

    def test_glm53_cuda_graph_replay(self):
        for heads in (8, 16):
            with self.subTest(heads=heads):
                q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                    tokens=17, heads=heads
                )
                eager = self._run(q, kv, indices)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = self._run(q, kv, indices)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured, eager, atol=0, rtol=0)

    def test_glm53_mixed_rows_and_physical_padding_graph_replay(self):
        live_counts = (0, 1, 3, 4, 511, 512, 2047, 2048, 2049, 2051, 512, 3, 1)
        physical_tokens = len(live_counts) + 4
        for heads in (8, 16):
            with self.subTest(heads=heads):
                q, kv, indices = TestTileLangDSAZeroRope._bf16_inputs(
                    tokens=physical_tokens, heads=heads
                )
                for row, live_topk in enumerate(live_counts):
                    indices[row, :, live_topk:] = -1
                indices[len(live_counts) :].fill_(-1)

                expected = _torch_sparse_attention(
                    q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                )
                eager = self._run(q, kv, indices).squeeze(0)
                torch.testing.assert_close(eager, expected, atol=0.04, rtol=0.04)
                self.assertTrue(
                    torch.equal(
                        eager[len(live_counts) :],
                        torch.zeros_like(eager[len(live_counts) :]),
                    )
                )

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = self._run(q, kv, indices)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured.squeeze(0), eager, atol=0, rtol=0)

    def test_glm53_production_grids_are_finite(self):
        kv = torch.zeros(2112, 1, 512, device="cuda", dtype=torch.bfloat16)
        base_indices = torch.arange(2112, device="cuda", dtype=torch.int32)
        base_indices[2051:] = -1
        for tokens, heads in ((1, 8), (65536, 16), (131072, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
                indices = (
                    base_indices.view(1, 1, -1).expand(tokens, -1, -1).contiguous()
                )
                actual = self._run(q, kv, indices)
                self.assertEqual(actual.shape, (1, tokens, heads, 512))
                self.assertTrue(torch.isfinite(actual).all())
                self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))
                del q, indices, actual
                empty_gpu_cache()

    @staticmethod
    def _fp8_inputs(tokens, heads, seed, live_topk=2051):
        torch.manual_seed(seed)
        q = torch.randn(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4096, 1, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.randint(
            0, 4096, (tokens, 1, 2051), device="cuda", dtype=torch.int32
        )
        indices[..., live_topk:] = -1
        return q, kv.to(torch.float8_e4m3fn), indices

    def test_glm53_raw_fp8_kv_write_matches_cast(self):
        from sglang.kernels.ops.kvcache.mla_buffer import (
            set_mla_kv_buffer_triton_fp8_quant,
        )

        torch.manual_seed(7)
        nope = torch.randn(64, 1, 512, device="cuda", dtype=torch.bfloat16) * 100
        rope = nope.new_empty(64, 1, 0)
        loc = torch.randperm(299, device="cuda")[:64] + 1
        loc[5] = 0
        buffer = torch.zeros(300, 1, 512, device="cuda", dtype=torch.uint8)
        set_mla_kv_buffer_triton_fp8_quant(buffer, loc, nope, rope, torch.float8_e4m3fn)
        expected = nope.to(torch.float8_e4m3fn).view(torch.uint8)
        written = loc != 0
        self.assertTrue(torch.equal(buffer[loc[written]], expected[written]))
        self.assertTrue(torch.equal(buffer[0], torch.zeros_like(buffer[0])))

    def test_glm53_fp8_kv_matches_torch(self):
        # 65 and 96 rows: the tuned split-K with the doubled split count
        cases = (
            (17, 16),
            (65, 16),
            (96, 16),
            (128, 16),
            (513, 16),
            (17, 8),
            (96, 8),
            (128, 8),
            (1024, 8),
        )
        for tokens, heads in cases:
            for seed in (7, 11):
                for live_topk in (1, 512, 2051):
                    with self.subTest(
                        tokens=tokens, heads=heads, seed=seed, live_topk=live_topk
                    ):
                        q, kv, indices = self._fp8_inputs(
                            tokens, heads, seed, live_topk
                        )
                        expected = _torch_sparse_attention(
                            q.to(torch.float8_e4m3fn),
                            kv,
                            indices,
                            1.0 / math.sqrt(256),
                            d_v=512,
                        )
                        prefill = self._run(q, kv, indices).squeeze(0)
                        torch.testing.assert_close(
                            prefill, expected, atol=0.05, rtol=0.05
                        )
                        if tokens <= 128:
                            decode = self._run_decode(q, kv, indices, []).squeeze(0)
                            torch.testing.assert_close(
                                decode, expected, atol=0.05, rtol=0.05
                            )

    def test_glm53_fp8_kv_masked_rows_and_cuda_graph_replay(self):
        for tokens, heads in ((17, 16), (96, 16), (128, 16), (128, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                q, kv, indices = self._fp8_inputs(tokens, heads, seed=7)
                indices[0].fill_(-1)
                workspace = []
                eager = self._run(q, kv, indices)
                eager_decode = self._run_decode(q, kv, indices, workspace)
                self.assertTrue(torch.isfinite(eager).all())
                self.assertTrue(torch.equal(eager[0, 0], torch.zeros_like(eager[0, 0])))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = self._run(q, kv, indices)
                    captured_decode = self._run_decode(q, kv, indices, workspace)
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured, eager, atol=0, rtol=0)
                torch.testing.assert_close(
                    captured_decode, eager_decode, atol=0, rtol=0
                )

    def test_glm53_fp8_kv_production_grids_are_finite(self):
        kv = torch.zeros(2112, 1, 512, device="cuda", dtype=torch.float8_e4m3fn)
        base_indices = torch.arange(2051, device="cuda", dtype=torch.int32)
        for tokens, heads in ((65536, 16), (131072, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                q = torch.zeros(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
                indices = (
                    base_indices.view(1, 1, -1).expand(tokens, -1, -1).contiguous()
                )
                actual = self._run(q, kv, indices)
                self.assertEqual(actual.shape, (1, tokens, heads, 512))
                self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))
                del q, indices, actual
                empty_gpu_cache()


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "aiter_sparse_mla is gfx950-only",
)
class TestAiterSparseMla(CustomTestCase):
    @staticmethod
    def _attend(q, kv, indices, row_ptr):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        return DeepseekSparseAttnBackend._forward_aiter_sparse_mla(
            SimpleNamespace(aiter_dsa_identity_scale=torch.ones((), device="cuda")),
            q_nope=q,
            kv_cache=kv,
            page_table_1=indices[:, 0],
            sm_scale=1.0 / math.sqrt(256),
            row_ptr=row_ptr,
        )

    def test_fp8_kv_matches_torch(self):
        """A decode batch, whose keys AITER splits, and a prefill chunk."""
        from sglang.srt.layers.attention.dsa_backend import (
            _aiter_fp8_keeps_small_weights,
        )

        if not _aiter_fp8_keeps_small_weights():
            self.skipTest("start-up refuses aiter_sparse_mla with this AITER")
        for tokens, heads in ((48, 16), (512, 8)):
            with self.subTest(tokens=tokens, heads=heads):
                q, kv, indices = TestTritonDSAZeroRope._fp8_inputs(
                    tokens, heads, seed=7
                )
                keys = 2048 + torch.arange(tokens, device="cuda") % 4
                keys[:3] = torch.tensor([0, 1, 700])
                keys[-2:] = 0
                columns = torch.arange(2051, device="cuda")
                # As in long prompts, the first key of rows 3 to 6 takes 60 % of the
                # weight; the rest, in 2,000 small and equal parts, must not get lost.
                kv[..., 448:] = 1
                kv[0, :, 448:] = 2
                q[3:7] = 0
                q[3:7, :, 448:] = 2
                indices[3:7] = columns
                indices.masked_fill_(columns >= keys[:, None, None], -1)
                expected = _torch_sparse_attention(
                    q, kv, indices, 1.0 / math.sqrt(256), d_v=512
                )
                row_ptr = torch.nn.functional.pad(keys.cumsum(0), (1, 0)).int()
                actual = self._attend(q, kv, indices, row_ptr)
                torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
                # Counted keys, then metadata that lacks the last two rows (MLP sync
                # padded the query after planning) or has one row more than the query.
                for given in (None, row_ptr[:-2], torch.cat((row_ptr, row_ptr[-1:]))):
                    same = self._attend(q, kv, indices, given)
                    torch.testing.assert_close(same, actual, atol=0, rtol=0)

    def test_absorbed_query_strides_ignore_the_row_count(self):
        """AITER's kernels are compiled for the query's strides: if those follow the
        row count, every new prefill length compiles the kernels again."""
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            rocm_absorb_q_bmm,
        )

        # The GLM-5.3-Flash checkpoints keep kv_b_proj in BF16.
        w_kc = torch.randn(16, 512, 256, device="cuda", dtype=torch.bfloat16)
        attn = SimpleNamespace(w_kc=w_kc.transpose(1, 2), w_scale=1.0)
        for tokens in (1, 300, 417):
            q = torch.randn(tokens, 16, 256, device="cuda", dtype=torch.bfloat16)
            absorbed = rocm_absorb_q_bmm(attn, q, is_capture_mode=False)
            self.assertEqual(absorbed.transpose(0, 1).stride(), (16 * 512, 512, 1))
            expected = torch.bmm(q.transpose(0, 1), attn.w_kc)
            torch.testing.assert_close(absorbed, expected, atol=0.1, rtol=0.02)


@unittest.skipUnless(
    torch.cuda.is_available() and is_hip() and is_gfx95_supported(),
    "the partial/combine TileLang DSA path runs on gfx950",
)
class TestTileLangDSABatchInvariant(CustomTestCase):
    def test_rows_do_not_depend_on_the_batch_token_count(self):
        """In batch-invariant mode a row's output must not change with the number of tokens in the call:
        the kernel used to group a row's selected key blocks by the call's token count."""
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
            FP8_DTYPE,
            tilelang_sparse_fwd,
        )

        torch.manual_seed(11)
        heads, d_v = 64, 256
        # 2,112 = GLM-5.3-Flash's 2,048 selected keys plus its padded tail columns: 33 blocks.
        for topk, use_fp8 in itertools.product((2048, 2112), (False, True)):
            with (
                self.subTest(topk=topk, use_fp8=use_fp8),
                set_batch_invariant_mode(True),
            ):
                tokens = 4096
                q = torch.randn(tokens, heads, d_v, device="cuda", dtype=torch.bfloat16)
                kv = torch.randn(topk, 1, d_v, device="cuda", dtype=torch.bfloat16)
                if use_fp8:
                    kv = kv.to(FP8_DTYPE)
                indices = torch.randperm(topk, device="cuda").to(torch.int32)
                indices = indices.view(1, 1, topk).expand(tokens, -1, -1).clone()
                indices[..., topk - 148 :] = -1
                scale = 1.0 / math.sqrt(d_v)
                full = tilelang_sparse_fwd(q, kv, indices, scale, d_v=d_v).squeeze(0)
                for rows in (1, 3, 300):
                    part = tilelang_sparse_fwd(
                        q[:rows].contiguous(),
                        kv,
                        indices[:rows].contiguous(),
                        scale,
                        d_v=d_v,
                    ).squeeze(0)
                    self.assertTrue(torch.equal(part, full[:rows]), f"rows={rows}")


if __name__ == "__main__":
    unittest.main()
