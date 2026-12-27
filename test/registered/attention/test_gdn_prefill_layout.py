import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla import chunk_delta_h
from sglang.kernels.ops.attention.fla.l2norm import (
    gdn_prefill_qkv_prepare_fwd,
    l2norm_fwd,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import (
    RMSNorm,
    _layer_norm_fwd,
    rms_norm_gated,
)
from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_gdn_prefill_prepare,
    fused_qkv_split_gdn_prefill,
    qwen3_5_gdn_prefill_projection_views,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import CAUSAL_CONV1D_FWD_BLOCK_M
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=16, stage="base-b", runner_config="1-gpu-small")
# backend-specific: exercises ROCm strided views, split/gating fusion, and
# AMD chunk-state launch selection.
register_amd_ci(est_time=16, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestGdnPrefillLayout(CustomTestCase):
    TOKENS = 33
    NUM_QK_HEADS = 2
    NUM_V_HEADS = 4
    HEAD_DIM = 128

    @unittest.skipIf(not is_cuda(), "conv_block_table is CUDA-only")
    def test_compact_prefill_conv_matches_rectangular_output_and_cache(self):
        torch.manual_seed(0)
        long_len = 8 * CAUSAL_CONV1D_FWD_BLOCK_M + 1
        for seq_lens in ([long_len, 1, 0, 1, 1, 1, 1, 1], [8065] + [1] * 127):
            with self.subTest(batch_size=len(seq_lens)):
                dim, width = 768, 4
                batch_size = len(seq_lens)
                lengths = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
                starts = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).int()
                # Preserve the token-major projection view, including the unused Z.
                qkv = torch.randn(
                    sum(seq_lens), dim + 256, device="cuda", dtype=torch.bfloat16
                )[:, :dim]
                cache_indices = torch.randperm(batch_size + 2, device="cuda")[
                    :batch_size
                ]
                cache_indices = cache_indices.int()
                cache_indices[-1] = -1
                states = torch.randn(
                    batch_size + 2, dim, width - 1, device="cuda", dtype=qkv.dtype
                )
                expected_states = states.clone()
                layer = SimpleNamespace(
                    conv_weights=torch.randn(
                        dim, width, device="cuda", dtype=qkv.dtype
                    ),
                    bias=torch.randn(dim, device="cuda", dtype=qkv.dtype),
                    activation="silu",
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.MIXED,
                    tbo_parent_token_range=None,
                    extend_seq_lens_cpu=seq_lens,
                    extend_prefix_lens=torch.ones(batch_size, device="cuda"),
                )
                batch.extend_prefix_lens[0] = 0
                backend = object.__new__(GDNAttnBackend)
                backend.device = "cuda"
                backend.mis_metadata = None
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=starts, mamba_cache_indices=cache_indices
                )
                expected = backend._convolve_prefill(
                    layer, batch, qkv, expected_states, cache_indices
                )
                backend._init_prefill_conv_block_table(batch)
                self.assertIsNotNone(backend.forward_metadata.conv_block_table)
                actual = backend._convolve_prefill(
                    layer, batch, qkv, states, cache_indices
                )
                # Padded rows have no defined output; all cache slots must still match.
                valid_tokens = sum(seq_lens[:-1])
                torch.testing.assert_close(
                    actual[:valid_tokens], expected[:valid_tokens], rtol=0, atol=0
                )
                torch.testing.assert_close(states, expected_states, rtol=0, atol=0)

    def _projection_views(self, dtype):
        qkv_dim = (
            2 * self.NUM_QK_HEADS * self.HEAD_DIM + self.NUM_V_HEADS * self.HEAD_DIM
        )
        qkvz = torch.randn(
            self.TOKENS,
            qkv_dim + self.NUM_V_HEADS * self.HEAD_DIM,
            dtype=dtype,
            device="cuda",
        )
        ba = torch.randn(
            self.TOKENS,
            2 * self.NUM_V_HEADS,
            dtype=dtype,
            device="cuda",
        )
        return (qkvz, ba), qwen3_5_gdn_prefill_projection_views(
            qkvz,
            ba,
            self.NUM_QK_HEADS,
            self.NUM_V_HEADS,
            self.HEAD_DIM,
            self.HEAD_DIM,
        )

    def test_projection_views_preserve_layout(self):
        (qkvz, ba), (mixed_qkv, z, b, a) = self._projection_views(torch.bfloat16)
        qkv_dim = mixed_qkv.shape[1]

        self.assertFalse(mixed_qkv.is_contiguous())
        self.assertFalse(z.is_contiguous())
        self.assertFalse(b.is_contiguous())
        self.assertFalse(a.is_contiguous())
        torch.testing.assert_close(mixed_qkv, qkvz[:, :qkv_dim], rtol=0, atol=0)
        torch.testing.assert_close(
            z.reshape(self.TOKENS, -1), qkvz[:, qkv_dim:], rtol=0, atol=0
        )
        torch.testing.assert_close(b, ba[:, : self.NUM_V_HEADS], rtol=0, atol=0)
        torch.testing.assert_close(a, ba[:, self.NUM_V_HEADS :], rtol=0, atol=0)

    def test_qkv_prepare_preserves_dtype_and_matches_materialized_path(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                _, (mixed_qkv, _, _, _) = self._projection_views(dtype)
                q_dim = self.NUM_QK_HEADS * self.HEAD_DIM
                v_dim = self.NUM_V_HEADS * self.HEAD_DIM
                q = mixed_qkv[:, :q_dim].view(
                    self.TOKENS, self.NUM_QK_HEADS, self.HEAD_DIM
                )
                k = mixed_qkv[:, q_dim : 2 * q_dim].view(
                    self.TOKENS, self.NUM_QK_HEADS, self.HEAD_DIM
                )
                v = mixed_qkv[:, 2 * q_dim : 2 * q_dim + v_dim].view(
                    self.TOKENS, self.NUM_V_HEADS, self.HEAD_DIM
                )

                q_out, k_out, v_out = gdn_prefill_qkv_prepare_fwd(q, k, v)

                self.assertEqual(q_out.dtype, dtype)
                self.assertEqual(k_out.dtype, dtype)
                self.assertEqual(v_out.dtype, dtype)
                torch.testing.assert_close(
                    q_out, l2norm_fwd(q.contiguous()), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    k_out, l2norm_fwd(k.contiguous()), rtol=0, atol=0
                )
                torch.testing.assert_close(v_out, v.contiguous(), rtol=0, atol=0)

    def test_fused_split_flashinfer_prepare_reuses_contiguous_value(self):
        _, (mixed_qkv, _, _, _) = self._projection_views(torch.bfloat16)
        q, k, v = fused_qkv_split_gdn_prefill(
            mixed_qkv,
            self.NUM_QK_HEADS,
            self.NUM_QK_HEADS,
            self.NUM_V_HEADS,
            self.HEAD_DIM,
            self.HEAD_DIM,
            self.HEAD_DIM,
        )

        q_out, k_out, v_out = gdn_prefill_qkv_prepare_fwd(q[0], k[0], v[0])

        self.assertEqual(v_out.data_ptr(), v.data_ptr())
        torch.testing.assert_close(q_out, l2norm_fwd(q[0]), rtol=0, atol=0)
        torch.testing.assert_close(k_out, l2norm_fwd(k[0]), rtol=0, atol=0)

    def test_strided_gate_matches_contiguous_gate(self):
        for dtype in (torch.bfloat16, torch.float16):
            for norm_before_gate in (True, False):
                with self.subTest(dtype=dtype, norm_before_gate=norm_before_gate):
                    _, (_, z, _, _) = self._projection_views(dtype)
                    x = torch.randn(
                        self.TOKENS * self.NUM_V_HEADS,
                        self.HEAD_DIM,
                        dtype=dtype,
                        device="cuda",
                    )
                    weight = torch.randn(self.HEAD_DIM, dtype=dtype, device="cuda")
                    expected = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z.contiguous().view_as(x),
                        norm_before_gate=norm_before_gate,
                        is_rms_norm=True,
                    )
                    actual = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z,
                        norm_before_gate=norm_before_gate,
                        is_rms_norm=True,
                    )
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

                    norm = RMSNorm(
                        self.HEAD_DIM,
                        dtype=dtype,
                        device="cuda",
                        norm_before_gate=norm_before_gate,
                    )
                    norm.weight.data.copy_(weight)
                    native = norm.forward_native(x, z)
                    torch.testing.assert_close(native, actual, rtol=1e-2, atol=1e-2)

    def test_skipping_stats_keeps_output_and_requested_stats(self):
        # return_stats=False must not change a single output bit, and
        # return_stats=True must still hand back the per-row mean and rstd.
        torch.manual_seed(0)
        eps = 1e-6
        _, (_, strided_z, _, _) = self._projection_views(torch.bfloat16)
        x = torch.randn(
            self.TOKENS * self.NUM_V_HEADS,
            self.HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight = torch.randn(self.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        bias = torch.randn(self.HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        for is_rms_norm in (True, False):
            for z in (strided_z, strided_z.contiguous().view_as(x), None):
                with self.subTest(is_rms_norm=is_rms_norm, z=z is not None):
                    kwargs = dict(z=z, is_rms_norm=is_rms_norm)
                    args = (x, weight, None if is_rms_norm else bias, eps)
                    out, mean, rstd = _layer_norm_fwd(*args, **kwargs)
                    lean_out, lean_mean, lean_rstd = _layer_norm_fwd(
                        *args, return_stats=False, **kwargs
                    )

                    torch.testing.assert_close(lean_out, out, rtol=0, atol=0)
                    self.assertIsNone(lean_mean)
                    self.assertIsNone(lean_rstd)

                    xf = x.float()
                    ref_mean = xf.mean(dim=-1)
                    if is_rms_norm:
                        self.assertIsNone(mean)
                        centered = xf
                    else:
                        torch.testing.assert_close(mean, ref_mean, atol=1e-5, rtol=0)
                        centered = xf - ref_mean[:, None]
                    ref_rstd = torch.rsqrt(centered.square().mean(dim=-1) + eps)
                    torch.testing.assert_close(rstd, ref_rstd, rtol=1e-4, atol=0)

    def test_fused_prepare_matches_reference(self):
        # Production passes a [T, qkv_dim] transpose of [qkv_dim, T].
        # Cases cover Qwen3.5 TP2, Qwen3.8-Flash-Next TP2/TP8 (three value heads
        # per Q/K head, six value heads at TP8), fp16, non-power-of-two heads, and
        # empty input.
        cases = (
            (torch.bfloat16, 8, 32, 17),
            (torch.float16, 2, 8, 33),
            (torch.bfloat16, 6, 24, 17),
            (torch.bfloat16, 8, 24, 17),
            (torch.bfloat16, 2, 6, 33),
            (torch.bfloat16, 8, 32, 0),
        )
        for dtype, num_qk, num_v, tokens in cases:
            with self.subTest(dtype=dtype, num_qk=num_qk, num_v=num_v, tokens=tokens):
                head = self.HEAD_DIM
                qkv_dim = (2 * num_qk + num_v) * head
                mixed_qkv = torch.randn(qkv_dim, tokens, dtype=dtype, device="cuda").T
                b, a = torch.randn(tokens, 2 * num_v, dtype=dtype, device="cuda").chunk(
                    2, dim=1
                )
                a_log = torch.randn(num_v, dtype=torch.float32, device="cuda")
                dt_bias = torch.zeros_like(a_log)
                if tokens:
                    a[0, :2] = a.new_tensor((100.0, 1.0))

                actual = fused_gdn_prefill_prepare(
                    mixed_qkv, a_log, a, b, dt_bias, num_qk, num_v, head, head
                )
                q, k, v, g, beta = actual
                self.assertEqual(
                    [x.shape for x in actual],
                    [(1, tokens, num_qk, head)] * 2
                    + [(1, tokens, num_v, head)]
                    + [(1, tokens, num_v)] * 2,
                )
                if not tokens:
                    continue

                self.assertEqual(mixed_qkv.stride(), (1, tokens))
                q_ref, k_ref, v_ref = fused_qkv_split_gdn_prefill(
                    mixed_qkv, num_qk, num_qk, num_v, head, head, head
                )
                g_ref, beta_ref = fused_gdn_gating(a_log, a, b, dt_bias)
                for out, ref in ((v, v_ref), (g, g_ref), (beta, beta_ref)):
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(g[0, 0, 0]))
                for out, ref in ((q, q_ref), (k, k_ref)):
                    torch.testing.assert_close(
                        out, l2norm_fwd(ref), rtol=2e-2, atol=2e-3
                    )

    def test_strided_gate_rows_past_int32_offset(self):
        # Past 2**31 elements of the projection, the last rows must match the
        # same rows normed alone.
        torch.manual_seed(0)
        num_qk_heads, num_v_heads, head_dim = 16, 32, 128
        width = 2 * (num_qk_heads + num_v_heads) * head_dim
        tokens = 2**31 // width + 2
        required = tokens * (width + 2 * num_v_heads + 2 * num_v_heads * head_dim) * 2
        if torch.cuda.mem_get_info()[0] < required + (1 << 30):
            self.skipTest("Requires about 8 GiB of free GPU memory")
        qkvz = torch.randn(tokens, width, dtype=torch.bfloat16, device="cuda")
        ba = torch.randn(tokens, 2 * num_v_heads, dtype=torch.bfloat16, device="cuda")
        _, z, _, _ = qwen3_5_gdn_prefill_projection_views(
            qkvz, ba, num_qk_heads, num_v_heads, head_dim, head_dim
        )
        x = torch.randn(
            tokens * num_v_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")
        n = 4096
        actual = rms_norm_gated(
            x=x,
            weight=weight,
            bias=None,
            z=z,
            norm_before_gate=True,
            is_rms_norm=True,
        )
        expected = rms_norm_gated(
            x=x[-n * num_v_heads :],
            weight=weight,
            bias=None,
            z=z[-n:],
            norm_before_gate=True,
            is_rms_norm=True,
        )
        torch.testing.assert_close(actual[-n * num_v_heads :], expected, rtol=0, atol=0)

    _requires_fp8 = unittest.skipIf(
        not is_cuda() or torch.cuda.get_device_capability() < (8, 9),
        "Static FP8 gated RMSNorm requires CUDA SM89+",
    )

    def _assert_fp8_bit_exact(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertEqual(expected.dtype, actual.dtype)
        torch.testing.assert_close(actual.view(torch.uint8), expected.view(torch.uint8))

    @_requires_fp8
    def test_static_fp8_matches_separate_quantization(self):
        from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8

        torch.manual_seed(0)
        scale = torch.tensor(0.0322265625, dtype=torch.float32, device="cuda")

        def check(x, weight, z, *, width=None, check_inverse=False, **kwargs):
            args = dict(x=x, weight=weight, bias=None, z=z, is_rms_norm=True, **kwargs)
            actual = rms_norm_gated(**args, fp8_scale=scale)
            if not x.numel():
                self.assertEqual(actual.shape, x.shape)
                self.assertEqual(actual.dtype, torch.float8_e4m3fn)
                return
            ref = rms_norm_gated(**args)
            if width is not None:
                ref = ref.view(-1, width)
            expected, _ = static_quant_fp8(ref, scale, repeat_scale=False)
            self._assert_fp8_bit_exact(actual.view_as(expected), expected)
            if check_inverse:
                inverse = rms_norm_gated(
                    **args, fp8_scale=scale.reciprocal(), inv_scale=True
                )
                self._assert_fp8_bit_exact(inverse, expected)

        for tokens in (0, 1, 7, 17, 129, 257, 2048):
            for dtype in (torch.bfloat16, torch.float16):
                if tokens > 129 and dtype == torch.float16:
                    continue
                with self.subTest(tokens=tokens, dtype=dtype):
                    num_qk, num_v, head_dim = 16, 48, 128
                    qkv_dim = (2 * num_qk + num_v) * head_dim
                    v_dim = num_v * head_dim
                    qkvz = (
                        torch.randn(tokens, qkv_dim + v_dim, dtype=dtype, device="cuda")
                        * 4.0
                    )
                    ba = torch.randn(tokens, 2 * num_v, dtype=dtype, device="cuda")
                    _, z, _, _ = qwen3_5_gdn_prefill_projection_views(
                        qkvz, ba, num_qk, num_v, head_dim, head_dim
                    )
                    x = (
                        torch.randn(
                            tokens * num_v, head_dim, dtype=dtype, device="cuda"
                        )
                        * 4.0
                    )
                    if tokens > 0:
                        x[0, 0] = 500.0
                        x[0, 1] = -500.0
                        x[0, 2] = 0.0
                        x[0, 3] = -0.0
                    weight = torch.randn(head_dim, dtype=dtype, device="cuda")

                    check(x, weight, z, width=v_dim)

        for norm_before_gate in (True, False):
            for activation in ("swish", "silu", "sigmoid"):
                with self.subTest(
                    norm_before_gate=norm_before_gate, activation=activation
                ):
                    tokens, num_v, head_dim = 17, 12, 128
                    z_strided = torch.randn(
                        tokens,
                        num_v,
                        head_dim + 32,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )[..., :head_dim]
                    self.assertNotEqual(z_strided.stride(1), head_dim)
                    x = torch.randn(
                        tokens * num_v, head_dim, dtype=torch.bfloat16, device="cuda"
                    )
                    weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")
                    check(
                        x,
                        weight,
                        z_strided,
                        norm_before_gate=norm_before_gate,
                        activation=activation,
                        check_inverse=True,
                    )

        for z_2d in (
            torch.randn(129 * 12, 128, dtype=torch.bfloat16, device="cuda"),
            None,
        ):
            x = torch.randn(129 * 12, 128, dtype=torch.bfloat16, device="cuda") * 3.0
            weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
            check(x, weight, z_2d)

    @_requires_fp8
    def test_static_fp8_strided_gate_past_int32_offset(self):
        from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8

        torch.manual_seed(0)
        num_qk_heads, num_v_heads, head_dim = 16, 32, 128
        width = 2 * (num_qk_heads + num_v_heads) * head_dim
        tokens = 2**31 // width + 2
        required = tokens * (width + 2 * num_v_heads + 2 * num_v_heads * head_dim) * 2
        if torch.cuda.mem_get_info()[0] < required + (1 << 30):
            self.skipTest("Requires about 8 GiB of free GPU memory")
        qkvz = torch.randn(tokens, width, dtype=torch.bfloat16, device="cuda")
        ba = torch.randn(tokens, 2 * num_v_heads, dtype=torch.bfloat16, device="cuda")
        _, z, _, _ = qwen3_5_gdn_prefill_projection_views(
            qkvz, ba, num_qk_heads, num_v_heads, head_dim, head_dim
        )
        x = torch.randn(
            tokens * num_v_heads, head_dim, dtype=torch.bfloat16, device="cuda"
        )
        weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")
        scale = torch.tensor(0.05, dtype=torch.float32, device="cuda")
        actual = rms_norm_gated(
            x=x,
            weight=weight,
            bias=None,
            z=z,
            norm_before_gate=True,
            is_rms_norm=True,
            fp8_scale=scale,
        )
        n = 2048
        y_tail = rms_norm_gated(
            x=x[-n * num_v_heads :],
            weight=weight,
            bias=None,
            z=z[-n:],
            norm_before_gate=True,
            is_rms_norm=True,
        )
        expected, _ = static_quant_fp8(y_tail, scale, repeat_scale=False)
        self._assert_fp8_bit_exact(actual[-n * num_v_heads :], expected)

    @_requires_fp8
    def test_static_fp8_out_proj_graph(self):
        from sglang.srt.layers.quantization.fp8_utils import (
            apply_fp8_linear,
            apply_fp8_linear_bmm_flashinfer,
            flashinfer_per_tensor_fp8_supported,
        )
        from sglang.srt.layers.quantization.modelopt_quant import (
            ModelOptFp8Config,
            ModelOptFp8LinearMethod,
        )
        from sglang.srt.models.qwen3_5 import _static_fp8_input_scale

        torch.manual_seed(0)
        tokens, num_qk, num_v, head_dim, hidden = 129, 16, 48, 128, 5120
        qkv_dim = (2 * num_qk + num_v) * head_dim
        v_dim = num_v * head_dim

        qkvz = torch.randn(tokens, qkv_dim + v_dim, dtype=torch.bfloat16, device="cuda")
        ba = torch.randn(tokens, 2 * num_v, dtype=torch.bfloat16, device="cuda")
        _, z, _, _ = qwen3_5_gdn_prefill_projection_views(
            qkvz, ba, num_qk, num_v, head_dim, head_dim
        )
        x = torch.randn(tokens * num_v, head_dim, dtype=torch.bfloat16, device="cuda")
        norm_weight = torch.randn(head_dim, dtype=torch.bfloat16, device="cuda")

        method = ModelOptFp8LinearMethod(
            ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
        )
        linear = torch.nn.Module()
        linear.quant_method = method
        linear.orig_dtype = torch.bfloat16
        linear.weight = torch.nn.Parameter(
            torch.randn(hidden, v_dim, dtype=torch.bfloat16, device="cuda")
            .to(torch.float8_e4m3fn)
            .t(),
            requires_grad=False,
        )
        linear.weight_scale = torch.nn.Parameter(
            torch.tensor(0.05, dtype=torch.float32, device="cuda"),
            requires_grad=False,
        )
        linear.input_scale = torch.nn.Parameter(
            torch.tensor(0.0322265625, dtype=torch.float32, device="cuda"),
            requires_grad=False,
        )
        linear.use_flashinfer_bmm = method._can_use_flashinfer_bmm(linear)

        if not method.use_marlin:

            def input_scale(t=x, count=tokens):
                return _static_fp8_input_scale(linear, t, count)

            self.assertIs(input_scale(), linear.input_scale)
            self.assertIsNone(input_scale(x.half()))
            with mock.patch.object(
                linear,
                "input_scale",
                torch.nn.Parameter(linear.input_scale.expand(2), requires_grad=False),
            ):
                self.assertIsNone(input_scale())
            with mock.patch.object(method, "use_marlin", True):
                self.assertIsNone(input_scale())
            with mock.patch.object(method, "use_sm120_fp8", True):
                self.assertIsNone(input_scale(count=9))
                self.assertIs(input_scale(count=10), linear.input_scale)

        def norm(scale=None):
            return rms_norm_gated(
                x=x,
                weight=norm_weight,
                bias=None,
                z=z,
                is_rms_norm=True,
                fp8_scale=scale,
            ).view(tokens, v_dim)

        y_bf16 = norm()
        out_ref = method.apply(linear, y_bf16)

        with mock.patch(
            "sglang.srt.layers.quantization.fp8_utils.static_quant_fp8",
            side_effect=AssertionError("redundant static_quant_fp8 was called"),
        ):
            out_fused = method.apply(linear, norm(linear.input_scale))
        torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)

        linear_fn = (
            apply_fp8_linear_bmm_flashinfer
            if flashinfer_per_tensor_fp8_supported()
            else apply_fp8_linear
        )

        def project(values):
            return linear_fn(
                values,
                linear.weight,
                linear.weight_scale,
                linear.input_scale,
                pre_quant_output_dtype=torch.bfloat16,
            )

        project(norm(linear.input_scale))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = project(norm(linear.input_scale))

        x.normal_(0.0, 2.0)
        qkvz.normal_(0.0, 2.0)
        graph.replay()
        torch.testing.assert_close(captured, project(norm()), rtol=0, atol=0)


class TestGdnContracts(CustomTestCase):
    """Protect launch geometry and the split/chunk normalization contract."""

    def test_amd_grid_and_sequence_length_selectors(self):
        env_names = (
            "SGLANG_GDN_CHUNK_H_BV",
            "SGLANG_GDN_CHUNK_H_NUM_WARPS",
            "SGLANG_GDN_CHUNK_H_NUM_STAGES",
        )
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(chunk_delta_h, "_num_compute_units", return_value=256),
            mock.patch.object(chunk_delta_h, "GDN_CHUNK_H_BV", 32),
            mock.patch.object(chunk_delta_h, "GDN_CHUNK_H_NUM_WARPS", 4),
            mock.patch.object(chunk_delta_h, "GDN_CHUNK_H_NUM_STAGES", 2),
            mock.patch.object(chunk_delta_h, "_is_gfx950", return_value=True),
        ):
            for name in env_names:
                os.environ.pop(name, None)
            select = chunk_delta_h._select_chunk_h_config
            # (N, H, V, NT, is_varlen, device) -> (BV, num_warps, num_stages).
            # Qwen3.8-Flash-Next at TP1/TP2/TP8 and Qwen3.5-397B at TP2 / one
            # 16K chunk, a batch of four 2K chunks, short batches and a
            # non-varlen sequence.
            self.assertEqual(
                [
                    select(*args)
                    for args in (
                        (1, 48, 128, 256, True, 0),
                        (4, 48, 128, 128, True, 0),
                        (1, 24, 128, 256, True, 0),
                        (8, 6, 128, 32, True, 0),
                        (1, 32, 128, 256, True, 0),
                        (4, 32, 128, 128, True, 0),
                        (1, 32, 128, 31, False, 0),
                    )
                ],
                [
                    (32, 2, 3),
                    (64, 4, 2),
                    (16, 4, 3),
                    (32, 2, 2),
                    (16, 4, 3),
                    (64, 4, 3),
                    (16, 4, 2),
                ],
            )
            # Explicit overrides win on every target.
            os.environ.update(
                SGLANG_GDN_CHUNK_H_BV="64",
                SGLANG_GDN_CHUNK_H_NUM_WARPS="8",
                SGLANG_GDN_CHUNK_H_NUM_STAGES="1",
            )
            self.assertEqual(select(1, 48, 128, 256, True, 0), (64, 8, 1))
            for name in env_names:
                os.environ.pop(name)
            # Other targets (e.g. MI300 CI) keep the configured default, which
            # fits the long-prompt launch in 64 KiB LDS.
            with mock.patch.object(chunk_delta_h, "_is_gfx950", return_value=False):
                self.assertEqual(select(1, 32, 128, 256, True, 0), (32, 4, 2))
                self.assertEqual(select(4, 32, 128, 128, True, 0), (32, 4, 2))

    def _forwarded_norm_switch(self, **kwargs) -> bool:
        from sglang.srt.layers.attention.linear.kernels import gdn_triton

        with mock.patch.object(
            gdn_triton,
            "chunk_gated_delta_rule",
            side_effect=lambda **call: (call["use_qk_l2norm_in_kernel"], None),
        ):
            # extend records the Q/V head dims from their shapes.
            qv = torch.empty(1, 0, 1, 128)
            return gdn_triton.TritonGDNKernel().extend(
                qv,
                None,
                qv,
                None,
                None,
                ssm_states=None,
                cache_indices=None,
                query_start_loc=None,
                **kwargs,
            )[0]

    def test_norm_switch_defaults_on_and_forwards(self):
        self.assertTrue(self._forwarded_norm_switch())
        self.assertFalse(self._forwarded_norm_switch(use_qk_l2norm_in_kernel=False))

    def test_fused_prepare_dispatch_guards(self):
        from sglang.srt.layers.attention.linear import gdn_backend
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        fla_kernel = TritonGDNKernel()
        fla_kernel.uses_state_checkpoints = False

        def fused(kernel=fla_kernel, own_gates=False, strided=False, **over):
            # Qwen3.8-Flash-Next TP2: 8 Q/K heads, 24 V heads, head dim 128.
            heads = dict(num_q_heads=8, num_k_heads=8, num_v_heads=24)
            dims = dict(head_q_dim=128, head_k_dim=128, head_v_dim=128)
            layer = SimpleNamespace(**{**heads, **dims, **over})
            layer.q_dim = layer.num_q_heads * layer.head_q_dim
            layer.k_dim = layer.num_k_heads * layer.head_k_dim
            layer.v_dim = layer.num_v_heads * layer.head_v_dim
            return gdn_backend._use_fused_prefill_prepare(
                layer,
                kernel,
                own_prefill_gates=own_gates,
                strided_target_verify_qkv=strided,
            )

        gluon_kernel = TritonGDNKernel()
        gluon_kernel.uses_state_checkpoints = True

        self.assertTrue(fused())
        # The gfx950 Gluon prefill needs raw Q/K and the in-kernel norm.
        self.assertFalse(fused(kernel=gluon_kernel))
        self.assertFalse(fused(own_gates=True))
        self.assertFalse(fused(kernel=object()))
        self.assertFalse(fused(strided=True))
        # Flash-Next TP1: qkv_dim 10240 exceeds the fused split width.
        self.assertFalse(fused(num_q_heads=16, num_k_heads=16, num_v_heads=48))
        self.assertFalse(fused(num_q_heads=16))
        self.assertFalse(fused(head_q_dim=64))

    def test_chunk_o_tuning_only_on_gfx950(self):
        from sglang.kernels.ops.attention.fla import chunk_o

        q = k = torch.zeros(1, 64, 2, 128)
        v = torch.zeros(1, 64, 2, 128)
        h = torch.zeros(1, 1, 2, 128, 128)
        g = torch.zeros(1, 64, 2)

        def launch(gfx950, **kwargs):
            kernel = mock.MagicMock()
            with (
                mock.patch.object(chunk_o, "is_gfx95_supported", return_value=gfx950),
                mock.patch.object(chunk_o, "chunk_fwd_kernel_o", kernel),
                mock.patch.object(chunk_o.torch, "empty_like", wraps=torch.empty_like),
                mock.patch.object(chunk_o.torch, "zeros_like", wraps=torch.zeros_like),
            ):
                chunk_o.chunk_fwd_o(q, k, v, h, **kwargs)
                call = kernel.__getitem__.return_value.call_args.kwargs
                config = tuple(call[n] for n in ("BK", "BV", "num_warps", "num_stages"))
                return config, chunk_o.torch.empty_like.called

        upstream = ((128, 64, 4, 2), False)
        self.assertEqual(launch(True, g=g), ((64, 128, 2, 3), True))
        # Caller-built static chunk tables may leave padded tail rows unwritten.
        self.assertEqual(
            launch(True, g=g, chunk_indices=torch.zeros((1, 2), dtype=torch.long)),
            ((64, 128, 2, 3), False),
        )
        # MI300 and other targets keep the upstream launch and zero-filled output.
        self.assertEqual(launch(False, g=g), upstream)
        self.assertEqual(launch(True, g=None), upstream)


if __name__ == "__main__":
    unittest.main()
