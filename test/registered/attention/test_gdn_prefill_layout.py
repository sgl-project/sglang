import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla.l2norm import (
    gdn_prefill_qkv_prepare_fwd,
    l2norm_fwd,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import (
    RMSNorm,
    rms_norm_gated,
)
from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkv_split_gdn_prefill,
    qwen3_5_gdn_prefill_projection_views,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import CAUSAL_CONV1D_FWD_BLOCK_M
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=16, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=16, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestGdnPrefillLayout(unittest.TestCase):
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

    def _assert_fp8_bit_exact(self, actual: torch.Tensor, expected: torch.Tensor):
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertEqual(expected.dtype, torch.float8_e4m3fn)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        )

    @unittest.skipIf(
        not is_cuda() or torch.cuda.get_device_capability() < (8, 9),
        "Static FP8 gated RMSNorm requires CUDA SM89+",
    )
    def test_strided_gate_static_fp8_matches_two_step_reference(self):
        from sglang.kernels.ops.quantization.fp8_kernel import static_quant_fp8

        torch.manual_seed(0)
        scale = torch.tensor(0.0322265625, dtype=torch.float32, device="cuda")

        # Short tails, chunk boundaries, and Qwen3.8-27B 48x128 non-contiguous views.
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

                    actual = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z,
                        eps=1e-6,
                        norm_before_gate=True,
                        is_rms_norm=True,
                        activation="swish",
                        fp8_scale=scale,
                    )
                    if tokens == 0:
                        self.assertEqual(actual.shape, (0, head_dim))
                        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
                        continue
                    y_ref = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z,
                        eps=1e-6,
                        norm_before_gate=True,
                        is_rms_norm=True,
                        activation="swish",
                    )
                    expected, _ = static_quant_fp8(
                        y_ref.reshape(tokens, v_dim), scale, repeat_scale=False
                    )
                    self._assert_fp8_bit_exact(actual.reshape(tokens, v_dim), expected)

        # Arbitrary non-contiguous head strides, activations, norm_before_gate, inv_scale, and 2D/None gate.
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
                    y_ref = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z_strided,
                        eps=1e-6,
                        norm_before_gate=norm_before_gate,
                        is_rms_norm=True,
                        activation=activation,
                    )
                    expected, _ = static_quant_fp8(y_ref, scale, repeat_scale=False)
                    actual = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z_strided,
                        eps=1e-6,
                        norm_before_gate=norm_before_gate,
                        is_rms_norm=True,
                        activation=activation,
                        fp8_scale=scale,
                    )
                    self._assert_fp8_bit_exact(actual, expected)

                    inv_scale = (1.0 / scale).contiguous()
                    actual_inv = rms_norm_gated(
                        x=x,
                        weight=weight,
                        bias=None,
                        z=z_strided,
                        eps=1e-6,
                        norm_before_gate=norm_before_gate,
                        is_rms_norm=True,
                        activation=activation,
                        fp8_scale=inv_scale,
                        inv_scale=True,
                    )
                    self._assert_fp8_bit_exact(actual_inv, expected)

        # 2D contiguous z path (used in decode/verify) and z=None.
        for z_2d in (
            torch.randn(129 * 12, 128, dtype=torch.bfloat16, device="cuda"),
            None,
        ):
            x = torch.randn(129 * 12, 128, dtype=torch.bfloat16, device="cuda") * 3.0
            weight = torch.randn(128, dtype=torch.bfloat16, device="cuda")
            y_ref = rms_norm_gated(
                x=x, weight=weight, bias=None, z=z_2d, eps=1e-6, is_rms_norm=True
            )
            expected, _ = static_quant_fp8(y_ref, scale, repeat_scale=False)
            actual = rms_norm_gated(
                x=x,
                weight=weight,
                bias=None,
                z=z_2d,
                eps=1e-6,
                is_rms_norm=True,
                fp8_scale=scale,
            )
            self._assert_fp8_bit_exact(actual, expected)

    @unittest.skipIf(
        not is_cuda() or torch.cuda.get_device_capability() < (8, 9),
        "Static FP8 gated RMSNorm requires CUDA SM89+",
    )
    def test_strided_gate_static_fp8_rows_past_int32_offset(self):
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

    @unittest.skipIf(
        not is_cuda() or torch.cuda.get_device_capability() < (8, 9),
        "Static FP8 gated RMSNorm requires CUDA SM89+",
    )
    def test_strided_gate_static_fp8_cuda_graph_and_out_proj_integration(self):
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

        # Build a ModelOpt static per-tensor FP8 linear module mirroring GDN out_proj.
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

        # Eligibility checks for _static_fp8_input_scale.
        if not method.use_marlin:
            resolved = _static_fp8_input_scale(linear, x, tokens)
            self.assertIs(resolved, linear.input_scale)

            # Wrong activation dtype -> ineligible.
            self.assertIsNone(
                _static_fp8_input_scale(linear, x.to(torch.float16), tokens)
            )
            # Non-scalar scale -> ineligible.
            bad_linear = SimpleNamespace(
                quant_method=method,
                orig_dtype=torch.bfloat16,
                input_scale=torch.ones(2, dtype=torch.float32, device="cuda"),
            )
            self.assertIsNone(_static_fp8_input_scale(bad_linear, x, tokens))
            # Marlin -> ineligible.
            marlin_method = ModelOptFp8LinearMethod(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
            )
            marlin_method.use_marlin = True
            marlin_method.use_sm120_fp8 = False
            marlin_linear = SimpleNamespace(
                quant_method=marlin_method,
                orig_dtype=torch.bfloat16,
                input_scale=linear.input_scale,
            )
            self.assertIsNone(_static_fp8_input_scale(marlin_linear, x, tokens))
            # SM120 small-M -> ineligible so small-M GEMV/KDA path stays untouched.
            sm120_method = ModelOptFp8LinearMethod(
                ModelOptFp8Config(is_checkpoint_fp8_serialized=True)
            )
            sm120_method.use_marlin = False
            sm120_method.use_sm120_fp8 = True
            sm120_linear = SimpleNamespace(
                quant_method=sm120_method,
                orig_dtype=torch.bfloat16,
                input_scale=linear.input_scale,
            )
            self.assertIsNone(_static_fp8_input_scale(sm120_linear, x, 8))
            self.assertIs(
                _static_fp8_input_scale(sm120_linear, x, 128), linear.input_scale
            )

        # Verify fused path skips static_quant_fp8 in out_proj and matches BF16 output bit-exact.
        y_bf16 = rms_norm_gated(
            x=x, weight=norm_weight, bias=None, z=z, eps=1e-6, is_rms_norm=True
        ).reshape(tokens, v_dim)
        out_ref = method.apply(linear, y_bf16)

        with mock.patch(
            "sglang.srt.layers.quantization.fp8_utils.static_quant_fp8",
            side_effect=AssertionError("redundant static_quant_fp8 was called"),
        ):
            q_fused = rms_norm_gated(
                x=x,
                weight=norm_weight,
                bias=None,
                z=z,
                eps=1e-6,
                is_rms_norm=True,
                fp8_scale=linear.input_scale,
            ).reshape(tokens, v_dim)
            out_fused = method.apply(linear, q_fused)
        self.assertTrue(torch.equal(out_fused, out_ref))

        # CUDA Graph capture and replay with in-place input mutation.
        linear_fn = (
            apply_fp8_linear_bmm_flashinfer
            if flashinfer_per_tensor_fp8_supported()
            else apply_fp8_linear
        )
        # Warmup before capture
        _ = rms_norm_gated(
            x=x,
            weight=norm_weight,
            bias=None,
            z=z,
            eps=1e-6,
            is_rms_norm=True,
            fp8_scale=linear.input_scale,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_cg = rms_norm_gated(
                x=x,
                weight=norm_weight,
                bias=None,
                z=z,
                eps=1e-6,
                is_rms_norm=True,
                fp8_scale=linear.input_scale,
            ).reshape(tokens, v_dim)
            out_cg = linear_fn(
                q_cg,
                linear.weight,
                linear.weight_scale,
                linear.input_scale,
                pre_quant_output_dtype=torch.bfloat16,
            )

        x.normal_(0.0, 2.0)
        qkvz.normal_(0.0, 2.0)
        graph.replay()
        torch.cuda.synchronize()

        y_ref2 = rms_norm_gated(
            x=x, weight=norm_weight, bias=None, z=z, eps=1e-6, is_rms_norm=True
        ).reshape(tokens, v_dim)
        out_ref2 = linear_fn(
            y_ref2,
            linear.weight,
            linear.weight_scale,
            linear.input_scale,
            pre_quant_output_dtype=torch.bfloat16,
        )
        self.assertTrue(torch.equal(out_cg, out_ref2))


if __name__ == "__main__":
    unittest.main()
