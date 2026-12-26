import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla import l2norm
from sglang.kernels.ops.attention.fla.l2norm import (
    gdn_prefill_qkv_prepare_fwd,
    l2norm_fwd,
)
from sglang.kernels.ops.attention.fla.layernorm_gated import (
    RMSNorm,
    _layer_norm_fwd,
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

    def test_flashinfer_prepare_normalizes_adjacent_q_k_planes_in_one_launch(self):
        # The split prefill conv writes q, k and v as planes of one buffer.
        sizes = [
            self.TOKENS * self.NUM_QK_HEADS * self.HEAD_DIM,
            self.TOKENS * self.NUM_QK_HEADS * self.HEAD_DIM,
            self.TOKENS * self.NUM_V_HEADS * self.HEAD_DIM,
        ]
        buffer = torch.randn(sum(sizes), dtype=torch.bfloat16, device="cuda")
        q, k, v = (
            plane.view(self.TOKENS, -1, self.HEAD_DIM) for plane in buffer.split(sizes)
        )

        with patch.object(l2norm, "l2norm_fwd", wraps=l2norm.l2norm_fwd) as launch:
            q_out, k_out, v_out = gdn_prefill_qkv_prepare_fwd(q, k, v, qk_planes=True)
            self.assertEqual(launch.call_count, 1)
            launch.reset_mock()
            gdn_prefill_qkv_prepare_fwd(q, k, v)
            self.assertEqual(launch.call_count, 2)

        self.assertIs(v_out, v)
        torch.testing.assert_close(q_out, l2norm_fwd(q), rtol=0, atol=0)
        torch.testing.assert_close(k_out, l2norm_fwd(k), rtol=0, atol=0)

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


if __name__ == "__main__":
    unittest.main()
