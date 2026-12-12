"""Tests for DCP LSE combine kernels.

Covers:
1. Triton LSE combine kernel correctness vs CPU reference (base-e and base-2)
2. Various DCP world sizes (N=1,2,4,8)
3. Edge cases: single shard, dominant LSE, equal LSE
4. return_lse mode
5. dcp_a2a_lse_reduce with pre-allocated CUDA graph buffers
"""

import unittest
from unittest.mock import MagicMock

import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-large-amd")


class TestLSECombineTritonVsCPU(CustomTestCase):
    """Test Triton LSE combine kernel against CPU reference."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for Triton kernel tests")
        cls.device = "cuda"

    def _run_combine_test(
        self, N, B, H_local, D, is_base_e, dtype=torch.bfloat16, atol=1e-2
    ):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
        from sglang.test.kernels.dcp import lse_weighted_combine_cpu

        torch.manual_seed(42)

        partial_outputs = torch.randn(N, B, H_local, D, device=self.device, dtype=dtype)
        if is_base_e:
            partial_lses = torch.randn(
                N, B, H_local, device=self.device, dtype=torch.float32
            )
        else:
            partial_lses = (
                torch.randn(N, B, H_local, device=self.device, dtype=torch.float32)
                * 5.0
            )

        cpu_result = lse_weighted_combine_cpu(
            partial_outputs.cpu(),
            partial_lses.cpu(),
            is_lse_base_on_e=is_base_e,
        )

        triton_result, _ = dcp_lse_combine_triton(
            partial_outputs,
            partial_lses,
            is_lse_base_on_e=is_base_e,
            return_lse=False,
        )

        torch.testing.assert_close(
            triton_result.float().cpu(),
            cpu_result.float(),
            atol=atol,
            rtol=1e-2,
        )

    def test_n2_base_e(self):
        self._run_combine_test(N=2, B=4, H_local=8, D=64, is_base_e=True)

    def test_n2_base_2(self):
        self._run_combine_test(N=2, B=4, H_local=8, D=64, is_base_e=False)

    def test_n4_base_e(self):
        self._run_combine_test(N=4, B=8, H_local=16, D=128, is_base_e=True)

    def test_n4_base_2(self):
        self._run_combine_test(N=4, B=8, H_local=16, D=128, is_base_e=False)

    def test_n8_base_e(self):
        self._run_combine_test(N=8, B=4, H_local=8, D=128, is_base_e=True)

    def test_n8_base_2(self):
        self._run_combine_test(N=8, B=4, H_local=8, D=512, is_base_e=False)

    def test_n2_large_batch(self):
        self._run_combine_test(N=2, B=64, H_local=16, D=128, is_base_e=False)

    def test_n4_large_head_dim(self):
        self._run_combine_test(N=4, B=8, H_local=8, D=512, is_base_e=True)

    def test_flashmla_natural_log_lse_correction(self):
        """Natural-log LSEs log(2), log(8) give an 8/10 local weight."""
        from sglang.kernels.ops.attention.dcp_kernels import correct_attn_out

        local_output = torch.tensor(
            [[[10.0]]], device=self.device, dtype=torch.bfloat16
        )
        lses = torch.log(torch.tensor([[[2.0]], [[8.0]]], device=self.device))
        corrected, _ = correct_attn_out(
            local_output,
            lses,
            cp_rank=1,
            ctx=None,
            new_output=torch.empty((1, 1, 1), device=self.device),
            is_lse_base_on_e=True,
        )

        torch.testing.assert_close(
            corrected.cpu(), torch.tensor([[[8.0]]]), atol=1e-5, rtol=1e-5
        )


class TestLSECombineSingleShard(CustomTestCase):
    """N=1 should return input unchanged."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = "cuda"

    def test_single_shard(self):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        N, B, H_local, D = 1, 4, 8, 64
        partial_outputs = torch.randn(
            N, B, H_local, D, device=self.device, dtype=torch.bfloat16
        )
        partial_lses = torch.randn(
            N, B, H_local, device=self.device, dtype=torch.float32
        )

        triton_result, _ = dcp_lse_combine_triton(
            partial_outputs, partial_lses, is_lse_base_on_e=True
        )

        torch.testing.assert_close(
            triton_result.float().cpu(),
            partial_outputs.squeeze(0).float().cpu(),
            atol=1e-3,
            rtol=1e-3,
        )


class TestLSECombineReturnLSE(CustomTestCase):
    """Verify return_lse=True produces valid global LSE."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = "cuda"

    def test_return_lse(self):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        N, B, H_local, D = 2, 4, 8, 64
        partial_outputs = torch.randn(
            N, B, H_local, D, device=self.device, dtype=torch.bfloat16
        )
        partial_lses = torch.randn(
            N, B, H_local, device=self.device, dtype=torch.float32
        )

        triton_result, triton_lse = dcp_lse_combine_triton(
            partial_outputs, partial_lses, is_lse_base_on_e=True, return_lse=True
        )

        self.assertIsNotNone(triton_lse)
        self.assertEqual(triton_lse.shape, (B, H_local))
        self.assertFalse(torch.isnan(triton_lse).any())

    def test_return_lse_non_contiguous_recv_lse(self):
        """Non-contiguous (transposed or head-sliced) recv_lse must write out_lse
        using out_lse's own strides rather than recv_lse's strides."""
        import math

        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        torch.manual_seed(7)
        N, B, H_local, D = 2, 4, 8, 64
        partial_outputs = torch.randn(
            N, B, H_local, D, device=self.device, dtype=torch.bfloat16
        )

        # Transposed layout [N, H_local, B] -> [N, B, H_local]
        transposed_lse = torch.randn(
            N, H_local, B, device=self.device, dtype=torch.float32
        ).transpose(1, 2)
        # Head-sliced layout with stride(1) > H_local (would write OOB if misused)
        padded_lse = torch.randn(
            N, B, H_local + 8, device=self.device, dtype=torch.float32
        )
        sliced_lse = padded_lse[:, :, :H_local]

        for name, lse_view in (("transposed", transposed_lse), ("sliced", sliced_lse)):
            self.assertFalse(lse_view.is_contiguous())
            for is_base_e in (True, False):
                with self.subTest(layout=name, is_base_e=is_base_e):
                    ref_out, ref_lse = dcp_lse_combine_triton(
                        partial_outputs,
                        lse_view.contiguous(),
                        is_lse_base_on_e=is_base_e,
                        return_lse=True,
                    )
                    got_out, got_lse = dcp_lse_combine_triton(
                        partial_outputs,
                        lse_view,
                        is_lse_base_on_e=is_base_e,
                        return_lse=True,
                    )
                    expected_lse = (
                        torch.logsumexp(lse_view.float().cpu(), dim=0)
                        if is_base_e
                        else torch.logsumexp(
                            lse_view.float().cpu() * math.log(2.0), dim=0
                        )
                        / math.log(2.0)
                    )
                    torch.testing.assert_close(
                        got_out.float().cpu(),
                        ref_out.float().cpu(),
                        atol=1e-5,
                        rtol=1e-5,
                    )
                    torch.testing.assert_close(
                        got_lse.cpu(), ref_lse.cpu(), atol=1e-5, rtol=1e-5
                    )
                    torch.testing.assert_close(
                        got_lse.cpu(), expected_lse, atol=1e-4, rtol=1e-4
                    )


class TestLSECombineEdgeCases(CustomTestCase):
    """Test edge cases for LSE combine."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = "cuda"

    def test_all_empty_rows_stay_zero(self):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        outputs = torch.ones(2, 2, 4, 64, device=self.device, dtype=torch.bfloat16)
        lses = torch.zeros(2, 2, 4, device=self.device)
        lses[:, 1] = -torch.inf
        combined, _ = dcp_lse_combine_triton(outputs, lses, is_lse_base_on_e=False)
        self.assertTrue((combined[0] == 1).all())
        self.assertTrue((combined[1] == 0).all())

    def test_one_shard_dominant(self):
        """One shard has much larger LSE -- output should be close to that shard."""
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
        from sglang.test.kernels.dcp import lse_weighted_combine_cpu

        N, B, H_local, D = 2, 1, 1, 64
        partial_outputs = torch.randn(
            N, B, H_local, D, device=self.device, dtype=torch.bfloat16
        )
        partial_lses = torch.tensor(
            [[[100.0]], [[-100.0]]], device=self.device, dtype=torch.float32
        )

        triton_result, _ = dcp_lse_combine_triton(
            partial_outputs, partial_lses, is_lse_base_on_e=True
        )
        cpu_result = lse_weighted_combine_cpu(
            partial_outputs.cpu(), partial_lses.cpu(), is_lse_base_on_e=True
        )

        torch.testing.assert_close(
            triton_result.float().cpu(), cpu_result.float(), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            triton_result.float().cpu(),
            partial_outputs[0].float().cpu(),
            atol=1e-2,
            rtol=1e-2,
        )

    def test_equal_lse(self):
        """Equal LSE across shards -- output should be mean of outputs."""
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        N, B, H_local, D = 2, 1, 1, 64
        partial_outputs = torch.randn(
            N, B, H_local, D, device=self.device, dtype=torch.bfloat16
        )
        partial_lses = torch.tensor(
            [[[5.0]], [[5.0]]], device=self.device, dtype=torch.float32
        )

        triton_result, _ = dcp_lse_combine_triton(
            partial_outputs, partial_lses, is_lse_base_on_e=True
        )
        expected = partial_outputs.float().mean(dim=0)

        torch.testing.assert_close(
            triton_result.float().cpu(), expected.cpu(), atol=1e-2, rtol=1e-2
        )

    def test_empty_shard_with_nan_output_does_not_poison(self):
        """An empty/invalid shard (-inf, NaN, or +inf LSE) with NaN/Inf partial
        output must contribute 0."""
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        for is_base_e in (True, False):
            with self.subTest(is_base_e=is_base_e):
                outputs = torch.ones(
                    2, 5, 4, 64, device=self.device, dtype=torch.bfloat16
                )
                outputs[0, 0] = 2.5
                outputs[1, 0] = float("nan")  # -inf LSE with NaN output
                outputs[1, 1] = float("inf")  # -inf LSE with Inf output
                outputs[0, 2] = 3.0
                outputs[1, 2] = float("nan")  # NaN LSE with NaN output
                outputs[0, 3] = 4.0
                outputs[1, 3] = float("inf")  # +inf LSE with Inf output
                outputs[:, 4] = float("nan")  # all shards empty

                lses = torch.zeros(2, 5, 4, device=self.device, dtype=torch.float32)
                lses[1, 0] = float("-inf")
                lses[1, 1] = float("-inf")
                lses[1, 2] = float("nan")
                lses[1, 3] = float("inf")
                lses[:, 4] = float("-inf")

                combined, combined_lse = dcp_lse_combine_triton(
                    outputs, lses, is_lse_base_on_e=is_base_e, return_lse=True
                )
                self.assertTrue((combined[0] == 2.5).all())
                self.assertTrue((combined[1] == 1.0).all())
                self.assertTrue((combined[2] == 3.0).all())
                self.assertTrue((combined[3] == 4.0).all())
                self.assertTrue((combined[4] == 0.0).all())
                for row in range(4):
                    self.assertTrue(
                        torch.allclose(
                            combined_lse[row], torch.zeros_like(combined_lse[row])
                        )
                    )
                self.assertTrue(torch.isneginf(combined_lse[4]).all())

    def test_non_power_of_two_head_dim_and_strided_output(self):
        """dcp_lse_combine_triton must support non-power-of-two HEAD_DIM,
        non-unit D stride, and zero-sized dimensions."""
        import math

        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton
        from sglang.test.kernels.dcp import lse_weighted_combine_cpu

        torch.manual_seed(19)
        for N, D, is_base_e, stride_d in (
            (2, 80, True, 1),
            (3, 192, False, 1),
            (4, 96, True, 2),
        ):
            with self.subTest(N=N, D=D, is_base_e=is_base_e, stride_d=stride_d):
                B, H_local = 3, 4
                base_outputs = torch.randn(
                    N, B, H_local, D * stride_d, device=self.device, dtype=torch.bfloat16
                )
                partial_outputs = base_outputs[..., ::stride_d]
                partial_lses = torch.randn(
                    N, B, H_local, device=self.device, dtype=torch.float32
                )
                expected = lse_weighted_combine_cpu(
                    partial_outputs.cpu(), partial_lses.cpu(), is_lse_base_on_e=is_base_e
                )
                expected_lse = (
                    torch.logsumexp(partial_lses.float().cpu(), dim=0)
                    if is_base_e
                    else torch.logsumexp(
                        partial_lses.float().cpu() * math.log(2.0), dim=0
                    )
                    / math.log(2.0)
                )
                got_out, got_lse = dcp_lse_combine_triton(
                    partial_outputs,
                    partial_lses,
                    is_lse_base_on_e=is_base_e,
                    return_lse=True,
                )
                torch.testing.assert_close(
                    got_out.float().cpu(), expected.float(), atol=1e-2, rtol=1e-2
                )
                torch.testing.assert_close(
                    got_lse.cpu(), expected_lse, atol=1e-4, rtol=1e-4
                )

        # Zero-sized N, B, H_local, D edge cases
        for shape in ((0, 2, 4, 64), (2, 0, 4, 64), (2, 2, 0, 64), (2, 2, 4, 0)):
            N, B, H_local, D = shape
            with self.subTest(zero_shape=shape):
                out_in = torch.empty(
                    N, B, H_local, D, device=self.device, dtype=torch.bfloat16
                )
                lse_in = torch.zeros(
                    N, B, H_local, device=self.device, dtype=torch.float32
                )
                got_out, got_lse = dcp_lse_combine_triton(
                    out_in, lse_in, is_lse_base_on_e=True, return_lse=True
                )
                self.assertEqual(got_out.shape, (B, H_local, D))
                self.assertEqual(got_lse.shape, (B, H_local))
                if N == 0:
                    self.assertTrue((got_out == 0).all())
                    self.assertTrue(torch.isneginf(got_lse).all())
                elif D == 0:
                    torch.testing.assert_close(
                        got_lse.cpu(),
                        torch.logsumexp(lse_in.cpu(), dim=0),
                        atol=1e-4,
                        rtol=1e-4,
                    )


class TestLSEBaseByBackend(CustomTestCase):
    """Which attention backends report LSE in natural log."""

    def test_natural_log_lse_backends(self):
        from sglang.srt.layers.dcp.layout import is_mla_dcp_lse_base_on_e

        self.assertTrue(is_mla_dcp_lse_base_on_e("flashmla"))
        self.assertTrue(is_mla_dcp_lse_base_on_e("cutedsl_mla"))
        self.assertTrue(is_mla_dcp_lse_base_on_e("fa3"))
        self.assertFalse(is_mla_dcp_lse_base_on_e("flashinfer_mla"))
        self.assertFalse(is_mla_dcp_lse_base_on_e("trtllm_mla"))
        self.assertFalse(is_mla_dcp_lse_base_on_e(None))


class TestDCPA2AReduceWithCUDAGraphBuffers(CustomTestCase):
    """Test dcp_a2a_lse_reduce with pre-allocated CUDA graph buffers."""

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required")
        cls.device = "cuda"

    def _make_mock_group(self, world_size):
        group = MagicMock()
        group.world_size = world_size

        def identity_a2a(output, input_):
            output.copy_(input_)

        group.all_to_all_single = MagicMock(side_effect=identity_a2a)
        return group

    def _make_cuda_graph_buffers(self, N, max_bs, H_per_rank, D, lpd=2):
        """Create fused CUDA graph buffers matching dcp_a2a_lse_reduce API."""
        return {
            "send_combined": torch.empty(
                N, max_bs, H_per_rank, D + lpd, dtype=torch.bfloat16, device=self.device
            ),
            "recv_combined": torch.empty(
                N, max_bs, H_per_rank, D + lpd, dtype=torch.bfloat16, device=self.device
            ),
            "send_lse": torch.empty(
                N, max_bs, H_per_rank, dtype=torch.float32, device=self.device
            ),
            "recv_lse": torch.empty(
                N, max_bs, H_per_rank, dtype=torch.float32, device=self.device
            ),
        }

    def test_cuda_graph_buffers_same_as_dynamic(self):
        from sglang.srt.layers.dcp import dcp_a2a_lse_reduce

        torch.manual_seed(123)
        N, B, H_per_rank, D = 2, 4, 8, 128
        H = H_per_rank * N
        max_bs = 16

        group = self._make_mock_group(N)

        attn_out = torch.randn(B, H, D, device=self.device, dtype=torch.bfloat16)
        attn_lse = torch.randn(B, H, device=self.device, dtype=torch.float32)

        result_dynamic = dcp_a2a_lse_reduce(
            attn_out.clone(), attn_lse.clone(), group, is_lse_base_on_e=True
        )

        cuda_graph_buffers = self._make_cuda_graph_buffers(N, max_bs, H_per_rank, D)

        result_graph = dcp_a2a_lse_reduce(
            attn_out.clone(),
            attn_lse.clone(),
            group,
            is_lse_base_on_e=True,
            cuda_graph_buffers=cuda_graph_buffers,
        )

        torch.testing.assert_close(
            result_graph.float().cpu(),
            result_dynamic.float().cpu(),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_cuda_graph_buffers_partial_batch(self):
        """Buffer max_bs > actual B -- should correctly slice."""
        from sglang.srt.layers.dcp import dcp_a2a_lse_reduce

        torch.manual_seed(789)
        N, B, H_per_rank, D = 2, 3, 8, 128
        H = H_per_rank * N
        max_bs = 32

        group = self._make_mock_group(N)

        attn_out = torch.randn(B, H, D, device=self.device, dtype=torch.bfloat16)
        attn_lse = torch.randn(B, H, device=self.device, dtype=torch.float32)

        cuda_graph_buffers = self._make_cuda_graph_buffers(N, max_bs, H_per_rank, D)

        result = dcp_a2a_lse_reduce(
            attn_out,
            attn_lse,
            group,
            is_lse_base_on_e=True,
            cuda_graph_buffers=cuda_graph_buffers,
        )

        self.assertEqual(result.shape, (B, H_per_rank, D))
        self.assertFalse(torch.isnan(result).any())

    def test_pack_matches_the_copy_formulation_it_replaces(self):
        from sglang.kernels.ops.attention.dcp_kernels import (
            _lse_pack_dim,
            dcp_pack_a2a_send,
        )

        for N, B, H_per_rank, D, dtype in (
            (2, 4, 8, 128, torch.bfloat16),
            (4, 3, 2, 64, torch.float16),
            (8, 1, 12, 512, torch.bfloat16),
        ):
            with self.subTest(N=N, B=B, H_per_rank=H_per_rank, D=D, dtype=dtype):
                H = H_per_rank * N
                lpd = _lse_pack_dim(dtype)
                max_bs = B + 5
                out = torch.randn(B, H, D, device=self.device, dtype=dtype)
                lse = torch.randn(B, H, device=self.device, dtype=torch.float32)

                got = torch.zeros(
                    N, max_bs, H_per_rank, D + lpd, dtype=dtype, device=self.device
                )
                dcp_pack_a2a_send(
                    out,
                    lse,
                    got[:, :, :, :D],
                    got.view(torch.float32)[:, :, :, D // lpd],
                )

                want = torch.zeros_like(got)
                want[:, :B, :, :D] = out.view(B, N, H_per_rank, D).permute(1, 0, 2, 3)
                want[:, :B, :, D:] = (
                    lse.view(B, N, H_per_rank)
                    .permute(1, 0, 2)
                    .contiguous()
                    .view(dtype)
                    .view(N, B, H_per_rank, lpd)
                )
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), want.view(torch.uint8))
                )

                lane = got.view(torch.float32)[:, :B, :, D // lpd]
                self.assertTrue(
                    torch.equal(lane, lse.view(B, N, H_per_rank).permute(1, 0, 2))
                )

    def test_pack_strided_partials(self):
        """Partials sliced out of a head-padded kernel output pack without a
        contiguous copy."""
        from sglang.kernels.ops.attention.dcp_kernels import dcp_pack_a2a_send

        N, B, H_per_rank, D, H_pad = 8, 3, 12, 512, 128
        H = H_per_rank * N
        out_pad = torch.randn(B, 1, H_pad, D, device=self.device, dtype=torch.bfloat16)
        lse_pad = torch.randn(B, H_pad, 1, device=self.device, dtype=torch.float32)
        out = out_pad[:, :, :H].view(B, H, D)
        lse = lse_pad.view(B, H_pad)[:, :H]
        self.assertFalse(out.is_contiguous() or lse.is_contiguous())

        partial_o = torch.empty(
            B, H_per_rank, N, D, dtype=torch.bfloat16, device=self.device
        )
        stats = torch.empty(B, H_per_rank, N, device=self.device, dtype=torch.float32)
        dcp_pack_a2a_send(
            out, lse, partial_o.permute(2, 0, 1, 3), stats.permute(2, 0, 1)
        )

        self.assertTrue(
            torch.equal(partial_o, out.view(B, N, H_per_rank, D).permute(0, 2, 1, 3))
        )
        self.assertTrue(torch.equal(stats, lse.view(B, N, H_per_rank).permute(0, 2, 1)))

    def test_pack_serves_the_split_peer_inside_layout(self):
        from sglang.kernels.ops.attention.dcp_kernels import dcp_pack_a2a_send

        for N, B, H_per_rank, D in ((2, 4, 8, 128), (4, 1, 16, 512)):
            with self.subTest(N=N, B=B, H_per_rank=H_per_rank, D=D):
                H = H_per_rank * N
                out = torch.randn(B, H, D, device=self.device, dtype=torch.bfloat16)
                lse = torch.randn(B, H, device=self.device, dtype=torch.float32)

                partial_o = torch.empty(
                    B, H_per_rank, N, D, dtype=torch.bfloat16, device=self.device
                )
                stats = torch.zeros(
                    B, H_per_rank, N, 2, dtype=torch.float32, device=self.device
                )
                dcp_pack_a2a_send(
                    out,
                    lse,
                    partial_o.permute(2, 0, 1, 3),
                    stats[..., 0].permute(2, 0, 1),
                )

                want_o = out.view(B, N, H_per_rank, D).permute(0, 2, 1, 3)
                want_lse = lse.view(B, N, H_per_rank).permute(0, 2, 1)
                self.assertTrue(
                    torch.equal(
                        partial_o.view(torch.uint8),
                        want_o.contiguous().view(torch.uint8),
                    )
                )
                self.assertTrue(torch.equal(stats[..., 0], want_lse))
                self.assertTrue(
                    torch.equal(stats[..., 1], torch.zeros_like(stats[..., 1]))
                )

    def test_buffers_have_fixed_data_ptrs(self):
        """Pre-allocated buffer data_ptr must not change -- required for graph replay."""
        from sglang.srt.layers.dcp import dcp_a2a_lse_reduce

        N, B, H_per_rank, D = 2, 4, 8, 64
        H = H_per_rank * N
        max_bs = 16

        group = self._make_mock_group(N)

        buffers = self._make_cuda_graph_buffers(N, max_bs, H_per_rank, D)
        send_ptr = buffers["send_combined"].data_ptr()
        recv_ptr = buffers["recv_combined"].data_ptr()

        attn_out = torch.randn(B, H, D, device=self.device, dtype=torch.bfloat16)
        attn_lse = torch.randn(B, H, device=self.device, dtype=torch.float32)

        dcp_a2a_lse_reduce(
            attn_out,
            attn_lse,
            group,
            is_lse_base_on_e=True,
            cuda_graph_buffers=buffers,
        )

        self.assertEqual(buffers["send_combined"].data_ptr(), send_ptr)
        self.assertEqual(buffers["recv_combined"].data_ptr(), recv_ptr)


if __name__ == "__main__":
    unittest.main()
