import itertools
import unittest

import torch

from sglang.kernels.ops.quantization.int8_kernel import (
    per_token_group_quant_int8,
    per_token_quant_int8,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


def native_w8a8_per_token_matmul(A, B, As, Bs, output_dtype=torch.float16):
    """Matrix multiplication function that supports per-token input quantization and per-column weight quantization"""
    A = A.to(torch.float32)
    B = B.to(torch.float32)

    assert A.shape[-1] == B.shape[-1], "Dimension mismatch"
    assert B.ndim == 2 and B.is_contiguous(), "B must be a 2D contiguous tensor"

    # Reshape input
    M = A.numel() // A.shape[-1]
    B = B.t()  # Transpose weight matrix
    N, K = B.shape
    origin_C_shape = A.shape[:-1] + (K,)
    A = A.reshape(M, N)

    # As is per-token [M, 1], Bs is per-column [1, K]
    C = torch.matmul(A, B)  # [M, K]
    C = As * C * Bs.view(1, -1)  # Broadcast per-column scale

    return C.reshape(origin_C_shape).to(output_dtype)


def torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk):
    """This function performs fused moe with per-column int8 quantization using native torch."""

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    B, D = a.shape
    # Perform per-token quantization
    a_q, a_s = per_token_quant_int8(a)
    # Repeat tokens to match topk
    a_q = a_q.view(B, -1, D).repeat(1, topk, 1).reshape(-1, D)
    # Also repeat the scale
    a_s = a_s.view(B, -1, 1).repeat(1, topk, 1).reshape(-1, 1)  # [B*topk, 1]

    out = torch.zeros(B * topk, w2.shape[1], dtype=a.dtype, device=a.device)

    # Calculate routing
    score = torch.softmax(score, dim=-1, dtype=torch.float32)
    topk_weight, topk_ids = torch.topk(score, topk)
    topk_weight = topk_weight.view(-1)
    topk_ids = topk_ids.view(-1)
    # Process each expert
    for i in range(w1.shape[0]):
        mask = topk_ids == i
        if mask.sum():
            # First MLP layer: note that a_s is now per-token
            inter_out = native_w8a8_per_token_matmul(
                a_q[mask], w1[i], a_s[mask], w1_s[i], output_dtype=a.dtype
            )
            # Activation function
            act_out = SiluAndMul().forward_native(inter_out)
            # Quantize activation output with per-token
            act_out_q, act_out_s = per_token_quant_int8(act_out)

            # Second MLP layer
            out[mask] = native_w8a8_per_token_matmul(
                act_out_q, w2[i], act_out_s, w2_s[i], output_dtype=a.dtype
            )
    # Apply routing weights and sum
    return (
        out.view(B, -1, w2.shape[1]) * topk_weight.view(B, -1, 1).to(out.dtype)
    ).sum(dim=1)


class TestW8A8Int8FusedMoE(CustomTestCase):
    DTYPES = [torch.half, torch.bfloat16]
    M = [1, 33]
    N = [128, 1024]
    K = [256, 4096]
    E = [8]
    TOP_KS = [2, 6]
    BLOCK_SIZE = [[64, 64], [64, 128], [128, 64], [128, 128]]
    BLOCK_SIZE = [[128, 128]]
    SEEDS = [0]

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        torch.set_default_device("cuda")

    def _w8a8_int8_fused_moe(self, M, N, K, E, topk, block_size, dtype, seed):
        torch.manual_seed(seed)
        # Initialize int8 quantization parameters
        factor_for_scale = 1e-2
        int8_max = 127
        int8_min = -128

        # Input tensor
        # M * K
        a = torch.randn((M, K), dtype=dtype) / 10

        # Generate int8 weights
        w1_fp32 = (torch.rand((E, 2 * N, K), dtype=torch.float32) - 0.5) * 2
        w1 = (w1_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        w2_fp32 = (torch.rand((E, K, N), dtype=torch.float32) - 0.5) * 2
        w2 = (w2_fp32 * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)

        # Generate scale for each column (per-column quantization)
        w1_s = torch.rand(E, 2 * N, device=w1_fp32.device) * factor_for_scale
        w2_s = torch.rand(E, K, device=w2_fp32.device) * factor_for_scale
        score = torch.randn((M, E), dtype=dtype)

        with torch.inference_mode():
            ref_out = torch_w8a8_per_column_moe(a, w1, w2, w1_s, w2_s, score, topk)
            topk_output = select_experts(
                hidden_states=a,
                router_logits=score,
                topk_config=TopKConfig(top_k=topk, renormalize=False),
            )
            out = fused_moe(
                a,
                w1,
                w2,
                topk_output,
                use_fp8_w8a8=False,  # Not using fp8
                use_int8_w8a16=False,  # Not using int8-w8a16
                use_int8_w8a8=True,  # Using int8-w8a8
                per_channel_quant=True,
                w1_scale=w1_s,
                w2_scale=w2_s,
                block_shape=None,  # Not using block quantization
            )

        # Check results
        self.assertTrue(
            torch.mean(torch.abs(out.to(torch.float32) - ref_out.to(torch.float32)))
            / torch.mean(torch.abs(ref_out.to(torch.float32)))
            < 0.05
        )

    def test_w8a8_int8_fused_moe(self):
        for params in itertools.product(
            self.M,
            self.N,
            self.K,
            self.E,
            self.TOP_KS,
            self.BLOCK_SIZE,
            self.DTYPES,
            self.SEEDS,
        ):
            with self.subTest(
                M=params[0],
                N=params[1],
                K=params[2],
                E=params[3],
                topk=params[4],
                block_size=params[5],
                dtype=params[6],
                seed=params[7],
            ):
                self._w8a8_int8_fused_moe(*params)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestPerTokenQuantInt8(CustomTestCase):
    def test_flattened_rows(self):
        """A singleton dimension with stride 1 must not make token rows overlap."""
        rows = torch.tensor([[127.0, 2, -3, 0], [4, -254, 6, 8]], device="cuda")
        x = rows.as_strided((2, 1, 4), (4, 1, 1))
        self.assertTrue(x.is_contiguous())
        for tokens in (x, rows[0]):
            for cal_sum in (False, True):
                with self.subTest(shape=tokens.shape, cal_sum=cal_sum):
                    scales = tokens.abs().amax(dim=-1, keepdim=True) / 127
                    expected = ((tokens / scales).round().to(torch.int8), scales)
                    if cal_sum:
                        expected += (tokens.sum(dim=-1),)
                    torch.testing.assert_close(
                        per_token_quant_int8(tokens, cal_sum=cal_sum), expected
                    )


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestInt8QuantLargeInputOffsets(CustomTestCase):
    """Row offsets of the int8 quant kernels must not wrap at 2^31 elements."""

    ROWS = 83890
    COLS = 25600  # ROWS * COLS is just past 2^31 elements (fp16: 4.3 GB)

    @classmethod
    def setUpClass(cls):
        assert cls.ROWS * cls.COLS > 2**31
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 10 * 2**30:
            raise unittest.SkipTest("needs about 10 GB of free GPU memory")
        # Row r holds the constant value r % 100 + 1, so the per-row scale is
        # value / 127 and a row far past 2^31 elements must quantize exactly like
        # the early row with the same value, whatever the rounding of the kernel.
        cls.values = (torch.arange(cls.ROWS, device="cuda") % 100 + 1).half()
        cls.x = cls.values[:, None].expand(cls.ROWS, cls.COLS).contiguous()
        cls.expected_scales = cls.values.float() / 127
        tail = torch.arange(cls.ROWS - 16, cls.ROWS, device="cuda")
        cls.tail_rows, cls.twin_rows = tail, tail % 100

    @classmethod
    def tearDownClass(cls):
        for name in ("x", "values", "expected_scales", "tail_rows", "twin_rows"):
            if hasattr(cls, name):
                delattr(cls, name)
        torch.cuda.empty_cache()

    def _check_tail_matches_twin_rows(self, x_q, scales):
        torch.testing.assert_close(scales.view(-1), self.expected_scales)
        # Rows r and r % 100 hold the same value; the last rows sit past 2^31
        # elements, the twin rows well before it.
        self.assertTrue(bool((x_q[self.tail_rows] == x_q[self.twin_rows]).all()))

    def test_per_token_quant_int8(self):
        x_q, scales = per_token_quant_int8(self.x)
        self._check_tail_matches_twin_rows(x_q, scales)

    def test_per_token_group_quant_int8(self):
        x_q, scales = per_token_group_quant_int8(self.x, group_size=self.COLS)
        self._check_tail_matches_twin_rows(x_q, scales)


if __name__ == "__main__":
    unittest.main(verbosity=2)
