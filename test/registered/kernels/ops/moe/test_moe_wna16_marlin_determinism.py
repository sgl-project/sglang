"""Regression test: moe_wna16_marlin_gemm must be bitwise deterministic.

The Marlin K loop splits a K row across blocks when the grid is larger than the
number of (n-tile, par_id) tiles. The fetch issued in the next pipe iteration
refills the stage slot the previous iteration just read, and the only block-wide
barrier sat after that fetch, so a warp that finished the k pair early could
overwrite weights a lagging warp was still reading. The result was a different
output on almost every launch of the same input.

Each test repeats one fixed call many times, with an unrelated launch in between
to perturb the warp schedule, and requires bitwise identical results.
"""

import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import get_scalar_type
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_moe_permute_scales,
    moe_awq_to_marlin_zero_points,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")

GROUP_SIZE = 128
NUM_BITS = 4
PACK = 32 // NUM_BITS
REPEATS = 50


def _rand(shape, dtype, device):
    if dtype == torch.int32:
        return torch.randint(0, 2**31 - 1, shape, dtype=dtype, device=device)
    return (torch.rand(shape, device=device) * 0.05 + 0.01).to(dtype)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
@unittest.skipIf(
    torch.cuda.get_device_capability() < (8, 0), "Marlin needs sm80 or newer"
)
class TestMoeWna16MarlinDeterminism(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.device = "cuda"

    def _build(self, num_experts, size_k, size_n, top_k):
        # Imported here: the module pulls in sglang.kernels, which cycles with
        # this test's top-level imports during collection.
        from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
            gptq_marlin_moe_repack,
        )

        dev = self.device
        w13_q = _rand((num_experts, size_k // PACK, 2 * size_n), torch.int32, dev)
        w13_z = _rand(
            (num_experts, size_k // GROUP_SIZE, 2 * size_n // PACK), torch.int32, dev
        )
        scales = torch.rand((num_experts, size_k // GROUP_SIZE, 2 * size_n), device=dev)
        empty = torch.empty((num_experts, 0), dtype=torch.int32, device=dev)
        w13 = gptq_marlin_moe_repack(w13_q, empty, size_k, 2 * size_n, NUM_BITS)
        permuted = marlin_moe_permute_scales(
            (scales * 0.02).to(torch.bfloat16), size_k, 2 * size_n, GROUP_SIZE
        ).contiguous()
        zeros = moe_awq_to_marlin_zero_points(
            w13_z, size_k // GROUP_SIZE, 2 * size_n, NUM_BITS
        )
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.weights = (w13, permuted, zeros, top_k)
        self.workspace = torch.zeros(sms * 4, dtype=torch.int32, device=dev)
        self.scalar_type = get_scalar_type(NUM_BITS, True, permuted, None)
        self.num_experts = num_experts
        self.size_k = size_k
        self.size_n = 2 * size_n

    def _make_input(self, tokens, seed):
        dev = self.device
        gen = torch.Generator(device=dev).manual_seed(seed)
        logits = torch.randn((tokens, self.num_experts), device=dev, generator=gen)
        topk_weights, topk_ids = torch.topk(logits, self.weights[3], dim=-1)
        hidden = (
            torch.randn((tokens, self.size_k), device=dev, generator=gen) * 0.1
        ).to(torch.bfloat16)
        block_size = 16
        sorted_ids, expert_ids, num_padded = moe_align_block_size(
            topk_ids.to(torch.int32),
            block_size,
            self.num_experts,
            return_inactive_prefix_count=True,
        )
        return {
            "hidden": hidden,
            "topk_weights": topk_weights.float().contiguous(),
            "sorted_ids": sorted_ids,
            "expert_ids": expert_ids,
            "num_padded": num_padded,
            "block_size": block_size,
        }

    def _run(self, args):
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm

        w13, scales, zeros, top_k = self.weights
        return moe_wna16_marlin_gemm(
            args["hidden"],
            None,
            w13,
            None,
            scales,
            None,
            zeros,
            None,
            None,
            self.workspace,
            args["sorted_ids"],
            args["expert_ids"],
            args["num_padded"],
            args["topk_weights"],
            moe_block_size=args["block_size"],
            top_k=top_k,
            mul_topk_weights=False,
            is_ep=False,
            b_q_type=self.scalar_type,
            size_m=args["hidden"].shape[0],
            size_n=self.size_n,
            size_k=self.size_k,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
            expert_ids_are_sorted=True,
            has_inactive_prefix_count=True,
        )

    def _assert_repeatable(self, num_experts, size_k, size_n, top_k, tokens=64):
        self._build(num_experts, size_k, size_n, top_k)
        probe = self._make_input(tokens, 12345)
        # A different batch size and routing between the probes perturbs the
        # warp schedule of the next launch.
        other = self._make_input(80, 7001)

        expected = self._run(probe).clone()
        torch.cuda.synchronize()
        mismatched = 0
        for _ in range(REPEATS):
            self._run(other)
            got = self._run(probe)
            torch.cuda.synchronize()
            if not torch.equal(got, expected):
                mismatched += 1
        self.assertEqual(
            mismatched,
            0,
            f"{mismatched}/{REPEATS} launches of the same input differed "
            f"(E={num_experts}, K={size_k}, N={size_n}, topk={top_k})",
        )

    def test_split_k_shape_is_deterministic(self):
        # grid > (n-tile x par_id) tiles: the K row is split across blocks, which
        # is the configuration that used to differ on every launch.
        self._assert_repeatable(num_experts=32, size_k=1024, size_n=256, top_k=4)

    def test_second_split_k_shape_is_deterministic(self):
        self._assert_repeatable(num_experts=8, size_k=4096, size_n=256, top_k=2)


if __name__ == "__main__":
    unittest.main()
