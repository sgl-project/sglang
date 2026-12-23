import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner import deep_gemm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestDeepGemmMaskedSwiglu(CustomTestCase):
    def test_dequantized_expert_block_shape(self):
        """A 32-wide checkpoint can have 128-wide FP8 blocks at execution."""
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        method = SimpleNamespace(
            block_quant=True,
            quant_config=SimpleNamespace(weight_block_size=[32, 32]),
            weight_block_size=[128, 128],
            w2_weight_block_size=None,
            is_fp4_expert=False,
            dequant_fp4_to_fp8=True,
            use_mxfp8=False,
        )
        layer = SimpleNamespace(
            w13_weight=torch.empty(4, 4608, 5120, device="meta"),
            w2_weight=torch.empty(4, 5120, 2304, device="meta"),
            w13_weight_scale_inv=torch.empty(4, 36, 40, device="meta"),
            w2_weight_scale_inv=torch.empty(4, 40, 18, device="meta"),
        )
        info = Fp8MoEMethod.get_deep_gemm_quant_info(method, layer)
        self.assertEqual(info.block_shape, [128, 128])
        self.assertEqual(info.w2_weight.size(-1) // info.block_shape[1], 18)

    def test_fp32_groups(self):
        """18 FP32 groups fill whole warps but not whole UE8M0 packs."""
        counts = torch.tensor([0, 16, 1, 9], device="cuda", dtype=torch.int32)
        valid = torch.arange(16, device="cuda") < counts[:, None]
        torch.manual_seed(17)
        with patch.object(deep_gemm.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False):
            for d in (2304, 2048, 2816):
                with self.subTest(d=d):
                    x = torch.randn(4, 16, 2 * d, device="cuda").bfloat16() * 5
                    q, scales = deep_gemm._varlen_deep_gemm_silu_mul_quant(
                        x, counts, group_size=128, topk=2, swiglu_limit=10.0
                    )
                    gate, up = x[valid].float().chunk(2, dim=-1)
                    ref = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(
                        -10, 10
                    )
                    ref = ref.view(-1, d // 128, 128)
                    sf = ref.abs().amax(-1).clamp_min(1e-10) / 448
                    torch.testing.assert_close(scales[valid], sf, rtol=1e-5, atol=1e-9)
                    expected = (ref / sf.unsqueeze(-1)).to(q.dtype).flatten(1)
                    mismatch = q.view(torch.uint8)[valid] != expected.view(torch.uint8)
                    self.assertLess(mismatch.float().mean().item(), 1e-4)

    def test_mn_major_graph_replay(self):
        """Replaying with different active experts must preserve scale indexing."""
        wrapper = deep_gemm.deep_gemm_wrapper
        x = torch.randn(4, 32, 4608, device="cuda", dtype=torch.bfloat16)
        counts = torch.zeros(4, device="cuda", dtype=torch.int32)

        def run(tma):
            with patch.object(wrapper, "DEEPGEMM_NEED_TMA_ALIGNED_SCALES", tma):
                return deep_gemm._varlen_deep_gemm_silu_mul_quant(
                    x, counts, group_size=128, topk=4, swiglu_limit=10.0
                )

        with patch.object(wrapper, "DEEPGEMM_SCALE_UE8M0", False):
            run(True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                q, sf = run(True)
            self.assertEqual(sf.stride(), (18 * 32, 1, 32))
            for rows in ([0, 0, 0, 0], [32, 0, 1, 17], [0, 32, 0, 0], [32] * 4):
                counts.copy_(torch.tensor(rows, device="cuda", dtype=torch.int32))
                sf.fill_(-1)
                graph.replay()
                ref_q, ref_sf = run(False)
                valid = torch.arange(32, device="cuda") < counts[:, None]
                self.assertTrue((sf[~valid] == -1).all().item())
                self.assertTrue(torch.equal(sf[valid], ref_sf[valid]))
                self.assertTrue(
                    torch.equal(
                        q.view(torch.uint8)[valid], ref_q.view(torch.uint8)[valid]
                    )
                )

    def test_layout_eligibility(self):
        config = SimpleNamespace(swiglu_limit=10.0, num_local_experts=48)
        quant = SimpleNamespace(block_shape=(128, 128))
        for packed, d, supported in (
            (False, 2304, True),
            (True, 2304, False),
            (False, 2176, False),  # partial warp
            (True, 2048, True),
        ):
            config.intermediate_size_per_partition = d
            with patch.object(
                deep_gemm.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", packed
            ):
                reason = deep_gemm._masked_activation_unsupported_reason(config, quant)
                self.assertEqual(reason is None, supported, (packed, d, reason))


if __name__ == "__main__":
    unittest.main()
