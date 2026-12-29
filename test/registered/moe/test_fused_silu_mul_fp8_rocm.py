"""aiter `fused_clamp_act_mul` (limit 0) feeding the block-FP8 down_proj must match SiluAndMul
plus the linear's own group quant, in both scale layouts the producer emits."""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(is_hip(), "aiter fused silu-mul fp8 path is ROCm-only")
class TestFusedSiluMulFp8(CustomTestCase):
    def test_down_proj_matches_unfused(self):
        from aiter import dtypes
        from aiter.ops.shuffle import shuffle_weight
        from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul

        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.quantization import fp8_utils as fu

        if not fu.use_aiter():
            raise unittest.SkipTest("needs SGLANG_USE_AITER=1")
        torch.manual_seed(0)
        act = SiluAndMul()
        for n, i in ((6144, 1536), (6144, 2048)):
            w = (torch.randn(n, i, device="cuda") * 0.05).to(dtypes.fp8)
            ws = torch.rand(n // 128, i // 128, device="cuda") * 0.01 + 0.005
            if fu._use_aiter_bpreshuffle_gfx95:
                w = shuffle_weight(w, (16, 16))
                w.is_shuffled = True
            for m in (1, 2, 5, 16):
                gu = (torch.randn(m, 2 * i, device="cuda") * 2).to(torch.bfloat16)
                ref = fu.aiter_w8a8_block_fp8_linear(act(gu), w, [128, 128], ws)
                emit = fu.emit_transposed_bpreshuffle_scale(
                    m, on_bpreshuffle_gfx95=fu._use_aiter_bpreshuffle_gfx95
                )
                q, s = fused_clamp_act_mul(
                    gu,
                    swiglu_limit=0,
                    activation="silu",
                    dtype_quant=dtypes.fp8,
                    transpose_scale=emit,
                )
                if emit:
                    s = fu.view_aiter_fused_rms_transposed_fp8_scale(s)
                elif fu._use_aiter_bpreshuffle_gfx95:
                    s = fu.materialize_bpreshuffle_fp8_scale(s)
                out = fu.aiter_w8a8_block_fp8_linear(
                    q, w, [128, 128], ws, input_scale=s
                )
                rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
                self.assertLess(rel, 3e-2, f"n={n} i={i} m={m} rel={rel}")


if __name__ == "__main__":
    unittest.main()
