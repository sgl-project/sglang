import time
import unittest

import torch

from sglang.kernels.ops.speculative.dspark import dspark_draft_model
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

# DeepSeek-V4-Flash-DSpark: 3 stages, each wkv 4096 -> 512, fp8 e4m3 [128, 128] blocks.
HIDDEN, HEAD_DIM, NUM_STAGES = 4096, 512, 3
# Decode commits up to bs * dspark_block_size rows: bs 8, block 5.
DECODE_ROWS = 40
# Arbitrary margin for timing noise when the dispatch runs the per-stage path itself.
MIN_SPEEDUP_OVER_PER_STAGE = 0.9


def _bf16_wkv_linears():
    linears = []
    for _ in range(NUM_STAGES):
        linear = ReplicatedLinear(
            HIDDEN, HEAD_DIM, bias=False, params_dtype=torch.bfloat16
        ).to("xpu")
        with torch.no_grad():
            linear.weight.normal_(0, 0.02)
        linears.append(linear)
    return linears


def _fp8_block_wkv_linears():
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    linears = []
    for stage in range(NUM_STAGES):
        linear = ReplicatedLinear(
            HIDDEN,
            HEAD_DIM,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=f"stages.{stage}.wkv",
        ).to("xpu")
        with torch.no_grad():
            weight = torch.randn(HEAD_DIM, HIDDEN, device="xpu") * 0.5
            linear.weight.copy_(weight.to(torch.float8_e4m3fn))
            scale = torch.rand(linear.weight_scale_inv.shape, device="xpu") * 0.01
            linear.weight_scale_inv.copy_(scale + 0.001)
        linear.quant_method.process_weights_after_loading(linear)
        linears.append(linear)
    return linears


def _best_seconds_per_call(fns, *, warmup_s=1.0, iters=100, repeats=7):
    deadline = time.perf_counter() + warmup_s
    while time.perf_counter() < deadline:
        for fn in fns:
            fn()
        torch.xpu.synchronize()
    best = [float("inf")] * len(fns)
    for _ in range(repeats):
        for i, fn in enumerate(fns):
            tic = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.xpu.synchronize()
            best[i] = min(best[i], (time.perf_counter() - tic) / iters)
    return best


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDSparkCommitKvProjXPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # The stacked weight is cached by id(wkv_linears[0]); the linears stay alive
        # on the class so no id is reused within this file.
        dspark_draft_model._STACKED_WEIGHT_CACHE.clear()
        torch.manual_seed(0)
        cls.wkv_linears = {
            "bf16": _bf16_wkv_linears(),
            "fp8-block": _fp8_block_wkv_linears(),
        }

    def test_stacked_matches_per_stage(self):
        """The stacked GEMM equals the per-stage projections for both weight formats;
        stacking changes the GEMM's N and tiling, so they agree to bf16 rounding."""
        for name, linears in self.wkv_linears.items():
            for rows in (5, DECODE_ROWS, 512):
                with self.subTest(weights=name, rows=rows):
                    x = torch.randn(rows, HIDDEN, device="xpu", dtype=torch.bfloat16)
                    ref = CommitKvProj.torch(main_x=x, wkv_linears=linears)
                    got = CommitKvProj.execute(main_x=x, wkv_linears=linears)
                    self.assertEqual(len(got), NUM_STAGES)
                    for r, g in zip(ref, got):
                        self.assertEqual(g.shape, (rows, HEAD_DIM))
                        self.assertTrue(g.is_contiguous())
                        bound = 1e-2 * r.float().abs().max().item()
                        diff = (g.float() - r.float()).abs().max().item()
                        self.assertLessEqual(diff, bound)

    def test_decode_commit_is_not_slower_than_per_stage(self):
        """The commit-KV projection runs every decode step; the dispatched route must
        not be slower than the per-stage projections, as the stacked W8A8 GEMM was
        once the stages ran weight-only FP8 GEMMs."""
        linears = self.wkv_linears["fp8-block"]
        x = torch.randn(DECODE_ROWS, HIDDEN, device="xpu", dtype=torch.bfloat16)

        dispatched, per_stage = _best_seconds_per_call(
            [
                lambda: CommitKvProj.execute(main_x=x, wkv_linears=linears),
                lambda: CommitKvProj.torch(main_x=x, wkv_linears=linears),
            ]
        )

        self.assertGreaterEqual(
            per_stage / dispatched,
            MIN_SPEEDUP_OVER_PER_STAGE,
            f"{dispatched * 1e6:.1f} us per call vs per-stage {per_stage * 1e6:.1f} us",
        )


if __name__ == "__main__":
    unittest.main()
