"""The CuTe DSL TGV GEMM's push_rows option without a GPU: the kernel's
construction, the tactics the push can run, and the argument checks of
tgv_push_build / tgv_push_gemm (the bitwise check is
test/registered/kernels/ops/gemm/test_cutedsl_bf16_gemm_push.py)."""

import unittest
from unittest import mock

import cutlass
import torch

from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as tgv
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The tactics whose 8-feature packs and BF16 staging tile fit beside the stages
# in an SM100 CTA's shared memory: all but 9 (64x64, 7 stages) and 24 (64x128
# 2-CTA, 7 stages).
PUSH_TACTICS = [t for t in range(29) if t not in (9, 24)]

WORLD = 4


def _accepted():
    return [
        t
        for t in range(len(tgv._TGV_CUTE_EXT_TACTIC_CONFIGS))
        if tgv.tgv_push_tactic(t) is not None
    ]


class TestPushRowsKernel(CustomTestCase):
    def test_push_rows_takes_no_bias_a_bf16_output_and_whole_packs(self):
        with self.assertRaises(ValueError):
            tgv.TgvGemmCuteExtKernel(push_rows=True, has_bias=True)
        with self.assertRaises(ValueError):
            tgv.TgvGemmCuteExtKernel(push_rows=True, out_dtype=cutlass.Float32)
        with self.assertRaises(ValueError):
            tgv.TgvGemmCuteExtKernel(push_rows=True, cta_m=36)
        tgv.TgvGemmCuteExtKernel(push_rows=True, use_2cta=True, cta_m=64, cta_n=16)

    def test_the_stock_kernel_is_unchanged_and_the_push_is_named(self):
        stock = tgv.TgvGemmCuteExtKernel(cta_m=64, cta_n=8)
        self.assertFalse(stock.push_rows)
        self.assertEqual(
            repr(stock), "TgvGemmCuteExtKernel_cta64x8x128_2cta0_pdl0_bias0_outbfloat16"
        )
        push = tgv.TgvGemmCuteExtKernel(cta_m=64, cta_n=8, push_rows=True)
        self.assertEqual(repr(push), repr(stock) + "_push1")

    def test_the_push_runs_the_tactics_whose_staging_tile_fits(self):
        self.assertEqual(_accepted(), PUSH_TACTICS)
        for t in PUSH_TACTICS:
            self.assertEqual(tgv.tgv_push_tactic(t), t)
        with self.assertRaises(ValueError):
            tgv.tgv_push_tactic(len(tgv._TGV_CUTE_EXT_TACTIC_CONFIGS))


class TestPushBuildAndLaunchArguments(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.tactic = PUSH_TACTICS[0]
        self.weight = torch.zeros(64, 128, dtype=torch.bfloat16)

    def test_build_refuses_capture_a_rejected_tactic_and_a_bad_weight(self):
        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with self.assertRaises(RuntimeError):
                tgv.tgv_push_build(self.weight, 8, self.tactic, WORLD)
        rejected = [
            t
            for t in range(len(tgv._TGV_CUTE_EXT_TACTIC_CONFIGS))
            if t not in PUSH_TACTICS
        ]
        for t in rejected:
            with self.assertRaises(ValueError):
                tgv.tgv_push_build(self.weight, 8, t, WORLD)
        for weight in (self.weight.float(), self.weight.t(), self.weight[0]):
            with self.assertRaises(ValueError):
                tgv.tgv_push_build(weight, 8, self.tactic, WORLD)
        with self.assertRaises(ValueError):
            tgv.tgv_push_build(self.weight, 0, self.tactic, WORLD)
        self.assertEqual(tgv._TGV_PUSH_COMPILE_CACHE, {})

    def _launch(self, x=None, weight=None, out=None, **overrides):
        m = 8
        weight = self.weight if weight is None else weight
        x = torch.zeros(m, weight.shape[1], dtype=torch.bfloat16) if x is None else x
        out = (
            torch.zeros(x.shape[0], weight.shape[0], dtype=torch.bfloat16)
            if out is None
            else out
        )
        kwargs = dict(
            tactic=self.tactic,
            owner_bases=torch.zeros(WORLD, dtype=torch.int64),
            epoch_ptr=0,
            # a slot holds m / WORLD rows of n BF16 values
            phase_stride=WORLD * (m // WORLD) * weight.shape[0] * 2,
            shard_rows=m // WORLD,
        )
        kwargs.update(overrides)
        tgv.tgv_push_gemm(x, weight, out, **kwargs)

    def test_launch_checks_its_arguments_before_the_build(self):
        bad = [
            dict(shard_rows=3),  # 8 rows are not 4 owners x 3 rows
            dict(phase_stride=WORLD * 100),  # a slot too small for 2 rows of 64
            dict(phase_stride=WORLD * 1024 + 1),  # not world slots
            dict(owner_bases=torch.zeros(WORLD, dtype=torch.int32)),
            dict(x=torch.zeros(128, 8, dtype=torch.bfloat16).t()),  # not row-major
            dict(weight=torch.zeros(60, 128, dtype=torch.bfloat16)),  # n % 8
            dict(x=torch.zeros(8, 128)),  # not BF16
        ]
        for overrides in bad:
            with self.subTest(**{k: str(v)[:40] for k, v in overrides.items()}):
                with self.assertRaises(ValueError):
                    self._launch(**overrides)

    def test_launch_refuses_a_call_that_was_not_built(self):
        with self.assertRaises(RuntimeError):
            self._launch()


if __name__ == "__main__":
    unittest.main()
