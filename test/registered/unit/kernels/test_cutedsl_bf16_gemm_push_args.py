"""The CuTe DSL TGV GEMM's row push without a GPU: the kernel compiles, and
tgv_push_build / tgv_push_gemm check their arguments (every tactic runs in
test/registered/kernels/ops/gemm/test_cutedsl_bf16_gemm_push.py)."""

import os
import unittest
from unittest import mock

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute import experimental as cute_ext
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from flashinfer.gemm.kernels import tgv_gemm_cute_ext

from sglang.kernels.ops.gemm import cutedsl_bf16_gemm as tgv
from sglang.kernels.ops.gemm.tgv_row_push_kernel import TgvRowPushKernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

# FlashInfer's tactics sized for SM100 shared memory; the later ids need SM107's.
PUSH_TACTICS = list(range(29))

WORLD = 4


def _operand(leading):
    """A BF16 (L, d1, d2) operand with the unit stride on ``leading``."""
    shape = tuple(cute.sym_int32() for _ in range(3))
    stride = tuple(1 if i == leading else cute.sym_int64() for i in range(3))
    return make_fake_tensor(cutlass.BFloat16, shape, stride, assumed_align=32)


class TestRowPushKernel(CustomTestCase):
    def test_the_kernel_takes_no_bias_and_whole_packs_in_one_a_stage(self):
        for config in (
            dict(cta_m=64, cta_n=8, has_bias=True),
            dict(cta_m=36, cta_n=8),
            dict(cta_m=64, cta_n=256),
        ):
            with self.subTest(config), self.assertRaises(ValueError):
                TgvRowPushKernel(**config)

    def test_the_push_runs_every_sm100_tactic(self):
        tactics = range(tgv_gemm_cute_ext.get_tgv_cute_ext_tactic_num())
        accepted = [t for t in tactics if tgv.tgv_push_tactic(t) is not None]
        self.assertEqual(accepted, PUSH_TACTICS)
        with self.assertRaises(ValueError):
            tgv.tgv_push_tactic(len(tactics))

    def test_the_kernel_compiles_against_this_flashinfer(self):
        """The epilogue it replaces is a FlashInfer internal. One tactic of one CTA and
        one of two; the GPU test runs them all."""
        with mock.patch.dict(os.environ, {"CUTE_DSL_ARCH": "sm_100a"}):
            for tactic, two_ctas in ((0, False), (16, True)):
                with self.subTest(tactic=tactic):
                    cta_m, cta_n, stages, use_2cta = tgv_gemm_cute_ext._resolve_tactic(
                        tactic
                    )
                    self.assertEqual(use_2cta, two_ctas)
                    kernel = TgvRowPushKernel(
                        cta_m=cta_m,
                        cta_n=cta_n,
                        num_ab_stage=stages,
                        use_2cta=use_2cta,
                        use_pdl=True,
                    )
                    push = (
                        make_fake_tensor(
                            cutlass.Int64, (WORLD,), (1,), assumed_align=16
                        ),
                        cutlass.Int64(0),
                        cutlass.Int64(0),
                        cutlass.Int32(1),
                    )
                    compiled = cute_ext.compile(
                        tgv_gemm_cute_ext._bmm_no_bias,
                        kernel,
                        _operand(2),
                        _operand(1),
                        _operand(1),
                        make_fake_stream(),
                        push,
                    )
                    self.assertTrue(compiled.dump_to_object("row_push"))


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
        with self.assertRaises(ValueError):
            tgv.tgv_push_build(self.weight, 8, PUSH_TACTICS[-1] + 1, WORLD)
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
