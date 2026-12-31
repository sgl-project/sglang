"""gfx950 picks the tuned launch for Inkling-2 target verify; other GPUs keep the stock one."""

import unittest

from sglang.kernels.ops.attention.inkling2_attn_hip import _verify_launch
from sglang.kernels.ops.attention.inkling2_attn_prologue import (
    REL_WORKERS,
    _prologue_launch,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=16, suite="base-a-test-cpu")


class TestInkling2VerifyLaunch(CustomTestCase):
    def test_verify_gfx950(self):
        # window layer: 16 splits, 16x16 MFMA, 2-warp combine
        self.assertEqual(
            _verify_launch(128, 8, 1, True),
            (16, 32, {"matrix_instr_nonkdim": 16}, {"num_warps": 2}),
        )
        # global layer, not small: 32 splits, same kernel options
        self.assertEqual(
            _verify_launch(-1, 8, 1, True),
            (32, 32, {"matrix_instr_nonkdim": 16}, {"num_warps": 2}),
        )

    def test_verify_small_batch_unchanged_on_gfx950(self):
        self.assertEqual(_verify_launch(-1, 4, 1, True), (128, 64, {}, {}))

    def test_verify_other_gpus_stock(self):
        for window, batch in ((128, 8), (-1, 8)):
            self.assertEqual(_verify_launch(window, batch, 1, False), (32, 32, {}, {}))
        self.assertEqual(_verify_launch(-1, 4, 1, False), (128, 64, {}, {}))

    def test_prologue(self):
        self.assertEqual(_prologue_launch(True, True, True), (2, 1))
        for args in ((True, True, False), (True, False, True), (False, True, True)):
            self.assertEqual(_prologue_launch(*args), (REL_WORKERS, 4))


if __name__ == "__main__":
    unittest.main()
