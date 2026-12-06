"""The gfx950 packed-FP32 op_sel rewrite must keep VOP3P semantics: a packed op computes
lo = op(src_i[op_sel[i]]) and hi = op(src_i[op_sel_hi[i]]) with neg_lo / neg_hi per source.
It keeps the op packed by swapping the multiplicands when that is valid, splits it otherwise,
and leaves every encoding gfx950 supports unchanged."""

import unittest

from sglang.kernels.jit.utils.gfx950_pk_f32_opsel import (
    count_invalid,
    rewrite_asm,
    rewrite_line,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGfx950PkF32OpselRewrite(CustomTestCase):
    def test_fma_op_sel_on_src1_is_commuted(self):
        lines, action = rewrite_line(
            "\tv_pk_fma_f32 v[10:11], v[2:3], v[4:5], v[10:11] op_sel:[0,1,0] "
            "neg_lo:[1,0,0]"
        )
        self.assertEqual(action, "commuted")
        self.assertEqual(
            lines,
            [
                "\tv_pk_fma_f32 v[10:11], v[4:5], v[2:3], v[10:11] op_sel:[1,0,0] "
                "neg_lo:[0,1,0]"
            ],
        )
        self.assertEqual(count_invalid(lines[0]), 0)

    def test_add_and_mul_are_commuted(self):
        for op in ("v_pk_add_f32", "v_pk_mul_f32"):
            with self.subTest(op=op):
                self.assertEqual(
                    rewrite_line(
                        f"\t{op} v[0:1], v[2:3], v[4:5] op_sel:[0,1] op_sel_hi:[1,0]"
                    ),
                    (
                        [f"\t{op} v[0:1], v[4:5], v[2:3] op_sel:[1,0] op_sel_hi:[0,1]"],
                        "commuted",
                    ),
                )

    def test_op_sel_on_the_addend_is_split(self):
        lines, action = rewrite_line(
            "\tv_pk_fma_f32 v[0:1], s[4:5], v[6:7], v[8:9] op_sel:[0,0,1] "
            "op_sel_hi:[0,1,1] neg_lo:[1,0,0] neg_hi:[0,0,1]"
        )
        self.assertEqual(action, "split")
        self.assertEqual(
            lines, ["\tv_fma_f32 v0, -s4, v6, v9", "\tv_fma_f32 v1, s4, v7, -v9"]
        )

    def test_split_writes_the_aliased_half_last(self):
        # The high half reads v0, which the low half writes.
        lines, action = rewrite_line(
            "\tv_pk_fma_f32 v[0:1], v[0:1], v[4:5], v[6:7] op_sel:[0,0,1] "
            "op_sel_hi:[0,1,1]"
        )
        self.assertEqual(action, "split")
        self.assertEqual(
            lines, ["\tv_fma_f32 v1, v0, v5, v7", "\tv_fma_f32 v0, v0, v4, v7"]
        )

    def test_left_when_neither_commute_nor_split_applies(self):
        # Both multiplicands need OP_SEL_0 and each half reads the register the other writes.
        line = (
            "\tv_pk_fma_f32 v[0:1], v[0:1], v[0:1], v[4:5] op_sel:[1,1,0] "
            "op_sel_hi:[0,0,1]"
        )
        self.assertEqual(rewrite_line(line), ([line], "left"))

    def test_supported_encodings_are_untouched(self):
        asm = "\n".join(
            [
                "\tv_pk_fma_f32 v[0:1], v[2:3], v[4:5], v[6:7] op_sel:[1,0,0] "
                "op_sel_hi:[0,1,1]",
                "\tv_pk_mul_f32 v[0:1], v[2:3], v[4:5] op_sel:[1,0] op_sel_hi:[0,1]",
                "\tv_pk_add_f32 v[0:1], s[2:3], v[4:5] op_sel:[0,1]",
                "\tv_fma_f32 v0, v1, v2, v3",
            ]
        )
        self.assertEqual(count_invalid(asm), 0)
        self.assertEqual(
            rewrite_asm(asm), (asm, {"split": 0, "commuted": 0, "left": 0})
        )


if __name__ == "__main__":
    unittest.main()
