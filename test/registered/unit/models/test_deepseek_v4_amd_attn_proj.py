"""CPU checks for the gfx950 DeepSeek-V4 attention projection GEMMs: the route tables leave
uncovered rows to the stock path, and the load hook binds only the checked shapes."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm import dsv4_wqkv_a_gfx950 as wqkv_a
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.models.deepseek_common.amd import deepseek_v4_attn_proj_gfx950 as glue
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


class TestRouteTables(CustomTestCase):
    def test_wqkv_a_routes(self):
        self.assertEqual(wqkv_a._route(1)[0], "fused")
        self.assertEqual(wqkv_a._route(77)[0], "fused")
        self.assertEqual(wqkv_a._route(113)[0], "splitk")
        self.assertEqual(wqkv_a._route(257)[0], "asm")
        self.assertEqual(wqkv_a._route(2048)[0], "asm")
        for m in (78, 112, 330, 801, 1344, 1600, 2049, 8192):
            self.assertIsNone(wqkv_a._route(m)[0], m)

    def test_wqkv_a_route_ranges_do_not_overlap(self):
        spans = sorted(
            [(lo, hi) for lo, hi, _ in wqkv_a.FUSED_ROUTES + wqkv_a.SPLITK_ROUTES]
            + [(lo, hi) for lo, hi, _, _ in wqkv_a.ASM_ROUTES]
        )
        for (_, hi), (lo, _) in zip(spans, spans[1:]):
            self.assertLess(hi, lo)

    def test_wqkv_a_rejects_other_shapes(self):
        x = torch.zeros(4, wqkv_a.K, dtype=torch.bfloat16)
        w = torch.zeros(wqkv_a.N, wqkv_a.K, dtype=FP8)
        s = torch.ones(wqkv_a.N // 128, wqkv_a.K // 128)
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x.float(), w, s))
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x, w[:1024], s[:8]))
        self.assertIsNone(wqkv_a.wqkv_a_gemm(x, w, s.double()))
        self.assertIsNone(
            wqkv_a.wqkv_a_gemm(torch.zeros(78, wqkv_a.K).bfloat16(), w, s)
        )


def _linear(n, k, *, shuffled=True):
    return SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros(n, k, dtype=FP8), requires_grad=False),
        weight_scale_inv=torch.full((n // 128, k // 128), 0.5),
        aiter_bpreshuffled=shuffled,
    )


def _attn():
    return SimpleNamespace(fuse_wqa_wkv=True, wqkv_a=_linear(wqkv_a.N, wqkv_a.K))


class TestLoadHook(CustomTestCase):
    def test_wqkv_a_binds_checked_shape_only(self):
        attn = _attn()
        self.assertTrue(glue._bind_wqkv_a(attn))
        self.assertIs(attn.wqkv_a.weight._attn_proj_gemm, wqkv_a.wqkv_a_gemm)
        other = _attn()
        other.wqkv_a = _linear(2048, 4096)
        self.assertFalse(glue._bind_wqkv_a(other))
        unshuffled = _attn()
        unshuffled.wqkv_a = _linear(wqkv_a.N, wqkv_a.K, shuffled=False)
        self.assertFalse(glue._bind_wqkv_a(unshuffled))

    def test_flag_off_is_a_no_op(self):
        attn = _attn()
        glue.prepare_attn_proj_gemms([attn])
        self.assertFalse(hasattr(attn.wqkv_a.weight, "_attn_proj_gemm"))


class _Stock(Exception):
    pass


class TestFp8UtilsDispatch(CustomTestCase):
    def _call(self, weight, **kwargs):
        x = torch.zeros(2, 3, 256, dtype=torch.bfloat16)
        with (
            mock.patch.object(fp8_utils, "_use_aiter_bpreshuffle_gfx95", True),
            mock.patch.object(
                fp8_utils, "use_aiter_triton_gemm_w8a8_tuned_gfx950", side_effect=_Stock
            ),
        ):
            return fp8_utils.aiter_w8a8_block_fp8_linear(
                x, weight, [128, 128], torch.ones(1, 2), **kwargs
            )

    def test_bound_gemm_takes_the_call(self):
        weight = torch.nn.Parameter(
            torch.zeros(128, 256, dtype=FP8), requires_grad=False
        )
        weight._attn_proj_gemm = mock.Mock(return_value=torch.ones(6, 128))
        out = self._call(weight)
        self.assertEqual(tuple(out.shape), (2, 3, 128))
        self.assertEqual(
            tuple(weight._attn_proj_gemm.call_args.args[0].shape), (6, 256)
        )

    def test_bias_keeps_stock(self):
        weight = torch.nn.Parameter(
            torch.zeros(128, 256, dtype=FP8), requires_grad=False
        )
        weight._attn_proj_gemm = mock.Mock(return_value=torch.ones(6, 128))
        with self.assertRaises(_Stock):
            self._call(weight, bias=torch.zeros(128))
        weight._attn_proj_gemm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
