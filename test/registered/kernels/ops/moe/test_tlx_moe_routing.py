"""Vendored gfx950 moe_routing and moe_router_topk_align.

moe_routing against the fused Muse Spark routing op it replaces (same experts, weights within a few FP32 ulp: the
sigmoid and the normalization round in another order), on logits and on router_gemm's split-K partials (bitwise
equal to the logits path). moe_router_topk_align bitwise against its chain: router_gemm, moe_routing and the slot
sort of tlx_moe.

The kernels use TLX layouts, so they run only where Triton has TLX (uTLX 3.9.0.post6 or later, or fbtriton)."""

import importlib.util
import unittest

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

E, K, TOPK = 256, 8192, 8
MULTIPLIER, SCALE, EPS = 1.0, 2.5, 1e-15


def _has_tlx() -> bool:
    try:
        return importlib.util.find_spec("triton.language.extra.tlx") is not None
    except ModuleNotFoundError:
        return False


def _inputs(rows: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16, generator=g)
    weight = torch.randn(E, K, device="cuda", generator=g) * K**-0.5
    bias = torch.randn(E, device="cuda", generator=g) * 0.1
    return x, weight, bias


# Skipped until the CI image's uTLX is updated: it is built at triton-ext #185, older than the 3.9.0.post6 the routing
# kernel needs, and the kernel does not compile there. Remove this skip once the image has uTLX 3.9.0.post6 or later.
@unittest.skip("disabled until the CI image's uTLX is updated to 3.9.0.post6 or later")
@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported() and _has_tlx(),
    "gfx950 and Triton with TLX",
)
class TestTlxMoeRouting(CustomTestCase):
    @torch.inference_mode()
    def test_matches_fused_muse_spark_routing(self):
        from sglang.kernels.ops.gemm import tlx_router_gemm
        from sglang.kernels.ops.moe.tlx import moe_routing
        from sglang.srt.rocm_muse_spark.fused_muse_spark_routing import (
            FusedMuseSparkRouting,
        )

        for rows in (1, 4, 9, 16, 64, 300):
            with self.subTest(rows=rows):
                x, weight, bias = _inputs(rows, rows)
                stock = FusedMuseSparkRouting(
                    expert_bias=bias,
                    route_scale=SCALE,
                    router_output_multiplier=MULTIPLIER,
                    router_score_division_eps=EPS,
                )
                logits = tlx_router_gemm.router_gemm(x, weight, None)
                ref_w, ref_ids = stock.forward(None, logits, TOPK, True)
                kw = dict(router_multiplier=MULTIPLIER, route_scale=SCALE, eps=EPS)
                w, ids = moe_routing(logits, bias, TOPK, **kw)
                self.assertTrue(
                    torch.equal(
                        ids.long().sort(1).values, ref_ids.long().sort(1).values
                    )
                )
                order = ids.long().argsort(1)
                ref_order = ref_ids.long().argsort(1)
                torch.testing.assert_close(
                    w.gather(1, order),
                    ref_w.float().gather(1, ref_order),
                    rtol=2e-6,
                    atol=1e-7,
                )
                if rows > tlx_router_gemm.GEMV_MAX_TOKENS:
                    partials, splits = tlx_router_gemm.router_gemm_partials(x, weight)
                    w_p, ids_p = moe_routing(partials, bias, TOPK, splits=splits, **kw)
                    self.assertTrue(torch.equal(ids_p, ids))
                    self.assertTrue(torch.equal(w_p, w))

    @torch.inference_mode()
    def test_router_topk_align_matches_chain(self):
        from sglang.kernels.ops.gemm import tlx_router_gemm
        from sglang.kernels.ops.moe.tlx import moe_router_topk_align, moe_routing
        from sglang.kernels.ops.moe.tlx_moe import _align

        for rows in (1, 9, 33, 256):
            for local, start in ((32, 0), (32, 96), (256, 0)):
                with self.subTest(rows=rows, local=local, start=start):
                    x, weight, bias = _inputs(rows, 7 * rows + start)
                    kw = dict(router_multiplier=MULTIPLIER, route_scale=SCALE, eps=EPS)
                    got = moe_router_topk_align(
                        x,
                        weight,
                        bias,
                        TOPK,
                        num_local_experts=local,
                        local_expert_start=start,
                        block_m=16,
                        **kw,
                    )
                    logits = tlx_router_gemm.router_gemm(x, weight, None)
                    w, ids = moe_routing(logits, bias, TOPK, **kw)
                    want = (w, ids, *_align(ids, local, start, 16))
                    for g, r in zip(got, want):
                        self.assertTrue(torch.equal(g, r))


if __name__ == "__main__":
    unittest.main()
