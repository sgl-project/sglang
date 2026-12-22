import itertools
import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import glm_shexp_fp8_bs_gfx942 as G
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

MS = (1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64)
OFF = {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}
GU, DN = (512, 4096), (4096, 256)


def _x(m, k, kind):
    if kind == "randn":
        return torch.randn(m, k, device="cuda").bfloat16()
    e = torch.randint(-10, 11, (m, k // 128, 1), device="cuda").float()
    return (
        (torch.randn(m, k // 128, 128, device="cuda") * torch.exp2(e))
        .view(m, k)
        .bfloat16()
    )


def _w(n, k):
    from aiter.ops.shuffle import shuffle_weight

    wq = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fnuz)
    ws = torch.rand(n // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return shuffle_weight(wq, (16, 16)), ws


def _act(m, kind, transposed, k=DN[1]):
    from aiter import dtypes
    from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul

    q, xs = fused_clamp_act_mul(
        _x(m, 2 * k, kind) * 4,
        swiglu_limit=10.0,
        activation="silu",
        dtype_quant=dtypes.fp8,
        transpose_scale=transposed,
    )
    if transposed:
        xs = fp8_utils.view_aiter_fused_rms_transposed_fp8_scale(xs)
    return q, xs


def _linear(x, wq, ws, x_scale=None):
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, wq, [128, 128], ws, input_scale=x_scale, bpreshuffled=True
    )


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_gfx942
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestGlmShexpFp8BsGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_gate_up_bit_identical(self):
        for n, k in G.SHAPES:
            wq, ws = _w(n, k)
            for m, kind in itertools.product(MS, ("randn", "range")):
                tag = f"{n=} {m=} {kind}"
                x = _x(m, k, kind)
                out = G.try_glm_shexp_fp8_bs_linear(x, wq, ws)
                self.assertIsNotNone(out, tag)
                with mock.patch.dict(os.environ, OFF):
                    ref = _linear(x, wq, ws)
                self.assertTrue(torch.equal(out, ref), tag)
                self.assertTrue(torch.equal(_linear(x, wq, ws), ref), tag)

    def test_down_bit_identical(self):
        for n, k in G.SHAPES_Q:
            wq, ws = _w(n, k)
            for m, kind, transposed in itertools.product(
                MS, ("randn", "range"), (False, True)
            ):
                tag = f"{k=} {m=} {kind} {transposed=}"
                q, xs = _act(m, kind, transposed, k)
                out = G.try_glm_shexp_fp8_bs_linear_q(q, xs, wq, ws)
                self.assertIsNotNone(out, tag)
                with mock.patch.dict(os.environ, OFF):
                    ref = _linear(q, wq, ws, xs)
                self.assertTrue(torch.equal(out, ref), tag)
                self.assertTrue(torch.equal(_linear(q, wq, ws, xs), ref), tag)

    def test_fallback(self):
        wq, ws = _w(*GU)
        x = _x(4, GU[1], "randn")
        unaligned = torch.randn(4, GU[1] + 8, device="cuda").bfloat16()[:, 8:]
        for bad_x, bad_w, bad_ws in (
            (x.half(), wq, ws),
            (unaligned, wq, ws),
            (_x(65, GU[1], "randn"), wq, ws),
            (x, wq.view(torch.float8_e4m3fn), ws),
            (x, wq, ws.t()),
            (x, wq[:256], ws[:2]),
            (x.cpu(), wq, ws),
            (x, wq.cpu(), ws),
            (x, wq, ws.cpu()),
        ):
            self.assertIsNone(G.try_glm_shexp_fp8_bs_linear(bad_x, bad_w, bad_ws))
        dq, dws = _w(*DN)
        q, xs = _act(4, "randn", False)
        q65, xs65 = _act(65, "randn", False)
        for args in (
            (q65, xs65, dq, dws),
            (q, xs.half(), dq, dws),
            (q.view(torch.uint8), xs, dq, dws),
            (q, xs[:, :1], dq, dws),
            (q.cpu(), xs, dq, dws),
            (q, xs, dq.cpu(), dws),
            (q, xs, dq, dws.cpu()),
        ):
            self.assertIsNone(G.try_glm_shexp_fp8_bs_linear_q(*args))
        with mock.patch.dict(os.environ, OFF):
            self.assertIsNone(G.try_glm_shexp_fp8_bs_linear(x, wq, ws))
            self.assertIsNone(G.try_glm_shexp_fp8_bs_linear_q(q, xs, dq, dws))

    def test_hook_only_on_preshuffled_weight(self):
        wq, ws = _w(*GU)
        x = _x(4, GU[1], "randn")
        with mock.patch.object(
            G, "try_glm_shexp_fp8_bs_linear", wraps=G.try_glm_shexp_fp8_bs_linear
        ) as hook:
            _linear(x, wq, ws)
            self.assertEqual(hook.call_count, 1)
            fp8_utils.aiter_w8a8_block_fp8_linear(x, wq, [128, 128], ws)
            self.assertEqual(hook.call_count, 1)


if __name__ == "__main__":
    unittest.main()
