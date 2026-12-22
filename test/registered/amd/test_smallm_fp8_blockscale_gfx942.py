import os
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm import smallm_fp8_blockscale_gfx942 as B
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

MS = (1, 2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 32)
OFF = {"SGLANG_ROCM_SMALLM_FP8_BS": "0"}


def _x(m, k, kind):
    if kind == "randn":
        return torch.randn(m, k, device="cuda").bfloat16()
    # every 128-wide group gets its own magnitude, 2^-10 .. 2^10
    e = torch.randint(-10, 11, (m, k // 128, 1), device="cuda").float()
    return (
        (torch.randn(m, k // 128, 128, device="cuda") * torch.exp2(e))
        .view(m, k)
        .bfloat16()
    )


def _w(n, k):
    from aiter.ops.shuffle import shuffle_weight

    wq = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fnuz)
    ws = torch.rand((n + 127) // 128, k // 128, device="cuda") * 1e-2 + 1e-3
    return shuffle_weight(wq, (16, 16)), ws


def _linear(x, wq, ws):
    return fp8_utils.aiter_w8a8_block_fp8_linear(
        x, wq, [128, 128], ws, bpreshuffled=True
    )


@unittest.skipUnless(
    torch.version.hip
    and fp8_utils._use_aiter_gfx942
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"),
    "gfx942 (MI300X / MI325X) with AITER only",
)
class TestSmallMFp8BlockscaleGfx942(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_bit_identical_to_default(self):
        cases = [(nk, MS, lambda m, mm=mm: m <= mm) for nk, (mm, _) in B.SHAPES.items()]
        for nk, tiles in B.SHAPES_TILED.items():
            ms = sorted(
                {m for e in tiles for m in (e.min_m - 1, e.min_m, e.max_m, e.max_m + 1)}
                - {0}
            )
            cases.append(
                (nk, ms, lambda m, ts=tiles: any(e.min_m <= m <= e.max_m for e in ts))
            )
        for (n, k), ms, covered in cases:
            wq, ws = _w(n, k)
            for m in ms:
                for kind in ("randn", "range"):
                    x = _x(m, k, kind)
                    out = B.try_smallm_fp8_bs_linear(x, wq, ws)
                    self.assertEqual(out is None, not covered(m), f"{n=} {k=} {m=}")
                    with mock.patch.dict(os.environ, OFF):
                        ref = _linear(x, wq, ws)
                    self.assertTrue(torch.equal(_linear(x, wq, ws), ref))
                    if out is not None:
                        self.assertTrue(torch.equal(out, ref), f"{n=} {k=} {m=} {kind}")

    def test_prequantized_input_bit_identical(self):
        (n, k), tiles = next(iter(B.SHAPES_TILED_QUANTIZED.items()))
        wq, ws = _w(n, k)
        for m in (*range(1, 18), 32, 33, 64, 65, 144, 145, 256, 257):
            for kind in ("randn", "range"):
                q, s = B._per1x128_quant()(_x(m, k, kind))
                xs = torch.as_strided(s.t().flatten(), s.shape, (1, m))
                out = B.try_smallm_fp8_bs_linear(q, wq, ws, xs)
                self.assertEqual(out is None, m > 256, f"{m=}")
                self.assertIsNone(B.try_smallm_fp8_bs_linear(q, wq, ws, s.clone()))
                with mock.patch.dict(os.environ, OFF):
                    ref = fp8_utils.aiter_w8a8_block_fp8_linear(
                        q, wq, [128, 128], ws, xs, bpreshuffled=True
                    )
                if out is not None:
                    self.assertTrue(torch.equal(out, ref), f"{m=} {kind}")

    def test_fallback(self):
        n, k = 4096, 4096
        wq, ws = _w(n, k)
        x = _x(4, k, "randn")
        unaligned = torch.randn(4, k + 8, device="cuda").bfloat16()[:, 8:]
        for bad_x, bad_w, bad_ws in (
            (x.half(), wq, ws),
            (unaligned, wq, ws),
            (x, wq.view(torch.float8_e4m3fn), ws),
            (x, wq, ws.t()),
            (x.unsqueeze(0), wq, ws),
            (x, wq[:, : k // 2].contiguous(), ws),
            (x.cpu(), wq, ws),
            (x, wq.cpu(), ws),
            (x, wq, ws.cpu()),
            (_x(4, k, "randn"), wq[:1024], ws[:8]),
            (
                torch.empty(0, 1024, dtype=torch.bfloat16, device="cuda"),
                wq[:128, :1024].contiguous(),
                ws[:1, :8].contiguous(),
            ),
        ):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(bad_x, bad_w, bad_ws))
        with mock.patch.dict(os.environ, OFF):
            self.assertIsNone(B.try_smallm_fp8_bs_linear(x, wq, ws))

    def test_only_preshuffled_weight(self):
        wq, ws = _w(4096, 4096)
        x = _x(4, 4096, "randn")
        with (
            mock.patch.object(
                B, "try_smallm_fp8_bs_linear", wraps=B.try_smallm_fp8_bs_linear
            ) as hook,
            mock.patch.object(fp8_utils, "ck_gemm_a8w8_blockscale") as ck,
        ):
            _linear(x, wq, ws)
            self.assertEqual(hook.call_count, 1)
            fp8_utils.aiter_w8a8_block_fp8_linear(x, wq, [128, 128], ws)
            self.assertEqual(hook.call_count, 1)
            self.assertEqual(ck.call_count, 1)


if __name__ == "__main__":
    unittest.main()
