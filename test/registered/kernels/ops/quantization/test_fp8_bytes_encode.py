"""The e4m3 byte encode used where Triton has no FP8 types (SM80, SM86).

Kernels that write e4m3 (``act_quant``, the DSA index-K writers) store through
``store_e4m3``. Before SM89 they are handed a ``uint8`` view and write the byte
from ``e4m3_to_byte`` instead of storing through a ``tl.float8e4nv`` pointer.
The byte path is forced on here, so this runs on any CUDA GPU from SM80, and is
compared bit for bit with the torch cast. On GPUs with FP8 the forced path must
also match the native one.
"""

import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization import fp8_bytes
from sglang.kernels.ops.quantization.act_quant_triton import act_quant
from sglang.kernels.ops.quantization.fp8_bytes import (
    e4m3_store_view,
    e4m3_to_byte,
    store_e4m3,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
_HAS_FP8 = _HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)


@triton.jit
def _encode_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(dst + offs, e4m3_to_byte(tl.load(src + offs, mask=mask)), mask=mask)


@triton.jit
def _store_kernel(src, dst, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    store_e4m3(dst + offs, tl.load(src + offs, mask=mask), mask)


def _encode(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.numel(), dtype=torch.uint8, device=x.device)
    _encode_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK=1024)
    return out


def _inputs() -> torch.Tensor:
    """Every e4m3 value, every midpoint between neighbours (the ties), values a
    hair to each side of those midpoints, and random values over the range."""
    codes = torch.arange(256, dtype=torch.uint8, device="cuda")
    exact = codes.view(torch.float8_e4m3fn).float()
    exact = exact[~torch.isnan(exact)]
    pos = torch.unique(exact.abs())  # sorted, starts at 0
    mid = (pos[:-1].double() + pos[1:].double()) / 2  # exact in float32
    mid = mid.float()
    near = torch.cat(
        [
            torch.nextafter(mid, torch.zeros_like(mid)),
            torch.nextafter(mid, torch.full_like(mid, 1e9)),
        ]
    )
    g = torch.Generator(device="cuda").manual_seed(0)
    rnd = (torch.rand(1 << 16, device="cuda", generator=g) * 2 - 1) * 448.0
    tiny = (torch.rand(1 << 14, device="cuda", generator=g) * 2 - 1) * 2**-5
    mag = torch.cat([pos, mid, near, rnd.abs(), tiny.abs()])
    signed = torch.cat([mag, -mag, torch.tensor([448.0, -448.0, 0.0], device="cuda")])
    return signed.clamp(-448.0, 448.0).contiguous()


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestE4m3ToByte(CustomTestCase):
    def test_matches_torch_cast(self):
        x = _inputs()
        want = x.to(torch.float8_e4m3fn).view(torch.uint8)
        self.assertTrue(torch.equal(_encode(x), want))

    def test_negative_zero_keeps_sign(self):
        x = torch.tensor([-0.0, -1e-9, 0.0, 1e-9], device="cuda")
        self.assertEqual(_encode(x).tolist(), [0x80, 0x80, 0x00, 0x00])

    def test_store_e4m3_picks_by_pointer_type(self):
        x = _inputs()
        want = x.to(torch.float8_e4m3fn).view(torch.uint8)
        grid = (triton.cdiv(x.numel(), 1024),)
        as_bytes = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
        _store_kernel[grid](x, as_bytes, x.numel(), BLOCK=1024)
        self.assertTrue(torch.equal(as_bytes, want))
        if _HAS_FP8:
            native = torch.empty(x.numel(), dtype=torch.float8_e4m3fn, device="cuda")
            _store_kernel[grid](x, native, x.numel(), BLOCK=1024)
            self.assertTrue(torch.equal(native.view(torch.uint8), want))


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestActQuantToBytes(CustomTestCase):
    def _ways(self):
        return (True, False) if _HAS_FP8 else (True,)

    def test_store_view(self):
        buf = torch.zeros(8, dtype=torch.uint8, device="cuda")
        for on, dtype in ((True, torch.uint8), (False, torch.float8_e4m3fn)):
            with patch.object(fp8_bytes, "fp8_loads_from_bytes", return_value=on):
                self.assertEqual(e4m3_store_view(buf).dtype, dtype)
                self.assertEqual(
                    e4m3_store_view(buf.view(torch.float8_e4m3fn)).dtype, dtype
                )

    def test_act_quant(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for scale_fmt in (None, "ue8m0"):
            for rows in (1, 33, 64):
                x = torch.randn(rows, 512, device="cuda", generator=g).to(
                    torch.bfloat16
                )
                results = []
                for on in self._ways():
                    with patch.object(
                        fp8_bytes, "fp8_loads_from_bytes", return_value=on
                    ):
                        y, s = act_quant(x, 128, scale_fmt)
                    self.assertEqual(y.dtype, torch.float8_e4m3fn)
                    # The kernel's own scales, so only the encode is under test.
                    ref = (
                        (x.float().view(rows, 4, 128) / s[:, :, None])
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                        .view(rows, 512)
                    )
                    self.assertTrue(
                        torch.equal(y.view(torch.uint8), ref.view(torch.uint8))
                    )
                    results.append((y, s))
                for y, s in results[1:]:
                    self.assertTrue(
                        torch.equal(
                            y.view(torch.uint8), results[0][0].view(torch.uint8)
                        )
                    )
                    self.assertTrue(torch.equal(s, results[0][1]))


if __name__ == "__main__":
    unittest.main()
