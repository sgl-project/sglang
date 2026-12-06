"""--fp8-gemm-backend triton_sm80: the [32, 32] UE8M0 block-FP8 linear for SM80.

The weight decode (both decoders) and the activation quant are checked bit for bit
against torch. The full linear is checked against a torch reference that dequantizes
and then multiplies in float32: tensor-core and torch sums are ordered differently,
so that comparison has a tolerance. Bits are then checked to not change with:
- the run (no float atomics);
- the other rows of the batch;
- the number of rows M and the row's place in the batch, among the M that share a
  summation order. The GEMV (M <= 2, K >= 1024) and the split-K GEMM (M <= 48,
  K >= 4096) sum in other orders on purpose; the in-loop and decode-once GEMMs share
  one. (With FP8 activations the float32 sums are often exact, so rows can match
  across those bounds too, but that depends on the data.)
Runs on any CUDA GPU from SM80.
"""

import unittest

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.gemm import fp8_block32_sm80 as k
from sglang.kernels.ops.quantization.fp8_bytes import (
    load_fp8_block32,
    load_fp8_block32_bf16,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
D = "cuda"

# DeepSeek-V4.1-Flash per rank at TP 4: (N, K, groups, quantized activation).
SHAPES = {
    "wqkv_a": (1792, 5120, 1, True),
    "wq_b": (8192, 1280, 1, True),
    "wo_a": (2048, 4096, 2, False),
    "wo_b": (5120, 2048, 1, True),
    "shared_gate_up": (1152, 5120, 1, True),
    "shared_down": (5120, 576, 1, True),
}


def ref_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """Per 32 values: e4m3 with the power-of-two scale at or above amax / 448."""
    v = x.float().unflatten(-1, (-1, 32))
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    bits = (amax * torch.tensor(1 / 448.0, dtype=torch.float32)).view(torch.int32)
    e = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    s = (e << 23).view(torch.float32)
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.flatten(-2).to(torch.bfloat16)


def ref_weight(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Dequantized weight in float32."""
    sc = s.repeat_interleave(32, 0)[: w.shape[0]].repeat_interleave(32, 1)
    return w.view(torch.float8_e4m3fn).float() * sc


def scales(codes: torch.Tensor) -> torch.Tensor:
    """UE8M0 codes as the float32 scales Fp8LinearMethod loads."""
    return codes.to(torch.uint8).view(torch.float8_e8m0fnu).float()


def random_weight(n, k_size, gen, lo=116, hi=122):
    w = torch.randint(0, 256, (n, k_size), dtype=torch.uint8, device=D, generator=gen)
    w[(w & 0x7F) == 0x7F] = 0  # no NaN
    s = torch.randint(
        lo, hi, ((n + 31) // 32, k_size // 32), device=D, generator=gen
    ).to(torch.uint8)
    return w.view(torch.float8_e4m3fn), scales(s)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


@triton.jit
def _decode_probe(w_ptr, s_ptr, out_ptr, packed_ptr, rows, width, PACKED: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    for tile in range(0, width // 128):
        col = tile * 128 + tl.arange(0, 128)
        ptrs = out_ptr + row[:, None] * width + col[None, :]
        v = load_fp8_block32(w_ptr, s_ptr, row, row < rows, tile * 128, width, 16, 128)
        tl.store(ptrs, v, mask=(row < rows)[:, None])
        if PACKED:
            p = load_fp8_block32_bf16(
                w_ptr, s_ptr, row, row < rows, tile * 128, width, 16, 128
            )
            tl.store(
                packed_ptr + row[:, None] * width + col[None, :],
                p,
                mask=(row < rows)[:, None],
            )


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestDecode(CustomTestCase):
    def _run(self, scale_codes, packed):
        # Every e4m3 code but the two NaNs, both signs and subnormals included, under
        # each scale code: 2 x 32 scale blocks of 32 x 32.
        codes = torch.arange(256, device=D)
        codes = codes[(codes & 0x7F) != 0x7F].to(torch.uint8)
        codes = codes.repeat(64 * 1024 // len(codes) + 1)[: 64 * 1024].view(64, 1024)
        s = scales(scale_codes.view(2, 32))
        out = torch.empty(64, 1024, dtype=torch.float32, device=D)
        out_bf16 = torch.empty(64, 1024, dtype=torch.bfloat16, device=D)
        _decode_probe[(4,)](
            codes, s.view(torch.int32), out, out_bf16, 64, 1024, PACKED=packed
        )
        want = ref_weight(codes, s)
        self.assertTrue(torch.equal(out.view(torch.int32), want.view(torch.int32)))
        if packed:
            self.assertTrue(torch.equal(bits(out_bf16), bits(want.bfloat16())))

    def test_float32_decode_every_code_and_scale(self):
        # Code 0 (2**-127, a subnormal float32) through 246, where the folded scale's
        # exponent field (code + 8) is still finite.
        for first in (0, 64, 128, 183):
            self._run(torch.arange(first, first + 64, device=D), packed=False)

    def test_packed_bf16_decode_every_code_and_scale(self):
        # The packed decode takes codes up to 134 (2**7).
        for first in (0, 71):
            self._run(torch.arange(first, first + 64, device=D), packed=True)

    def test_packed_decode_fits(self):
        self.assertTrue(k.packed_decode_fits(scales(torch.tensor([0, 127, 134]))))
        self.assertFalse(k.packed_decode_fits(scales(torch.tensor([127, 135]))))


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestActivationQuant(CustomTestCase):
    def test_against_torch(self):
        gen = torch.Generator(device=D).manual_seed(0)
        for sigma in (0, 1e-7, 1e-5, 1e-3, 0.02, 0.3, 1, 7, 300, 3e4, 1e8):
            for rows, cols in ((1, 576), (3, 1280), (65, 2048), (257, 5120)):
                x = (
                    torch.randn(rows, cols, device=D, generator=gen) * sigma
                ).bfloat16()
                self.assertTrue(
                    torch.equal(
                        bits(k.quantize_activation(x)), bits(ref_fake_quant(x))
                    ),
                    (sigma, rows, cols),
                )

    def test_ties_and_limits(self):
        # Every e4m3 value, every midpoint and its neighbours, at several scales.
        v = torch.arange(0, 127, dtype=torch.uint8, device=D)
        v = v.view(torch.float8_e4m3fn).float()
        pts = torch.cat([v, (v[:-1] + v[1:]) / 2])
        pts = torch.cat([pts, pts * (1 + 1 / 128), pts * (1 - 1 / 256)])
        pts = torch.cat([pts, -pts])
        for power in (-12, -3, 0, 5):
            body = torch.nn.functional.pad(pts, (0, -len(pts) % 31)).view(-1, 31)
            x = torch.cat([body, torch.full((len(body), 1), 448.0, device=D)], 1)
            x = (x.clamp(-448, 448) * 2.0**power).bfloat16()
            self.assertTrue(
                torch.equal(bits(k.quantize_activation(x)), bits(ref_fake_quant(x)))
            )


def _linear(x, w, s, groups, quant, **kw):
    return k.fp8_block32_linear(
        x, w, s, groups=groups, quant=quant, packed=k.packed_decode_fits(s), **kw
    )


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestLinear(CustomTestCase):
    ROWS = (1, 2, 3, 7, 16, 17, 48, 49, 65, 300, 1024, 1500)

    def _close(self, got, want, tol=2e-3):
        err = (got.float() - want).norm() / want.norm()
        self.assertLessEqual(err.item(), tol)

    def test_against_torch_reference(self):
        gen = torch.Generator(device=D).manual_seed(0)
        for name, (n, k_size, groups, quant) in SHAPES.items():
            w, s = random_weight(n, k_size, gen)
            w_ref = ref_weight(w.view(torch.uint8), s)
            for m in self.ROWS:
                x = torch.randn(m, groups * k_size, device=D, generator=gen).bfloat16()
                if quant:
                    want = ref_fake_quant(x).float() @ w_ref.T
                else:
                    want = torch.einsum(
                        "tgd,grd->tgr",
                        x.float().view(m, groups, k_size),
                        w_ref.view(groups, n // groups, k_size),
                    ).flatten(1)
                for packed in (False, True):
                    got = k.fp8_block32_linear(
                        x.view(m, groups, k_size) if groups > 1 else x,
                        w,
                        s,
                        groups=groups,
                        quant=quant,
                        packed=packed,
                    )
                    self.assertEqual(got.shape, (m, n))
                    self._close(got, want)

    def test_other_shapes(self):
        gen = torch.Generator(device=D).manual_seed(1)
        for n, k_size in ((1280, 5120), (40, 96), (25600, 6144)):
            w, s = random_weight(n, k_size, gen)
            for m in (1, 5, 300, 600):
                x = torch.randn(m, k_size, device=D, generator=gen).bfloat16()
                want = ref_fake_quant(x).float() @ ref_weight(w.view(torch.uint8), s).T
                self._close(_linear(x, w, s, 1, True), want)

    def test_packed_decode_gives_the_same_bits(self):
        gen = torch.Generator(device=D).manual_seed(2)
        for n, k_size, groups, quant in SHAPES.values():
            w, s = random_weight(n, k_size, gen)
            for m in (3, 16, 17, 48):
                x = torch.randn(m, groups, k_size, device=D, generator=gen).bfloat16()
                a, b = (
                    k.fp8_block32_linear(
                        x, w, s, groups=groups, quant=quant, packed=packed
                    )
                    for packed in (False, True)
                )
                self.assertTrue(torch.equal(bits(a), bits(b)))

    def test_decode_once_gives_the_same_bits(self):
        gen = torch.Generator(device=D).manual_seed(3)
        for name, (n, k_size, groups, quant) in SHAPES.items():
            w, s = random_weight(n, k_size, gen)
            for m in (64, 129, 256, 777, 2048, 4120):
                x = torch.randn(m, groups, k_size, device=D, generator=gen).bfloat16()
                a, b = (
                    _linear(x, w, s, groups, quant, decode_once=once)
                    for once in (False, True)
                )
                self.assertTrue(torch.equal(bits(a), bits(b)), (name, m))

    def test_same_bits_every_run(self):
        gen = torch.Generator(device=D).manual_seed(4)
        for n, k_size, groups, quant in SHAPES.values():
            w, s = random_weight(n, k_size, gen)
            for m in (1, 2, 6, 24, 65, 300, 1024, 4100):
                x = torch.randn(m, groups, k_size, device=D, generator=gen).bfloat16()
                first = _linear(x, w, s, groups, quant)
                for _ in range(20):
                    self.assertTrue(
                        torch.equal(bits(_linear(x, w, s, groups, quant)), bits(first))
                    )

    def test_rows_do_not_depend_on_the_batch(self):
        # The same 3 rows placed among different others, at the same M.
        gen = torch.Generator(device=D).manual_seed(5)
        for n, k_size, groups, quant in SHAPES.values():
            w, s = random_weight(n, k_size, gen)
            probe = torch.randn(3, groups, k_size, device=D, generator=gen).bfloat16()
            for m in (3, 6, 24, 65, 300, 1024, 4100):
                outs = []
                for _ in range(2):
                    x = torch.randn(m, groups, k_size, device=D, generator=gen)
                    x = x.bfloat16()
                    x[m - 3 :] = probe
                    outs.append(_linear(x, w, s, groups, quant)[m - 3 :])
                self.assertTrue(torch.equal(bits(outs[0]), bits(outs[1])), m)

    def test_bits_unchanged_across_m(self):
        # A fixed row at the front, middle or end of batches of different sizes. Within
        # each set of M the kernels sum in the same order, so its bits must not change.
        gen = torch.Generator(device=D).manual_seed(6)
        for name, (n, k_size, groups, quant) in SHAPES.items():
            w, s = random_weight(n, k_size, gen)
            probe = torch.randn(1, groups, k_size, device=D, generator=gen).bfloat16()
            gemv = (1, 2)
            small = (3, 4, 6, 12, 16, 17, 24, 48)
            large = (49, 64, 65, 256, 300, 511, 777, 1024, 1500, 4096)
            if k_size >= 4096:  # GEMV, split-K GEMM, GEMM
                bands = (gemv, small, large)
            elif k_size >= 1024:  # GEMV, GEMM
                bands = (gemv, small + large)
            else:
                bands = (gemv + small + large,)
            for band in bands:
                rows = []
                for i, m in enumerate(band):
                    x = torch.randn(m, groups, k_size, device=D, generator=gen)
                    x = x.bfloat16()
                    at = (0, m // 2, m - 1)[i % 3]
                    x[at : at + 1] = probe
                    rows.append(_linear(x, w, s, groups, quant)[at : at + 1])
                for m, row in zip(band, rows):
                    self.assertTrue(
                        torch.equal(bits(row), bits(rows[0])), (name, band[0], m)
                    )

    def test_strided_and_offset_input(self):
        gen = torch.Generator(device=D).manual_seed(7)
        w, s = random_weight(1152, 5120, gen)
        for m in (1, 6, 65):
            x = torch.randn(m, 5120, device=D, generator=gen).bfloat16()
            first = _linear(x, w, s, 1, True)
            for offset in (1, 8, 64):
                buffer = torch.empty(x.numel() + offset, dtype=x.dtype, device=D)
                view = buffer[offset:].view(x.shape)
                view.copy_(x)
                self.assertTrue(
                    torch.equal(bits(_linear(view, w, s, 1, True)), bits(first))
                )
            wide = torch.zeros(m, 2 * 5120, dtype=x.dtype, device=D)
            wide[:, :5120] = x
            self.assertTrue(
                torch.equal(bits(_linear(wide[:, :5120], w, s, 1, True)), bits(first))
            )

    def test_column_major_scale(self):
        # DSpark's fused commit kv projection stacks the scales column-major.
        gen = torch.Generator(device=D).manual_seed(9)
        w, s = random_weight(1024, 4096, gen)
        column_major = s.t().contiguous().t()
        self.assertFalse(column_major.is_contiguous())
        for m in (1, 6, 65):
            x = torch.randn(m, 4096, device=D, generator=gen).bfloat16()
            self.assertTrue(
                torch.equal(
                    bits(_linear(x, w, column_major, 1, True)),
                    bits(_linear(x, w, s, 1, True)),
                )
            )

    def test_empty_input(self):
        w, s = random_weight(64, 128, torch.Generator(device=D).manual_seed(8))
        x = torch.empty(0, 128, dtype=torch.bfloat16, device=D)
        self.assertEqual(_linear(x, w, s, 1, True).shape, (0, 64))


if __name__ == "__main__":
    unittest.main()
