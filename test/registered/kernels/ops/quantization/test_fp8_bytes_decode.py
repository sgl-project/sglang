"""The e4m3 byte decode used where Triton has no FP8 types (SM80, SM86).

The DSv4 KV dequant (V4, V4.1 fp8, V4.1 fp4) and the Engram fp8 gather read
e4m3 payloads. Before SM89 they decode the bytes with integer ops instead of
loading ``tl.float8e4nv``. Each kernel is run with the byte decode forced on,
so this runs on any CUDA GPU from SM80, and compared bit for bit with the torch
reference. On GPUs with FP8 the forced path must also match the native one.
"""

import contextlib
import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.dsv4 import dequant_k_cache
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.embeddings import engram_gather as engram_gather_module
from sglang.kernels.ops.quantization.fp8_bytes import e4m3_from_byte
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq
from sglang.test.kernels.deepseek_v4.k_cache_reference import (
    dequantize_k_cache_paged_ref,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
_HAS_FP8 = _HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)


def bits(t: torch.Tensor) -> torch.Tensor:
    """bf16 as int16, so that -0.0 and NaN payloads compare exactly."""
    return t.contiguous().view(torch.int16)


@triton.jit
def _decode_kernel(src, dst, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(dst + offs, e4m3_from_byte(tl.load(src + offs)))


@contextlib.contextmanager
def _forced(module, on: bool):
    """Force the decode path. The gather picks its kernel once and caches it, so
    the cache is cleared around each forced case: each one checks its own entry
    point, and the real choice comes back afterwards."""
    cached = getattr(module, "_gather_kernel", None)
    if cached is not None:
        cached.cache_clear()
    try:
        with patch.object(module, "fp8_loads_from_bytes", return_value=on):
            yield
    finally:
        if cached is not None:
            cached.cache_clear()


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestE4m3FromByte(CustomTestCase):
    def test_every_byte(self):
        codes = torch.arange(256, dtype=torch.uint8, device="cuda")
        got = torch.empty(256, dtype=torch.float32, device="cuda")
        _decode_kernel[(1,)](codes, got, N=256)
        want = codes.view(torch.float8_e4m3fn).float()
        nan = torch.isnan(want)
        self.assertTrue(torch.equal(torch.isnan(got), nan))
        # Bits, so that -0.0 (0x80) is checked too.
        self.assertTrue(
            torch.equal(got[~nan].view(torch.int32), want[~nan].view(torch.int32))
        )


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestDSv4DequantFromBytes(CustomTestCase):
    def _ways(self):
        return (True, False) if _HAS_FP8 else (True,)

    def test_v4_layout(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        page_size = 64
        raw = page_size * (
            dequant_k_cache.NOPE_ROPE_BYTES + dequant_k_cache.PADDED_SCALE_PER_TOKEN
        )
        page_bytes = -(-raw // dequant_k_cache.NOPE_ROPE_BYTES) * (
            dequant_k_cache.NOPE_ROPE_BYTES
        )
        cache = torch.randint(
            0, 256, (9, page_bytes), generator=g, dtype=torch.uint8, device="cuda"
        )
        table = torch.randint(
            0, 9 * page_size, (333,), generator=g, dtype=torch.int32, device="cuda"
        )
        want = dequantize_k_cache_paged_ref(cache, table, page_size)
        for on in self._ways():
            with self.subTest(from_bytes=on), _forced(dequant_k_cache, on):
                got = dequant_k_cache.dequantize_k_cache_paged_dsv4(
                    cache, table, page_size
                )
                torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)

    def test_v41_layouts(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        cases = {
            KVLayout.V41: (tq.quantize_k_cache_v41, tq.dequantize_k_cache_v41),
            KVLayout.V41_FP4: (
                tq.quantize_k_cache_v41_fp4,
                tq.dequantize_k_cache_v41_fp4,
            ),
        }
        page_size, num_pages = 64, 9
        for layout, (quant, dequant) in cases.items():
            k = torch.randn(
                num_pages, page_size, 512, generator=g, device="cuda"
            ) * torch.exp2(
                torch.randint(
                    -12, 6, (num_pages, page_size, 1), generator=g, device="cuda"
                ).float()
            )
            k = k.to(torch.bfloat16)
            k[0, 0, :32] = 0
            k[0, 0, 32:48] = -0.0
            quantized = quant(k, page_bytes=layout.page_bytes(page_size))
            # Arbitrary bytes too: NaN payloads and NaN e4m3 scales.
            random = torch.randint(
                0,
                256,
                quantized.shape,
                generator=g,
                dtype=torch.uint8,
                device="cuda",
            )
            if not layout.is_fp4:
                _, scale_base, scale_stride = layout.row_addressing(page_size)
                cols = scale_base + torch.arange(page_size)[:, None] * scale_stride
                cols = (cols + torch.arange(layout.scale_bytes)).flatten().cuda()
                random[:, cols] = torch.randint(
                    100,
                    140,
                    (num_pages, cols.numel()),
                    generator=g,
                    dtype=torch.uint8,
                    device="cuda",
                )
            ids = torch.randint(
                0,
                num_pages * page_size,
                (777,),
                generator=g,
                device="cuda",
                dtype=torch.int64,
            )
            for name, pages in (("quantized", quantized), ("random", random)):
                want = dequant(pages, page_size).view(-1, 512)[ids].unsqueeze(1)
                for on in self._ways():
                    with (
                        self.subTest(layout=layout.name, pages=name, from_bytes=on),
                        _forced(dequant_k_cache, on),
                    ):
                        got = dequant_k_cache.dequantize_k_cache_paged_dsv4(
                            pages, ids, page_size, layout=layout
                        )
                        self.assertTrue(torch.equal(bits(got), bits(want)))


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestEngramGatherFromBytes(CustomTestCase):
    def test_fp8_rows(self):
        dim, block, rows = 256, 32, 64
        g = torch.Generator(device="cuda").manual_seed(2)
        weight = torch.randint(
            0, 256, (rows, dim), generator=g, dtype=torch.uint8, device="cuda"
        )
        weight[:1] = torch.arange(256, dtype=torch.uint8, device="cuda")
        exps = torch.randint(
            120,
            135,
            (rows, dim // block),
            generator=g,
            dtype=torch.uint8,
            device="cuda",
        )
        ids = torch.randperm(rows, device="cuda")
        scale = torch.exp2(exps.float() - 127).repeat_interleave(block, dim=-1)
        want = (weight.view(torch.float8_e4m3fn).float() * scale).to(torch.bfloat16)
        want = want[ids]
        ways = (True, False) if _HAS_FP8 else (True,)
        for on in ways:
            with self.subTest(from_bytes=on), _forced(engram_gather_module, on):
                self.assertIs(
                    engram_gather_module._gather_kernel(),
                    (
                        engram_gather_module._engram_gather_bytes_kernel
                        if on
                        else engram_gather_module._engram_gather_kernel
                    ),
                )
                out = torch.empty(rows, dim, dtype=torch.bfloat16, device="cuda")
                engram_gather_module.engram_gather(
                    weight_ptr=weight.data_ptr(),
                    scale_ptr=exps.data_ptr(),
                    ids=ids,
                    out=out,
                    dim=dim,
                    block_size=block,
                )
                # torch rounds NaN to bf16 0x7FC0 and the kernel to 0x7FFF, on
                # either path, so NaNs are compared as NaNs and the rest by bits.
                nan = torch.isnan(want)
                self.assertTrue(nan.any())
                self.assertTrue(torch.equal(torch.isnan(out), nan))
                self.assertTrue(torch.equal(bits(out)[~nan], bits(want)[~nan]))


if __name__ == "__main__":
    unittest.main(verbosity=3)
