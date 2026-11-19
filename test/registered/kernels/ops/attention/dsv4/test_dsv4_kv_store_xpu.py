"""The DeepSeek-V4 / V4.1 FlashMLA KV cache store and dequant on XPU.

The store is sgl-kernel-xpu's ``fused_store_cache_flashmla`` and the V4.1 dequant
runs the Triton kernels on Triton-XPU; both are checked byte for byte against the
pure-torch quantizers the CUDA tests use.
"""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq
from sglang.test.kernels.deepseek_v4.k_cache_reference import (
    quant_to_nope_fp8_rope_bf16_pack_triton,
    set_k_and_s_torch,
)
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="stage-b-test-1-gpu-xpu")

DEVICE = "xpu"
INDEX_DTYPES = (torch.int32, torch.int64)
# (page_size, num_pages, tokens): a full 64-token page and a padded 2-token page.
STORE_SHAPES = ((64, 9, 333), (2, 40, 37))


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def random_rows(n: int, g: torch.Generator) -> torch.Tensor:
    """bf16 rows over a wide dynamic range, with zero and negative-zero tiles."""
    x = torch.randn(n, 512, generator=g, device=DEVICE)
    x = x * torch.exp2(torch.randint(-10, 6, (n, 1), generator=g, device=DEVICE))
    x = x.to(torch.bfloat16)
    x[0, :32] = 0
    x[1, 32:48] = -0.0
    return x


def token_rows(pages, layout: KVLayout, page_size: int, locs: torch.Tensor):
    """The (data row, scale row) bytes of the tokens at locs."""
    locs = locs.long()
    page, slot = locs // page_size, locs % page_size
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    data_cols = torch.arange(layout.data_bytes, device=pages.device)
    scale_cols = torch.arange(layout.scale_bytes, device=pages.device)
    data = pages[page[:, None], slot[:, None] * data_stride + data_cols]
    scale = pages[page[:, None], scale_base + slot[:, None] * scale_stride + scale_cols]
    return data, scale


def bits(t: torch.Tensor) -> torch.Tensor:
    """bf16 as int16, so that -0.0 compares exactly."""
    return t.contiguous().view(torch.int16)


@unittest.skipUnless(_xpu_available(), "needs an Intel XPU")
class TestDSV4KVStoreXPU(CustomTestCase):
    def _check_store(self, layout, reference):
        g = torch.Generator(device=DEVICE).manual_seed(0)
        for page_size, num_pages, n in STORE_SHAPES:
            for idx_dtype in INDEX_DTYPES:
                with self.subTest(page_size=page_size, idx=idx_dtype):
                    x = random_rows(n, g)
                    # A random subset of the slots: ragged page fills.
                    locs = torch.randperm(
                        num_pages * page_size, generator=g, device=DEVICE
                    )[:n].to(idx_dtype)
                    cache = torch.zeros(
                        num_pages,
                        layout.page_bytes(page_size),
                        dtype=torch.uint8,
                        device=DEVICE,
                    )
                    fused_store_cache(
                        x,
                        cache,
                        locs,
                        page_size=page_size,
                        type="flashmla",
                        layout=layout,
                    )
                    ref = reference(x, locs, page_size, num_pages, cache.shape[1])
                    got_data, got_scale = token_rows(cache, layout, page_size, locs)
                    exp_data, exp_scale = token_rows(ref, layout, page_size, locs)
                    self.assertTrue(torch.equal(got_scale, exp_scale))
                    self.assertTrue(torch.equal(got_data, exp_data))
                    # Slots without a token keep their zero bytes.
                    written = torch.zeros(
                        num_pages * page_size, dtype=torch.bool, device=DEVICE
                    )
                    written[locs.long()] = True
                    others = torch.arange(num_pages * page_size, device=DEVICE)
                    data, scale = token_rows(cache, layout, page_size, others[~written])
                    self.assertEqual(int(data.sum()) + int(scale.sum()), 0)

    def test_store_v41(self):
        def reference(x, locs, page_size, num_pages, page_bytes):
            full = torch.zeros(num_pages * page_size, 512, device=DEVICE, dtype=x.dtype)
            full[locs.long()] = x
            return tq.quantize_k_cache_v41(
                full.view(num_pages, page_size, 512), page_bytes=page_bytes
            )

        self._check_store(KVLayout.V41, reference)

    def test_store_v4(self):
        def reference(x, locs, page_size, num_pages, page_bytes):
            ref = torch.zeros(num_pages, page_bytes, dtype=torch.uint8, device=DEVICE)
            set_k_and_s_torch(
                ref, locs, quant_to_nope_fp8_rope_bf16_pack_triton(x), page_size
            )
            return ref

        self._check_store(KVLayout.V4, reference)

    def test_store_rejects_unsupported_layouts(self):
        x = torch.zeros(1, 512, dtype=torch.bfloat16, device=DEVICE)
        locs = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        for layout in (KVLayout.V41_FP4, KVLayout.V41_NEW):
            with self.subTest(layout=layout.name), self.assertRaises(RuntimeError):
                cache = torch.zeros(
                    1, layout.page_bytes(64), dtype=torch.uint8, device=DEVICE
                )
                fused_store_cache(
                    x, cache, locs, page_size=64, type="flashmla", layout=layout
                )


@unittest.skipUnless(_xpu_available(), "needs an Intel XPU")
class TestDSV41KVDequantXPU(CustomTestCase):
    CASES = {
        KVLayout.V41: (tq.quantize_k_cache_v41, tq.dequantize_k_cache_v41),
        KVLayout.V41_FP4: (
            tq.quantize_k_cache_v41_fp4,
            tq.dequantize_k_cache_v41_fp4,
        ),
    }

    def test_quantized_pages(self):
        g = torch.Generator(device=DEVICE).manual_seed(1)
        for layout, (quant, dequant) in self.CASES.items():
            for page_size, num_pages in ((64, 9), (2, 50)):
                for idx_dtype in INDEX_DTYPES:
                    with self.subTest(
                        layout=layout.name, page_size=page_size, idx=idx_dtype
                    ):
                        k = random_rows(num_pages * page_size, g).view(
                            num_pages, page_size, 512
                        )
                        pages = quant(k, page_bytes=layout.page_bytes(page_size))
                        # Random tokens plus the last / first slot of every page pair.
                        bounds = torch.arange(1, num_pages, device=DEVICE) * page_size
                        ids = torch.cat(
                            [
                                torch.randint(
                                    0,
                                    num_pages * page_size,
                                    (777,),
                                    generator=g,
                                    device=DEVICE,
                                ),
                                bounds - 1,
                                bounds,
                            ]
                        ).to(idx_dtype)
                        expect = dequant(pages, page_size).view(-1, 512)[ids.long()]
                        got = dequantize_k_cache_paged_dsv4(
                            pages, ids, page_size, layout=layout
                        )
                        self.assertEqual(tuple(got.shape), (ids.shape[0], 1, 512))
                        self.assertTrue(torch.equal(bits(got), bits(expect[:, None])))

    def test_sliced_output(self):
        """``out`` may be a slice of a larger workspace; the rest stays untouched."""
        g = torch.Generator(device=DEVICE).manual_seed(2)
        page_size, num_pages, n, head = 64, 7, 300, 11
        for layout, (quant, dequant) in self.CASES.items():
            with self.subTest(layout=layout.name):
                k = random_rows(num_pages * page_size, g).view(
                    num_pages, page_size, 512
                )
                pages = quant(k, page_bytes=layout.page_bytes(page_size))
                ids = torch.randint(
                    0, num_pages * page_size, (n,), generator=g, device=DEVICE
                ).to(torch.int32)
                workspace = torch.full(
                    (head + n + 5, 1, 512), 7.0, dtype=torch.bfloat16, device=DEVICE
                )
                out = workspace[head : head + n]
                dequantize_k_cache_paged_dsv4(
                    pages, ids, page_size, out=out, layout=layout
                )
                expect = dequant(pages, page_size).view(-1, 512)[ids.long()]
                self.assertTrue(torch.equal(bits(out), bits(expect[:, None])))
                self.assertTrue(bool((workspace[:head] == 7).all()))
                self.assertTrue(bool((workspace[head + n :] == 7).all()))


if __name__ == "__main__":
    unittest.main()
