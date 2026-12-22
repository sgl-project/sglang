"""Byte-exactness of the V4.1 (fp8 / fp4) FlashMLA KV cache store kernels.

Every store kernel is compared byte for byte with the pure-torch quantizers of
the two formats (dsv41_kv_quant_reference.quantize_k_cache_v41 and
dsv41_kv_quant_reference.quantize_k_cache_v41_fp4), which follow the decode
kernel's own reference quantizer.
"""

import math
import unittest
from typing import Tuple

import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.compress import compress_norm_rope_store
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_k_norm_rope_flashmla,
    fused_rope_inplace,
)
from sglang.kernels.ops.attention.dsv4.rope import set_batched_rope
from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq
from sglang.test.kernels.deepseek_v4.common import make_legacy_context
from sglang.test.test_utils import CustomTestCase

# the V4.1 store kernels are the SM100 / gfx950 JIT kernels; the only Blackwell runner
# config is the four-GPU one
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
# backend-specific: the gfx950 builds of the V4.1 row quantizers, the dequant NaN
# canonicalization and the query rope in the K launch exist only on HIP
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

V41_LAYOUTS = (
    KVLayout.V41,
    KVLayout.V41_FP4,
    KVLayout.V41_NEW,
    KVLayout.V41_FP4_NEW,
)
_QUANT = {
    KVLayout.V41: (tq.quantize_k_cache_v41, tq.dequantize_k_cache_v41),
    KVLayout.V41_FP4: (tq.quantize_k_cache_v41_fp4, tq.dequantize_k_cache_v41_fp4),
}


def _interleaved(layout, quant, dequant):
    """The block-split oracle pair, moved to the interleaved arrangement."""
    shape = (layout.data_bytes, layout.scale_bytes)

    def quant_new(k, page_bytes=None):
        pages = tq.interleave_pages(quant(k), k.shape[1], *shape)
        out = torch.zeros(
            pages.shape[0],
            page_bytes or layout.page_bytes(k.shape[1]),
            dtype=torch.uint8,
            device=pages.device,
        )
        out[:, : pages.shape[1]] = pages
        return out

    def dequant_new(pages, page_size):
        return dequant(tq.deinterleave_pages(pages, page_size, *shape), page_size)

    return quant_new, dequant_new


CASES = {
    layout: (
        _interleaved(layout, *_QUANT[layout.encoding])
        if layout.is_interleaved
        else _QUANT[layout]
    )
    for layout in V41_LAYOUTS
}
REFERENCE = {layout: quant for layout, (quant, _) in CASES.items()}
DEQUANT = {layout: dequant for layout, (_, dequant) in CASES.items()}
# One quantization step, relative: e4m3 has 3 mantissa bits, e2m1 one.
ONE_CODE_RTOL = {layout: 0.51 if layout.is_fp4 else 0.13 for layout in V41_LAYOUTS}


def rope_tail(
    x: torch.Tensor, freqs: torch.Tensor, rope_dim: int, inverse: bool = False
) -> torch.Tensor:
    """Rotate the last rope_dim features of x [T, ..., D] with complex freqs [T, rope_dim // 2]."""
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    tc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    f = freqs.conj() if inverse else freqs
    f = f.view(x.shape[0], *([1] * (x.ndim - 2)), rope_dim // 2)
    rotated = torch.view_as_real(tc * f).flatten(-2).to(x.dtype)
    return torch.cat([head, rotated], dim=-1)


def token_rows(
    pages: torch.Tensor, layout: KVLayout, page_size: int, locs: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The (data row, scale row) bytes of the tokens at locs."""
    locs = locs.long()
    page, offset = locs // page_size, locs % page_size
    data_stride, scale_base, scale_stride = layout.row_addressing(page_size)
    data_cols = torch.arange(layout.data_bytes, device=pages.device)
    scale_cols = torch.arange(layout.scale_bytes, device=pages.device)
    data = pages[page[:, None], offset[:, None] * data_stride + data_cols]
    scale = pages[
        page[:, None],
        scale_base + offset[:, None] * scale_stride + scale_cols,
    ]
    return data, scale


def random_rows(
    n: int, generator: torch.Generator, device: str = "cuda"
) -> torch.Tensor:
    """bf16 rows over a wide dynamic range, with zero, negative-zero and tiny tiles."""
    x = torch.randn(n, 512, generator=generator, device=device, dtype=torch.bfloat16)
    scale = torch.exp2(
        torch.randint(-10, 6, (n, 1), generator=generator, device=device).float()
    )
    x = (x * scale).to(torch.bfloat16)
    if n >= 3:
        x[0, :32] = 0
        x[1, 32:48] = -0.0
        x[2, 100] = -1e-10
    return x


def reference_pages(
    layout: KVLayout,
    page_size: int,
    num_pages: int,
    locs: torch.Tensor,
    values: torch.Tensor,
    page_bytes: int,
) -> torch.Tensor:
    full = torch.zeros(
        num_pages, page_size, 512, device=values.device, dtype=values.dtype
    )
    full.view(-1, 512)[locs.long()] = values
    return REFERENCE[layout](full, page_bytes=page_bytes)


class TestV41ScaleFloor(CustomTestCase):
    def test_scale_floor_follows_act_quant(self):
        """DeepSeek's act_quant floors amax at 1e-4 and then divides by 448, so the
        smallest V41 scale is 2^-22. Flooring the quotient instead gives 2^-13 and
        coarsens every tile whose amax is at most 448 * 2^-14."""

        maxima = [0.0, 2**-20, 2**-14, 2**-12, 1e-3, 0.02, 448 * 2**-14, 0.03, 1.0]
        amax = torch.tensor(maxima, dtype=torch.bfloat16).float()
        want = torch.tensor(
            [2.0 ** math.ceil(math.log2(max(a, 1e-4) / 448)) for a in amax.tolist()]
        )
        self.assertTrue(torch.equal(tq.ceil_pow2_scale(amax), want))
        self.assertEqual(float(tq.ceil_pow2_scale(torch.zeros(1))), 2.0**-22)


def _v41_store_kernels_available() -> bool:
    if not torch.cuda.is_available():
        return False
    if is_hip():
        return is_gfx95_supported()
    return torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(
    _v41_store_kernels_available(), "the V4.1 store kernels need gfx950 or SM100"
)
class TestV41KVStore(CustomTestCase):
    def assert_tokens_equal(self, cache, ref, layout, page_size, locs):
        got_data, got_scale = token_rows(cache, layout, page_size, locs)
        exp_data, exp_scale = token_rows(ref, layout, page_size, locs)
        self.assertTrue(torch.equal(got_scale, exp_scale), "scale rows differ")
        self.assertTrue(torch.equal(got_data, exp_data), "data rows differ")

    def assert_rows_close(self, cache, ref, layout, page_size, locs):
        """For rows that went through the kernel's fp32 RMSNorm: torch sums the
        squares in another order, and the fp32 ulp this can cost is occasionally
        kept by a bf16 rounding boundary and then by the quantizer. Allow a
        one-code difference in a handful of elements."""
        got_data, got_scale = token_rows(cache, layout, page_size, locs)
        exp_data, exp_scale = token_rows(ref, layout, page_size, locs)
        self.assertGreater((got_scale == exp_scale).float().mean().item(), 0.999)
        self.assertGreater((got_data == exp_data).float().mean().item(), 0.999)
        deq_got = DEQUANT[layout](cache, page_size).view(-1, 512)[locs.long()].float()
        deq_exp = DEQUANT[layout](ref, page_size).view(-1, 512)[locs.long()].float()
        torch.testing.assert_close(
            deq_got, deq_exp, rtol=ONE_CODE_RTOL[layout], atol=0.06
        )

    def assert_untouched_zero(self, cache, layout, page_size, locs):
        num_slots = cache.shape[0] * page_size
        written = torch.zeros(num_slots, dtype=torch.bool, device=cache.device)
        written[locs.long()] = True
        others = torch.arange(num_slots, device=cache.device)[~written]
        data, scale = token_rows(cache, layout, page_size, others)
        self.assertEqual(int(data.sum()) + int(scale.sum()), 0)

    def test_fused_store_cache(self):
        """Ragged page fills: a random subset of slots is written, the rest stays zero."""

        g = torch.Generator(device="cuda").manual_seed(0)
        for layout in V41_LAYOUTS:
            # A full page and a padded 2-token page, each with one index dtype
            # (the layout, the pad and the dtype are the three template axes).
            for page_size, num_pages, n, idx_dtype in (
                (64, 9, 333, torch.int32),
                (2, 40, 37, torch.int64),
            ):
                with self.subTest(
                    layout=layout.name, page_size=page_size, idx=idx_dtype
                ):
                    x = random_rows(n, g)
                    locs = torch.randperm(
                        num_pages * page_size, generator=g, device="cuda"
                    )[:n].to(idx_dtype)
                    cache = torch.zeros(
                        num_pages,
                        layout.page_bytes(page_size),
                        dtype=torch.uint8,
                        device="cuda",
                    )
                    fused_store_cache(
                        x,
                        cache,
                        locs,
                        page_size=page_size,
                        type="flashmla",
                        layout=layout,
                    )
                    ref = reference_pages(
                        layout, page_size, num_pages, locs, x, cache.shape[1]
                    )
                    self.assert_tokens_equal(cache, ref, layout, page_size, locs)
                    self.assert_untouched_zero(cache, layout, page_size, locs)

    def test_fused_store_cache_skips_negative_indices(self):
        """Negative sentinel indices must be skipped without writing before `cache`."""

        g = torch.Generator(device="cuda").manual_seed(42)
        page_size = 64
        num_pages = 2
        for store_type, layouts, width in (
            ("flashmla", (KVLayout.V4, *V41_LAYOUTS), 512),
            ("indexer", (KVLayout.V4,), 128),
        ):
            for layout in layouts:
                page_bytes = (
                    layout.page_bytes(page_size)
                    if store_type == "flashmla"
                    else 132 * page_size
                )
                for idx_dtype in (torch.int32, torch.int64):
                    with self.subTest(
                        store_type=store_type, layout=layout.name, idx=idx_dtype
                    ):
                        x = torch.randn(
                            4, width, generator=g, device="cuda", dtype=torch.bfloat16
                        )
                        buf = torch.zeros(
                            num_pages + 1, page_bytes, dtype=torch.uint8, device="cuda"
                        )
                        buf[0].fill_(0xA5)
                        cache = buf[1:]
                        locs = torch.tensor(
                            [-1, 5, -1, 70], dtype=idx_dtype, device="cuda"
                        )
                        fused_store_cache(
                            x,
                            cache,
                            locs,
                            page_size=page_size,
                            type=store_type,
                            layout=layout,
                        )
                        self.assertTrue(
                            bool((buf[0] == 0xA5).all()),
                            "negative index wrote before cache base address",
                        )
                        if store_type == "flashmla" and layout in REFERENCE:
                            valid_mask = locs >= 0
                            ref = reference_pages(
                                layout,
                                page_size,
                                num_pages,
                                locs[valid_mask],
                                x[valid_mask],
                                cache.shape[1],
                            )
                            self.assert_tokens_equal(
                                cache, ref, layout, page_size, locs[valid_mask]
                            )
                            self.assert_untouched_zero(
                                cache, layout, page_size, locs[valid_mask]
                            )

    def test_fused_store_cache_with_rope(self):
        """The in-kernel RoPE tail equals rope_tail (bf16-rounded) before quantizing,
        so the fp4 cache holds exactly fake_quant_compressed_kv(rope_tail(x))."""

        g = torch.Generator(device="cuda").manual_seed(1)
        page_size, num_pages, n = 64, 5, 200
        for layout in V41_LAYOUTS:
            with self.subTest(layout=layout.name):
                x = random_rows(n, g)
                angles = torch.randn(n, 32, generator=g, device="cuda")
                freqs = torch.polar(torch.ones_like(angles), angles)
                locs = torch.randperm(
                    num_pages * page_size, generator=g, device="cuda"
                )[:n]
                cache = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device="cuda",
                )
                fused_store_cache(
                    x,
                    cache,
                    locs,
                    page_size=page_size,
                    type="flashmla",
                    layout=layout,
                    freqs_cis=freqs,
                )
                rotated = rope_tail(x, freqs, 64)
                ref = reference_pages(
                    layout, page_size, num_pages, locs, rotated, cache.shape[1]
                )
                self.assert_tokens_equal(cache, ref, layout, page_size, locs)
                if layout.is_fp4:
                    deq = DEQUANT[layout](cache, page_size).view(-1, 512)[locs]
                    self.assertTrue(torch.equal(deq, fake_quant_compressed_kv(rotated)))

    def test_boundary_tiles(self):
        """Tie, saturation and subnormal-scale tiles follow the reference. (NaN / inf
        rows are not fed: the kernels do not reproduce the reference's handling of them.)"""

        maxima = [
            0,
            2**-20,
            2**-12,
            0.02,
            6 * 2**-9,
            6 * 1.0625,
            6 * 1.1875,
            6 * 448,
            1e6,
            8.25,
            448.0,
            449.0,
        ]
        rows = []
        for m in maxima:
            row = torch.full((512,), m, dtype=torch.bfloat16)
            row[1::2] *= -1
            row[64:80] = torch.tensor(
                [8.25, 4.125, 3.4375, -4.8125, 0.0, -0.0, 2.5, -3.5] * 2,
                dtype=torch.bfloat16,
            )
            rows.append(row)
        x = torch.stack(rows).cuda()
        n = x.shape[0]
        page_size = 16
        locs = torch.arange(n, device="cuda", dtype=torch.int32)
        for layout in V41_LAYOUTS:
            with self.subTest(layout=layout.name):
                cache = torch.zeros(
                    1, layout.page_bytes(page_size), dtype=torch.uint8, device="cuda"
                )
                fused_store_cache(
                    x, cache, locs, page_size=page_size, type="flashmla", layout=layout
                )
                ref = reference_pages(layout, page_size, 1, locs, x, cache.shape[1])
                self.assert_tokens_equal(cache, ref, layout, page_size, locs)
                self.assert_untouched_zero(cache, layout, page_size, locs)

    def test_fused_k_norm_rope_store(self):
        """The fused RMSNorm + RoPE + store (the SWA write) equals norm -> rope_tail ->
        fused_store_cache: exact-norm rows bitwise against the torch quantizer, and
        general rows bitwise against the unfused kernel chain."""

        # 300 tokens take the block-per-token kernel, 4097 the warp-per-token one; an odd
        # count leaves half of the last wave64 idle on HIP.
        for n, num_pages in ((300, 3), (4097, 20)):
            with self.subTest(tokens=n):
                self._check_fused_k_norm_rope_store(n, num_pages)

    def _check_fused_k_norm_rope_store(self, n, num_pages):
        g = torch.Generator(device="cuda").manual_seed(2)
        page_size = 256
        angles = torch.randn(1024, 32, generator=g, device="cuda")
        freqs_table = torch.polar(torch.ones_like(angles), angles)
        pos = torch.randint(
            0, 1024, (n,), generator=g, device="cuda", dtype=torch.int64
        )
        locs = torch.randperm(num_pages * page_size, generator=g, device="cuda")[:n].to(
            torch.int32
        )
        locs[7] = -1  # a row without a write target is skipped
        valid = locs >= 0
        for layout in V41_LAYOUTS:
            with self.subTest(layout=layout.name, rows="exact-norm"):
                # x = +-2^k per row with eps = 0 normalizes to +-1 exactly, so the
                # normed row is sign * weight and the reference is exact.
                signs = torch.where(
                    torch.rand(n, 512, generator=g, device="cuda") < 0.5, -1.0, 1.0
                )
                k = torch.randint(-6, 6, (n, 1), generator=g, device="cuda").float()
                x = (signs * torch.exp2(k)).to(torch.bfloat16)
                w = (
                    torch.randn(512, generator=g, device="cuda")
                    * torch.exp2(
                        torch.randint(-6, 4, (512,), generator=g, device="cuda").float()
                    )
                ).to(torch.bfloat16)
                cache = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device="cuda",
                )
                fused_k_norm_rope_flashmla(
                    x, w, 0.0, freqs_table, pos, locs, cache, page_size, layout=layout
                )
                rotated = rope_tail(
                    (signs * w.float()).to(torch.bfloat16), freqs_table[pos], 64
                )
                ref = reference_pages(
                    layout,
                    page_size,
                    num_pages,
                    locs[valid],
                    rotated[valid],
                    cache.shape[1],
                )
                self.assert_tokens_equal(cache, ref, layout, page_size, locs[valid])
                self.assert_untouched_zero(cache, layout, page_size, locs[valid])
            with self.subTest(layout=layout.name, rows="general"):
                x = (torch.randn(n, 512, generator=g, device="cuda") * 3).to(
                    torch.bfloat16
                )
                w = (torch.randn(512, generator=g, device="cuda") * 0.3 + 1).to(
                    torch.bfloat16
                )
                eps = 1e-6
                cache = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device="cuda",
                )
                fused_k_norm_rope_flashmla(
                    x, w, eps, freqs_table, pos, locs, cache, page_size, layout=layout
                )
                xf = x.float()
                normed = (
                    xf
                    * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    * w.float()
                ).to(torch.bfloat16)
                rotated = rope_tail(normed, freqs_table[pos], 64)
                unfused = torch.zeros_like(cache)
                fused_store_cache(
                    rotated[valid],
                    unfused,
                    locs[valid],
                    page_size=page_size,
                    type="flashmla",
                    layout=layout,
                )
                self.assert_rows_close(cache, unfused, layout, page_size, locs[valid])

    def test_compress_norm_rope_store(self):
        """The ratio-4 / ratio-128 writer (norm + RoPE + store from a decode plan) in
        the V4.1 layouts: bitwise on exact-norm rows, one-code close on general rows."""

        g = torch.Generator(device="cuda").manual_seed(5)
        ratio = 4
        angles = torch.randn(4096, 32, generator=g, device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)
        n, page_size, num_pages = 150, 64, 8
        for layout in V41_LAYOUTS:
            seq_lens = (
                torch.randint(
                    1, 1000, (n,), generator=g, device="cuda", dtype=torch.int64
                )
                * ratio
            )
            seq_lens[3] += 1  # not a group boundary: writes nothing
            plan = make_legacy_context(n, ratio).make_decode_plan(seq_lens)
            valid = seq_lens % ratio == 0
            pos = seq_lens - ratio
            out_loc = torch.randperm(num_pages * page_size, generator=g, device="cuda")[
                :n
            ].to(torch.int64)
            with self.subTest(
                layout=layout.name, page_size=page_size, rows="exact-norm"
            ):
                signs = torch.where(
                    torch.rand(n, 512, generator=g, device="cuda") < 0.5, -1.0, 1.0
                )
                k = torch.randint(-6, 6, (n, 1), generator=g, device="cuda").float()
                kv = (signs * torch.exp2(k)).to(torch.bfloat16)
                w = (
                    torch.randn(512, generator=g, device="cuda")
                    * torch.exp2(
                        torch.randint(-6, 4, (512,), generator=g, device="cuda").float()
                    )
                ).to(torch.bfloat16)
                cache = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device="cuda",
                )
                compress_norm_rope_store(
                    kv,
                    plan,
                    norm_weight=w,
                    norm_eps=0.0,
                    freq_cis=freqs,
                    out_loc=out_loc,
                    kvcache=cache,
                    page_size=page_size,
                    layout=layout,
                )
                rotated = rope_tail(
                    (signs * w.float()).to(torch.bfloat16), freqs[pos], 64
                )
                ref = reference_pages(
                    layout,
                    page_size,
                    num_pages,
                    out_loc[valid],
                    rotated[valid],
                    cache.shape[1],
                )
                self.assert_tokens_equal(cache, ref, layout, page_size, out_loc[valid])
                self.assert_untouched_zero(cache, layout, page_size, out_loc[valid])
            with self.subTest(layout=layout.name, page_size=page_size, rows="general"):
                eps = 1e-6
                kv = (torch.randn(n, 512, generator=g, device="cuda") * 2).to(
                    torch.bfloat16
                )
                w = (torch.randn(512, generator=g, device="cuda") * 0.3 + 1).to(
                    torch.bfloat16
                )
                cache = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device="cuda",
                )
                compress_norm_rope_store(
                    kv,
                    plan,
                    norm_weight=w,
                    norm_eps=eps,
                    freq_cis=freqs,
                    out_loc=out_loc,
                    kvcache=cache,
                    page_size=page_size,
                    layout=layout,
                )
                xf = kv.float()
                normed = (
                    xf
                    * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    * w.float()
                ).to(torch.bfloat16)
                rotated = rope_tail(normed, freqs[pos], 64)
                ref = reference_pages(
                    layout,
                    page_size,
                    num_pages,
                    out_loc[valid],
                    rotated[valid],
                    cache.shape[1],
                )
                self.assert_rows_close(cache, ref, layout, page_size, out_loc[valid])


def bits(t: torch.Tensor) -> torch.Tensor:
    """bf16 as int16, so that -0.0 and NaN payloads compare exactly."""
    return t.contiguous().view(torch.int16)


@unittest.skipUnless(
    _v41_store_kernels_available(), "the V4.1 dequant kernels need gfx950 or SM100"
)
class TestV41KVDequant(CustomTestCase):
    def _gather_ref(self, dequant, pages, page_size, ids):
        return dequant(pages, page_size).view(-1, 512)[ids.long()].unsqueeze(1)

    def test_quantized_pages(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for layout, (quant, dequant) in CASES.items():
            for page_size, num_pages in ((64, 9), (2, 50)):
                with self.subTest(layout=layout.name, page_size=page_size):
                    k = torch.randn(
                        num_pages,
                        page_size,
                        512,
                        generator=g,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    k = (
                        k
                        * torch.exp2(
                            torch.randint(
                                -12,
                                6,
                                (num_pages, page_size, 1),
                                generator=g,
                                device="cuda",
                            ).float()
                        )
                    ).to(torch.bfloat16)
                    k[0, 0, :32] = 0
                    k[0, 0, 32:48] = -0.0
                    pages = quant(k, page_bytes=layout.page_bytes(page_size))
                    ids = torch.randint(
                        0,
                        num_pages * page_size,
                        (777,),
                        generator=g,
                        device="cuda",
                        dtype=torch.int32,
                    )
                    got = dequantize_k_cache_paged_dsv4(
                        pages, ids, page_size, layout=layout
                    )
                    self.assertTrue(
                        torch.equal(
                            bits(got),
                            bits(self._gather_ref(dequant, pages, page_size, ids)),
                        )
                    )
                    # The fp4 cache dequantizes to the model's fake-quantized value
                    # (compared by value: the fake quant maps an exact -0.0 to +0.0).
                    if layout.is_fp4:
                        expect = fake_quant_compressed_kv(
                            k.view(-1, 512)[ids.long()]
                        ).unsqueeze(1)
                        self.assertTrue(torch.equal(got, expect))

    def test_random_bytes_and_workspace_slice(self):
        """Arbitrary payload bytes (scales in the quantizer's range) and an
        out that is a strided slice of a larger workspace."""
        g = torch.Generator(device="cuda").manual_seed(1)
        for layout, (_, dequant) in CASES.items():
            page_size, num_pages = 64, 7
            with self.subTest(layout=layout.name):
                pages = torch.randint(
                    0,
                    256,
                    (num_pages, layout.page_bytes(page_size)),
                    generator=g,
                    dtype=torch.uint8,
                    device="cuda",
                )
                if not layout.is_fp4:
                    _, scale_base, scale_stride = layout.row_addressing(page_size)
                    cols = scale_base + torch.arange(page_size)[:, None] * scale_stride
                    cols = (cols + torch.arange(layout.scale_bytes)).flatten().cuda()
                    pages[:, cols] = torch.randint(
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
                    (300,),
                    generator=g,
                    device="cuda",
                    dtype=torch.int64,
                )
                ref = self._gather_ref(dequant, pages, page_size, ids)
                workspace = torch.zeros(
                    305, 1, 512, dtype=torch.bfloat16, device="cuda"
                )
                out = dequantize_k_cache_paged_dsv4(
                    pages, ids, page_size, out=workspace[5:], layout=layout
                )
                # NaN payloads (fp8 0x7F / e4m3 NaN scales) compare through their bits.
                self.assertTrue(torch.equal(bits(workspace[5:]), bits(ref)))
                self.assertEqual(int(workspace[:5].abs().sum()), 0)


HEAD_DIM, ROPE_DIM = 512, 64
# the pool under test: one page size for the SWA and the compressed caches
PAGE_SIZE = 256
FULL_SIZE = 4 * PAGE_SIZE


@unittest.skipUnless(
    is_hip() and is_gfx95_supported(),
    "the query rope rides the HIP K launch; its bitwise parity with the flat rope"
    " kernel is claimed on gfx950 only",
)
class TestFusedKNormRopeFlashMLA(CustomTestCase):
    def test_query_rope_in_the_k_launch(self):
        """With q the K launch must rope every query head's trailing ROPE_DIM bitwise
        like the flat rope kernel, leave the cache bytes and the nope part untouched,
        and rope rows without a slot."""
        dev = "cuda"
        num_tokens, heads, pos_dtype, seed = 300, 16, torch.int32, 2
        for layout in (KVLayout.V4, KVLayout.V41):
            with self.subTest(layout=layout):
                torch.manual_seed(seed)
                kv = torch.randn(num_tokens, HEAD_DIM, device=dev, dtype=torch.bfloat16)
                weight = (1 + 0.1 * torch.randn(HEAD_DIM, device=dev)).to(
                    torch.bfloat16
                )
                angles = torch.rand(8192, ROPE_DIM // 2, device=dev) * 2 * math.pi
                freqs_cis = torch.polar(torch.ones_like(angles), angles)
                positions = torch.randint(0, 8192, (num_tokens,), device=dev).to(
                    pos_dtype
                )
                out_loc = torch.randperm(FULL_SIZE, device=dev)[:num_tokens]
                out_loc = out_loc.to(torch.int32)
                out_loc[1] = -1
                page_bytes = layout.page_bytes(PAGE_SIZE)
                cache = torch.zeros(
                    FULL_SIZE // PAGE_SIZE, page_bytes, device=dev, dtype=torch.uint8
                )
                cache_q = cache.clone()
                q = (torch.randn(num_tokens, heads, HEAD_DIM, device=dev) * 3).to(
                    torch.bfloat16
                )
                expected = q.clone()
                # The model's standalone query rope (batched flat kernel).
                set_batched_rope(True)
                self.addCleanup(set_batched_rope, False)
                fused_rope_inplace(
                    expected[..., -ROPE_DIM:], None, freqs_cis, positions
                )
                got = q.clone()
                fused_k_norm_rope_flashmla(
                    kv,
                    weight,
                    1e-6,
                    freqs_cis,
                    positions,
                    out_loc,
                    cache,
                    PAGE_SIZE,
                    layout=layout,
                )
                fused_k_norm_rope_flashmla(
                    kv,
                    weight,
                    1e-6,
                    freqs_cis,
                    positions,
                    out_loc,
                    cache_q,
                    PAGE_SIZE,
                    q=got,
                    layout=layout,
                )
                self.assertTrue(torch.equal(got, expected))
                self.assertTrue(torch.equal(cache_q, cache))


if __name__ == "__main__":
    unittest.main()
