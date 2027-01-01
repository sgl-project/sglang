"""The DeepSeek-V4 / V4.1 FlashMLA KV cache paths on XPU.

The V4 store and the fused V4 / V41 RMSNorm + RoPE + store are sgl-kernel-xpu's
``fused_store_cache_flashmla`` and ``fused_k_norm_rope_flashmla``; the V41 and
interleaved V41_NEW stores (V41_NEW is the layout the XPU sparse MLA reads) of
already rotated rows or, for compressed KV, of the un-rotated latent with RoPE +
FP4 fake quantization in the same launch, and the V4.1 dequant run Triton
kernels on Triton-XPU; they are checked byte for byte against the pure-torch quantizers the
CUDA tests use. The V41_NEW RMSNorm + RoPE + store is a fused KV insert
behind sgl-kernel-xpu's ``fused_k_norm_rope_flashmla``, on a build whose FlashMLA
reads V41_NEW (``flash_mla_features().v41_new_cache``). Also
covers the V4.1 query RoPE and the XPU KV layout selection.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_dsv4,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_k_norm_rope_flashmla,
    fused_q_norm_rope,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4
from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq
from sglang.test.kernels.deepseek_v4.k_cache_reference import (
    quant_to_nope_fp8_rope_bf16_pack_triton,
    set_k_and_s_torch,
)
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=30, suite="extra-test-1-gpu-xpu")

DEVICE = "xpu"
INDEX_DTYPES = (torch.int32, torch.int64)
# (page_size, num_pages, tokens): a full 64-token page and a padded 2-token page.
STORE_SHAPES = ((64, 9, 333), (2, 40, 37))


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _v41_new_cache_supported() -> bool:
    try:
        from sgl_kernel import flash_mla_features
    except ImportError:
        return False
    return flash_mla_features().v41_new_cache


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


def random_freqs(n: int, g: torch.Generator) -> torch.Tensor:
    angles = torch.randn(n, 32, generator=g, device=DEVICE)
    return torch.polar(torch.ones_like(angles), angles)


def rope_tail(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate the last 64 features of x [T, ..., D] with complex freqs [T, 32] in
    fp32 and round once to x.dtype."""
    head, tail = x[..., :-64], x[..., -64:]
    tc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    f = freqs.view(x.shape[0], *([1] * (x.ndim - 2)), 32)
    rotated = torch.view_as_real(tc * f).flatten(-2).to(x.dtype)
    return torch.cat([head, rotated], dim=-1)


def bits(t: torch.Tensor) -> torch.Tensor:
    """bf16 as int16, so that -0.0 compares exactly."""
    return t.contiguous().view(torch.int16)


def quantize_v41_new(k: torch.Tensor, page_bytes=None) -> torch.Tensor:
    """The V41 oracle's bytes in the interleaved V41_NEW arrangement."""
    page_size = k.shape[1]
    pages = tq.interleave_pages(tq.quantize_k_cache_v41(k), page_size, 512, 16)
    assert page_bytes is None or page_bytes == pages.shape[1]
    return pages


def dequantize_v41_new(pages: torch.Tensor, page_size: int) -> torch.Tensor:
    return tq.dequantize_k_cache_v41(
        tq.deinterleave_pages(pages, page_size, 512, 16), page_size
    )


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

    def test_store_v41_new(self):
        """The interleaved store puts each token's scales right after its data, the
        arrangement the XPU sparse MLA reads; same bytes as the V41 oracle,
        re-arranged."""

        def reference(x, locs, page_size, num_pages, page_bytes):
            full = torch.zeros(num_pages * page_size, 512, device=DEVICE, dtype=x.dtype)
            full[locs.long()] = x
            return quantize_v41_new(
                full.view(num_pages, page_size, 512), page_bytes=page_bytes
            )

        self._check_store(KVLayout.V41_NEW, reference)

    def test_store_v41_new_rope_fake_quant(self):
        """Compressed KV with freqs: the one Triton launch (RoPE + FP4 fake quant +
        MXFP8 store) writes the bytes of _rope_fq4(compressed_kv=True) + the store."""
        g = torch.Generator(device=DEVICE).manual_seed(7)
        layout = KVLayout.V41_NEW
        for page_size, num_pages, n in STORE_SHAPES:
            with self.subTest(page_size=page_size):
                # Post-RMSNorm magnitudes; no subnormals (the reference and the
                # kernel may flush those differently).
                x = (torch.randn(n, 512, generator=g, device=DEVICE) * 2).to(
                    torch.bfloat16
                )
                x[0, :16] = 0
                x[1, 16:32] = -0.0
                freqs = random_freqs(n, g)
                locs = torch.randperm(
                    num_pages * page_size, generator=g, device=DEVICE
                )[:n].to(torch.int32)
                locs[3] = -1
                ref = torch.zeros(
                    num_pages,
                    layout.page_bytes(page_size),
                    dtype=torch.uint8,
                    device=DEVICE,
                )
                got = torch.zeros_like(ref)
                fused_store_cache(
                    _rope_fq4(x, freqs, 64, compressed_kv=True),
                    ref,
                    locs,
                    page_size=page_size,
                    type="flashmla",
                    layout=layout,
                )
                fused_store_cache(
                    x,
                    got,
                    locs,
                    page_size=page_size,
                    type="flashmla",
                    layout=layout,
                    freqs_cis=freqs,
                )
                self.assertTrue(torch.equal(got, ref))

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
        for layout in (KVLayout.V41_FP4, KVLayout.V41_FP4_NEW):
            with (
                self.subTest(layout=layout.name),
                self.assertRaises((RuntimeError, AssertionError)),
            ):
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
        KVLayout.V41_NEW: (quantize_v41_new, dequantize_v41_new),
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


@unittest.skipUnless(_xpu_available(), "needs an Intel XPU")
class TestDSV41NormRopeXPU(CustomTestCase):
    def test_k_norm_rope_store_v41(self):
        """The fused RMSNorm + RoPE + V41 store equals norm -> rope -> fused_store_cache."""
        g = torch.Generator(device=DEVICE).manual_seed(3)
        page_size = 256
        freqs = random_freqs(1024, g)
        for n, num_pages in ((300, 3), (4097, 20)):
            with self.subTest(tokens=n):
                pos = torch.randint(0, 1024, (n,), generator=g, device=DEVICE)
                locs = torch.randperm(
                    num_pages * page_size, generator=g, device=DEVICE
                )[:n].to(torch.int32)
                locs[7] = -1  # a row without a write target is skipped
                valid = locs >= 0
                x = (torch.randn(n, 512, generator=g, device=DEVICE) * 3).to(
                    torch.bfloat16
                )
                w = (torch.randn(512, generator=g, device=DEVICE) * 0.3 + 1).to(
                    torch.bfloat16
                )
                cache = torch.zeros(
                    num_pages,
                    KVLayout.V41.page_bytes(page_size),
                    dtype=torch.uint8,
                    device=DEVICE,
                )
                fused_k_norm_rope_flashmla(
                    x, w, 1e-6, freqs, pos, locs, cache, page_size, layout="v41"
                )
                xf = x.float()
                normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
                normed = (normed * w.float()).to(torch.bfloat16)
                rotated = rope_tail(normed, freqs[pos])
                unfused = torch.zeros_like(cache)
                fused_store_cache(
                    rotated[valid],
                    unfused,
                    locs[valid],
                    page_size=page_size,
                    type="flashmla",
                    layout=KVLayout.V41,
                )
                # fp32 RMSNorm summation order may move a value on a rounding
                # boundary by one code.
                self.assertGreater((cache == unfused).float().mean().item(), 0.999)
                got = dequantize_k_cache_paged_dsv4(
                    cache, locs[valid], page_size, layout=KVLayout.V41
                )
                ref = dequantize_k_cache_paged_dsv4(
                    unfused, locs[valid], page_size, layout=KVLayout.V41
                )
                torch.testing.assert_close(
                    got.float(), ref.float(), rtol=0.13, atol=0.06
                )

    @unittest.skipUnless(
        _v41_new_cache_supported(), "this sgl-kernel-xpu does not write V41_NEW"
    )
    def test_k_norm_rope_store_v41_new_matches_v41(self):
        """The V41_NEW path (RMSNorm, then the fused RoPE + MXFP8 + insert) writes
        the bytes of sgl-kernel-xpu's fused V41 kernel, re-arranged per token. The
        V41_NEW insert clamps the scale as ``max(amax, 1e-4) / 448`` rather than
        ``max(amax / 448, 1e-4)``; the two differ only for 32-value blocks with
        amax < 0.0448 (none in these rows), and both decode consistently."""
        g = torch.Generator(device=DEVICE).manual_seed(6)
        page_size, num_pages, n = 256, 20, 4097
        freqs = random_freqs(1024, g)
        pos = torch.randint(0, 1024, (n,), generator=g, device=DEVICE)
        locs = torch.randperm(num_pages * page_size, generator=g, device=DEVICE)[:n].to(
            torch.int32
        )
        locs[7] = -1
        x = (torch.randn(n, 512, generator=g, device=DEVICE) * 3).to(torch.bfloat16)
        w = (torch.randn(512, generator=g, device=DEVICE) * 0.3 + 1).to(torch.bfloat16)
        caches = {}
        for layout in (KVLayout.V41, KVLayout.V41_NEW):
            caches[layout] = torch.zeros(
                num_pages,
                layout.page_bytes(page_size),
                dtype=torch.uint8,
                device=DEVICE,
            )
            fused_k_norm_rope_flashmla(
                x, w, 1e-6, freqs, pos, locs, caches[layout], page_size, layout=layout
            )
        split = tq.deinterleave_pages(caches[KVLayout.V41_NEW], page_size, 512, 16)
        block = caches[KVLayout.V41][:, : page_size * 528]
        # fp32 RMSNorm summation order may move a value on a rounding boundary by
        # one code.
        self.assertGreater((split == block).float().mean().item(), 0.999)
        valid = locs[locs >= 0]
        got = dequantize_k_cache_paged_dsv4(
            caches[KVLayout.V41_NEW], valid, page_size, layout=KVLayout.V41_NEW
        )
        ref = dequantize_k_cache_paged_dsv4(
            caches[KVLayout.V41], valid, page_size, layout=KVLayout.V41
        )
        torch.testing.assert_close(got.float(), ref.float(), rtol=0.13, atol=0.06)

    def test_k_norm_rope_rejects_unsupported_layouts(self):
        g = torch.Generator(device=DEVICE).manual_seed(4)
        x = torch.zeros(1, 512, dtype=torch.bfloat16, device=DEVICE)
        pos = torch.zeros(1, dtype=torch.int64, device=DEVICE)
        locs = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        for layout in (KVLayout.V41_FP4, KVLayout.V41_FP4_NEW):
            with self.subTest(layout=layout.name), self.assertRaises(AssertionError):
                cache = torch.zeros(
                    1, layout.page_bytes(64), dtype=torch.uint8, device=DEVICE
                )
                fused_k_norm_rope_flashmla(
                    x, x[0], 1e-6, random_freqs(4, g), pos, locs, cache, 64, layout
                )

    def test_q_rope_without_norm(self):
        """eps=None (the V4.1 query): RoPE the tail only, out of place, in place, into
        an fp8 output and into the head slice of a padded buffer, as _compute_q_b
        passes ``q_padded[:, :n_local_heads, :]``."""
        g = torch.Generator(device=DEVICE).manual_seed(5)
        freqs = random_freqs(4096, g)
        for tokens, heads in ((1, 64), (7, 16), (333, 64)):
            with self.subTest(tokens=tokens, heads=heads):
                q = torch.randn(tokens, heads, 512, generator=g, device=DEVICE).to(
                    torch.bfloat16
                )
                pos = torch.randint(0, 4096, (tokens,), generator=g, device=DEVICE)
                ref = rope_tail(q, freqs[pos])
                out = torch.empty_like(q)
                fused_q_norm_rope(q, out, None, freqs, pos)
                inplace = q.clone()
                fused_q_norm_rope(inplace, inplace, None, freqs, pos)
                fp8 = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=DEVICE)
                fused_q_norm_rope(q, fp8, None, freqs, pos)
                padded = torch.full(
                    (tokens, heads + 16, 512), 7.0, dtype=q.dtype, device=DEVICE
                )
                fused_q_norm_rope(q, padded[:, :heads], None, freqs, pos)
                for got in (out, inplace):
                    self.assertTrue(torch.equal(got[..., :-64], q[..., :-64]))
                    torch.testing.assert_close(
                        got.float(), ref.float(), rtol=1.6e-2, atol=1e-2
                    )
                self.assertTrue(torch.equal(inplace, out))
                self.assertTrue(torch.equal(fp8, out.to(torch.float8_e4m3fn)))
                self.assertTrue(torch.equal(padded[:, :heads], out))
                self.assertTrue(bool((padded[:, heads:] == 7).all()))


class TestDSV4KVLayoutSelectionXPU(CustomTestCase):
    def _select(self, mode, option="auto", v41_new=True):
        exec_ = SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="flashmla"))
        with (
            mock.patch.object(pool, "_is_xpu", True),
            mock.patch.object(pool, "get_exec", return_value=exec_),
            mock.patch.object(pool, "_xpu_reads_v41_new_cache", return_value=v41_new),
            envs.SGLANG_DSV4_KV_LAYOUT.override(mode),
            envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override(option),
        ):
            return pool.select_dsv4_kv_layout()

    def test_select(self):
        """The XPU FlashMLA reads the interleaved V4.1 layout only, so the
        block-split v41 would decode garbage silently and must be rejected; auto
        takes V41_NEW only on a build that reads it."""
        self.assertEqual(self._select("auto"), (KVLayout.V41_NEW, "fp8"))
        self.assertEqual(self._select("auto", v41_new=False), (KVLayout.V4, None))
        self.assertEqual(self._select("v4"), (KVLayout.V4, None))
        self.assertEqual(self._select("v41_new"), (KVLayout.V41_NEW, "fp8"))
        self.assertEqual(self._select("v41_new", "fp8"), (KVLayout.V41_NEW, "fp8"))
        self.assertEqual(self._select("v4", v41_new=False), (KVLayout.V4, None))
        for mode, option, v41_new in (
            ("v41", "auto", True),
            ("v41_new", "fp4", True),
            ("auto", "fp4", True),
            # A build without V41_NEW reads the 584 B V4 layout only.
            ("v41_new", "auto", False),
        ):
            with (
                self.subTest(mode=mode, option=option, v41_new=v41_new),
                self.assertRaises(AssertionError),
            ):
                self._select(mode, option, v41_new=v41_new)

    def _make_pool(self, ratios, kv_source_layers, kv_layout):
        page_size = 256
        override = get_context().override_server_args(page_size=page_size)
        override.install()
        self.addCleanup(override.restore)
        return pool.DeepSeekV4TokenToKVPool(
            max_num_reqs=16,
            swa_size=4 * page_size,
            c4_size=page_size if 4 in ratios else 0,
            c128_size=page_size if 128 in ratios else 0,
            c4_state_pool_size=16 if 4 in ratios else 0,
            c128_state_pool_size=16 if 128 in ratios else 0,
            page_size=page_size,
            swa_page_size=page_size,
            dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=len(ratios),
            device=DEVICE,
            enable_memory_saver=False,
            compression_ratios=ratios,
            kv_source_layers=kv_source_layers,
            full_size=4 * page_size,
            kv_layout=kv_layout,
            compressed_kv_layout="fp8",
        )

    @unittest.skipUnless(_xpu_available(), "needs an Intel XPU")
    def test_c4_c128_pool_rejects_v41(self):
        """The XPU C4 / C128 compressor writes V4 only, so such a pool rejects V4.1
        up front; the ratio 1 / 2 caches of DSV4.1 follow the interleaved main
        cache, as the XPU sparse MLA reads extra_k_cache in the same arrangement."""
        with self.assertRaises(ValueError):
            self._make_pool([0, 4, 128], [], KVLayout.V41_NEW)
        dsv41 = self._make_pool([0, 0, 2, 1, 1], [2, 3], KVLayout.V41_NEW)
        for ratio in (1, 2):
            self.assertIs(dsv41.kv_pools[ratio].kv_layout, KVLayout.V41_NEW)


if __name__ == "__main__":
    unittest.main()
