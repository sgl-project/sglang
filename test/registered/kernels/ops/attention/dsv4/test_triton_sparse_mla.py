"""The Triton sparse MLA (the SM80 DeepSeek-V4 attention) against a
dequantize-then-softmax torch reference, over the block-split V4.1 caches and a
flat bf16 workspace. Runs on any CUDA GPU from SM80: the kernel decodes the fp8
and fp4 bytes with integer ops.

Bit-exact checks: a token's output does not depend on the other tokens in the
batch or on the call, and in the split kernel the paged read gives the same
bits as attending over the same keys dequantized into a flat workspace.

Batches up to ``SPLIT_TOKENS`` tokens take the split kernel, larger ones the
one-program kernel. The two sum in different orders, so a token's bits can
change when its batch crosses the bound; ``test_split_bound`` checks that they
agree to rounding there and reports how many tokens' bits changed.
"""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.triton_sparse_mla import (
    SPLIT_TOKENS,
    triton_sparse_mla,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4 import dsv41_kv_quant_reference as tq
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_HAS_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
PAGE_SIZE = 256
SCALE = 512**-0.5

_FORMATS = {
    KVLayout.V41: (tq.quantize_k_cache_v41, tq.dequantize_k_cache_v41),
    KVLayout.V41_FP4: (tq.quantize_k_cache_v41_fp4, tq.dequantize_k_cache_v41_fp4),
}


def _cache(layout: KVLayout, num_pages: int, g: torch.Generator):
    """(the [pages, page_size, 1, bytes] view the backend passes, the
    dequantized keys [pages * page_size, 512] bf16)."""
    quant, dequant = _FORMATS[layout]
    k = torch.randn(num_pages, PAGE_SIZE, 512, generator=g, device="cuda") * 0.3
    pages = quant(k.to(torch.bfloat16), page_bytes=layout.page_bytes(PAGE_SIZE))
    view = pages[:, : PAGE_SIZE * layout.bytes_per_token].view(
        num_pages, PAGE_SIZE, 1, layout.bytes_per_token
    )
    return view, dequant(pages, PAGE_SIZE).view(-1, 512)


def _indices(tokens, width, slots, g):
    idx = torch.randint(
        -1, slots, (tokens, width), generator=g, dtype=torch.int32, device="cuda"
    )
    lens = torch.randint(
        1, width + 1, (tokens,), generator=g, dtype=torch.int32, device="cuda"
    )
    return idx, lens


def _reference(q, parts, sink):
    """parts: (keys [N, 512], indices [T, W], lengths [T] or None)."""
    out = []
    for t in range(q.shape[0]):
        rows = []
        for keys, idx, lens in parts:
            row = idx[t] if lens is None else idx[t, : lens[t]]
            rows.append(keys[row[row >= 0].long()])
        kv = torch.cat(rows).float()
        scores = torch.cat([q[t].float() @ kv.T * SCALE, sink[:, None]], dim=1)
        out.append(scores.softmax(dim=1)[:, :-1] @ kv)
    return torch.stack(out)


def _assert_close(test, got, want, tol=8e-3):
    err = (got.float() - want).norm() / want.norm()
    test.assertLessEqual(err.item(), tol)


@unittest.skipUnless(_HAS_CUDA, "needs a CUDA GPU, SM80 or newer")
class TestTritonSparseMla(CustomTestCase):
    def test_paged_matches_reference(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        cache, keys = _cache(KVLayout.V41, 3, g)
        extras = {layout: _cache(layout, 5, g) for layout in _FORMATS}
        for heads in (16, 64):
            for tokens in (1, 9, SPLIT_TOKENS + 42):
                for extra in (None, KVLayout.V41_FP4, KVLayout.V41):
                    with self.subTest(heads=heads, tokens=tokens, extra=extra):
                        q = torch.randn(
                            tokens, heads, 512, generator=g, device="cuda"
                        ).to(torch.bfloat16)
                        sink = torch.randn(heads, generator=g, device="cuda")
                        idx, lens = _indices(tokens, 192, keys.shape[0], g)
                        parts, kwargs = [(keys, idx, lens)], {}
                        if extra is not None:
                            ecache, ekeys = extras[extra]
                            eidx, elens = _indices(tokens, 512, ekeys.shape[0], g)
                            parts.append((ekeys, eidx, elens))
                            kwargs = dict(
                                extra_kv=ecache,
                                extra_indices=eidx,
                                extra_topk_length=elens,
                            )
                        got = triton_sparse_mla(
                            q, cache, idx, lens, sink, SCALE, **kwargs
                        )
                        _assert_close(self, got, _reference(q, parts, sink))

    def test_flat_matches_reference(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        kv = (torch.randn(3000, 1, 512, generator=g, device="cuda") * 0.1).to(
            torch.bfloat16
        )
        for tokens in (9, SPLIT_TOKENS + 1):
            with self.subTest(tokens=tokens):
                q = torch.randn(tokens, 16, 512, generator=g, device="cuda").to(
                    torch.bfloat16
                )
                sink = torch.randn(16, generator=g, device="cuda")
                idx, lens = _indices(tokens, 640, 3000, g)
                got = triton_sparse_mla(q, kv, idx, lens, sink, SCALE)
                want = _reference(q, [(kv.view(-1, 512), idx, lens)], sink)
                _assert_close(self, got, want)

    def test_paged_and_flat_reads(self):
        # Decode reads the paged cache and sparse prefill a dequantized
        # workspace. The in-kernel decode gives exactly the dequantized keys, so
        # the split kernel (the same dot operand layout either way) gives the
        # same bits. The unsplit kernel does not promise that: Triton lays the
        # dot operands out with kWidth 4 when the keys come from byte loads and
        # kWidth 2 when they are bf16 loads, so the 512-long q.k sums group
        # their terms differently across MMA steps; the outputs then differ by
        # fp32 rounding only (a few bf16 ulps).
        g = torch.Generator(device="cuda").manual_seed(2)
        for layout in _FORMATS:
            cache, keys = _cache(layout, 4, g)
            for tokens in (5, SPLIT_TOKENS + 3):
                with self.subTest(layout=layout, tokens=tokens):
                    q = torch.randn(tokens, 16, 512, generator=g, device="cuda").to(
                        torch.bfloat16
                    )
                    sink = torch.randn(16, generator=g, device="cuda")
                    idx, lens = _indices(tokens, 640, keys.shape[0], g)
                    paged = triton_sparse_mla(q, cache, idx, lens, sink, SCALE)
                    flat = triton_sparse_mla(
                        q, keys.contiguous(), idx, lens, sink, SCALE
                    )
                    if tokens <= SPLIT_TOKENS:
                        self.assertTrue(torch.equal(paged, flat))
                    else:
                        torch.testing.assert_close(paged, flat, rtol=2**-6, atol=1e-4)

    def test_batch_isolation(self):
        # Each path computes a token alone; the split path's chunk order is fixed.
        g = torch.Generator(device="cuda").manual_seed(3)
        cache, keys = _cache(KVLayout.V41, 3, g)
        ecache, ekeys = _cache(KVLayout.V41_FP4, 5, g)
        for tokens, subset in ((SPLIT_TOKENS, 7), (SPLIT_TOKENS + 52, 60)):
            with self.subTest(tokens=tokens):
                q = torch.randn(tokens, 16, 512, generator=g, device="cuda").to(
                    torch.bfloat16
                )
                sink = torch.randn(16, generator=g, device="cuda")
                idx, lens = _indices(tokens, 192, keys.shape[0], g)
                eidx, elens = _indices(tokens, 512, ekeys.shape[0], g)

                def run(rows):
                    return triton_sparse_mla(
                        q[rows],
                        cache,
                        idx[rows],
                        lens[rows],
                        sink,
                        SCALE,
                        extra_kv=ecache,
                        extra_indices=eidx[rows],
                        extra_topk_length=elens[rows],
                    )

                everything = run(slice(None))
                self.assertTrue(torch.equal(run(slice(None)), everything))
                rows = torch.randperm(tokens, generator=g, device="cuda")[:subset]
                self.assertTrue(torch.equal(run(rows), everything[rows]))

    def test_split_bound(self):
        # The same tokens in a batch of SPLIT_TOKENS (split kernel) and of
        # SPLIT_TOKENS + 1 (one program per token): the two paths sum the keys
        # in a different order, so their bits may differ. They must agree to
        # rounding; the count of tokens whose bits changed is printed.
        g = torch.Generator(device="cuda").manual_seed(6)
        cache, keys = _cache(KVLayout.V41, 3, g)
        ecache, ekeys = _cache(KVLayout.V41_FP4, 5, g)
        tokens = SPLIT_TOKENS + 1
        q = torch.randn(tokens, 16, 512, generator=g, device="cuda").to(torch.bfloat16)
        sink = torch.randn(16, generator=g, device="cuda")
        idx, lens = _indices(tokens, 192, keys.shape[0], g)
        eidx, elens = _indices(tokens, 512, ekeys.shape[0], g)

        def run(rows):
            return triton_sparse_mla(
                q[rows],
                cache,
                idx[rows],
                lens[rows],
                sink,
                SCALE,
                extra_kv=ecache,
                extra_indices=eidx[rows],
                extra_topk_length=elens[rows],
            )

        split = run(slice(0, SPLIT_TOKENS))
        unsplit = run(slice(None))[:SPLIT_TOKENS]
        _assert_close(self, split, unsplit.float())
        changed = (split != unsplit).flatten(1).any(dim=1).sum().item()
        print(f"split bound: {changed} of {SPLIT_TOKENS} tokens' bits changed")

    def test_padded_sink_and_heads(self):
        # A sink padded past the query heads (the DSpark draft's) is read up to H.
        g = torch.Generator(device="cuda").manual_seed(4)
        cache, keys = _cache(KVLayout.V41, 2, g)
        q = torch.randn(3, 16, 512, generator=g, device="cuda").to(torch.bfloat16)
        sink = torch.randn(64, generator=g, device="cuda")
        idx, lens = _indices(3, 128, keys.shape[0], g)
        got = triton_sparse_mla(q, cache, idx, lens, sink, SCALE)
        want = triton_sparse_mla(q, cache, idx, lens, sink[:16].clone(), SCALE)
        self.assertTrue(torch.equal(got, want))

    def test_no_key_gives_zeros(self):
        g = torch.Generator(device="cuda").manual_seed(5)
        cache, _ = _cache(KVLayout.V41, 1, g)
        for tokens in (2, SPLIT_TOKENS + 1):
            with self.subTest(tokens=tokens):
                q = torch.randn(tokens, 16, 512, generator=g, device="cuda").to(
                    torch.bfloat16
                )
                idx = torch.full((tokens, 64), -1, dtype=torch.int32, device="cuda")
                got = triton_sparse_mla(
                    q, cache, idx, None, torch.zeros(16, device="cuda"), SCALE
                )
                self.assertTrue(torch.equal(got, torch.zeros_like(got)))

    def test_rejects_other_layouts(self):
        v4 = torch.zeros(1, PAGE_SIZE, 1, KVLayout.V4.bytes_per_token, device="cuda")
        q = torch.zeros(1, 16, 512, dtype=torch.bfloat16, device="cuda")
        idx = torch.zeros(1, 64, dtype=torch.int32, device="cuda")
        with self.assertRaises(ValueError):
            triton_sparse_mla(
                q, v4.to(torch.uint8), idx, None, torch.zeros(16, device="cuda"), SCALE
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
