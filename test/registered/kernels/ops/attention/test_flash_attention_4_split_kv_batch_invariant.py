"""Deterministic FA4 split-KV: fixed-size key splits from key 0, merged in order.

A row's splits depend only on its own key positions, so a decode row matches the
same row in a prefill bit for bit, whatever the batch's longest context and however
the prefill's rows are sliced.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache
from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance
from sglang.kernels.ops.attention.flash_attn.cute import interface as fa4_interface
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_SPLIT = 1024
_PAGE = 128
# (cached keys, extend length): inside one split, across one split boundary,
# across nine.
_CASES = [(0, 300), (900, 200), (9000, 333)]


@unittest.skipIf(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (9, 10),
    "FA4 split-KV needs SM90 or SM100",
)
class TestFa4BatchInvariantSplitKV(CustomTestCase):
    def setUp(self):
        self._saved = (
            batch_invariance.is_batch_invariant(),
            batch_invariance.batch_invariant_split_kv_size(),
        )
        batch_invariance.set_batch_invariant(True, split_kv_size=_SPLIT)

    def tearDown(self):
        batch_invariance.set_batch_invariant(
            self._saved[0], split_kv_size=self._saved[1]
        )

    def _attn(
        self,
        q,
        kv,
        page_table,
        seqlens,
        cu_seqlens_q,
        max_seqlen_q,
        sinks,
        causal=True,
        pack_gqa=None,
    ):
        # Records whether the call merged split partials, to prove the split path ran.
        combine = fa4_interface._flash_attn_fwd_combine
        calls = []

        def combine_spy(*args, **kwargs):
            calls.append(kwargs["max_splits"])
            return combine(*args, **kwargs)

        combine_spy.compile_cache = combine.compile_cache
        with patch.object(fa4_interface, "_flash_attn_fwd_combine", combine_spy):
            out, _ = flash_attn_with_kvcache(
                q=q,
                k_cache=kv[0],
                v_cache=kv[1],
                page_table=page_table,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                softmax_scale=q.shape[-1] ** -0.5,
                causal=causal,
                sinks=sinks,
                num_splits=0,
                pack_gqa=pack_gqa,
                return_softmax_lse=True,
            )
        self.assertLessEqual(set(calls), {256})
        self.merged_splits = bool(calls)
        return out

    def _check(self, num_heads, num_kv_heads, head_dim, with_sinks):
        torch.manual_seed(0)
        dev, i32 = "cuda", dict(device="cuda", dtype=torch.int32)
        # Wide page tables cover 16 splits; the extra pages hold unread keys.
        wide = 16 * _SPLIT // _PAGE
        kv = [
            torch.randn(
                wide, _PAGE, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16
            )
            for _ in range(2)
        ]
        sinks = (
            torch.randn(num_heads, device=dev, dtype=torch.bfloat16)
            if with_sinks
            else None
        )
        for cached, n in _CASES:
            total = cached + n
            pages = -(-total // _PAGE)
            narrow_pt = torch.arange(pages, **i32).view(1, pages)
            wide_pt = torch.arange(wide, **i32).view(1, wide)
            q = torch.randn(n, num_heads, head_dim, device=dev, dtype=torch.bfloat16)
            cu1 = torch.tensor([0, n], **i32)
            seq1 = torch.tensor([total], **i32)
            prefill = self._attn(q, kv, narrow_pt, seq1, cu1, n, sinks)

            # Each query again as its own decode request, at its own position. A
            # large decode batch walks each request's splits inside one CTA; the
            # last query alone gets one CTA per split.
            positions = torch.arange(cached + 1, total + 1, **i32)
            cun = torch.arange(n + 1, **i32)
            for page_table in (narrow_pt, wide_pt):
                decode = self._attn(
                    q,
                    kv,
                    page_table.expand(n, -1).contiguous(),
                    positions,
                    cun,
                    1,
                    sinks,
                )
                self.assertTrue(torch.equal(decode, prefill), (cached, n))
                self.assertEqual(
                    self.merged_splits, page_table is wide_pt or total > _SPLIT
                )
                alone = self._attn(
                    q[-1:], kv, page_table, positions[-1:], cun[:2], 1, sinks
                )
                self.assertTrue(torch.equal(alone[0], prefill[-1]), (cached, n))

            # Prefill over a wider page table (more splits) and in row slices.
            self.assertTrue(
                torch.equal(self._attn(q, kv, wide_pt, seq1, cu1, n, sinks), prefill)
            )
            # Non-causal rows see every key; slicing must not drop any.
            full = self._attn(q, kv, wide_pt, seq1, cu1, n, sinks, causal=False)
            with (
                patch.object(
                    fa4_interface,
                    "_BATCH_INVARIANT_PARTIAL_BYTES",
                    37 * 16 * num_heads * head_dim * 4,
                ),
                patch.object(
                    fa4_interface,
                    "_flash_attn_fwd_row_slices",
                    wraps=fa4_interface._flash_attn_fwd_row_slices,
                ) as row_slices,
            ):
                sliced = self._attn(q, kv, wide_pt, seq1, cu1, n, sinks)
                sliced_full = self._attn(
                    q, kv, wide_pt, seq1, cu1, n, sinks, causal=False
                )
            self.assertEqual(row_slices.call_count, 2)
            self.assertTrue(torch.equal(sliced, prefill))
            self.assertTrue(torch.equal(sliced_full, full))

            # Same attention as the reference, within bf16 rounding.
            ref = self._reference(q, kv, total, cached, sinks)
            torch.testing.assert_close(prefill.float(), ref, atol=2e-2, rtol=0)

    def _reference(self, q, kv, total, cached, sinks):
        n, num_heads, head_dim = q.shape
        k = kv[0].flatten(0, 1)[:total].float()
        v = kv[1].flatten(0, 1)[:total].float()
        rep = num_heads // k.shape[1]
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        s = torch.einsum("qhd,khd->hqk", q.float(), k) * head_dim**-0.5
        rows = torch.arange(n, device=q.device)[:, None] + cached
        s.masked_fill_(torch.arange(total, device=q.device)[None] > rows, float("-inf"))
        if sinks is not None:
            s = torch.cat([s, sinks.float()[:, None, None].expand(-1, n, 1)], dim=-1)
            p = s.softmax(-1)[..., :-1]
        else:
            p = s.softmax(-1)
        return torch.einsum("hqk,khd->qhd", p, v)

    def test_gqa_head_dim_128(self):
        self._check(32, 8, 128, with_sinks=False)

    def test_gqa_head_dim_64_with_sinks(self):
        self._check(64, 8, 64, with_sinks=True)

    def test_split_kv_size_zero_fallback(self):
        # Direct callers that enable batch invariance with split_kv_size=0 and
        # leave num_splits=0 must keep one split instead of sizing splits from
        # the batch.
        batch_invariance.set_batch_invariant(True, split_kv_size=0)
        torch.manual_seed(0)
        dev, i32 = "cuda", dict(device="cuda", dtype=torch.int32)
        num_heads, num_kv_heads, head_dim = 32, 8, 128
        total = 16384
        pages = total // _PAGE
        kv = [
            torch.randn(
                pages, _PAGE, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16
            )
            for _ in range(2)
        ]
        q64 = torch.randn(64, num_heads, head_dim, device=dev, dtype=torch.bfloat16)
        pt1 = torch.arange(pages, **i32).view(1, pages)
        for pack_gqa in (False, True):
            alone = self._attn(
                q64[:1],
                kv,
                pt1,
                torch.tensor([total], **i32),
                torch.tensor([0, 1], **i32),
                1,
                None,
                pack_gqa=pack_gqa,
            )
            self.assertFalse(self.merged_splits)
            for batch in (4, 64):
                out = self._attn(
                    q64[:batch],
                    kv,
                    pt1.expand(batch, -1).contiguous(),
                    torch.full((batch,), total, **i32),
                    torch.arange(batch + 1, **i32),
                    1,
                    None,
                    pack_gqa=pack_gqa,
                )
                self.assertFalse(self.merged_splits)
                self.assertTrue(torch.equal(out[0], alone[0]), (pack_gqa, batch))


if __name__ == "__main__":
    unittest.main()
