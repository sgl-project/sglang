"""CUDA coverage for the BF16 DeepSeek-V4 main-KV stores and gathers, and for the
BF16 C4 indexer K rows, Q and logits."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4 import bf16_kv_gather
from sglang.kernels.ops.attention.dsv4.bf16_indexer import bf16_indexer_logits
from sglang.kernels.ops.attention.dsv4.bf16_kv_gather import (
    HEAD_DIM,
    gather_bf16_decode_workspace,
    gather_bf16_kv_rows,
)
from sglang.kernels.ops.attention.dsv4.compress import compress_norm_rope_store
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_k_norm_rope_flashmla,
    fused_q_indexer_rope_hadamard_quant,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import make_legacy_context
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_PAGE_SIZE = 64
_NUM_PAGES = 6
_INDEX_HEAD_DIM = 128
_ROPE_DIM = 64
# One round-to-nearest BF16 store is within 2**-9 relative; twice that leaves
# room for the FP32 operation order.
_ONE_BF16_ROUNDING = dict(rtol=2**-8, atol=1e-4)


def _make_cache(gen: torch.Generator, *, head_dim: int = HEAD_DIM) -> torch.Tensor:
    cache = torch.randn(
        (_NUM_PAGES, _PAGE_SIZE * head_dim), generator=gen, dtype=torch.float32
    )
    return cache.to(device="cuda", dtype=torch.bfloat16)


def _make_indices(
    gen: torch.Generator, *, num_queries: int, width: int, num_rows: int
) -> torch.Tensor:
    # Out-of-range ids on both sides are interleaved with the valid ones.
    ids = torch.randint(-3, num_rows + 3, (num_queries, width), generator=gen)
    return ids.to(device="cuda", dtype=torch.int32)


def _rope_freqs(gen: torch.Generator, *, max_pos: int) -> torch.Tensor:
    angles = torch.rand(max_pos, _ROPE_DIM // 2, generator=gen, device="cuda") * 6.28
    return torch.polar(torch.ones_like(angles), angles)


def _rope_tail(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    # FP32 rotation of the trailing _ROPE_DIM dims of x [T, ..., D], taken as
    # adjacent (real, imag) pairs, by freqs [T, _ROPE_DIM // 2].
    head, tail = x[..., :-_ROPE_DIM], x[..., -_ROPE_DIM:]
    pairs = torch.view_as_complex(tail.unflatten(-1, (-1, 2)).contiguous())
    freqs = freqs.view(x.shape[0], *([1] * (x.ndim - 2)), _ROPE_DIM // 2)
    return torch.cat([head, torch.view_as_real(pairs * freqs).flatten(-2)], dim=-1)


def _hadamard(n: int) -> torch.Tensor:
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h.to(device="cuda", dtype=torch.float32)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestBF16FusedStores(CustomTestCase):
    def _check_k_store(self, *, num_tokens: int, num_pages: int):
        gen = torch.Generator(device="cuda").manual_seed(0)
        page_size, eps = 256, 1e-6
        freqs_table = _rope_freqs(gen, max_pos=1024)
        positions = torch.randint(
            0, 1024, (num_tokens,), generator=gen, device="cuda", dtype=torch.int64
        )
        num_slots = num_pages * page_size
        locs = torch.randperm(num_slots, generator=gen, device="cuda")[:num_tokens]
        locs = locs.to(torch.int32)
        locs[7] = -1  # a row without a write target is skipped
        valid = locs >= 0
        kv = (torch.randn(num_tokens, HEAD_DIM, generator=gen, device="cuda") * 3).to(
            torch.bfloat16
        )
        weight = (torch.randn(HEAD_DIM, generator=gen, device="cuda") * 0.3 + 1).to(
            torch.bfloat16
        )
        # The pool's buffer: [num_pages, page_size * HEAD_DIM] BF16, no page padding.
        cache = torch.zeros(
            (num_pages, page_size * HEAD_DIM), dtype=torch.bfloat16, device="cuda"
        )
        fused_k_norm_rope_flashmla(
            kv,
            weight,
            eps,
            freqs_table,
            positions,
            locs,
            cache,
            page_size,
            bf16_store=True,
        )
        kv_fp32 = kv.float()
        normed = (
            kv_fp32
            * torch.rsqrt(kv_fp32.square().mean(-1, keepdim=True) + eps)
            * weight.float()
        )
        expected = _rope_tail(normed, freqs_table[positions])
        rows = cache.view(-1, HEAD_DIM)
        written = locs[valid].long()
        torch.testing.assert_close(
            rows[written].float(), expected[valid], **_ONE_BF16_ROUNDING
        )
        untouched = torch.ones(num_slots, dtype=torch.bool, device="cuda")
        untouched[written] = False
        self.assertEqual(int(rows[untouched].count_nonzero()), 0)

    def test_k_store_writes_whole_bf16_rows_at_their_slot(self):
        """bf16_store writes RMSNorm + RoPE rows, rounded once, into the unpadded
        BF16 pool: slot ``loc`` is row ``loc`` of the ``[num_slots, 512]`` view,
        where the FP8 layout would address 584-byte rows inside padded pages."""
        # 300 tokens take the block-per-token kernel, 4097 the warp-per-token one.
        for num_tokens, num_pages in ((300, 3), (4097, 20)):
            with self.subTest(num_tokens=num_tokens):
                self._check_k_store(num_tokens=num_tokens, num_pages=num_pages)

    def _check_compress_store(
        self, *, head_dim: int, compress_ratio: int, page_size: int
    ):
        gen = torch.Generator(device="cuda").manual_seed(head_dim + compress_ratio)
        num_tokens, eps = 40, 1e-6
        seq_lens = (
            torch.arange(1, num_tokens + 1, device="cuda", dtype=torch.int64)
            * compress_ratio
        )
        seq_lens[7] += 1  # off a compress boundary: the decode plan stores no row
        valid = seq_lens % compress_ratio == 0
        plan = make_legacy_context(
            num_tokens, compress_ratio, head_dim=head_dim
        ).make_decode_plan(seq_lens)
        positions = seq_lens - compress_ratio
        freqs_table = _rope_freqs(gen, max_pos=int(seq_lens.max()) + 1)
        num_pages = 2 * num_tokens // page_size + 1
        num_slots = num_pages * page_size
        locs = torch.randperm(num_slots, generator=gen, device="cuda")[:num_tokens]
        kv = (torch.randn(num_tokens, head_dim, generator=gen, device="cuda") * 3).to(
            torch.bfloat16
        )
        weight = (torch.randn(head_dim, generator=gen, device="cuda") * 0.3 + 1).to(
            torch.bfloat16
        )
        # The pool's buffer: [num_pages, page_size * head_dim] BF16, no page padding.
        cache = torch.zeros(
            (num_pages, page_size * head_dim), dtype=torch.bfloat16, device="cuda"
        )
        compress_norm_rope_store(
            kv,
            plan,
            norm_weight=weight,
            norm_eps=eps,
            freq_cis=freqs_table,
            out_loc=locs,
            kvcache=cache.view(torch.uint8),
            page_size=page_size,
            bf16_store=True,
        )
        kv_fp32 = kv.float()
        normed = (
            kv_fp32
            * torch.rsqrt(kv_fp32.square().mean(-1, keepdim=True) + eps)
            * weight.float()
        )
        expected = _rope_tail(normed, freqs_table[positions])
        if head_dim == _INDEX_HEAD_DIM:
            # The index-K rows are stored Hadamard-rotated, like the indexer Q.
            expected = expected @ _hadamard(head_dim) * head_dim**-0.5
        rows = cache.view(-1, head_dim)
        written = locs[valid]
        torch.testing.assert_close(
            rows[written].float(), expected[valid], **_ONE_BF16_ROUNDING
        )
        untouched = torch.ones(num_slots, dtype=torch.bool, device="cuda")
        untouched[written] = False
        self.assertEqual(int(rows[untouched].count_nonzero()), 0)

    def test_compress_store_writes_dense_rows_in_paged_pools(self):
        """The compressed BF16 rows stay dense in a paged pool: slot ``loc`` is row
        ``loc`` of the ``[num_slots, head_dim]`` view at the pools' page sizes, and
        a decode row off its compress boundary stores nothing."""
        # c4 index-K, then c4 and c128 main KV, at page_size // ratio rows per page.
        for head_dim, compress_ratio, page_size in (
            (_INDEX_HEAD_DIM, 4, 64),
            (HEAD_DIM, 4, 64),
            (HEAD_DIM, 128, 2),
        ):
            with self.subTest(head_dim=head_dim, compress_ratio=compress_ratio):
                self._check_compress_store(
                    head_dim=head_dim,
                    compress_ratio=compress_ratio,
                    page_size=page_size,
                )

    def test_indexer_q_is_rounded_once_and_keeps_its_weight_scale(self):
        """bf16_output stores the FP32 RoPE + Hadamard row with one BF16 rounding,
        and its weights carry no FP8 activation scale: bf16_indexer_logits reads
        q and K as values, where the FP8 indexer folds the q scale into them."""
        num_heads, weight_scale = 64, 0.137
        # 8 rows take the straight-line launch, 2048 the grid-stride one.
        for num_rows in (8, 2048):
            gen = torch.Generator(device="cuda").manual_seed(num_rows)
            q = torch.randn(
                (num_rows, num_heads, _INDEX_HEAD_DIM), generator=gen, device="cuda"
            ).to(torch.bfloat16)
            weight = torch.randn(
                (num_rows, num_heads), generator=gen, device="cuda"
            ).to(torch.bfloat16)
            freqs_table = _rope_freqs(gen, max_pos=4096)
            positions = torch.randint(
                0, 4096, (num_rows,), generator=gen, device="cuda", dtype=torch.int64
            )
            q_out, weights_out = fused_q_indexer_rope_hadamard_quant(
                q, weight, weight_scale, freqs_table, positions, bf16_output=True
            )
            rotated = _rope_tail(q.float(), freqs_table[positions])
            expected = rotated @ _hadamard(_INDEX_HEAD_DIM) * _INDEX_HEAD_DIM**-0.5
            with self.subTest(num_rows=num_rows):
                self.assertEqual(q_out.dtype, torch.bfloat16)
                torch.testing.assert_close(
                    q_out.float(), expected, **_ONE_BF16_ROUNDING
                )
                torch.testing.assert_close(
                    weights_out.squeeze(-1),
                    weight.float() * weight_scale,
                    rtol=1e-5,
                    atol=1e-6,
                )


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestGatherBF16KVRows(CustomTestCase):
    def test_invalid_ids_give_zero_rows(self):
        gen = torch.Generator().manual_seed(0)
        cache = _make_cache(gen)
        rows = cache.view(-1, HEAD_DIM)
        num_rows = rows.shape[0]
        for dtype in (torch.int32, torch.int64):
            # 37 ids: the last launch program is partly out of range.
            ids = torch.randint(-3, num_rows + 3, (37,), generator=gen).to(
                device="cuda", dtype=dtype
            )
            out = torch.full(
                (37, 1, HEAD_DIM), torch.nan, dtype=torch.bfloat16, device="cuda"
            )
            gather_bf16_kv_rows(cache=cache, ids=ids, out=out)
            valid = (ids >= 0) & (ids < num_rows)
            expected = rows[ids.long().clamp(0, num_rows - 1)]
            expected = torch.where(valid[:, None], expected, 0)
            with self.subTest(dtype=dtype):
                self.assertTrue(torch.equal(out[:, 0], expected))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestGatherBF16DecodeWorkspace(CustomTestCase):
    def _check(self, *, num_queries: int, swa_width: int, extra_width: int):
        gen = torch.Generator().manual_seed(num_queries + swa_width + extra_width)
        swa_cache = _make_cache(gen)
        swa_rows = swa_cache.view(-1, HEAD_DIM)
        swa_indices = _make_indices(
            gen, num_queries=num_queries, width=swa_width, num_rows=swa_rows.shape[0]
        )
        # Lengths cover empty, partial-chunk, full and over-width (clamped) rows.
        swa_lengths = torch.randint(
            -1, swa_width + 3, (num_queries,), generator=gen
        ).to(device="cuda", dtype=torch.int32)
        swa_lengths[0] = 0
        extra_cache, extra_rows, extra_indices, extra_lengths = None, None, None, None
        if extra_width > 0:
            extra_cache = _make_cache(gen)
            extra_rows = extra_cache.view(-1, HEAD_DIM)
            extra_indices = _make_indices(
                gen,
                num_queries=num_queries,
                width=extra_width,
                num_rows=extra_rows.shape[0],
            )
            extra_lengths = torch.randint(
                -1, extra_width + 3, (num_queries,), generator=gen
            ).to(device="cuda", dtype=torch.int32)
            extra_lengths[0] = 0

        out_width = swa_width + extra_width + 5
        workspace = torch.full(
            (num_queries * out_width, 1, HEAD_DIM),
            torch.nan,
            dtype=torch.bfloat16,
            device="cuda",
        )
        out_indices = torch.full(
            (num_queries, out_width), -7, dtype=torch.int32, device="cuda"
        )
        out_lengths = torch.full((num_queries,), -7, dtype=torch.int32, device="cuda")
        gather_bf16_decode_workspace(
            swa_cache=swa_cache,
            swa_indices=swa_indices,
            swa_lengths=swa_lengths,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
            workspace=workspace,
            out_indices=out_indices,
            out_lengths=out_lengths,
        )

        def valid_rows(rows, indices, lengths, query):
            length = int(lengths[query].clamp(0, indices.shape[1]))
            ids = indices[query, :length].long()
            return rows[ids[(ids >= 0) & (ids < rows.shape[0])]]

        workspace = workspace.view(num_queries, out_width, HEAD_DIM)
        for query in range(num_queries):
            expected = valid_rows(swa_rows, swa_indices, swa_lengths, query)
            if extra_width > 0:
                expected = torch.cat(
                    [
                        expected,
                        valid_rows(extra_rows, extra_indices, extra_lengths, query),
                    ]
                )
            count = expected.shape[0]
            if count == 0:
                # An empty query attends one zero row.
                expected = expected.new_zeros((1, HEAD_DIM))
            num_out = expected.shape[0]
            self.assertEqual(int(out_lengths[query]), num_out)
            self.assertTrue(torch.equal(workspace[query, :num_out], expected))
            expected_ids = torch.full(
                (out_width,), -1, dtype=torch.int32, device="cuda"
            )
            expected_ids[:num_out] = query * out_width + torch.arange(
                num_out, dtype=torch.int32, device="cuda"
            )
            self.assertTrue(torch.equal(out_indices[query], expected_ids))

    def test_packed_order_across_splits(self):
        cases = [
            (num_queries, swa_width, extra_width)
            for num_queries in (1, 3, 40)
            # 40 is not a multiple of the 16-entry chunk.
            for swa_width, extra_width in ((128, 0), (128, 200), (40, 2048))
        ]
        # The tuned CTA target gives these batches several splits per query; a
        # target of 1 gives the single split that large batches launch.
        for target_ctas in (bf16_kv_gather._TARGET_DECODE_CTAS, 1):
            for num_queries, swa_width, extra_width in cases:
                with (
                    self.subTest(
                        target_ctas=target_ctas,
                        num_queries=num_queries,
                        swa_width=swa_width,
                        extra_width=extra_width,
                    ),
                    mock.patch.object(
                        bf16_kv_gather, "_TARGET_DECODE_CTAS", target_ctas
                    ),
                ):
                    self._check(
                        num_queries=num_queries,
                        swa_width=swa_width,
                        extra_width=extra_width,
                    )


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestBF16IndexerLogits(CustomTestCase):
    def _check(self, *, num_rows: int, skip_seq_len_le):
        gen = torch.Generator().manual_seed(num_rows)
        num_heads, num_logical_pages = 64, 5
        k_cache = _make_cache(gen, head_dim=_INDEX_HEAD_DIM)
        q = torch.randn((num_rows, num_heads, _INDEX_HEAD_DIM), generator=gen).to(
            device="cuda", dtype=torch.bfloat16
        )
        weights = torch.randn((num_rows, num_heads), generator=gen).cuda()
        max_keys = num_logical_pages * _PAGE_SIZE
        seq_lens = torch.randint(0, max_keys + 1, (num_rows,), generator=gen)
        # Tile and page boundaries, and a length past the page table.
        boundary = torch.tensor([0, 1, 63, 64, 65, max_keys, max_keys + 9])
        seq_lens[: min(num_rows, boundary.shape[0])] = boundary[:num_rows]
        seq_lens = seq_lens.to(device="cuda", dtype=torch.int32)
        page_table = torch.randint(
            0, _NUM_PAGES, (num_rows, num_logical_pages), generator=gen
        ).to(device="cuda", dtype=torch.int32)
        # An unmapped page inside the sequence scores 0.
        page_table[-1, 1] = -1

        logits = bf16_indexer_logits(
            q=q,
            k_cache=k_cache,
            weights=weights,
            seq_lens=seq_lens,
            page_table=page_table,
            page_rows=_PAGE_SIZE,
            skip_seq_len_le=skip_seq_len_le,
        )
        self.assertEqual(logits.shape, (num_rows, max_keys))

        k_rows = k_cache.view(_NUM_PAGES, _PAGE_SIZE, _INDEX_HEAD_DIM).float()
        mapped = page_table >= 0
        # [T, P * page_rows, D]: the keys of each row in logical order.
        keys = k_rows[page_table.long().clamp_min(0)]
        keys = torch.where(mapped[:, :, None, None], keys, 0).flatten(1, 2)
        dots = torch.einsum("thd,tjd->thj", q.float(), keys)
        expected = (dots.relu() * weights[:, :, None]).sum(1)

        key_ids = torch.arange(max_keys, device="cuda")[None, :]
        defined = key_ids < seq_lens[:, None]
        if skip_seq_len_le is not None:
            defined &= seq_lens[:, None] > skip_seq_len_le
        torch.testing.assert_close(
            logits[defined], expected[defined], rtol=1e-3, atol=1e-2
        )
        # The rest of the last tile is written as 0, not left as garbage.
        tile_end = (seq_lens[:, None] + 63) // 64 * 64
        tail = (key_ids >= seq_lens[:, None]) & (key_ids < tile_end)
        if skip_seq_len_le is not None:
            tail &= seq_lens[:, None] > skip_seq_len_le
        self.assertTrue(torch.all(logits[tail] == 0))

    def test_matches_reference(self):
        # 3 rows launch one CTA per tile; 600 rows launch one CTA per row.
        for num_rows in (3, 7, 600):
            for skip_seq_len_le in (None, 64):
                with self.subTest(num_rows=num_rows, skip_seq_len_le=skip_seq_len_le):
                    self._check(num_rows=num_rows, skip_seq_len_le=skip_seq_len_le)


if __name__ == "__main__":
    unittest.main()
