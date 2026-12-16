"""The DSV4 prefill metadata kernels take batch counts, table widths and row-slice
offsets at run time: a new batch shape must not compile a new Triton variant, and the
outputs must equal the reference for every int value class (== 1, % 16 == 0, other).
With the start-up warm-up on, the first call compiles every variant later batches need."""

import contextlib
import unittest
from unittest import mock

import torch
import triton

from sglang.kernels.ops.attention.dsv4 import (
    attn_metadata_kernels,
    candidate_blocks_hip,
    sparse_prefill_kernels,
)
from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    _expand_prefill_causally_kernel,
    expand_prefill_causally,
    expand_prefill_causally_triton,
)
from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
    _candidate_block_scores_kernel,
    _candidate_lengths_kernel,
    _gather_candidate_blocks_kernel,
    _launch_map_compact_selection,
    _map_compact_selection_kernel,
    _warm_map_compact_selection,
    candidate_block_scores,
    gather_candidate_blocks,
)
from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    _combine_topk_swa_indices_kernel,
    combine_topk_swa_indices,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: the candidate-block kernels run only in the HIP DeepSeek-V4 prefill path.
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# one value of each Triton int class (== 1, % 16 == 0, other) and both sides of 16
BATCH_SIZES = [1, 2, 3, 15, 16, 17, 31, 32, 64]
BLOCK, TOPK_BLOCKS, TOPK, PAGE = 8, 2048, 512, 64


def compiled_variants(kernel):
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


def extend_lens(bs, tokens, g):
    cuts = torch.sort(torch.randperm(tokens - 1, generator=g)[: bs - 1] + 1).values
    bounds = torch.cat([torch.tensor([0]), cuts, torch.tensor([tokens])])
    return (bounds[1:] - bounds[:-1]).int()


def row_slice(values, off):
    """values[off:] on the GPU: a row chunk's view that starts at element off."""
    return values.cuda()[off:]


def prefill_metadata_warmup(enabled):
    stack = contextlib.ExitStack()
    for module in (attn_metadata_kernels, candidate_blocks_hip, sparse_prefill_kernels):
        stack.enter_context(
            mock.patch.object(module, "_WARM_PREFILL_METADATA", enabled)
        )
    return stack


class TestPrefillMetadataBoundedVariants(CustomTestCase):
    def setUp(self):
        self.addCleanup(prefill_metadata_warmup(False).close)

    def test_expand_compiles_one_variant_per_bs_p2(self):
        g = torch.Generator().manual_seed(0)
        before = compiled_variants(_expand_prefill_causally_kernel)
        for bs in BATCH_SIZES:
            for tokens, pad in ((bs, 0), (1024, 0), (1024, 16), (1025, 15)):
                ext = extend_lens(bs=bs, tokens=tokens, g=g)
                kw = dict(
                    req_pool_indices=torch.randperm(4096, generator=g)[:bs].cuda(),
                    seq_lens=(ext + torch.randint(0, 100, (bs,), generator=g)).cuda(),
                    extend_seq_lens=ext.cuda(),
                    num_tokens=tokens,
                    padded_num_tokens=tokens + pad,
                )
                got = expand_prefill_causally_triton(**kw)
                ref = expand_prefill_causally(
                    extend_start_loc=None,
                    seq_lens_cpu=None,
                    extend_seq_lens_cpu=None,
                    **kw,
                )
                torch.testing.assert_close(got.seq_lens_casual, ref.seq_lens_casual)
                torch.testing.assert_close(
                    got.req_pool_indices_repeated, ref.req_pool_indices_repeated
                )
        bs_p2 = {triton.next_power_of_2(bs) for bs in BATCH_SIZES}
        self.assertLessEqual(
            compiled_variants(_expand_prefill_causally_kernel) - before, len(bs_p2)
        )

    def test_candidate_lengths_and_gather_compile_one_variant(self):
        g = torch.Generator().manual_seed(1)
        before_lengths = compiled_variants(_candidate_lengths_kernel)
        before_gather = compiled_variants(_gather_candidate_blocks_kernel)
        for rows in BATCH_SIZES:
            for width, off in ((17, 0), (256, 1), (1000, 3), (4096, 0)):
                num_blocks = triton.cdiv(width, BLOCK)
                # every view keeps the 4096 row pitch, which stays specialized
                logits = torch.randn(rows, 4096, generator=g).cuda()[:, :width]
                seq = torch.randint(1, width + 1, (rows + off,), generator=g).int()
                seq = row_slice(values=seq, off=off)
                block_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
                compact_lens = torch.empty(rows, dtype=torch.int32, device="cuda")
                _candidate_lengths_kernel[(triton.cdiv(rows, 1024),)](
                    seq,
                    block_lens,
                    compact_lens,
                    rows,
                    TOPK_BLOCKS,
                    BLOCK_SIZE=BLOCK,
                    BLOCK=1024,
                )
                ref_blocks = (seq + BLOCK - 1) // BLOCK
                torch.testing.assert_close(block_lens, ref_blocks)
                torch.testing.assert_close(
                    compact_lens, torch.clamp(ref_blocks, max=TOPK_BLOCKS) * BLOCK
                )

                ids = torch.full((rows, TOPK_BLOCKS), -1, dtype=torch.int32)
                keep = min(num_blocks, TOPK_BLOCKS)
                for r in range(rows):
                    ids[r, :keep] = torch.randperm(num_blocks, generator=g)[:keep]
                ids = ids.cuda()
                got = gather_candidate_blocks(logits, seq, ids, block_size=BLOCK)
                cols = ids.long()[:, :, None] * BLOCK + torch.arange(BLOCK).cuda()
                valid = (ids[:, :, None] >= 0) & (cols < seq[:, None, None])
                valid = (valid & (cols < width)).flatten(1)
                picked = logits.gather(1, torch.where(valid, cols.flatten(1), 0))
                ref = torch.full_like(got, -float("inf"))
                ref[valid] = picked[valid]
                torch.testing.assert_close(got, ref)
        self.assertLessEqual(
            compiled_variants(_candidate_lengths_kernel) - before_lengths, 1
        )
        self.assertLessEqual(
            compiled_variants(_gather_candidate_blocks_kernel) - before_gather, 1
        )

    def test_candidate_block_scores_compile_one_variant_per_fill_tail(self):
        g = torch.Generator().manual_seed(2)
        before = compiled_variants(_candidate_block_scores_kernel)
        for rows in BATCH_SIZES:
            for width, off in ((1, 0), (17, 1), (256, 0), (1000, 3), (4096, 0)):
                logits = torch.randn(rows, 4096, generator=g).cuda()[:, :width]
                seq = torch.randint(1, width + 1, (rows + off,), generator=g).int()
                seq = row_slice(values=seq, off=off)
                lens = seq.long()
                num_blocks = triton.cdiv(width, BLOCK)
                cols = torch.arange(num_blocks * BLOCK).cuda().view(num_blocks, BLOCK)
                reach = (cols < lens[:, None, None]) & (cols < width)
                padded = torch.nn.functional.pad(
                    logits, (0, num_blocks * BLOCK - width)
                )
                ref = torch.where(
                    reach, padded.view(rows, num_blocks, BLOCK), -torch.inf
                )
                ref = ref.amax(2).scatter_(1, ((lens - 1) // BLOCK)[:, None], torch.inf)
                # the top-k reads only the first ceil(len / BLOCK) blocks of a row; the
                # kernel leaves the rest unwritten unless fill_tail
                live = (
                    torch.arange(num_blocks).cuda()
                    < (lens[:, None] + BLOCK - 1) // BLOCK
                )
                for fill_tail in (False, True):
                    got = candidate_block_scores(
                        logits, seq, block_size=BLOCK, fill_tail=fill_tail
                    )
                    if fill_tail:
                        torch.testing.assert_close(got, ref)
                    else:
                        torch.testing.assert_close(got[live], ref[live])
        self.assertLessEqual(
            compiled_variants(_candidate_block_scores_kernel) - before, 2
        )

    def test_map_compact_selection_compiles_one_variant(self):
        g = torch.Generator().manual_seed(3)
        before = compiled_variants(_map_compact_selection_kernel)
        for rows in BATCH_SIZES:
            for n_pages, pitch, off in ((1, 1, 0), (7, 7, 1), (16, 16, 0), (33, 40, 3)):
                compact_pos = torch.randint(
                    -1, TOPK_BLOCKS * BLOCK, (rows, TOPK), generator=g
                ).int()
                ids = torch.randint(
                    -1, n_pages * PAGE // BLOCK, (rows, TOPK_BLOCKS), generator=g
                ).int()
                seq = torch.randint(1, n_pages * PAGE + 1, (rows + off,), generator=g)
                seq = row_slice(values=seq.int(), off=off)
                pages = torch.randint(0, 1 << 16, (rows + off, pitch), generator=g)
                page_table = row_slice(values=pages.int(), off=off)[:, :n_pages]
                compact_pos, ids = compact_pos.cuda(), ids.cuda()
                page_indices = torch.empty((rows, TOPK), dtype=torch.int32).cuda()
                raw_indices = torch.empty_like(page_indices)
                _map_compact_selection_kernel[(rows,)](
                    compact_pos,
                    ids,
                    seq,
                    page_table,
                    page_indices,
                    raw_indices,
                    ids.stride(0),
                    page_table.stride(0),
                    page_indices.stride(0),
                    n_pages,
                    BLOCK_SIZE=BLOCK,
                    PAGE_SIZE=PAGE,
                    TOPK=TOPK,
                    BLOCK=TOPK,
                    WRITE_RAW=True,
                    SORT=False,
                    PAD_KEY=torch.iinfo(torch.int32).max,
                )
                # compact position -> real position -> slot; reachable ones packed first
                c = torch.where(compact_pos >= 0, compact_pos, 0).long()
                blk = ids.long().gather(1, c // BLOCK)
                real = blk * BLOCK + c % BLOCK
                valid = (compact_pos >= 0) & (blk >= 0) & (real < seq.long()[:, None])
                page_col = torch.clamp(
                    torch.where(valid, real, 0) // PAGE, max=n_pages - 1
                )
                slot = page_table.long().gather(1, page_col) * PAGE + real % PAGE
                for r in range(rows):
                    n = int(valid[r].sum())
                    self.assertTrue(
                        torch.equal(page_indices[r, :n].long(), slot[r][valid[r]])
                    )
                    self.assertTrue(
                        torch.equal(raw_indices[r, :n].long(), real[r][valid[r]])
                    )
                    self.assertTrue(bool((page_indices[r, n:] == -1).all()))
                    self.assertTrue(bool((raw_indices[r, n:] == -1).all()))
        self.assertLessEqual(
            compiled_variants(_map_compact_selection_kernel) - before, 1
        )


def expand_call(bs, tokens, pad):
    ext = torch.full((bs,), tokens // bs, dtype=torch.int32)
    ext[-1] += tokens - int(ext.sum())
    return lambda: expand_prefill_causally_triton(
        req_pool_indices=torch.arange(bs).cuda(),
        seq_lens=(ext + 5).cuda(),
        extend_seq_lens=ext.cuda(),
        num_tokens=tokens,
        padded_num_tokens=tokens + pad,
    )


def combine_call(reqs, tokens, explicit_swa, g):
    window, topk = 128, 512
    ext = torch.full((reqs,), tokens // reqs)
    ext[-1] += tokens - int(ext.sum())
    seq = ext + 100
    gather = torch.clamp(seq, max=window)
    kw = dict(
        topk_indices=torch.randint(-1, topk, (tokens, topk), generator=g).int().cuda(),
        query_start_loc=torch.cat([torch.tensor([0]), ext.cumsum(0)]).int().cuda(),
        query_pos=torch.cat([torch.arange(s - e, s) for s, e in zip(seq, ext)]),
        seq_lens=seq.int().cuda(),
        gather_lens=gather.int().cuda(),
        compressed_base=(torch.arange(reqs) * topk).int().cuda(),
        swa_base=(reqs * topk + gather.cumsum(0) - gather).int().cuda(),
        window_size=window,
        compress_ratio=4,
        topk=topk,
    )
    kw["query_pos"] = kw["query_pos"].int().cuda()
    if explicit_swa:
        kw["swa_indices"] = torch.randint(-1, 4096, (tokens, window), generator=g)
        kw["swa_indices"] = kw["swa_indices"].int().cuda()
        kw["swa_lengths"] = torch.randint(0, window + 1, (tokens,), generator=g)
        kw["swa_lengths"] = kw["swa_lengths"].int().cuda()
    return lambda: combine_topk_swa_indices(**kw)


def candidate_calls(rows, width, lc, off, g):
    # logits[chunk, :lc] of a pitch-width buffer, the chunk starting at row off
    logits = torch.randn(rows + off, width, generator=g).cuda()[off:, :lc]
    seq = torch.randint(1, lc + 1, (rows + off,), generator=g).int()
    seq = row_slice(values=seq, off=off)
    ids = torch.randint(-1, triton.cdiv(lc, BLOCK), (rows, TOPK_BLOCKS), generator=g)
    ids = ids.int().cuda()
    return (
        lambda: candidate_block_scores(logits, seq, block_size=BLOCK, fill_tail=False),
        lambda: gather_candidate_blocks(logits, seq, ids, block_size=BLOCK),
    )


def map_call(rows, write_raw):
    page_indices = torch.empty((rows, TOPK), dtype=torch.int32).cuda()
    kw = dict(
        ids=torch.full((rows, TOPK_BLOCKS), -1, dtype=torch.int32).cuda(),
        page_table=torch.zeros((rows, 16), dtype=torch.int32).cuda(),
        page_indices=page_indices,
        block_size=BLOCK,
        page_size=PAGE,
        topk=TOPK,
        sort_output=False,
    )

    def call():
        # topk_compact_candidate_rows does this around the AOT top-k
        if candidate_blocks_hip._WARM_PREFILL_METADATA:
            _warm_map_compact_selection(**kw)
        _launch_map_compact_selection(
            compact_pos=torch.full((rows, TOPK), -1, dtype=torch.int32).cuda(),
            seq_lens=torch.ones(rows, dtype=torch.int32).cuda(),
            raw_indices=torch.empty_like(page_indices) if write_raw else None,
            **kw,
        )

    return call


class TestPrefillMetadataWarmup(CustomTestCase):
    """After the first call of a prefill metadata kernel, no other batch shape compiles."""

    def setUp(self):
        self.addCleanup(prefill_metadata_warmup(True).close)

    def assert_warm_after_first_call(self, kernel, first_call, sweep):
        first_call()
        warmed = compiled_variants(kernel)
        for call in sweep:
            call()
            self.assertEqual(compiled_variants(kernel), warmed)

    def test_expand_warms_every_bs_p2(self):
        sweep = [
            expand_call(bs=bs, tokens=tokens, pad=pad)
            for bs in (1, 2, 7, 16, 17, 64, 100, 256)
            for tokens in (1024, 16384)
            for pad in (0, 16)
        ]
        self.assert_warm_after_first_call(
            kernel=_expand_prefill_causally_kernel,
            first_call=expand_call(bs=3, tokens=1024, pad=0),
            sweep=sweep,
        )

    def test_combine_warms_every_request_count(self):
        g = torch.Generator().manual_seed(4)
        for explicit_swa in (False, True):
            sweep = [
                combine_call(reqs=reqs, tokens=tokens, explicit_swa=explicit_swa, g=g)
                for reqs in (1, 2, 15, 16, 17, 64, 100, 256)
                for tokens in (1024, 16384)
            ]
            self.assert_warm_after_first_call(
                kernel=_combine_topk_swa_indices_kernel,
                first_call=combine_call(
                    reqs=3, tokens=1024, explicit_swa=explicit_swa, g=g
                ),
                sweep=sweep,
            )

    def test_candidate_kernels_warm_every_pitch_and_row_offset(self):
        g = torch.Generator().manual_seed(5)
        shapes = ((1, 1), (17, 17), (256, 256), (4096, 1000), (272, 17))
        sweep = [
            candidate_calls(rows=rows, width=width, lc=lc, off=off, g=g)
            for rows in (1, 16, 17, 64)
            for width, lc in shapes
            for off in (0, 1, 3)
        ]
        first = candidate_calls(rows=3, width=256, lc=256, off=0, g=g)
        for i, kernel in enumerate(
            (_candidate_block_scores_kernel, _gather_candidate_blocks_kernel)
        ):
            self.assert_warm_after_first_call(
                kernel=kernel,
                first_call=first[i],
                sweep=[calls[i] for calls in sweep],
            )
        self.assert_warm_after_first_call(
            kernel=_map_compact_selection_kernel,
            first_call=map_call(rows=3, write_raw=False),
            sweep=[map_call(rows=rows, write_raw=True) for rows in (1, 16, 17, 64)],
        )


if __name__ == "__main__":
    unittest.main()
