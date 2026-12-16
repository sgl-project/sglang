"""CUDA coverage for the BF16 DeepSeek-V4 main-KV row gathers."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.kvcache import dsv4_bf16_kv_gather
from sglang.kernels.ops.kvcache.dsv4_bf16_kv_gather import (
    HEAD_DIM,
    gather_bf16_decode_workspace,
    gather_bf16_kv_rows,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_PAGE_SIZE = 64
_NUM_PAGES = 6


def _make_cache(gen: torch.Generator) -> torch.Tensor:
    cache = torch.randn(
        (_NUM_PAGES, _PAGE_SIZE * HEAD_DIM), generator=gen, dtype=torch.float32
    )
    return cache.to(device="cuda", dtype=torch.bfloat16)


def _make_indices(
    gen: torch.Generator, *, num_queries: int, width: int, num_rows: int
) -> torch.Tensor:
    # Out-of-range ids on both sides are interleaved with the valid ones.
    ids = torch.randint(-3, num_rows + 3, (num_queries, width), generator=gen)
    return ids.to(device="cuda", dtype=torch.int32)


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
        for target_ctas in (dsv4_bf16_kv_gather._TARGET_DECODE_CTAS, 1):
            for num_queries, swa_width, extra_width in cases:
                with (
                    self.subTest(
                        target_ctas=target_ctas,
                        num_queries=num_queries,
                        swa_width=swa_width,
                        extra_width=extra_width,
                    ),
                    mock.patch.object(
                        dsv4_bf16_kv_gather, "_TARGET_DECODE_CTAS", target_ctas
                    ),
                ):
                    self._check(
                        num_queries=num_queries,
                        swa_width=swa_width,
                        extra_width=extra_width,
                    )


if __name__ == "__main__":
    unittest.main()
