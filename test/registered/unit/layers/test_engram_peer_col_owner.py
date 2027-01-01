from __future__ import annotations

import unittest
from itertools import accumulate

import torch

from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.layers.engram import _resolve_peer_cols_per_rank
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _build_single_gpu_shard_tables(
    shards: list[tuple[int, int]],
    *,
    mxfp4: bool,
):
    dim = 256
    row_bytes = dim // 2 if mxfp4 else dim
    n_scales = dim // FP8_BLOCK_SIZE
    buffers = []
    w_bias = []
    s_bias = []
    starts = []
    g = torch.Generator(device="cuda").manual_seed(77)
    for start, rows in shards:
        raw = torch.empty(
            rows * (row_bytes + n_scales), dtype=torch.uint8, device="cuda"
        )
        w = torch.randint(
            0, 256, (rows * row_bytes,), generator=g, device="cuda", dtype=torch.uint8
        )
        if not mxfp4:
            w = torch.where((w & 0x7F) == 0x7F, w - 1, w)
        s = torch.randint(
            110, 140, (rows * n_scales,), generator=g, device="cuda", dtype=torch.uint8
        )
        raw[: rows * row_bytes].copy_(w)
        raw[rows * row_bytes :].copy_(s)
        base = raw.data_ptr()
        buffers.append(raw)
        w_bias.append(base - start * row_bytes)
        s_bias.append(base + rows * row_bytes - start * n_scales)
        starts.append(start)
    return (
        buffers,
        torch.tensor(w_bias, dtype=torch.int64, device="cuda"),
        torch.tensor(s_bias, dtype=torch.int64, device="cuda"),
        torch.tensor(starts, dtype=torch.int64, device="cuda"),
    )


def _column_shards(sizes):
    bounds = tuple(accumulate(sizes, initial=0))
    return bounds, [
        (bounds[i], bounds[i + 3] - bounds[i]) for i in range(0, len(sizes), 3)
    ]


def _gather(ids, tables, mxfp4, cols_per_rank):
    # The first entry owns the CUDA allocations behind the biased pointers.
    _, w_bias, s_bias, starts = tables
    out = torch.empty(*ids.shape, 256, dtype=torch.bfloat16, device=ids.device)
    engram_gather_peer(
        ids,
        out,
        w_bias,
        s_bias,
        starts,
        256,
        FP8_BLOCK_SIZE,
        mxfp4=mxfp4,
        cols_per_rank=cols_per_rank,
    )
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestEngramPeerColOwner(CustomTestCase):
    def test_direct_lookup_matches_binary_search(self):
        bounds, shards = _column_shards([31 + 7 * i for i in range(24)])
        cpr, columns = _resolve_peer_cols_per_rank(bounds, shards)
        self.assertEqual((cpr, columns), (3, 24))
        lo = torch.tensor(bounds[:-1], device="cuda")
        hi = torch.tensor(bounds[1:], device="cuda")
        g = torch.Generator(device="cuda").manual_seed(99)
        sample = torch.rand(
            64, columns, generator=g, device="cuda", dtype=torch.float64
        )
        random_ids = lo + (sample * (hi - lo)).long()
        padding = torch.zeros_like(lo)
        ids = torch.vstack([lo, hi - 1, random_ids, padding])

        for mxfp4 in (True, False):
            with self.subTest(mxfp4=mxfp4):
                tables = _build_single_gpu_shard_tables(shards, mxfp4=mxfp4)
                actual = _gather(ids, tables, mxfp4, cpr)
                expected = _gather(ids, tables, mxfp4, 0)
                self.assertTrue(
                    torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                )

    def test_binary_search_fallbacks(self):
        bounds, shards = _column_shards([37] * 24)
        self.assertEqual(_resolve_peer_cols_per_rank(None, shards), (0, 0))
        total = bounds[-1]
        uneven = [
            (total * r // 5, total * (r + 1) // 5 - total * r // 5) for r in range(5)
        ]
        self.assertEqual(_resolve_peer_cols_per_rank(bounds, uneven), (0, 0))

        # Shard 1 starts one row before the fourth column.
        split = bounds[3] - 1
        shards[:2] = [(0, split), (split, bounds[6] - split)]
        self.assertEqual(_resolve_peer_cols_per_rank(bounds, shards), (0, 0))
        tables = _build_single_gpu_shard_tables(shards, mxfp4=True)
        for rank, (raw, (_, rows)) in enumerate(zip(tables[0], shards, strict=True)):
            # E2M1 1.0 with E8M0 scale 2**rank makes the owner observable.
            raw[: rows * 128].fill_(0x22)
            raw[rows * 128 :].fill_(127 + rank)
        ids = torch.tensor([[split - 1, split, split + 1, bounds[6]]], device="cuda")
        out = _gather(ids, tables, mxfp4=True, cols_per_rank=0)
        expected = out.new_tensor([1, 2, 2, 4]).view(1, 4, 1).expand_as(out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
