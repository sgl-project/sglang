"""GPU unit tests for column-direct owner lookup in engram_gather_peer."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.layers.engram import _resolve_peer_cols_per_rank
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _build_single_gpu_shard_tables(
    shards: list[tuple[int, int]],
    *,
    dim: int = 256,
    mxfp4: bool = True,
):
    """Allocate separate CUDA buffers per shard and build peer gather tables."""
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


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestEngramPeerColOwner(unittest.TestCase):
    def test_col_direct_matches_binary_search_bitwise_fp8_and_mxfp4(self):
        # 24 columns across 8 shards (3 cols per shard), irregular prime sizes per column.
        col_sizes = [31 + i * 7 for i in range(24)]
        bounds = [0]
        for sz in col_sizes:
            bounds.append(bounds[-1] + sz)
        column_bounds = tuple(bounds)
        k = 24 // 8
        shards = [
            (column_bounds[r * k], column_bounds[(r + 1) * k] - column_bounds[r * k])
            for r in range(8)
        ]

        cpr, expected_cols = _resolve_peer_cols_per_rank(column_bounds, shards)
        self.assertEqual((cpr, expected_cols), (3, 24))

        for mxfp4 in (True, False):
            with self.subTest(mxfp4=mxfp4):
                _buffers, w_bias, s_bias, starts = _build_single_gpu_shard_tables(
                    shards, dim=256, mxfp4=mxfp4
                )

                # Test exact boundary IDs (first and last row of every column) + random rows.
                lo = torch.tensor(column_bounds[:-1], device="cuda", dtype=torch.int64)
                hi = torch.tensor(column_bounds[1:], device="cuda", dtype=torch.int64)
                g = torch.Generator(device="cuda").manual_seed(99)
                rand_rows = (
                    lo
                    + (
                        torch.rand(
                            64, 24, generator=g, device="cuda", dtype=torch.float64
                        )
                        * (hi - lo).double()
                    ).long()
                )
                rand_rows = torch.minimum(rand_rows, hi - 1)
                ids = torch.cat(
                    [lo.unsqueeze(0), (hi - 1).unsqueeze(0), rand_rows], dim=0
                )

                out_opt = torch.empty(
                    *ids.shape, 256, dtype=torch.bfloat16, device="cuda"
                )
                out_ref = torch.empty_like(out_opt)
                engram_gather_peer(
                    ids,
                    out_opt,
                    w_bias,
                    s_bias,
                    starts,
                    256,
                    FP8_BLOCK_SIZE,
                    mxfp4=mxfp4,
                    cols_per_rank=cpr,
                )
                engram_gather_peer(
                    ids,
                    out_ref,
                    w_bias,
                    s_bias,
                    starts,
                    256,
                    FP8_BLOCK_SIZE,
                    mxfp4=mxfp4,
                    cols_per_rank=0,
                )
                self.assertTrue(
                    torch.equal(out_opt.view(torch.int16), out_ref.view(torch.int16))
                )

    def test_fallbacks_for_non_divisible_group_shards_and_equal_row_split(self):
        col_sizes = [37] * 24
        bounds = [0]
        for sz in col_sizes:
            bounds.append(bounds[-1] + sz)
        column_bounds = tuple(bounds)
        k = 24 // 8
        aligned_shards = [
            (column_bounds[r * k], column_bounds[(r + 1) * k] - column_bounds[r * k])
            for r in range(8)
        ]

        # 1) _GroupShards (is_direct_peer=False) must keep binary search
        self.assertEqual(
            _resolve_peer_cols_per_rank(
                column_bounds, aligned_shards, is_direct_peer=False
            ),
            (0, 0),
        )

        # 2) Equal-row split not aligned to column boundaries must keep binary search
        total = column_bounds[-1]
        equal_shards = [
            (total * r // 8, total * (r + 1) // 8 - total * r // 8) for r in range(8)
        ]
        equal_shards[0] = (0, equal_shards[0][1] - 1)
        equal_shards[1] = (equal_shards[0][1], equal_shards[1][1] + 1)
        self.assertEqual(
            _resolve_peer_cols_per_rank(column_bounds, equal_shards), (0, 0)
        )

        # 3) Non-divisible world size (24 % 5 != 0) keeps binary search
        shards_5 = [
            (total * r // 5, total * (r + 1) // 5 - total * r // 5) for r in range(5)
        ]
        self.assertEqual(_resolve_peer_cols_per_rank(column_bounds, shards_5), (0, 0))

        # Verify fallback lookup still runs cleanly and produces finite outputs
        _buffers, w_bias, s_bias, starts = _build_single_gpu_shard_tables(
            equal_shards, dim=256, mxfp4=True
        )
        lo = torch.tensor(column_bounds[:-1], device="cuda", dtype=torch.int64)
        out = torch.empty(1, 24, 256, dtype=torch.bfloat16, device="cuda")
        engram_gather_peer(
            lo.unsqueeze(0),
            out,
            w_bias,
            s_bias,
            starts,
            256,
            FP8_BLOCK_SIZE,
            mxfp4=True,
            cols_per_rank=0,
        )
        self.assertEqual(tuple(out.shape), (1, 24, 256))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
