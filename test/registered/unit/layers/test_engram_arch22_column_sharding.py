"""Arch22 Engram column-sharded gather and E8M0 scale decoding. CPU only."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.layers.engram as engram_module
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
)
from sglang.srt.layers.engram import EngramEmbedding, _e8m0_to_float
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

COLUMN_BOUNDS = (0, 6, 12, 18)
NUM_EMBEDDINGS = COLUMN_BOUNDS[-1]
DIM = FP8_BLOCK_SIZE * 2


def _make_nonzero_int8_table() -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(NUM_EMBEDDINGS, dtype=torch.int64).unsqueeze(1)
    cols = torch.arange(DIM, dtype=torch.int64).unsqueeze(0)
    magnitudes = ((rows * 13 + cols * 5) % 63) + 1
    signs = 1 - 2 * ((rows + cols) % 2)
    weight = (magnitudes * signs).to(torch.int8)

    blocks = torch.arange(DIM // FP8_BLOCK_SIZE, dtype=torch.int64).unsqueeze(0)
    # Exponents 125..129 decode to exact powers of two in [0.25, 4.0].
    scale = (125 + ((rows + blocks * 3) % 5)).to(torch.uint8)
    return weight, scale


def _build_int8_shard(
    weight: torch.Tensor,
    scale: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> EngramEmbedding:
    parallel = SimpleNamespace(tp_rank=tp_rank, tp_size=tp_size)
    config = EngramConfig(
        lookup=EngramLookup.ALL_REDUCE,
        placement=EngramPlacement.GPU,
    )
    with (
        mock.patch.object(engram_module, "get_parallel", return_value=parallel),
        mock.patch.object(
            engram_module, "resolve_engram_config", return_value=config
        ),
    ):
        emb = EngramEmbedding(
            num_embeddings=NUM_EMBEDDINGS,
            dim=DIM,
            layer_id=0,
            column_bounds=COLUMN_BOUNDS,
            weight_dtype=torch.int8,
        )
    with torch.no_grad():
        emb.weight.copy_(weight[emb.row_start : emb.row_start + emb.rows])
        emb.scale.copy_(scale[emb.row_start : emb.row_start + emb.rows])
    return emb


class TestEngramArch22ColumnSharding(CustomTestCase):
    def setUp(self):
        self.weight, self.scale = _make_nonzero_int8_table()
        self.full = _build_int8_shard(self.weight, self.scale, tp_rank=0, tp_size=1)
        self.rank0 = _build_int8_shard(self.weight, self.scale, tp_rank=0, tp_size=2)
        self.rank1 = _build_int8_shard(self.weight, self.scale, tp_rank=1, tp_size=2)

    def _sample_indices(self, dtype: torch.dtype) -> torch.Tensor:
        # Column bounds (0, 6, 12, 18) with tp_size=2 split column 1 at row 9:
        # rank 0 owns [0, 9) -> columns slice(0, 2);
        # rank 1 owns [9, 18) -> columns slice(1, 3).
        return torch.tensor(
            [
                [1, 6, 12],  # split col 1 on rank 0 side (< 9)
                [2, 8, 17],  # split col 1 right below shard boundary (8 < 9)
                [3, 9, 14],  # split col 1 right at shard boundary (9 >= 9)
                [5, 11, 0],  # split col 1 on rank 1 side, padded 0 outside rank 0 cols
                [0, 7, 0],  # 0 inside rank 0 owned col 0 and padded 0 in col 2
                [4, 0, 15],  # 0 inside the split col 1 (neither missed nor doubled)
            ],
            dtype=dtype,
        )

    def test_gather_owned_hash_columns_matches_full_lookup(self):
        """Equal-row shards splitting a hash column with nonzero row 0 and padded
        ID 0 outside rank 0's columns must sum to the exact unsharded lookup."""
        self.assertEqual((self.rank0.row_start, self.rank0.rows), (0, 9))
        self.assertEqual(self.rank0._owned_hash_columns, slice(0, 2))
        self.assertEqual((self.rank1.row_start, self.rank1.rows), (9, 9))
        self.assertEqual(self.rank1._owned_hash_columns, slice(1, 3))
        self.assertIsNone(self.full._owned_hash_columns)

        for index_dtype in (torch.int64, torch.int32):
            with self.subTest(index_dtype=index_dtype):
                indices = self._sample_indices(index_dtype)
                expected = self.full._owned_rows(indices)
                self.assertEqual(expected.dtype, torch.bfloat16)

                part0 = self.rank0._gather_owned_hash_columns(
                    indices, self.rank0._owned_hash_columns
                )
                part1 = self.rank1._gather_owned_hash_columns(
                    indices, self.rank1._owned_hash_columns
                )
                self.assertEqual(part0.dtype, torch.bfloat16)
                self.assertEqual(part1.dtype, torch.bfloat16)

                torch.testing.assert_close(
                    part0, self.rank0._owned_rows(indices), atol=0, rtol=0
                )
                torch.testing.assert_close(
                    part1, self.rank1._owned_rows(indices), atol=0, rtol=0
                )
                torch.testing.assert_close(part0 + part1, expected, atol=0, rtol=0)

    def test_omitting_rank0_unowned_column_row0_is_visible(self):
        """With nonzero row 0, dropping rank 0's padded-0 contribution in an
        unowned column must visibly diverge from the full lookup."""
        indices = self._sample_indices(torch.int64)
        expected = self.full._owned_rows(indices)
        row_zero = self.full._owned_rows(torch.zeros((1, 1), dtype=torch.int64))
        self.assertGreater(row_zero.abs().max().item(), 0.0)

        part0 = self.rank0._gather_owned_hash_columns(
            indices, self.rank0._owned_hash_columns
        )
        part1 = self.rank1._gather_owned_hash_columns(
            indices, self.rank1._owned_hash_columns
        )

        broken_part0 = part0.clone()
        broken_part0[:, 2].zero_()
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(
                broken_part0 + part1, expected, atol=0, rtol=0
            )

    def test_e8m0_to_float_matches_shift_reference_for_all_bytes(self):
        """Byte-exhaustive (0..255) bit-exact parity for the int32 multiply
        E8M0 decode, including subnormal 0 -> 2**-127 and 255 -> +inf."""
        raw = torch.arange(256, dtype=torch.uint8)
        actual = _e8m0_to_float(raw)
        expected = (
            (raw.to(torch.int32) << 23)
            .view(torch.float32)
            .masked_fill(raw == 0, 2.0**-127)
        )
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(
            actual.view(torch.int32),
            expected.view(torch.int32),
            atol=0,
            rtol=0,
        )
        self.assertEqual(actual[0].item(), 2.0**-127)
        self.assertTrue(math.isinf(actual[255].item()) and actual[255].item() > 0)


if __name__ == "__main__":
    unittest.main()
