"""Unit tests for gathering the QSA indexer's compressed keys on CPU tensors."""

import unittest
from itertools import accumulate

import torch

from sglang.srt.layers.attention.qsa.kernel import gather_qsa_compressed_keys
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

COMPRESS_RATIO = 4
PAGE_SIZE = 64


def _page_aligned_slot_table(lengths):
    """Page-aligned token slots on shuffled pages, as the QSA allocator hands out."""
    max_len = max(lengths)
    pages_per_request = -(-max_len // PAGE_SIZE)
    num_pages = len(lengths) * pages_per_request
    pages = torch.randperm(2 * num_pages)[:num_pages].reshape(len(lengths), -1, 1)
    slots = pages * PAGE_SIZE + torch.arange(PAGE_SIZE)
    return slots.reshape(len(lengths), -1)[:, :max_len].to(torch.int32)


def _gather(compressed, token_slot_table, lengths):
    blocks = [length // COMPRESS_RATIO for length in lengths]
    cu_blocks = torch.tensor([0, *accumulate(blocks)], dtype=torch.int32)
    return gather_qsa_compressed_keys(
        compressed,
        token_slot_table,
        cu_blocks,
        sum(blocks),
        max(blocks),
        COMPRESS_RATIO,
    )


class TestQSACompressedKeyGather(CustomTestCase):
    def test_cpu_gather_packs_every_request_in_sequence_order(self):
        torch.manual_seed(11)
        lengths = [131, 3, 4096 + 7, 64, 257]
        token_slot_table = _page_aligned_slot_table(lengths)
        capacity = int(token_slot_table.max()) // COMPRESS_RATIO + 1
        compressed = torch.randn(capacity, 1, 128).to(torch.bfloat16)

        keys = _gather(compressed, token_slot_table, lengths)

        expected = torch.cat(
            [
                compressed.index_select(
                    0,
                    token_slot_table[
                        row,
                        : (length // COMPRESS_RATIO) * COMPRESS_RATIO : COMPRESS_RATIO,
                    ].long()
                    // COMPRESS_RATIO,
                )
                for row, length in enumerate(lengths)
            ]
        )
        self.assertEqual(keys.dtype, compressed.dtype)
        self.assertTrue(torch.equal(keys, expected))

    def test_cpu_gather_without_a_complete_block_is_empty(self):
        lengths = [3, 1]
        token_slot_table = _page_aligned_slot_table(lengths)
        compressed = torch.randn(PAGE_SIZE, 1, 128).to(torch.bfloat16)

        keys = _gather(compressed, token_slot_table, lengths)

        self.assertEqual(tuple(keys.shape), (0, 1, 128))


if __name__ == "__main__":
    unittest.main()
