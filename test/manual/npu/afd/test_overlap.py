"""V4 slot partition tests. Run in the SGLang environment without loading weights."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.afd.overlap import _split_cache, bind_decode_slots
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc
from sglang.srt.model_executor.forward_mode import ForwardMode


def child(lens, span, prefixes=None):
    return SimpleNamespace(
        seq_lens_cpu=torch.tensor(lens),
        forward_mode=ForwardMode.DECODE if prefixes is None else ForwardMode.EXTEND,
        extend_prefix_lens_cpu=prefixes,
        tbo_parent_token_range=span,
    )


class TestSlotPartition(unittest.TestCase):
    def test_graph_decode_padding(self):
        parent = SimpleNamespace(
            batch_size=8,
            num_padding=2,
            positions=torch.arange(8),
            seq_lens_cpu=torch.tensor([128, 9, 12, 13, 256, 16, 4, 128]),
            out_cache_loc_dsv4=DSV4OutCacheLoc(
                torch.arange(6),
                torch.arange(6) + 10,
                torch.tensor([20, 21, 22, 23, 0, 0]),
                torch.tensor([30, 31]),
            ),
        )
        a, b = (SimpleNamespace(batch_size=4) for _ in range(2))
        bind_decode_slots(parent, a, slice(None, 4))
        bind_decode_slots(parent, b, slice(4, None))
        left, right = a.out_cache_loc_dsv4, b.out_cache_loc_dsv4
        self.assertEqual((a.num_padding, b.num_padding), (0, 2))
        self.assertEqual(left.out_c4_loc.tolist(), [20, 21])
        self.assertEqual(right.out_c4_loc.tolist(), [22, 23])
        self.assertEqual(left.out_c128_loc.tolist(), [30])
        self.assertEqual(right.out_c128_loc.tolist(), [31])
        self.assertEqual(right.out_swa_loc.tolist(), [14, 15])
        self.assertEqual(b.positions.tolist(), [4, 5, 6, 7])
        parent.num_padding = 5
        bind_decode_slots(parent, b, slice(4, None))
        self.assertEqual(b.num_padding, 4)
        self.assertEqual(b.out_cache_loc_dsv4.out_c4_loc.numel(), 0)

    def test_decode_padding(self):
        bundle = DSV4OutCacheLoc(
            torch.arange(4),
            torch.arange(4) + 10,
            torch.tensor([20, 21, 0, 0]),
            torch.tensor([30]),
        )
        a, b = _split_cache(bundle, [child([11, 9], (0, 2)), child([12, 128], (2, 4))])
        self.assertEqual(a.out_c4_loc.numel(), 0)
        self.assertEqual(b.out_c4_loc.tolist(), [20, 21])
        self.assertEqual(a.out_c128_loc.numel(), 0)
        self.assertEqual(b.out_c128_loc.tolist(), [30])
        self.assertEqual(b.out_swa_loc.tolist(), [12, 13])

    def test_compact_positions_with_prefix(self):
        # Prefix 123, then two chunks of 4 and 6. C128 closes in the second.
        bundle = DSV4OutCacheLoc(
            torch.arange(10),
            torch.arange(10) + 10,
            torch.tensor([1, 2, 3]),
            torch.tensor([41]),
        )
        a, b = _split_cache(
            bundle, [child([127], (0, 4), [123]), child([133], (4, 10), [127])]
        )
        self.assertEqual(a.out_full_loc.tolist(), [0, 1, 2, 3])
        self.assertEqual(a.out_c4_loc.tolist(), [1])
        self.assertEqual(b.out_c4_loc.tolist(), [2, 3])
        self.assertEqual(a.out_c128_loc.numel(), 0)
        self.assertEqual(b.out_c128_loc.tolist(), [41])


if __name__ == "__main__":
    unittest.main()
