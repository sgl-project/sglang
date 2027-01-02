import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.qwen4_stream_prefill import LayerStream


class TestQwen4StreamPrefillEPLB(unittest.TestCase):
    def test_refresh_reorders_pinned_weights_on_eplb_rebalance(self):
        dummy_map = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
        dummy_meta = SimpleNamespace(physical_to_logical_map_cpu=dummy_map)

        ls = object.__new__(LayerStream)
        ls.layer_idx = 0
        ls._phys_to_log = [0, 1, 2, 3]
        base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        ls.weights = {"w": base.pin_memory() if torch.cuda.is_available() else base.clone()}
        LayerStream.copy_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        LayerStream.prefetched_layer = 0

        with patch(
            "sglang.srt.eplb.expert_location_dispatch.get_global_expert_location_metadata",
            return_value=dummy_meta,
        ):
            # No-op when map is unchanged
            ls._maybe_refresh_eplb()
            self.assertEqual(LayerStream.prefetched_layer, 0)
            self.assertTrue(torch.equal(ls.weights["w"], base))

            # Rebalance: [0, 1, 2, 3] -> [2, 0, 3, 1]
            dummy_map[0] = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
            ls._maybe_refresh_eplb()
            expected = torch.tensor(
                [[8, 9, 10, 11], [0, 1, 2, 3], [12, 13, 14, 15], [4, 5, 6, 7]],
                dtype=torch.float32,
            )
            self.assertTrue(torch.equal(ls.weights["w"], expected))
            self.assertEqual(ls._phys_to_log, [2, 0, 3, 1])
            self.assertEqual(LayerStream.prefetched_layer, -1)


if __name__ == "__main__":
    unittest.main()
