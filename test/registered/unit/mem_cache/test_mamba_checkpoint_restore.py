"""An int8 cache hit replaces a slot's state, including pending replay metadata."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMambaCheckpointRestore(unittest.TestCase):
    def test_recycled_slots_drop_only_their_pending_updates(self):
        pool = MambaCheckpointPool(
            num_layers=2,
            num_slots=4,
            num_heads=1,
            head_v_dim=2,
            head_k_dim=4,
            conv_shapes=[(2, 3)],
            conv_dtype=torch.bfloat16,
            device="cpu",
        )
        temporal = torch.arange(80).view(2, 5, 1, 2, 4).bfloat16()
        conv = torch.arange(60).view(2, 5, 2, 3).bfloat16()
        pending = torch.tensor([0, 5, 2, 4, 1], dtype=torch.int32)
        active = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=temporal, conv=[conv]),
            clear_kda_lazy_fold=lambda slots: pending.index_fill_(0, slots.long(), 0),
        )
        src = torch.tensor([2, 3])
        dst = torch.tensor([4, 1])
        pool.store_from_active(active, src, src)
        expected = pool.temporal.load(src, temporal.dtype)
        expected_conv = conv[:, src].clone()
        saved = temporal[:, src].clone()

        pool.load_to_active(active, src, dst)

        self.assertEqual(pending.tolist(), [0, 0, 2, 4, 0])
        torch.testing.assert_close(temporal[:, dst], expected, rtol=0, atol=0)
        torch.testing.assert_close(temporal[:, src], saved, rtol=0, atol=0)
        torch.testing.assert_close(conv[:, dst], expected_conv, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
