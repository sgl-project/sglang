"""The NPU copy plan must leave an in-flight compute slot intact."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.kda_vmm import NpuVmmShardStore
from sglang.srt.layers.communication.kda_dwdp.layout import UnitLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="weekly", runner_config="cpu")


class TestKdaVmmSlots(unittest.TestCase):
    def test_prefetch_writes_only_the_next_slot(self):
        layout = UnitLayout([((4, 4), 2), ((4, 4), 0)], 2)
        store = NpuVmmShardStore(
            unit_layers=[0, 1],
            slot_numel=layout.slot_numel,
            num_slots=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        store.group_rank = 0
        store.layouts = [layout, layout]
        store._unit_offset = [0, layout.shard_numel]
        store.peers = [
            torch.cat(
                [
                    torch.full((layout.shard_numel,), float(rank + 2 * u))
                    for u in range(2)
                ]
            )
            for rank in range(2)
        ]
        store._staging = torch.empty(8)
        store._ops = [store._npu_ops(u) for u in range(2)]
        for u in range(2):
            store.copy_unit(u, stream=None)
        for u in range(2):
            base = 2.0 * u
            expected_in = torch.tensor([base, base + 1] * 2).view(4, 1).expand(4, 4)
            expected_out = torch.tensor([base, base, base + 1, base + 1]).expand(4, 4)
            self.assertTrue(torch.equal(store.param_view(u, 0), expected_in))
            self.assertTrue(torch.equal(store.param_view(u, 1), expected_out))


if __name__ == "__main__":
    unittest.main()
