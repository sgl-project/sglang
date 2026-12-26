"""CPU regression tests for the NPU DWDP shard store."""

import sys
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import kda_vmm
from sglang.srt.layers.communication.dense_dwdp.layout import UnitLayout
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestKdaVmmSlots(unittest.TestCase):
    def _store(self):
        layout = UnitLayout([((4, 4), 2), ((4, 4), 0)], 2)
        store = kda_vmm.NpuVmmShardStore(
            unit_layers=[0, 1, 2],
            slot_numel=layout.slot_numel,
            num_slots=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            dummy_load=False,
        )
        store.layouts = [layout] * 3
        return store

    def test_prefetch_writes_only_the_next_slot(self):
        weights = torch.arange(3 * 2 * 4 * 4, dtype=torch.float32).view(3, 2, 4, 4)
        stores = [self._store(), self._store()]
        for rank, store in enumerate(stores):
            size = store.layouts[0].shard_numel
            store.group_rank = rank
            store._unit_offset = [0, size, 2 * size]
            store.shard = torch.empty(3 * size)
            for u, projections in enumerate(weights):
                for i, weight in enumerate(projections):
                    store.load(u, i, weight)

        for store in stores:
            store.peers = [peer.shard for peer in stores]
            store._staging = torch.empty(8)
            store._ops = [store._npu_ops(u) for u in range(3)]
            for u in range(3):
                store.copy_unit(u, stream=None)
                # Unit 2 reuses slot 0 while unit 1 must remain intact.
                for unit in range(max(0, u - 1), u + 1):
                    for i, weight in enumerate(weights[unit]):
                        self.assertTrue(torch.equal(store.param_view(unit, i), weight))

    def test_same_hostname_on_different_nodes_uses_fabric(self):
        store = self._store()
        acl, torch_npu = Mock(), Mock()
        rt = acl.rt
        rt.device_get_bare_tgid.return_value = (10, 0)
        rt.mem_get_allocation_granularity.return_value = (4096, 0)
        rt.malloc_physical.return_value = (1, 0)
        rt.reserve_mem_address.return_value = (4096, 0)
        rt.map_mem.return_value = 0
        torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata.side_effect = (
            lambda meta, storage: torch.empty(meta["size"])
        )

        def gather(values, value, group):
            values[:] = [value, value]
            if isinstance(value, tuple):
                self.assertEqual(value[0], (0, "shared"))
                values[1] = ((1, "shared"), 1, 11)

        with (
            patch.dict(sys.modules, acl=acl, torch_npu=torch_npu),
            patch.object(kda_vmm, "get_parallel", return_value=Mock(node_rank=0)),
            patch.object(kda_vmm.socket, "gethostname", return_value="shared"),
            patch.object(kda_vmm, "dist") as dist,
            patch.object(kda_vmm, "_FabricHandleAPI") as fabric,
            patch.object(kda_vmm, "_release"),
        ):
            dist.get_world_size.return_value = 2
            dist.all_gather_object.side_effect = gather
            store.map_shards(group=None, group_rank=0)
        fabric.return_value.import_handle.assert_called_once()
        rt.device_enable_peer_access.assert_not_called()


if __name__ == "__main__":
    unittest.main()
