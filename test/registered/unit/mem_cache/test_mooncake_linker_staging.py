"""Staged Mooncake linker loads: whole-object reads into a device staging
buffer, then one scatter into the per-layer pool rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

LAYERS = 3


class LayerPool:
    def __init__(self, rows, row_bytes, mapped_layers):
        self.row = row_bytes
        self.mapped = mapped_layers
        self.layers = {
            layer: torch.zeros(rows * row_bytes, dtype=torch.uint8, device="cuda")
            for layer in mapped_layers
        }

    def prepare_locations(self, host_indices):
        return list(host_indices)

    def get_prepared_layers_range_meta(self, locations, layers):
        layers = [layer for layer in layers if layer in self.mapped]
        ptrs = [
            [self.layers[layer].data_ptr() + row * self.row for layer in layers]
            for row in locations
        ]
        offsets = [[i * self.row for i in range(len(layers))] for _ in locations]
        return ptrs, [[self.row] * len(layers) for _ in locations], offsets


class ObjectStore:
    def __init__(self, objects, staging):
        self.objects = objects
        self.staging = staging
        self.calls = []
        self.open_sessions = set()

    def batch_get_session_start(self, keys):
        self.open_sessions.update(keys)
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        self.open_sessions.difference_update(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, ptrs, sizes, offsets):
        self.calls.append(len(keys))
        for key, (ptr,), (size,), (offset,) in zip(keys, ptrs, sizes, offsets):
            assert key in self.open_sessions
            start = ptr - self.staging.data_ptr()
            self.staging[start : start + size] = self.objects[key][
                offset : offset + size
            ]
        return [sum(s) for s in sizes]


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestStagedLoad(CustomTestCase):
    def setUp(self):
        self.rows = [5, 0, 3, 6, 1, 4, 2]
        self.pools = {
            PoolName.KV: LayerPool(rows=8, row_bytes=40, mapped_layers=[0, 1, 2]),
            PoolName.INDEXER: LayerPool(rows=8, row_bytes=24, mapped_layers=[0, 2]),
        }
        self.keys = {
            name: [f"{name.value}{i}" for i in range(7)] for name in self.pools
        }
        self.objects = {
            key: torch.randint(
                0,
                256,
                (len(pool.mapped) * pool.row,),
                dtype=torch.uint8,
                device="cuda",
            )
            for name, pool in self.pools.items()
            for key in self.keys[name]
        }
        linker = object.__new__(MooncakeDirectLinker)
        linker.num_layers = LAYERS
        linker.device = torch.cuda.current_device()
        linker.load_stream = torch.cuda.Stream()
        # 128-byte KV slots and 64-byte indexer slots: 7 + 7 objects take four chunks.
        linker.staging = torch.zeros(3 * 128, dtype=torch.uint8, device="cuda")
        self.store = ObjectStore(self.objects, linker.staging)
        linker.storage = SimpleNamespace(
            store=self.store,
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, None),
            _tag_keys=lambda keys: keys,
        )
        linker.pools = self.pools
        linker.load_layer_group = 1
        linker.layer_done_counter = LayerWiseLoadCounter(LAYERS)
        self.linker = linker
        self.transfers = [
            PoolTransfer(name=name, keys=self.keys[name], host_indices=self.rows)
            for name in self.pools
        ]

    def assert_rows_landed(self):
        self.assertEqual(self.store.calls, [3, 3, 5, 3])
        self.assertFalse(self.store.open_sessions)
        for name, pool in self.pools.items():
            for key, row in zip(self.keys[name], self.rows):
                for i, layer in enumerate(pool.mapped):
                    self.assertTrue(
                        torch.equal(
                            pool.layers[layer][row * pool.row : (row + 1) * pool.row],
                            self.objects[key][i * pool.row : (i + 1) * pool.row],
                        ),
                        (key, layer),
                    )

    def test_layer_wise_chunks_mixing_pools_land_every_row(self):
        index = self.linker.layer_done_counter.update_producer()
        self.linker.load_layer_wise(index, [self.transfers])
        self.assertTrue(self.linker.layer_done_counter.finish(index))
        self.assert_rows_landed()

    def test_prefetch_lands_every_row_and_closes_sessions(self):
        self.assertTrue(self.linker.load_all_layers(self.transfers))
        self.assert_rows_landed()


if __name__ == "__main__":
    unittest.main()
