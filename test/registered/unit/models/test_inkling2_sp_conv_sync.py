"""Inkling2 prefill SP conv-state sync (inkling2_sp_hip): the sync through strided views of the conv-state pools
writes the same bytes as syncing each module's cache on its own, for caches that are layer views of interleaved
pools plus a stray cache, with dead slots, a duplicated slot and owned / not-owned rows. One rank: the sum is the
identity."""

import contextlib
import unittest

import torch

from sglang.srt.models.inkling_common import inkling2_sp_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _OneRank:
    world = 1

    class pynccl:
        @staticmethod
        def change_state(enable):
            return contextlib.nullcontext()

        @staticmethod
        def all_reduce(t):
            return t


def _per_module_sync(caches, slots, owned):
    """Each module's cache synced on its own: stage the owned rows, sum, write back the live slots."""
    live = slots >= 0
    first = torch.argmax(live.to(torch.int32)).view(1)
    index = torch.where(live, slots, slots.index_select(0, first))
    for cache in caches:
        rows = cache[slots.clamp(min=0)]
        rows = torch.where(owned.view(-1, 1, 1), rows, torch.zeros_like(rows))
        cache[index] = torch.where(
            live.view(-1, 1, 1), rows, rows.index_select(0, first)
        )


def _caches(seed, layers=5, n_slots=11, row=(6, 3)):
    g = torch.Generator().manual_seed(seed)
    pools = [torch.randn((layers, n_slots, *row), generator=g) for _ in range(2)]
    stray = torch.randn((n_slots, *row), generator=g)
    # staging order interleaves the two streams, as the attention and MLP convolutions do
    return pools, [pool[layer] for layer in range(layers) for pool in pools] + [stray]


class TestSpConvSync(CustomTestCase):
    def test_pooled_sync_equals_per_module_sync(self):
        slots = torch.tensor([3, -1, 7, 3, 0, -1, 9])  # dead entries, slot 3 twice
        owned = torch.tensor([True, False, True, False, True, True, False])
        for seed in range(3):
            _, ref = _caches(seed)
            _per_module_sync(ref, slots, owned)
            pools, caches = _caches(seed)
            step = inkling2_sp_hip.SpStep(
                comms=_OneRank(), tokens=8, shard=8, offset=0, block_start=0, conv={},
                query_start_loc=torch.zeros(2, dtype=torch.int32), slots=slots, owned=owned,
                track_rows=None, staged=list(caches),
            )  # fmt: skip
            self.assertEqual(
                len(inkling2_sp_hip._pool_views(caches)), 3
            )  # two pools + the stray cache
            step.sync_conv_states()
            for got, want in zip(caches, ref):
                self.assertTrue(torch.equal(got, want), f"seed {seed}")


if __name__ == "__main__":
    unittest.main()
