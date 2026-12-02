"""Engram group_shards config checks and group-store slot claiming. CPU only."""

import ctypes
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers import engram
from sglang.srt.layers.engram import _check_group_layout, _claim_group_slot
from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GROUP = {"replication": "group_shards", "group_size": 4, "group_store": "/s"}


class TestEngramGroupShardsConfig(CustomTestCase):
    def test_rejects_bad_group_shards_configs(self):
        bad = [
            {"replication": "group_shards", "group_store": "/s"},
            {"replication": "group_shards", "group_size": 4},
            {**GROUP, "group_size": "4"},
            {**GROUP, "lookup": "all_reduce"},
            {"group_size": 4},
            {"replication": "per_node", "placement": "cpu", "group_store": "/s"},
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                EngramConfig.from_dict(raw)


class TestEngramGroupStore(CustomTestCase):
    def test_concurrent_claims_get_unique_slots(self):
        world = 4
        with tempfile.TemporaryDirectory() as store:
            with ThreadPoolExecutor(world) as pool:
                slots = list(pool.map(_claim_group_slot, [store] * world, [world] * world))
            self.assertEqual(sorted(slots), list(range(world)))
            with self.assertRaisesRegex(RuntimeError, "slots are taken"):
                _claim_group_slot(store, world)

    def test_rejects_a_store_of_another_deployment(self):
        with tempfile.TemporaryDirectory() as store:
            self.assertEqual(_claim_group_slot(store, 2), 0)
            with self.assertRaisesRegex(RuntimeError, "is not for"):
                _claim_group_slot(store, 4)

    def test_rejects_a_non_empty_store(self):
        with tempfile.TemporaryDirectory() as store:
            open(os.path.join(store, "stale"), "w").close()
            with self.assertRaisesRegex(RuntimeError, "is not empty"):
                _claim_group_slot(store, 2)
            self.assertFalse(os.path.exists(os.path.join(store, "deployment")))

    def test_rejects_a_peer_with_another_table_layout(self):
        mine = dict(num_embeddings=1024, dim=512, mxfp4=False)
        _check_group_layout(mine, dict(mine), 1)
        for peer in ({**mine, "mxfp4": True}, {**mine, "dim": 256}, None):
            with (
                self.subTest(peer=peer),
                self.assertRaisesRegex(RuntimeError, "same Engram table"),
            ):
                _check_group_layout(mine, peer, 1)


class TestEngramHostTable(CustomTestCase):
    def test_hip_gtt_shard_uses_the_owned_allocation_and_device_alias(self):
        backing = (ctypes.c_uint8 * 13)()
        ptr = ctypes.addressof(backing)
        with (
            mock.patch.object(engram, "_is_hip", True),
            mock.patch.dict(
                os.environ,
                {"SGLANG_ENGRAM_HOST_GTT": "1", "HSA_USERPTR_FOR_PAGED_MEM": "0"},
            ),
            mock.patch.object(host_common, "_hip_host_malloc", return_value=ptr) as alloc,
            mock.patch.object(host_common, "_hip_host_free"),
            mock.patch.object(engram, "_registered_device_ptr", return_value=ptr + 4096) as alias,
        ):
            table = engram._HostTable("none", 13, "test", None)
            table.bytes.copy_(torch.arange(13, dtype=torch.uint8))
            table.dirty = True
            table.finish_load("test")
            self.assertEqual(list(backing), list(range(13)))
            self.assertEqual(table.device_ptr, ptr + 4096)
            self.assertFalse(table.dirty)
            alloc.assert_called_once_with(13)
            alias.assert_called_once_with(ptr)
            del table


if __name__ == "__main__":
    unittest.main()
