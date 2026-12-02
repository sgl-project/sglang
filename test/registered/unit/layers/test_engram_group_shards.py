"""Engram group_shards config checks, group-store slot claiming, and which
placements a loader reads on the host. CPU only."""

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.layers.engram as engram
from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import (
    ENGRAM_TABLE_TENSOR_PATTERN,
    _check_group_layout,
    _claim_group_slot,
    engram_host_tensor_pattern,
)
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


class TestEngramHostTensorPattern(CustomTestCase):
    def test_only_host_placed_tables_are_declared(self):
        """Tables in GPU memory, and checkpoints without Engram layers, stay
        with the device loader."""
        layers, none = (1, 14), ()
        cases = [
            ({"placement": "cpu"}, layers, ENGRAM_TABLE_TENSOR_PATTERN),
            (
                {"placement": "cpu", "replication": "per_node"},
                layers,
                ENGRAM_TABLE_TENSOR_PATTERN,
            ),
            ({"placement": "gpu"}, layers, None),
            (None, layers, None),
            ({"placement": "cpu"}, none, None),
        ]
        for raw, layer_ids, expected in cases:
            config = None if raw is None else EngramConfig.from_dict(raw)
            exec_config = SimpleNamespace(offload=SimpleNamespace(engram_config=config))
            with (
                self.subTest(raw=raw, layer_ids=layer_ids),
                patch.object(engram, "get_exec", return_value=exec_config),
            ):
                self.assertEqual(
                    engram_host_tensor_pattern(
                        SimpleNamespace(engram_layer_ids=layer_ids)
                    ),
                    expected,
                )


class TestEngramGroupStore(CustomTestCase):
    def test_concurrent_claims_get_unique_slots(self):
        world = 4
        with tempfile.TemporaryDirectory() as store:
            with ThreadPoolExecutor(world) as pool:
                slots = list(
                    pool.map(_claim_group_slot, [store] * world, [world] * world)
                )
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


if __name__ == "__main__":
    unittest.main()
