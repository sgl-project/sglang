import threading
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.storage.mooncake_store.mooncake_sharded_client import (
    ShardedMooncakeClient,
    parse_shards,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
    MooncakeStoreConfig,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

NOT_FOUND = -704
SHARDS = [
    {
        "master_server_address": f"127.0.0.1:26{i}51",
        "metadata_server": f"http://127.0.0.1:26{i}80/metadata",
        "device_name": f"ionic_{i}",
    }
    for i in range(4)
]


class ReplicateConfig:
    def __init__(self):
        self.replica_num = 1
        self.session_ids = []


class FakeClient:
    """Keeps the "pointers" it is given, so a read returns what was written."""

    def __init__(self):
        self.objects = {}
        self.buffers = []
        self.setup_args = None
        self.session_ids = {}

    def setup(self, *args, **kwargs):
        self.setup_args = args
        return 0

    def register_buffer(self, ptr, size):
        self.buffers.append((ptr, size))
        return 0

    def put(self, key, value, *args):
        self.objects[key] = value
        return 0

    def get(self, key):
        return self.objects[key]

    def is_exist(self, key):
        return int(key in self.objects)

    def batch_is_exist(self, keys):
        return [self.is_exist(key) for key in keys]

    batch_probe_key = batch_is_exist

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, config=None):
        self.objects.update(zip(keys, zip(ptrs, sizes)))
        if config is not None and config.session_ids:
            self.session_ids.update(zip(keys, config.session_ids, strict=True))
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes):
        return [
            sum(size) if self.objects.get(key) == (ptr, size) else NOT_FOUND
            for key, ptr, size in zip(keys, ptrs, sizes, strict=True)
        ]

    def batch_get_session_end(self, keys):
        return None

    def remove_all(self):
        self.objects.clear()


def _batch(count):
    keys = [f"page{i}_tp0_pp0" for i in range(count)]
    ptrs = [[1000 * i, 1000 * i + 500] for i in range(count)]
    sizes = [[i + 1, 7] for i in range(count)]
    return keys, ptrs, sizes


class TestShardedMooncakeClient(unittest.TestCase):
    def setUp(self):
        self.clients = [FakeClient() for _ in range(4)]
        self.store = ShardedMooncakeClient(self.clients)

    def test_batches_return_results_in_key_order(self):
        keys, ptrs, sizes = _batch(200)
        put = self.store.batch_put_from_multi_buffers(keys, ptrs, sizes)
        self.assertEqual(put, [0] * 200)
        stored = [key for client in self.clients for key in client.objects]
        self.assertCountEqual(stored, keys)
        for client in self.clients:
            self.assertGreater(len(client.objects), 25)

        lost = {keys[3], keys[150]}
        for client in self.clients:
            for key in lost:
                client.objects.pop(key, None)
        self.assertEqual(
            self.store.batch_is_exist(keys), [int(key not in lost) for key in keys]
        )
        self.assertEqual(
            self.store.batch_get_into_multi_buffers(keys, ptrs, sizes),
            [NOT_FOUND if key in lost else sum(size) for key, size in zip(keys, sizes)],
        )

    def test_small_batches_skip_shards_without_keys(self):
        self.assertEqual(self.store.batch_is_exist([]), [])
        with patch.object(FakeClient, "batch_is_exist", return_value=[1]) as call:
            self.assertEqual(self.store.batch_is_exist(["page"]), [1])
        call.assert_called_once_with(["page"])

    def test_shards_run_at_once(self):
        barrier = threading.Barrier(4)

        def meet(client, keys):
            barrier.wait(timeout=30)
            return [1] * len(keys)

        with patch.object(FakeClient, "batch_is_exist", meet):
            keys = _batch(100)[0]
            self.assertEqual(self.store.batch_is_exist(keys), [1] * 100)

    def test_a_failed_shard_fails_the_batch_after_the_others_finish(self):
        keys, ptrs, sizes = _batch(100)
        done = []

        def read(client, keys, ptrs, sizes):
            if client is self.clients[0]:
                raise RuntimeError("read failed")
            done.append(client)
            return [0] * len(keys)

        with patch.object(FakeClient, "batch_get_into_multi_buffers", read):
            with self.assertRaisesRegex(RuntimeError, "read failed"):
                self.store.batch_get_into_multi_buffers(keys, ptrs, sizes)
        self.assertEqual(len(done), 3)
        self.assertIsNone(self.store.batch_get_session_end(keys))

    def test_each_shard_gets_the_session_ids_of_its_keys(self):
        keys, ptrs, sizes = _batch(50)
        config = ReplicateConfig()
        config.replica_num = 2
        config.session_ids = [f"session-{key}" for key in keys]
        self.store.batch_put_from_multi_buffers(keys, ptrs, sizes, config)
        for client in self.clients:
            self.assertEqual(
                client.session_ids, {key: f"session-{key}" for key in client.objects}
            )

    def test_buffers_are_registered_with_every_shard(self):
        self.assertEqual(self.store.register_buffer(4096, 64), 0)
        for client in self.clients:
            self.assertEqual(client.buffers, [(4096, 64)])
        with patch.object(FakeClient, "register_buffer", return_value=-12):
            self.assertEqual(self.store.register_buffer(8192, 64), -12)


class TestShardConfig(unittest.TestCase):
    def test_rejects_malformed_shards(self):
        for shards in (
            [],
            {},
            "127.0.0.1:26051",
            ["127.0.0.1:26051"],
            [{"master_server_address": "127.0.0.1:26051"}],
            [{**SHARDS[0], "master_server_address": ""}],
            [{**SHARDS[0], "device_name": None}],
            [{**SHARDS[0], "device": "ionic_0"}],
            [SHARDS[0], SHARDS[0]],
        ):
            with self.subTest(shards=shards), self.assertRaises(ValueError):
                parse_shards(shards)
        self.assertEqual(parse_shards(None), ())

    def test_rejects_options_of_a_single_pool(self):
        for name, value in (
            ("master_server_address", "127.0.0.1:26051"),
            ("metadata_server", "P2PHANDSHAKE"),
            ("device_name", "ionic_0"),
            ("check_server", True),
            ("standalone_storage", True),
            ("enable_ssd_offload", True),
            ("hbm_segment_size", 1 << 30),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                MooncakeStoreConfig.load_from_extra_config(
                    {"shards": SHARDS, name: value}
                )

    def _make_store(self, **extra_config):
        clients = []

        def make_client():
            clients.append(FakeClient())
            return clients[-1]

        module = types.ModuleType("mooncake.store")
        module.MooncakeDistributedStore = make_client
        module.ReplicateConfig = ReplicateConfig
        storage_config = SimpleNamespace(
            tp_rank=1,
            tp_size=2,
            dcp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            model_name="model",
            should_split_heads=False,
            tp_lcm_size=None,
            unified_suffixes=None,
            unified_chunk_spans=None,
            extra_config={"protocol": "rdma", "global_segment_size": 0, **extra_config},
        )
        modules = {"mooncake": types.ModuleType("mooncake"), "mooncake.store": module}
        with patch.dict("sys.modules", modules):
            return MooncakeStore(storage_config), clients

    def test_store_connects_each_client_to_its_shard(self):
        store, clients = self._make_store(shards=SHARDS)
        self.assertIsInstance(store.store, ShardedMooncakeClient)
        self.assertEqual(len(clients), 4)
        for client, shard in zip(clients, SHARDS):
            self.assertEqual(client.setup_args[1], shard["metadata_server"])
            self.assertEqual(client.setup_args[5], shard["device_name"])
            self.assertEqual(client.setup_args[6], shard["master_server_address"])
            # Warmup reached every pool.
            self.assertEqual(len(client.objects), 1)
        self.assertTrue(store.use_probe_key)

    def test_group_semantics_need_one_pool(self):
        with self.assertRaisesRegex(ValueError, "group semantics"):
            self._make_store(shards=SHARDS, enable_group_semantics=True)

    def test_store_without_shards_uses_the_client_itself(self):
        store, clients = self._make_store(master_server_address="127.0.0.1:26051")
        self.assertEqual(clients, [store.store])


if __name__ == "__main__":
    unittest.main()
