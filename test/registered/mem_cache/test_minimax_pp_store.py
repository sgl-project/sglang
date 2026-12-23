"""CPU-only validation of direct PP stage discovery and prefix consensus."""
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


source = Path(__file__).resolve().parents[3] / (
    "python/sglang/srt/mem_cache/storage/mooncake_store/minimax_pp_store.py"
)
spec = importlib.util.spec_from_file_location("minimax_pp_store", source)
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


class TestStageStores(unittest.TestCase):
    def setUp(self):
        self.pools = [
            dict(master=f"m{i}", metadata=f"http://meta{i}", device=f"nic{i}")
            for i in range(4)
        ]
        self.clients = []
        self.missing = set()
        self.maps = [dict(kv=f"s{i}", indexer=f"s{i}") for i in range(4)]
        self.maps[-1]["draft"] = "s3"
        self.storage = SimpleNamespace(
            _batch_exist=lambda keys: self.probe(0, keys),
            config=SimpleNamespace(local_hostname="host"),
            _tag_keys=lambda keys: ["tag/" + k for k in keys],
        )

    def probe(self, stage, keys):
        assert all(f"_s{stage}_" in key for key in keys)
        return [int(key not in self.missing) for key in keys]

    def client(self):
        stage = len(self.clients) + 1
        client = SimpleNamespace(
            setup=lambda *args: 0 if args[-1] == f"m{stage}" else -1,
            batch_is_exist=lambda keys: self.probe(stage, keys),
            close=lambda: setattr(client, "closed", True),
        )
        self.clients.append(client)
        return client

    def stores(self):
        stores = pp.PipelineStores(
            self.storage, self.pools, self.maps, make_client=self.client
        )
        self.addCleanup(stores.close)
        return stores

    def test_routes(self):
        for stage in range(4):
            cfg = dict(m31_pp_store_pools=self.pools)
            pp.configure_stage(cfg, pp_rank=stage, pp_size=4, tp_size=1)
            self.assertEqual(cfg["master_server_address"], f"m{stage}")
            self.assertEqual(cfg["device_name"], f"nic{stage}")
        cfg = dict(mode="legacy")
        self.assertIsNone(pp.configure_stage(cfg, pp_rank=0, pp_size=1, tp_size=4))
        self.assertEqual(cfg, dict(mode="legacy"))

    def test_bad_topology(self):
        with self.assertRaises(ValueError):
            pp.configure_stage(dict(m31_pp_store_pools=self.pools),
                               pp_rank=0, pp_size=1, tp_size=4)
        self.maps[3].pop("draft")
        with self.assertRaises(ValueError):
            self.stores()

    def test_concurrent_requests(self):
        stores = self.stores()
        batches = [["a", "b", "c"], [], ["x", "y"]]
        self.assertEqual(stores.lookup(batches), [[1, 2, 3], [], [1, 2]])
        for i, names in enumerate(self.maps):
            for name in names:
                component = "k" if name == "kv" else name
                self.missing = {f"tag/b_s{i}_{component}"}
                self.assertEqual(stores.lookup(batches), [[1], [], [1, 2]])
        stores.close()
        self.assertTrue(all(c.closed for c in self.clients))

    def test_batch_boundary(self):
        self.missing.add("tag/2051_s3_draft")
        hits, other = self.stores().lookup([[str(i) for i in range(4097)], ["last"]])
        self.assertEqual(len(hits), 2051)
        self.assertEqual(other, [1])

    def test_truncated_reply_forces_miss(self):
        self.storage._batch_exist = lambda keys: []
        with self.assertLogs(pp.logger, "ERROR"):
            self.assertEqual(self.stores().lookup([["a"]]), [[]])


if __name__ == "__main__":
    unittest.main()
