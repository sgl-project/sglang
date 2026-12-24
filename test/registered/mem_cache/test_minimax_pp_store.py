"""CPU-only validation of direct PP stage discovery and prefix consensus."""
import importlib.util
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


source = Path(__file__).resolve().parents[3] / (
    "python/sglang/srt/mem_cache/storage/mooncake_store/minimax_pp_store.py"
)
spec = importlib.util.spec_from_file_location("minimax_pp_store", source)
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


dspec = importlib.util.spec_from_file_location(
    "minimax_draft_state", source.with_name("minimax_draft_state.py")
)
state = importlib.util.module_from_spec(dspec)
dspec.loader.exec_module(state)


class TestStoreObserver(unittest.TestCase):
    def test_sample_every_is_opt_in_and_requires_stage_pools(self):
        for config in ({}, {"m31_pp_sample_every": 0}):
            self.assertIsNone(pp.StoreObserver.configure(config, 0, None, "prefetch"))
            self.assertEqual(config, {})
        for value, pools, mode in (
            (-1, [], "layer_wise"),
            ("1", [], "layer_wise"),
            (True, [], "layer_wise"),
            (1, None, "layer_wise"),
            (1, [], "prefetch"),
        ):
            with self.assertRaises(ValueError):
                pp.StoreObserver.configure(
                    {"m31_pp_sample_every": value}, 0, pools, mode
                )

    def test_admission_distinguishes_lost_anchor_from_lost_device_hit(self):
        observer = pp.StoreObserver(0, 64)
        for start, loaded, admitted in ((None, 0, 128), (256, 0, 128), (0, 384, 512)):
            observer.admission(
                SimpleNamespace(
                    external_cache_hit_length=512,
                    external_cache_store_start=start,
                    prefix_len=admitted,
                    host_loaded_length=loaded,
                    m31_draft_restore_tokens=512 if loaded else 0,
                )
            )
        self.assertEqual(
            observer.totals["admit"],
            dict(
                calls=3,
                frozen=1536,
                admitted=768,
                loaded=384,
                lost=768,
                lost_anchor=384,
                lost_anchor_tail=256,
                anchor_losses=1,
                lost_device=384,
                checkpoint=1,
                reloaded=0,
                reloads=0,
            ),
        )

    def test_admission_counts_store_loads_that_replace_an_evicted_prefix(self):
        # (start, loaded, admitted) of a request frozen at 512.
        for start, loaded, admitted, reloaded in (
            (None, 512, 512, 512),
            (None, 128, 512, 128),
            (256, 512, 512, 256),
            (256, 256, 512, 0),
            (None, 0, 512, 0),
        ):
            with self.subTest(start=start, loaded=loaded):
                observer = pp.StoreObserver(0, 64)
                observer.admission(
                    SimpleNamespace(
                        external_cache_hit_length=512,
                        external_cache_store_start=start,
                        prefix_len=admitted,
                        host_loaded_length=loaded,
                        m31_draft_restore_tokens=0,
                    )
                )
                total = observer.totals["admit"]
                self.assertEqual(total["reloaded"], reloaded)
                self.assertEqual(total["reloads"], int(reloaded > 0))
                self.assertEqual(total["lost"], 0)


class TestDraftOverlap(unittest.TestCase):
    def setUp(self):
        self.req = SimpleNamespace(
            extra_key="tenant-A", origin_input_ids=list(range(8300)), extend_end=8300,
            m31_draft_restore_tokens=8192, m31_draft_initialized_from=None,
            kv=SimpleNamespace(req_pool_idx=3),
        )
        snap = self.snap = state.DraftSnapshots.__new__(state.DraftSnapshots)
        snap.storage = SimpleNamespace(store=Mock(), _tag_keys=lambda keys: keys)
        snap.reader = ThreadPoolExecutor(1)
        self.addCleanup(snap.reader.shutdown)
        snap.width = 2
        snap.lanes = [Mock()]
        snap.waits = pp.PipelineWaits(3)
        snap.pending_read = None
        snap._copy = Mock()
        snap.read_done = None
        snap.torch = Mock()
        self.get = snap.storage.store.batch_get_into
        self.get.return_value = [8192]

    def test_private_read_waits_for_consumer_and_only_publishes_at_restore(self):
        snap = self.snap
        waiting = threading.Event()
        release = threading.Event()

        def fence():
            waiting.set()
            if not release.wait(5):
                raise TimeoutError("Previous ring copy was not released")

        snap.read_done = SimpleNamespace(synchronize=fence)
        try:
            snap.prefetch([self.req, self.req], [8064, 8192])
            self.assertTrue(waiting.wait(5))
            snap.prefetch([self.req], [8192])
            self.get.assert_not_called()
        finally:
            release.set()
        self.assertTrue(snap.pending_read[2].result(timeout=5))
        snap._copy.assert_not_called()
        self.assertIsNone(self.req.m31_draft_initialized_from)
        self.assertTrue(snap.restore(self.req, 8192))
        self.get.assert_called_once()
        snap._copy.assert_called_once_with(snap.lanes[-1], 3, 8192, restore=True)
        self.assertEqual(self.req.m31_draft_initialized_from, 4096)
        self.assertIsNone(snap.pending_read)
        self.assertEqual(snap.waits.totals["draft_prefetched"][0], 1)

    def test_revalidates_key_before_publication(self):
        self.snap.prefetch([self.req], [8192])
        self.snap.pending_read[2].result(timeout=5)
        self.req.extra_key = "tenant-B"
        self.assertTrue(self.snap.restore(self.req, 8192))
        old, new = self.get.call_args_list
        self.assertNotEqual(old.args[0], new.args[0])
        self.assertEqual(self.snap.waits.totals["draft_sync"][0], 1)
        self.snap._copy.assert_called_once()

    def test_short_read_and_abandoned_read_never_publish(self):
        self.get.return_value = [8191]
        self.snap.prefetch([self.req], [8192])
        self.assertFalse(self.snap.restore(self.req, 8192))
        self.snap.prefetch([self.req], [8192])
        self.snap.discard_read()
        self.assertIsNone(self.snap.pending_read)
        self.snap._copy.assert_not_called()

    def test_earlier_checkpoint_exact_read_and_expired_lease(self):
        self.req.m31_draft_restore_tokens = 7680
        self.snap.prefetch([self.req], [7680])
        self.assertTrue(self.snap.restore(self.req, 7680))
        self.assertEqual(self.get.call_args.args[0], state.state_keys(self.req, [7680]))
        self.snap._copy.assert_called_once_with(
            self.snap.lanes[-1], 3, 7680, restore=True
        )
        self.assertEqual(self.req.m31_draft_initialized_from, 7680 - state.WINDOW)
        self.snap._copy.reset_mock()
        self.req.m31_draft_initialized_from = None
        self.get.return_value = [-1]
        with self.assertLogs(state.logger, "WARNING"):
            self.snap.prefetch([self.req], [7680])
            self.assertFalse(self.snap.restore(self.req, 7680))
        self.snap._copy.assert_not_called()

    def test_earlier_checkpoint_rejects_unverified_mid_window(self):
        self.req.m31_draft_restore_tokens = 7680
        self.assertFalse(self.snap.restore(self.req, 7552))
        self.req.m31_draft_initialized_from = None
        self.assertTrue(self.snap.restore(self.req, state.rebuild_at(8300)))
        self.snap._copy.assert_not_called()
        self.get.assert_not_called()

    def test_only_exact_approved_prefix_starts_a_read(self):
        self.snap.prefetch([self.req], [8064])
        self.assertIsNone(self.snap.pending_read)
        self.get.assert_not_called()

    def test_observation_separates_busy_skips_and_failed_reads(self):
        self.req.multimodal_inputs = self.req.positional_embed_overrides = None
        self.snap.jobs = [SimpleNamespace(done=lambda: False)] * 4
        self.snap.observer = pp.StoreObserver(3, 32)
        self.snap.save(self.req)
        self.snap.prefetch([self.req], [8192])
        self.assertTrue(self.snap.restore(self.req, 8192))
        self.snap.save(self.req)
        self.get.return_value = [8191]
        self.assertFalse(self.snap.restore(self.req, 8192))
        totals = self.snap.observer.totals
        self.assertEqual(totals["save"], dict(calls=2, incomplete=1, busy=1))
        self.assertEqual(totals["restore"], dict(calls=2, hit=1, miss=1, prefetched=1))
        self.assertEqual(self.get.call_count, 2)
        self.snap._copy.assert_called_once()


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

    def stores(self, observer=None):
        stores = pp.PipelineStores(
            self.storage,
            self.pools,
            self.maps,
            make_client=self.client,
            observer=observer,
        )
        self.addCleanup(stores.close)
        return stores

    def test_sampled_target_timing_and_early_holes_without_new_probes(self):
        observer = pp.StoreObserver.configure(
            {"m31_pp_sample_every": 2}, 0, self.pools, "layer_wise"
        )
        stores = self.stores(observer)
        self.missing.update({"tag/b_s1_k", "tag/b_s2_indexer", "tag/d_s0_k"})
        stores._probes = [Mock(wraps=f) for f in stores._probes]
        with (
            patch.object(
                pp.time, "perf_counter_ns", side_effect=[1000, 4000, 5000, 11000]
            ),
            self.assertLogs(pp.logger, "INFO") as logs,
        ):
            for _ in range(3):
                batches = [["secret", "b", "c"], ["d"], ["e", "f"], []]
                self.assertEqual(stores.lookup(batches), [[1], [], [1, 2], []])
        self.assertEqual(len(logs.output), 2)
        self.assertNotIn("secret", str(logs.output))
        self.assertEqual([f.call_count for f in stores._probes], [3] * 4)
        self.assertEqual(
            observer.totals["target"],
            dict(
                calls=3,
                samples=2,
                sample_us=9,
                max_us=6,
                requests=9,
                pages=18,
                hit_pages=9,
                full=3,
                partial=3,
                zero=3,
                gap0=3,
                gap1=3,
                gap2=3,
                gap3=0,
            ),
        )

    def test_draft_misses_exclude_failed_probes_and_preserve_exception(self):
        observer = pp.StoreObserver(0, 128)
        stores = self.stores(observer)
        replies = [[1, 0], [0, 0], [], [-1, 0]]
        probe = stores._probes[-1] = Mock(side_effect=[*replies, RuntimeError("RPC")])
        for reply in replies:
            self.assertIs(stores.probe_draft(["a", "b"]), reply)
        with self.assertRaisesRegex(RuntimeError, "RPC"):
            stores.probe_draft(["a", "b"])
        self.assertEqual(probe.call_count, 5)
        totals = observer.totals["draft"]
        self.assertEqual((totals["hit"], totals["miss"], totals["error"]), (1, 1, 3))
        self.assertEqual(totals["samples"], 1)

    def test_unobserved_lookups_leave_clock_alone(self):
        stores = self.stores()
        with patch.object(pp.time, "perf_counter_ns", side_effect=AssertionError):
            self.assertEqual(stores.lookup([["a"]]), [[1]])
            self.assertEqual(stores.probe_draft(["a_s3_draft"]), [1])

    def test_failed_target_lookup_is_not_a_cache_miss(self):
        observer = pp.StoreObserver(0, 32)
        self.storage._batch_exist = lambda _keys: []
        with self.assertLogs(pp.logger, "ERROR"):
            self.assertEqual(self.stores(observer).lookup([["a", "b"]]), [[]])
        totals = observer.totals["target"]
        self.assertEqual((totals["errors"], totals["error_pages"]), (1, 2))
        self.assertNotIn("zero", totals)

    def test_ring_only_draft_on_pp3(self):
        del self.maps[-1]["draft"]
        stores = pp.PipelineStores(
            self.storage, self.pools, self.maps, make_client=self.client, draft_ring=True
        )
        self.addCleanup(stores.close)
        self.assertEqual(stores.lookup([["a", "b"]]), [[1, 2]])

    def test_checkpoint_shrink(self):
        snapshot = state.DraftSnapshots.__new__(state.DraftSnapshots)
        req = SimpleNamespace(
            origin_input_ids=list(range(8300)), extend_end=8300,
            m31_draft_restore_tokens=8192, m31_draft_initialized_from=None,
            multimodal_inputs=None, positional_embed_overrides=None,
        )
        self.assertFalse(snapshot.restore(req, 8064))
        # Must short-circuit before accessing a writer or copying stale rows.
        snapshot.save(req)
        req.m31_draft_initialized_from = None
        req.extend_end = 7000
        self.assertTrue(snapshot.restore(req, 0))
        req.extend_end = 8300
        self.assertTrue(snapshot.restore(req, 7000))

    def test_tail_wrap_and_partial_page(self):
        for length in [128, 4095, 4096, 4224, 4352, 8500, 99999, 1048575]:
            end = length // 128 * 128
            expected = list(range(max(0, end - 4096), end))
            actual = [row for base, count in state.slices(end) for row in range(base, base + count)]
            self.assertEqual(actual, [i % 4224 for i in expected])
            self.assertFalse(set(actual) & {i % 4224 for i in range(end, length)})

    def test_causal_state_and_rebuild(self):
        req = SimpleNamespace(
            origin_input_ids=list(range(9501)), extra_key="tenant-a",
            positional_embed_overrides=None, multimodal_inputs=None,
        )
        key, = state.state_keys(req, [9216])
        req.origin_input_ids[9450] = 17
        self.assertEqual(state.choose_boundary(req, lambda keys: [int(k == key) for k in keys]), 9216)
        self.assertEqual(state.choose_boundary(req, lambda keys: []), 5248)
        req.extra_key = "tenant-b"
        self.assertNotIn(key, state.state_keys(req, [9216]))
        req.extra_key = "tenant-a"
        req.origin_input_ids[9215] = 17
        self.assertNotIn(key, state.state_keys(req, [9216]))

    def test_earlier_images_require_a_full_clean_probe(self):
        req = SimpleNamespace(
            origin_input_ids=range(9501),
            extra_key="tenant-a",
            positional_embed_overrides=None,
            multimodal_inputs=None,
        )
        for tail in ([], [1, 1], [1, -1, 1] + [0] * 30):
            with self.subTest(count=len(tail)):
                cap = state.choose_boundary(req, lambda _: tail, select_earlier=True)
                self.assertEqual(cap, state.choose_boundary(req, lambda _: tail))
                self.assertFalse(hasattr(req, "_m31_earlier_images"))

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
