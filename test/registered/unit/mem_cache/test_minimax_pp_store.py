"""Four-pool target lookup and draft checkpoints of a PP4 MiniMax M3.1 prefill."""

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.managers.scheduler as sched
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.storage.mooncake_store import minimax_draft_state as state
from sglang.srt.mem_cache.storage.mooncake_store import minimax_pp_store as pp
from sglang.srt.speculative.dflash_draft_ring import DFlashDraftKVRing
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestDraftOverlap(unittest.TestCase):
    def setUp(self):
        self.req = SimpleNamespace(
            extra_key="tenant-A",
            origin_input_ids=list(range(8300)),
            extend_end=8300,
            draft_restore_tokens=8192,
            draft_initialized_from=None,
            kv=SimpleNamespace(req_pool_idx=3),
        )
        snap = self.snap = state.DraftSnapshots.__new__(state.DraftSnapshots)
        snap.storage = SimpleNamespace(store=Mock(), _tag_keys=lambda keys: keys)
        snap.reader = ThreadPoolExecutor(1)
        self.addCleanup(snap.reader.shutdown)
        snap.width = 2
        snap.lanes = [Mock()]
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
        self.assertIsNone(self.req.draft_initialized_from)
        self.assertTrue(snap.restore(self.req, 8192))
        self.get.assert_called_once()
        snap._copy.assert_called_once_with(snap.lanes[-1], 3, 8192, 0, restore=True)
        self.assertEqual(self.req.draft_initialized_from, 4096)
        self.assertIsNone(snap.pending_read)

    def test_revalidates_key_before_publication(self):
        self.snap.prefetch([self.req], [8192])
        self.snap.pending_read[2].result(timeout=5)
        self.req.extra_key = "tenant-B"
        self.assertTrue(self.snap.restore(self.req, 8192))
        old, new = self.get.call_args_list
        self.assertNotEqual(old.args[0], new.args[0])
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
        self.req.draft_restore_tokens = 7680
        self.snap.prefetch([self.req], [7680])
        self.assertTrue(self.snap.restore(self.req, 7680))
        self.assertEqual(self.get.call_args.args[0], state.state_keys(self.req, [7680]))
        self.snap._copy.assert_called_once_with(
            self.snap.lanes[-1], 3, 7680, 0, restore=True
        )
        self.assertEqual(self.req.draft_initialized_from, 7680 - state.WINDOW)
        self.snap._copy.reset_mock()
        self.req.draft_initialized_from = None
        self.get.return_value = [-1]
        with self.assertLogs(state.logger, "WARNING"):
            self.snap.prefetch([self.req], [7680])
            self.assertFalse(self.snap.restore(self.req, 7680))
        self.snap._copy.assert_not_called()

    def test_earlier_checkpoint_rejects_unverified_mid_window(self):
        self.req.draft_restore_tokens = 7680
        self.assertFalse(self.snap.restore(self.req, 7552))
        self.req.draft_initialized_from = None
        self.assertTrue(self.snap.restore(self.req, state.rebuild_at(8300)))
        self.snap._copy.assert_not_called()
        self.get.assert_not_called()

    def test_only_exact_approved_prefix_starts_a_read(self):
        self.snap.prefetch([self.req], [8064])
        self.assertIsNone(self.snap.pending_read)
        self.get.assert_not_called()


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
            self.storage,
            self.pools,
            self.maps,
            make_client=self.client,
        )
        self.addCleanup(stores.close)
        return stores

    def test_ring_only_draft_on_pp3(self):
        del self.maps[-1]["draft"]
        stores = pp.PipelineStores(
            self.storage,
            self.pools,
            self.maps,
            make_client=self.client,
            draft_ring=True,
        )
        self.addCleanup(stores.close)
        self.assertEqual(stores.lookup([["a", "b"]]), [[1, 2]])

    def test_checkpoint_shrink(self):
        snapshot = state.DraftSnapshots.__new__(state.DraftSnapshots)
        req = SimpleNamespace(
            origin_input_ids=list(range(8300)),
            extend_end=8300,
            draft_restore_tokens=8192,
            draft_initialized_from=None,
            multimodal_inputs=None,
            positional_embed_overrides=None,
        )
        self.assertFalse(snapshot.restore(req, 8064))
        # Must short-circuit before accessing a writer or copying stale rows.
        snapshot.save(req)
        req.draft_initialized_from = None
        req.extend_end = 7000
        self.assertTrue(snapshot.restore(req, 0))
        req.extend_end = 8300
        self.assertTrue(snapshot.restore(req, 7000))

    def test_tail_wrap_and_partial_page(self):
        rows = 34 * 128
        for floor in (0, 640, 40_000):
            for past in (128, 4095, 4096, 4224, 4352, 8500, 99999, 1008575):
                length = floor + past
                end = length // 128 * 128
                expected = range(max(floor, end - 4096), end)
                actual = [
                    row
                    for base, count in state.slices(end, floor, rows)
                    for row in range(base, base + count)
                ]
                self.assertEqual(actual, [(i - floor) % rows for i in expected])
                tail = {(i - floor) % rows for i in range(end, length)}
                self.assertFalse(set(actual) & tail)

    def test_a_checkpoint_moves_between_rings_with_different_floors(self):
        def snapshot():
            ring = DFlashDraftKVRing(
                rows_per_req=34 * 128,
                dcp_size=1,
                req_to_token_rows=3,
                device="cpu",
                window_left=4095,
                dcp_rank=0,
                pool=SimpleNamespace(maybe_get_custom_mem_pool=lambda: None),
                page_size=128,
            )
            snap = state.DraftSnapshots.__new__(state.DraftSnapshots)
            snap.ring = ring
            size = 128 + 3 * ring.rows_per_req
            snap.buffers = [torch.zeros((size, 3), dtype=torch.uint8) for _ in "kv"]
            return snap

        for floor, end in ((0, 4096), (4096, 8192), (5248, 20_480)):
            with self.subTest(floor=floor, end=end):
                saver, loader = snapshot(), snapshot()
                saver.ring.min_pos[1] = floor
                positions = torch.arange(max(floor, end - 4096), end)
                values = torch.randint(1, 255, (2, positions.numel(), 3)).byte()
                rows = saver.ring.locs(torch.full_like(positions, 1), positions)
                for buf, value in zip(saver.buffers, values, strict=True):
                    buf[rows] = value
                lane = torch.zeros(2 * 4096 * 3, dtype=torch.uint8)
                size = saver._copy(lane, 1, end, floor, restore=False)
                self.assertEqual(size, 2 * positions.numel() * 3)
                loader._copy(lane, 2, end, 0, restore=True)
                rows = loader.ring.locs(torch.full_like(positions, 2), positions)
                for buf, value in zip(loader.buffers, values, strict=True):
                    self.assertTrue(torch.equal(buf[rows], value))

    def test_causal_state_and_rebuild(self):
        req = SimpleNamespace(
            origin_input_ids=list(range(9501)),
            extra_key="tenant-a",
            positional_embed_overrides=None,
            multimodal_inputs=None,
        )
        (key,) = state.state_keys(req, [9216])
        req.origin_input_ids[9450] = 17
        self.assertEqual(
            state.choose_boundary(req, lambda keys: [int(k == key) for k in keys]), 9216
        )
        self.assertEqual(state.choose_boundary(req, lambda keys: []), 5248)
        req.extra_key = "tenant-b"
        self.assertNotIn(key, state.state_keys(req, [9216]))
        req.extra_key = "tenant-a"
        req.origin_input_ids[9215] = 17
        self.assertNotIn(key, state.state_keys(req, [9216]))

    def test_routes(self):
        for stage in range(4):
            cfg = dict(pp_store_pools=self.pools)
            pp.configure_stage(cfg, pp_rank=stage, pp_size=4, tp_size=1)
            self.assertEqual(cfg["master_server_address"], f"m{stage}")
            self.assertEqual(cfg["device_name"], f"nic{stage}")
        cfg = dict(mode="legacy")
        self.assertIsNone(pp.configure_stage(cfg, pp_rank=0, pp_size=1, tp_size=4))
        self.assertEqual(cfg, dict(mode="legacy"))

    def test_bad_topology(self):
        with self.assertRaises(ValueError):
            pp.configure_stage(
                dict(pp_store_pools=self.pools), pp_rank=0, pp_size=1, tp_size=4
            )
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


class TestDraftBoundary(unittest.TestCase):
    """At 9,501 tokens PP0 probes images up to 9,472; a rebuild starts at 5,248."""

    def arrive(self, images, target, *, stored=None):
        """Bind one request on PP0 and replay it on the later stages."""

        def request():
            req = SimpleNamespace(
                origin_input_ids=range(9501),
                extra_key=None,
                multimodal_inputs=None,
                positional_embed_overrides=None,
                draft_restore_tokens=0,
                external_cache_store_start=4096,
                external_cache_store_prefix=stored,
                capped=[],
            )

            def match(*args, **kwargs):
                req.capped.append(req.draft_prefix_cap)
                if rank == 0:
                    req.external_cache_hit_length = min(target, req.draft_prefix_cap)

            req.init_next_round_input = match
            return req

        keys = set(state.state_keys(request(), images))
        probe = Mock(side_effect=lambda ks: [int(key in keys) for key in ks])
        scheduler = sched.Scheduler.__new__(sched.Scheduler)
        scheduler.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(
                cache_linker=SimpleNamespace(
                    restores_draft_ring=True,
                    _pp_stores=SimpleNamespace(probe_draft=probe),
                )
            )
        )
        wire, reqs = SimpleNamespace(), []
        for rank in range(4):
            reqs.append(request())
            with patch.object(
                sched, "get_parallel", return_value=SimpleNamespace(pp_rank=rank)
            ):
                scheduler._bind_pp_linker_arrival(reqs[-1], wire, batch_ingress=False)
        probe.assert_called_once()
        head = reqs[0]
        for req in reqs[1:]:
            self.assertEqual(req.capped, head.capped)
            for name in (
                "draft_prefix_cap",
                "draft_restore_tokens",
                "external_cache_hit_length",
                "external_cache_store_prefix",
            ):
                self.assertEqual(getattr(req, name), getattr(head, name), name)
            self.assertEqual(
                Req.pp_linker_owed_verdict_end(req),
                Req.pp_linker_owed_verdict_end(head),
            )
        return head

    def test_checkpoint_applies_only_at_the_exact_target_prefix(self):
        for images, target, hit, restored in (
            ([8192], 8192, 8192, 8192),
            ([6400, 9216], 9216, 9216, 9216),
            ([9216], 8192, 5248, 0),  # The target ends before the image.
            ([9216], 4992, 4992, 0),
            ([], 9472, 5248, 0),
        ):
            with self.subTest(images=images, target=target):
                req = self.arrive(images, target)
                self.assertEqual(req.external_cache_hit_length, hit)
                self.assertEqual(req.draft_restore_tokens, restored)

    def test_partial_store_prefix_leaves_a_draft_window_to_rebuild(self):
        # (checkpoints, target, stored) -> stored length published to every stage.
        for images, target, stored, expected in (
            ([8192], 8192, 8192, 8192),  # Whole: the checkpoint applies.
            ([8192], 8192, 7680, 5248),  # Short of it: rebuild from safe.
            ([8192], 8192, 4992, 4992),
            ([9216], 8192, 6144, 6144),  # Boundary already clipped to safe.
            ([8192], 8192, None, 0),
        ):
            with self.subTest(stored=stored):
                req = self.arrive(images, target, stored=stored)
                self.assertEqual(req.external_cache_store_prefix, expected)

    def test_unreachable_checkpoint_is_dropped_inside_the_rebuild_window(self):
        for prefix, loaded, slot, dropped in (
            (8192, 0, None, False),
            (0, 8192, None, False),
            (6144, 0, None, True),
            (4096, 2048, None, True),
            (5248, 0, None, False),
            (0, 0, None, False),
            (6144, 0, 3, False),  # A running chunk keeps its draft history.
        ):
            with self.subTest(prefix=prefix, loaded=loaded, slot=slot):
                req = SimpleNamespace(
                    origin_input_ids=range(9501),
                    draft_restore_tokens=8192,
                    draft_prefix_cap=8192,
                    prefix_len=prefix,
                    host_hit_length=loaded,
                    kv=SimpleNamespace(req_pool_idx=slot),
                )
                self.assertEqual(state.drop_unreachable(req), dropped)
                self.assertEqual(req.draft_restore_tokens, 0 if dropped else 8192)
                self.assertEqual(req.draft_prefix_cap, 5248 if dropped else 8192)


if __name__ == "__main__":
    unittest.main()
