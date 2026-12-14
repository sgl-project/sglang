# SPDX-License-Identifier: Apache-2.0
import unittest
from array import array
from dataclasses import replace
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_mooncake_tenant_config as mooncake
import torch
from sglang.srt.managers.kv_control.contracts import PAGE_HASH_SCHEME
from sglang.srt.managers.kv_control.service import KVControlService, ServiceConfig
from sglang.srt.managers.kv_hints import KvHintAction, KvHintsEnvelope
from sglang.srt.managers.scheduler_components import request_receiver
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_direct_linker as direct
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_cache import unified_cache_linker as ucl
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.fixtures import match_prefix
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of
from test_unified_cache_linker import _FakeLinker

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOKENS = (1, 2, 3, 4)
GPU = {"tier": "gpu"}
LEASE = {"mode": "acquire", "claim_id": "pin", "revision": 1, "ttl_seconds": 4}
PIN = {"location": GPU, **LEASE}
PREFETCH = {"source": {"tier": "storage_ssd"}, "destination": {"tier": "storage_dram"}}


class TestKVControlCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        settings = {"_mamba_cache_chunk_size": 64, "mamba_max_states_per_path": -1}
        self.enterContext(get_context().override_server_args(**settings))
        req = ReqToTokenPool(8, 128, "cpu", False)
        pool = MHATokenToKVPool(64, 2, torch.float16, 1, 8, 1, "cpu", False)
        self.alloc = PagedTokenToKVPoolAllocator(64, 2, pool.dtype, "cpu", pool, False)
        self.alloc.state = req.state
        cfg = ServiceConfig(namespace="ns")
        options = {"enable_session_radix_cache": True, "tree_core_backend": "python"}
        options["tree_slots"] = tree_slots_of((ComponentType.FULL,))
        self.params = CacheInitParams(False, req, self.alloc, 2, **options)
        enabled = replace(self.params, kv_control_config=cfg.cache_config())
        self.cache = UnifiedRadixCache(enabled)
        self.clock = Mock(return_value=100)
        self.service = KVControlService(self.cache, cfg, clock=self.clock)
        self.control = self.service.control
        self.ids = count()

    def link(self):
        store = _FakeLinker()
        self.cache.init_cache_linker(store)
        self.cache.write_through_threshold = 100
        self.addCleanup(self.cache.linker.close)
        store.supports_storage_memory_prefetch = lambda: True
        store.prefetch_to_storage_memory = Mock(return_value=[1])
        return store

    def insert(self, tokens=TOKENS):
        slots = self.alloc.alloc(len(tokens))
        key = RadixKey(array("q", tokens))
        result = self.cache.insert(InsertParams(key=key, value=slots))
        self.alloc.free(slots[: result.prefix_len])
        return self.cache.tree_core.node_by_id(result.last_device_node)

    def submit(self, kind, tokens=TOKENS, *, caller="router", message=None, **changes):
        payload = {"pin": PIN, "prefetch": PREFETCH}[kind] | changes
        ids = list(tokens)
        payload.setdefault(
            "target", {"kind": "tokens", "namespace": "ns", "token_ids": ids}
        )
        fields = {"action_id": "a", "action_version": "1.0", "payload": payload}
        actions = [KvHintAction(action_type=f"sglang.{kind}", **fields)]
        mid = message or str(next(self.ids))
        env = KvHintsEnvelope(protocol_version="0.1", message_id=mid, actions=actions)
        return self.control.submit(env, self.control.context(caller)).results[0]

    def test_page_control_across_split_and_eviction(self):
        store = self.link()
        leaf = self.insert()
        first, last = leaf.hash_value
        caps = self.service.capabilities()["public_protocol"]
        assert caps["page_hash_scheme"] == PAGE_HASH_SCHEME
        compat = {k: v for k, v in caps["prefix"].items() if k != "token_material"}
        compat.update(hash_scheme=PAGE_HASH_SCHEME, cache_salt=None)
        target = {
            "kind": "prefix",
            "compatibility": compat,
            "page_hashes": [first],
            "start_token": 0,
            "end_token": 2,
        }
        assert self.submit("pin", target=target).status == "completed"
        assert self.control.executor.protected_tokens == 2
        assert (
            self.submit(
                "pin", target=target | {"page_hashes": [last]}, claim_id="wrong"
            ).status
            == "missing"
        )
        assert self.cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted == 2
        assert last not in self.cache.tree_core.control_state.pages
        target.update(page_hashes=[first, last], end_token=4)
        ref = self.submit("prefetch", target=target, allow_partial=True).ref
        self.control.executor._jobs[ref.operation_id].future.result(timeout=5)
        self.service.progress()
        assert store.prefetch_to_storage_memory.call_args.args[0][0].keys == [last]
        assert (
            self.control.registry.get(ref)
            .public_result.hinted_scope[0]
            .coverage.start_token
            == 2
        )
        self.cache.reset()
        assert not self.cache.tree_core.control_state.pages

    def test_pin_protects_window_and_prefetch_detects_window_eviction(self):
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        cfg = ServiceConfig(namespace="ns")
        req = self.params.req_to_token_pool
        opts = {
            "size": 64,
            "size_swa": 16,
            "page_size": 1,
            "dtype": torch.float16,
            "device": "cpu",
        }
        pool = SWAKVPool(
            **opts,
            head_num=1,
            head_dim=8,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
        )
        self.alloc = SWATokenToKVPoolAllocator(**opts, kvcache=pool, need_sort=False)
        self.alloc.state = req.state
        kv_storage_of(req, self.alloc).bind_window_retention(2, {"swa": 0})
        slots = tree_slots_of((ComponentType.FULL, ComponentType.SWA), window=2)
        self.cache = UnifiedRadixCache(
            replace(
                self.params,
                page_size=1,
                sliding_window_size=2,
                tree_slots=slots,
                token_to_kv_pool_allocator=self.alloc,
                kv_control_config=cfg.cache_config(),
            )
        )
        self.service = KVControlService(self.cache, cfg, clock=self.clock)
        self.control = self.service.control
        store = self.link()
        leaf = self.insert(range(8))
        hashes = leaf.get_prefix_hash_values(leaf)[:4]
        tokens = range(4)
        pin = self.submit("pin", tokens)
        assert pin.status == "completed"
        full, swa = pin.update.target_outcomes
        assert full.coverage.start_token == 0 and full.coverage.end_token == 4
        assert swa.coverage_kind == "window" and swa.window_size == 2
        assert swa.coverage.start_token == 2 and swa.coverage.end_token == 4
        assert self.submit("pin", tokens, caller="peer").status == "completed"
        window = next(iter(self.alloc.window_pool_names()))
        evict = EvictParams(window_num_tokens={window: 8})
        self.cache.evict(evict)
        assert match_prefix(self.cache, tokens).device_prefix_len == 4
        assert self.control.executor.control_state.pinned[ComponentType.SWA] == 2
        self.clock.return_value += 5
        self.service.progress()
        self.cache.evict(evict)
        assert match_prefix(self.cache, tokens).device_prefix_len == 0
        assert self.submit("pin", tokens, claim_id="stale").status == "missing"
        compat = dict(self.service.capabilities()["public_protocol"]["prefix"])
        compat.pop("token_material")
        compat.update(hash_scheme=PAGE_HASH_SCHEME, cache_salt=None)
        target = {
            "kind": "prefix",
            "compatibility": compat,
            "start_token": 0,
            "end_token": 4,
            "page_hashes": hashes,
        }
        for params in ({"target": target}, {}):
            assert self.submit("prefetch", tokens, **params).status == "running"
        self.cache.linker._storage_hint_worker.shutdown()
        self.service.progress()
        store.prefetch_to_storage_memory.assert_called_once()

    def test_reset_and_lease_deadline(self):
        assert UnifiedRadixCache(self.params).tree_core.control_state is None
        self.insert()
        epoch = self.control.registry.engine_epoch
        assert self.submit("pin", ttl_seconds=0.25).status == "completed"
        sleeper = Mock()
        with patch("sglang.srt.managers.kv_control.service.time.monotonic", self.clock):
            self.service.sleep_on_idle(sleeper)
        sleeper.maybe_sleep.assert_called_once_with(timeout_ms=250)
        self.cache.reset()
        self.service.reset_after_cache_flush()
        assert self.service.control.registry.engine_epoch != epoch
        assert self.service.control.executor.protected_tokens == 0

    def test_waiting_pin_handoff(self):
        from sglang.srt.managers.kv_control.service import CacheLimits

        cfg = ServiceConfig(
            namespace="ns", cache_limits=CacheLimits(pin_handoff_timeout_s=10)
        )
        queue = []
        self.cache.reset()
        self.service = KVControlService(
            self.cache, cfg, clock=self.clock, waiting_queue=queue
        )
        self.control = self.service.control
        self.insert()

        def waiter(ids, salt=None):
            return SimpleNamespace(
                origin_input_ids=array("q", ids),
                cache_salt=salt,
                _user_cache_salt=salt,
                extra_key=None,
                media_prefix_identity=RadixKey(array("q")).media_identity,
                return_logprob=False,
            )

        queue.extend(
            [
                waiter([1, 2, 3, 4, 9], "other"),
                waiter([1, 2, 5, 4, 9]),
                waiter([1, 2, 3, 4, 9]),
            ]
        )
        for i in range(2):
            assert self.submit("pin", claim_id=str(i)).status == "completed"
            self.clock.return_value += 5
            self.service.progress()
            leases = self.control.executor.protection
            assert leases.get(caller_id="router", claim_id=str(i)).state == "expired"
            assert self.control.executor.protected_tokens == 4
            if i == 0:
                self.clock.return_value += 11
            else:
                queue.pop()
            self.service.progress()
            assert self.control.executor.protected_tokens == 0
        assert leases.handoffs == 2 and leases.handoff_timeouts == 1
        assert self.submit("pin", claim_id="unmatched").status == "completed"
        self.clock.return_value += 5
        self.service.progress()
        assert self.control.executor.protected_tokens == 0

    def test_tp_ingress_clock(self):
        receiver = Mock(input_blocker=None, kv_control=self.service)
        receiver._pull_raw_reqs.return_value = []
        receiver._apply_mm_receiver.side_effect = list
        broadcast = receiver._broadcast_reqs_across_ranks
        receive = request_receiver.SchedulerRequestReceiver._recv_and_broadcast
        broadcast.side_effect = lambda reqs, _: list(reqs)
        ranks = Mock(pp_rank=0)
        self.enterContext(patch.object(request_receiver, "get_parallel", lambda: ranks))
        with patch.object(request_receiver.time, "monotonic", self.clock):
            for rank in (0, 1):
                ranks.tp_rank, self.service.tp_time = rank, None
                assert receive(receiver, [object()]) == []
                assert self.service.tp_time == 100
                wire = broadcast.call_args.args[0]
                broadcast.side_effect = lambda reqs, _, wire=wire: list(wire)
        self.clock.assert_called_once()

    def test_overlapping_pins_survive_split_and_session_close(self):
        leaf = self.insert(range(20))
        prefix = range(8)
        for caller in ("router", "peer"):
            assert self.submit("pin", prefix, caller=caller).status == "completed"
        assert self.control.executor.protected_tokens == 8
        self.insert((0, 1, 30, 31))
        self.cache.open_radix_session("pin")
        self.cache.release_radix_session("pin")
        assert leaf.parent.component(ComponentType.FULL).pin_ref == 2
        assert self.cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted == 14
        assert match_prefix(self.cache, prefix).device_prefix_len == 8
        self.clock.return_value += 4
        self.service.progress()
        assert self.cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted == 8

    def test_pin_cap_renew_release_and_replay(self):
        tokens = range(16)
        self.insert(tokens)
        self.insert(TOKENS)
        pin = self.submit("pin", tokens, message="first")
        assert self.submit("pin", claim_id="over").update.code == "capacity"
        assert self.submit("pin", priority=1).status == "unsupported"
        self.clock.return_value += 2
        renew = {"mode": "renew", "revision": 2}
        assert self.submit("pin", tokens, **renew).status == "completed"
        assert self.service.next_deadline == 106
        assert self.submit("pin", tokens, message="first").ref == pin.ref
        self.submit("pin", tokens, mode="release", revision=3, ttl_seconds=None)
        assert self.control.executor.protected_tokens == 0
        assert self.submit("pin", tokens, **renew).update.code == "stale_revision"

    def test_queue_pressure_defers_pin_but_allows_release(self):
        self.insert()
        assert self.submit("pin").status == "completed"
        executor = self.control.executor
        executor.waiting_queue = [
            SimpleNamespace(origin_input_ids=range(self.alloc.size + 1))
        ]
        deferred = self.submit("pin", claim_id="other")
        assert deferred.status == "deferred"
        assert deferred.update.code == "queue_pressure"
        released = self.submit("pin", mode="release", revision=2, ttl_seconds=None)
        assert released.status == "completed"
        assert executor.protected_tokens == 0

    def test_prefetch_backpressure_votes_and_hint(self):
        store = self.link()
        executor = self.control.executor
        for local, peer in ((1, 65), (65, 1)):
            executor.waiting_queue = [SimpleNamespace(origin_input_ids=range(local))]
            vote = Mock(side_effect=lambda ready, peer=peer: ready and peer <= 64)
            executor.all_shards_ready = vote
            deferred = self.submit("prefetch")
            assert deferred.status == "deferred"
            assert deferred.update.code == "queue_pressure"
            vote.assert_called_once_with(local <= 64)
        store.prefetch_to_storage_memory.assert_not_called()
        executor.all_shards_ready = self.service.all_shards_ready
        executor.waiting_queue = []
        self.insert()
        with (
            patch.object(self.alloc, "alloc", side_effect=AssertionError),
            patch.object(self.cache, "inc_lock_ref", side_effect=AssertionError),
        ):
            refs = [self.submit("prefetch", (*TOKENS, 5, 6)).ref for _ in range(2)]
            self.cache.linker._storage_hint_worker.shutdown()
            self.service.progress()
            for ref in refs:
                receipt = self.control.registry.get(ref).public_result
                assert receipt.hinted_scope and not receipt.ready_scope
        store.prefetch_to_storage_memory.assert_called_once()

    def test_shared_storage_admission(self):
        from concurrent.futures import Future
        from sglang.srt.mem_cache.utils import get_storage_hash_str

        store = self.link()
        linker = self.cache.linker
        owner = self.control.executor
        linker.metrics = Mock()
        store.storage_hint_page_bytes = {PoolName.KV: 32}
        owner.max_hints = 1
        keys = get_storage_hash_str(RadixKey(array("q", TOKENS)), page_size=2)
        linker.hit_markers["r"] = ucl.ExternalCacheHitMarker(keys, 0)
        pending = Future()
        with patch.object(ucl, "ThreadPoolExecutor") as pool:
            pool.return_value.submit.return_value = pending
            owner.waiting_queue = [SimpleNamespace(rid="r")]
            owner.maybe_prefetch_queue_head()
            assert self.submit("prefetch").status == "running"
            assert self.submit("prefetch", [7, 8]).update.code == "capacity"
            pool.return_value.submit.assert_called_once()
            suffix = linker.submit_storage_hint(tuple(keys[1:]))
            assert not suffix.done()
            pending.set_result([1, 2])
            assert suffix.result() == [1]
            assert linker.submit_storage_hint(tuple(keys[1:])).result() == [1]
            pool.return_value.submit.assert_called_once()
            self.service.progress()
            linker._collect_hints()
            byte_counts = linker.metrics.increment_linker_hint_bytes
            byte_counts.assert_called_once_with("queue", "hinted", 64)
            for i, rid in enumerate(("fail", "ok")):
                transfer = PoolTransfer(name=PoolName.KV, keys=keys[i : i + 1])
                linker._match_hints(rid, [(None, transfer)])
                linker.inflight_load_rids.append(rid)
                linker.private_load_indices[rid] = [1, 2]
            linker.rejected_pp_loads.add("fail")
            assert linker.finish_loads() == ["fail"]
            byte_counts.assert_called_with("queue", "loaded", 32)
            assert byte_counts.call_count == 2
            store.storage_hint_owner = False
            assert linker.prefetch_hit_to_storage_memory("r") is None
            assert linker.submit_storage_hint(tuple(keys)).result() is None
            calls = linker.metrics.increment_linker_storage_hints.call_args_list
            assert [c.args for c in calls] == [("submitted", "queue")] + [
                ("shared", "control")
            ] * 3

    def test_lookahead_caps_whole_pages(self):
        store = self.link()
        linker = self.cache.linker
        owner = self.cache.create_kv_control_executor(
            engine_id=self.control.registry.engine_id,
            engine_epoch=self.control.registry.engine_epoch,
        )
        for rid, ratio, pages in (("a", None, None), ("b", 0.08, 2), ("c", 0.01, 1)):
            keys = [rid + str(i) for i in range(3)]
            linker.hit_markers[rid] = ucl.ExternalCacheHitMarker(keys, 0)
            hint = linker.prefetch_hit_to_storage_memory
            assert all(hint(rid, max_pages=n) is None for n in (0, -1))
            if ratio is not None:
                owner.max_prefetch_lookahead_ratio = ratio
            owner.waiting_queue = [SimpleNamespace(rid=rid)]
            with patch.object(
                linker, "prefetch_hit_to_storage_memory", wraps=hint
            ) as submit:
                owner.maybe_prefetch_queue_head()
            submit.assert_called_once_with(rid, max_pages=pages, limit=owner.max_hints)
        linker._storage_hint_worker.shutdown()
        calls = store.prefetch_to_storage_memory.call_args_list
        tails = sorted(c.args[0][0].keys for c in calls)
        assert tails == [["a0", "a1", "a2"], ["b0", "b1"], ["c0"]]

    def test_mooncake_hint_options(self):
        config = mooncake._make_storage_config()
        config.extra_config["enable_ssd_prefetch"] = True
        client = mooncake.FakeMooncakeDistributedStore
        self.enterContext(patch.object(client, "instances", []))
        modules = mooncake._fake_mooncake_modules(client)
        try:
            from mooncake.store import ExistOptions
        except ImportError:
            ExistOptions = type("ExistOptions", (), {})
        modules["mooncake.store"].ExistOptions = ExistOptions
        with patch.dict("sys.modules", modules):
            store = MooncakeStore(config)
        store._get_hybrid_page_component_keys = lambda keys, transfer: (
            [f"{k}_{transfer.name}" for k in keys],
            1,
        )
        store.mem_pool_host = SimpleNamespace(kv_buffer=None)
        store.use_probe_key = True
        store.store.batch_probe_key = Mock(return_value=[1, 1, 0, 1, 1, 1])
        store.store.batch_is_exist = Mock(return_value=[1, 1, 1])
        linker = object.__new__(direct.MooncakeDirectLinker)
        linker.storage = store
        linker.pool_group = SimpleNamespace(resolve_transfers=list)
        transfers = [
            PoolTransfer(name=PoolName.KV, keys=["a", "b", "c"]),
            PoolTransfer(
                name=PoolName.SWA, keys=["c"], hit_policy=PoolHitPolicy.TRAILING_PAGES
            ),
        ]
        assert linker.prefetch_to_storage_memory(transfers) == [2]
        assert store.store.batch_is_exist.call_args.args[0] == store._tag_keys(
            ["a_kv", "b_kv", "b_swa"]
        )
        options = store.store.batch_is_exist.call_args.kwargs["options"]
        assert isinstance(options, ExistOptions) and options.prefetch_to_memory
        store.store.batch_is_exist.return_value = [1, 1, 0]
        assert linker.prefetch_to_storage_memory(transfers) == []

        store.use_probe_key = False
        store.store.batch_is_exist = Mock(side_effect=[[1, 1, 0, 1, 1, 1], [1, 1, 1]])
        assert linker.prefetch_to_storage_memory(transfers) == [2]
        probe, promote = store.store.batch_is_exist.call_args_list
        assert not probe.kwargs and promote.kwargs["options"].prefetch_to_memory
        assert promote.args[0] == store._tag_keys(["a_kv", "b_kv", "b_swa"])


if __name__ == "__main__":
    unittest.main()
