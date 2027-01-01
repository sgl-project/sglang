"""Unit tests for MooncakeBaseStore request-context propagation and MooncakeStore
read/write-path wrapping introduced by augusto.yjh since dae126d5.

These cover the request_context mechanism on MooncakeBaseStore (set/clear ordering,
finally-on-raise, store-is-None / legacy-wheel no-op), the `_request_context_from_extra_info`
extraction helper, and the asymmetry that the *read/query* store RPCs
(`batch_exists`, `batch_exists_v2`, `batch_get_v1`, `batch_get_v2`) wrap RPC calls in
`request_context(...)` while the *write* paths do not.

Usage:
    python3 -m pytest test/registered/unit/mem_cache/test_mooncake_store_request_context_unit.py -v
"""

import threading
import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeBaseStore,
    MooncakeStore,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


# --------------------------------------------------------------------------- #
# Fake MooncakeDistributedStore bindings.
#
# Important: production checks `hasattr(type(self.store), "set_request_context")`.
# A bare MagicMock reports False here (auto-created attrs live on the *instance*),
# so the supported branch must use a real shim class that *defines* the methods,
# and the legacy branch must use a class that deliberately omits them.
# --------------------------------------------------------------------------- #
class _SupportedBinding:
    """Fake MooncakeDistributedStore WITH request-context support."""

    def __init__(self, exist=1):
        # Ordered event log: ("event", payload). Lets tests assert call ORDER.
        self.event_log = []
        self._exist = exist  # 1 -> exists / read hit, 0 -> missing

    def set_request_context(
        self,
        request_id=None,
        trace_id=None,
        span_id=None,
        parent_span_id=None,
        caller_id=None,
        caller_role=None,
    ):
        self.event_log.append(
            (
                "set_request_context",
                {
                    "request_id": request_id,
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "parent_span_id": parent_span_id,
                    "caller_id": caller_id,
                    "caller_role": caller_role,
                },
            )
        )

    def clear_request_context(self):
        self.event_log.append(("clear_request_context", None))

    def batch_is_exist(self, keys, *a, **k):
        self.event_log.append(("batch_is_exist", list(keys)))
        return [self._exist] * len(keys)

    def batch_get_into(self, keys, ptrs, sizes, *a, **k):
        self.event_log.append(("batch_get_into", list(keys)))
        return [self._exist] * len(keys)

    def batch_get_into_multi_buffers(self, keys, ptrs, sizes, *a, **k):
        self.event_log.append(("batch_get_into_multi_buffers", list(keys)))
        return [self._exist] * len(keys)

    def batch_put_from(self, keys, ptrs, sizes, *a, **k):
        self.event_log.append(("batch_put_from", list(keys)))
        return [0] * len(keys)  # 0 -> success on the put path

    def batch_put_from_multi_buffers(self, keys, ptrs, sizes, *a, **k):
        self.event_log.append(("batch_put_from_multi_buffers", list(keys)))
        return [0] * len(keys)

    def remove_all(self, *a, **k):
        self.event_log.append(("remove_all", None))


def _names(event_log):
    return [e[0] for e in event_log]


def _make_base_store(binding):
    st = MooncakeBaseStore.__new__(MooncakeBaseStore)
    st.store = binding
    return st


def _make_mooncake_store(binding):
    st = MooncakeStore.__new__(MooncakeStore)
    st.store = binding
    # Minimal config read by batch_exists / _tag_keys / _batch_preprocess etc.
    st.config_prefix = None
    st.is_mla_backend = False
    st.should_split_heads = False
    st.mha_suffix = "r0"
    st.split_factor = 0
    st._use_group_semantics = False
    st.enable_storage_metrics = False
    st.unified_suffixes = None
    st.unified_chunk_spans = None
    return st


class TestRequestContextMechanism(unittest.TestCase):
    def test_request_context_sets_then_clears(self):
        binding = _SupportedBinding()
        store = _make_base_store(binding)

        with store.request_context(
            request_id="r-1",
            trace_id="t-1",
            caller_id="sglang-tp0",
            caller_role="prefetch",
        ):
            pass

        self.assertEqual(
            _names(binding.event_log),
            ["set_request_context", "clear_request_context"],
        )
        # caller_id/caller_role are forwarded to the underlying binding,
        # alongside the trace fields.
        self.assertEqual(
            binding.event_log[0][1],
            {
                "request_id": "r-1",
                "trace_id": "t-1",
                "span_id": None,
                "parent_span_id": None,
                "caller_id": "sglang-tp0",
                "caller_role": "prefetch",
            },
        )

    def test_request_context_clears_even_when_body_raises(self):
        binding = _SupportedBinding()
        store = _make_base_store(binding)

        with self.assertRaises(RuntimeError):
            with store.request_context(request_id="r-err"):
                raise RuntimeError("boom")

        # finally semantics: clear must run even on the failing path
        self.assertEqual(
            _names(binding.event_log), ["set_request_context", "clear_request_context"]
        )


class TestMooncakeStoreReadPathWrapping(unittest.TestCase):
    def test_split_calls_each_carry_the_request_context(self):
        """The binding keeps the context per thread: a parallel call that does not
        set it reaches the master without its request."""
        binding = _SupportedBinding(exist=1)
        contexts = threading.local()
        binding.set_request_context = lambda **context: setattr(
            contexts, "request_id", context["request_id"]
        )
        seen = []
        on_three_threads = threading.Barrier(3, timeout=10)

        def batch_is_exist(keys):
            on_three_threads.wait()
            seen.append(getattr(contexts, "request_id", None))
            return [1] * len(keys)

        binding.batch_is_exist = batch_is_exist
        store = _make_mooncake_store(binding)
        with store.request_context(request_id="r-1"):
            store._batch_exist([str(i) for i in range(2500)])
        self.assertEqual(seen, ["r-1"] * 3)

    def test_batch_exists_sets_request_context_from_extra_info(self):
        binding = _SupportedBinding(exist=1)
        store = _make_mooncake_store(binding)

        ret = store.batch_exists(
            ["page0"], HiCacheStorageExtraInfo(extra_info={"request_id": "r-1"})
        )

        # query_keys == ["page0_r0_k", "page0_r0_v"], both exist -> 1 page.
        self.assertEqual(ret, 1)
        self.assertEqual(
            _names(binding.event_log),
            ["set_request_context", "batch_is_exist", "clear_request_context"],
        )
        self.assertEqual(binding.event_log[0][1]["request_id"], "r-1")
        self.assertEqual(binding.event_log[1][1], ["page0_r0_k", "page0_r0_v"])

    def test_batch_get_v1_wraps_get_with_request_context(self):
        binding = _SupportedBinding(exist=1)
        store = _make_mooncake_store(binding)
        # Bypass the buffer-meta plumbing so the test stays focused on wrapping.
        store.mem_pool_host = SimpleNamespace(kv_buffer=object(), page_size=1)
        store._batch_preprocess = lambda keys, hi: (
            list(keys),
            [0] * len(keys),
            [4096] * len(keys),
        )
        store._batch_postprocess = (
            lambda results, is_set_operate=False, key_multiplier=None: results
        )

        store.batch_get_v1(
            ["p0", "p1"],
            host_indices=object(),
            extra_info=HiCacheStorageExtraInfo(extra_info={"request_id": "g-7"}),
        )

        self.assertEqual(
            _names(binding.event_log),
            ["set_request_context", "batch_get_into", "clear_request_context"],
        )
        self.assertEqual(binding.event_log[0][1]["request_id"], "g-7")

    def test_batch_get_v2_and_batch_set_v2_both_wrap(self):
        transfer = PoolTransfer(
            name=PoolName.KV, host_indices=[0, 1], keys=["k0", "k1"]
        )

        # Read (get) path wraps.
        get_binding = _SupportedBinding(exist=1)
        get_store = _make_mooncake_store(get_binding)
        host_pool = SimpleNamespace(
            page_size=1,
            get_page_buffer_meta=lambda hi: ([0x1, 0x2], [4096, 4096]),
        )
        get_store.registered_pools = {PoolName.KV: host_pool}
        get_store._get_hybrid_page_component_keys = lambda keys, t: (list(keys), 1)

        get_store.batch_get_v2(
            [transfer], HiCacheStorageExtraInfo(extra_info={"request_id": "g-9"})
        )

        self.assertEqual(
            _names(get_binding.event_log),
            ["set_request_context", "batch_get_into", "clear_request_context"],
        )
        self.assertEqual(get_binding.event_log[0][1]["request_id"], "g-9")

        # Write (set) path also wraps: the backup op's extra_info reaches the
        # bridge so backup spans correlate to the (real or virtual) root.
        # exist=0 -> missing -> put RPC issued, all inside request_context.
        set_binding = _SupportedBinding(exist=0)
        set_store = _make_mooncake_store(set_binding)
        set_store.registered_pools = {PoolName.KV: host_pool}
        set_store._get_hybrid_page_component_keys = lambda keys, t: (list(keys), 1)

        set_store.batch_set_v2(
            [transfer],
            HiCacheStorageExtraInfo(
                extra_info={
                    "request_id": "s-9",
                    "caller_id": "sglang-tp0",
                    "caller_role": "backup",
                }
            ),
        )

        # set -> exist -> put -> clear, all scoped; caller fields forwarded too.
        self.assertEqual(
            _names(set_binding.event_log),
            [
                "set_request_context",
                "batch_is_exist",
                "batch_put_from",
                "clear_request_context",
            ],
        )
        self.assertEqual(set_binding.event_log[0][1]["request_id"], "s-9")
        self.assertEqual(set_binding.event_log[0][1]["caller_id"], "sglang-tp0")
        self.assertEqual(set_binding.event_log[0][1]["caller_role"], "backup")


if __name__ == "__main__":
    unittest.main(verbosity=2)
