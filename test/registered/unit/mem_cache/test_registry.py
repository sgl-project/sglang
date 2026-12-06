"""Unit tests for the radix-cache registry, routing, and selection chain."""

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import index_slots

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.registry import (
    _RADIX_CACHE_REGISTRY,
    TreeCacheBuildContext,
    create_tree_cache,
    default_radix_cache_factory,
    get_radix_cache_factory,
    prepare_radix_cache_worker,
    register_radix_cache_backend,
    registered_radix_cache_backends,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.test_utils import CustomTestCase, enter_override


def _publish(testcase, **fields):
    """Install a published config for one case and restore on its cleanup."""
    from sglang.srt.runtime_context import get_context, get_server_args

    override = get_context().override_server_args(**fields)
    override.install()
    testcase.addCleanup(override.restore)
    return get_server_args()


def _slots(ctx):
    return [(slot.component, slot.family) for slot in ctx.params.tree_slots]


def _make_ctx(
    testcase,
    *,
    backend=None,
    enable_streaming=False,
    enable_lmcache=False,
    is_hybrid_swa=False,
    is_hybrid_ssm=False,
    is_dsa=False,
    enable_hierarchical_cache=False,
    disable_radix_cache=False,
    full_tokens_per_layer=None,
    enable_kv_cache_sharding=False,
):
    # The factory reads the published bags for the cache-backend leaves, so the
    # fixture publishes them; the instance stays for the whole-object contract
    # `TreeCacheBuildContext` carries.
    server_args = _publish(
        testcase,
        radix_cache_backend=backend,
        enable_streaming_session=enable_streaming,
        enable_lmcache=enable_lmcache,
        enable_flexkv=False,
        enable_unified_cache_external_linker=False,
        enable_kv_cache_sharding=enable_kv_cache_sharding,
    )
    params = MagicMock()
    # Static pools: the tree's slots follow the pool shape.
    params.token_to_kv_pool_allocator.storage = None
    params.sliding_window_size = 128
    return TreeCacheBuildContext(
        server_args=server_args,
        params=params,
        is_hybrid_swa=is_hybrid_swa,
        is_hybrid_ssm=is_hybrid_ssm,
        is_dsa=is_dsa,
        enable_hierarchical_cache=enable_hierarchical_cache,
        disable_radix_cache=disable_radix_cache,
        tp_worker=MagicMock(),
        model_config=MagicMock(),
        tp_size=1,
        tp_rank=0,
        tp_group=MagicMock(),
        full_tokens_per_layer=full_tokens_per_layer,
    )


class _RegistryIsolationMixin:
    """Restore the global registry around each test so registrations
    from one test don't leak into the next.
    """

    def setUp(self):
        super().setUp()
        self._registry_snapshot = dict(_RADIX_CACHE_REGISTRY)

    def tearDown(self):
        _RADIX_CACHE_REGISTRY.clear()
        _RADIX_CACHE_REGISTRY.update(self._registry_snapshot)
        super().tearDown()


class TestRegisterRadixCacheBackend(_RegistryIsolationMixin, CustomTestCase):
    def test_register_then_lookup(self):
        factory = MagicMock()
        register_radix_cache_backend("oss_unit_test", factory)
        self.assertIs(get_radix_cache_factory("oss_unit_test"), factory)
        self.assertIn("oss_unit_test", registered_radix_cache_backends())

    def test_duplicate_registration_raises(self):
        factory, preparer = MagicMock(), MagicMock()
        register_radix_cache_backend("dupe", factory, prepare_worker=preparer)
        with self.assertRaises(ValueError):
            register_radix_cache_backend(
                "dupe", MagicMock(), prepare_worker=MagicMock()
            )
        self.assertIs(get_radix_cache_factory("dupe"), factory)
        _publish(self, radix_cache_backend="dupe")
        worker = object()
        prepare_radix_cache_worker(worker, capture_decode_cuda_graph=True)
        preparer.assert_called_once_with(worker, True)

    def test_registration_does_not_read_configuration_or_prepare_worker(self):
        factory, preparer = MagicMock(), MagicMock()
        with patch(
            "sglang.srt.mem_cache.registry.get_memory",
            side_effect=AssertionError("runtime configuration is not published"),
        ):
            register_radix_cache_backend(
                "early_plugin", factory, prepare_worker=preparer
            )
        self.assertIs(get_radix_cache_factory("early_plugin"), factory)
        factory.assert_not_called()
        preparer.assert_not_called()

    def test_invalid_preparer_does_not_reserve_backend_name(self):
        with self.assertRaisesRegex(TypeError, "prepare_worker must be callable"):
            register_radix_cache_backend(
                "invalid_preparer", MagicMock(), prepare_worker=object()
            )
        self.assertIsNone(get_radix_cache_factory("invalid_preparer"))
        self.assertNotIn("invalid_preparer", registered_radix_cache_backends())
        factory, preparer = MagicMock(), MagicMock()
        register_radix_cache_backend(
            "invalid_preparer", factory, prepare_worker=preparer
        )
        self.assertIs(get_radix_cache_factory("invalid_preparer"), factory)

    def test_invalid_name_and_factory_are_rejected(self):
        with self.assertRaisesRegex(TypeError, "name must be a string"):
            register_radix_cache_backend(None, MagicMock())
        with self.assertRaisesRegex(ValueError, "name must be non-empty"):
            register_radix_cache_backend(" ", MagicMock())
        with self.assertRaisesRegex(TypeError, "factory must be callable"):
            register_radix_cache_backend("invalid_factory", object())
        self.assertNotIn("invalid_factory", registered_radix_cache_backends())


class TestPrepareRadixCacheWorker(_RegistryIsolationMixin, CustomTestCase):
    def test_uses_published_backend(self):
        selected, other = MagicMock(), MagicMock()
        register_radix_cache_backend("selected", MagicMock(), prepare_worker=selected)
        register_radix_cache_backend("other", MagicMock(), prepare_worker=other)
        _publish(self, radix_cache_backend="selected")
        worker = SimpleNamespace(
            server_args=SimpleNamespace(radix_cache_backend="other")
        )

        prepare_radix_cache_worker(worker, capture_decode_cuda_graph=False)

        selected.assert_called_once_with(worker, False)
        other.assert_not_called()

    def test_default_and_factory_only_backends_need_no_preparation(self):
        factory = MagicMock()
        unselected_preparer = MagicMock()
        register_radix_cache_backend("factory_only", factory)
        register_radix_cache_backend(
            "unselected", MagicMock(), prepare_worker=unselected_preparer
        )
        runner = MagicMock()
        worker = SimpleNamespace(model_runner=runner, model_runner_list=[runner])
        for name in (None, "factory_only"):
            with self.subTest(backend=name):
                _publish(self, radix_cache_backend=name)
                TpModelWorker.init_cuda_graphs(worker)
        self.assertEqual(
            runner.init_cuda_graphs.call_args_list,
            [call(capture_decode_cuda_graph=True)] * 2,
        )
        factory.assert_not_called()
        unselected_preparer.assert_not_called()

    def test_prepares_each_worker_before_its_runners_on_repeated_calls(self):
        events = MagicMock()
        factory = MagicMock()
        register_radix_cache_backend("ordered", factory, prepare_worker=events.prepare)
        _publish(self, radix_cache_backend="ordered")
        workers = {}
        for name in ("first", "second"):
            worker_events = getattr(events, name)
            runners = [worker_events.primary, worker_events.secondary]
            workers[name] = SimpleNamespace(
                model_runner=runners[0], model_runner_list=runners
            )

        for capture in (True, False, True):
            for name, worker in workers.items():
                with self.subTest(worker=name, capture=capture):
                    events.reset_mock()
                    TpModelWorker.init_cuda_graphs(
                        worker, capture_decode_cuda_graph=capture
                    )
                    worker_calls = getattr(call, name)
                    self.assertEqual(
                        events.mock_calls,
                        [
                            call.prepare(worker, capture),
                            worker_calls.primary.init_cuda_graphs(
                                capture_decode_cuda_graph=capture
                            ),
                            worker_calls.secondary.init_cuda_graphs(
                                capture_decode_cuda_graph=capture
                            ),
                        ],
                    )
        factory.assert_not_called()

    def test_ensure_decode_graphs_does_not_prepare_worker(self):
        preparer = MagicMock()
        register_radix_cache_backend("selected", MagicMock(), prepare_worker=preparer)
        _publish(self, radix_cache_backend="selected")
        runner = MagicMock()
        worker = SimpleNamespace(model_runner=runner, model_runner_list=[runner])

        TpModelWorker.ensure_decode_cuda_graphs(worker, [1])

        runner.ensure_decode_cuda_graphs.assert_called_once_with([1])
        preparer.assert_not_called()

    def test_unknown_backend_or_preparer_error_stops_before_all_runners(self):
        error = RuntimeError("prepare failed")
        register_radix_cache_backend(
            "failing",
            MagicMock(),
            prepare_worker=MagicMock(side_effect=error),
        )
        for backend, expected in (("unknown", ValueError), ("failing", RuntimeError)):
            for capture in (True, False):
                with self.subTest(backend=backend, capture=capture):
                    _publish(self, radix_cache_backend=backend)
                    runners = [MagicMock(), MagicMock()]
                    worker = SimpleNamespace(
                        model_runner=runners[0], model_runner_list=runners
                    )

                    with self.assertRaises(expected) as caught:
                        TpModelWorker.init_cuda_graphs(
                            worker, capture_decode_cuda_graph=capture
                        )

                    if backend == "failing":
                        self.assertIs(caught.exception, error)
                    else:
                        self.assertIn(
                            "--radix-cache-backend='unknown'", str(caught.exception)
                        )
                    for runner in runners:
                        runner.init_cuda_graphs.assert_not_called()


class TestCreateTreeCacheRouting(_RegistryIsolationMixin, CustomTestCase):
    def test_streaming_rejected_on_non_unified_cache(self):
        inner = MagicMock()
        register_radix_cache_backend("nonstreaming", MagicMock(return_value=inner))

        with self.assertRaisesRegex(NotImplementedError, "not verified"):
            create_tree_cache(
                _make_ctx(self, backend="nonstreaming", enable_streaming=True)
            )

    def test_mamba_rejected_on_cache_without_mamba(self):
        inner = MagicMock()
        inner.supports_mamba.return_value = False
        register_radix_cache_backend("nomamba", MagicMock(return_value=inner))

        with self.assertRaisesRegex(NotImplementedError, "not verified"):
            create_tree_cache(_make_ctx(self, backend="nomamba", is_hybrid_ssm=True))

    def _build_with_mori_linker(self, linker_pools, sidecar_draft_device_pools=()):
        from sglang.srt.mem_cache.storage.umbp import umbp_direct_linker

        has_state = PoolName.MAMBA in linker_pools
        ctx = _make_ctx(self, is_hybrid_ssm=has_state)
        ctx.params.req_to_token_pool = SimpleNamespace()
        ctx.params.sidecar_draft_device_pools = sidecar_draft_device_pools
        # The factory reads the linker settings from the bags.
        enter_override(
            self,
            get_context().override_server_args(
                enable_unified_cache_external_linker=True,
                unified_cache_external_linker_backend="mori",
            ),
        )
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.pp_size = 1
        cache.token_to_kv_pool_allocator = ctx.params.token_to_kv_pool_allocator
        cache.tree_core = SimpleNamespace(
            enable_external_cache_linker=False, write_through_threshold=256
        )
        cache.tree_components = (ComponentType.FULL,) + (
            (ComponentType.MAMBA,) if has_state else ()
        )
        index_slots(cache, cache.tree_components)
        cache.components = {component: object() for component in cache.tree_components}
        cache._components_tuple = tuple(cache.components.values())
        counter = MagicMock(name="layer_done_counter")
        linker = SimpleNamespace(pools=linker_pools, layer_done_counter=counter)
        linker.draft_layer_counter = lambda: UnifiedCacheLinker.draft_layer_counter(
            linker
        )
        kvcache = ctx.params.token_to_kv_pool_allocator.get_kvcache.return_value
        kvcache.start_layer = 4
        kvcache.layer_transfer_counter = None
        kvcache.register_layer_transfer_counter.side_effect = lambda value: setattr(
            kvcache, "layer_transfer_counter", value
        )
        kvcache.layer_router = KVLayerRouter.from_layer_maps(
            kvcache, [("full", object(), {4: 0})]
        )
        kvcache.layer_router.bind_part(
            sub_pool="state", part=STATE_PART, view=object(), indices={4: 0}
        )

        with (
            patch("sglang.srt.runtime_context.mamba_cache_chunk_size", return_value=64),
            patch(
                "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache",
                return_value=cache,
            ),
            patch.object(
                umbp_direct_linker,
                "UMBPDirectLinker",
                return_value=linker,
            ) as linker_cls,
        ):
            result = default_radix_cache_factory(ctx)

        linker_cls.assert_called_once_with(
            ctx.server_args,
            ctx.params,
            components=set(cache.tree_components),
            extra_config={},
            forward_stream=ctx.tp_worker.model_runner.forward_stream,
        )
        self.assertIsInstance(cache.linker, UnifiedCacheLinkerWrapper)
        self.assertIs(cache.linker.cache_linker, linker)
        self.assertTrue(cache.tree_core.enable_external_cache_linker)
        self.assertIs(kvcache.layer_transfer_counter, counter)
        ctx.tp_worker.register_hicache_layer_transfer_counter.assert_called_once_with(
            counter
        )
        self.assertIs(result, cache)
        return kvcache.layer_router, counter

    def test_unified_radix_cache_with_mori_external_linker(self):
        router, counter = self._build_with_mori_linker({PoolName.KV: object()})
        self.assertIs(router.read(4, STATE_PART), router.layer(4, STATE_PART))
        counter.wait_until.assert_not_called()
        self.assertIs(router.read(4), router.layer(4))
        counter.wait_until.assert_called_once_with(0)

    def test_external_linker_backing_state_makes_state_reads_wait(self):
        router, counter = self._build_with_mori_linker(
            {PoolName.KV: object(), PoolName.MAMBA: object()}
        )
        self.assertIs(router.read(4, STATE_PART), router.layer(4, STATE_PART))
        counter.wait_until.assert_called_once_with(0)

    def test_external_linker_sidecar_draft_waits_on_its_transfer_layers(self):
        draft_pool = MagicMock()
        _, counter = self._build_with_mori_linker(
            {
                PoolName.KV: object(),
                PoolName.DRAFT: SimpleNamespace(layer_mapping={3: (0, 2), 4: (1, 3)}),
            },
            sidecar_draft_device_pools=(draft_pool,),
        )
        (draft_counter,), _ = draft_pool.register_layer_transfer_counter.call_args
        draft_counter.wait_until(1)
        # Draft layer 1 rides transfer layer 4; the target keeps the shared counter.
        counter.wait_until.assert_called_once_with(4)

    def test_lmcache_supports_hybrid_swa_components(self):
        ctx = _make_ctx(self, enable_lmcache=True, is_hybrid_swa=True)
        fake_module = MagicMock()
        fake_components = MagicMock()
        with patch.dict(
            "sys.modules",
            {
                "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache": fake_module,
                "sglang.srt.mem_cache.unified_cache.components": fake_components,
            },
        ):
            default_radix_cache_factory(ctx)

        self.assertEqual(_slots(ctx), [("FULL", "token"), ("SWA", "window")])

    def test_lmcache_supports_hybrid_ssm_components(self):
        ctx = _make_ctx(self, enable_lmcache=True, is_hybrid_ssm=True)
        fake_module = MagicMock()
        fake_components = MagicMock()
        with (
            patch.dict(
                "sys.modules",
                {
                    "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache": fake_module,
                    "sglang.srt.mem_cache.unified_cache.components": fake_components,
                },
            ),
            patch("sglang.srt.runtime_context.mamba_cache_chunk_size", return_value=64),
        ):
            default_radix_cache_factory(ctx)

        self.assertEqual(_slots(ctx), [("FULL", "token"), ("MAMBA", "state")])

    def test_lmcache_supports_dsa_as_full_sidecar(self):
        ctx = _make_ctx(self, enable_lmcache=True, is_dsa=True)
        fake_module = MagicMock()
        fake_components = MagicMock()
        with patch.dict(
            "sys.modules",
            {
                "sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache": fake_module,
                "sglang.srt.mem_cache.unified_cache.components": fake_components,
            },
        ):
            default_radix_cache_factory(ctx)

        self.assertEqual(_slots(ctx), [("FULL", "token")])


if __name__ == "__main__":
    unittest.main()
