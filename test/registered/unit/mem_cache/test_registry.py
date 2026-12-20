"""Unit tests for the radix-cache registry, routing, and selection chain."""

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import index_slots

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.registry import (
    _RADIX_CACHE_REGISTRY,
    TreeCacheBuildContext,
    create_tree_cache,
    default_radix_cache_factory,
    get_radix_cache_factory,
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
        register_radix_cache_backend("dupe", MagicMock())
        with self.assertRaises(ValueError):
            register_radix_cache_backend("dupe", MagicMock())


class TestPlatformHiCacheRadixCache(CustomTestCase):
    """`default_radix_cache_factory` asks the platform for its own HiCache
    prefix cache; None keeps the built-in UnifiedRadixCache."""

    def _platform(self, factory):
        from sglang.srt.platforms.interface import SRTPlatform

        platform = SRTPlatform()
        platform.get_hicache_radix_cache_factory = MagicMock(return_value=factory)
        return patch("sglang.srt.platforms.current_platform", platform)

    def test_the_platform_factory_builds_the_cache(self):
        ctx = _make_ctx(self, enable_hierarchical_cache=True)
        factory = MagicMock()
        with self._platform(factory) as platform:
            result = default_radix_cache_factory(ctx)
        platform.get_hicache_radix_cache_factory.assert_called_once_with(ctx)
        factory.assert_called_once_with(ctx)
        self.assertIs(result, factory.return_value)

    def test_none_keeps_the_unified_radix_cache(self):
        ctx = _make_ctx(self, enable_hierarchical_cache=True)
        fake_radix = MagicMock()
        with (
            self._platform(None),
            patch.dict(
                "sys.modules",
                {"sglang.srt.mem_cache.unified_radix_cache": fake_radix},
            ),
        ):
            result = default_radix_cache_factory(ctx)
        self.assertIs(result, fake_radix.UnifiedRadixCache.return_value)
        result.init_hicache.assert_called_once_with(ctx.server_args, ctx.params)

    def test_not_asked_without_hierarchical_cache(self):
        ctx = _make_ctx(self)
        with (
            self._platform(MagicMock()) as platform,
            patch.dict(
                "sys.modules",
                {"sglang.srt.mem_cache.unified_radix_cache": MagicMock()},
            ),
        ):
            default_radix_cache_factory(ctx)
        platform.get_hicache_radix_cache_factory.assert_not_called()

    def test_pure_swa_is_chosen_first(self):
        ctx = _make_ctx(
            self,
            enable_hierarchical_cache=True,
            is_hybrid_swa=True,
            full_tokens_per_layer=0,
        )
        with (
            self._platform(MagicMock()) as platform,
            patch(
                "sglang.srt.mem_cache.pure_swa_radix_cache.PureSWARadixCache"
            ) as pure_swa,
        ):
            result = default_radix_cache_factory(ctx)
        platform.get_hicache_radix_cache_factory.assert_not_called()
        self.assertIs(result, pure_swa.return_value)

    def test_flexkv_is_chosen_first(self):
        ctx = _make_ctx(self, enable_hierarchical_cache=True)
        enter_override(
            self, get_context().override_server_args(enable_flexkv=True)
        )
        fake_flexkv = MagicMock()
        with (
            self._platform(MagicMock()) as platform,
            patch.dict(
                "sys.modules",
                {"sglang.srt.mem_cache.storage.flexkv": fake_flexkv},
            ),
        ):
            result = default_radix_cache_factory(ctx)
        platform.get_hicache_radix_cache_factory.assert_not_called()
        fake_flexkv._flexkv_factory.assert_called_once_with(ctx)
        self.assertIs(result, fake_flexkv._flexkv_factory.return_value)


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
