"""Unit tests for the tree-core backend registry."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_cache import tree_core_registry
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import EvictLayer, TreeComponent
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    _TREE_CORE_REGISTRY,
    resolve_tree_core_backend,
    select_tree_core_backend,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.rust_extensions.torch_build import _MAX_SUPPORTED_TORCH
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import FAMILY_OF, tree_slots_of

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _cache_init_params(**kwargs) -> CacheInitParams:
    return CacheInitParams(
        disable=False,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        page_size=2,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
        **kwargs,
    )


class _StubFullComponent(TreeComponent):
    component_type = ComponentType.FULL

    def create_match_validator(self, match_device_only: bool = False):
        return lambda node: True

    def redistribute_on_node_split(self, new_parent, child):
        return None

    def evict_component(
        self,
        node,
        device_frees,
        host_frees,
        cache_actions,
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        return 0, 0

    def acquire_component_lock(self, node, result):
        return result

    def release_component_lock(self, node, params):
        return None

    def _evict_device_start(self, request_cnt) -> None:
        pass

    def _evict_device_next_node(self, tracker, device_frees, host_frees, cache_actions):
        return None

    def _evict_device_end(self) -> None:
        pass

    def _dec_session_coverage(self, session_id, leaf) -> None:
        pass

    def _advance_session_coverage(self, session_id, leaf, old_ancestor) -> None:
        pass

    def _recede_session_coverage(self, session_id, leaf, fallback) -> None:
        pass


class _StubMambaComponent(_StubFullComponent):
    component_type = ComponentType.MAMBA


class UnifiedRadixCacheTreeCoreSelectionTest(CustomTestCase):
    def setUp(self):
        self._registry_snapshot = dict(_TREE_CORE_REGISTRY)

    def tearDown(self):
        _TREE_CORE_REGISTRY.clear()
        _TREE_CORE_REGISTRY.update(self._registry_snapshot)

    def _cache_params(
        self,
        tree_components=(ComponentType.FULL,),
        component_registry_override={FAMILY_OF[ComponentType.FULL]: _StubFullComponent},
        **kwargs,
    ) -> CacheInitParams:
        return CacheInitParams(
            disable=True,
            req_to_token_pool=ReqToTokenPool(
                size=2,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
            ),
            token_to_kv_pool_allocator=None,
            page_size=1,
            tree_slots=tree_slots_of(tree_components, checkpoint_interval=64),
            component_registry_override=component_registry_override,
            **kwargs,
        )

    def test_init_downgrades_is_eagle_when_mamba_is_enabled(self):
        params = self._cache_params(
            is_eagle=True,
            tree_components=(ComponentType.FULL, ComponentType.MAMBA),
            component_registry_override={
                FAMILY_OF[ComponentType.FULL]: _StubFullComponent,
                FAMILY_OF[ComponentType.MAMBA]: _StubMambaComponent,
            },
        )
        cache = UnifiedRadixCache(params)
        self.assertFalse(cache.tree_core.is_eagle)

    def test_init_keeps_is_eagle_without_mamba(self):
        params = self._cache_params(is_eagle=True)
        cache = UnifiedRadixCache(params)
        self.assertTrue(cache.tree_core.is_eagle)


class TreeCoreDefaultCompatibilityTest(CustomTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        (self.workspace / "Cargo.toml").touch()
        patchers = (
            mock.patch.dict(os.environ, {"SGLANG_RUST_BUILD_MODE": "auto"}),
            mock.patch.dict(tree_core_registry.sys.modules),
            mock.patch.object(tree_core_registry.sys, "platform", "linux"),
            mock.patch.object(tree_core_registry.torch, "__version__", "2.14.1"),
            mock.patch.object(
                tree_core_registry.importlib.util, "find_spec", return_value=None
            ),
            mock.patch.object(tree_core_registry, "_RUST_TREE_CORE_MANIFEST"),
            mock.patch.object(
                tree_core_registry,
                "query_rust_toolchain",
                return_value={"cargo": "cargo 1.92.0", "rustc": "rustc 1.92.0"},
            ),
        )
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.clear()
        tree_core_registry.sys.modules.pop(
            tree_core_registry._RUST_TREE_CORE_MODULE, None
        )
        tree_core_registry._RUST_TREE_CORE_MANIFEST.is_file.return_value = True
        tree_core_registry._RUST_TREE_CORE_MANIFEST.parent.parent = self.workspace

    def test_source_install_defaults_to_rust_on_cpu_and_cuda(self):
        for device in ("cpu", "cuda:1"):
            with self.subTest(device=device):
                params = _cache_init_params()
                params.token_to_kv_pool_allocator = SimpleNamespace(device=device)
                self.assertEqual(select_tree_core_backend(params), "rust")

    def test_toolchain_probe_failure_uses_python_for_all_source_build_modes(self):
        for mode in ("auto", "never", "force"):
            # RuntimeError: a failed query; PermissionError: an unwritable cache.
            for error in (RuntimeError("cargo failed"), PermissionError("lock")):
                with (
                    self.subTest(mode=mode, error=type(error).__name__),
                    envs.SGLANG_RUST_BUILD_MODE.override(mode),
                ):
                    tree_core_registry.query_rust_toolchain.side_effect = error
                    self.assertEqual(
                        select_tree_core_backend(_cache_init_params()), "python"
                    )
                    self.assertEqual(
                        resolve_tree_core_backend("rust", _cache_init_params()),
                        "python",
                    )

    def test_platform_distribution_without_tree_core_uses_python(self):
        tree_core_registry._RUST_TREE_CORE_MANIFEST.is_file.return_value = False
        self.assertEqual(select_tree_core_backend(_cache_init_params()), "python")

    def test_session_and_custom_components_use_python(self):
        for overrides in (
            {"enable_session_radix_cache": True},
            {
                "component_registry_override": {
                    FAMILY_OF[ComponentType.FULL]: _StubFullComponent
                }
            },
        ):
            with self.subTest(overrides=overrides):
                self.assertEqual(
                    select_tree_core_backend(_cache_init_params(**overrides)), "python"
                )
        params = _cache_init_params()
        params.tree_slots = tree_slots_of((ComponentType.FULL, ComponentType.C128))
        self.assertEqual(select_tree_core_backend(params), "python")

    def test_python_only_features_use_python_with_a_warning(self):
        for field, flag in (
            ("hicache_serialize_load_back", "--hicache-serialize-load-back"),
            ("allow_subagent_keepalive", "--allow-subagent-keepalive"),
        ):
            with self.subTest(flag=flag):
                with self.assertLogs(tree_core_registry.logger, "WARNING") as logs:
                    backend = select_tree_core_backend(
                        _cache_init_params(**{field: True})
                    )
                self.assertEqual(backend, "python")
                self.assertIn(flag, "\n".join(logs.output))

    def test_unsupported_platform_and_torch_use_python(self):
        for platform in ("darwin", "win32"):
            with (
                self.subTest(platform=platform),
                mock.patch.object(tree_core_registry.sys, "platform", platform),
            ):
                self.assertEqual(
                    select_tree_core_backend(_cache_init_params()), "python"
                )
        too_new = f"{_MAX_SUPPORTED_TORCH[0]}.{_MAX_SUPPORTED_TORCH[1] + 1}.0"
        for version in ("2.10.0", too_new, "unknown"):
            with (
                self.subTest(version=version),
                mock.patch.object(tree_core_registry.torch, "__version__", version),
            ):
                self.assertEqual(
                    select_tree_core_backend(_cache_init_params()), "python"
                )

    def test_unsupported_device_uses_python(self):
        params = _cache_init_params()
        params.token_to_kv_pool_allocator = SimpleNamespace(device="xpu:0")
        self.assertEqual(select_tree_core_backend(params), "python")

    def test_explicit_rust_uses_the_same_compatibility_fallback(self):
        params = _cache_init_params(enable_session_radix_cache=True)
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            self.assertEqual(select_tree_core_backend(params), "python")
        self.assertEqual(resolve_tree_core_backend("rust", params), "python")


if __name__ == "__main__":
    unittest.main()
