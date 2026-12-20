"""Configuration and real Python-module loading for external linkers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import argparse
import hmac
import importlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import zmq

from sglang.srt.arg_groups.hicache_hook import handle_hicache
from sglang.srt.mem_cache.unified_cache.linker_config import UnifiedCacheLinkerConfig
from sglang.srt.mem_cache.unified_cache.linker_factory import (
    create_unified_cache_linker,
    get_startup_linker_config,
)
from sglang.srt.runtime_context import get_context, get_memory
from sglang.srt.server_args import ServerArgs

_CONFIG = {
    "linker": "ExternalLinker",
    "linker_module_path": "test_external_linker_plugin",
    "linker_extra_config": {"nested": {"directory": "/tmp/kv"}},
}

_PLUGIN = """
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker

class ExternalLinker(UnifiedCacheLinker):
    def __init__(self, server_args, params, *, components, extra_config, forward_stream):
        self.args = (server_args, params, components, extra_config)
        self.layer_done_counter = object()
        self.forward_stream = forward_stream
        self.pools = {}

    def noop(self, *args):
        pass

    lookup = load = start_layer_wise_loading = cancel_queued_load = noop
    finish_layer_wise_loading = offload = noop
    num_completed_offloads = pop_completed_offload = reset = close = noop

class AsyncPrefetchLinker(ExternalLinker):
    load_mode = "prefetch"
    prefetch_async_lookup = True


class HintLinker(ExternalLinker):
    calls = 0

    def hint_capabilities(self):
        from sglang.srt.mem_cache.unified_cache.linker_hints import HintCapabilities
        return HintCapabilities(
            backend="test", tenant="tenant", layout_id="layout", page_size=16,
            windows={"kv": 0}, actions=["prefetch"], tiers={},
        )

    def handle_hint(self, hint):
        from sglang.srt.mem_cache.unified_cache.linker_hints import HintResult
        self.calls += 1
        return HintResult("submitted", submitted=hint.max_objects)

    def close(self):
        UnifiedCacheLinker.close(self)


class AbstractLinker(UnifiedCacheLinker):
    pass

not_a_class = 42
"""


def _create_startup_linker(*args, **kwargs):
    return create_unified_cache_linker(
        *args,
        backend=get_memory().unified_cache_external_linker_backend,
        config=get_startup_linker_config(),
        **kwargs,
    )


class TestExternalLinkerConfig(unittest.TestCase):
    def test_cli_json_and_programmatic_config(self):
        config = {
            **_CONFIG,
            "load_mode": "prefetch",
            "prefetch_policy": "wait_complete",
            "prefetch_async_lookup": True,
        }
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        parsed = parser.parse_args(
            [
                "--model-path",
                "dummy",
                "--enable-unified-cache-external-linker",
                "--unified-cache-external-linker-backend",
                "dynamic",
                "--unified-cache-external-linker-config",
                json.dumps(config),
            ]
        )
        self.assertEqual(parsed.unified_cache_external_linker_config, config)
        self.assertEqual(parsed.unified_cache_external_linker_backend, "dynamic")
        args = ServerArgs(
            model_path="dummy",
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="dynamic",
            unified_cache_external_linker_config=config,
        )
        # Validation must not import the plugin in the frontend.
        with patch(
            "importlib.import_module", side_effect=AssertionError("plugin import")
        ):
            handle_hicache(args)

    def test_invalid_config(self):
        for value in (
            None,
            [],
            "{}",
            {},
            {**_CONFIG, "linker": " "},
            {**_CONFIG, "linker_module_path": 1},
            {**_CONFIG, "linker_extra_config": []},
            {**_CONFIG, "linker_extra_config": None},
            {**_CONFIG, "typo": True},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                UnifiedCacheLinkerConfig.from_dict(value)

    def test_invalid_config_in_server_args(self):
        for backend in ("dynamic", "mooncake", "mori"):
            for enabled in (False, True):
                for config in ([], "{}", 1):
                    with (
                        self.subTest(backend=backend, enabled=enabled, config=config),
                        self.assertRaisesRegex(ValueError, "must be a JSON object"),
                    ):
                        handle_hicache(
                            ServerArgs(
                                model_path="dummy",
                                enable_unified_cache_external_linker=enabled,
                                unified_cache_external_linker_backend=backend,
                                unified_cache_external_linker_config=config,
                            )
                        )
        for config in (None, {}, {"linker": "MissingModule"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                handle_hicache(
                    ServerArgs(
                        model_path="dummy",
                        enable_unified_cache_external_linker=True,
                        unified_cache_external_linker_backend="dynamic",
                        unified_cache_external_linker_config=config,
                    )
                )
        for key in ("load_mode", "prefetch_policy", "prefetch_async_lookup"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                handle_hicache(
                    ServerArgs(
                        model_path="dummy",
                        unified_cache_external_linker_config={key: "invalid"},
                    )
                )

    def test_conflicting_server_args(self):
        for overrides in (
            {"enable_hierarchical_cache": True},
            {"hicache_storage_backend": "file"},
            {"enable_linker_mla_dedup": True},
            {"disable_radix_cache": True},
            {"radix_cache_backend": "custom"},
            {"pp_size": 2},
        ):
            fields = dict(
                model_path="dummy",
                enable_unified_cache_external_linker=True,
                unified_cache_external_linker_backend="dynamic",
                unified_cache_external_linker_config=_CONFIG,
            )
            fields.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                handle_hicache(ServerArgs(**fields))


class TestExternalLinkerFactory(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        Path(directory.name, "test_external_linker_plugin.py").write_text(_PLUGIN)
        self.path_patch = patch.object(sys, "path", [directory.name, *sys.path])
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)
        self.addCleanup(sys.modules.pop, "test_external_linker_plugin", None)
        importlib.invalidate_caches()

    def _create(self, *, forward_stream=None, **config):
        with get_context().override_server_args(
            enable_unified_cache_external_linker=True,
            unified_cache_external_linker_backend="dynamic",
            unified_cache_external_linker_config={**_CONFIG, **config},
        ):
            return _create_startup_linker(
                "args", "params", components={"full"}, forward_stream=forward_stream
            )

    def test_passes_forward_stream_to_plugin(self):
        """Legacy layer-wise plugins remain usable without a prefetch override."""
        stream = object()
        linker = self._create(forward_stream=stream)
        self.assertIs(linker.forward_stream, stream)
        self.assertEqual(linker.load_mode, "layer_wise")
        self.assertIsNone(linker.prefetch([]))

    def test_loads_unregistered_module_and_copies_extra_config(self):
        linker = self._create(
            load_mode="prefetch",
            prefetch_policy="wait_complete",
            prefetch_async_lookup=True,
        )
        self.assertEqual(linker.load_mode, "prefetch")
        self.assertEqual(linker.prefetch_policy, "wait_complete")
        self.assertTrue(linker.prefetch_async_lookup)
        self.assertEqual(linker.args[:3], ("args", "params", {"full"}))
        self.assertEqual(linker.args[3], _CONFIG["linker_extra_config"])
        linker.args[3]["nested"]["directory"] = "changed"
        self.assertEqual(
            _CONFIG["linker_extra_config"]["nested"]["directory"], "/tmp/kv"
        )

    def test_omitted_load_options_preserve_linker_defaults(self):
        """When load_mode / prefetch_async_lookup are omitted from config JSON,
        factory construction must preserve the linker subclass's own defaults."""
        linker = self._create(linker="AsyncPrefetchLinker")
        self.assertEqual(linker.load_mode, "prefetch")
        self.assertTrue(linker.prefetch_async_lookup)

        overridden = self._create(
            linker="AsyncPrefetchLinker",
            load_mode="layer_wise",
            prefetch_async_lookup=False,
        )
        self.assertEqual(overridden.load_mode, "layer_wise")
        self.assertFalse(overridden.prefetch_async_lookup)

    def test_dynamic_linker_receives_signed_hints_once(self):
        with zmq.Context.instance().socket(zmq.ROUTER) as router:
            router.rcvtimeo = 5000
            port = router.bind_to_random_port("tcp://127.0.0.1")
            config = {
                "endpoint": f"tcp://127.0.0.1:{port}",
                "secret": "test",
                "workers": ["worker"],
                "pool": "pool",
                "namespace": "model",
                "max_objects": 1,
            }
            path = self.directory / "hints.json"
            path.write_text(json.dumps(config))
            linker = self._create(
                linker="HintLinker", linker_extra_config={"session_hints": str(path)}
            )
            try:
                peer, _, payload = router.recv_multipart()
                registration = json.loads(payload)
                self.assertEqual(registration["backend"], "test")
                hint = {
                    "id": "1",
                    "domain": registration["domain"],
                    "action": "prefetch",
                    "session_id": "s",
                    "pages": ["a" * 64],
                    "max_objects": 2,
                    "deadline_ms": time.time_ns() // 1_000_000 + 5000,
                }
                payload = json.dumps(hint).encode()
                signature = hmac.digest(b"test", peer + payload, "sha256")
                for _ in range(2):
                    router.send_multipart([peer, signature, payload])
                    for _heartbeat in range(5):
                        reply = json.loads(router.recv_multipart()[2])
                        if reply["kind"] == "reply":
                            break
                    self.assertEqual(reply["update"]["submitted"], 1)
                self.assertEqual(linker.calls, 1)
            finally:
                linker.close()

    def test_invalid_class(self):
        for name in ("Missing", "not_a_class", "AbstractLinker"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "UnifiedCacheLinker"),
            ):
                self._create(linker=name)

    def test_missing_module(self):
        with self.assertRaises(ModuleNotFoundError):
            self._create(linker_module_path="no_such_external_linker_module")

    def test_plugin_dependency_error_is_preserved(self):
        with patch(
            "importlib.import_module",
            side_effect=ImportError("missing plugin dependency"),
        ):
            with self.assertRaisesRegex(ImportError, "missing plugin dependency"):
                self._create()

    def test_dynamic_requires_config_in_worker(self):
        with (
            get_context().override_server_args(
                unified_cache_external_linker_backend="dynamic",
                unified_cache_external_linker_config=None,
            ),
            self.assertRaisesRegex(ValueError, "must be a JSON object"),
        ):
            _create_startup_linker("args", "params", components={"full"})


class TestBuiltinLinkerConfig(unittest.TestCase):
    def test_unsupported_prefetch_fails_before_storage_initialization(self):
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            UMBPDirectLinker,
        )

        with self.assertRaisesRegex(ValueError, "does not implement prefetch"):
            UMBPDirectLinker(
                Mock(),
                Mock(),
                components={"full"},
                extra_config={"load_mode": "prefetch"},
            )


if __name__ == "__main__":
    unittest.main()
