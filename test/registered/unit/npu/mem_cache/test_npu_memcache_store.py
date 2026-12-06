"""Unit tests for sglang.srt.mem_cache.storage.npu_memcache.npu_memcache_store."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.mem_cache.storage.npu_memcache import npu_memcache_store as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")


def _storage_config(**overrides) -> Any:
    """A namespace-shaped storage config; only fields the code reads are set."""
    values = dict(
        extra_config=None,
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        should_split_heads=False,
        tp_lcm_size=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestNpuMemcacheConfig(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _write_config(self, payload):
        path = os.path.join(self._tmp.name, "memcache.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return path

    def test_empty_sources(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_HICACHE_MEMCACHE_CONFIG_PATH", None)
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {})
        self.assertEqual(config.ctrl, {})

    def test_file_and_ctrl_keys_are_split(self):
        path = self._write_config(
            {"device_id": 3, "max_size": 10, "metrics_url": "http://metrics"}
        )
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": path}):
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {"max_size": 10})
        self.assertEqual(config.ctrl, {"device_id": 3, "metrics_url": "http://metrics"})

    def test_extra_config_overrides_file(self):
        path = self._write_config({"max_size": 1, "device_id": 3})
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": path}):
            config = mod.NpuMemcacheConfig.from_sources(
                _storage_config(extra_config={"max_size": 2})
            )
        self.assertEqual(config.local_fields, {"max_size": 2})
        self.assertEqual(config.ctrl, {"device_id": 3})

    def test_bad_path_is_ignored(self):
        missing = os.path.join(self._tmp.name, "missing.json")
        with patch.dict(os.environ, {"SGLANG_HICACHE_MEMCACHE_CONFIG_PATH": missing}):
            config = mod.NpuMemcacheConfig.from_sources(None)
        self.assertEqual(config.local_fields, {})
        self.assertEqual(config.ctrl, {})

    def test_apply_to_local_config_sets_known_and_reports_unknown(self):
        local = SimpleNamespace(max_size=0)
        config = mod.NpuMemcacheConfig(
            local_fields={"max_size": 7, "unknown_key": 1}, ctrl={}
        )
        unknown = config.apply_to_local_config(local)
        self.assertEqual(local.max_size, 7)
        self.assertEqual(unknown, ["unknown_key"])


class TestDeviceId(CustomTestCase):
    def test_default_uses_npu_current_device(self):
        fake = SimpleNamespace(
            is_available=MagicMock(return_value=True),
            current_device=MagicMock(return_value=5),
        )
        with patch.object(torch, "npu", fake, create=True):
            self.assertEqual(mod._default_memcache_device_id(None), 5)

    def test_default_falls_back_to_tp_rank(self):
        fake = SimpleNamespace(
            is_available=MagicMock(side_effect=RuntimeError("no device")),
            current_device=MagicMock(),
        )
        with patch.object(torch, "npu", fake, create=True):
            self.assertEqual(
                mod._default_memcache_device_id(_storage_config(tp_rank=3)), 3
            )

    def test_default_without_storage_config_is_zero(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(mod._default_memcache_device_id(None), 0)

    def test_resolve_uses_default_when_absent(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(
                mod._resolve_memcache_device_id({}, _storage_config(tp_rank=2)), 2
            )

    def test_resolve_dict_by_int_and_str_key(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": {1: 4}}, _storage_config(tp_rank=1)
            ),
            4,
        )
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": {"1": 6}}, _storage_config(tp_rank=1)
            ),
            6,
        )

    def test_resolve_json_string(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": '{"2": 8}'}, _storage_config(tp_rank=2)
            ),
            8,
        )

    def test_resolve_dict_missing_rank_falls_back(self):
        with patch.object(torch, "npu", None, create=True):
            self.assertEqual(
                mod._resolve_memcache_device_id(
                    {"device_id": {0: 4}}, _storage_config(tp_rank=3)
                ),
                3,
            )

    def test_resolve_scalar(self):
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": 7}, _storage_config(tp_rank=0, tp_size=1)
            ),
            7,
        )
        # A shared device id on multi-card deployments is only warned about.
        self.assertEqual(
            mod._resolve_memcache_device_id(
                {"device_id": 7}, _storage_config(tp_rank=0, tp_size=2)
            ),
            7,
        )


class TestStoreInitError(CustomTestCase):
    def test_missing_memcache_hybrid_raises_actionable_error(self):
        with patch.dict(sys.modules, {"memcache_hybrid": None}):
            with self.assertRaisesRegex(ImportError, "memcache_hybrid"):
                mod.NpuMemcacheStore(storage_config=None)


class TestRuntimeFields(CustomTestCase):
    def _store(self, config=None):
        store = object.__new__(mod.NpuMemcacheStore)
        store.storage_config = config
        return store

    def test_defaults_without_storage_config(self):
        store = self._store(None)
        store._init_runtime_fields(None)
        self.assertFalse(store.is_mla_backend)
        self.assertEqual(
            (store.local_rank, store.pp_size, store.attn_cp_size), (0, 1, 1)
        )
        self.assertFalse(store.enable_pp)
        self.assertFalse(store.enable_cp)
        self.assertEqual(store.mha_suffix, "0")
        self.assertEqual(store.mla_suffix, "")
        self.assertEqual(store.split_factor, 0)
        self.assertEqual(store.registered_pools, {})

    def test_pp_and_cp_suffixes(self):
        config = _storage_config(
            tp_rank=3, pp_rank=1, pp_size=2, attn_cp_rank=0, attn_cp_size=2
        )
        store = self._store(config)
        store._init_runtime_fields(config)
        self.assertTrue(store.enable_pp)
        self.assertTrue(store.enable_cp)
        self.assertEqual(store.mha_suffix, "3_1_0")
        self.assertEqual(store.mla_suffix, "1_0")

    def test_split_heads_produces_rank_suffixes(self):
        config = _storage_config(
            tp_rank=1,
            tp_size=2,
            tp_lcm_size=4,
            should_split_heads=True,
            enable_storage_metrics=True,
        )
        store = self._store(config)
        store._init_runtime_fields(config)
        self.assertEqual(store.split_factor, 2)
        self.assertEqual(store.mha_suffix, ["2", "3"])
        self.assertTrue(store.enable_storage_metrics)


class TestRegisterBuffer(CustomTestCase):
    def _store(self, store):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance.store = store
        return instance

    def test_uninitialized_store_raises(self):
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            self._store(None).register_buffer(torch.zeros(4))

    def test_success_forwards_pointer_and_size(self):
        backend = MagicMock()
        backend.register_buffer.return_value = 0
        tensor = torch.zeros(4, dtype=torch.float32)
        self._store(backend).register_buffer(tensor)
        backend.register_buffer.assert_called_once_with(tensor.data_ptr(), 16)

    def test_error_code_raises(self):
        backend = MagicMock()
        backend.register_buffer.return_value = 3
        with self.assertRaisesRegex(RuntimeError, "error code: 3"):
            self._store(backend).register_buffer(torch.zeros(1))


class TestCheckServer(CustomTestCase):
    def _store(self, url):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance._memcache_metrics_url = url
        return instance

    def test_missing_url_is_skipped(self):
        with patch.object(mod.requests, "get") as get:
            self._store(None).check_server()
        get.assert_not_called()

    def test_ready_endpoint_returns(self):
        response = SimpleNamespace(status_code=200)
        with patch.object(mod.requests, "get", return_value=response) as get:
            self._store("http://metrics").check_server()
        get.assert_called_once_with("http://metrics", timeout=3)

    def test_timeout_raises(self):
        with patch.object(mod, "SETUP_TIMEOUT", 0):
            with self.assertRaisesRegex(TimeoutError, "Timed out"):
                self._store("http://metrics").check_server()

    def test_request_errors_are_retried_until_timeout(self):
        with (
            patch.object(mod, "SETUP_TIMEOUT", 1),
            patch.object(mod.time, "perf_counter", side_effect=[0.0, 0.2, 0.5, 1.5]),
            patch.object(mod.time, "sleep") as sleep,
            patch.object(mod.requests, "get", side_effect=RuntimeError("down")) as get,
        ):
            with self.assertRaisesRegex(TimeoutError, "Timed out"):
                self._store("http://metrics").check_server()
        get.assert_called_once_with("http://metrics", timeout=3)
        sleep.assert_called_once_with(3)


class TestWarmup(CustomTestCase):
    def _store(self, put_return, exist_return=1, get_return=None):
        instance = object.__new__(mod.NpuMemcacheStore)
        instance.store = MagicMock()
        instance.store.put.return_value = put_return
        instance.store.is_exist.return_value = exist_return
        instance.store.get.return_value = (
            bytearray(4 * 1024) if get_return is None else get_return
        )
        return instance

    def test_warmup_puts_probe_value(self):
        store = self._store(0)
        store.warmup()
        key, value = store.store.put.call_args.args
        self.assertTrue(key.startswith("sglang_npu_memcache_store_warmup_key"))
        self.assertIsInstance(value, bytearray)
        self.assertEqual(len(value), 4 * 1024)
        store.store.is_exist.assert_called_once_with(key)
        store.store.get.assert_called_once_with(key)

    def test_warmup_failure_raises(self):
        with self.assertRaisesRegex(RuntimeError, "warmup put failed"):
            self._store(1).warmup()

    def test_warmup_is_exist_failure_raises(self):
        with self.assertRaisesRegex(RuntimeError, "warmup is_exist failed"):
            self._store(0, exist_return=0).warmup()

    def test_warmup_payload_mismatch_raises(self):
        with self.assertRaisesRegex(RuntimeError, "payload mismatch"):
            self._store(0, get_return=bytearray(1)).warmup()


if __name__ == "__main__":
    unittest.main()
