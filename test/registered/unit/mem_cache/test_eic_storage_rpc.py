"""Unit tests for EICStorage batch_exists and generic_batch_set RPC handling."""

from __future__ import annotations

import importlib
import sys
import types
from enum import Enum
from unittest import mock

import torch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeStatusCode(Enum):
    SUCCESS = 0
    PARTIAL_FAILED = 1
    TIMEOUT = 2
    NOT_FOUND = 3


class _FakeVector(list):
    def __init__(self):
        super().__init__()

    def append(self, *args):
        super().append(args if len(args) > 1 else args[0])


class _FakeExistOption:
    def __init__(self):
        self.ns = ""


class _FakeSetOption:
    def __init__(self):
        self.ns = ""
        self.ttl_second = -1


def _build_fake_eic():
    mod = types.ModuleType("eic")
    mod.StatusCode = _FakeStatusCode
    mod.StringVector = _FakeVector
    mod.IOBuffers = _FakeVector
    mod.ExistOption = _FakeExistOption
    mod.SetOption = _FakeSetOption
    return mod


def _make_store(eic_mod, connection):
    store = eic_mod.EICStorage.__new__(eic_mod.EICStorage)
    store.eic_prefix = "m_mla"
    store.eic_namespace = ""
    store.mha_zero_copy = False
    store.use_zero_copy = False
    store.enable_kv_set_direct = False
    store.connection = connection
    return store


class TestEICStorageRPC(CustomTestCase):
    def _import_eic_module(self, fake_eic):
        sys.modules["eic"] = fake_eic
        mod = importlib.import_module("sglang.srt.mem_cache.storage.eic.eic_storage")
        return mod, fake_eic

    def test_batch_exists_empty_returns_empty_list_and_zero(self):
        fake_eic = _build_fake_eic()
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, types.SimpleNamespace())
                self.assertEqual(store._batch_exists_impl([]), [])
                self.assertEqual(store.batch_exists([]), 0)

    def test_batch_exists_partial_failed_preserves_prefix_and_mask_length(self):
        fake_eic = _build_fake_eic()
        outcome = types.SimpleNamespace(
            status_codes=[
                _FakeStatusCode.SUCCESS,
                _FakeStatusCode.SUCCESS,
                _FakeStatusCode.NOT_FOUND,
            ]
        )
        conn = types.SimpleNamespace(
            mexist=lambda keys_vec, opt: (_FakeStatusCode.PARTIAL_FAILED, outcome)
        )
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, conn)
                self.assertEqual(
                    store._batch_exists_impl(["k0", "k1", "k2"]),
                    [True, True, False],
                )
                self.assertEqual(store.batch_exists(["k0", "k1", "k2"]), 2)

    def test_batch_exists_rpc_failure_none_outcome_returns_all_false(self):
        fake_eic = _build_fake_eic()
        conn = types.SimpleNamespace(
            mexist=lambda keys_vec, opt: (_FakeStatusCode.TIMEOUT, None)
        )
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, conn)
                self.assertEqual(store._batch_exists_impl(["k0", "k1"]), [False, False])
                self.assertEqual(store.batch_exists(["k0", "k1"]), 0)

    def test_batch_exists_multichunk_partial_failed_second_chunk(self):
        fake_eic = _build_fake_eic()

        def _mexist(keys_vec, opt):
            if len(keys_vec) == 1024:
                return _FakeStatusCode.SUCCESS, types.SimpleNamespace(
                    status_codes=[_FakeStatusCode.SUCCESS] * 1024
                )
            return _FakeStatusCode.PARTIAL_FAILED, types.SimpleNamespace(
                status_codes=[_FakeStatusCode.SUCCESS, _FakeStatusCode.NOT_FOUND]
            )

        conn = types.SimpleNamespace(mexist=_mexist)
        keys = [f"k{i}" for i in range(1026)]
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, conn)
                mask = store._batch_exists_impl(keys)
                self.assertEqual(len(mask), 1026)
                self.assertEqual(mask[-2:], [True, False])
                self.assertEqual(store.batch_exists(keys), 1025)

    def test_generic_batch_set_empty_returns_empty_list(self):
        fake_eic = _build_fake_eic()
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, types.SimpleNamespace())
                self.assertEqual(store.generic_batch_set([], []), [])

    def test_generic_batch_set_rpc_failure_none_outcome_returns_all_false_and_frees_pool(
        self,
    ):
        fake_eic = _build_fake_eic()
        freed_ptrs: list[int] = []
        bufs = [torch.zeros(4), torch.zeros(4)]
        conn = types.SimpleNamespace(
            mset=lambda k, v, opt: (_FakeStatusCode.TIMEOUT, None)
        )
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, conn)
                store.enable_kv_set_direct = True
                store.kv_cache_shape = (4,)
                store.kv_cache_dtype = torch.float32
                store.kv_cache_write_mem_pool = types.SimpleNamespace(
                    try_allocate_kv_cache=lambda shape, dtype, n: bufs,
                    free_to_mempool=lambda ptr: freed_ptrs.append(ptr),
                )
                vals = [torch.ones(4), torch.ones(4)]
                self.assertEqual(
                    store.generic_batch_set(["k0", "k1"], vals), [False, False]
                )
                self.assertEqual(freed_ptrs, [b.data_ptr() for b in bufs])

    def test_generic_batch_set_partial_failed_returns_per_key_mask(self):
        fake_eic = _build_fake_eic()
        outcome = types.SimpleNamespace(
            status_codes=[_FakeStatusCode.SUCCESS, _FakeStatusCode.TIMEOUT]
        )
        conn = types.SimpleNamespace(
            mset=lambda k, v, opt: (_FakeStatusCode.PARTIAL_FAILED, outcome)
        )
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            eic_mod, _ = self._import_eic_module(fake_eic)
            with mock.patch.object(eic_mod, "eic", fake_eic):
                store = _make_store(eic_mod, conn)
                vals = [torch.ones(4), torch.ones(4)]
                self.assertEqual(
                    store.generic_batch_set(["k0", "k1"], vals), [True, False]
                )


if __name__ == "__main__":
    import unittest

    unittest.main()
