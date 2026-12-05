"""EIC L3 backend config and key validation. The eic client library is not
installed in CI, so it is faked at import."""

import ctypes
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _fake_eic_module(store: dict) -> types.ModuleType:
    """The eic client calls EICStorage makes, backed by one dict that every
    client shares, as every rank shares one EIC cluster."""
    eic = types.ModuleType("eic")

    class StatusCode:
        SUCCESS, NOT_FOUND, PARTIAL_FAILED = 0, 1, 2

    class _Option:
        ns = ""

    class IOBuffers(list):
        def append(self, ptr, size, registered=False):
            super().append((ptr, size))

    class Client:
        def init(self, instance_id, endpoint, option):
            return 0

        def register_memory(self, vals, meminfo):
            return 0

        def mexist(self, keys, option):
            codes = [
                StatusCode.SUCCESS if k in store else StatusCode.NOT_FOUND for k in keys
            ]
            return StatusCode.SUCCESS, SimpleNamespace(status_codes=codes)

        def mset(self, keys, vals, option):
            for key, (ptr, size) in zip(keys, vals):
                store[key] = ctypes.string_at(ptr, size)
            codes = [StatusCode.SUCCESS] * len(keys)
            return StatusCode.SUCCESS, SimpleNamespace(status_codes=codes)

        def mget(self, keys, option, vals):
            codes = []
            for key, (ptr, size) in zip(keys, vals):
                if key in store:
                    ctypes.memmove(ptr, store[key], size)
                    codes.append(StatusCode.SUCCESS)
                else:
                    codes.append(StatusCode.NOT_FOUND)
            status = (
                StatusCode.SUCCESS
                if all(c == StatusCode.SUCCESS for c in codes)
                else StatusCode.PARTIAL_FAILED
            )
            return status, vals, SimpleNamespace(status_codes=codes)

    eic.StatusCode = StatusCode
    eic.Client = Client
    eic.IOBuffers = IOBuffers
    eic.StringVector = list
    eic.TransportType = eic.LogLevel = lambda value: value
    eic.MemoryType = SimpleNamespace(MEMORY_CUDA=1)
    for name in ("InitOption", "SetOption", "GetOption", "ExistOption", "DelOption"):
        setattr(eic, name, _Option)
    eic.MemoryInfo = _Option
    return eic


class TestEICStorageConfig(CustomTestCase):
    def test_config_without_remote_url_names_the_missing_key(self):
        """A config file with no remote_url must fail with an error that names
        remote_url, not with a TypeError from slicing None."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = os.path.join(tmp_dir, "remote-eic.yaml")
            with open(config_file, "w") as fout:
                fout.write("eic_instance_id: test\n")
            with (
                mock.patch.dict(sys.modules, {"eic": types.ModuleType("eic")}),
                temp_set_env(REMOTE_EIC_YAML=config_file),
            ):
                from sglang.srt.mem_cache.storage.eic.eic_storage import EICStorage

                with self.assertRaisesRegex(ValueError, "remote_url"):
                    EICStorage(hicache_config=None, memory_pool_host=None)


class TestEICStoragePipelineKeys(CustomTestCase):
    """Page keys are token hashes, identical on every PP stage, but each stage
    holds different layers, so each stage must store and read its own object."""

    def setUp(self):
        super().setUp()
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        self.config_file = os.path.join(tmp_dir.name, "remote-eic.yaml")
        with open(self.config_file, "w") as fout:
            fout.write(
                "remote_url: eic://127.0.0.1:1\n"
                "eic_instance_id: test\n"
                f"eic_log_dir: {os.path.join(tmp_dir.name, 'log')}\n"
            )
        self.store = {}
        fake_eic = _fake_eic_module(self.store)
        with mock.patch.dict(sys.modules, {"eic": fake_eic}):
            from sglang.srt.mem_cache.storage.eic import eic_storage
        patcher = mock.patch.object(eic_storage, "eic", fake_eic)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.eic_storage = eic_storage

    def _storage(self, *, is_mla, pp_rank, pp_size):
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=pp_rank,
            pp_size=pp_size,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=is_mla,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="model",
        )
        host_pool = SimpleNamespace(layout="page_first", dtype=torch.uint8, page_size=1)
        with temp_set_env(REMOTE_EIC_YAML=self.config_file):
            return self.eic_storage.EICStorage(config, host_pool)

    def test_pp_stages_round_trip_their_own_pages(self):
        for is_mla in (False, True):
            with self.subTest(is_mla=is_mla):
                self.store.clear()
                stages = [
                    self._storage(is_mla=is_mla, pp_rank=rank, pp_size=2)
                    for rank in range(2)
                ]
                for rank, stage in enumerate(stages):
                    page = torch.full((16,), 10 + rank, dtype=torch.uint8)
                    self.assertTrue(all(stage.batch_set(["page-a"], [page])))
                for rank, stage in enumerate(stages):
                    out = torch.zeros(16, dtype=torch.uint8)
                    self.assertTrue(all(stage.batch_get(["page-a"], [out])))
                    self.assertTrue(torch.all(out == 10 + rank))

    def test_single_stage_keys_match_pre_pp_names(self):
        """Objects written before stage keys existed must stay readable."""
        mha = self._storage(is_mla=False, pp_rank=0, pp_size=1)
        mla = self._storage(is_mla=True, pp_rank=0, pp_size=1)
        self.assertEqual(
            mha._get_eic_key(["h"]), ["model_mha_attn_page_first_0_1_@sglang_h"]
        )
        self.assertEqual(mla._get_eic_key(["h"]), ["model_mla_att_page_first@sglang_h"])


if __name__ == "__main__":
    unittest.main()
