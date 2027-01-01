"""EIC L3 backend config and key validation. The eic client library is not
installed in CI, so it is faked at import."""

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
    def _key(self, *, is_mla, pp_rank, pp_size):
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
        fake_eic = mock.MagicMock()
        fake_eic.Client.return_value.init.return_value = 0
        fake_eic.Client.return_value.mexist.return_value = (0, None)
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_file = os.path.join(tmp_dir, "remote-eic.yaml")
            with open(config_file, "w") as fout:
                fout.write(f"remote_url: eic://127.0.0.1:1\neic_log_dir: {tmp_dir}\n")
            with (
                mock.patch.dict(sys.modules, {"eic": fake_eic}),
                temp_set_env(REMOTE_EIC_YAML=config_file),
            ):
                from sglang.srt.mem_cache.storage.eic import eic_storage

                with mock.patch.object(eic_storage, "eic", fake_eic):
                    storage = eic_storage.EICStorage(config, host_pool)
        return storage._get_eic_key(["h"])[0]

    def test_pp_stages_use_distinct_keys(self):
        for is_mla in (False, True):
            with self.subTest(is_mla=is_mla):
                self.assertNotEqual(
                    self._key(is_mla=is_mla, pp_rank=0, pp_size=2),
                    self._key(is_mla=is_mla, pp_rank=1, pp_size=2),
                )

    def test_single_stage_keys_are_stable(self):
        """Renaming these keys orphans every page already in the EIC cluster."""
        self.assertEqual(
            self._key(is_mla=False, pp_rank=0, pp_size=1),
            "model_mha_attn_page_first_0_1_@sglang_h",
        )
        self.assertEqual(
            self._key(is_mla=True, pp_rank=0, pp_size=1),
            "model_mla_att_page_first@sglang_h",
        )


if __name__ == "__main__":
    unittest.main()
