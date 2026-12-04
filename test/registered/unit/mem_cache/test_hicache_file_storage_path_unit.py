"""Check how HiCache runtime attach resolves the file storage directory."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import HiCacheFile
from sglang.srt.mem_cache.storage import StorageBackendFactory
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ENV = "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"


def _make_config(backend, flag, extra_config=None):
    with (
        get_context().override_server_args(
            file_storage_path=flag, hicache_storage_key_scheme="rank-suffix"
        ),
        get_parallel().override(
            tp_rank=1,
            tp_size=2,
            attn_tp_size=2,
            moe_tp_size=2,
            pp_rank=0,
            pp_size=1,
            attn_dcp_rank=0,
            attn_dcp_size=1,
        ),
    ):
        controller = object.__new__(HiCacheController)
        controller.mem_pool_device = SimpleNamespace(dtype=torch.float16)
        controller.mem_pool_host = SimpleNamespace(
            layout="page_first", logical_size=16, storage_format_tag=None
        )
        controller.storage_host_pool = controller.mem_pool_host
        controller.enable_storage = False
        controller.page_size = 1
        controller.host_memory_mode = "standard"
        controller._stop_storage_threads = lambda: None
        controller._start_storage_threads = lambda: None
        controller._create_sync_groups = lambda: []
        controller.storage_stop_event = SimpleNamespace(clear=lambda: None)
        controller.get_attn_cp_rank_and_size = lambda: (0, 1)
        controller.enable_storage_metrics = False
        with (
            patch("sglang.srt.managers.cache_controller.ensure_native_hash"),
            patch.object(StorageBackendFactory, "create_backend"),
        ):
            controller.attach_storage_backend(
                backend,
                model_name="testmodel",
                storage_backend_extra_config=extra_config,
            )
        return controller.storage_config


class TestFileStoragePathRouting(CustomTestCase):
    def setUp(self):
        self._saved = os.environ.pop(_ENV, None)

    def tearDown(self):
        if self._saved is not None:
            os.environ[_ENV] = self._saved
        else:
            os.environ.pop(_ENV, None)

    def test_set_flag_is_routed(self):
        for backend in ("file", "fast_file"):
            with self.subTest(backend=backend):
                config = _make_config(backend, "/mnt/nvme/hicache")
                self.assertEqual(
                    config.extra_config["file_storage_path"], "/mnt/nvme/hicache"
                )

    def test_explicit_config_and_env_win_over_flag(self):
        config = _make_config("file", "/flag", {"file_storage_path": "/extra"})
        self.assertEqual(HiCacheFile(config).file_path, "/extra")
        os.environ[_ENV] = "/env/hicache"
        self.assertEqual(HiCacheFile(config).file_path, "/env/hicache")

    def test_non_file_backend_does_not_get_the_default(self):
        config = _make_config("nixl", "/flag")
        self.assertNotIn("file_storage_path", config.extra_config)


if __name__ == "__main__":
    unittest.main()
