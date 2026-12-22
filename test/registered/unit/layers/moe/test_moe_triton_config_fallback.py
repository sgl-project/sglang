import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe_triton_config as moe,
)
from sglang.srt.runtime_context import publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMoETritonConfigFallback(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        moe.get_moe_configs.cache_clear()
        self.addCleanup(moe.get_moe_configs.cache_clear)
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.configs = Path(root, "configs")
        self.enterContext(patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": root}))
        self.enterContext(
            patch.object(moe, "get_device_name", return_value="NVIDIA GeForce RTX 4090")
        )

    def _write_config(self, version_dir, block_size_m, intermediate_size=512):
        directory = self.configs / version_dir
        directory.mkdir(parents=True, exist_ok=True)
        filename = moe.get_config_file_name(
            256, intermediate_size, "fp8_w8a8", [128, 128]
        )
        config = {8: {"BLOCK_SIZE_M": block_size_m}}
        (directory / filename).write_text(json.dumps(config))
        return config

    def _load_config(self, version):
        with patch.object(moe.triton, "__version__", version):
            return moe.get_moe_configs(256, 512, "fp8_w8a8", 128, 128)

    def test_unrelated_nightly_directory_does_not_break_fallback(self):
        expected = self._write_config("triton_3_8_0", 64)
        self._write_config("triton_3_9_0+git1234abcd", 32, intermediate_size=768)

        self.assertEqual(self._load_config("3.9.0"), expected)

    def test_fallback_chooses_newest_valid_version_using_original_directory(self):
        self._write_config("triton_3_9_0", 64)
        self._write_config("triton_3_10_0", 32)
        expected = self._write_config("triton_3_10_1_dev0+git1234abcd_cuda", 16)
        self._write_config("triton_backup", 128)

        self.assertEqual(self._load_config("3.11.0"), expected)

    def test_exact_nightly_config_takes_priority_over_newer_fallback(self):
        self._write_config("triton_3_10_0", 32)
        expected = self._write_config("triton_3_9_0+git1234abcd", 16)

        self.assertEqual(self._load_config("3.9.0+git1234abcd"), expected)


if __name__ == "__main__":
    unittest.main()
