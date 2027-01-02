"""Validate device-keyed T-Head SAIL ZW-M890P FP8 GEMM autotune configs."""

import json
import re
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CONFIGS_DIR = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "kernels"
    / "ops"
    / "gemm"
    / "configs"
)

_BLOCK32_RE = re.compile(
    r"^N=(?P<N>\d+),K=(?P<K>\d+),device_name=ZW-M890P,dtype=fp8_w8a8,block_shape=\[32, 32\]\.json$"
)
_CHANNELWISE_RE = re.compile(
    r"^N=(?P<N>\d+),K=(?P<K>\d+),device_name=ZW-M890P,dtype=fp8_w8a8_channelwise\.json$"
)


class TestZwM890pFp8GemmConfigs(unittest.TestCase):
    def test_block32_configs_enforce_block_size_k_dividing_group_k(self):
        files = sorted(CONFIGS_DIR.glob("*device_name=ZW-M890P*block_shape=*.json"))
        self.assertEqual(len(files), 11)
        for path in files:
            m = _BLOCK32_RE.match(path.name)
            self.assertIsNotNone(m, f"Unexpected filename: {path.name}")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertGreater(len(data), 0, f"Empty config: {path.name}")
            for batch_key, cfg in data.items():
                self.assertTrue(batch_key.isdigit(), f"Non-integer M key {batch_key!r} in {path.name}")
                for field in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages"):
                    self.assertIn(field, cfg, f"Missing {field} in {path.name}[{batch_key}]")
                bk = int(cfg["BLOCK_SIZE_K"])
                # _w8a8_block_fp8_matmul computes n_tiles_k_per_group_k = group_k // BLOCK_SIZE_K;
                # BLOCK_SIZE_K > 32 would evaluate 32 // BLOCK_SIZE_K == 0 and corrupt scale stepping.
                self.assertEqual(bk, 32, f"{path.name}[{batch_key}] has BLOCK_SIZE_K={bk}, expected 32")

    def test_channelwise_configs_are_well_formed(self):
        files = sorted(CONFIGS_DIR.glob("*device_name=ZW-M890P*channelwise.json"))
        self.assertEqual(len(files), 17)
        for path in files:
            m = _CHANNELWISE_RE.match(path.name)
            self.assertIsNotNone(m, f"Unexpected filename: {path.name}")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertGreater(len(data), 0, f"Empty config: {path.name}")
            for batch_key, cfg in data.items():
                self.assertTrue(batch_key.isdigit(), f"Non-integer M key {batch_key!r} in {path.name}")
                if cfg is None:
                    continue
                for field in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_warps", "num_stages"):
                    self.assertIn(field, cfg, f"Missing {field} in {path.name}[{batch_key}]")
                self.assertGreaterEqual(int(cfg["BLOCK_SIZE_K"]), 16)


if __name__ == "__main__":
    unittest.main()
