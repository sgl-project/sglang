"""CPU unit tests for Mars_03 Triton MoE kernel configuration resolution."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as fm_cfg,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REQUIRED_KEYS = {
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
}


class TestMars03MoeConfigs(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cfg_dir = os.environ.pop("SGLANG_MOE_CONFIG_DIR", None)
        fm_cfg.get_moe_configs.cache_clear()

    def tearDown(self) -> None:
        fm_cfg.get_moe_configs.cache_clear()
        if self._orig_cfg_dir is not None:
            os.environ["SGLANG_MOE_CONFIG_DIR"] = self._orig_cfg_dir
        else:
            os.environ.pop("SGLANG_MOE_CONFIG_DIR", None)

    def _mock_env(self, *, device_name: str, triton_version: str):
        exec_ns = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        return (
            patch.object(fm_cfg, "get_device_name", return_value=device_name),
            patch.object(fm_cfg, "get_exec", return_value=exec_ns),
            patch.object(triton, "__version__", triton_version),
        )

    def _load_expected_disk_dict(
        self, N: int, dtype_str: str | None, *, down_moe: bool
    ) -> dict[int, dict]:
        cfg_dir = os.path.join(
            os.path.dirname(os.path.realpath(fm_cfg.__file__)),
            "configs",
            "triton_3_0_0",
        )
        fname = fm_cfg.get_config_file_name(
            256, N, dtype_str, block_shape=None, per_channel_quant=False, down_moe=down_moe
        )
        path = os.path.join(cfg_dir, fname)
        self.assertTrue(os.path.isfile(path), f"Missing expected config file: {path}")
        with open(path, "r") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    def test_all_eight_configs_resolve_on_triton_3_0_0(self) -> None:
        p1, p2, p3 = self._mock_env(device_name="Mars 03", triton_version="3.0.0")
        with p1, p2, p3:
            for N in (128, 256):
                for dtype_arg, expect_dtype in (
                    (torch.bfloat16, None),
                    (torch.float16, None),
                    ("int8_w8a16", "int8_w8a16"),
                ):
                    dtype_str = (
                        dtype_arg
                        if isinstance(dtype_arg, str)
                        else fm_cfg.get_config_dtype_str(dtype_arg)
                    )
                    self.assertEqual(dtype_str, expect_dtype)
                    fm_cfg.get_moe_configs.cache_clear()
                    up_cfgs = fm_cfg.get_moe_configs(
                        256, N, dtype_str, per_channel_quant=False, down_moe=False
                    )
                    down_cfgs = fm_cfg.get_moe_configs(
                        256, N, dtype_str, per_channel_quant=False, down_moe=True
                    )
                    self.assertEqual(
                        up_cfgs, self._load_expected_disk_dict(N, dtype_str, down_moe=False)
                    )
                    self.assertEqual(
                        down_cfgs, self._load_expected_disk_dict(N, dtype_str, down_moe=True)
                    )
                    # BF16 up and down configs are independently tuned and distinct
                    if dtype_str is None:
                        self.assertNotEqual(up_cfgs, down_cfgs)
                    self.assertEqual(set(up_cfgs.keys()), set(down_cfgs.keys()))
                    for m_key, up_cfg in up_cfgs.items():
                        down_cfg = down_cfgs[m_key]
                        self.assertTrue(_REQUIRED_KEYS.issubset(up_cfg.keys()))
                        self.assertTrue(_REQUIRED_KEYS.issubset(down_cfg.keys()))
                        self.assertFalse(up_cfg.get("USE_TMA", False))
                        self.assertFalse(down_cfg.get("USE_TMA", False))
                        # Shared moe_align_block_size requires matching BLOCK_SIZE_M
                        self.assertEqual(up_cfg["BLOCK_SIZE_M"], down_cfg["BLOCK_SIZE_M"])

            # Removing _down.json must cause down lookup to return None (not silently pass)
            with tempfile.TemporaryDirectory() as tmpdir:
                sub = os.path.join(tmpdir, "configs", "triton_3_0_0")
                os.makedirs(sub, exist_ok=True)
                fname_up = fm_cfg.get_config_file_name(256, 256, None, down_moe=False)
                src_dir = os.path.join(
                    os.path.dirname(os.path.realpath(fm_cfg.__file__)),
                    "configs",
                    "triton_3_0_0",
                )
                shutil.copy2(os.path.join(src_dir, fname_up), os.path.join(sub, fname_up))
                os.environ["SGLANG_MOE_CONFIG_DIR"] = tmpdir
                fm_cfg.get_moe_configs.cache_clear()
                up_only = fm_cfg.get_moe_configs(256, 256, None, down_moe=False)
                fallback_down = fm_cfg.get_moe_configs(256, 256, None, down_moe=True)
                self.assertEqual(up_only, self._load_expected_disk_dict(256, None, down_moe=False))
                self.assertEqual(fallback_down, up_only)
                self.assertNotEqual(
                    fallback_down, self._load_expected_disk_dict(256, None, down_moe=True)
                )
                _, (down_c, _) = fm_cfg.try_get_optimal_moe_config(
                    (256, 512, 2048),
                    (256, 2048, 256),
                    8,
                    None,
                    32,
                    return_down_config=True,
                )
                self.assertEqual(down_c, dict(**up_only[32]))
                os.environ.pop("SGLANG_MOE_CONFIG_DIR", None)
                fm_cfg.get_moe_configs.cache_clear()

    def test_nearest_neighbor_and_distinguishable_tie_break(self) -> None:
        p1, p2, p3 = self._mock_env(device_name="Mars 03", triton_version="3.0.0")
        with p1, p2, p3:
            fm_cfg.get_moe_configs.cache_clear()
            up_cfgs = fm_cfg.get_moe_configs(256, 256, "int8_w8a16", down_moe=False)
            self.assertIsNotNone(up_cfgs)
            keys_sorted = sorted(up_cfgs.keys())
            for m in (1, 8, 32, 64, 128, 256):
                up_c, (down_c, max_m) = fm_cfg.try_get_optimal_moe_config(
                    (256, 512, 2048),
                    (256, 2048, 256),
                    8,
                    "int8_w8a16",
                    m,
                    return_down_config=True,
                )
                expected_key = min(keys_sorted, key=lambda x: abs(x - m))
                self.assertEqual(up_c, dict(**up_cfgs[expected_key]))
                self.assertIsNotNone(down_c)
                self.assertEqual(up_c["BLOCK_SIZE_M"], down_c["BLOCK_SIZE_M"])
                self.assertGreaterEqual(max_m, up_c["BLOCK_SIZE_M"])

            # Verify tie-break picks smaller key on an adjacent pair with distinct schedules (e.g., 8 & 16 -> M=12)
            pair = next(
                (
                    (a, b)
                    for a, b in zip(keys_sorted, keys_sorted[1:])
                    if (a + b) % 2 == 0 and up_cfgs[a] != up_cfgs[b]
                ),
                None,
            )
            self.assertIsNotNone(pair)
            k0, k1 = pair
            mid = (k0 + k1) // 2
            up_mid, _ = fm_cfg.try_get_optimal_moe_config(
                (256, 512, 2048),
                (256, 2048, 256),
                8,
                "int8_w8a16",
                mid,
                return_down_config=True,
            )
            self.assertEqual(up_mid, dict(**up_cfgs[k0]))
            self.assertNotEqual(up_mid, dict(**up_cfgs[k1]))

    def test_newer_triton_fallback_and_non_collision(self) -> None:
        # Cross-version fallback when Mars_03 runs on newer Triton must return triton_3_0_0 disk dict
        p1, p2, p3 = self._mock_env(device_name="Mars 03", triton_version="3.5.1")
        with p1, p2, p3:
            fm_cfg.get_moe_configs.cache_clear()
            cfgs = fm_cfg.get_moe_configs(256, 256, None, down_moe=False)
            with patch.object(triton, "__version__", "3.0.0"):
                expected = self._load_expected_disk_dict(256, None, down_moe=False)
            self.assertEqual(cfgs, expected)

        # Unrelated device, fp8_w8a8, and per_channel_quant=True suffix must not resolve Mars_03 configs
        p1, p2, p3 = self._mock_env(
            device_name="Unknown_GPU_No_Config", triton_version="3.0.0"
        )
        with p1, p2, p3:
            fm_cfg.get_moe_configs.cache_clear()
            self.assertIsNone(fm_cfg.get_moe_configs(256, 256, None, down_moe=False))

        p1, p2, p3 = self._mock_env(device_name="Mars 03", triton_version="3.0.0")
        with p1, p2, p3:
            fm_cfg.get_moe_configs.cache_clear()
            self.assertIsNone(
                fm_cfg.get_moe_configs(256, 256, "fp8_w8a8", down_moe=False)
            )
            self.assertIsNone(
                fm_cfg.get_moe_configs(
                    256, 256, "int8_w8a16", per_channel_quant=True, down_moe=False
                )
            )


if __name__ == "__main__":
    unittest.main()
