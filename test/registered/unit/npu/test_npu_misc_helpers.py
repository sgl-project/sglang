"""Unit tests for torch_npu_patch_utils and mla_preprocess env gate."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.hardware_backend.npu.attention import mla_preprocess as mp
from sglang.srt.utils.torch_npu_patch_utils import apply_torch_npu_patches
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestApplyTorchNpuPatches(CustomTestCase):
    def test_prefers_apply_patches(self):
        module = SimpleNamespace(
            _apply_patches=MagicMock(), _apply_all_patches=MagicMock()
        )
        apply_torch_npu_patches(module, ["p"])
        module._apply_patches.assert_called_once_with(["p"])
        module._apply_all_patches.assert_not_called()

    def test_falls_back_to_monkey_patches(self):
        # Newer torch_npu exposes the replacement-list API under
        # _init.patches.monkey_patches; _apply_all_patches cannot take a list.
        apply_patches = MagicMock()
        module = SimpleNamespace(
            _init=SimpleNamespace(
                patches=SimpleNamespace(
                    monkey_patches=SimpleNamespace(_apply_patches=apply_patches)
                )
            )
        )
        apply_torch_npu_patches(module, ["p"])
        apply_patches.assert_called_once_with(["p"])

    def test_missing_api_raises(self):
        with self.assertRaises(AttributeError):
            apply_torch_npu_patches(SimpleNamespace(), ["p"])


class TestIsMlaPreprocessEnabled(CustomTestCase):
    def setUp(self):
        mp.is_mla_preprocess_enabled.cache_clear()

    def tearDown(self):
        mp.is_mla_preprocess_enabled.cache_clear()

    def test_enabled(self):
        with patch.object(mp, "get_bool_env_var", return_value=True) as getter:
            self.assertTrue(mp.is_mla_preprocess_enabled())
        getter.assert_called_once()

    def test_disabled(self):
        with patch.object(mp, "get_bool_env_var", return_value=False):
            self.assertFalse(mp.is_mla_preprocess_enabled())


if __name__ == "__main__":
    unittest.main()
