"""Unit tests for sglang.srt.platforms.npu."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.platforms.npu import NPUDeviceMixin, NPUSRTPlatform
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def _npu_ns(**ops):
    base = dict(
        get_device_properties=MagicMock(
            return_value=SimpleNamespace(total_memory=1024, uuid="uuid-0")
        ),
        max_memory_allocated=MagicMock(return_value=512.0),
        set_device=MagicMock(),
        get_device_name=MagicMock(return_value="Ascend-910"),
        empty_cache=MagicMock(),
        synchronize=MagicMock(),
        mem_get_info=MagicMock(return_value=(100, 200)),
        manual_seed_all=MagicMock(),
    )
    base.update(ops)
    return SimpleNamespace(**base)


class TestDeviceMixin(CustomTestCase):
    def test_total_memory(self):
        with patch.object(torch, "npu", _npu_ns(), create=True):
            self.assertEqual(NPUDeviceMixin().get_device_total_memory(0), 1024)

    def test_current_memory_usage(self):
        with patch.object(torch, "npu", _npu_ns(), create=True):
            self.assertEqual(NPUDeviceMixin().get_current_memory_usage(), 512.0)

    def test_get_device(self):
        with patch.object(torch, "device", return_value="npu:2") as dev:
            self.assertEqual(NPUDeviceMixin().get_device(2), "npu:2")
        dev.assert_called_once_with("npu", 2)

    def test_set_device(self):
        ns = _npu_ns()
        with patch.object(torch, "npu", ns, create=True):
            NPUDeviceMixin().set_device("npu:0")
        ns.set_device.assert_called_once_with("npu:0")

    def test_device_name(self):
        with patch.object(torch, "npu", _npu_ns(), create=True):
            self.assertEqual(NPUDeviceMixin().get_device_name(0), "Ascend-910")

    def test_device_uuid(self):
        with (
            patch.object(torch, "npu", _npu_ns(), create=True),
            patch(
                "sglang.srt.platforms.npu._get_npu_phy_id", side_effect=[None, 2]
            ),
        ):
            self.assertEqual(NPUDeviceMixin().get_device_uuid(0), "uuid-0")
            self.assertEqual(NPUDeviceMixin().get_device_uuid(0), "uuid-0-phy2")

    def test_empty_cache(self):
        ns = _npu_ns()
        with patch.object(torch, "npu", ns, create=True):
            NPUDeviceMixin().empty_cache()
        ns.empty_cache.assert_called_once()

    def test_synchronize(self):
        ns = _npu_ns()
        with patch.object(torch, "npu", ns, create=True):
            NPUDeviceMixin().synchronize()
        ns.synchronize.assert_called_once()

    def test_available_memory(self):
        with patch.object(torch, "npu", _npu_ns(), create=True):
            self.assertEqual(NPUDeviceMixin().get_available_memory(0), (100, 200))

    def test_capability_is_zero(self):
        cap = NPUDeviceMixin().get_device_capability()
        self.assertEqual((cap.major, cap.minor), (0, 0))

    def test_pin_memory(self):
        backend = NPUDeviceMixin()
        self.assertFalse(backend.is_pin_memory_available("cpu"))
        self.assertTrue(backend.is_pin_memory_available("npu:0"))
        self.assertTrue(backend.is_pin_memory_available())

    def test_seed_everything(self):
        ns = _npu_ns()
        with patch.object(torch, "npu", ns, create=True):
            NPUDeviceMixin.seed_everything(42)
            ns.manual_seed_all.assert_called_once_with(42)
            ns.manual_seed_all.reset_mock()
            NPUDeviceMixin.seed_everything(None)
            ns.manual_seed_all.assert_not_called()


class TestPlatform(CustomTestCase):
    def test_default_attention_backend(self):
        self.assertEqual(NPUSRTPlatform().get_default_attention_backend(), "ascend")

    def test_dispatch_key_name(self):
        self.assertEqual(NPUSRTPlatform().get_dispatch_key_name(), "npu")

    def test_on_destroy_model_parallel(self):
        with patch(
            "sglang.srt.hardware_backend.npu.moe.mega_moe.destroy_mega_moe_buffers"
        ) as destroy:
            NPUSRTPlatform().on_destroy_model_parallel()
        destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
