"""Retiree quiesce and cleanup must reach the device through current_platform."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.elastic_ep import elastic_ep, scale_down_driver
from sglang.srt.elastic_ep.scale_down_driver import ScaleDownDriver
from sglang.test.test_utils import CustomTestCase


def _cuda_forbidden(*args, **kwargs):
    raise AssertionError("retiree path called torch.cuda directly")


class TestRetireeDeviceQuiesce(CustomTestCase):
    def setUp(self):
        self.platform = Mock()
        patches = [
            patch.object(torch.cuda, "synchronize", _cuda_forbidden),
            patch.object(torch.cuda, "empty_cache", _cuda_forbidden),
            patch.object(elastic_ep, "current_platform", self.platform),
            patch.object(scale_down_driver, "current_platform", self.platform),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_on_retiree_quiesce_syncs_platform_device(self):
        driver = ScaleDownDriver(finalize_scale_down=Mock(), retire_and_exit=Mock())
        driver.on_retiree_quiesce(Mock())
        self.platform.synchronize.assert_called_once_with()

    def test_retiree_local_cleanup_syncs_and_frees_platform_device(self):
        order = []
        self.platform.synchronize.side_effect = lambda: order.append("synchronize")
        self.platform.empty_cache.side_effect = lambda: order.append("empty_cache")
        with (
            patch.object(
                elastic_ep,
                "_mooncake_deactivate_self",
                side_effect=lambda: order.append("deactivate"),
            ),
            patch.object(
                elastic_ep,
                "_destroy_local_process_groups",
                side_effect=lambda: order.append("destroy"),
            ),
        ):
            elastic_ep.retiree_local_cleanup()
        self.assertEqual(order, ["synchronize", "empty_cache", "deactivate", "destroy"])


if __name__ == "__main__":
    unittest.main()
