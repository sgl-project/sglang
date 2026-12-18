"""Tests for the local RDMA environment checker."""

import io
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from sglang import check_rdma
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCheckRDMA(CustomTestCase):
    def run_check(self, outputs, devices=None, *, has_uverbs=True, backend=True):
        output = io.StringIO()
        with (
            redirect_stdout(output),
            patch.object(check_rdma, "_run", side_effect=outputs),
            patch.object(
                check_rdma.Path, "glob", return_value=["uverbs0"] if has_uverbs else []
            ),
            patch.object(
                check_rdma.importlib.util,
                "find_spec",
                return_value=object() if backend else None,
            ),
            patch("torch.cuda.nccl.version", return_value=(2, 32, 3)),
        ):
            status = check_rdma.check_rdma("mooncake", devices or [])
        return status, output.getvalue()

    def test_active_and_inactive_adapters(self):
        outputs = [
            "2 HCAs found:\n mlx5_0\n mlx5_1\n",
            "state: PORT_ACTIVE (4)",
            "state: PORT_DOWN (1)",
        ]
        status, text = self.run_check(outputs)
        self.assertEqual(status, 0)
        self.assertIn("mlx5_1: PORT_DOWN", text)

    def test_selected_down_adapter_fails(self):
        status, text = self.run_check(
            [
                "2 HCAs found:\n mlx5_0\n mlx5_1\n",
                "state: PORT_ACTIVE (4)",
                "state: PORT_DOWN (1)",
            ],
            ["mlx5_0", "mlx5_1"],
        )
        self.assertEqual(status, 1)
        self.assertIn("Local RDMA checks: FAIL", text)

    def test_missing_selected_adapter(self):
        status, text = self.run_check(["1 HCA found:\n mlx5_0"], ["mlx5_1"])
        self.assertEqual(status, 1)
        self.assertIn("mlx5_1: not visible", text)

    def test_no_device_nodes(self):
        status, text = self.run_check(["0 HCAs found:\n"], has_uverbs=False)
        self.assertEqual(status, 1)
        self.assertIn("No uverbs devices found", text)

    def test_all_ports_down(self):
        status, text = self.run_check(["1 HCA found:\n mlx5_0", "state: PORT_DOWN (1)"])
        self.assertEqual(status, 1)
        self.assertIn("mlx5_0: PORT_DOWN", text)

    def test_missing_backend(self):
        status, text = self.run_check(
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)"], backend=False
        )
        self.assertEqual(status, 1)
        self.assertIn("Transfer backend mooncake: not installed", text)

    def test_vendor_tool_timeout(self):
        with (
            redirect_stdout(io.StringIO()),
            patch(
                "subprocess.run",
                side_effect=subprocess.TimeoutExpired("ibv_devinfo", 10),
            ),
        ):
            self.assertIsNone(check_rdma._run(["ibv_devinfo", "-l"]))


if __name__ == "__main__":
    unittest.main()
