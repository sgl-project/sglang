"""Tests for the local RDMA environment checker."""

import io
import subprocess
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from sglang import check_rdma
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCheckRDMA(CustomTestCase):
    def run_check(
        self,
        outputs,
        devices=None,
        *,
        has_uverbs=True,
        backend="mooncake",
        bindings=None,
        binding_error=None,
        transfer_engine="te",
    ):
        output = io.StringIO()
        if bindings is None:
            bindings = SimpleNamespace(TransferEngine=object())
        with (
            redirect_stdout(output),
            patch.object(check_rdma, "_run", side_effect=outputs),
            patch.object(
                check_rdma.Path, "glob", return_value=["uverbs0"] if has_uverbs else []
            ),
            patch.dict(
                check_rdma.os.environ,
                {"SGLANG_MOONCAKE_TRANSFER_ENGINE": transfer_engine},
            ),
            patch("torch.cuda.nccl.version", return_value=(2, 32, 3)),
            patch.object(
                check_rdma.importlib,
                "import_module",
                return_value=bindings,
                side_effect=binding_error,
            ),
        ):
            status = check_rdma.check_rdma(backend, devices or [])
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
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)"],
            binding_error=ModuleNotFoundError("No module named 'mooncake'"),
        )
        self.assertEqual(status, 1)
        self.assertIn("No module named 'mooncake'", text)

    def test_backend_native_library_failure(self):
        status, text = self.run_check(
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)"],
            binding_error=OSError("libibverbs.so: cannot open shared object file"),
        )
        self.assertEqual(status, 1)
        self.assertIn("unable to load mooncake.engine: libibverbs.so", text)

    def test_backend_missing_required_symbol(self):
        status, text = self.run_check(
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)"],
            bindings=SimpleNamespace(),
        )
        self.assertEqual(status, 1)
        self.assertIn("TransferEngine", text)

    def test_nixl_native_bindings(self):
        status, text = self.run_check(
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)", "UCX version"],
            backend="nixl",
            bindings=SimpleNamespace(
                nixl_agent=object(),
                nixl_agent_config=object(),
                nixl_thread_sync_t=object(),
            ),
        )
        self.assertEqual(status, 0)
        self.assertIn("nixl._api bindings importable", text)

    def test_packaged_tent_bindings(self):
        status, text = self.run_check(
            ["1 HCA found:\n mlx5_0", "state: PORT_ACTIVE (4)"],
            transfer_engine="tent",
            binding_error=[
                ModuleNotFoundError("No module named 'tent'"),
                SimpleNamespace(TransferEngine=object(), TentException=object()),
            ],
        )
        self.assertEqual(status, 0)
        self.assertIn("mooncake.tent bindings importable", text)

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
