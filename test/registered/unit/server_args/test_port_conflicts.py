import unittest
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPortConflictValidation(CustomTestCase):
    """Every listener of one server needs a TCP port of its own."""

    @staticmethod
    def _args(**overrides):
        kwargs = {
            "model_path": "dummy",
            "served_model_name": "dummy",
            "chunked_prefill_size": -1,
        }
        kwargs.update(overrides)
        return ServerArgs(**kwargs)

    def test_grpc_port_must_differ_from_port(self):
        with self.assertRaisesRegex(
            ValueError, r"--grpc-port \(30000\) must differ from --port \(30000\)"
        ):
            self._args(port=30000, grpc_port=30000).check_server_args()

    def test_nccl_port_must_differ_from_port(self):
        with self.assertRaisesRegex(
            ValueError, r"--nccl-port \(30000\) must differ from --port \(30000\)"
        ):
            self._args(port=30000, nccl_port=30000).check_server_args()

    def test_nccl_port_must_differ_from_grpc_port(self):
        with self.assertRaisesRegex(
            ValueError, r"--nccl-port \(32000\) must differ from --grpc-port \(32000\)"
        ):
            self._args(port=30000, grpc_port=32000, nccl_port=32000).check_server_args()

    def test_gated_launch_port_must_differ_from_port(self):
        with self.assertRaisesRegex(
            ValueError,
            r"--gated-launch-port \(30000\) must differ from --port \(30000\)",
        ):
            self._args(port=30000, gated_launch_port=30000).check_server_args()

    def test_gated_launch_port_must_differ_from_grpc_port(self):
        with self.assertRaisesRegex(
            ValueError,
            r"--gated-launch-port \(32000\) must differ from --grpc-port \(32000\)",
        ):
            self._args(
                port=30000, grpc_port=32000, gated_launch_port=32000
            ).check_server_args()

    def test_gated_launch_port_must_differ_from_nccl_port(self):
        with self.assertRaisesRegex(
            ValueError,
            r"--gated-launch-port \(33000\) must differ from --nccl-port \(33000\)",
        ):
            self._args(
                port=30000, nccl_port=33000, gated_launch_port=33000
            ).check_server_args()

    def test_distinct_ports_are_accepted(self):
        self._args(
            port=30000,
            grpc_port=32000,
            nccl_port=33000,
            gated_launch_port=34000,
        ).check_server_args()

    def test_nccl_port_is_not_local_with_a_remote_dist_init_addr(self):
        """A remote rendezvous leaves the local port free, so it cannot clash."""
        self._args(
            port=30000,
            nccl_port=30000,
            dist_init_addr="10.0.0.1:29500",
        ).check_server_args()

    def test_nccl_port_is_not_local_with_an_external_rendezvous_store(self):
        with envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.override("env://"):
            self._args(port=30000, nccl_port=30000).check_server_args()

    def test_dynamic_nccl_port_is_accepted_before_it_is_resolved(self):
        self._args(port=30000).check_server_args()


class TestResolvedNcclPortValidation(CustomTestCase):
    """The dynamic --nccl-port default can only be checked once it is picked."""

    @staticmethod
    def _args(**overrides):
        kwargs = {
            "model_path": "dummy",
            "served_model_name": "dummy",
            "chunked_prefill_size": -1,
        }
        kwargs.update(overrides)
        return ServerArgs(**kwargs)

    @patch("sglang.srt.server_args.tempfile.NamedTemporaryFile")
    def test_resolved_nccl_port_must_differ_from_port(self, mock_temp_file):
        mock_temp_file.return_value.name = "temp_file"
        server_args = self._args(port=25000)

        with patch(
            "sglang.srt.server_args.get_free_port_below_ephemeral", return_value=25000
        ):
            with self.assertRaisesRegex(
                ValueError, r"--nccl-port \(25000\) must differ from --port \(25000\)"
            ):
                PortArgs.init_new(server_args)

    @patch("sglang.srt.server_args.tempfile.NamedTemporaryFile")
    def test_resolved_nccl_port_is_free_to_differ(self, mock_temp_file):
        mock_temp_file.return_value.name = "temp_file"
        server_args = self._args(port=25000)

        with patch(
            "sglang.srt.server_args.get_free_port_below_ephemeral", return_value=26000
        ):
            port_args = PortArgs.init_new(server_args)

        self.assertEqual(port_args.nccl_port, 26000)


if __name__ == "__main__":
    unittest.main()
