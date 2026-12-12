import tempfile
import unittest
from types import SimpleNamespace

import zmq

from sglang.srt.managers.scheduler_components.ipc_channels import (
    SchedulerIpcChannels,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _endpoint(tmp: str, name: str) -> str:
    return f"ipc://{tmp}/{name}"


class TestConnectedSockets(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = self._tmp.name
        self.port_args = SimpleNamespace(
            scheduler_input_ipc_name=_endpoint(tmp, "scheduler_input"),
            tokenizer_ipc_name=_endpoint(tmp, "tokenizer"),
            detokenizer_ipc_name=_endpoint(tmp, "detokenizer"),
            metrics_ipc_name=_endpoint(tmp, "metrics"),
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _create(self, *, is_rank_zero: bool, metrics_enabled: bool):
        return SchedulerIpcChannels.create(
            port_args=self.port_args,
            is_rank_zero=is_rank_zero,
            skip_tokenizer_init=False,
            metrics_enabled=metrics_enabled,
            enable_scripted_runtime=False,
        )

    def test_rank_zero_lists_every_connected_socket(self):
        channels = self._create(is_rank_zero=True, metrics_enabled=True)
        sockets = channels.connected_sockets
        self.assertIs(sockets[0], channels.recv_from_tokenizer)
        self.assertIs(sockets[1], channels.send_to_tokenizer.socket)
        self.assertIs(sockets[2], channels.send_to_detokenizer.socket)
        self.assertIs(sockets[3], channels.send_metrics_from_scheduler)
        self.assertEqual(len(sockets), 4)

    def test_non_zero_rank_lists_only_metrics_socket(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=True)
        self.assertEqual(
            channels.connected_sockets, (channels.send_metrics_from_scheduler,)
        )

    def test_no_sockets_without_peers(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=False)
        self.assertEqual(channels.connected_sockets, ())

    def test_sockets_can_be_reconnected_to_new_endpoints(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=True)
        (sock,) = channels.connected_sockets
        old = self.port_args.metrics_ipc_name
        new = _endpoint(self._tmp.name, "metrics_moved")
        sock.disconnect(old)
        sock.connect(new)

        ctx = zmq.Context.instance()
        receiver = ctx.socket(zmq.PULL)
        receiver.bind(new)
        try:
            sock.send_pyobj("hello")
            self.assertTrue(receiver.poll(5000))
            self.assertEqual(receiver.recv_pyobj(), "hello")
        finally:
            receiver.close(linger=0)


if __name__ == "__main__":
    unittest.main()
