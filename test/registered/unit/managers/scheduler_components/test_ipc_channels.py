import tempfile
import unittest
from types import SimpleNamespace

import zmq

from sglang.srt.environ import envs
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
        self.addCleanup(self._tmp.cleanup)
        tmp = self._tmp.name
        self.port_args = SimpleNamespace(
            scheduler_input_ipc_name=_endpoint(tmp, "scheduler_input"),
            tokenizer_ipc_name=_endpoint(tmp, "tokenizer"),
            detokenizer_ipc_name=_endpoint(tmp, "detokenizer"),
            metrics_ipc_name=_endpoint(tmp, "metrics"),
        )

    def _create(
        self, *, is_rank_zero: bool, metrics_enabled: bool, skip_tokenizer_init=False
    ):
        channels = SchedulerIpcChannels.create(
            port_args=self.port_args,
            is_rank_zero=is_rank_zero,
            skip_tokenizer_init=skip_tokenizer_init,
            metrics_enabled=metrics_enabled,
            enable_scripted_runtime=False,
        )

        for sock, _ in channels.connected_sockets:
            self.addCleanup(sock.close, linger=0)
        return channels

    def test_rank_zero_lists_every_connected_socket(self):
        channels = self._create(is_rank_zero=True, metrics_enabled=True)
        ports = self.port_args
        self.assertCountEqual(
            channels.connected_sockets,
            [
                (channels.recv_from_tokenizer, ports.scheduler_input_ipc_name),
                (channels.send_to_tokenizer.socket, ports.tokenizer_ipc_name),
                (channels.send_to_detokenizer.socket, ports.detokenizer_ipc_name),
                (channels.send_metrics_from_scheduler, ports.metrics_ipc_name),
            ],
        )

    def test_skip_tokenizer_init_keeps_both_sockets_to_same_endpoint(self):
        channels = self._create(
            is_rank_zero=True, metrics_enabled=False, skip_tokenizer_init=True
        )
        outputs = [
            sock
            for sock, endpoint in channels.connected_sockets
            if endpoint == self.port_args.tokenizer_ipc_name
        ]
        self.assertCountEqual(
            outputs,
            [channels.send_to_tokenizer.socket, channels.send_to_detokenizer.socket],
        )

    def test_non_zero_rank_lists_only_metrics_socket(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=True)
        self.assertEqual(
            channels.connected_sockets,
            ((channels.send_metrics_from_scheduler, self.port_args.metrics_ipc_name),),
        )

    def test_disconnect_uses_source_pinned_endpoint(self):
        with zmq.Context.instance().socket(zmq.PULL) as receiver:
            port = receiver.bind_to_random_port("tcp://127.0.0.1")
            self.port_args.metrics_ipc_name = f"tcp://127.0.0.1:{port}"
            with envs.SGLANG_ZMQ_SOURCE_IP.override("127.0.0.1"):
                channels = self._create(is_rank_zero=False, metrics_enabled=True)
            ((sock, endpoint),) = channels.connected_sockets
            self.assertEqual(endpoint, f"tcp://127.0.0.1:0;127.0.0.1:{port}")
            sock.disconnect(endpoint)

    def test_no_sockets_without_peers(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=False)
        self.assertEqual(channels.connected_sockets, ())

    def test_sockets_can_be_reconnected_to_new_endpoints(self):
        channels = self._create(is_rank_zero=False, metrics_enabled=True)
        ((sock, old),) = channels.connected_sockets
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
