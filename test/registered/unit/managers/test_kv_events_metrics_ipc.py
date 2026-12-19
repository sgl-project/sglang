"""Unit tests for auxiliary KV-metrics IPC backpressure bounds and None guard."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import zmq

from sglang.srt.managers.scheduler_components import kv_events_publisher as pub_mod
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestKvMetricsIpcBounds(unittest.TestCase):
    def _make_publisher(self, sender):
        tree_cache = SimpleNamespace(storage_kv_events_enabled=False)
        with patch.object(pub_mod.SchedulerKvEventsPublisher, "init_kv_events"):
            return pub_mod.SchedulerKvEventsPublisher(
                kv_events_config=None,
                tree_cache=tree_cache,
                send_metrics_from_scheduler=sender,
                get_max_running_requests=lambda: 16,
                max_total_num_tokens=1024,
                get_stats=lambda: SimpleNamespace(
                    num_running_reqs=SimpleNamespace(total=2),
                    num_queue_reqs=SimpleNamespace(total=3),
                    token_usage=0.25,
                    cache_hit_rate=0.5,
                ),
                enable_kv_cache_events=True,
            )

    def test_emit_kv_metrics_ignores_none_socket(self):
        publisher = self._make_publisher(None)
        with patch.object(
            pub_mod, "get_parallel", return_value=SimpleNamespace(dp_rank=0)
        ):
            publisher.emit_kv_metrics()

    def test_ipc_channels_bounds_metrics_socket_hwm_and_linger(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            port_args = SimpleNamespace(
                scheduler_input_ipc_name=f"ipc://{base / 'sched-in.ipc'}",
                rpc_ipc_name=f"ipc://{base / 'sched-rpc.ipc'}",
                tokenizer_ipc_name=f"ipc://{base / 'sched-tok.ipc'}",
                detokenizer_ipc_name=f"ipc://{base / 'sched-detok.ipc'}",
                metrics_ipc_name=f"ipc://{base / 'sched-metrics.ipc'}",
            )
            channels = SchedulerIpcChannels.create(
                port_args=port_args,
                is_rank_zero=False,
                skip_tokenizer_init=True,
                metrics_enabled=True,
                enable_scripted_runtime=False,
            )
            sock = channels.send_metrics_from_scheduler
            self.assertIsNotNone(sock)
            ctx = sock.context
            try:
                hwm = sock.getsockopt(zmq.SNDHWM)
                self.assertGreater(hwm, 0)
                self.assertLessEqual(hwm, 64)
                self.assertEqual(sock.getsockopt(zmq.LINGER), 0)

                publisher = self._make_publisher(sock)
                with (
                    patch.object(
                        pub_mod,
                        "get_parallel",
                        return_value=SimpleNamespace(dp_rank=0),
                    ),
                    patch.object(pub_mod.logger, "warning") as mock_warn,
                ):
                    t0 = time.monotonic()
                    for _ in range(hwm + 10):
                        publisher.emit_kv_metrics()
                    self.assertLess(time.monotonic() - t0, 0.2)
                    self.assertEqual(mock_warn.call_count, 1)
            finally:
                sock.close(linger=0)
                ctx.term()


if __name__ == "__main__":
    unittest.main()
