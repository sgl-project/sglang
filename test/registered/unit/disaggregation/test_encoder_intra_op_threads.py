import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.encoder import runtime as encoder_runtime
from sglang.srt.disaggregation.encoder import server as encoder_server
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _StopLaunch(Exception):
    pass


class TestEncoderIntraOpThreads(unittest.TestCase):
    def test_thread_cap_calculation(self):
        cases = [
            # (default, cpus, local_workers, expected)
            (96, 16, 1, 16),
            (96, 64, 1, 48),
            (96, 64, 2, 32),
            (96, 64, 4, 16),
            (96, 2, 8, 1),
            (4, 64, 1, 4),
            (32, 48, 1, 32),
        ]
        for default, cpus, local_workers, expected in cases:
            with self.subTest(default=default, cpus=cpus, local_workers=local_workers):
                self.assertEqual(
                    encoder_server._encoder_intra_op_threads(
                        default=default, cpus=cpus, local_workers=local_workers
                    ),
                    expected,
                )

    def test_respects_explicit_omp_and_mkl_env(self):
        original = torch.get_num_threads()
        try:
            torch.set_num_threads(8)
            for env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("OMP_NUM_THREADS", None)
                    os.environ.pop("MKL_NUM_THREADS", None)
                    os.environ[env_var] = "8"
                    with patch.object(
                        encoder_server, "available_cpu_count", return_value=2
                    ):
                        encoder_server.limit_encoder_intra_op_threads(local_workers=1)
                        self.assertEqual(torch.get_num_threads(), 8)
        finally:
            torch.set_num_threads(original)

    def test_caps_to_cgroup_quota_and_divides_across_workers(self):
        original = torch.get_num_threads()
        try:
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("OMP_NUM_THREADS", None)
                os.environ.pop("MKL_NUM_THREADS", None)
                with patch.object(
                    encoder_server, "available_cpu_count", return_value=16
                ):
                    torch.set_num_threads(32)
                    encoder_server.limit_encoder_intra_op_threads(local_workers=1)
                    self.assertEqual(torch.get_num_threads(), 16)

                    torch.set_num_threads(32)
                    encoder_server.limit_encoder_intra_op_threads(local_workers=4)
                    self.assertEqual(torch.get_num_threads(), 4)
        finally:
            torch.set_num_threads(original)

    def test_launch_local_runtime_caps_threads_before_spawning(self):
        seen = []
        original = torch.get_num_threads()
        fake_parallel = SimpleNamespace(tp_size=2, dp_size=1, nnodes=2, num_dp_ranks=1)
        fake_obs = SimpleNamespace(enable_metrics=False)

        def stop_get_context(_method):
            seen.append(torch.get_num_threads())
            raise _StopLaunch

        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(
                    encoder_runtime, "get_parallel", return_value=fake_parallel
                ),
                patch.object(
                    encoder_runtime, "get_observability", return_value=fake_obs
                ),
                patch.object(encoder_server, "available_cpu_count", return_value=16),
                patch.object(
                    encoder_runtime.mp, "get_context", side_effect=stop_get_context
                ),
            ):
                os.environ.pop("OMP_NUM_THREADS", None)
                os.environ.pop("MKL_NUM_THREADS", None)
                torch.set_num_threads(32)
                with self.assertRaises(_StopLaunch):
                    encoder_runtime.launch_local_runtime(server_args=None)
        finally:
            torch.set_num_threads(original)
        self.assertEqual(seen, [8])

    def test_launch_dp_worker_caps_threads_per_dp_rank(self):
        seen = []
        published = False
        original = torch.get_num_threads()
        fake_parallel = SimpleNamespace(tp_size=1, dp_size=4, nnodes=1, num_dp_ranks=4)

        def fake_publish(*_args, **_kwargs):
            nonlocal published
            published = True

        def fake_get_parallel():
            self.assertTrue(published, "publish() must precede get_parallel()")
            return fake_parallel

        def fake_asyncio_run(coro):
            coro.close()
            seen.append(torch.get_num_threads())

        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(encoder_runtime, "publish", side_effect=fake_publish),
                patch.object(encoder_runtime, "configure_logger"),
                patch.object(
                    encoder_runtime, "get_parallel", side_effect=fake_get_parallel
                ),
                patch.object(encoder_server, "available_cpu_count", return_value=16),
                patch.object(
                    encoder_runtime.asyncio, "run", side_effect=fake_asyncio_run
                ),
            ):
                os.environ.pop("OMP_NUM_THREADS", None)
                os.environ.pop("MKL_NUM_THREADS", None)
                torch.set_num_threads(32)
                encoder_runtime.launch_dp_worker(
                    None, 0, 0, "ipc:///a", "ipc:///b", "ipc:///c"
                )
        finally:
            torch.set_num_threads(original)
        self.assertEqual(seen, [4])

    def test_launch_encoder_caps_threads_before_run_encoder(self):
        seen = []
        published = False
        original = torch.get_num_threads()
        # Verify attn_dp_size (which raises num_dp_ranks) and nnodes do not distort TP worker cap.
        fake_parallel = SimpleNamespace(tp_size=2, dp_size=1, nnodes=2, num_dp_ranks=4)

        def fake_publish(*_args, **_kwargs):
            nonlocal published
            published = True

        def fake_get_parallel():
            self.assertTrue(published, "publish() must precede get_parallel()")
            return fake_parallel

        def fake_asyncio_run(coro):
            coro.close()
            seen.append(torch.get_num_threads())

        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(encoder_server, "publish", side_effect=fake_publish),
                patch.object(
                    encoder_server, "get_parallel", side_effect=fake_get_parallel
                ),
                patch.object(encoder_server, "available_cpu_count", return_value=16),
                patch.object(
                    encoder_server.asyncio, "run", side_effect=fake_asyncio_run
                ),
            ):
                os.environ.pop("OMP_NUM_THREADS", None)
                os.environ.pop("MKL_NUM_THREADS", None)
                torch.set_num_threads(32)
                encoder_server.launch_encoder(None, "ipc:///s", "tcp://1:2", 1)
        finally:
            torch.set_num_threads(original)
        self.assertEqual(seen, [8])

    def test_serve_grpc_encoder_caps_threads_before_spawning(self):
        from sglang.srt.disaggregation.encoder import grpc_server as encoder_grpc

        seen = []
        published = False
        original = torch.get_num_threads()
        # gRPC spawns tp_size local processes and ignores num_dp_ranks.
        fake_parallel = SimpleNamespace(tp_size=1, dp_size=4, nnodes=1, num_dp_ranks=4)

        def fake_publish(*_args, **_kwargs):
            nonlocal published
            published = True

        def fake_get_parallel():
            self.assertTrue(published, "publish() must precede get_parallel()")
            return fake_parallel

        def stop_get_context(_method):
            seen.append(torch.get_num_threads())
            raise _StopLaunch

        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(encoder_grpc, "publish", side_effect=fake_publish),
                patch.object(
                    encoder_grpc, "get_parallel", side_effect=fake_get_parallel
                ),
                patch.object(encoder_server, "available_cpu_count", return_value=12),
                patch.object(
                    encoder_grpc.mp, "get_context", side_effect=stop_get_context
                ),
            ):
                os.environ.pop("OMP_NUM_THREADS", None)
                os.environ.pop("MKL_NUM_THREADS", None)
                torch.set_num_threads(32)
                with self.assertRaises(_StopLaunch):
                    asyncio.run(encoder_grpc.serve_grpc_encoder(server_args=None))
        finally:
            torch.set_num_threads(original)
        self.assertEqual(seen, [12])


if __name__ == "__main__":
    unittest.main()
