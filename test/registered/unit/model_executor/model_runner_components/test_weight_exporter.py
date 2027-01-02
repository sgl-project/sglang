"""Unit tests for the remote-instance weight export component."""

import datetime
import socket
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _weight_transfer_abort_worker(rank: int, port: int) -> None:
    import torch.distributed as dist

    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.model_loader.loader import RemoteInstanceModelLoader
    from sglang.test.test_utils import published_topology

    timeout = datetime.timedelta(seconds=5)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timeout,
    )
    group = dist.new_group([0, 1], backend="gloo", timeout=timeout)

    class ToyModel(torch.nn.Module):
        def __init__(self, fail_on_second: bool) -> None:
            super().__init__()
            self.w0 = torch.nn.Parameter(torch.full((4,), 7.0 if rank == 0 else 0.0))
            self.w1 = torch.nn.Parameter(torch.full((4,), 9.0 if rank == 0 else 0.0))
            self._fail_on_second = fail_on_second

        def prepare_remote_instance_nccl_send_tensor(self, name, weights):
            if self._fail_on_second and name == "w1":
                raise RuntimeError("Simulated seed preparation failure on w1")
            return weights

    try:
        with published_topology(tp_size=2, ranks={"world_rank": rank}):
            if rank == 0:
                exporter = WeightExporter(
                    tp_rank=0,
                    tp_size=1,
                    gpu_id=0,
                    get_model_path=lambda: "",
                    get_model=lambda: ToyModel(fail_on_second=True),
                )
                exporter._weights_send_group["g_29500_0"] = group
                ok, msg = exporter.send_weights_to_remote_instance(
                    master_address="127.0.0.1",
                    ports="29500",
                    group_name="g",
                )
                assert not ok, msg
                assert "Simulated seed preparation failure on w1" in msg, msg
            else:
                cfg = LoadConfig(
                    load_format="remote_instance",
                    remote_instance_weight_loader_backend="nccl",
                    tp_rank=1,
                )
                loader = RemoteInstanceModelLoader(cfg)
                model = ToyModel(fail_on_second=False)
                client = SimpleNamespace(
                    build_group=lambda **_: None,
                    _model_update_group=group,
                )
                try:
                    loader.load_model_from_remote_instance_by_nccl(
                        model,
                        client,
                        SimpleNamespace(dtype=torch.float32),
                        SimpleNamespace(gpu_id=0),
                    )
                except RuntimeError as e:
                    assert (
                        "Seed instance aborted weight transfer before parameter 'w1' (status=0)"
                        in str(e)
                    ), str(e)
                else:
                    raise AssertionError(
                        "receiver completed after seed preparation failure"
                    )
                assert torch.equal(model.w0, torch.full((4,), 7.0))
                assert torch.equal(model.w1, torch.zeros(4))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestSendWeightsToRemoteInstance(CustomTestCase):
    def test_send_before_group_init_reports_failure(self):
        """Sending weights for a group that was never initialized must return a
        failure message to the control request, not raise out of the handler."""
        model = torch.nn.Linear(2, 2)
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=1,
            gpu_id=0,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )

        with patch.object(torch.distributed, "is_initialized", return_value=True):
            success, message = exporter.send_weights_to_remote_instance(
                master_address="127.0.0.1", ports="29500", group_name="sync"
            )

        self.assertFalse(success)
        self.assertIn("init_weights_send_group_for_remote_instance", message)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
    def test_seed_prepare_failure_aborts_receiver_before_next_tensor(self):
        """A preparation failure on one parameter must stop both ranks cleanly
        before the receiver enters the next tensor broadcast."""
        port = _free_port()
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "--worker-rank",
                    str(rank),
                    "--port",
                    str(port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in range(2)
        ]
        results = []
        for p in procs:
            try:
                out, err = p.communicate(timeout=30)
                results.append((p.returncode, out, err))
            except subprocess.TimeoutExpired:
                p.kill()
                out, err = p.communicate()
                results.append((124, out, err))
        self.assertEqual([r[0] for r in results], [0, 0], results)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker-rank":
        _weight_transfer_abort_worker(int(sys.argv[2]), int(sys.argv[4]))
    else:
        unittest.main()
